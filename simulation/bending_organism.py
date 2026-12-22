"""Coarse-grained 3-tissue joint-bending organism world (opt-in AngularHinge)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from numbers import Integral

import numpy as np

from simulation.agent import Agent
from simulation.cell import Cell
from simulation.cppn import CPPNGenome
from simulation.differentiated_organism import (
    HOMOGENEOUS_PRESET,
    TISSUE_PRESETS,
    DifferentiatedOrganismWorld,
    TissuePreset,
)
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
)


@dataclass(frozen=True)
class BendingTissuePreset(TissuePreset):
    bend_stiffness: float = 0.0
    max_bend_angle: float = 0.0


BENDING_TISSUE_PRESETS: dict[int, BendingTissuePreset] = {
    0: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[0]),
        bend_stiffness=5.0,
        max_bend_angle=0.50,
    ),
    1: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[1]),
        bend_stiffness=12.0,
        max_bend_angle=0.95,
    ),
    2: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[2]),
        bend_stiffness=20.0,
        max_bend_angle=0.0,
    ),
}

BENDING_HOMOGENEOUS_PRESET = BendingTissuePreset(
    **asdict(HOMOGENEOUS_PRESET),
    bend_stiffness=7.0,
    max_bend_angle=0.65,
)


class BendingOrganismInterpreter(SlotBasedInterpreter):
    """Raw Vector interpreter supporting coarse-grained joint bending and tissue differentiation."""

    def __init__(
        self,
        slot_defs: Mapping[str, slice | int | np.ndarray] | None = None,
        *,
        raw_size: int = 12,
    ) -> None:
        if not isinstance(raw_size, Integral) or isinstance(raw_size, bool) or int(raw_size) <= 0:
            raise ValueError("raw_size must be a positive integer")
        resolved_raw_size = int(raw_size)
        if slot_defs is None and resolved_raw_size != 12:
            raise ValueError("slot_defs must be explicitly provided when raw_size != 12")
        resolved_defs = (
            {
                "state": slice(0, 4),
                "bud": slice(4, 7),
                "contraction": 7,
                "child_profile_logits": slice(8, 11),
                "bend": 11,
            }
            if slot_defs is None
            else dict(slot_defs)
        )
        self.raw_size = resolved_raw_size
        super().__init__(resolved_defs)

    def interpret(self, output, profile=0) -> dict:
        if profile not in BENDING_TISSUE_PRESETS:
            raise ValueError(f"unsupported bending profile: {profile!r}")
        if isinstance(output, dict):
            raise ValueError(
                f"expected a {self.raw_size}-element Raw Vector, not keyed outputs"
            )
        vector = np.asarray(output, dtype=float)
        if vector.shape != (self.raw_size,) or not np.isfinite(vector).all():
            raise ValueError(
                f"expected a finite {self.raw_size}-element Raw Vector"
            )
        slots = super().interpret(vector, profile)
        slots["contraction"] = float(np.clip(slots["contraction"], -1.0, 1.0))
        slots["bend"] = float(np.clip(slots["bend"], -1.0, 1.0))
        slots["child_profile_logits"] = slots["child_profile_logits"].copy()
        return slots


def hinges_for_new_birth(
    existing_bonds: Sequence[PhysicalBond],
    cells_by_id: Mapping[str, Cell],
    parent_id: str,
    child: Cell,
) -> tuple[AngularHinge, ...]:
    """Create canonical hinges between child and every existing bonded neighbor of parent_id."""
    parent = cells_by_id[parent_id]
    parent_dev = np.asarray(parent.development_position, dtype=float)
    child_dev = np.asarray(child.development_position, dtype=float)
    d2 = child_dev - parent_dev

    neighbor_ids: list[str] = []
    for bond in existing_bonds:
        if bond.first == parent_id and bond.second != child.id:
            neighbor_ids.append(bond.second)
        elif bond.second == parent_id and bond.first != child.id:
            neighbor_ids.append(bond.first)
    neighbor_ids.sort()

    added: list[AngularHinge] = []
    for other_id in neighbor_ids:
        other_dev = np.asarray(cells_by_id[other_id].development_position, dtype=float)
        d1 = parent_dev - other_dev
        phi0 = math.atan2(
            float(d1[0] * d2[1] - d1[1] * d2[0]),
            float(d1[0] * d2[0] + d1[1] * d2[1]),
        )
        added.append(AngularHinge(other_id, parent_id, child.id, rest_angle=phi0))
    return tuple(added)


class BendingOrganismWorld(DifferentiatedOrganismWorld):
    """18-input, 12-output organism world with conservative 3-cell AngularHinge actuation."""

    _expected_io_shape = (18, 12)

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        max_cells: int = 64,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = False,
        axial_only: bool = False,
        slot_genome: InterpreterGenome | None = None,
        physics_substeps_override: int | None = None,
    ) -> None:
        if not isinstance(axial_only, bool):
            raise ValueError("axial_only must be a boolean")
        if slot_genome is not None and (
            not isinstance(slot_genome, InterpreterGenome) or slot_genome.raw_size != 12
        ):
            raise ValueError("slot_genome must be an InterpreterGenome with raw_size=12")
        self.axial_only = axial_only
        self.slot_genome = slot_genome
        self._applied_bend_commands: dict[str, float] = {}
        self._cached_stiff_map: dict[str, float] | None = None
        self._cached_strain_map: dict[str, float] | None = None
        self._cached_bend_k_map: dict[str, float] | None = None
        self._cached_bend_ang_map: dict[str, float] | None = None
        super().__init__(
            genome,
            seed=seed,
            physics_dt=physics_dt,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
            physics_substeps_override=physics_substeps_override,
        )

    def _build_agent(
        self,
        genome: CPPNGenome,
        birth_profile: int | None,
        profile_one_contraction_slot: int,
    ) -> Agent:
        profiles = {
            pid: BendingOrganismInterpreter(
                None
                if self.slot_genome is None
                else self.slot_genome.to_slot_defs(pid)
            )
            for pid in BENDING_TISSUE_PRESETS
        }
        return Agent(
            genome,
            ProfiledInterpreter(profiles, default_profile=0),
            id="agent-000000",
        )

    def preset_for(self, cell) -> BendingTissuePreset:
        if self.homogeneous_mode:
            return BENDING_HOMOGENEOUS_PRESET
        return BENDING_TISSUE_PRESETS[int(cell.profile)]

    def _solver_for_birth(self, parent, child) -> InertialPhysicsSolver:
        new_bonds = (*self.physics_solver.bonds, PhysicalBond(parent.id, child.id))
        if self.axial_only:
            return InertialPhysicsSolver(
                new_bonds, config=self.physics_solver.config, hinges=()
            )
        cell_map = {c.id: c for c in self.cells}
        cell_map[child.id] = child
        added_hinges = hinges_for_new_birth(
            self.physics_solver.bonds, cell_map, parent.id, child
        )
        return InertialPhysicsSolver(
            new_bonds,
            config=self.physics_solver.config,
            hinges=(*self.physics_solver.hinges, *added_hinges),
        )

    def _bend_commands(self) -> dict[str, float]:
        if self.drive_off or self.axial_only or not self.physics_solver.hinges:
            return {c.id: 0.0 for c in self.cells}
        return {
            c.id: (
                0.0
                if not self.preset_for(c).can_contract
                else float(c.output_slots["bend"])
            )
            for c in self.cells
        }

    def _step_physics(self):
        if not self._commands_ready:
            self._applied_bend_commands = self._bend_commands()
            self._cached_stiff_map, self._cached_strain_map = (
                self.physics_property_maps()
            )
            if self.physics_solver.hinges:
                self._cached_bend_k_map = {
                    c.id: self.preset_for(c).bend_stiffness for c in self.cells
                }
                self._cached_bend_ang_map = {
                    c.id: self.preset_for(c).max_bend_angle for c in self.cells
                }
            else:
                self._cached_bend_k_map = None
                self._cached_bend_ang_map = None
        super()._step_physics()

    def _step_solver(self):
        has_hinges = bool(self.physics_solver.hinges)
        return self.physics_solver.step(
            self.cells,
            self._applied_commands,
            external_forces=self._external_forces or None,
            cell_stiffness=self._cached_stiff_map,
            cell_max_strain=self._cached_strain_map,
            bend_commands=self._applied_bend_commands if has_hinges else None,
            cell_bend_stiffness=self._cached_bend_k_map if has_hinges else None,
            cell_max_bend_angle=self._cached_bend_ang_map if has_hinges else None,
        )

    def snapshot(self) -> dict:
        snap = super().snapshot()
        by_id = {c.id: c for c in self.cells}
        for cell_rec in snap["cells"]:
            cid = str(cell_rec["id"])
            c_obj = by_id[cid]
            cell_rec["requested_bend"] = float(c_obj.output_slots.get("bend", 0.0))
            cell_rec["applied_bend"] = float(self._applied_bend_commands.get(cid, 0.0))
        snap["hinges"] = [
            [h.first, h.pivot, h.second, float(h.rest_angle)]
            for h in self.physics_solver.hinges
        ]
        if self.slot_genome is not None:
            snap["interpreter_slots"] = self.slot_genome.to_dict()
        return snap
