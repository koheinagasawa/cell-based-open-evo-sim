"""Coarse-grained 3-tissue joint-bending organism world (opt-in AngularHinge)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real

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
from simulation.minimal_organism import _MAX_NEIGHBOR_INPUT_SLOTS
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
)


@dataclass(frozen=True)
class AdhesionConfig:
    """Opt-in birth-time same-Agent local physical adhesion configuration."""

    adhesion_radius: float = 1.25
    max_bond_degree: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.adhesion_radius, Real) or isinstance(
            self.adhesion_radius, bool
        ):
            raise ValueError("adhesion_radius must be a finite positive real number")
        rad = float(self.adhesion_radius)
        if not math.isfinite(rad) or rad <= 0.0:
            raise ValueError("adhesion_radius must be a finite positive real number")
        if (
            not isinstance(self.max_bond_degree, Integral)
            or isinstance(self.max_bond_degree, bool)
            or int(self.max_bond_degree) < 2
        ):
            raise ValueError("max_bond_degree must be an integer >= 2")
        object.__setattr__(self, "adhesion_radius", rad)
        object.__setattr__(self, "max_bond_degree", int(self.max_bond_degree))


def adhesion_bonds_for_new_birth(
    existing_bonds: Sequence[PhysicalBond],
    cells: Sequence[Cell],
    parent_id: str,
    child: Cell,
    adhesion_config: AdhesionConfig,
) -> tuple[PhysicalBond, ...]:
    """Select deterministic birth-time same-Agent adhesion bonds by physical distance."""
    if not isinstance(adhesion_config, AdhesionConfig):
        raise ValueError("adhesion_config must be an AdhesionConfig")
    lineage_bond = PhysicalBond(parent_id, child.id)
    existing_set = set(existing_bonds)
    degrees: dict[str, int] = {}
    for bond in (*existing_bonds, lineage_bond):
        degrees[bond.first] = degrees.get(bond.first, 0) + 1
        degrees[bond.second] = degrees.get(bond.second, 0) + 1

    child_pos = np.asarray(child.position, dtype=float)
    candidates: list[tuple[float, int, str]] = []
    for other in cells:
        if other.id == parent_id or other.id == child.id:
            continue
        if other.agent_id != child.agent_id:
            continue
        cand_bond = PhysicalBond(child.id, other.id)
        if cand_bond in existing_set:
            continue
        other_pos = np.asarray(other.position, dtype=float)
        dist = math.hypot(
            float(child_pos[0] - other_pos[0]), float(child_pos[1] - other_pos[1])
        )
        if dist <= adhesion_config.adhesion_radius:
            b_order = int(getattr(other, "birth_order", 0))
            candidates.append((dist, b_order, other.id))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    added: list[PhysicalBond] = []
    max_deg = adhesion_config.max_bond_degree
    for _, _, other_id in candidates:
        if degrees.get(child.id, 0) >= max_deg:
            break
        if degrees.get(other_id, 0) >= max_deg:
            continue
        added.append(PhysicalBond(child.id, other_id))
        degrees[child.id] = degrees.get(child.id, 0) + 1
        degrees[other_id] = degrees.get(other_id, 0) + 1
    return tuple(added)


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
        adhesion_config: AdhesionConfig | None = None,
    ) -> None:
        if not isinstance(axial_only, bool):
            raise ValueError("axial_only must be a boolean")
        if slot_genome is not None and (
            not isinstance(slot_genome, InterpreterGenome) or slot_genome.raw_size != 12
        ):
            raise ValueError("slot_genome must be an InterpreterGenome with raw_size=12")
        if adhesion_config is not None and not isinstance(
            adhesion_config, AdhesionConfig
        ):
            raise ValueError("adhesion_config must be an AdhesionConfig or None")
        if (
            adhesion_config is not None
            and adhesion_config.max_bond_degree > _MAX_NEIGHBOR_INPUT_SLOTS
        ):
            raise ValueError(
                f"max_bond_degree={adhesion_config.max_bond_degree} exceeds the "
                f"{_MAX_NEIGHBOR_INPUT_SLOTS}-slot physical neighbor input layout; "
                f"expanding above {_MAX_NEIGHBOR_INPUT_SLOTS} requires expanding the input layout"
            )
        self.axial_only = axial_only
        self.slot_genome = slot_genome
        self.adhesion_config = adhesion_config
        self._adhesion_bonds: frozenset[PhysicalBond] = frozenset()
        self._max_bond_degree = (
            _MAX_NEIGHBOR_INPUT_SLOTS
            if adhesion_config is None
            else adhesion_config.max_bond_degree
        )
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

    def _is_adhesion_bond(self, bond: PhysicalBond) -> bool:
        return bond in self._adhesion_bonds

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
        added_adhesion = (
            ()
            if self.adhesion_config is None
            else adhesion_bonds_for_new_birth(
                self.physics_solver.bonds,
                self.cells,
                parent.id,
                child,
                self.adhesion_config,
            )
        )
        new_bonds = (
            *self.physics_solver.bonds,
            PhysicalBond(parent.id, child.id),
            *added_adhesion,
        )
        if self.axial_only:
            return self._build_physics_solver(new_bonds, hinges=())
        cell_map = {c.id: c for c in self.cells}
        cell_map[child.id] = child
        if self.adhesion_config is None:
            lineage_for_hinges = self.physics_solver.bonds
        else:
            new_adhesion_targets = {
                b.first if b.second == child.id else b.second for b in added_adhesion
            }
            # Adhesion bonds never create AngularHinges, and closed triangles never get internal hinges.
            lineage_for_hinges = tuple(
                b
                for b in self.physics_solver.bonds
                if b not in self._adhesion_bonds
                and b.first not in new_adhesion_targets
                and b.second not in new_adhesion_targets
            )
        added_hinges = hinges_for_new_birth(
            lineage_for_hinges, cell_map, parent.id, child
        )
        return self._build_physics_solver(
            new_bonds,
            hinges=(*self.physics_solver.hinges, *added_hinges),
        )

    def _commit_birth_topology(self, parent, child) -> dict[str, object]:
        if self.adhesion_config is None:
            return {}
        lineage_bond = PhysicalBond(parent.id, child.id)
        new_adhesion = [
            b
            for b in self.physics_solver.bonds
            if child.id in (b.first, b.second) and b != lineage_bond
        ]
        if new_adhesion:
            self._adhesion_bonds = self._adhesion_bonds | frozenset(new_adhesion)
        targets = sorted(
            b.first if b.second == child.id else b.second for b in new_adhesion
        )
        return {"adhesion_bond_targets": targets}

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
        if self.adhesion_config is not None:
            snap["adhesion_bonds"] = [
                [b.first, b.second]
                for b in sorted(
                    self.physics_solver.bonds, key=lambda b: (b.first, b.second)
                )
                if b in self._adhesion_bonds
            ]
            snap["adhesion_config"] = asdict(self.adhesion_config)
        return snap
