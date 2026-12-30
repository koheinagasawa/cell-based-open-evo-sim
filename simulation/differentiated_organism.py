"""Step 2-A differentiated 3-tissue organism world (stem, muscle, skeleton)."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from simulation.agent import Agent
from simulation.cppn import CPPNGenome
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.minimal_organism import MinimalOrganismWorld
from simulation.physics.inertial import InertialPhysicsConfig


@dataclass(frozen=True)
class TissuePreset:
    profile_id: int
    name: str
    can_bud: bool
    stiffness: float
    max_strain: float
    can_contract: bool


TISSUE_PRESETS: dict[int, TissuePreset] = {
    0: TissuePreset(
        profile_id=0,
        name="stem",
        can_bud=True,
        stiffness=10.0,
        max_strain=0.15,
        can_contract=True,
    ),
    1: TissuePreset(
        profile_id=1,
        name="muscle",
        can_bud=False,
        stiffness=10.0,
        max_strain=0.35,
        can_contract=True,
    ),
    2: TissuePreset(
        profile_id=2,
        name="skeleton",
        can_bud=True,
        stiffness=30.0,
        max_strain=0.0,
        can_contract=False,
    ),
}

HOMOGENEOUS_PRESET = TissuePreset(
    profile_id=0,
    name="homogeneous",
    can_bud=True,
    stiffness=10.0,
    max_strain=0.20,
    can_contract=True,
)


class TissueOrganismInterpreter(SlotBasedInterpreter):
    """11-element Raw Vector interpreter for differentiated multicellular development."""

    def __init__(self) -> None:
        super().__init__(
            {
                "state": slice(0, 4),
                "bud": slice(4, 7),
                "contraction": 7,
                "child_profile_logits": slice(8, 11),
            }
        )

    def interpret(self, output, profile=0) -> dict:
        if profile not in TISSUE_PRESETS:
            raise ValueError(f"unsupported differentiated profile: {profile!r}")
        if isinstance(output, dict):
            raise ValueError("expected an 11-element Raw Vector, not keyed outputs")
        vector = np.asarray(output, dtype=float)
        if vector.shape != (11,) or not np.isfinite(vector).all():
            raise ValueError("expected a finite 11-element Raw Vector")
        slots = super().interpret(vector, profile)
        slots["contraction"] = float(np.clip(slots["contraction"], -1.0, 1.0))
        slots["child_profile_logits"] = slots["child_profile_logits"].copy()
        return slots


class DifferentiatedOrganismWorld(MinimalOrganismWorld):
    """18-input, 11-output single-organism world with birth-fixed 3-tissue differentiation."""

    _expected_io_shape = (18, 11)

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
        physics_substeps_override: int | None = None,
    ) -> None:
        if not isinstance(homogeneous_mode, bool):
            raise ValueError("homogeneous_mode must be a boolean")
        if physics_substeps_override is not None and (
            not isinstance(physics_substeps_override, Integral)
            or isinstance(physics_substeps_override, bool)
            or int(physics_substeps_override) < 1
        ):
            raise ValueError("physics_substeps_override must be a positive integer")
        self.homogeneous_mode = homogeneous_mode
        self._recorded_cell_profiles: dict[str, int] = {}
        super().__init__(
            genome,
            seed=seed,
            physics_dt=physics_dt,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
        )
        self._record_birth_profile = True
        if physics_substeps_override is not None:
            self.physics_substeps = int(physics_substeps_override)
        self.last_completed_snapshot = self.snapshot()

    def _build_agent(
        self,
        genome: CPPNGenome,
        birth_profile: int | None,
        profile_one_contraction_slot: int,
    ) -> Agent:
        profiles = {pid: TissueOrganismInterpreter() for pid in TISSUE_PRESETS}
        return Agent(
            genome,
            ProfiledInterpreter(profiles, default_profile=0),
            id="agent-000000",
        )

    def _new_cell(
        self,
        birth_order,
        position,
        development_position,
        energy,
        velocity,
        *,
        profile: int | None = None,
    ):
        resolved_profile = (
            0
            if (birth_order == 0 or self.homogeneous_mode)
            else (0 if profile is None else int(profile))
        )
        if resolved_profile not in TISSUE_PRESETS:
            raise ValueError(f"unsupported tissue profile: {resolved_profile!r}")
        cell = super()._new_cell(
            birth_order,
            position,
            development_position,
            energy,
            velocity,
            profile=resolved_profile,
        )
        self._recorded_cell_profiles[cell.id] = resolved_profile
        return cell

    def preset_for(self, cell) -> TissuePreset:
        if self.homogeneous_mode:
            return HOMOGENEOUS_PRESET
        return TISSUE_PRESETS[int(cell.profile)]

    def _pre_birth_rejection(self, parent) -> str | None:
        if not self.preset_for(parent).can_bud:
            return "profile_bud_disabled"
        return None

    def _child_profile_for_birth(self, parent) -> int:
        if self.homogeneous_mode:
            return 0
        logits = np.asarray(parent.output_slots["child_profile_logits"], dtype=float)
        if logits.shape != (3,) or not np.isfinite(logits).all():
            raise ValueError("child_profile_logits must be a finite 3-element vector")
        return int(np.argmax(logits))

    def _expected_profile(self, cell) -> int:
        if cell.birth_order == 0 or self.homogeneous_mode:
            return 0
        if cell.id not in self._recorded_cell_profiles:
            raise ValueError(f"unrecorded cell profile for {cell.id}")
        return self._recorded_cell_profiles[cell.id]

    def _control_commands(self) -> dict[str, float]:
        if self.drive_off:
            return {c.id: 0.0 for c in self.cells}
        return {
            c.id: (
                0.0
                if not self.preset_for(c).can_contract
                else float(c.output_slots["contraction"])
            )
            for c in self.cells
        }

    def physics_property_maps(
        self,
    ) -> tuple[dict[str, float] | None, dict[str, float] | None]:
        if self.homogeneous_mode:
            return None, None
        stiffness_map = {c.id: self.preset_for(c).stiffness for c in self.cells}
        strain_map = {c.id: self.preset_for(c).max_strain for c in self.cells}
        return stiffness_map, strain_map

    def _physics_step_kwargs(self) -> dict[str, object]:
        stiff_map, strain_map = self.physics_property_maps()
        kwargs: dict[str, object] = {
            "cell_stiffness": stiff_map,
            "cell_max_strain": strain_map,
        }
        if self._external_forces:
            kwargs["external_forces"] = self._external_forces
        return kwargs

    def _step_solver(self):
        return self.physics_solver.step(
            self._physics_particles(),
            self._applied_commands,
            **self._physics_step_kwargs(),
        )


DifferentiatedOrganismWorld._batchable_step_physics = (
    MinimalOrganismWorld._batchable_step_physics
)
DifferentiatedOrganismWorld._batchable_step_solver = (
    DifferentiatedOrganismWorld._step_solver
)
