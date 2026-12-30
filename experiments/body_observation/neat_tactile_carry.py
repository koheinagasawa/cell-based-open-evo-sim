"""Strategy D Isolated-Arena Track Slice 12: Tactile F_rep Sensing & 2D Birth-Time Adhesion Capture-and-Carry."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from numbers import Integral, Real
from operator import attrgetter
import os
from pathlib import Path
import platform
import sys
import time
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation import neat_local_frame_chase as nlf
from experiments.body_observation import neat_long_horizon_chase as nlc
from experiments.body_observation import neat_taxis_evolution as nt
from experiments.body_observation.neat_adhesion_evolution import body_topology_metrics
from experiments.body_observation.neat_differentiation import (
    _command_waveform_metrics,
    _has_oscillating_cell,
)
from experiments.body_observation.neat_locomotion import (
    INELIGIBLE_PHYSICS_REASONS,
    LocomotionCandidate,
    LocomotionSelectionFailure,
    _provenance_identity,
    _read_csv,
    _read_json,
    _require,
    _write_csv,
    select_locomotion_parent_pool,
    update_locomotion_representatives,
)
from experiments.body_observation.parallel_trials import (
    SuiteTrialTask,
    failure_exception_name,
    run_suite_trials,
)
from experiments.common.metrics import write_metrics_csv_npz
from experiments.cppn_diagnostic import runner as cppn_runner
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    AdhesionConfig,
    BendingOrganismWorld,
    PassiveParticle,
)
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    NodeGene,
    StructuralMutationConfig,
    crossover,
    speciate,
)
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

TactileCondition = Literal[
    "tactile_adhesion",
    "no_tactile_adhesion",
    "tactile_tree",
]
TACTILE_CONDITIONS: tuple[TactileCondition, ...] = (
    "tactile_adhesion",
    "no_tactile_adhesion",
    "tactile_tree",
)
TACTILE_CONDITION_SPECS: dict[TactileCondition, dict[str, object]] = {
    "tactile_adhesion": {
        "use_adhesion": True,
        "zero_tactile_inputs": False,
    },
    "no_tactile_adhesion": {
        "use_adhesion": True,
        "zero_tactile_inputs": True,
    },
    "tactile_tree": {
        "use_adhesion": False,
        "zero_tactile_inputs": False,
    },
}

_INPUT_SIZE = 28
_OUTPUT_SIZE = 12
_OUTPUT_IDS: tuple[int, ...] = tuple(range(_INPUT_SIZE, _INPUT_SIZE + _OUTPUT_SIZE))
_INITIAL_EDGE_COUNT = 92
_MIN_EDGES_PER_OUTPUT = 7
_CONTENTION_FACTOR = nlc._CONTENTION_FACTOR  # 1.5

PILOT_SEEDS: tuple[int, ...] = (0,)
PRODUCTION_REMAINING_SEEDS: tuple[int, ...] = (1, 2)
ALL_SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first",)

_METRIC_NAMES = (
    "generation",
    "evaluations",
    "eligible_count",
    "ineligible_count",
    "max_training_score",
    "median_training_score",
    "max_carry_progress",
    "median_carry_progress",
    "species_count",
    "mean_final_cells",
    "max_final_cells",
    "mean_hinges",
    "mean_adhesion_bonds",
    "mean_cycle_count",
    "mean_contact_fraction",
    "mean_multi_cell_grip_fraction",
    "mean_differing_slot_loci",
    "mean_profile0_active_loci",
)

_GOAL_COLOR = "#2a9d8f"
_OBJ_COLOR = "#7b2cbf"
_OBJ_BOND_COLOR = "#480ca8"
_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_BOND_COLOR = "#222222"
_ADHESION_COLOR = "#e67e22"


# ---------------------------------------------------------------------------
# Episode Specs & Declarative 15-Arm Unified Champion Battery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TactileEpisodeSpec:
    episode_id: str
    goal_angle_deg: float
    lat_offset: float | None  # None -> no passive object (free swim)
    display_label: str
    object_mass: float = 1.0


TRAIN_CARRY_SPECS: tuple[TactileEpisodeSpec, ...] = (
    TactileEpisodeSpec("ep0_east_left", 0.0, 0.80, "East 0 deg (+0.80)"),
    TactileEpisodeSpec("ep1_east_right", 0.0, -0.80, "East 0 deg (-0.80)"),
    TactileEpisodeSpec("ep2_west_left", 180.0, 0.80, "West 180 deg (+0.80)"),
    TactileEpisodeSpec("ep3_west_right", 180.0, -0.80, "West 180 deg (-0.80)"),
)

HELDOUT_ORTHO_CARRY_SPECS: tuple[TactileEpisodeSpec, ...] = (
    TactileEpisodeSpec("ep0_north_left", 90.0, 0.80, "North 90 deg (+0.80)"),
    TactileEpisodeSpec("ep1_north_right", 90.0, -0.80, "North 90 deg (-0.80)"),
    TactileEpisodeSpec("ep2_south_left", 270.0, 0.80, "South 270 deg (+0.80)"),
    TactileEpisodeSpec("ep3_south_right", 270.0, -0.80, "South 270 deg (-0.80)"),
)

HELDOUT_WIDE_OFFSET_SPECS: tuple[TactileEpisodeSpec, ...] = (
    TactileEpisodeSpec("wide_east_left", 0.0, 1.00, "Wide East (+1.00)"),
    TactileEpisodeSpec("wide_east_right", 0.0, -1.00, "Wide East (-1.00)"),
    TactileEpisodeSpec("wide_west_left", 180.0, 1.00, "Wide West (+1.00)"),
    TactileEpisodeSpec("wide_west_right", 180.0, -1.00, "Wide West (-1.00)"),
)

HELDOUT_HEAVY_OBJ_SPECS: tuple[TactileEpisodeSpec, ...] = (
    TactileEpisodeSpec("heavy_east_left", 0.0, 0.80, "Heavy East (+0.80, m=1.5)", object_mass=1.5),
    TactileEpisodeSpec("heavy_west_left", 180.0, 0.80, "Heavy West (+0.80, m=1.5)", object_mass=1.5),
)

NO_OBJECT_FREE_SWIM_SPECS: tuple[TactileEpisodeSpec, ...] = (
    TactileEpisodeSpec("free_east", 0.0, None, "Free Swim East 0 deg"),
    TactileEpisodeSpec("free_west", 180.0, None, "Free Swim West 180 deg"),
)


@dataclass(frozen=True)
class TactileBatteryArmSpec:
    name: str
    kind: Literal["carry", "free_swim", "dev_default_interpreter"]
    spec_key: str | None = None
    use_iso_physics: bool = False
    axial_only: bool = False
    strip_adhesion: bool = False
    zero_field_inputs: bool = False
    force_zero_tactile: bool = False
    invert_tactile_force: bool = False
    zero_bond_signals: bool = False
    use_frozen_drive: bool = False
    record_frames: bool = False


BATTERY_ARM_SPECS: tuple[TactileBatteryArmSpec, ...] = (
    TactileBatteryArmSpec("train_carry_4ep", "carry", "train_carry", record_frames=True),
    TactileBatteryArmSpec("heldout_ortho_carry_4ep", "carry", "heldout_ortho"),
    TactileBatteryArmSpec("heldout_wide_offset_4ep", "carry", "heldout_wide"),
    TactileBatteryArmSpec("heldout_heavy_obj_2ep", "carry", "heldout_heavy"),
    TactileBatteryArmSpec("tactile_ablated", "carry", "train_carry", force_zero_tactile=True),
    TactileBatteryArmSpec("tactile_inverted", "carry", "train_carry", invert_tactile_force=True),
    TactileBatteryArmSpec("field_ablated", "carry", "train_carry", zero_field_inputs=True),
    TactileBatteryArmSpec(
        "both_senses_ablated",
        "carry",
        "train_carry",
        zero_field_inputs=True,
        force_zero_tactile=True,
    ),
    TactileBatteryArmSpec("signaling_ablated", "carry", "train_carry", zero_bond_signals=True),
    TactileBatteryArmSpec("no_object_free_swim", "free_swim", "free_swim"),
    TactileBatteryArmSpec("adult_frozen_drive", "carry", "train_carry", use_frozen_drive=True),
    TactileBatteryArmSpec("adult_axial_only", "carry", "train_carry", axial_only=True),
    TactileBatteryArmSpec("adult_adhesion_removed", "carry", "train_carry", strip_adhesion=True),
    TactileBatteryArmSpec("dev_default_interpreter", "dev_default_interpreter"),
    TactileBatteryArmSpec("train_adult_iso", "carry", "train_carry", use_iso_physics=True),
)
ALL_BATTERY_ARM_NAMES: tuple[str, ...] = tuple(spec.name for spec in BATTERY_ARM_SPECS)


# ---------------------------------------------------------------------------
# Dedicated Tactile Carry Arena World (Preserves step_many Fast-Path)
# ---------------------------------------------------------------------------


class _TactileCarryArenaWorld(BendingOrganismWorld):
    """Isolated-arena 28-input tactile carry world without overriding solver batch hooks."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        slot_genome: InterpreterGenome | None = None,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = True,
        axial_only: bool = False,
        adhesion_config: AdhesionConfig | None = None,
        field_sensing: bool = True,
        field_sigma: float = 10.0,
        field_source: Sequence[float] | None = None,
        zero_field_inputs: bool = False,
        invert_field_gradient: bool = False,
        field_frame: Literal["world", "body_local"] = "body_local",
        bond_signaling: bool = True,
        zero_bond_signals: bool = False,
        tactile_sensing: bool = True,
        tactile_force_scale: float = 2.0,
        tactile_frame: Literal["world", "body_local"] = "body_local",
        zero_tactile_inputs: bool = False,
        invert_tactile_force: bool = False,
        growth_until_interval: int = 35,
        frozen_contraction_commands: Mapping[str, float] | None = None,
        frozen_bend_commands: Mapping[str, float] | None = None,
    ) -> None:
        if drive_off and (
            frozen_contraction_commands is not None or frozen_bend_commands is not None
        ):
            raise ValueError("cannot combine drive_off=True with frozen commands")
        if (frozen_contraction_commands is None) != (frozen_bend_commands is None):
            raise ValueError(
                "frozen_contraction_commands and frozen_bend_commands must both be set or both be None"
            )
        self._growth_until_interval = int(growth_until_interval)
        if frozen_contraction_commands is None:
            self._frozen_contraction: dict[str, float] | None = None
            self._frozen_bend: dict[str, float] | None = None
        else:
            assert frozen_bend_commands is not None
            self._frozen_contraction = {
                str(cid): float(val) for cid, val in frozen_contraction_commands.items()
            }
            self._frozen_bend = {
                str(cid): float(val) for cid, val in frozen_bend_commands.items()
            }
        super().__init__(
            genome,
            seed=seed,
            physics_dt=physics_dt,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
            axial_only=axial_only,
            slot_genome=slot_genome,
            adhesion_config=adhesion_config,
            field_sensing=field_sensing,
            field_sigma=field_sigma,
            field_source=field_source,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            field_frame=field_frame,
            bond_signaling=bond_signaling,
            zero_bond_signals=zero_bond_signals,
            secondary_field_sensing=False,
            tactile_sensing=tactile_sensing,
            tactile_force_scale=tactile_force_scale,
            tactile_frame=tactile_frame,
            zero_tactile_inputs=zero_tactile_inputs,
            invert_tactile_force=invert_tactile_force,
        )

    def _pre_birth_rejection(self, parent) -> str | None:
        if self.time >= self._growth_until_interval:
            return "growth_window_closed"
        return super()._pre_birth_rejection(parent)

    def _control_commands(self) -> dict[str, float]:
        if self._frozen_contraction is not None:
            return {
                c.id: float(self._frozen_contraction.get(c.id, 0.0))
                for c in self.cells
            }
        return super()._control_commands()

    def _bend_commands(self) -> dict[str, float]:
        if self._frozen_bend is not None:
            if self.axial_only or not self.physics_solver.hinges:
                return {c.id: 0.0 for c in self.cells}
            return {
                c.id: float(self._frozen_bend.get(c.id, 0.0)) for c in self.cells
            }
        return super()._bend_commands()


# ---------------------------------------------------------------------------
# Configuration & Passive Triangle Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TactileCarryConfig:
    seed: int = 0
    condition: TactileCondition = "tactile_adhesion"
    population_size: int = 20
    generations: int = 25
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    slot_mutation_prob: float = 0.05
    growth_until_interval: int = 35
    settle_until_interval: int = 55
    episode_steps: int = 220
    goal_distance: float = 12.0
    goal_sigma: float = 10.0
    tactile_force_scale: float = 2.0
    object_radius: float = 0.45
    object_mass: float = 1.0
    object_stiffness: float = 30.0
    object_side_length: float = 0.90
    object_clearance: float = 0.25
    carry_near_gap: float = 0.60
    approach_weight: float = 0.15
    adhesion_radius: float = 1.25
    max_bond_degree: int = 4
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = _MIN_EDGES_PER_OUTPUT
    weight_init_scale: float = 1.5
    bias_init_scale: float = 1.0
    max_cells: int = 16
    solver_max_cells: int = 32
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 120.0
    trial_timeout_seconds: float = 7200.0
    suite_timeout_seconds: float = 14400.0
    compare_timeout_seconds: float = 1200.0
    physics_dt: float = 0.01
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    repulsion_stiffness: float = 100.0
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 128, 1.5)
    )
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)

    def __post_init__(self) -> None:
        for name, minimum in (
            ("seed", 0),
            ("population_size", 1),
            ("generations", 0),
            ("selected_parents", 1),
            ("growth_until_interval", 1),
            ("settle_until_interval", 1),
            ("episode_steps", 2),
            ("initial_edge_count", 1),
            ("min_edges_per_output", 0),
            ("max_cells", 2),
            ("solver_max_cells", 5),
            ("max_bond_degree", 2),
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if self.condition not in TACTILE_CONDITION_SPECS:
            raise ValueError(f"condition must be one of {TACTILE_CONDITIONS}")
        if self.max_bond_degree > 4:
            raise ValueError("max_bond_degree must be <= 4")
        if self.max_cells > 64:
            raise ValueError("max_cells must be <= 64")
        if self.solver_max_cells < self.max_cells + 3:
            raise ValueError("solver_max_cells must be >= max_cells + 3")
        if self.selected_parents > self.population_size:
            raise ValueError("selected_parents must not exceed population_size")
        if self.growth_until_interval > self.settle_until_interval:
            raise ValueError("require growth_until_interval <= settle_until_interval")
        if self.min_edges_per_output > _INPUT_SIZE:
            raise ValueError(f"min_edges_per_output must be <= {_INPUT_SIZE}")
        if not (
            self.min_edges_per_output * _OUTPUT_SIZE
            <= self.initial_edge_count
            <= _INPUT_SIZE * _OUTPUT_SIZE
        ):
            raise ValueError("initial_edge_count out of valid range")
        if (
            not isinstance(self.physics_dt, Real)
            or isinstance(self.physics_dt, bool)
            or float(self.physics_dt) not in (0.01, 0.005)
        ):
            raise ValueError("physics_dt must be 0.01 or 0.005")
        object.__setattr__(self, "physics_dt", float(self.physics_dt))
        for p_name in ("crossover_prob", "interspecies_mate_prob", "slot_mutation_prob"):
            raw_p = getattr(self, p_name)
            if not isinstance(raw_p, Real) or isinstance(raw_p, bool):
                raise ValueError(f"{p_name} must be a real number in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{p_name} must be in [0, 1]")
            object.__setattr__(self, p_name, p_val)
        if self.crossover_prob > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for t_name in (
            "goal_distance",
            "goal_sigma",
            "tactile_force_scale",
            "object_radius",
            "object_mass",
            "object_stiffness",
            "object_side_length",
            "object_clearance",
            "carry_near_gap",
            "adhesion_radius",
            "rollout_timeout_seconds",
            "trial_timeout_seconds",
            "suite_timeout_seconds",
            "compare_timeout_seconds",
            "weight_init_scale",
            "drag",
            "repulsion_stiffness",
            "max_overlap",
            "max_bond_ratio",
        ):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)
        for d_name in (
            "approach_weight",
            "bond_normal_drag",
            "quadratic_drag",
            "bias_init_scale",
        ):
            raw_d = getattr(self, d_name)
            if not isinstance(raw_d, Real) or isinstance(raw_d, bool):
                raise ValueError(f"{d_name} must be nonnegative and finite")
            d_val = float(raw_d)
            if not math.isfinite(d_val) or d_val < 0.0:
                raise ValueError(f"{d_name} must be nonnegative and finite")
            object.__setattr__(self, d_name, d_val)
        if self.max_overlap >= 1.0:
            raise ValueError("max_overlap must be < 1.0")
        if self.max_bond_ratio <= 1.0:
            raise ValueError("max_bond_ratio must be > 1.0")
        if not isinstance(self.mutation, MutationConfig):
            raise ValueError("mutation must be a MutationConfig")
        if not isinstance(self.structural, StructuralMutationConfig):
            raise ValueError("structural must be a StructuralMutationConfig")
        if not isinstance(self.compatibility, CompatibilityConfig):
            raise ValueError("compatibility must be a CompatibilityConfig")
        if self.structural.max_connections < self.initial_edge_count:
            raise ValueError("structural.max_connections must be >= initial_edge_count")

    @property
    def input_size(self) -> int:
        return _INPUT_SIZE

    @property
    def output_size(self) -> int:
        return _OUTPUT_SIZE

    @property
    def output_ids(self) -> tuple[int, ...]:
        return _OUTPUT_IDS

    @property
    def use_adhesion(self) -> bool:
        return bool(TACTILE_CONDITION_SPECS[self.condition]["use_adhesion"])

    @property
    def zero_tactile_inputs(self) -> bool:
        return bool(TACTILE_CONDITION_SPECS[self.condition]["zero_tactile_inputs"])

    @property
    def tactile_active(self) -> bool:
        return not self.zero_tactile_inputs

    def adhesion_config_for_condition(self) -> AdhesionConfig | None:
        if not self.use_adhesion:
            return None
        return AdhesionConfig(
            adhesion_radius=self.adhesion_radius,
            max_bond_degree=self.max_bond_degree,
        )

    def total_control_intervals(self) -> int:
        return self.settle_until_interval + len(TRAIN_CARRY_SPECS) * self.episode_steps

    @property
    def approved_budget(self) -> bool:
        ref = replace(
            TactileCarryConfig(),
            seed=self.seed,
            condition=self.condition,
            trial_timeout_seconds=self.trial_timeout_seconds,
            suite_timeout_seconds=self.suite_timeout_seconds,
            compare_timeout_seconds=self.compare_timeout_seconds,
        )
        return self == ref


def _template_parity_key(cfg: TactileCarryConfig) -> TactileCarryConfig:
    return replace(
        cfg,
        seed=0,
        condition="tactile_adhesion",
        trial_timeout_seconds=7200.0,
        suite_timeout_seconds=14400.0,
        compare_timeout_seconds=1200.0,
    )


def _config_from_dict(data: Mapping[str, object]) -> TactileCarryConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return TactileCarryConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def build_tactile_physics_config(
    config: TactileCarryConfig,
    *,
    bond_normal_drag: float | None = None,
    quadratic_drag: float | None = None,
) -> InertialPhysicsConfig:
    """Build solver config with explicit solver_max_cells (32) separate from world max_cells (16)."""
    return InertialPhysicsConfig(
        dt=config.physics_dt,
        drag=config.drag,
        spring_stiffness=BENDING_HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=config.repulsion_stiffness,
        max_strain=BENDING_HOMOGENEOUS_PRESET.max_strain,
        max_cells=config.solver_max_cells,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=config.max_overlap,
        max_bond_ratio=config.max_bond_ratio,
        bond_normal_drag=(
            config.bond_normal_drag
            if bond_normal_drag is None
            else float(bond_normal_drag)
        ),
        quadratic_drag=(
            config.quadratic_drag if quadratic_drag is None else float(quadratic_drag)
        ),
    )


def build_initial_tactile_population(
    config: TactileCarryConfig,
) -> tuple[list[NEATGenome], InnovationTracker]:
    """Generate deterministic matched Gen-0 28-input population across all 3 conditions."""
    scaffold = nt._seed_uniform_scaffold(
        config.seed,
        input_size=_INPUT_SIZE,
        output_ids=_OUTPUT_IDS,
        initial_edge_count=config.initial_edge_count,
        min_edges_per_output=config.min_edges_per_output,
    )
    tracker = InnovationTracker(_INPUT_SIZE, _OUTPUT_SIZE, _OUTPUT_IDS)
    genomes: list[NEATGenome] = []
    for slot in range(config.population_size):
        rng = cppn_runner._rng([config.seed, 0, slot, 0])
        genomes.append(
            nt._initial_uniform_genome(
                rng,
                scaffold,
                tracker,
                input_size=_INPUT_SIZE,
                output_ids=_OUTPUT_IDS,
                weight_init_scale=config.weight_init_scale,
                bias_init_scale=config.bias_init_scale,
            )
        )
    return genomes, tracker


def build_passive_triangle(
    com55: np.ndarray,
    cell_positions: Sequence[np.ndarray],
    goal_angle_deg: float,
    lat_offset: float,
    config: TactileCarryConfig,
    *,
    clearance: float | None = None,
    mass: float | None = None,
) -> tuple[list[PassiveParticle], tuple[PhysicalBond, ...], np.ndarray, np.ndarray]:
    """Construct the 3-particle rigid equilateral passive triangle ahead of the settled adult."""
    rad = math.radians(float(goal_angle_deg))
    u_goal = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    u_perp = np.array([-u_goal[1], u_goal[0]], dtype=np.float64)
    r_p = float(config.object_radius)
    d_side = float(config.object_side_length)
    r_vert = d_side / math.sqrt(3.0)
    r_tri = r_vert + r_p
    eff_clr = float(config.object_clearance if clearance is None else clearance)
    eff_mass = float(config.object_mass if mass is None else mass)

    max_proj = max(float(np.dot(np.asarray(pos, dtype=np.float64) - com55, u_goal)) for pos in cell_positions)
    d_along = max_proj + 0.5 + r_tri + eff_clr
    center = com55 + d_along * u_goal + float(lat_offset) * u_perp

    particles = [
        PassiveParticle(
            id=f"obj-{k}",
            position=center
            + r_vert * (math.cos(phi) * u_goal + math.sin(phi) * u_perp),
            velocity=np.zeros(2, dtype=np.float64),
            radius=r_p,
            mass=eff_mass,
            stiffness=float(config.object_stiffness),
            max_strain=0.0,
        )
        for k, phi in enumerate((0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0))
    ]
    bonds = (
        PhysicalBond("obj-0", "obj-1"),
        PhysicalBond("obj-1", "obj-2"),
        PhysicalBond("obj-2", "obj-0"),
    )
    return particles, bonds, u_goal, u_perp


def _tactile_morphology_metrics(
    snap55: Mapping[str, object], events: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """Compute morphology metrics strictly from cell-only snap55 before adding passive objects."""
    cells_rec = snap55["cells"]
    assert isinstance(cells_rec, Sequence)
    cell_ids = [str(c["id"]) for c in cells_rec]
    bonds = snap55["bonds"]
    adh_bonds = snap55.get("adhesion_bonds", ())
    hinges = snap55.get("hinges", ())
    assert isinstance(bonds, Sequence) and isinstance(adh_bonds, Sequence) and isinstance(hinges, Sequence)
    topo = body_topology_metrics(cell_ids, bonds, adh_bonds)
    if not cells_rec:
        rg = 0.0
    else:
        pos = np.array([c["position"] for c in cells_rec], dtype=np.float64)
        com = np.mean(pos, axis=0)
        rg = float(np.sqrt(np.mean(np.sum(np.square(pos - com), axis=1))))
    gw_closed_rej = sum(
        1
        for ev in events
        if ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "growth_window_closed"
    )
    return {
        "final_cells": int(topo["cells"]),
        "bonds": int(topo["bonds"]),
        "hinges": int(len(hinges)),
        "adhesion_bond_count": int(topo["adhesion_bond_count"]),
        "lineage_bond_count": int(topo["lineage_bond_count"]),
        "cycle_count": int(topo["cycle_rank"]),
        "triangle_count": int(topo["triangle_count"]),
        "max_degree": int(topo["max_degree"]),
        "branch_cells": int(topo["branch_cells"]),
        "topology_class": str(topo["topology_class"]),
        "body_radius_gyration": float(rg),
        "growth_window_closed_rejections": int(gw_closed_rej),
    }


def _enclosure_angle_deg(
    cell_positions: Sequence[np.ndarray],
    near_mask: Sequence[bool],
    obj_com: np.ndarray,
) -> float:
    """Circular angular span (degrees) subtended by >=2 near cells around passive object COM."""
    angles: list[float] = []
    for pos, is_near in zip(cell_positions, near_mask):
        if not is_near:
            continue
        dx = float(pos[0] - obj_com[0])
        dy = float(pos[1] - obj_com[1])
        if dx != 0.0 or dy != 0.0:
            angles.append(math.atan2(dy, dx))
    if len(angles) < 2:
        return 0.0
    angles.sort()
    gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
    gaps.append((2.0 * math.pi) - (angles[-1] - angles[0]))
    max_gap = max(gaps)
    return float(max(0.0, 360.0 - math.degrees(max_gap)))


def _system_com(world: BendingOrganismWorld) -> np.ndarray:
    parts = world._physics_particles()
    m_tot = sum(float(p.mass) for p in parts)
    if m_tot <= 0.0:
        return np.zeros(2, dtype=np.float64)
    return sum(
        float(p.mass) * np.asarray(p.position, dtype=np.float64) for p in parts
    ) / m_tot


def _rotate_adult_snapshot_90deg_with_adhesion(
    snap: Mapping[str, object],
) -> dict[str, object]:
    rotated = nlf._rotate_adult_snapshot_90deg(snap)
    if "adhesion_bonds" in snap:
        rotated["adhesion_bonds"] = [list(b) for b in snap["adhesion_bonds"]]  # type: ignore[union-attr]
    if "adhesion_config" in snap:
        rotated["adhesion_config"] = dict(snap["adhesion_config"])  # type: ignore[arg-type]
    return rotated


# ---------------------------------------------------------------------------
# Adult Cloning & Episode Runners
# ---------------------------------------------------------------------------


def _clone_tactile_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    config: TactileCarryConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    adhesion_config: AdhesionConfig | None,
    field_frame: Literal["world", "body_local"] = "body_local",
    tactile_frame: Literal["world", "body_local"] = "body_local",
    pos_goal: Sequence[float] | None = None,
    drive_off: bool = False,
    axial_only: bool = False,
    strip_adhesion: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_tactile_inputs: bool = False,
    invert_tactile_force: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
) -> _TactileCarryArenaWorld:
    """Clone settled homogeneous adult at rest while separating world max_cells from solver max_cells."""
    eff_adh = None if strip_adhesion else adhesion_config
    adult = _TactileCarryArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=drive_off,
        max_cells=config.max_cells,  # Explicitly 16, separate from physics_config.max_cells (32)!
        physics_config=physics_config,
        homogeneous_mode=True,
        axial_only=axial_only,
        adhesion_config=eff_adh,
        field_sensing=True,
        field_sigma=config.goal_sigma,
        field_source=None,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        field_frame=field_frame,
        bond_signaling=True,
        zero_bond_signals=zero_bond_signals,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame=tactile_frame,
        zero_tactile_inputs=zero_tactile_inputs,
        invert_tactile_force=invert_tactile_force,
        growth_until_interval=config.growth_until_interval,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    adult._recorded_cell_profiles.clear()
    cloned_cells = []
    max_order = -1
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        b_order = int(cell_rec["birth_order"])
        max_order = max(max_order, b_order)
        c_obj = adult._new_cell(
            b_order,
            cell_rec["position"],
            cell_rec["development_position"],
            float(cell_rec["energy"]),
            (0.0, 0.0),
            profile=0,
        )
        c_obj.state[:] = np.asarray(cell_rec["state"], dtype=np.float64)
        c_obj.age = int(cell_rec["age"])
        cloned_cells.append(c_obj)

    adult.cells = list(cloned_cells)
    adult.agent.cells = list(cloned_cells)
    adult._next_birth_order = max_order + 1
    adult.time = int(source_snapshot["time"])  # type: ignore[arg-type]
    adult.physics_steps = int(source_snapshot["physics_steps"])  # type: ignore[arg-type]

    all_bonds = tuple(
        PhysicalBond(str(u), str(v)) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    src_adhesion = frozenset(
        PhysicalBond(str(u), str(v))
        for u, v in source_snapshot.get("adhesion_bonds", ())  # type: ignore[union-attr]
    )
    max_deg = (
        4 if adhesion_config is None else int(adhesion_config.max_bond_degree)
    )
    if strip_adhesion:
        bonds = tuple(b for b in all_bonds if b not in src_adhesion)
        adult._adhesion_bonds = frozenset()
    else:
        bonds = all_bonds
        adult._adhesion_bonds = src_adhesion
    adult._max_bond_degree = max_deg

    hinges = (
        ()
        if axial_only
        else tuple(
            AngularHinge(str(f), str(p), str(s), float(ang))
            for f, p, s, ang in source_snapshot.get("hinges", ())  # type: ignore[union-attr]
        )
    )
    adult.physics_solver = InertialPhysicsSolver(
        bonds, config=physics_config, hinges=hinges, max_bond_degree=max_deg
    )
    adult.set_field_source(pos_goal)
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def _run_tactile_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    ep_spec: TactileEpisodeSpec,
    config: TactileCarryConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    adhesion_config: AdhesionConfig | None,
    mono_deadline: float,
    field_frame: Literal["world", "body_local"] = "body_local",
    tactile_frame: Literal["world", "body_local"] = "body_local",
    angle_shift_deg: float = 0.0,
    clearance_override: float | None = None,
    drive_off: bool = False,
    axial_only: bool = False,
    strip_adhesion: bool = False,
    zero_field_inputs: bool = False,
    zero_tactile_inputs: bool = False,
    invert_tactile_force: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_waveforms: bool = False,
    on_world_created: Callable[[_TactileCarryArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run one 28-input capture-and-carry (or free-swim) episode with exact harness diagnostics."""
    eff_angle = float(ep_spec.goal_angle_deg) + float(angle_shift_deg)
    rad = math.radians(eff_angle)
    u_goal = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    pos_goal = com_origin + float(config.goal_distance) * u_goal

    world = _clone_tactile_adult_at_rest(
        cppn,
        adult_snap,
        config,
        slot_genome=slot_genome,
        physics_config=physics_config,
        adhesion_config=adhesion_config,
        field_frame=field_frame,
        tactile_frame=tactile_frame,
        pos_goal=pos_goal.tolist(),
        drive_off=drive_off,
        axial_only=axial_only,
        strip_adhesion=strip_adhesion,
        zero_field_inputs=zero_field_inputs,
        zero_tactile_inputs=zero_tactile_inputs,
        invert_tactile_force=invert_tactile_force,
        zero_bond_signals=zero_bond_signals,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    if on_world_created is not None:
        on_world_created(world)

    has_object = ep_spec.lat_offset is not None
    passive_bonds_list: list[list[str]] = []
    g_0: float | None = None
    p_prev: np.ndarray | None = None

    if has_object:
        assert ep_spec.lat_offset is not None
        parts, pbonds, _, _ = build_passive_triangle(
            com_origin,
            [c.position for c in world.cells],
            eff_angle,
            float(ep_spec.lat_offset),
            config,
            clearance=clearance_override,
            mass=float(ep_spec.object_mass),
        )
        world.set_passive_objects(parts, pbonds)
        passive_bonds_list = [[b.first, b.second] for b in pbonds]
        p_prev = np.mean([p.position for p in world._passive_particles], axis=0)
        g_0 = min(
            float(np.linalg.norm(c.position - p.position)) - c.radius - p.radius
            for c in world.cells
            for p in world._passive_particles
        )
        expected_min_clr = float(
            config.object_clearance
            if clearance_override is None
            else clearance_override
        )
        if g_0 < expected_min_clr - 1e-9:
            raise RuntimeError(
                f"initial clearance violated for {ep_spec.episode_id}: g_0={g_0} < {expected_min_clr}"
            )

    start_n_cells = len(world.cells)
    start_events_len = len(world.events)
    cell_bonds_set = frozenset(
        b for b in world.physics_solver.bonds if b not in world._passive_bonds
    )
    unbonded_cell_pairs = [
        (i, j)
        for i in range(start_n_cells)
        for j in range(i + 1, start_n_cells)
        if PhysicalBond(world.cells[i].id, world.cells[j].id) not in cell_bonds_set
    ]

    com_start = np.mean([c.position for c in world.cells], axis=0)
    sys_com_start = _system_com(world)
    prev_com = com_start.copy()
    max_sys_com_disp = 0.0
    max_bond_len = 0.0

    carry_progress = 0.0
    min_g = g_0 if g_0 is not None else 0.0
    food_progress = 0.0
    object_contact_intervals = 0
    self_contact_intervals = 0
    tactile_nonzero_intervals = 0
    multi_cell_grip_intervals = 0
    enclosure_angles: list[float] = []
    max_enclosure_deg = 0.0
    near_gap = float(config.carry_near_gap)

    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": com_start.tolist(),
                "passive_positions": [p.position.tolist() for p in world._passive_particles],
                "passive_com": None if p_prev is None else p_prev.tolist(),
                "carry_progress": 0.0,
                "tactile_max_mag": 0.0,
            }
        )

    cmd_hist: list[list[float]] = []
    bend_hist: list[list[float]] = []
    steps = int(config.episode_steps)
    steady_offset = 5 if steps >= 6 else 0
    completed = 0

    try:
        for step_idx in range(steps):
            world.step(deadline=mono_deadline)
            completed = step_idx + 1
            com_now = np.mean([c.position for c in world.cells], axis=0)
            food_progress += float(np.dot(com_now - prev_com, u_goal))
            prev_com = com_now

            sys_now = _system_com(world)
            max_sys_com_disp = max(
                max_sys_com_disp, float(np.linalg.norm(sys_now - sys_com_start))
            )

            snap_now = world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))

            # Harness-only tactile nonzero check from world snapshot / _last_unbonded_repulsion.
            tac_mags = [
                float(np.linalg.norm(c_rec["unbonded_repulsion_force"]))
                for c_rec in snap_now["cells"]
            ]
            step_max_tac = max(tac_mags) if tac_mags else 0.0
            if step_max_tac > 0.0:
                tactile_nonzero_intervals += 1

            # Harness-only geometric self-contact check.
            for ia, ib in unbonded_cell_pairs:
                ca, cb = world.cells[ia], world.cells[ib]
                if float(np.linalg.norm(ca.position - cb.position)) < (ca.radius + cb.radius):
                    self_contact_intervals += 1
                    break

            if has_object:
                assert p_prev is not None
                p_now = np.mean([p.position for p in world._passive_particles], axis=0)
                ds_t = float(np.dot(p_now - p_prev, u_goal))
                cell_positions = [c.position for c in world.cells]
                cell_gaps = [
                    min(
                        float(np.linalg.norm(c.position - p.position))
                        - c.radius
                        - p.radius
                        for p in world._passive_particles
                    )
                    for c in world.cells
                ]
                g_now = min(cell_gaps)
                if g_now < min_g:
                    min_g = g_now
                if g_now < 0.0:
                    object_contact_intervals += 1
                near_mask = [g <= near_gap for g in cell_gaps]
                n_near = sum(1 for flag in near_mask if flag)
                if n_near >= 2:
                    multi_cell_grip_intervals += 1
                    ang_deg = _enclosure_angle_deg(cell_positions, near_mask, p_now)
                    enclosure_angles.append(ang_deg)
                    if ang_deg > max_enclosure_deg:
                        max_enclosure_deg = ang_deg
                carry_progress += (
                    (max(ds_t, 0.0) if g_now <= near_gap else 0.0) + min(ds_t, 0.0)
                )
                p_prev = p_now

            if record_waveforms and (step_idx + 1) > steady_offset:
                cmd_hist.append(
                    [float(c["applied_contraction"]) for c in snap_now["cells"]]
                )
                bend_hist.append([float(c["applied_bend"]) for c in snap_now["cells"]])

            if record_frames and (
                (step_idx + 1) % max(1, frame_stride) == 0 or step_idx == steps - 1
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": com_now.tolist(),
                        "passive_positions": [
                            p.position.tolist() for p in world._passive_particles
                        ],
                        "passive_com": None if p_prev is None else p_prev.tolist(),
                        "carry_progress": float(carry_progress),
                        "tactile_max_mag": float(step_max_tac),
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            rec_fail: dict[str, object] = {
                "episode_id": ep_spec.episode_id,
                "status": "ineligible",
                "reason": exc.reason,
                "observed_field_frame": world.field_frame,
                "observed_tactile_frame": world.tactile_frame,
                "observed_tactile_active": not world.zero_tactile_inputs,
                "observed_adhesion_enabled": world.adhesion_config is not None,
                "completed_steps": completed,
                "score": None,
                "carry_progress": None,
                "approach_term": None,
                "food_progress": None,
                "g_0": g_0,
                "min_g": None,
                "object_contact_intervals": int(object_contact_intervals),
                "self_contact_intervals": int(self_contact_intervals),
                "tactile_nonzero_intervals": int(tactile_nonzero_intervals),
                "contact_fraction": None,
                "multi_cell_grip_fraction": None,
                "enclosure_angle_deg": None,
                "max_enclosure_angle_deg": None,
                "com_displacement": None,
                "max_system_com_displacement": float(max_sys_com_disp),
                "max_bond_length": float(max_bond_len),
                "pos_goal": pos_goal.tolist(),
                "passive_bonds": passive_bonds_list,
            }
            if record_frames:
                rec_fail["frames"] = frames
            return rec_fail
        raise

    # Verify zero adult births occurred during the episode.
    adult_births = sum(
        1
        for ev in world.events[start_events_len:]
        if ev.get("event") == "birth" and ev.get("status") == "born"
    )
    if adult_births != 0 or len(world.cells) != start_n_cells:
        raise RuntimeError(
            f"adult birth occurred during episode {ep_spec.episode_id}: "
            f"births={adult_births}, cells {start_n_cells}->{len(world.cells)}"
        )

    com_end = np.mean([c.position for c in world.cells], axis=0)
    com_disp = float(np.linalg.norm(com_end - com_start))
    if has_object:
        assert g_0 is not None and g_0 > 0.0
        approach_term = float(config.approach_weight) * max(
            0.0, 1.0 - max(float(min_g), 0.0) / float(g_0)
        )
        ep_score = float(approach_term + carry_progress)
    else:
        approach_term = 0.0
        ep_score = float(food_progress)

    rec: dict[str, object] = {
        "episode_id": ep_spec.episode_id,
        "status": "eligible",
        "reason": None,
        "observed_field_frame": world.field_frame,
        "observed_tactile_frame": world.tactile_frame,
        "observed_tactile_active": not world.zero_tactile_inputs,
        "observed_adhesion_enabled": world.adhesion_config is not None,
        "completed_steps": completed,
        "score": float(ep_score),
        "carry_progress": float(carry_progress) if has_object else None,
        "approach_term": float(approach_term) if has_object else None,
        "food_progress": float(food_progress),
        "g_0": g_0,
        "min_g": float(min_g) if has_object else None,
        "object_contact_intervals": int(object_contact_intervals),
        "self_contact_intervals": int(self_contact_intervals),
        "tactile_nonzero_intervals": int(tactile_nonzero_intervals),
        "contact_fraction": float(object_contact_intervals / float(steps)),
        "multi_cell_grip_fraction": float(multi_cell_grip_intervals / float(steps)),
        "enclosure_angle_deg": (
            float(np.mean(enclosure_angles)) if enclosure_angles else 0.0
        ),
        "max_enclosure_angle_deg": float(max_enclosure_deg),
        "com_displacement": float(com_disp),
        "max_system_com_displacement": float(max_sys_com_disp),
        "max_bond_length": float(max_bond_len),
        "pos_goal": pos_goal.tolist(),
        "passive_bonds": passive_bonds_list,
    }
    if record_frames:
        rec["frames"] = frames
    if record_waveforms:
        rec["cmd_hist"] = cmd_hist
        rec["bend_hist"] = bend_hist
    return rec


def _run_tactile_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[TactileEpisodeSpec],
    config: TactileCarryConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    adhesion_config: AdhesionConfig | None,
    mono_deadline: float,
    field_frame: Literal["world", "body_local"] = "body_local",
    tactile_frame: Literal["world", "body_local"] = "body_local",
    rotate_90deg: bool = False,
    clearance_override: float | None = None,
    drive_off: bool = False,
    axial_only: bool = False,
    strip_adhesion: bool = False,
    zero_field_inputs: bool = False,
    zero_tactile_inputs: bool = False,
    invert_tactile_force: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_waveforms_first: bool = False,
    on_world_created: Callable[[_TactileCarryArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run a multi-episode carry or free-swim arm and aggregate carry/approach/grip metrics."""
    eff_snap = (
        _rotate_adult_snapshot_90deg_with_adhesion(adult_snap)
        if rotate_90deg
        else adult_snap
    )
    eff_origin = (
        nlf._rot90_vec(com_origin)
        if rotate_90deg
        else np.asarray(com_origin, dtype=np.float64)
    )
    shift_deg = 90.0 if rotate_90deg else 0.0

    episodes: dict[str, dict[str, object]] = {}
    failed_eps: list[str] = []
    failed_reasons: list[str] = []
    scores: list[float] = []
    carries: list[float] = []
    approaches: list[float] = []
    foods: list[float] = []
    contact_fracs: list[float] = []
    grip_fracs: list[float] = []
    encl_angles: list[float] = []
    max_encl_angles: list[float] = []
    sys_disps: list[float] = []
    com_disps: list[float] = []
    obj_contacts: list[int] = []
    self_contacts: list[int] = []
    tac_nz_counts: list[int] = []

    for idx, sp in enumerate(specs):
        rec = _run_tactile_episode(
            cppn,
            eff_snap,
            eff_origin,
            sp,
            config,
            slot_genome=slot_genome,
            physics_config=physics_config,
            adhesion_config=adhesion_config,
            mono_deadline=mono_deadline,
            field_frame=field_frame,
            tactile_frame=tactile_frame,
            angle_shift_deg=shift_deg,
            clearance_override=clearance_override,
            drive_off=drive_off,
            axial_only=axial_only,
            strip_adhesion=strip_adhesion,
            zero_field_inputs=zero_field_inputs,
            zero_tactile_inputs=zero_tactile_inputs,
            invert_tactile_force=invert_tactile_force,
            zero_bond_signals=zero_bond_signals,
            frozen_contraction_commands=frozen_contraction_commands,
            frozen_bend_commands=frozen_bend_commands,
            record_frames=record_frames,
            frame_stride=frame_stride,
            record_waveforms=(record_waveforms_first and idx == 0),
            on_world_created=on_world_created,
        )
        episodes[sp.episode_id] = rec
        obj_contacts.append(int(rec["object_contact_intervals"]))  # type: ignore[arg-type]
        self_contacts.append(int(rec["self_contact_intervals"]))  # type: ignore[arg-type]
        tac_nz_counts.append(int(rec["tactile_nonzero_intervals"]))  # type: ignore[arg-type]
        if rec["status"] != "eligible":
            failed_eps.append(sp.episode_id)
            failed_reasons.append(str(rec["reason"]))
        else:
            scores.append(float(rec["score"]))  # type: ignore[arg-type]
            foods.append(float(rec["food_progress"]))  # type: ignore[arg-type]
            if rec["carry_progress"] is not None:
                carries.append(float(rec["carry_progress"]))  # type: ignore[arg-type]
            if rec["approach_term"] is not None:
                approaches.append(float(rec["approach_term"]))  # type: ignore[arg-type]
            contact_fracs.append(float(rec["contact_fraction"]))  # type: ignore[arg-type]
            grip_fracs.append(float(rec["multi_cell_grip_fraction"]))  # type: ignore[arg-type]
            encl_angles.append(float(rec["enclosure_angle_deg"]))  # type: ignore[arg-type]
            max_encl_angles.append(float(rec["max_enclosure_angle_deg"]))  # type: ignore[arg-type]
            sys_disps.append(float(rec["max_system_com_displacement"]))  # type: ignore[arg-type]
            com_disps.append(float(rec["com_displacement"]))  # type: ignore[arg-type]

    all_elig = not failed_eps
    return {
        "status": "eligible" if all_elig else "ineligible",
        "reason": None if all_elig else failed_reasons[0],
        "observed_field_frame": field_frame,
        "observed_tactile_frame": tactile_frame,
        "observed_tactile_active": not zero_tactile_inputs,
        "observed_adhesion_enabled": (not strip_adhesion) and (adhesion_config is not None),
        "failed_episodes": failed_eps,
        "failed_reasons": failed_reasons,
        "episode_ids": [sp.episode_id for sp in specs],
        "episode_scores": {sp.episode_id: episodes[sp.episode_id]["score"] for sp in specs},
        "episode_carries": {
            sp.episode_id: episodes[sp.episode_id]["carry_progress"] for sp in specs
        },
        "all_scores": scores if all_elig else [],
        "all_carries": carries if all_elig else [],
        "mean_score": float(np.mean(scores)) if (all_elig and scores) else None,
        "min_score": float(min(scores)) if (all_elig and scores) else None,
        "mean_carry_progress": float(np.mean(carries)) if (all_elig and carries) else None,
        "min_carry_progress": float(min(carries)) if (all_elig and carries) else None,
        "max_abs_carry_progress": (
            float(max(abs(x) for x in carries)) if (all_elig and carries) else None
        ),
        "mean_approach_term": float(np.mean(approaches)) if (all_elig and approaches) else None,
        "mean_food_progress": float(np.mean(foods)) if (all_elig and foods) else None,
        "mean_contact_fraction": (
            float(np.mean(contact_fracs)) if (all_elig and contact_fracs) else None
        ),
        "mean_multi_cell_grip_fraction": (
            float(np.mean(grip_fracs)) if (all_elig and grip_fracs) else None
        ),
        "mean_enclosure_angle_deg": (
            float(np.mean(encl_angles)) if (all_elig and encl_angles) else None
        ),
        "max_enclosure_angle_deg": (
            float(max(max_encl_angles)) if (all_elig and max_encl_angles) else None
        ),
        "total_object_contact_intervals": int(sum(obj_contacts)),
        "all_episodes_contacted": bool(all_elig and all(c > 0 for c in obj_contacts)),
        "total_self_contact_intervals": int(sum(self_contacts)),
        "total_tactile_nonzero_intervals": int(sum(tac_nz_counts)),
        "mean_com_displacement": float(np.mean(com_disps)) if (all_elig and com_disps) else None,
        "max_system_com_displacement": (
            float(max(sys_disps)) if (all_elig and sys_disps) else None
        ),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, 15-Arm Unified Champion Battery & Strict Classifier
# ---------------------------------------------------------------------------


def evaluate_tactile_carry_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: TactileCarryConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Develop t=0..55 (growth<=35, settle 35..55), then run 4 tactile capture-and-carry episodes."""
    cppn = genome.to_cppn()
    phys = build_tactile_physics_config(config)
    adh_cfg = config.adhesion_config_for_condition()
    z_tac = config.zero_tactile_inputs
    mono_deadline = (
        time.monotonic() + config.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(config.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    diff_loci = int(slot_genome.differing_loci_from_default())
    p0_loci = int(nt._profile0_active_differing_loci(slot_genome))
    ep_order = [sp.episode_id for sp in TRAIN_CARRY_SPECS]

    dev_world = _TactileCarryArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=config.max_cells,  # World cap = 16, solver cap = 32
        physics_config=phys,
        homogeneous_mode=True,
        axial_only=False,
        adhesion_config=adh_cfg,
        field_sensing=True,
        field_sigma=config.goal_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame="body_local",
        zero_tactile_inputs=z_tac,
        growth_until_interval=config.growth_until_interval,
    )

    prefix_steps = 0
    max_bond_len = 0.0
    try:
        for _ in range(config.settle_until_interval):
            dev_world.step(deadline=mono_deadline)
            prefix_steps += 1
            diag = dev_world.last_completed_snapshot.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            morph_inelig = _tactile_morphology_metrics(dev_world.snapshot(), dev_world.events)
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "observed_field_frame": dev_world.field_frame,
                "observed_tactile_frame": dev_world.tactile_frame,
                "observed_tactile_active": not dev_world.zero_tactile_inputs,
                "observed_adhesion_enabled": dev_world.adhesion_config is not None,
                "episode_ids": ep_order,
                "episode_steps": int(config.episode_steps),
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "training_score": None,
                "mean_carry_progress": None,
                "min_carry_progress": None,
                "mean_approach_term": None,
                "episode_scores": {k: None for k in ep_order},
                "episode_carries": {k: None for k in ep_order},
                "mean_contact_fraction": None,
                "mean_multi_cell_grip_fraction": None,
                "mean_enclosure_angle_deg": None,
                "total_object_contact_intervals": 0,
                "total_self_contact_intervals": 0,
                "total_tactile_nonzero_intervals": 0,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": diff_loci,
                "profile0_active_loci": p0_loci,
                "max_bond_length": float(max_bond_len),
                **morph_inelig,
            }
        raise

    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _tactile_morphology_metrics(adult_snap, dev_world.events)

    arm_res = _run_tactile_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_CARRY_SPECS,
        config,
        slot_genome=slot_genome,
        physics_config=phys,
        adhesion_config=adh_cfg,
        mono_deadline=mono_deadline,
        zero_tactile_inputs=z_tac,
        record_waveforms_first=True,
    )
    ep_map = arm_res["episodes"]
    assert isinstance(ep_map, Mapping)
    for k in ep_order:
        max_bond_len = max(max_bond_len, float(ep_map[k]["max_bond_length"]))  # type: ignore[arg-type]

    if arm_res["status"] != "eligible":
        return {
            "status": "ineligible",
            "reason": str(arm_res["reason"]),
            "observed_field_frame": dev_world.field_frame,
            "observed_tactile_frame": dev_world.tactile_frame,
            "observed_tactile_active": not dev_world.zero_tactile_inputs,
            "observed_adhesion_enabled": dev_world.adhesion_config is not None,
            "episode_ids": ep_order,
            "episode_steps": int(config.episode_steps),
            "failed_stage": "episode",
            "failed_episodes": list(arm_res["failed_episodes"]),  # type: ignore[arg-type]
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "completed_prefix_intervals": int(prefix_steps),
            "training_score": None,
            "mean_carry_progress": None,
            "min_carry_progress": None,
            "mean_approach_term": None,
            "episode_scores": dict(arm_res["episode_scores"]),  # type: ignore[arg-type]
            "episode_carries": dict(arm_res["episode_carries"]),  # type: ignore[arg-type]
            "mean_contact_fraction": None,
            "mean_multi_cell_grip_fraction": None,
            "mean_enclosure_angle_deg": None,
            "total_object_contact_intervals": int(arm_res["total_object_contact_intervals"]),  # type: ignore[arg-type]
            "total_self_contact_intervals": int(arm_res["total_self_contact_intervals"]),  # type: ignore[arg-type]
            "total_tactile_nonzero_intervals": int(arm_res["total_tactile_nonzero_intervals"]),  # type: ignore[arg-type]
            "command_sign_flips": None,
            "command_max_ptp": None,
            "bend_sign_flips": None,
            "bend_max_ptp": None,
            "has_oscillating_cell": None,
            "differing_slot_loci": diff_loci,
            "profile0_active_loci": p0_loci,
            "max_bond_length": float(max_bond_len),
            **morph,
        }

    first_ep = ep_map[ep_order[0]]
    cmd_hist = first_ep.get("cmd_hist", [])
    bend_hist = first_ep.get("bend_hist", [])
    c_flips, c_ptp = _command_waveform_metrics(cmd_hist)  # type: ignore[arg-type]
    b_flips, b_ptp = _command_waveform_metrics(bend_hist)  # type: ignore[arg-type]
    has_osc = _has_oscillating_cell(cmd_hist) or _has_oscillating_cell(bend_hist)  # type: ignore[arg-type]

    return {
        "status": "eligible",
        "reason": None,
        "observed_field_frame": dev_world.field_frame,
        "observed_tactile_frame": dev_world.tactile_frame,
        "observed_tactile_active": not dev_world.zero_tactile_inputs,
        "observed_adhesion_enabled": dev_world.adhesion_config is not None,
        "episode_ids": ep_order,
        "episode_steps": int(config.episode_steps),
        "failed_stage": None,
        "failed_episodes": [],
        "failed_reasons": [],
        "completed_prefix_intervals": int(prefix_steps),
        "training_score": float(arm_res["mean_score"]),  # type: ignore[arg-type]
        "mean_carry_progress": float(arm_res["mean_carry_progress"]),  # type: ignore[arg-type]
        "min_carry_progress": float(arm_res["min_carry_progress"]),  # type: ignore[arg-type]
        "mean_approach_term": float(arm_res["mean_approach_term"]),  # type: ignore[arg-type]
        "episode_scores": dict(arm_res["episode_scores"]),  # type: ignore[arg-type]
        "episode_carries": dict(arm_res["episode_carries"]),  # type: ignore[arg-type]
        "mean_contact_fraction": float(arm_res["mean_contact_fraction"]),  # type: ignore[arg-type]
        "mean_multi_cell_grip_fraction": float(arm_res["mean_multi_cell_grip_fraction"]),  # type: ignore[arg-type]
        "mean_enclosure_angle_deg": float(arm_res["mean_enclosure_angle_deg"]),  # type: ignore[arg-type]
        "total_object_contact_intervals": int(arm_res["total_object_contact_intervals"]),  # type: ignore[arg-type]
        "total_self_contact_intervals": int(arm_res["total_self_contact_intervals"]),  # type: ignore[arg-type]
        "total_tactile_nonzero_intervals": int(arm_res["total_tactile_nonzero_intervals"]),  # type: ignore[arg-type]
        "command_sign_flips": int(c_flips),
        "command_max_ptp": float(c_ptp),
        "bend_sign_flips": int(b_flips),
        "bend_max_ptp": float(b_ptp),
        "has_oscillating_cell": bool(has_osc),
        "differing_slot_loci": diff_loci,
        "profile0_active_loci": p0_loci,
        "max_bond_length": float(max_bond_len),
        **morph,
    }


def classify_tactile_carry_champion(battery: Mapping[str, object]) -> dict[str, object]:
    """Strict Slice 12 v2.1 classifier evaluated strictly on pure carry_progress (NO approach_term)."""
    shared_non_iso_failures = 0
    total_failures = 0
    for arm_name in ALL_BATTERY_ARM_NAMES:
        arm_doc = battery[arm_name]
        assert isinstance(arm_doc, Mapping)
        st = str(arm_doc.get("status"))
        if st in ("not_applicable", "skipped_no_adhesion"):
            continue
        if st != "eligible":
            total_failures += 1
            if arm_name != "train_adult_iso":
                shared_non_iso_failures += 1

    tr = battery["train_carry_4ep"]
    tac_abl = battery["tactile_ablated"]
    tac_inv = battery["tactile_inverted"]
    ortho = battery["heldout_ortho_carry_4ep"]
    frozen = battery["adult_frozen_drive"]
    iso = battery["train_adult_iso"]
    assert (
        isinstance(tr, Mapping)
        and isinstance(tac_abl, Mapping)
        and isinstance(tac_inv, Mapping)
        and isinstance(ortho, Mapping)
        and isinstance(frozen, Mapping)
        and isinstance(iso, Mapping)
    )

    live_mean = nlc._opt_float(tr.get("mean_carry_progress"))
    live_min = nlc._opt_float(tr.get("min_carry_progress"))
    abl_mean = nlc._opt_float(tac_abl.get("mean_carry_progress"))
    inv_mean = nlc._opt_float(tac_inv.get("mean_carry_progress"))
    ortho_mean = nlc._opt_float(ortho.get("mean_carry_progress"))
    frozen_max_abs = nlc._opt_float(frozen.get("max_abs_carry_progress"))
    iso_disp = nlc._opt_float(iso.get("max_system_com_displacement"))

    gain_over_abl = (
        None if (live_mean is None or abl_mean is None) else float(live_mean - abl_mean)
    )
    gain_over_inv = (
        None if (live_mean is None or inv_mean is None) else float(live_mean - inv_mean)
    )
    rel_gain_over_abl = (
        None
        if (gain_over_abl is None or abl_mean is None)
        else (float("inf") if abl_mean <= 0.0 else float(gain_over_abl / abl_mean))
    )
    iso_ok = bool(
        iso.get("status") == "eligible" and iso_disp is not None and iso_disp <= 1e-12
    )
    frozen_ok = bool(frozen_max_abs is not None and frozen_max_abs <= 1e-9)

    if shared_non_iso_failures > 0:
        return {
            "shared_non_iso_failures": shared_non_iso_failures,
            "total_battery_physics_failures": total_failures,
            "tactile_gain_over_ablated": gain_over_abl,
            "tactile_gain_over_inverted": gain_over_inv,
            "tactile_rel_gain_over_ablated": (
                None if (rel_gain_over_abl is None or not math.isfinite(rel_gain_over_abl)) else rel_gain_over_abl
            ),
            "iso_eligible_and_conserved": iso_ok,
            "frozen_drive_zero": frozen_ok,
            "is_tactile_guided_carrier": False,
            "is_tactile_responsive_pusher": False,
            "is_blind_or_field_only_pusher": False,
            "summary_label": "battery_failed",
        }

    is_guided = bool(
        live_mean is not None
        and live_min is not None
        and abl_mean is not None
        and gain_over_abl is not None
        and gain_over_inv is not None
        and ortho_mean is not None
        and live_mean >= 0.40
        and live_min >= 0.15
        and gain_over_abl >= 0.15
        and (abl_mean <= 0.0 or live_mean >= 1.20 * abl_mean)
        and gain_over_inv >= 0.15
        and ortho_mean >= 0.15
        and frozen_ok
        and iso_ok
    )
    is_responsive = bool(
        live_mean is not None
        and gain_over_abl is not None
        and gain_over_inv is not None
        and live_mean >= 0.30
        and (gain_over_abl >= 0.10 or gain_over_inv >= 0.15)
    )
    is_blind_pusher = bool(live_mean is not None and live_mean >= 0.25 and not is_responsive)

    if is_guided:
        label = "tactile_guided_carrier"
    elif is_responsive:
        label = "tactile_responsive_pusher"
    elif is_blind_pusher:
        label = "blind_or_field_only_pusher"
    else:
        label = "non_carrier"

    return {
        "shared_non_iso_failures": 0,
        "total_battery_physics_failures": total_failures,
        "tactile_gain_over_ablated": gain_over_abl,
        "tactile_gain_over_inverted": gain_over_inv,
        "tactile_rel_gain_over_ablated": (
            None if (rel_gain_over_abl is None or not math.isfinite(rel_gain_over_abl)) else rel_gain_over_abl
        ),
        "iso_eligible_and_conserved": iso_ok,
        "frozen_drive_zero": frozen_ok,
        "is_tactile_guided_carrier": is_guided,
        "is_tactile_responsive_pusher": is_responsive,
        "is_blind_or_field_only_pusher": is_blind_pusher,
        "summary_label": label,
    }


def run_tactile_carry_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: TactileCarryConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 2,
) -> dict[str, object]:
    """Run the unified 15-arm Slice 12 champion battery."""
    cppn = genome.to_cppn()
    base_phys = build_tactile_physics_config(config)
    iso_phys = build_tactile_physics_config(
        config, bond_normal_drag=0.0, quadratic_drag=0.0
    )
    adh_cfg = config.adhesion_config_for_condition()
    base_z_tac = config.zero_tactile_inputs

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        return time.monotonic() + min(
            config.rollout_timeout_seconds, cppn_runner._remaining(deadline)
        )

    dev_world = _TactileCarryArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=base_phys.dt,
        max_cells=config.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        adhesion_config=adh_cfg,
        field_sensing=True,
        field_sigma=config.goal_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame="body_local",
        zero_tactile_inputs=base_z_tac,
        growth_until_interval=config.growth_until_interval,
    )
    dl_dev = _mono_dl()
    for _ in range(config.settle_until_interval):
        dev_world.step(deadline=dl_dev)
    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _tactile_morphology_metrics(adult_snap, dev_world.events)
    frozen_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]
    }
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]}
    has_hinges = len(adult_snap.get("hinges", ())) > 0
    has_adhesion = int(morph["adhesion_bond_count"]) > 0

    spec_lookup: dict[str, tuple[TactileEpisodeSpec, ...]] = {
        "train_carry": TRAIN_CARRY_SPECS,
        "heldout_ortho": HELDOUT_ORTHO_CARRY_SPECS,
        "heldout_wide": HELDOUT_WIDE_OFFSET_SPECS,
        "heldout_heavy": HELDOUT_HEAVY_OBJ_SPECS,
        "free_swim": NO_OBJECT_FREE_SWIM_SPECS,
    }

    arms_out: dict[str, dict[str, object]] = {}
    for arm_spec in BATTERY_ARM_SPECS:
        eff_z_tac = True if arm_spec.force_zero_tactile else base_z_tac
        if arm_spec.kind == "dev_default_interpreter":
            arms_out[arm_spec.name] = evaluate_tactile_carry_candidate(
                genome, InterpreterGenome.default(), config, deadline=deadline
            )
            continue
        if arm_spec.axial_only and not has_hinges:
            arms_out[arm_spec.name] = {
                "status": "not_applicable",
                "reason": "zero_hinges",
                "observed_field_frame": "body_local",
                "observed_tactile_frame": "body_local",
                "observed_tactile_active": not eff_z_tac,
                "observed_adhesion_enabled": adh_cfg is not None,
                "mean_carry_progress": None,
                "mean_score": None,
            }
            continue
        if arm_spec.strip_adhesion and not has_adhesion:
            arms_out[arm_spec.name] = {
                "status": "skipped_no_adhesion",
                "reason": "zero_adhesion_bonds",
                "observed_field_frame": "body_local",
                "observed_tactile_frame": "body_local",
                "observed_tactile_active": not eff_z_tac,
                "observed_adhesion_enabled": False,
                "mean_carry_progress": None,
                "mean_score": None,
            }
            continue

        assert arm_spec.spec_key is not None
        arms_out[arm_spec.name] = _run_tactile_arm(
            cppn,
            adult_snap,
            com55,
            spec_lookup[arm_spec.spec_key],
            config,
            slot_genome=slot_genome,
            physics_config=iso_phys if arm_spec.use_iso_physics else base_phys,
            adhesion_config=adh_cfg,
            mono_deadline=_mono_dl(),
            axial_only=arm_spec.axial_only,
            strip_adhesion=arm_spec.strip_adhesion,
            zero_field_inputs=arm_spec.zero_field_inputs,
            zero_tactile_inputs=eff_z_tac,
            invert_tactile_force=arm_spec.invert_tactile_force,
            zero_bond_signals=arm_spec.zero_bond_signals,
            frozen_contraction_commands=(
                frozen_c if arm_spec.use_frozen_drive else None
            ),
            frozen_bend_commands=frozen_b if arm_spec.use_frozen_drive else None,
            record_frames=arm_spec.record_frames,
            frame_stride=frame_stride,
        )

    battery: dict[str, object] = {
        "schema_version": 1,
        "condition": config.condition,
        "use_adhesion": config.use_adhesion,
        "zero_tactile_inputs": base_z_tac,
        "observed_field_frame": dev_world.field_frame,
        "observed_tactile_frame": dev_world.tactile_frame,
        "observed_tactile_active": not dev_world.zero_tactile_inputs,
        "observed_adhesion_enabled": dev_world.adhesion_config is not None,
        "training_score_formula": "mean_4ep_approach_term_plus_carry_progress",
        "homogeneous_mode": True,
        "settle_until_interval": config.settle_until_interval,
        "episode_steps": config.episode_steps,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        "profile0_active_loci": int(nt._profile0_active_differing_loci(slot_genome)),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "adhesion_bonds": adult_snap.get("adhesion_bonds", []),
        "hinges": adult_snap["hinges"],
        **arms_out,
    }
    cls_doc = classify_tactile_carry_champion(battery)
    battery["classification"] = cls_doc
    battery.update(cls_doc)
    return battery


# ---------------------------------------------------------------------------
# Part A: Pure 28-Input Body-Local Tactile Carriers (ZERO inputs 6..13 edges)
# ---------------------------------------------------------------------------


def _part_a_tactile_carry_cppn() -> CPPNGenome:
    """11-cell symmetric body-local tactile-guided carrier (28 inputs -> outputs 28..39).

    ZERO edges from world-frame inputs 6..13.
    - Uses Field A g_par (19) & g_perp (20) for low-amplitude approach cruise toward Goal A.
    - Upon contacting the laterally offset passive triangle, F_par (26) latches state[3]
      to switch the traveling wave from low cruise (0.14) to high-thrust carry (6.0), while
      F_perp (27) steers the body laterally into the object's lane (+6.0->state[2], +8.0->bend).
    - Under tactile_ablated, the body remains in low cruise and glides off the side.
    - Under tactile_inverted, negative F_par suppresses thrust and inverted F_perp steers away.
    """
    half_len = 5
    theta = 0.60
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    cruise = 0.14
    boost = 6.0
    nodes = (
        NodeGene(28, "tanh", 0.10),       # state[0] oscillator
        NodeGene(29, "tanh", 0.0),        # state[1] oscillator
        NodeGene(30, "tanh", 0.0),        # state[2] bonded-neighbor wave + F_perp DC relay
        NodeGene(31, "tanh", 0.0),        # state[3] leaky tactile F_par memory
        NodeGene(32, "identity", 0.0),    # bud_gate
        NodeGene(33, "tanh", 0.0),        # bud_dx
        NodeGene(34, "identity", 0.0),    # bud_dy
        NodeGene(35, "tanh", 0.0),        # contraction
        NodeGene(36, "identity", 1.0),    # logit P0
        NodeGene(37, "identity", 0.0),    # logit P1
        NodeGene(38, "identity", 0.0),    # logit P2
        NodeGene(39, "tanh", 0.0),        # bend
        # Symmetric 11-cell development (dev_x in [-5..+5])
        NodeGene(40, "tanh", 6.0 * (half_len - 0.5)),
        NodeGene(41, "tanh", 6.0 * (half_len - 0.5)),
        NodeGene(42, "gaussian", 0.0),                   # center (dev_x == 0)
        NodeGene(43, "tanh", 0.0),                       # sign(dev_x)
        NodeGene(44, "gaussian", -4.0 * half_len),       # +5 tip
        NodeGene(45, "gaussian", 4.0 * half_len),        # -5 tip
        # Wave-direction gate & non-saturating upstream relay selection
        NodeGene(55, "tanh", 0.0),
        NodeGene(56, "tanh", -6.0),
        NodeGene(57, "tanh", 6.0),
        NodeGene(58, "tanh", -6.0),
        NodeGene(59, "tanh", 6.0),
        NodeGene(60, "identity", 0.0),
        # Endpoint pacemaker vs interior relay into state[2] (30)
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "tanh", 0.0),
        NodeGene(64, "tanh", 0.0),
        # Monotonic tactile amplitude gates from state[3] (input 5)
        NodeGene(70, "tanh", -1.4),       # high-thrust boost gate (active only for s3 > +0.5)
        NodeGene(71, "gaussian", -0.45),
        NodeGene(72, "gaussian", 0.45),
        NodeGene(73, "tanh", 1.4),        # cruise enable gate (suppressed for s3 < -0.5 on INV)
        NodeGene(74, "gaussian", -0.35),
        NodeGene(75, "gaussian", 0.35),
    )
    conns = (
        # 2D oscillator
        ConnectionGene(2, 28, r * ct),
        ConnectionGene(3, 28, -r * st),
        ConnectionGene(2, 29, r * st),
        ConnectionGene(3, 29, r * ct),
        # Symmetric 11-cell chain growth
        ConnectionGene(0, 40, -6.0),
        ConnectionGene(0, 41, 6.0),
        ConnectionGene(40, 32, 0.5),
        ConnectionGene(41, 32, 0.5),
        ConnectionGene(15, 32, -2.0),
        ConnectionGene(0, 42, 4.0),
        ConnectionGene(0, 43, 6.0),
        ConnectionGene(42, 33, 3.0),
        ConnectionGene(14, 33, -6.0),
        ConnectionGene(43, 33, 12.0),
        ConnectionGene(0, 44, 4.0),
        ConnectionGene(0, 45, 4.0),
        # Leaky tactile F_par memory in state[3] (31)
        ConnectionGene(5, 31, 1.65),
        ConnectionGene(26, 31, 20.0),
        # Wave-direction gate from Field A g_par (19)
        ConnectionGene(19, 55, 25.0),
        # Non-saturating upstream neighbor selection (sig0=21, sig1=22)
        ConnectionGene(21, 56, 0.60),
        ConnectionGene(55, 56, 6.0),
        ConnectionGene(21, 57, 0.60),
        ConnectionGene(55, 57, -6.0),
        ConnectionGene(22, 58, 0.60),
        ConnectionGene(55, 58, -6.0),
        ConnectionGene(22, 59, 0.60),
        ConnectionGene(55, 59, 6.0),
        ConnectionGene(56, 60, 0.80),
        ConnectionGene(57, 60, 0.80),
        ConnectionGene(58, 60, 0.80),
        ConnectionGene(59, 60, 0.80),
        # Monotonic tactile gates
        ConnectionGene(5, 70, 3.5),
        ConnectionGene(2, 71, 0.70),
        ConnectionGene(70, 71, -0.45),
        ConnectionGene(2, 72, 0.70),
        ConnectionGene(70, 72, 0.45),
        ConnectionGene(5, 73, 3.5),
        ConnectionGene(2, 74, 0.70),
        ConnectionGene(73, 74, -0.35),
        ConnectionGene(2, 75, 0.70),
        ConnectionGene(73, 75, 0.35),
        # Endpoint pacemaker (cruise + tactile boost)
        ConnectionGene(74, 61, cruise),
        ConnectionGene(75, 61, -cruise),
        ConnectionGene(71, 61, boost),
        ConnectionGene(72, 61, -boost),
        ConnectionGene(44, 61, 6.0),
        ConnectionGene(45, 61, 6.0),
        ConnectionGene(74, 62, cruise),
        ConnectionGene(75, 62, -cruise),
        ConnectionGene(71, 62, boost),
        ConnectionGene(72, 62, -boost),
        ConnectionGene(44, 62, -6.0),
        ConnectionGene(45, 62, -6.0),
        ConnectionGene(61, 30, 1.0),
        ConnectionGene(62, 30, 1.0),
        # Non-saturating interior relay + whole-body F_perp lateral tracking
        ConnectionGene(60, 63, 0.60),
        ConnectionGene(44, 63, 6.0),
        ConnectionGene(45, 63, 6.0),
        ConnectionGene(60, 64, 0.60),
        ConnectionGene(44, 64, -6.0),
        ConnectionGene(45, 64, -6.0),
        ConnectionGene(63, 30, 1.00),
        ConnectionGene(64, 30, 1.00),
        ConnectionGene(27, 30, 6.0),
        # Bend (39): traveling wave + Field A alignment + tactile F_perp centering
        ConnectionGene(60, 39, 3.5),
        ConnectionGene(20, 39, -0.45),
        ConnectionGene(27, 39, 8.0),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _part_a_adhered_tactile_cppn() -> CPPNGenome:
    """11-cell 2D adhered Part A body (9-cell spine + 2 central dorsal adhesion triangles)."""
    spine_half = 4
    theta = 0.60
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    cruise = 0.16
    boost = 6.0
    nodes = (
        NodeGene(28, "tanh", 0.10),
        NodeGene(29, "tanh", 0.0),
        NodeGene(30, "tanh", 0.0),
        NodeGene(31, "tanh", 0.0),
        NodeGene(32, "identity", -1.0),
        NodeGene(33, "tanh", 0.0),
        NodeGene(34, "identity", 1.732),
        NodeGene(35, "tanh", 0.0),
        NodeGene(36, "identity", 1.0),
        NodeGene(37, "identity", 0.0),
        NodeGene(38, "identity", 0.0),
        NodeGene(39, "tanh", 0.0),
        NodeGene(40, "tanh", 6.0 * (spine_half - 0.5)),
        NodeGene(41, "tanh", 6.0 * (spine_half - 0.5)),
        NodeGene(42, "gaussian", 0.0),
        NodeGene(43, "tanh", 0.0),
        NodeGene(44, "gaussian", -4.0 * spine_half),
        NodeGene(45, "gaussian", 4.0 * spine_half),
        NodeGene(46, "gaussian", 0.0),
        NodeGene(48, "tanh", -14.0),
        NodeGene(49, "tanh", -22.0),
        NodeGene(55, "tanh", 0.0),
        NodeGene(56, "tanh", -6.0),
        NodeGene(57, "tanh", 6.0),
        NodeGene(58, "tanh", -6.0),
        NodeGene(59, "tanh", 6.0),
        NodeGene(60, "identity", 0.0),
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "tanh", 0.0),
        NodeGene(64, "tanh", 0.0),
        NodeGene(70, "tanh", -1.4),
        NodeGene(71, "gaussian", -0.45),
        NodeGene(72, "gaussian", 0.45),
        NodeGene(73, "tanh", 1.4),
        NodeGene(74, "gaussian", -0.35),
        NodeGene(75, "gaussian", 0.35),
    )
    conns = (
        ConnectionGene(2, 28, r * ct),
        ConnectionGene(3, 28, -r * st),
        ConnectionGene(2, 29, r * st),
        ConnectionGene(3, 29, r * ct),
        ConnectionGene(0, 40, -6.0),
        ConnectionGene(0, 41, 6.0),
        ConnectionGene(1, 46, 3.0),
        ConnectionGene(0, 42, 4.0),
        ConnectionGene(0, 43, 6.0),
        ConnectionGene(0, 44, 4.0),
        ConnectionGene(0, 45, 4.0),
        ConnectionGene(40, 32, 0.5),
        ConnectionGene(41, 32, 0.5),
        ConnectionGene(46, 32, 1.0),
        ConnectionGene(15, 32, -2.0),
        ConnectionGene(42, 32, 4.0),
        ConnectionGene(17, 32, -4.0),
        ConnectionGene(42, 48, 10.0),
        ConnectionGene(15, 48, 10.0),
        ConnectionGene(16, 48, -10.0),
        ConnectionGene(42, 49, 10.0),
        ConnectionGene(15, 49, 10.0),
        ConnectionGene(16, 49, 10.0),
        ConnectionGene(17, 49, -10.0),
        ConnectionGene(42, 33, 3.0),
        ConnectionGene(14, 33, -6.0),
        ConnectionGene(43, 33, 12.0),
        ConnectionGene(48, 33, 3.0),
        ConnectionGene(49, 33, -3.0),
        ConnectionGene(48, 34, 0.866),
        ConnectionGene(49, 34, 0.866),
        ConnectionGene(5, 31, 1.65),
        ConnectionGene(26, 31, 20.0),
        ConnectionGene(19, 55, 25.0),
        ConnectionGene(21, 56, 0.60),
        ConnectionGene(55, 56, 6.0),
        ConnectionGene(21, 57, 0.60),
        ConnectionGene(55, 57, -6.0),
        ConnectionGene(22, 58, 0.60),
        ConnectionGene(55, 58, -6.0),
        ConnectionGene(22, 59, 0.60),
        ConnectionGene(55, 59, 6.0),
        ConnectionGene(56, 60, 0.80),
        ConnectionGene(57, 60, 0.80),
        ConnectionGene(58, 60, 0.80),
        ConnectionGene(59, 60, 0.80),
        ConnectionGene(5, 70, 3.5),
        ConnectionGene(2, 71, 0.70),
        ConnectionGene(70, 71, -0.45),
        ConnectionGene(2, 72, 0.70),
        ConnectionGene(70, 72, 0.45),
        ConnectionGene(5, 73, 3.5),
        ConnectionGene(2, 74, 0.70),
        ConnectionGene(73, 74, -0.35),
        ConnectionGene(2, 75, 0.70),
        ConnectionGene(73, 75, 0.35),
        ConnectionGene(74, 61, cruise),
        ConnectionGene(75, 61, -cruise),
        ConnectionGene(71, 61, boost),
        ConnectionGene(72, 61, -boost),
        ConnectionGene(44, 61, 6.0),
        ConnectionGene(45, 61, 6.0),
        ConnectionGene(74, 62, cruise),
        ConnectionGene(75, 62, -cruise),
        ConnectionGene(71, 62, boost),
        ConnectionGene(72, 62, -boost),
        ConnectionGene(44, 62, -6.0),
        ConnectionGene(45, 62, -6.0),
        ConnectionGene(61, 30, 1.0),
        ConnectionGene(62, 30, 1.0),
        ConnectionGene(60, 63, 0.60),
        ConnectionGene(44, 63, 6.0),
        ConnectionGene(45, 63, 6.0),
        ConnectionGene(60, 64, 0.60),
        ConnectionGene(44, 64, -6.0),
        ConnectionGene(45, 64, -6.0),
        ConnectionGene(63, 30, 1.00),
        ConnectionGene(64, 30, 1.00),
        ConnectionGene(27, 30, 6.0),
        ConnectionGene(60, 39, 3.5),
        ConnectionGene(20, 39, -0.50),
        ConnectionGene(27, 39, 8.0),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _timing_16cell_adhered_cppn() -> CPPNGenome:
    """16-cell 2D adhered body CPPN for worst-case fast-path & wall-time benchmarking."""
    theta = 1.15
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(28, "tanh", 0.25),
        NodeGene(29, "tanh", 0.0),
        NodeGene(30, "tanh", 0.0),
        NodeGene(31, "identity", 0.0),
        NodeGene(32, "identity", 1.0),
        NodeGene(33, "identity", 0.1),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "tanh", 0.0),
        NodeGene(36, "identity", 1.0),
        NodeGene(37, "identity", 0.0),
        NodeGene(38, "identity", 0.0),
        NodeGene(39, "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, 28, r * ct),
        ConnectionGene(3, 28, -r * st),
        ConnectionGene(2, 29, r * st),
        ConnectionGene(3, 29, r * ct),
        ConnectionGene(2, 33, 1.0),
        ConnectionGene(3, 34, 1.0),
        ConnectionGene(2, 39, 0.8),
        ConnectionGene(3, 35, 0.3),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def measure_16cell_adhered_timing(
    config: TactileCarryConfig, *, deadline: float | None = None
) -> dict[str, object]:
    """Benchmark 16-cell adhered body + 3 passive particles on full 55 + 4*220 path."""
    cppn = _timing_16cell_adhered_cppn()
    slots = InterpreterGenome.default()
    phys = build_tactile_physics_config(config)
    adh_cfg = AdhesionConfig(config.adhesion_radius, config.max_bond_degree)
    mono_dl = (
        time.monotonic() + config.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(config.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    t0 = time.perf_counter()
    dev = _TactileCarryArenaWorld(
        cppn,
        slot_genome=slots,
        seed=config.rollout_seed,
        physics_dt=phys.dt,
        max_cells=config.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        adhesion_config=adh_cfg,
        field_sensing=True,
        field_sigma=config.goal_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame="body_local",
        growth_until_interval=config.growth_until_interval,
    )
    for _ in range(config.settle_until_interval):
        dev.step(deadline=mono_dl)
    prefix_fast = int(dev._fast_physics_intervals)
    snap55 = dev.snapshot()
    com55 = np.mean([c.position for c in dev.cells], axis=0)
    morph = _tactile_morphology_metrics(snap55, dev.events)

    captured: list[_TactileCarryArenaWorld] = []
    arm = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        config,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=adh_cfg,
        mono_deadline=mono_dl,
        on_world_created=captured.append,
    )
    elapsed = time.perf_counter() - t0
    ep_fast = [int(w._fast_physics_intervals) for w in captured]
    expected_ep = [int(config.episode_steps)] * len(TRAIN_CARRY_SPECS)
    planned_evals = config.population_size * (config.generations + 1)
    optimistic_trial_s = elapsed * float(planned_evals)
    pessimistic_trial_s = optimistic_trial_s * _CONTENTION_FACTOR
    margin_3x_ok = pessimistic_trial_s * 3.0 <= config.trial_timeout_seconds
    all_fast = (
        arm["status"] == "eligible"
        and int(morph["final_cells"]) == config.max_cells
        and int(morph["adhesion_bond_count"]) > 0
        and prefix_fast == config.settle_until_interval
        and ep_fast == expected_ep
    )
    return {
        "status": str(arm["status"]),
        "final_cells": int(morph["final_cells"]),
        "adhesion_bond_count": int(morph["adhesion_bond_count"]),
        "prefix_fast_physics_intervals": prefix_fast,
        "expected_prefix_intervals": int(config.settle_until_interval),
        "episode_fast_physics_intervals": ep_fast,
        "expected_episode_intervals": expected_ep,
        "all_intervals_fast_path": bool(all_fast),
        "single_candidate_elapsed_seconds": float(elapsed),
        "planned_evals_per_trial": int(planned_evals),
        "optimistic_trial_seconds": float(optimistic_trial_s),
        "contention_factor": _CONTENTION_FACTOR,
        "pessimistic_trial_seconds": float(pessimistic_trial_s),
        "pessimistic_trial_3x_seconds": float(pessimistic_trial_s * 3.0),
        "trial_timeout_seconds": float(config.trial_timeout_seconds),
        "trial_timeout_3x_margin_ok": bool(margin_3x_ok),
    }


def _probe_gen0_contact_distribution(
    config: TactileCarryConfig, *, deadline: float | None = None
) -> dict[str, object]:
    """Record gen-0 60-genome (3 seeds x 20 genomes) contact & approach_term distribution."""
    slots = InterpreterGenome.default()
    approaches: list[float] = []
    carries: list[float] = []
    contact_counts: list[int] = []
    eligible = 0
    ineligible = 0
    n_with_contact = 0
    n_with_pos_carry = 0
    n_with_pos_approach = 0
    for seed in ALL_SEEDS:
        cfg_s = replace(config, seed=seed, condition="tactile_adhesion")
        pop, _ = build_initial_tactile_population(cfg_s)
        for g in pop:
            ev = evaluate_tactile_carry_candidate(g, slots, cfg_s, deadline=deadline)
            if ev["status"] != "eligible":
                ineligible += 1
                continue
            eligible += 1
            ap = float(ev["mean_approach_term"])  # type: ignore[arg-type]
            cp = float(ev["mean_carry_progress"])  # type: ignore[arg-type]
            oc = int(ev["total_object_contact_intervals"])  # type: ignore[arg-type]
            approaches.append(ap)
            carries.append(cp)
            contact_counts.append(oc)
            if oc > 0:
                n_with_contact += 1
            if cp > 0.0:
                n_with_pos_carry += 1
            if ap > 1e-6:
                n_with_pos_approach += 1
    return {
        "total_genomes": eligible + ineligible,
        "eligible_count": eligible,
        "ineligible_count": ineligible,
        "genomes_with_object_contact": n_with_contact,
        "genomes_with_positive_approach": n_with_pos_approach,
        "genomes_with_positive_carry": n_with_pos_carry,
        "approach_term_mean": float(np.mean(approaches)) if approaches else None,
        "approach_term_median": float(np.median(approaches)) if approaches else None,
        "approach_term_max": float(max(approaches)) if approaches else None,
        "carry_progress_mean": float(np.mean(carries)) if carries else None,
        "carry_progress_max": float(max(carries)) if carries else None,
        "contact_intervals_max": int(max(contact_counts)) if contact_counts else 0,
    }


# ---------------------------------------------------------------------------
# Visualization: 4-Panel GIF + Keyframe, Part A PNG, Suite Comparison PNG
# ---------------------------------------------------------------------------


def _save_4panel_tactile_carry_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    bonds: Sequence[Sequence[str]],
    adhesion_bonds: Sequence[Sequence[str]],
    panel_entries: Sequence[tuple[str, Mapping[str, object]]],
    com_origin: Sequence[float],
    label_prefix: str,
    fps: int = 6,
    keyframe_png_path: Path | None = None,
) -> None:
    """Render 4-panel capture-and-carry GIF (all 4 training episodes) + keyframe PNG."""
    if len(panel_entries) != 4:
        raise ValueError(f"expected exactly 4 panel entries, got {len(panel_entries)}")
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    adh_set = {PhysicalBond(str(u), str(v)) for u, v in adhesion_bonds}
    origin = np.asarray(com_origin, dtype=np.float64)
    n_frames = max(len(ep["frames"]) for _, ep in panel_entries)  # type: ignore[index]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 11.2))
    panel_artists = []

    for ax, (panel_title, ep_doc) in zip(axes.flat, panel_entries):
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_cell_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        all_obj_pts = np.asarray(
            [f["passive_positions"] for f in frames_list], dtype=np.float64
        )
        obj_com_pts = np.asarray(
            [f["passive_com"] for f in frames_list], dtype=np.float64
        )
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        pos_goal = ep_doc.get("pos_goal")

        xs = [
            origin[0],
            *all_cell_pts[:, :, 0].ravel(),
            *all_obj_pts[:, :, 0].ravel(),
        ]
        ys = [
            origin[1],
            *all_cell_pts[:, :, 1].ravel(),
            *all_obj_pts[:, :, 1].ravel(),
        ]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        half = max(0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), 4.0) + 1.1
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x (cell diameters)", fontsize=8.5)
        ax.set_ylabel("y (cell diameters)", fontsize=8.5)

        # Goal direction arrow / marker
        if pos_goal is not None:
            gx, gy = float(pos_goal[0]), float(pos_goal[1])  # type: ignore[index]
            dir_v = np.array([gx - origin[0], gy - origin[1]], dtype=np.float64)
            dn = float(np.linalg.norm(dir_v))
            if dn > 1e-9:
                u = dir_v / dn
                ax.annotate(
                    "",
                    xy=(cx + 0.78 * half * u[0], cy + 0.78 * half * u[1]),
                    xytext=(cx + 0.52 * half * u[0], cy + 0.52 * half * u[1]),
                    arrowprops={"arrowstyle": "->", "color": _GOAL_COLOR, "lw": 2.2},
                    zorder=4,
                )
            if abs(gx - cx) <= half and abs(gy - cy) <= half:
                ax.scatter([gx], [gy], color=_GOAL_COLOR, marker="*", s=160, zorder=5)

        ax.scatter([origin[0]], [origin[1]], color="black", marker="+", s=65, zorder=4)
        # Initial passive COM ghost marker
        ax.scatter(
            [obj_com_pts[0, 0]],
            [obj_com_pts[0, 1]],
            color=_OBJ_COLOR,
            marker="x",
            s=60,
            alpha=0.6,
            zorder=4,
        )
        (cell_trail,) = ax.plot(
            [], [], color="#3a86ff", linewidth=1.6, alpha=0.65, zorder=3
        )
        (obj_trail,) = ax.plot(
            [], [], color=_OBJ_COLOR, linewidth=2.2, alpha=0.90, zorder=4
        )
        bond_lines = []
        for b in bonds:
            is_adh = PhysicalBond(str(b[0]), str(b[1])) in adh_set
            (ln,) = ax.plot(
                [],
                [],
                color=_ADHESION_COLOR if is_adh else _BOND_COLOR,
                linewidth=2.3 if is_adh else 1.8,
                linestyle="--" if is_adh else "-",
                zorder=6,
            )
            bond_lines.append(ln)
        obj_bond_lines = [
            ax.plot([], [], color=_OBJ_BOND_COLOR, linewidth=2.2, zorder=6)[0]
            for _ in range(3)
        ]
        cell_colors = [
            _HEAD_COLOR if i == 0 else _CELL_COLOR for i in range(len(cell_ids))
        ]
        cell_scat = ax.scatter(
            all_cell_pts[0, :, 0],
            all_cell_pts[0, :, 1],
            s=85,
            c=cell_colors,
            edgecolors="black",
            linewidths=0.6,
            zorder=7,
        )
        obj_scat = ax.scatter(
            all_obj_pts[0, :, 0],
            all_obj_pts[0, :, 1],
            s=75,
            c=_OBJ_COLOR,
            edgecolors="black",
            linewidths=0.7,
            zorder=8,
        )
        stat_txt = ax.text(
            0.02,
            0.97,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.86},
            zorder=9,
        )
        cp_val = ep_doc.get("carry_progress")
        cp_str = "n/a" if cp_val is None else f"{float(cp_val):+.2f}"  # type: ignore[arg-type]
        ax.set_title(f"{panel_title}  (carry={cp_str})", fontsize=9.1)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                obj_com_pts,
                ep_doc,
                cell_trail,
                obj_trail,
                bond_lines,
                obj_bond_lines,
                cell_scat,
                obj_scat,
                stat_txt,
            )
        )

    fig.suptitle(label_prefix, fontsize=10.2, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    tri_pairs = ((0, 1), (1, 2), (2, 0))

    def update(frame_idx: int):
        artists = []
        for (
            frames_list,
            com_pts,
            obj_com_pts,
            ep_doc,
            cell_trail,
            obj_trail,
            bond_lines,
            obj_bond_lines,
            cell_scat,
            obj_scat,
            stat_txt,
        ) in panel_artists:
            fi = min(frame_idx, len(frames_list) - 1)
            fr = frames_list[fi]
            c_pts = np.asarray(fr["positions"], dtype=np.float64)
            o_pts = np.asarray(fr["passive_positions"], dtype=np.float64)
            cell_trail.set_data(com_pts[: fi + 1, 0], com_pts[: fi + 1, 1])
            obj_trail.set_data(obj_com_pts[: fi + 1, 0], obj_com_pts[: fi + 1, 1])
            for ln, b in zip(bond_lines, bonds):
                i0, i1 = idx_map[str(b[0])], idx_map[str(b[1])]
                ln.set_data([c_pts[i0, 0], c_pts[i1, 0]], [c_pts[i0, 1], c_pts[i1, 1]])
            for ln, (oa, ob) in zip(obj_bond_lines, tri_pairs):
                ln.set_data([o_pts[oa, 0], o_pts[ob, 0]], [o_pts[oa, 1], o_pts[ob, 1]])
            cell_scat.set_offsets(c_pts)
            obj_scat.set_offsets(o_pts)
            info = (
                f"t={fr['interval']}  carry={float(fr['carry_progress']):+.2f}\n"
                f"max|F_tac|={float(fr['tactile_max_mag']):.2f}  "
                f"grip={float(ep_doc.get('multi_cell_grip_fraction') or 0.0):.2f}"
            )
            stat_txt.set_text(info)
            artists.extend(
                [
                    cell_trail,
                    obj_trail,
                    *bond_lines,
                    *obj_bond_lines,
                    cell_scat,
                    obj_scat,
                    stat_txt,
                ]
            )
        return artists

    try:
        anim = animation.FuncAnimation(
            fig, update, frames=n_frames, interval=int(1000 / max(1, fps)), blit=False
        )
        anim.save(path, writer=animation.PillowWriter(fps=fps))
        if keyframe_png_path is not None:
            update(max(0, n_frames - 1))
            fig.savefig(keyframe_png_path, dpi=130)
    finally:
        plt.close(fig)


def _plot_part_a_mechanism(path: Path, summary: Mapping[str, object]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.6))
    ax_bar, ax_ep, ax_gen0 = axes

    tr = summary["train_live"]
    abl = summary["tactile_ablated"]
    inv = summary["tactile_inverted"]
    rot = summary["rotation_90deg_invariance"]
    adh = summary["adhered_part_a"]
    assert (
        isinstance(tr, Mapping)
        and isinstance(abl, Mapping)
        and isinstance(inv, Mapping)
        and isinstance(rot, Mapping)
        and isinstance(adh, Mapping)
    )

    items = (
        ("Live\nmean\n>=0.65", tr["mean_carry_progress"], "tab:blue"),
        ("Live\nmin\n>=0.50", tr["min_carry_progress"], "#1d3557"),
        ("Tactile\nablated", abl["mean_carry_progress"], "gray"),
        ("Gain vs\nabl\n>=0.25", summary["live_minus_abl_carry"], "seagreen"),
        ("Tactile\ninverted", inv["mean_carry_progress"], "firebrick"),
        ("Gain vs\ninv\n>=0.40", summary["live_minus_inv_carry"], "darkorange"),
        ("2D Adh\ncarry\n>0", adh["mean_carry_progress"], _ADHESION_COLOR),
        ("Rot90\nlocal\n<=1e-6", rot["body_local_max_abs_carry_diff"], "teal"),
        ("Rot90\nworld\n>=0.15", rot["world_max_abs_carry_diff"], "purple"),
    )
    xi = np.arange(len(items))
    vals = [0.0 if v is None else float(v) for _, v, _ in items]  # type: ignore[arg-type]
    ax_bar.bar(xi, vals, color=[c for _, _, c in items], width=0.65)
    for x_p, (_, raw_v, _), val in zip(xi, items, vals):
        lbl = "FAIL" if raw_v is None else (f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.2f}")
        ax_bar.text(x_p, val + 0.025, lbl, ha="center", va="bottom", fontsize=7.0)
    ax_bar.axhline(0.0, color="black", linewidth=0.8)
    ax_bar.set_xticks(xi, [x[0] for x in items], fontsize=7.1)
    ax_bar.set_ylabel("Pure carry_progress / diff")
    ax_bar.set_title(
        f"Part A Gates (all_passed={summary['all_passed']}, relpos_edges=0)",
        fontsize=9.3,
    )
    ax_bar.grid(True, alpha=0.25, axis="y")

    # Panel 2: Per-episode carry Live vs Ablated vs Inverted
    ep_ids = [sp.episode_id for sp in TRAIN_CARRY_SPECS]
    xe = np.arange(len(ep_ids))
    w = 0.25
    ax_ep.bar(
        xe - w,
        [float(tr["episode_carries"][k] or 0.0) for k in ep_ids],  # type: ignore[index]
        width=w,
        color="tab:blue",
        label="Live tactile",
    )
    ax_ep.bar(
        xe,
        [float(abl["episode_carries"][k] or 0.0) for k in ep_ids],  # type: ignore[index]
        width=w,
        color="gray",
        label="Tactile ablated",
    )
    ax_ep.bar(
        xe + w,
        [float(inv["episode_carries"][k] or 0.0) for k in ep_ids],  # type: ignore[index]
        width=w,
        color="firebrick",
        label="Tactile inverted",
    )
    ax_ep.axhline(0.50, color="tab:blue", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_ep.set_xticks(xe, ["E +0.80", "E -0.80", "W +0.80", "W -0.80"], fontsize=8.2)
    ax_ep.set_ylabel("Pure carry_progress (cells)")
    ax_ep.set_title("Per-Episode Tactile Carry Causal Separation", fontsize=9.3)
    ax_ep.legend(fontsize=7.6)
    ax_ep.grid(True, alpha=0.25, axis="y")

    # Panel 3: 16-cell wall-time margin & Gen-0 60-genome contact summary
    g0 = summary["gen0_contact_distribution"]
    t16 = summary["timing_16cell_adhered"]
    assert isinstance(g0, Mapping) and isinstance(t16, Mapping)
    txt = (
        f"16-Cell Adhered + 3 Passive Benchmark:\n"
        f"  cells={t16['final_cells']}, adhesion_bonds={t16['adhesion_bond_count']}\n"
        f"  fast_path: prefix={t16['prefix_fast_physics_intervals']}/{t16['expected_prefix_intervals']}, "
        f"eps={t16['episode_fast_physics_intervals']}\n"
        f"  1 cand = {t16['single_candidate_elapsed_seconds']:.3f}s\n"
        f"  proj 520x1.5 = {t16['pessimistic_trial_seconds']:.1f}s "
        f"(3x = {t16['pessimistic_trial_3x_seconds']:.1f}s vs {t16['trial_timeout_seconds']:.0f}s)\n\n"
        f"Gen-0 60-Genome Distribution (clr=0.25, off=+-0.80):\n"
        f"  eligible = {g0['eligible_count']}/{g0['total_genomes']}\n"
        f"  with object contact = {g0['genomes_with_object_contact']}\n"
        f"  with approach > 0   = {g0['genomes_with_positive_approach']}\n"
        f"  with carry > 0      = {g0['genomes_with_positive_carry']}\n"
        f"  approach mean/max   = {g0['approach_term_mean'] or 0.0:.4f} / {g0['approach_term_max'] or 0.0:.4f}\n"
        f"  carry mean/max      = {g0['carry_progress_mean'] or 0.0:.4f} / {g0['carry_progress_max'] or 0.0:.4f}\n\n"
        f"2D Adhered Part A Body:\n"
        f"  cells={adh['final_cells']}, adh_bonds={adh['adhesion_bond_count']}, "
        f"cycles={adh['cycle_count']}\n"
        f"  carry mean={adh['mean_carry_progress']:.4f}, tac_nz={adh['total_tactile_nonzero_intervals']}"
    )
    ax_gen0.axis("off")
    ax_gen0.text(
        0.02,
        0.96,
        txt,
        ha="left",
        va="top",
        fontsize=8.3,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd"},
    )
    ax_gen0.set_title("Timing Margin, 2D Adhesion & Gen-0 Probe", fontsize=9.3)

    fig.suptitle(
        "Slice 12 Part A: Pure 28-Input Body-Local Tactile Capture-and-Carry Gate",
        fontsize=11.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Extended Provenance & Metrics Writer
# ---------------------------------------------------------------------------


_EXTRA_PROVENANCE_PATHS: tuple[Path, ...] = (
    Path("experiments") / "body_observation" / "neat_tactile_carry.py",
    Path("experiments") / "body_observation" / "neat_adhesion_evolution.py",
    Path("experiments") / "body_observation" / "neat_local_frame_chase.py",
    Path("experiments") / "body_observation" / "neat_long_horizon_chase.py",
    Path("experiments") / "body_observation" / "neat_taxis_evolution.py",
    Path("experiments") / "body_observation" / "neat_locomotion.py",
    Path("experiments") / "body_observation" / "parallel_trials.py",
    Path("experiments") / "cppn_diagnostic" / "runner.py",
    Path("simulation") / "bending_organism.py",
    Path("simulation") / "differentiated_organism.py",
    Path("simulation") / "minimal_organism.py",
    Path("simulation") / "physics" / "inertial.py",
    Path("simulation") / "physics" / "repulsion.py",
    Path("simulation") / "fields.py",
    Path("simulation") / "world.py",
    Path("simulation") / "agent.py",
    Path("simulation") / "cell.py",
    Path("simulation") / "policies.py",
)


def _tactile_carry_provenance(deadline: float) -> dict[str, object]:
    prov = nt._provenance(deadline)
    root = Path(__file__).resolve().parents[2]
    existing_paths = {str(s["path"]) for s in prov["sources"]}  # type: ignore[index]
    extra_entries = []
    for rel in _EXTRA_PROVENANCE_PATHS:
        if str(rel) in existing_paths:
            continue
        content = (root / rel).read_text(encoding="utf-8")
        extra_entries.append(
            {
                "path": str(rel),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    sources = [*extra_entries, *prov["sources"]]  # type: ignore[misc]
    return {**prov, "sources": sources}


def _write_tactile_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
    int_cols = {
        "generation",
        "evaluations",
        "eligible_count",
        "ineligible_count",
        "species_count",
        "max_final_cells",
    }
    arrays = {
        name: np.asarray(
            [row[idx] for row in rows],
            dtype=np.int64 if name in int_cols else np.float64,
        )
        for idx, name in enumerate(_METRIC_NAMES)
    }
    write_metrics_csv_npz(out_dir, arrays, header=_METRIC_NAMES)


# ---------------------------------------------------------------------------
# Early Part A Gate Runner
# ---------------------------------------------------------------------------


def run_part_a_diagnostics(
    out_dir: str | Path,
    *,
    config: TactileCarryConfig | None = None,
    include_gen0_probe: bool = True,
    check_wallclock_margin: bool = True,
) -> dict[str, object]:
    """Run formal Slice 12 v2.1 Early Part A Gate BEFORE --pilot (NEVER relaxes thresholds)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = TactileCarryConfig() if config is None else config
    base_phys = build_tactile_physics_config(cfg)
    iso_phys = build_tactile_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_tactile_carry_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + max(cfg.rollout_timeout_seconds * 12.0, 900.0)

    relpos_edges = [c for c in cppn.connections if 6 <= c.source <= 13]

    # Develop primary Part A body (tree, 11 cells)
    dev_world = _TactileCarryArenaWorld(
        cppn,
        slot_genome=default_slots,
        seed=cfg.rollout_seed,
        physics_dt=base_phys.dt,
        max_cells=cfg.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        adhesion_config=None,
        field_sensing=True,
        field_sigma=cfg.goal_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=cfg.tactile_force_scale,
        tactile_frame="body_local",
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=dl)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _tactile_morphology_metrics(snap55, dev_world.events)

    # 1. Live vs tactile_ablated vs tactile_inverted (pure carry_progress!)
    tr_live = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=2,
    )
    tr_abl = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        zero_tactile_inputs=True,
    )
    tr_inv = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        invert_tactile_force=True,
    )

    live_carry = nlc._opt_float(tr_live.get("mean_carry_progress"))
    live_min_carry = nlc._opt_float(tr_live.get("min_carry_progress"))
    abl_carry = nlc._opt_float(tr_abl.get("mean_carry_progress"))
    inv_carry = nlc._opt_float(tr_inv.get("mean_carry_progress"))
    diff_abl = None if (live_carry is None or abl_carry is None) else float(live_carry - abl_carry)
    diff_inv = None if (live_carry is None or inv_carry is None) else float(live_carry - inv_carry)

    # 2. 90-degree rotation invariance (body_local tactile_frame <= 1e-6 vs world breaks >= 0.15)
    rot_loc = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        field_frame="body_local",
        tactile_frame="body_local",
        rotate_90deg=True,
    )
    orig_wld = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        field_frame="body_local",
        tactile_frame="world",
        rotate_90deg=False,
    )
    rot_wld = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=None,
        mono_deadline=dl,
        field_frame="body_local",
        tactile_frame="world",
        rotate_90deg=True,
    )

    def _max_carry_diff(a: Mapping[str, object], b: Mapping[str, object]) -> float | None:
        if a["status"] != "eligible" or b["status"] != "eligible":
            return None
        return float(
            max(
                abs(float(x) - float(y))
                for x, y in zip(a["all_carries"], b["all_carries"])  # type: ignore[arg-type]
            )
        )

    loc_rot_diff = _max_carry_diff(tr_live, rot_loc)
    wld_rot_diff = _max_carry_diff(orig_wld, rot_wld)
    rotation_90deg = {
        "scope_note": (
            "90-deg rotation invariance holds STRICTLY for Part A (ZERO edges from world-frame "
            "inputs 6..13); NEVER claimed for evolved champions."
        ),
        "body_local_max_abs_carry_diff": loc_rot_diff,
        "world_max_abs_carry_diff": wld_rot_diff,
        "checks": {
            "body_local_le_1e_6": bool(loc_rot_diff is not None and loc_rot_diff <= 1e-6),
            "world_breaks_ge_0_15": bool(wld_rot_diff is not None and wld_rot_diff >= 0.15),
        },
    }
    rotation_90deg["passed"] = all(rotation_90deg["checks"].values())  # type: ignore[union-attr]

    # 3. Isotropic COM conservation (at clearance=0.25 AND forced-contact clearance=-0.02)
    adult_iso = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=iso_phys,
        adhesion_config=None,
        mono_deadline=dl,
    )
    forced_iso = _run_tactile_arm(
        cppn,
        snap55,
        com55,
        (TactileEpisodeSpec("forced_east", 0.0, 0.0, "Forced Contact Iso"),),
        cfg,
        slot_genome=default_slots,
        physics_config=iso_phys,
        adhesion_config=None,
        mono_deadline=dl,
        clearance_override=-0.02,
    )

    # 4. 2D Adhesion Part A body check (AdhesionConfig(1.25, 4))
    adh_cppn = _part_a_adhered_tactile_cppn()
    adh_cfg = AdhesionConfig(cfg.adhesion_radius, cfg.max_bond_degree)
    dev_adh = _TactileCarryArenaWorld(
        adh_cppn,
        slot_genome=default_slots,
        seed=cfg.rollout_seed,
        physics_dt=base_phys.dt,
        max_cells=cfg.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        adhesion_config=adh_cfg,
        field_sensing=True,
        field_sigma=cfg.goal_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=cfg.tactile_force_scale,
        tactile_frame="body_local",
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_adh.step(deadline=dl)
    snap_adh = dev_adh.snapshot()
    com_adh = np.mean([c.position for c in dev_adh.cells], axis=0)
    morph_adh = _tactile_morphology_metrics(snap_adh, dev_adh.events)
    adh_live = _run_tactile_arm(
        adh_cppn,
        snap_adh,
        com_adh,
        TRAIN_CARRY_SPECS,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        adhesion_config=adh_cfg,
        mono_deadline=dl,
    )
    adh_summary = {
        **morph_adh,
        "status": adh_live["status"],
        "mean_carry_progress": adh_live["mean_carry_progress"],
        "min_carry_progress": adh_live["min_carry_progress"],
        "episode_carries": adh_live["episode_carries"],
        "total_object_contact_intervals": adh_live["total_object_contact_intervals"],
        "total_tactile_nonzero_intervals": adh_live["total_tactile_nonzero_intervals"],
    }

    # 5. 16-cell adhered + 3 passive timing & fast-path proof
    timing_16 = measure_16cell_adhered_timing(cfg, deadline=dl)

    # 6. Gen-0 60-genome contact & approach_term distribution (descriptive diagnostic)
    gen0_probe = (
        _probe_gen0_contact_distribution(cfg, deadline=dl)
        if include_gen0_probe
        else {
            "total_genomes": 0,
            "eligible_count": 0,
            "ineligible_count": 0,
            "genomes_with_object_contact": 0,
            "genomes_with_positive_approach": 0,
            "genomes_with_positive_carry": 0,
            "approach_term_mean": None,
            "approach_term_median": None,
            "approach_term_max": None,
            "carry_progress_mean": None,
            "carry_progress_max": None,
            "contact_intervals_max": 0,
        }
    )

    checks = {
        "zero_relpos_edges": len(relpos_edges) == 0,
        "train_carry_mean_ge_0_65": bool(live_carry is not None and live_carry >= 0.65),
        "train_carry_min_ge_0_50": bool(live_min_carry is not None and live_min_carry >= 0.50),
        "all_4_eps_object_contact_gt_0": bool(tr_live["all_episodes_contacted"]),
        "live_minus_tactile_abl_ge_0_25": bool(diff_abl is not None and diff_abl >= 0.25),
        "live_minus_tactile_inv_ge_0_40": bool(diff_inv is not None and diff_inv >= 0.40),
        "rotation_90deg_invariance_passed": bool(rotation_90deg["passed"]),
        "adult_iso_eligible_and_com_le_1e_12": bool(
            adult_iso["status"] == "eligible"
            and adult_iso["max_system_com_displacement"] is not None
            and float(adult_iso["max_system_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
        ),
        "forced_contact_iso_contact_and_com_le_1e_12": bool(
            forced_iso["status"] == "eligible"
            and int(forced_iso["total_object_contact_intervals"]) > 0  # type: ignore[arg-type]
            and forced_iso["max_system_com_displacement"] is not None
            and float(forced_iso["max_system_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
        ),
        "adhered_2d_part_a_clean_tactile_and_positive_carry": bool(
            adh_live["status"] == "eligible"
            and int(morph_adh["adhesion_bond_count"]) > 0
            and int(morph_adh["cycle_count"]) > 0
            and int(adh_live["total_tactile_nonzero_intervals"]) > 0  # type: ignore[arg-type]
            and adh_live["mean_carry_progress"] is not None
            and float(adh_live["mean_carry_progress"]) > 0.0  # type: ignore[arg-type]
        ),
        "timing_16cell_fast_path_ok": bool(timing_16["all_intervals_fast_path"]),
        "timing_16cell_3x_margin_ok": bool(timing_16["trial_timeout_3x_margin_ok"]),
    }
    all_passed = all(
        v
        for k, v in checks.items()
        if check_wallclock_margin or k != "timing_16cell_3x_margin_ok"
    )

    prov = _tactile_carry_provenance(time.perf_counter() + 120.0)
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "checks": checks,
        "relpos_input_edges_count": len(relpos_edges),
        "template": asdict(cfg),
        "provenance": prov,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in snap55["cells"]],
        **morph,
        "bonds": snap55["bonds"],
        "adhesion_bonds": snap55.get("adhesion_bonds", []),
        "hinges": snap55["hinges"],
        "live_minus_abl_carry": diff_abl,
        "live_minus_inv_carry": diff_inv,
        "train_live": tr_live,
        "tactile_ablated": tr_abl,
        "tactile_inverted": tr_inv,
        "rotation_90deg_invariance": rotation_90deg,
        "train_adult_iso": adult_iso,
        "forced_contact_iso": forced_iso,
        "adhered_part_a": adh_summary,
        "timing_16cell_adhered": timing_16,
        "gen0_contact_distribution": gen0_probe,
    }
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    _plot_part_a_mechanism(out / "part_a_tactile_carry_mechanism.png", summary)
    tr_eps = tr_live["episodes"]
    assert isinstance(tr_eps, Mapping)
    _save_4panel_tactile_carry_gif(
        out / "part_a_tactile_carry.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        adhesion_bonds=summary["adhesion_bonds"],  # type: ignore[arg-type]
        panel_entries=(
            ("1. East 0 deg (+0.80)", tr_eps["ep0_east_left"]),
            ("2. East 0 deg (-0.80)", tr_eps["ep1_east_right"]),
            ("3. West 180 deg (+0.80)", tr_eps["ep2_west_left"]),
            ("4. West 180 deg (-0.80)", tr_eps["ep3_west_right"]),
        ),
        com_origin=com55.tolist(),
        label_prefix=(
            f"Slice 12 Part A Tactile Carrier "
            f"(live={live_carry or 0.0:+.2f}, abl={abl_carry or 0.0:+.2f}, "
            f"inv={inv_carry or 0.0:+.2f}, passed={all_passed})"
        ),
        fps=6,
        keyframe_png_path=out / "part_a_tactile_carry_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Bounded Trial Runner & Separate-Suite Executor
# ---------------------------------------------------------------------------


def run_tactile_carry_trial(
    config: TactileCarryConfig, out_dir: str | Path
) -> Path:
    """Run one bounded Slice 12 28-input trial + unified 15-arm champion battery."""
    if not isinstance(config, TactileCarryConfig):
        raise ValueError("config must be a TactileCarryConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.trial_timeout_seconds

    status: dict[str, object] = {
        "status": "running",
        "condition": config.condition,
        "observed_field_frame": None,
        "observed_tactile_frame": None,
        "observed_tactile_active": None,
        "observed_adhesion_enabled": None,
        "completed_evaluations": 0,
        "last_completed_generation": None,
        "active_candidate": None,
        "failure": None,
        "elapsed_seconds": 0.0,
        "ablation_elapsed_seconds": 0.0,
    }
    cppn_runner._write_json(out / "status.json", status)

    speciated = True
    planned = config.population_size * (config.generations + 1)
    obs_fframes: set[str] = set()
    obs_tframes: set[str] = set()
    obs_tactive: set[bool] = set()
    obs_adh: set[bool] = set()

    try:
        cppn_runner._remaining(deadline)
        gen0_genomes, tracker = build_initial_tactile_population(config)
        config_doc: dict[str, object] = {
            "schema_version": 1,
            "experiment": "neat_tactile_carry_slice12",
            "condition": config.condition,
            "use_adhesion": config.use_adhesion,
            "zero_tactile_inputs": config.zero_tactile_inputs,
            "observed_field_frame": None,
            "observed_tactile_frame": None,
            "observed_tactile_active": None,
            "observed_adhesion_enabled": None,
            "training_score_formula": "mean_4ep_approach_term_plus_carry_progress",
            "input_size": _INPUT_SIZE,
            "output_size": _OUTPUT_SIZE,
            "output_ids": list(_OUTPUT_IDS),
            "episode_ids": [sp.episode_id for sp in TRAIN_CARRY_SPECS],
            "total_control_intervals_per_candidate": config.total_control_intervals(),
            "max_connections_counts": "enabled",
            "speciation_uses_interpreter": False,
            "approved_budget": config.approved_budget,
            "config": asdict(config),
        }
        cppn_runner._write_json(out / "config.json", config_doc)
        cppn_runner._write_json(
            out / "provenance.json", _tactile_carry_provenance(deadline)
        )

        previous: list[LocomotionCandidate] = []
        prev_slot_genomes: dict[str, InterpreterGenome] = {}
        representatives: tuple[tuple[int, NEATGenome], ...] = ()
        next_species_id = 1
        completed = 0
        metrics: list[tuple[object, ...]] = []
        parent_pools: list[dict[str, object]] = []
        species_rows: list[dict[str, object]] = []
        generation_timings: list[dict[str, object]] = []
        best_overall_key: tuple[float, int, int] | None = None
        best_overall_genome: NEATGenome | None = None
        best_overall_slots: InterpreterGenome | None = None
        best_overall_info: dict[str, object] | None = None

        with (out / "candidates.jsonl").open("w", encoding="utf-8") as stream:
            for generation in range(config.generations + 1):
                gen_t0 = time.perf_counter()
                cppn_runner._remaining(deadline)
                if generation > 0:
                    pool = select_locomotion_parent_pool(
                        previous, config.selected_parents, speciated=speciated
                    )
                    parent_pools.append(
                        {
                            "generation": generation,
                            "parent_ids": [p.candidate_id for p in pool],
                            "parent_scores": [p.displacement for p in pool],
                            "parent_species": [p.species_id for p in pool],
                        }
                    )
                    cppn_runner._write_json(out / "parent_pools.json", parent_pools)
                else:
                    pool = []

                gen_genomes: list[NEATGenome] = []
                gen_slots: list[InterpreterGenome] = []
                pending_records: list[dict[str, object]] = []

                for slot in range(config.population_size):
                    cid = f"g{generation}:i{slot}"
                    status["active_candidate"] = {
                        "candidate_id": cid,
                        "generation": generation,
                        "slot": slot,
                    }
                    cppn_runner._write_json(out / "status.json", status)
                    seeds = {
                        "init": [config.seed, generation, slot, 0],
                        "mate": [config.seed, generation, slot, 1],
                        "crossover": [config.seed, generation, slot, 2],
                        "mutation": [config.seed, generation, slot, 3],
                        "structural": [config.seed, generation, slot, 4],
                        "interpreter": [config.seed, generation, slot, 5],
                    }
                    if generation == 0:
                        genome = gen0_genomes[slot]
                        slot_genome = InterpreterGenome.default()
                        mate_mode = "initial"
                        parent_ids: list[str] = []
                        crossover_rec = None
                        mut_changes: list = []
                        struct_rec = None
                        interp_crossover_rec = None
                        interp_mut_changes: list = []
                    else:
                        mate_rng = cppn_runner._rng(seeds["mate"])
                        do_cross = float(mate_rng.random()) < config.crossover_prob
                        if do_cross:
                            p1 = pool[int(mate_rng.integers(0, len(pool)))]
                            same_sp = [
                                p
                                for p in pool
                                if p.species_id == p1.species_id
                                and p.candidate_id != p1.candidate_id
                            ]
                            diff_sp = [
                                p for p in pool if p.species_id != p1.species_id
                            ]
                            inter = (
                                float(mate_rng.random()) < config.interspecies_mate_prob
                            )
                            if inter and diff_sp:
                                p2 = diff_sp[int(mate_rng.integers(0, len(diff_sp)))]
                                mate_mode = "interspecies_crossover"
                            elif same_sp:
                                p2 = same_sp[int(mate_rng.integers(0, len(same_sp)))]
                                mate_mode = "intraspecies_crossover"
                            else:
                                others = [
                                    p for p in pool if p.candidate_id != p1.candidate_id
                                ]
                                p2 = others[int(mate_rng.integers(0, len(others)))]
                                mate_mode = "fallback_crossover"
                            assert p1.displacement is not None and p2.displacement is not None
                            pref: Literal["first", "second", "equal"] = (
                                "first"
                                if p1.displacement > p2.displacement
                                else (
                                    "second"
                                    if p2.displacement > p1.displacement
                                    else "equal"
                                )
                            )
                            parent_ids = [p1.candidate_id, p2.candidate_id]
                            genome, crossover_rec = crossover(
                                p1.genome,
                                p2.genome,
                                cppn_runner._rng(seeds["crossover"]),
                                preference=pref,
                                max_hidden=config.structural.max_hidden,
                                max_enabled_connections=config.structural.max_connections,
                            )
                            slot_genome, interp_crossover_rec = crossover_interpreter(
                                prev_slot_genomes[p1.candidate_id],
                                prev_slot_genomes[p2.candidate_id],
                                cppn_runner._rng(seeds["interpreter"]),
                            )
                        else:
                            p1 = pool[int(mate_rng.integers(0, len(pool)))]
                            mate_mode = "asexual"
                            parent_ids = [p1.candidate_id]
                            genome = p1.genome.copy()
                            slot_genome = prev_slot_genomes[p1.candidate_id].copy()
                            crossover_rec = None
                            interp_crossover_rec = None

                        genome, mut_changes = genome.mutate(
                            config.mutation, cppn_runner._rng(seeds["mutation"])
                        )
                        genome, struct_rec = genome.mutate_structure(
                            config.structural,
                            cppn_runner._rng(seeds["structural"]),
                            tracker,
                        )
                        slot_genome, interp_mut_changes = slot_genome.mutate(
                            config.slot_mutation_prob,
                            cppn_runner._rng([*seeds["interpreter"], 1]),
                        )

                    eval_res = evaluate_tactile_carry_candidate(
                        genome, slot_genome, config, deadline=deadline
                    )
                    obs_fframes.add(str(eval_res["observed_field_frame"]))
                    obs_tframes.add(str(eval_res["observed_tactile_frame"]))
                    obs_tactive.add(bool(eval_res["observed_tactile_active"]))
                    obs_adh.add(bool(eval_res["observed_adhesion_enabled"]))
                    gen_genomes.append(genome)
                    gen_slots.append(slot_genome)
                    pending_records.append(
                        {
                            "candidate_id": cid,
                            "generation": generation,
                            "slot": slot,
                            "selection_used_species": speciated,
                            "mate_mode": mate_mode,
                            "parent_ids": parent_ids,
                            "rng_seeds": seeds,
                            "crossover": crossover_rec,
                            "mutations": [asdict(ch) for ch in mut_changes],
                            "structural_mutation": struct_rec,
                            "interpreter_crossover": interp_crossover_rec,
                            "interpreter_mutations": interp_mut_changes,
                            "genotype": genome.to_dict(),
                            "interpreter_genotype": slot_genome.to_dict(),
                            "evaluation": eval_res,
                        }
                    )
                    completed += 1
                    status["completed_evaluations"] = completed
                    cppn_runner._remaining(deadline)

                sp_result = speciate(
                    gen_genomes,
                    config.compatibility,
                    representatives=representatives,
                    next_species_id=next_species_id,
                )
                current: list[LocomotionCandidate] = []
                next_slot_map: dict[str, InterpreterGenome] = {}
                for slot, rec in enumerate(pending_records):
                    sid = sp_result.assignments[slot]
                    ev = rec["evaluation"]  # type: ignore[assignment]
                    ordered_rec = {
                        "candidate_id": rec["candidate_id"],
                        "generation": rec["generation"],
                        "slot": rec["slot"],
                        "species_id": sid,
                        "selection_used_species": rec["selection_used_species"],
                        "mate_mode": rec["mate_mode"],
                        "parent_ids": rec["parent_ids"],
                        "rng_seeds": rec["rng_seeds"],
                        "crossover": rec["crossover"],
                        "mutations": rec["mutations"],
                        "structural_mutation": rec["structural_mutation"],
                        "interpreter_crossover": rec["interpreter_crossover"],
                        "interpreter_mutations": rec["interpreter_mutations"],
                        "genotype": rec["genotype"],
                        "interpreter_genotype": rec["interpreter_genotype"],
                        **ev,
                    }
                    stream.write(json.dumps(ordered_rec, allow_nan=False) + "\n")
                    cid_str = str(rec["candidate_id"])
                    next_slot_map[cid_str] = gen_slots[slot]
                    cand_obj = LocomotionCandidate(
                        cid_str,
                        slot,
                        gen_genomes[slot],
                        ev["status"],
                        ev["reason"],
                        ev["training_score"],
                        sid,
                    )
                    current.append(cand_obj)
                    if cand_obj.status == "eligible":
                        assert cand_obj.displacement is not None
                        cand_key = (-cand_obj.displacement, generation, slot)
                        if best_overall_key is None or cand_key < best_overall_key:
                            best_overall_key = cand_key
                            best_overall_genome = gen_genomes[slot]
                            best_overall_slots = gen_slots[slot]
                            best_overall_info = dict(ordered_rec)
                stream.flush()

                elig_scores = [
                    float(c.displacement)
                    for c in current
                    if c.status == "eligible" and c.displacement is not None
                ]
                if not elig_scores:
                    raise LocomotionSelectionFailure("all_ineligible")

                representatives = update_locomotion_representatives(current, sp_result)
                next_species_id = sp_result.next_species_id

                for sp in sorted(sp_result.species, key=attrgetter("species_id")):
                    sp_members = [current[idx] for idx in sp.member_indices]
                    sp_elig = [
                        float(m.displacement)
                        for m in sp_members
                        if m.status == "eligible" and m.displacement is not None
                    ]
                    species_rows.append(
                        {
                            "generation": generation,
                            "species_id": sp.species_id,
                            "size": len(sp_members),
                            "eligible_count": len(sp_elig),
                            "max_training_score": max(sp_elig) if sp_elig else "",
                            "median_training_score": (
                                float(np.median(sp_elig)) if sp_elig else ""
                            ),
                        }
                    )

                elig_evs = [
                    r["evaluation"]
                    for r in pending_records
                    if r["evaluation"]["status"] == "eligible"  # type: ignore[index]
                ]
                elig_carries = [float(e["mean_carry_progress"]) for e in elig_evs]  # type: ignore[index]
                all_evs = [r["evaluation"] for r in pending_records]
                metrics.append(
                    (
                        generation,
                        completed,
                        len(elig_scores),
                        config.population_size - len(elig_scores),
                        float(max(elig_scores)),
                        float(np.median(elig_scores)),
                        float(max(elig_carries)),
                        float(np.median(elig_carries)),
                        len(sp_result.species),
                        float(np.mean([int(e["final_cells"]) for e in all_evs])),  # type: ignore[index]
                        int(max(int(e["final_cells"]) for e in all_evs)),  # type: ignore[index]
                        float(np.mean([int(e["hinges"]) for e in all_evs])),  # type: ignore[index]
                        float(np.mean([int(e["adhesion_bond_count"]) for e in all_evs])),  # type: ignore[index]
                        float(np.mean([int(e["cycle_count"]) for e in all_evs])),  # type: ignore[index]
                        float(np.mean([float(e["mean_contact_fraction"]) for e in elig_evs])),  # type: ignore[index]
                        float(np.mean([float(e["mean_multi_cell_grip_fraction"]) for e in elig_evs])),  # type: ignore[index]
                        float(np.mean([int(e["differing_slot_loci"]) for e in all_evs])),  # type: ignore[index]
                        float(np.mean([int(e["profile0_active_loci"]) for e in all_evs])),  # type: ignore[index]
                    )
                )
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": time.perf_counter() - gen_t0,
                        "eligible_count": len(elig_scores),
                        "max_training_score": float(max(elig_scores)),
                        "max_carry_progress": float(max(elig_carries)),
                    }
                )
                _write_tactile_metrics(out, metrics)
                _write_csv(out / "species_summary.csv", species_rows)
                cppn_runner._write_json(out / "tracker.json", tracker.to_dict())
                cppn_runner._write_json(
                    out / "generation_timings.json", generation_timings
                )
                previous = current
                prev_slot_genomes = next_slot_map
                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)

        _require(
            obs_fframes == {"body_local"}
            and obs_tframes == {"body_local"}
            and obs_tactive == {config.tactile_active}
            and obs_adh == {config.use_adhesion},
            "runtime observed config mismatch across trial evaluations",
        )
        assert (
            best_overall_genome is not None
            and best_overall_slots is not None
            and best_overall_info is not None
        )
        status["active_candidate"] = {"phase": "champion_battery"}
        cppn_runner._write_json(out / "status.json", status)
        ab_t0 = time.perf_counter()
        battery = run_tactile_carry_champion_battery(
            best_overall_genome, best_overall_slots, config, deadline=deadline
        )
        ab_elapsed = time.perf_counter() - ab_t0
        battery["champion_id"] = best_overall_info["candidate_id"]
        battery["champion_generation"] = best_overall_info["generation"]
        battery["champion_slot"] = best_overall_info["slot"]
        battery["champion_training_score"] = best_overall_info["training_score"]
        battery["champion_carry_progress"] = best_overall_info["mean_carry_progress"]
        battery["champion_genotype"] = best_overall_genome.to_dict()
        cppn_runner._write_json(out / "champion_battery.json", battery)

        config_doc["observed_field_frame"] = "body_local"
        config_doc["observed_tactile_frame"] = "body_local"
        config_doc["observed_tactile_active"] = config.tactile_active
        config_doc["observed_adhesion_enabled"] = config.use_adhesion
        cppn_runner._write_json(out / "config.json", config_doc)

        status["status"] = "completed"
        status["observed_field_frame"] = "body_local"
        status["observed_tactile_frame"] = "body_local"
        status["observed_tactile_active"] = config.tactile_active
        status["observed_adhesion_enabled"] = config.use_adhesion
        status["active_candidate"] = None
        status["completed_evaluations"] = planned
        status["elapsed_seconds"] = time.perf_counter() - started
        status["ablation_elapsed_seconds"] = ab_elapsed
        cppn_runner._write_json(out / "status.json", status)
    except nt._SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {
            "exception": failure_exception_name(exc),
            "message": str(exc),
        }
        cppn_runner._write_json(out / "status.json", status)
        raise
    return out


def execute_tactile_carry_suite(
    suite_dir: str | Path,
    *,
    seeds: Sequence[int],
    conditions: Sequence[TactileCondition] = TACTILE_CONDITIONS,
    template: TactileCarryConfig | None = None,
    suite_timeout_seconds: float | None = None,
    max_workers: int = 3,
    suite_role: Literal["pilot", "production"] = "pilot",
) -> Path:
    """Execute trials into a fresh suite directory via parallel_trials.run_suite_trials."""
    seeds_t = nt._seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(TACTILE_CONDITIONS)
        and len(cond_tuple) == len(TACTILE_CONDITIONS),
        "conditions must be a permutation of TACTILE_CONDITIONS",
    )
    template = TactileCarryConfig() if template is None else template
    eff_suite_timeout = (
        template.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    if (
        not isinstance(max_workers, Integral)
        or isinstance(max_workers, bool)
        or int(max_workers) < 1
    ):
        raise ValueError("max_workers must be an integer >= 1")

    root = Path(suite_dir)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + eff_suite_timeout
    total_trials = len(REPLICATES) * len(cond_tuple) * len(seeds_t)
    expected_role_seeds = (
        PILOT_SEEDS if suite_role == "pilot" else PRODUCTION_REMAINING_SEEDS
    )

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "suite_role": suite_role,
        "status": "running",
        "template": asdict(template),
        "seeds": list(seeds_t),
        "conditions": list(TACTILE_CONDITIONS),
        "execution_condition_order": list(cond_tuple),
        "replicates": list(REPLICATES),
        "suite_timeout_seconds": eff_suite_timeout,
        "max_workers": int(max_workers),
        "cpu_count": os.cpu_count(),
        "approved_budget": (
            seeds_t == expected_role_seeds and template.approved_budget
        ),
        "completed_trials": 0,
        "total_trials": total_trials,
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    cppn_runner._write_json(root / "suite.json", manifest)

    try:
        manifest["provenance"] = _tactile_carry_provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        tasks: list[SuiteTrialTask] = []
        for replicate in REPLICATES:
            for seed in seeds_t:
                for cond in cond_tuple:
                    out = root / replicate / cond / f"seed_{seed}"
                    tasks.append(
                        SuiteTrialTask(
                            label=str(out.relative_to(root)),
                            out_dir=out,
                            config=replace(template, seed=seed, condition=cond),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_tactile_carry",
            worker_func="run_tactile_carry_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=eff_suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_tactile_carry_trial,  # type: ignore[arg-type]
        )

        manifest["active_trial"] = None
        manifest["active_trials"] = []
        manifest["status"] = "trials_completed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        cppn_runner._write_json(root / "suite.json", manifest)
    except nt._SUITE_ERRORS as exc:
        manifest["active_trial"] = None
        manifest["active_trials"] = []
        manifest["status"] = "failed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        manifest["failure"] = {
            "exception": failure_exception_name(exc),
            "message": str(exc),
        }
        cppn_runner._write_json(root / "suite.json", manifest)
        raise
    return root


# ---------------------------------------------------------------------------
# Loader, Replay Verifier, Pilot Gate, Production & Unified Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoadedTactileTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path,
    expected_cfg: TactileCarryConfig,
    suite_prov: Mapping[str, object],
) -> _LoadedTactileTrial:
    status = _read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    _require(
        status["status"] == "completed"
        and status["observed_field_frame"] == "body_local"
        and status["observed_tactile_frame"] == "body_local"
        and status["observed_tactile_active"] is expected_cfg.tactile_active
        and status["observed_adhesion_enabled"] is expected_cfg.use_adhesion
        and status["failure"] is None
        and status["active_candidate"] is None
        and status["completed_evaluations"] == planned
        and status["last_completed_generation"] == expected_cfg.generations,
        f"{path}: incomplete trial or observed config mismatch",
    )
    cfg_doc = _read_json(path / "config.json")
    saved_cfg = _config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_tactile_carry_slice12"
        and cfg_doc["condition"] == expected_cfg.condition
        and cfg_doc["use_adhesion"] is expected_cfg.use_adhesion
        and cfg_doc["zero_tactile_inputs"] is expected_cfg.zero_tactile_inputs
        and cfg_doc["input_size"] == _INPUT_SIZE
        and cfg_doc["output_size"] == _OUTPUT_SIZE
        and replace(
            saved_cfg,
            trial_timeout_seconds=expected_cfg.trial_timeout_seconds,
            suite_timeout_seconds=expected_cfg.suite_timeout_seconds,
            compare_timeout_seconds=expected_cfg.compare_timeout_seconds,
        )
        == expected_cfg,
        f"{path}: config mismatch",
    )
    trial_prov = _provenance_identity(_read_json(path / "provenance.json"))
    _require(trial_prov == suite_prov, f"{path}: provenance mismatch")

    tracker_dict = _read_json(path / "tracker.json")
    _require(
        InnovationTracker.from_dict(tracker_dict).to_dict() == tracker_dict,
        f"{path}: malformed tracker.json",
    )
    _read_json(path / "parent_pools.json")
    _read_csv(path / "species_summary.csv")
    battery = _read_json(path / "champion_battery.json")

    _require(
        battery.get("condition") == expected_cfg.condition
        and battery.get("observed_tactile_active") is expected_cfg.tactile_active
        and battery.get("observed_adhesion_enabled") is expected_cfg.use_adhesion,
        f"{path}: champion_battery metadata mismatch",
    )

    iso_arm = battery["train_adult_iso"]
    iso_max = iso_arm.get("max_system_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: train_adult_iso system COM displacement exceeded 1e-12",
    )
    for ep_k, ep_v in iso_arm.get("episodes", {}).items():
        if isinstance(ep_v, Mapping) and ep_v.get("status") == "eligible":
            ep_d = ep_v.get("max_system_com_displacement")
            _require(
                ep_d is not None and float(ep_d) <= 1e-12,
                f"{path}: train_adult_iso episode {ep_k} exceeded 1e-12",
            )

    if expected_cfg.zero_tactile_inputs:
        tr_c = battery["train_carry_4ep"].get("mean_carry_progress")
        abl_c = battery["tactile_ablated"].get("mean_carry_progress")
        inv_c = battery["tactile_inverted"].get("mean_carry_progress")
        if tr_c is not None and abl_c is not None:
            _require(
                abs(float(tr_c) - float(abl_c)) <= 1e-12,
                f"{path}: no_tactile_adhesion live != tactile_ablated",
            )
        if tr_c is not None and inv_c is not None:
            _require(
                abs(float(tr_c) - float(inv_c)) <= 1e-12,
                f"{path}: no_tactile_adhesion live != tactile_inverted",
            )

    recomputed_cls = classify_tactile_carry_champion(battery)
    _require(
        recomputed_cls == battery["classification"],
        f"{path}: champion classification mismatch",
    )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    inelig_reasons: Counter[str] = Counter()
    default_interp_dict = InterpreterGenome.default().to_dict()

    for line in lines:
        row = json.loads(line)
        _require(
            row.get("observed_tactile_active") is expected_cfg.tactile_active
            and row.get("observed_adhesion_enabled") is expected_cfg.use_adhesion,
            f"{path}: candidate {row['candidate_id']} observed config mismatch",
        )
        _require(
            NEATGenome.from_dict(row["genotype"]).to_dict() == row["genotype"]
            and InterpreterGenome.from_dict(row["interpreter_genotype"]).to_dict()
            == row["interpreter_genotype"],
            f"{path}: genotype round-trip mismatch at {row['candidate_id']}",
        )
        if row["generation"] == 0:
            _require(
                row["interpreter_genotype"] == default_interp_dict,
                f"{path}: expected default InterpreterGenome at {row['candidate_id']}",
            )
        if row["status"] == "ineligible":
            _require(
                row["training_score"] is None,
                f"{path}: ineligible candidate must have training_score=None",
            )
            inelig_reasons[str(row["reason"])] += 1
        rows.append(row)

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    cls = battery["classification"]
    tr = battery["train_carry_4ep"]
    trial_summary: dict[str, object] = {
        "condition": expected_cfg.condition,
        "use_adhesion": expected_cfg.use_adhesion,
        "zero_tactile_inputs": expected_cfg.zero_tactile_inputs,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "champion_id": battery["champion_id"],
        "champion_training_score": float(battery["champion_training_score"]),
        "summary_label": str(cls["summary_label"]),
        "is_tactile_guided_carrier": bool(cls["is_tactile_guided_carrier"]),
        "is_tactile_responsive_pusher": bool(cls["is_tactile_responsive_pusher"]),
        "is_blind_or_field_only_pusher": bool(cls["is_blind_or_field_only_pusher"]),
        "shared_non_iso_failures": int(cls["shared_non_iso_failures"]),
        "total_battery_physics_failures": int(cls["total_battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_adhesion_bonds": int(battery["adhesion_bond_count"]),
        "champion_cycle_count": int(battery["cycle_count"]),
        "champion_triangle_count": int(battery["triangle_count"]),
        "champion_branch_cells": int(battery["branch_cells"]),
        "champion_topology_class": str(battery["topology_class"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "champion_profile0_active_loci": int(battery["profile0_active_loci"]),
        # Trained carry & approach
        "train_score_mean": nlc._opt_float(tr["mean_score"]),
        "train_carry_mean": nlc._opt_float(tr["mean_carry_progress"]),
        "train_carry_min": nlc._opt_float(tr["min_carry_progress"]),
        "train_approach_mean": nlc._opt_float(tr["mean_approach_term"]),
        "train_contact_fraction": nlc._opt_float(tr["mean_contact_fraction"]),
        "train_multi_cell_grip_fraction": nlc._opt_float(
            tr["mean_multi_cell_grip_fraction"]
        ),
        "train_enclosure_angle_deg": nlc._opt_float(tr["mean_enclosure_angle_deg"]),
        "train_max_enclosure_angle_deg": nlc._opt_float(tr["max_enclosure_angle_deg"]),
        "train_object_contact_intervals": int(tr["total_object_contact_intervals"]),
        "train_self_contact_intervals": int(tr["total_self_contact_intervals"]),
        "train_tactile_nonzero_intervals": int(tr["total_tactile_nonzero_intervals"]),
        # Heldout generalization
        "heldout_ortho_carry_mean": nlc._opt_float(
            battery["heldout_ortho_carry_4ep"]["mean_carry_progress"]
        ),
        "heldout_wide_carry_mean": nlc._opt_float(
            battery["heldout_wide_offset_4ep"]["mean_carry_progress"]
        ),
        "heldout_heavy_carry_mean": nlc._opt_float(
            battery["heldout_heavy_obj_2ep"]["mean_carry_progress"]
        ),
        # Causal ablations
        "tactile_ablated_carry_mean": nlc._opt_float(
            battery["tactile_ablated"]["mean_carry_progress"]
        ),
        "tactile_inverted_carry_mean": nlc._opt_float(
            battery["tactile_inverted"]["mean_carry_progress"]
        ),
        "tactile_gain_over_ablated": nlc._opt_float(cls["tactile_gain_over_ablated"]),
        "tactile_gain_over_inverted": nlc._opt_float(cls["tactile_gain_over_inverted"]),
        "field_ablated_carry_mean": nlc._opt_float(
            battery["field_ablated"]["mean_carry_progress"]
        ),
        "both_senses_ablated_carry_mean": nlc._opt_float(
            battery["both_senses_ablated"]["mean_carry_progress"]
        ),
        "signaling_ablated_carry_mean": nlc._opt_float(
            battery["signaling_ablated"]["mean_carry_progress"]
        ),
        "no_object_free_swim_food_mean": nlc._opt_float(
            battery["no_object_free_swim"]["mean_food_progress"]
        ),
        "adult_frozen_drive_carry_mean": nlc._opt_float(
            battery["adult_frozen_drive"]["mean_carry_progress"]
        ),
        "adult_axial_only_carry_mean": nlc._opt_float(
            battery["adult_axial_only"].get("mean_carry_progress")
        ),
        "adult_adhesion_removed_status": str(
            battery["adult_adhesion_removed"]["status"]
        ),
        "adult_adhesion_removed_carry_mean": nlc._opt_float(
            battery["adult_adhesion_removed"].get("mean_carry_progress")
        ),
        "dev_default_interpreter_carry_mean": nlc._opt_float(
            battery["dev_default_interpreter"].get("mean_carry_progress")
        ),
        "train_adult_iso_status": str(battery["train_adult_iso"]["status"]),
        "train_adult_iso_max_sys_disp": nlc._opt_float(
            battery["train_adult_iso"].get("max_system_com_displacement")
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_mean_adhesion_bonds": float(metrics["mean_adhesion_bonds"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
    }
    return _LoadedTactileTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_tactile_carry_champion_replay(
    battery: Mapping[str, object],
    config: TactileCarryConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Reconstruct champion genotypes and verify deterministic bit-exact replay."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_tactile_carry_candidate(
        genome, slot_genome, config, deadline=deadline
    )
    _require(
        eval_res["status"] == "eligible"
        and eval_res["training_score"] == battery["champion_training_score"]
        and eval_res["mean_carry_progress"] == battery["champion_carry_progress"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_tactile_carry_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_training_score"] = battery["champion_training_score"]
    replayed["champion_carry_progress"] = battery["champion_carry_progress"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion battery replay mismatch for {config.condition} seed {config.seed}",
    )
    return {
        "condition": config.condition,
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "carry_progress": float(eval_res["mean_carry_progress"]),  # type: ignore[arg-type]
        "summary_label": str(replayed["summary_label"]),
        "matched": True,
    }


def _pilot_seed0_adult_iso_ok(battery: Mapping[str, object]) -> bool:
    if int(battery.get("shared_non_iso_failures", 1)) != 0:
        return False
    iso_arm = battery.get("train_adult_iso")
    if not isinstance(iso_arm, Mapping):
        return False
    iso_max = iso_arm.get("max_system_com_displacement")
    if iso_max is not None:
        m_val = float(iso_max)
        if not math.isfinite(m_val) or m_val > 1e-12:
            return False
    episodes = iso_arm.get("episodes")
    if not isinstance(episodes, Mapping) or not episodes:
        return False
    elig = 0
    for ep in episodes.values():
        if not isinstance(ep, Mapping):
            return False
        if ep.get("status") == "eligible":
            disp = ep.get("max_system_com_displacement")
            if disp is None or not math.isfinite(float(disp)) or float(disp) > 1e-12:
                return False
            elig += 1
    return elig >= 1


def _verify_pilot_only_analysis(
    pilot_suite_dir: Path,
    pilot_analysis_dir: Path,
    *,
    compare_timeout_seconds: float,
) -> dict[str, object]:
    pilot_analysis_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + compare_timeout_seconds
    manifest = _read_json(pilot_suite_dir / "suite.json")
    tpl = _config_from_dict(manifest["template"])
    prov = _provenance_identity(manifest["provenance"])

    init_ref = None
    per_trial: list[dict[str, object]] = []
    replays: list[dict[str, object]] = []

    for cond in TACTILE_CONDITIONS:
        cppn_runner._remaining(deadline)
        cfg = replace(tpl, seed=0, condition=cond)
        loaded = _load_and_verify_trial(
            pilot_suite_dir / "first" / cond / "seed_0", cfg, prov
        )
        if init_ref is None:
            init_ref = loaded.initial_pairs
        else:
            _require(
                loaded.initial_pairs == init_ref,
                "pilot seed-0 initial population mismatch across conditions",
            )
        replays.append(
            verify_tactile_carry_champion_replay(loaded.battery, cfg, deadline=deadline)
        )
        per_trial.append(loaded.summary)

    elapsed = time.perf_counter() - started
    out_doc: dict[str, object] = {
        "schema_version": 1,
        "status": "completed",
        "trials": len(per_trial),
        "initial_populations_match": True,
        "champion_replays_verified": len(replays),
        "champion_replay_matches": all(bool(r["matched"]) for r in replays),
        "champion_replays": replays,
        "pilot_compare_elapsed_seconds": float(elapsed),
        "per_trial": per_trial,
    }
    cppn_runner._write_json(pilot_analysis_dir / "pilot_summary.json", out_doc)
    return out_doc


def run_pilot_suite(
    run_root: str | Path,
    *,
    template: TactileCarryConfig | None = None,
    max_workers: int = 3,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
    include_gen0_probe: bool = True,
) -> dict[str, object]:
    """Run --pilot: verify/run Part A + seed 0 x 3 conditions -> pilot_suite/ + pilot_gate.json."""
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=True)
    pilot_suite_dir = root / "pilot_suite"
    pilot_analysis_dir = root / "pilot_analysis"
    gate_path = root / "pilot_gate.json"
    if pilot_suite_dir.exists() or pilot_analysis_dir.exists() or gate_path.exists():
        raise FileExistsError(
            f"pilot artifacts already exist under {root}; choose a fresh run_root"
        )

    cfg_t = TactileCarryConfig() if template is None else template
    eff_suite_to = (
        cfg_t.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    eff_cmp_to = (
        cfg_t.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    cfg_t = replace(
        cfg_t,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
    )

    part_a_dir = root / "part_a"
    part_a_summary_path = part_a_dir / "part_a_summary.json"
    if part_a_summary_path.exists():
        print("[Pilot] Verifying existing part_a/ summary & provenance...", flush=True)
        part_a = _read_json(part_a_summary_path)
        current_prov = _provenance_identity(
            _tactile_carry_provenance(time.perf_counter() + 120.0)
        )
        part_a_prov = _provenance_identity(part_a["provenance"])
        _require(
            part_a_prov == current_prov,
            "existing part_a provenance does not match current repository state",
        )
        part_a_tpl = _config_from_dict(part_a["template"])
        _require(
            _template_parity_key(part_a_tpl) == _template_parity_key(cfg_t),
            "existing part_a template does not match pilot template",
        )
    else:
        print("[Pilot] Running Part A early gate...", flush=True)
        part_a = run_part_a_diagnostics(
            part_a_dir, config=cfg_t, include_gen0_probe=include_gen0_probe
        )
    print(f"[Pilot] Part A status: all_passed={part_a['all_passed']}", flush=True)
    if not part_a["all_passed"]:
        report: dict[str, object] = {
            "schema_version": 1,
            "passed": False,
            "halted_at": "part_a",
            "gates": {"part_a_passed": False},
            "part_a_passed": False,
            "template": asdict(cfg_t),
        }
        cppn_runner._write_json(gate_path, report)
        return report

    print(
        f"[Pilot] Running seed 0 x 3 conditions into pilot_suite/ (workers={max_workers})...",
        flush=True,
    )
    execute_tactile_carry_suite(
        pilot_suite_dir,
        seeds=PILOT_SEEDS,
        conditions=TACTILE_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="pilot",
    )
    pilot_ver = _verify_pilot_only_analysis(
        pilot_suite_dir,
        pilot_analysis_dir,
        compare_timeout_seconds=eff_cmp_to,
    )

    pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
    trial_timings = []
    for cond in TACTILE_CONDITIONS:
        st = _read_json(pilot_suite_dir / "first" / cond / "seed_0" / "status.json")
        trial_timings.append(
            {
                "condition": cond,
                "seed": 0,
                "elapsed_seconds": float(st["elapsed_seconds"]),
                "ablation_elapsed_seconds": float(st["ablation_elapsed_seconds"]),
            }
        )
    max_pilot_trial_s = max(float(t["elapsed_seconds"]) for t in trial_timings)
    pilot_compare_s = float(pilot_ver["pilot_compare_elapsed_seconds"])  # type: ignore[arg-type]
    per_cond = {str(r["condition"]): r for r in pilot_ver["per_trial"]}  # type: ignore[union-attr]
    seed0_batteries = {
        c: _read_json(pilot_suite_dir / "first" / c / "seed_0" / "champion_battery.json")
        for c in TACTILE_CONDITIONS
    }

    all_iso_ok = all(
        _pilot_seed0_adult_iso_ok(seed0_batteries[c]) for c in TACTILE_CONDITIONS
    )
    pessimistic_1wave_s = max_pilot_trial_s * _CONTENTION_FACTOR
    trial_margin_ok = pessimistic_1wave_s * 3.0 <= cfg_t.trial_timeout_seconds
    compare_margin_ok = (
        pilot_compare_s * 3.0 * _CONTENTION_FACTOR <= cfg_t.compare_timeout_seconds
    )

    gates = {
        "part_a_passed": bool(part_a["all_passed"]),
        "all_3_seed0_trials_completed": bool(
            pilot_ver["trials"] == len(TACTILE_CONDITIONS)
        ),
        "initial_populations_match": bool(pilot_ver["initial_populations_match"]),
        "all_3_seed0_champion_replays_bit_exact": bool(
            pilot_ver["champion_replays_verified"] == len(TACTILE_CONDITIONS)
            and pilot_ver["champion_replay_matches"] is True
        ),
        "all_3_seed0_adult_iso_le_1e_12": bool(all_iso_ok),
        "trial_timeout_margin_pessimistic_3x": bool(trial_margin_ok),
        "compare_timeout_margin_pessimistic_3x": bool(compare_margin_ok),
    }
    file_hashes = nlc._hash_directory_files(pilot_suite_dir)
    pilot_report: dict[str, object] = {
        "schema_version": 1,
        "passed": all(gates.values()),
        "operational_only_note": "ZERO fitness gating; gates verify operational & integrity contracts only.",
        "gates": gates,
        "cpu_count": os.cpu_count(),
        "workers": int(max_workers),
        "contention_factor_assumption": _CONTENTION_FACTOR,
        "max_pilot_trial_seconds": float(max_pilot_trial_s),
        "pessimistic_prod_1wave_seconds": float(pessimistic_1wave_s),
        "pessimistic_prod_3x_seconds": float(pessimistic_1wave_s * 3.0),
        "trial_timeout_seconds": float(cfg_t.trial_timeout_seconds),
        "pilot_compare_seconds": float(pilot_compare_s),
        "compare_timeout_seconds": float(cfg_t.compare_timeout_seconds),
        "trial_timings": trial_timings,
        "template": asdict(cfg_t),
        "provenance": pilot_manifest["provenance"],
        "pilot_suite_file_count": len(file_hashes),
        "pilot_suite_file_sha256": file_hashes,
        "seed0_descriptive_stats": {
            cond: {
                "champion_id": per_cond[cond]["champion_id"],
                "champion_training_score": per_cond[cond]["champion_training_score"],
                "train_carry_mean": per_cond[cond]["train_carry_mean"],
                "train_approach_mean": per_cond[cond]["train_approach_mean"],
                "tactile_gain_over_ablated": per_cond[cond]["tactile_gain_over_ablated"],
                "tactile_gain_over_inverted": per_cond[cond]["tactile_gain_over_inverted"],
                "champion_adhesion_bonds": per_cond[cond]["champion_adhesion_bonds"],
                "summary_label": per_cond[cond]["summary_label"],
                "total_ineligible": int(per_cond[cond]["total_ineligible"]),
                "shared_non_iso_failures": int(per_cond[cond]["shared_non_iso_failures"]),
            }
            for cond in TACTILE_CONDITIONS
        },
    }
    cppn_runner._write_json(gate_path, pilot_report)
    return pilot_report


def verify_pilot_gate_for_production(
    run_root: Path,
    expected_template: TactileCarryConfig,
    *,
    deadline: float,
) -> tuple[dict[str, object], dict[str, object]]:
    gate_path = run_root / "pilot_gate.json"
    pilot_suite_dir = run_root / "pilot_suite"
    _require(gate_path.exists(), f"missing {gate_path}; run --pilot first")
    _require(pilot_suite_dir.exists(), f"missing {pilot_suite_dir}; run --pilot first")

    gate = _read_json(gate_path)
    _require(
        gate.get("schema_version") == 1 and gate.get("passed") is True,
        "pilot_gate.json did not pass; production run refused",
    )
    pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
    _require(
        pilot_manifest["schema_version"] == 1
        and pilot_manifest["suite_role"] == "pilot"
        and pilot_manifest["status"] == "trials_completed"
        and nt._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
        and pilot_manifest["completed_trials"] == len(TACTILE_CONDITIONS)
        and pilot_manifest["total_trials"] == len(TACTILE_CONDITIONS)
        and pilot_manifest["failure"] is None,
        "pilot_suite/suite.json incomplete or invalid",
    )

    gate_prov = _provenance_identity(gate["provenance"])
    pilot_prov = _provenance_identity(pilot_manifest["provenance"])
    current_prov = _provenance_identity(_tactile_carry_provenance(deadline))
    _require(gate_prov == pilot_prov, "pilot_gate provenance != pilot_suite provenance")
    _require(
        pilot_prov == current_prov,
        "current repo provenance != pilot provenance (edits occurred after --pilot)",
    )

    gate_tpl = _config_from_dict(gate["template"])
    pilot_tpl = _config_from_dict(pilot_manifest["template"])
    _require(
        _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
        and _template_parity_key(pilot_tpl) == _template_parity_key(expected_template),
        "template config mismatch between pilot_gate, pilot_suite, and production",
    )

    nlc._verify_pilot_suite_file_hashes(
        pilot_suite_dir, gate["pilot_suite_file_sha256"]
    )
    return gate, pilot_manifest


def run_production_suite(
    run_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    template: TactileCarryConfig | None = None,
    max_workers: int = 3,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Verify seed-0 pilot gate & SHA-256 BEFORE spawning workers, then run seeds 1,2 + ONE unified analysis."""
    root = Path(run_root)
    prod_suite_dir = root / "prod_suite"
    analysis_dir = root / "analysis" if out_dir is None else Path(out_dir)

    cfg_t = TactileCarryConfig() if template is None else template
    eff_suite_to = (
        cfg_t.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    eff_cmp_to = (
        cfg_t.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    cfg_t = replace(
        cfg_t,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
    )

    if prod_suite_dir.exists():
        raise FileExistsError(f"prod_suite already exists: {prod_suite_dir}")
    if analysis_dir.exists():
        raise FileExistsError(f"analysis output dir already exists: {analysis_dir}")

    verify_pilot_gate_for_production(
        root, cfg_t, deadline=time.perf_counter() + eff_suite_to
    )

    print(
        f"[Production] Seed-0 pilot gate & SHA-256 verified! Running seeds 1,2 (6 trials, workers={max_workers})...",
        flush=True,
    )
    execute_tactile_carry_suite(
        prod_suite_dir,
        seeds=PRODUCTION_REMAINING_SEEDS,
        conditions=TACTILE_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="production",
    )
    return compare_tactile_carry_suite(
        root,
        analysis_dir,
        compare_timeout_seconds=eff_cmp_to,
        verify_replays=True,
    )


def _select_best_champion(
    entries: Sequence[tuple[str, int, dict[str, object]]],
    *,
    filter_cond: str | None = None,
) -> tuple[str, int, dict[str, object], str]:
    pool = (
        [e for e in entries if e[0] == filter_cond]
        if filter_cond is not None
        else list(entries)
    )
    if not pool:
        pool = list(entries)
    rank_map = {
        "tactile_guided_carrier": 3,
        "tactile_responsive_pusher": 2,
        "blind_or_field_only_pusher": 1,
        "non_carrier": 0,
        "battery_failed": -1,
    }

    def _key(item: tuple[str, int, dict[str, object]]):
        _, seed, bat = item
        lbl = str(bat.get("summary_label", "non_carrier"))
        carry = bat.get("train_carry_4ep", {}).get("mean_carry_progress")  # type: ignore[union-attr]
        gain = bat.get("tactile_gain_over_ablated")
        return (
            rank_map.get(lbl, 0),
            -1e9 if carry is None else float(carry),  # type: ignore[arg-type]
            -1e9 if gain is None else float(gain),  # type: ignore[arg-type]
            -int(seed),
        )

    cond, seed, chosen = max(pool, key=_key)
    tr = chosen["train_carry_4ep"]
    c_m = tr.get("mean_carry_progress")  # type: ignore[union-attr]
    g_a = chosen.get("tactile_gain_over_ablated")
    label = (
        f"{cond} s{seed} ({chosen['champion_id']}, {chosen['summary_label']}, "
        f"carry={0.0 if c_m is None else float(c_m):+.2f}, "
        f"d_abl={0.0 if g_a is None else float(g_a):+.2f}, "
        f"adh={chosen['adhesion_bond_count']})"
    )
    return cond, seed, chosen, label


def _plot_tactile_carry_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4))
    ax_tr, ax_gen, ax_grip, ax_abl = axes.flat

    short_names = [
        "tactile_adhesion\n(2D adh + tactile)",
        "no_tactile_adhesion\n(2D adh, no tactile)",
        "tactile_tree\n(tree + tactile)",
    ]
    x_c = np.arange(len(TACTILE_CONDITIONS))

    def _means(key: str) -> list[float]:
        out = []
        for cond in TACTILE_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["condition"] == cond and r[key] is not None
            ]
            out.append(float(np.mean(vals)) if vals else 0.0)
        return out

    w1 = 0.16
    for off, key, lbl, col in (
        (-2.0 * w1, "train_carry_mean", "Train Carry Mean", "tab:blue"),
        (-1.0 * w1, "train_carry_min", "Train Carry Min", "#1d3557"),
        (0.0 * w1, "tactile_ablated_carry_mean", "Tactile Ablated", "gray"),
        (1.0 * w1, "tactile_inverted_carry_mean", "Tactile Inverted", "firebrick"),
        (2.0 * w1, "train_approach_mean", "Approach Term (<=0.15)", _GOAL_COLOR),
    ):
        ax_tr.bar(x_c + off, _means(key), width=w1, color=col, label=lbl)
    ax_tr.axhline(0.0, color="black", linewidth=0.8)
    ax_tr.axhline(0.40, color="tab:blue", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_tr.set_xticks(x_c, short_names, fontsize=8.2)
    ax_tr.set_ylabel("Pure carry_progress / approach (cells)")
    ax_tr.set_title(f"Trained Carry & Tactile Causal Contrasts (n={len(seeds)}/cond)")
    ax_tr.legend(fontsize=7.3)
    ax_tr.grid(alpha=0.3, axis="y")

    w2 = 0.20
    for off, key, lbl, col in (
        (-1.5 * w2, "train_carry_mean", "Train 0/180 (±0.80)", "tab:blue"),
        (-0.5 * w2, "heldout_ortho_carry_mean", "Heldout 90/270", "tab:purple"),
        (0.5 * w2, "heldout_wide_carry_mean", "Heldout Wide (±1.00)", "darkorange"),
        (1.5 * w2, "heldout_heavy_carry_mean", "Heldout Heavy (m=1.5)", "brown"),
    ):
        ax_gen.bar(x_c + off, _means(key), width=w2, color=col, label=lbl)
    ax_gen.axhline(0.0, color="black", linewidth=0.8)
    ax_gen.axhline(0.15, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_gen.set_xticks(x_c, short_names, fontsize=8.2)
    ax_gen.set_ylabel("Pure carry_progress (cells)")
    ax_gen.set_title("Held-Out Generalization (Ortho, Wide Offset, Heavy Mass)")
    ax_gen.legend(fontsize=7.3)
    ax_gen.grid(alpha=0.3, axis="y")

    w3 = 0.18
    for off, key, lbl, col in (
        (-1.5 * w3, "train_contact_fraction", "Contact frac", "tab:blue"),
        (-0.5 * w3, "train_multi_cell_grip_fraction", "Multi-cell grip frac", "seagreen"),
        (0.5 * w3, "champion_adhesion_bonds", "Adhesion bonds (count)", _ADHESION_COLOR),
        (1.5 * w3, "champion_cycle_count", "Cycle rank (count)", "tab:purple"),
    ):
        ax_grip.bar(x_c + off, _means(key), width=w3, color=col, label=lbl)
    for i_a, cond in enumerate(TACTILE_CONDITIONS):
        counts = Counter(
            str(r["summary_label"]) for r in per_trial if r["condition"] == cond
        )
        cls_txt = "\n".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        ax_grip.text(
            float(i_a),
            0.03,
            cls_txt,
            transform=ax_grip.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.7,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85},
        )
    ax_grip.set_xticks(x_c, short_names, fontsize=8.2)
    ax_grip.set_ylabel("Fraction / Topology count")
    ax_grip.set_title("Grip, 2D Adhesion Morphology & Champion Labels")
    ax_grip.legend(fontsize=7.3)
    ax_grip.grid(alpha=0.3, axis="y")

    w4 = 0.13
    for off, key, lbl, col in (
        (-2.5 * w4, "train_carry_mean", "Live carry", "tab:blue"),
        (-1.5 * w4, "field_ablated_carry_mean", "Field ablated", "teal"),
        (-0.5 * w4, "both_senses_ablated_carry_mean", "Both ablated", "black"),
        (0.5 * w4, "signaling_ablated_carry_mean", "Signaling abl", "tab:orange"),
        (1.5 * w4, "adult_axial_only_carry_mean", "Axial only", "tab:brown"),
        (2.5 * w4, "dev_default_interpreter_carry_mean", "Default interp", "tab:pink"),
    ):
        ax_abl.bar(x_c + off, _means(key), width=w4, color=col, label=lbl)
    ax_abl.axhline(0.0, color="black", linewidth=0.8)
    ax_abl.set_xticks(x_c, short_names, fontsize=8.2)
    ax_abl.set_ylabel("Pure carry_progress (cells)")
    ax_abl.set_title("Causal Ablation Suite (Pure Carry)")
    ax_abl.legend(fontsize=7.1, ncol=2)
    ax_abl.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Slice 12: Tactile F_rep Capture-and-Carry + 2D Birth-Time Local Adhesion",
        fontsize=11.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def compare_tactile_carry_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Unified comparator loading 0->pilot_suite and 1,2->prod_suite with SHA-256 & replay verification."""
    root = Path(run_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status: dict[str, object] = {"status": "running", "failure": None}
    cppn_runner._write_json(out / "status.json", status)

    try:
        gate = _read_json(root / "pilot_gate.json")
        pilot_suite_dir = root / "pilot_suite"
        prod_suite_dir = root / "prod_suite"
        pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
        prod_manifest = _read_json(prod_suite_dir / "suite.json")

        pilot_tpl = _config_from_dict(pilot_manifest["template"])
        prod_tpl = _config_from_dict(prod_manifest["template"])
        gate_tpl = _config_from_dict(gate["template"])
        eff_timeout = (
            prod_tpl.compare_timeout_seconds
            if compare_timeout_seconds is None
            else float(compare_timeout_seconds)
        )
        deadline = started + eff_timeout

        _require(
            gate.get("schema_version") == 1 and gate.get("passed") is True,
            "pilot_gate.json did not pass",
        )
        nlc._verify_pilot_suite_file_hashes(
            pilot_suite_dir, gate["pilot_suite_file_sha256"]
        )
        _require(
            pilot_manifest["schema_version"] == 1
            and pilot_manifest["suite_role"] == "pilot"
            and pilot_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
            and pilot_manifest["completed_trials"] == len(TACTILE_CONDITIONS)
            and pilot_manifest["failure"] is None,
            "pilot_suite incomplete or plan mismatch",
        )
        _require(
            prod_manifest["schema_version"] == 1
            and prod_manifest["suite_role"] == "production"
            and prod_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(prod_manifest["seeds"]) == PRODUCTION_REMAINING_SEEDS
            and prod_manifest["completed_trials"] == 2 * len(TACTILE_CONDITIONS)
            and prod_manifest["failure"] is None,
            "prod_suite incomplete or plan mismatch",
        )

        gate_prov = _provenance_identity(gate["provenance"])
        pilot_prov = _provenance_identity(pilot_manifest["provenance"])
        prod_prov = _provenance_identity(prod_manifest["provenance"])
        _require(
            gate_prov == pilot_prov and pilot_prov == prod_prov,
            "pilot and production provenance mismatch",
        )
        _require(
            _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
            and _template_parity_key(pilot_tpl) == _template_parity_key(prod_tpl),
            "pilot and production template config mismatch",
        )
        _require(
            pilot_prov["python_version"] == sys.version
            and pilot_prov["numpy_version"] == np.__version__
            and pilot_prov["platform"] == platform.platform(),
            "comparison requires the recorded Python/NumPy/platform",
        )

        self_rel = str(
            Path("experiments") / "body_observation" / "neat_tactile_carry.py"
        )
        current_prov = _provenance_identity(_tactile_carry_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in pilot_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(
            current_core == suite_core, "comparison requires unchanged core sources"
        )

        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        tactile_deltas: list[dict[str, object]] = []
        adhesion_deltas: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in ALL_SEEDS:
            seed_suite_dir = pilot_suite_dir if seed == 0 else prod_suite_dir
            seed_init_ref = None
            seed_rows: dict[str, dict[str, object]] = {}

            for cond in TACTILE_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(prod_tpl, seed=seed, condition=cond)
                loaded = _load_and_verify_trial(
                    seed_suite_dir / "first" / cond / f"seed_{seed}", cfg, pilot_prov
                )
                restored_genotypes += len(loaded.rows)
                if seed_init_ref is None:
                    seed_init_ref = loaded.initial_pairs
                else:
                    _require(
                        loaded.initial_pairs == seed_init_ref,
                        f"initial population mismatch across conditions: seed {seed}",
                    )
                if verify_replays:
                    cppn_runner._remaining(deadline)
                    replay_records.append(
                        verify_tactile_carry_champion_replay(
                            loaded.battery, cfg, deadline=deadline
                        )
                    )
                battery_entries.append((cond, seed, loaded.battery))
                per_trial.append(loaded.summary)
                seed_rows[cond] = loaded.summary
                del loaded

            paired.append(
                {
                    "seed": seed,
                    **{f"label_{c}": seed_rows[c]["summary_label"] for c in TACTILE_CONDITIONS},
                    **{f"carry_{c}": seed_rows[c]["train_carry_mean"] for c in TACTILE_CONDITIONS},
                    **{f"gain_abl_{c}": seed_rows[c]["tactile_gain_over_ablated"] for c in TACTILE_CONDITIONS},
                    **{f"grip_{c}": seed_rows[c]["train_multi_cell_grip_fraction"] for c in TACTILE_CONDITIONS},
                    **{f"adh_bonds_{c}": seed_rows[c]["champion_adhesion_bonds"] for c in TACTILE_CONDITIONS},
                }
            )

            def _diff(r1: Mapping[str, object], r2: Mapping[str, object], key: str) -> float | None:
                a, b = r1.get(key), r2.get(key)
                return None if (a is None or b is None) else float(a) - float(b)  # type: ignore[arg-type]

            ta = seed_rows["tactile_adhesion"]
            nta = seed_rows["no_tactile_adhesion"]
            tt = seed_rows["tactile_tree"]
            tactile_deltas.append(
                {
                    "seed": seed,
                    "delta_carry_mean": _diff(ta, nta, "train_carry_mean"),
                    "delta_carry_min": _diff(ta, nta, "train_carry_min"),
                    "delta_ortho_carry": _diff(ta, nta, "heldout_ortho_carry_mean"),
                    "delta_grip_fraction": _diff(ta, nta, "train_multi_cell_grip_fraction"),
                    "delta_enclosure_deg": _diff(ta, nta, "train_enclosure_angle_deg"),
                }
            )
            adhesion_deltas.append(
                {
                    "seed": seed,
                    "delta_carry_mean": _diff(ta, tt, "train_carry_mean"),
                    "delta_carry_min": _diff(ta, tt, "train_carry_min"),
                    "delta_ortho_carry": _diff(ta, tt, "heldout_ortho_carry_mean"),
                    "delta_grip_fraction": _diff(ta, tt, "train_multi_cell_grip_fraction"),
                    "delta_enclosure_deg": _diff(ta, tt, "train_enclosure_angle_deg"),
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_tactile_carry_comparison(
            out / "tactile_carry_comparison.png", ALL_SEEDS, per_trial
        )

        # Render 4-panel GIFs: best_tactile_carry.gif + best_adhesion_carry.gif & best_tree_carry.gif if distinct
        def _render_champ_gif(
            gif_name: str, key_name: str, bat: Mapping[str, object], lbl: str
        ) -> None:
            tr_eps = bat["train_carry_4ep"]["episodes"]  # type: ignore[index]
            _save_4panel_tactile_carry_gif(
                out / gif_name,
                cell_ids=bat["cell_ids"],  # type: ignore[arg-type]
                bonds=bat["bonds"],  # type: ignore[arg-type]
                adhesion_bonds=bat.get("adhesion_bonds", ()),  # type: ignore[arg-type]
                panel_entries=(
                    ("1. East 0 deg (+0.80)", tr_eps["ep0_east_left"]),
                    ("2. East 0 deg (-0.80)", tr_eps["ep1_east_right"]),
                    ("3. West 180 deg (+0.80)", tr_eps["ep2_west_left"]),
                    ("4. West 180 deg (-0.80)", tr_eps["ep3_west_right"]),
                ),
                com_origin=bat["com_origin"],  # type: ignore[arg-type]
                label_prefix=lbl,
                fps=6,
                keyframe_png_path=out / key_name,
            )

        best_c, best_s, best_bat, best_lbl = _select_best_champion(battery_entries)
        _render_champ_gif(
            "best_tactile_carry.gif",
            "best_tactile_carry_keyframe.png",
            best_bat,
            f"Best overall: {best_lbl}",
        )
        gifs_generated: dict[str, dict[str, object]] = {
            "best_tactile_carry": {
                "condition": best_c,
                "seed": best_s,
                "champion_id": best_bat["champion_id"],
                "summary_label": best_bat["summary_label"],
            }
        }
        adh_c, adh_s, adh_bat, adh_lbl = _select_best_champion(
            battery_entries, filter_cond="tactile_adhesion"
        )
        if (adh_c, adh_s) != (best_c, best_s):
            _render_champ_gif(
                "best_adhesion_carry.gif",
                "best_adhesion_carry_keyframe.png",
                adh_bat,
                f"Best adhesion: {adh_lbl}",
            )
            gifs_generated["best_adhesion_carry"] = {
                "condition": adh_c,
                "seed": adh_s,
                "champion_id": adh_bat["champion_id"],
                "summary_label": adh_bat["summary_label"],
            }
        tree_c, tree_s, tree_bat, tree_lbl = _select_best_champion(
            battery_entries, filter_cond="tactile_tree"
        )
        if (tree_c, tree_s) != (best_c, best_s):
            _render_champ_gif(
                "best_tree_carry.gif",
                "best_tree_carry_keyframe.png",
                tree_bat,
                f"Best tree: {tree_lbl}",
            )
            gifs_generated["best_tree_carry"] = {
                "condition": tree_c,
                "seed": tree_s,
                "champion_id": tree_bat["champion_id"],
                "summary_label": tree_bat["summary_label"],
            }

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in TACTILE_CONDITIONS:
            c_rows = [r for r in per_trial if r["condition"] == cond]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["train_adult_iso_max_sys_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["train_adult_iso_max_sys_disp"] is not None
            ]
            condition_aggregates[cond] = {
                "use_adhesion": TACTILE_CONDITION_SPECS[cond]["use_adhesion"],
                "zero_tactile_inputs": TACTILE_CONDITION_SPECS[cond]["zero_tactile_inputs"],
                "mean_train_score": _mean_opt("train_score_mean"),
                "mean_train_carry": _mean_opt("train_carry_mean"),
                "mean_train_carry_min": _mean_opt("train_carry_min"),
                "mean_train_approach": _mean_opt("train_approach_mean"),
                "mean_tactile_ablated_carry": _mean_opt("tactile_ablated_carry_mean"),
                "mean_tactile_inverted_carry": _mean_opt("tactile_inverted_carry_mean"),
                "mean_tactile_gain_over_ablated": _mean_opt("tactile_gain_over_ablated"),
                "mean_tactile_gain_over_inverted": _mean_opt("tactile_gain_over_inverted"),
                "mean_heldout_ortho_carry": _mean_opt("heldout_ortho_carry_mean"),
                "mean_heldout_wide_carry": _mean_opt("heldout_wide_carry_mean"),
                "mean_heldout_heavy_carry": _mean_opt("heldout_heavy_carry_mean"),
                "mean_contact_fraction": _mean_opt("train_contact_fraction"),
                "mean_multi_cell_grip_fraction": _mean_opt(
                    "train_multi_cell_grip_fraction"
                ),
                "mean_enclosure_angle_deg": _mean_opt("train_enclosure_angle_deg"),
                "mean_champion_cells": _mean_opt("champion_cells"),
                "mean_champion_adhesion_bonds": _mean_opt("champion_adhesion_bonds"),
                "mean_champion_cycle_count": _mean_opt("champion_cycle_count"),
                "max_train_adult_iso_sys_disp": (
                    float(np.max(iso_vals)) if iso_vals else None
                ),
                "summary_label_counts": dict(
                    Counter(str(r["summary_label"]) for r in c_rows)
                ),
                "total_ineligible": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
            }

        def _dmean(rows_d: Sequence[Mapping[str, object]], key: str) -> float | None:
            vals = [float(d[key]) for d in rows_d if d[key] is not None]  # type: ignore[arg-type]
            return float(np.mean(vals)) if vals else None

        planned = prod_tpl.population_size * (prod_tpl.generations + 1)
        summary: dict[str, object] = {
            "status": "completed",
            "experiment": "neat_tactile_carry_slice12",
            "training_score_formula": "mean_4ep_approach_term_plus_carry_progress",
            "approved_budget": bool(
                prod_tpl.approved_budget
                and pilot_manifest.get("approved_budget")
                and prod_manifest.get("approved_budget")
            ),
            "trials": len(per_trial),
            "pilot_trials": int(pilot_manifest["completed_trials"]),
            "production_trials": int(prod_manifest["completed_trials"]),
            "seeds": list(ALL_SEEDS),
            "pilot_gate_verified": True,
            "pilot_suite_sha256_verified": True,
            "pilot_prod_provenance_matched": True,
            "core_sources_unchanged": True,
            "initial_populations_match": True,
            "causal_tactile_comparison": {
                "treatment": "tactile_adhesion",
                "control": "no_tactile_adhesion",
                "per_seed_deltas": tactile_deltas,
                "mean_delta_carry_mean": _dmean(tactile_deltas, "delta_carry_mean"),
                "mean_delta_ortho_carry": _dmean(tactile_deltas, "delta_ortho_carry"),
                "mean_delta_grip_fraction": _dmean(
                    tactile_deltas, "delta_grip_fraction"
                ),
            },
            "causal_adhesion_comparison": {
                "treatment": "tactile_adhesion",
                "control": "tactile_tree",
                "per_seed_deltas": adhesion_deltas,
                "mean_delta_carry_mean": _dmean(adhesion_deltas, "delta_carry_mean"),
                "mean_delta_ortho_carry": _dmean(adhesion_deltas, "delta_ortho_carry"),
                "mean_delta_grip_fraction": _dmean(
                    adhesion_deltas, "delta_grip_fraction"
                ),
            },
            "champion_replays_verified": len(replay_records),
            "champion_replay_matches": (
                all(bool(r["matched"]) for r in replay_records)
                if verify_replays
                else None
            ),
            "champion_replays": replay_records,
            "candidate_rollouts": len(per_trial) * planned,
            "restored_genotypes": restored_genotypes,
            "pilot_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"]),
            "prod_suite_elapsed_seconds": float(prod_manifest["elapsed_seconds"]),
            "total_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"])
            + float(prod_manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "gifs_generated": gifs_generated,
            "condition_aggregates": condition_aggregates,
            "per_trial": per_trial,
            "paired": paired,
        }
        cppn_runner._write_json(out / "summary.json", summary)
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
        return summary
    except nt._SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        cppn_runner._write_json(out / "status.json", status)
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--part-a",
        "--part-a-only",
        dest="part_a",
        action="store_true",
        help="Run Early Part A Gate into --run-root/part_a.",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Verify/run Part A + seed 0 x 3 conditions into pilot_suite/ + pilot_gate.json.",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Verify pilot_gate + SHA-256, run seeds 1..2 into prod_suite/, and run unified analysis.",
    )
    mode.add_argument(
        "--analyze-only",
        action="store_true",
        help="Load 0->pilot_suite and 1,2->prod_suite, verify integrity & replays, render plots/GIFs.",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--suite-timeout", type=float, default=14400.0)
    parser.add_argument("--compare-timeout", type=float, default=1200.0)
    args = parser.parse_args(argv)

    if args.part_a:
        args.run_root.mkdir(parents=True, exist_ok=True)
        part_a = run_part_a_diagnostics(args.run_root / "part_a")
        print(
            json.dumps(
                {
                    "all_passed": part_a["all_passed"],
                    "checks": part_a["checks"],
                    "live_carry_mean": part_a["train_live"]["mean_carry_progress"],
                    "live_carry_min": part_a["train_live"]["min_carry_progress"],
                    "tactile_abl_carry_mean": part_a["tactile_ablated"]["mean_carry_progress"],
                    "tactile_inv_carry_mean": part_a["tactile_inverted"]["mean_carry_progress"],
                    "live_minus_abl_carry": part_a["live_minus_abl_carry"],
                    "live_minus_inv_carry": part_a["live_minus_inv_carry"],
                    "rotation_90deg_invariance": part_a["rotation_90deg_invariance"],
                    "adult_iso_max_sys_disp": part_a["train_adult_iso"]["max_system_com_displacement"],
                    "adult_iso_contacts": part_a["train_adult_iso"]["total_object_contact_intervals"],
                    "forced_iso_max_sys_disp": part_a["forced_contact_iso"]["max_system_com_displacement"],
                    "forced_iso_contacts": part_a["forced_contact_iso"]["total_object_contact_intervals"],
                    "adhered_part_a": part_a["adhered_part_a"],
                    "timing_16cell_adhered": part_a["timing_16cell_adhered"],
                    "gen0_contact_distribution": part_a["gen0_contact_distribution"],
                },
                indent=2,
            ),
            flush=True,
        )
        if not part_a["all_passed"]:
            sys.exit(1)
        return

    if args.pilot:
        report = run_pilot_suite(
            args.run_root,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            sys.exit(1)
        return

    if args.production:
        summary = run_production_suite(
            args.run_root,
            out_dir=args.out_dir,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
    else:
        out_dir = args.run_root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_tactile_carry_suite(
            args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 12 tactile carry completed: {summary['trials']} trials "
        f"(pilot={summary['pilot_trials']}, prod={summary['production_trials']}), "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"total_suite_elapsed={summary['total_suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
