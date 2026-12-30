"""Strategy D Isolated-Arena Track Slice 12-R: Light Scented Disk + Goal Field B + Local Tactile 31-Input Mobile Carry Re-Validation."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import json
import math
from numbers import Integral, Real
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

from experiments.body_observation import arena_common as ac
from experiments.body_observation import neat_local_frame_chase as nlf
from experiments.body_observation.neat_adhesion_evolution import body_topology_metrics
from experiments.body_observation.neat_differentiation import (
    _command_waveform_metrics,
    _has_oscillating_cell,
)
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
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    PhysicalBond,
    PhysicsFailure,
)

CarryV2Condition = Literal[
    "curr_tactile_adhesion",
    "curr_no_tactile_adhesion",
    "scratch_tactile_adhesion",
]
CARRY_V2_CONDITIONS: tuple[CarryV2Condition, ...] = (
    "curr_tactile_adhesion",
    "curr_no_tactile_adhesion",
    "scratch_tactile_adhesion",
)
CARRY_V2_CONDITION_SPECS: dict[CarryV2Condition, dict[str, bool]] = {
    "curr_tactile_adhesion": {
        "curriculum": True,
        "zero_tactile_inputs": False,
        "use_adhesion": True,
    },
    "curr_no_tactile_adhesion": {
        "curriculum": True,
        "zero_tactile_inputs": True,
        "use_adhesion": True,
    },
    "scratch_tactile_adhesion": {
        "curriculum": False,
        "zero_tactile_inputs": False,
        "use_adhesion": True,
    },
}

_INPUT_SIZE = 31
_OUTPUT_SIZE = 12
_OUTPUT_IDS: tuple[int, ...] = tuple(range(_INPUT_SIZE, _INPUT_SIZE + _OUTPUT_SIZE))
_INITIAL_EDGE_COUNT = 100
_MIN_EDGES_PER_OUTPUT = 7
_SELF_REL_PATH = Path("experiments") / "body_observation" / "neat_tactile_carry_v2.py"

PILOT_SEEDS: tuple[int, ...] = (0,)
PRODUCTION_REMAINING_SEEDS: tuple[int, ...] = (1, 2)
ALL_SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first",)

_METRIC_NAMES: tuple[str, ...] = (
    "generation",
    "evaluations",
    "cumulative_control_intervals",
    "cumulative_stage2_evals",
    "eligible_count",
    "ineligible_count",
    "max_training_score",
    "median_training_score",
    "max_carry_progress",
    "median_carry_progress",
    "mean_body_goal_disp",
    "mean_second_half_carry",
    "mean_proximity_ratio",
    "species_count",
    "mean_final_cells",
    "max_final_cells",
    "mean_hinges",
    "mean_adhesion_bonds",
    "mean_cycle_count",
    "mean_differing_slot_loci",
    "mean_profile0_active_loci",
)
_INT_METRIC_NAMES: frozenset[str] = frozenset(
    {
        "generation",
        "evaluations",
        "cumulative_control_intervals",
        "cumulative_stage2_evals",
        "eligible_count",
        "ineligible_count",
        "species_count",
        "max_final_cells",
    }
)
_STAGE2_ONLY_METRIC_NAMES: frozenset[str] = frozenset(
    {
        "max_carry_progress",
        "median_carry_progress",
        "mean_body_goal_disp",
        "mean_second_half_carry",
        "mean_proximity_ratio",
    }
)

_GOAL_COLOR = "#2a9d8f"
_DISK_COLOR = "#7b2cbf"
_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_BOND_COLOR = "#222222"
_ADHESION_COLOR = "#e67e22"


# ---------------------------------------------------------------------------
# Episode Specs & Declarative 19-Arm Unified Champion Battery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarryV2EpisodeSpec:
    episode_id: str
    disk_angle_deg: float
    lat_offset: float | None  # None -> no passive disk (free swim / stage1 taxis)
    goal_angle_deg: float
    display_label: str
    object_mass: float = 1.0
    goal_shift_tag: Literal["aligned", "plus90", "minus90", "flip180"] = "aligned"
    clearance_override: float | None = None
    align_to_front_cell: bool = False


STAGE1_TAXIS_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec("s1_east", 0.0, None, 0.0, "Stage1 East 0 deg"),
    CarryV2EpisodeSpec("s1_west", 180.0, None, 180.0, "Stage1 West 180 deg"),
)

TRAIN_CARRY_V2_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec("ep0_east_left", 0.0, 0.50, 0.0, "East 0 deg (+0.50)"),
    CarryV2EpisodeSpec("ep1_east_right", 0.0, -0.50, 0.0, "East 0 deg (-0.50)"),
    CarryV2EpisodeSpec("ep2_west_left", 180.0, 0.50, 180.0, "West 180 deg (+0.50)"),
    CarryV2EpisodeSpec("ep3_west_right", 180.0, -0.50, 180.0, "West 180 deg (-0.50)"),
)

HELDOUT_ORTHO_CARRY_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec("ep0_north_left", 90.0, 0.50, 90.0, "North 90 deg (+0.50)"),
    CarryV2EpisodeSpec("ep1_north_right", 90.0, -0.50, 90.0, "North 90 deg (-0.50)"),
    CarryV2EpisodeSpec("ep2_south_left", 270.0, 0.50, 270.0, "South 270 deg (+0.50)"),
    CarryV2EpisodeSpec("ep3_south_right", 270.0, -0.50, 270.0, "South 270 deg (-0.50)"),
)

HELDOUT_WIDE_OFFSET_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec("wide_east_left", 0.0, 0.90, 0.0, "Wide East (+0.90)"),
    CarryV2EpisodeSpec("wide_east_right", 0.0, -0.90, 0.0, "Wide East (-0.90)"),
    CarryV2EpisodeSpec("wide_west_left", 180.0, 0.90, 180.0, "Wide West (+0.90)"),
    CarryV2EpisodeSpec("wide_west_right", 180.0, -0.90, 180.0, "Wide West (-0.90)"),
)

HELDOUT_HEAVY_OBJ_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec(
        "heavy_east_left", 0.0, 0.50, 0.0, "Heavy East (+0.50, m=2.0)", object_mass=2.0
    ),
    CarryV2EpisodeSpec(
        "heavy_west_left", 180.0, 0.50, 180.0, "Heavy West (+0.50, m=2.0)", object_mass=2.0
    ),
)

HELDOUT_GOAL_ORTHO_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec(
        "goal_ortho_east_p90", 0.0, 0.50, 90.0, "Disk E(+0.50) Goal +90", goal_shift_tag="plus90"
    ),
    CarryV2EpisodeSpec(
        "goal_ortho_east_m90", 0.0, -0.50, 270.0, "Disk E(-0.50) Goal -90", goal_shift_tag="minus90"
    ),
    CarryV2EpisodeSpec(
        "goal_ortho_west_p90", 180.0, 0.50, 270.0, "Disk W(+0.50) Goal +90", goal_shift_tag="plus90"
    ),
    CarryV2EpisodeSpec(
        "goal_ortho_west_m90", 180.0, -0.50, 90.0, "Disk W(-0.50) Goal -90", goal_shift_tag="minus90"
    ),
)

HELDOUT_GOAL_FLIP_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec(
        "goal_flip_east", 0.0, 0.50, 180.0, "Disk E(+0.50) Goal Flip 180", goal_shift_tag="flip180"
    ),
    CarryV2EpisodeSpec(
        "goal_flip_west", 180.0, 0.50, 0.0, "Disk W(+0.50) Goal Flip 0", goal_shift_tag="flip180"
    ),
)

NO_OBJECT_FREE_SWIM_SPECS: tuple[CarryV2EpisodeSpec, ...] = (
    CarryV2EpisodeSpec("free_east", 0.0, None, 0.0, "Free Swim East 0 deg"),
    CarryV2EpisodeSpec("free_west", 180.0, None, 180.0, "Free Swim West 180 deg"),
)

FORCED_CONTACT_ISO_SPEC = CarryV2EpisodeSpec(
    "forced_contact_iso",
    0.0,
    0.0,
    0.0,
    "Forced Contact Iso (clr=-0.02)",
    object_mass=1.0,
    clearance_override=-0.02,
    align_to_front_cell=True,
)


@dataclass(frozen=True)
class CarryV2BatteryArmSpec:
    name: str
    kind: Literal["carry", "free_swim", "dev_default_interpreter", "iso"]
    spec_key: str | None = None
    required: bool = True
    axial_only: bool = False
    strip_adhesion: bool = False
    zero_field_a: bool = False
    zero_field_b: bool = False
    force_zero_tactile: bool = False
    invert_tactile_force: bool = False
    zero_bond_signals: bool = False
    use_frozen_drive: bool = False
    clearance_override: float | None = None
    record_frames: bool = False


BATTERY_ARM_SPECS: tuple[CarryV2BatteryArmSpec, ...] = (
    CarryV2BatteryArmSpec("train_carry_4ep", "carry", "train_carry", record_frames=True),
    CarryV2BatteryArmSpec("heldout_ortho_carry_4ep", "carry", "heldout_ortho"),
    CarryV2BatteryArmSpec("heldout_wide_offset_4ep", "carry", "heldout_wide"),
    CarryV2BatteryArmSpec("heldout_heavy_obj_2ep", "carry", "heldout_heavy"),
    CarryV2BatteryArmSpec("heldout_goal_ortho_4ep", "carry", "heldout_goal_ortho"),
    CarryV2BatteryArmSpec("heldout_goal_flip_2ep", "carry", "heldout_goal_flip", required=False),
    CarryV2BatteryArmSpec("tactile_ablated", "carry", "train_carry", force_zero_tactile=True),
    CarryV2BatteryArmSpec("tactile_inverted", "carry", "train_carry", invert_tactile_force=True),
    CarryV2BatteryArmSpec("field_a_ablated", "carry", "train_carry", zero_field_a=True),
    CarryV2BatteryArmSpec("field_b_ablated", "carry", "train_carry", zero_field_b=True),
    CarryV2BatteryArmSpec(
        "both_fields_ablated", "carry", "train_carry", zero_field_a=True, zero_field_b=True
    ),
    CarryV2BatteryArmSpec("signaling_ablated", "carry", "train_carry", zero_bond_signals=True),
    CarryV2BatteryArmSpec("no_object_free_swim", "free_swim", "free_swim"),
    CarryV2BatteryArmSpec("adult_frozen_drive", "carry", "train_carry", use_frozen_drive=True),
    CarryV2BatteryArmSpec(
        "adult_near_recoil_check",
        "carry",
        "train_carry",
        required=False,
        use_frozen_drive=True,
        clearance_override=0.15,
    ),
    CarryV2BatteryArmSpec("adult_axial_only", "carry", "train_carry", axial_only=True),
    CarryV2BatteryArmSpec("adult_adhesion_removed", "carry", "train_carry", strip_adhesion=True),
    CarryV2BatteryArmSpec("dev_default_interpreter", "dev_default_interpreter"),
    CarryV2BatteryArmSpec("train_adult_iso", "iso", "train_carry", required=False),
)
ALL_BATTERY_ARM_NAMES: tuple[str, ...] = tuple(s.name for s in BATTERY_ARM_SPECS)


# ---------------------------------------------------------------------------
# Approved Configuration (CarryV2Config)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarryV2Config:
    seed: int = 0
    condition: CarryV2Condition = "curr_tactile_adhesion"
    population_size: int = 24
    generations: int = 49
    selected_parents: int = 8
    curriculum_stage2_start_gen: int = 20
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    slot_mutation_prob: float = 0.05
    growth_until_interval: int = 35
    settle_until_interval: int = 75
    stage1_episode_steps: int = 200
    stage2_episode_steps: int = 280
    stage1_beacon_distance: float = 10.0
    stage1_field_sigma: float = 8.0
    scent_sigma: float = 6.0
    goal_sigma: float = 14.0
    goal_distance: float = 16.0
    tactile_force_scale: float = 2.0
    object_radius: float = 0.75
    object_mass: float = 1.0
    object_stiffness: float = 30.0
    object_gap: float = 1.00
    object_lat_offset: float = 0.50
    proximity_threshold: float = 0.45
    approach_cap: float = 0.15
    adhesion_radius: float = 1.25
    max_bond_degree: int = 4
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = _MIN_EDGES_PER_OUTPUT
    weight_init_scale: float = 1.5
    bias_init_scale: float = 1.0
    world_max_cells: int = 16
    solver_max_cells: int = 32
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 120.0
    trial_timeout_seconds: float = 10800.0
    suite_timeout_seconds: float = 14400.0
    compare_timeout_seconds: float = 1800.0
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
            ("curriculum_stage2_start_gen", 0),
            ("growth_until_interval", 1),
            ("settle_until_interval", 1),
            ("stage1_episode_steps", 2),
            ("stage2_episode_steps", 2),
            ("initial_edge_count", 1),
            ("min_edges_per_output", 0),
            ("world_max_cells", 2),
            ("solver_max_cells", 4),
            ("max_bond_degree", 2),
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if self.condition not in CARRY_V2_CONDITION_SPECS:
            raise ValueError(f"condition must be one of {CARRY_V2_CONDITIONS}")
        if self.curriculum_stage2_start_gen > self.generations:
            raise ValueError("curriculum_stage2_start_gen must be <= generations")
        if self.max_bond_degree > 4:
            raise ValueError("max_bond_degree must be <= 4")
        if self.world_max_cells > 64:
            raise ValueError("world_max_cells must be <= 64")
        if self.solver_max_cells < self.world_max_cells + 1:
            raise ValueError("solver_max_cells must be >= world_max_cells + 1")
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
                raise ValueError(f"{p_name} must be in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{p_name} must be in [0, 1]")
            object.__setattr__(self, p_name, p_val)
        if self.crossover_prob > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for pos_name in (
            "stage1_beacon_distance",
            "stage1_field_sigma",
            "scent_sigma",
            "goal_sigma",
            "goal_distance",
            "tactile_force_scale",
            "object_radius",
            "object_mass",
            "object_stiffness",
            "object_gap",
            "proximity_threshold",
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
            raw_v = getattr(self, pos_name)
            if not isinstance(raw_v, Real) or isinstance(raw_v, bool):
                raise ValueError(f"{pos_name} must be positive and finite")
            fval = float(raw_v)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{pos_name} must be positive and finite")
            object.__setattr__(self, pos_name, fval)
        for nn_name in (
            "object_lat_offset",
            "approach_cap",
            "bond_normal_drag",
            "quadratic_drag",
            "bias_init_scale",
        ):
            raw_v = getattr(self, nn_name)
            if not isinstance(raw_v, Real) or isinstance(raw_v, bool):
                raise ValueError(f"{nn_name} must be nonnegative and finite")
            fval = float(raw_v)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{nn_name} must be nonnegative and finite")
            object.__setattr__(self, nn_name, fval)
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
    def uses_curriculum(self) -> bool:
        return bool(CARRY_V2_CONDITION_SPECS[self.condition]["curriculum"])

    @property
    def stage2_start_gen(self) -> int:
        return self.curriculum_stage2_start_gen if self.uses_curriculum else 0

    @property
    def use_adhesion(self) -> bool:
        return bool(CARRY_V2_CONDITION_SPECS[self.condition]["use_adhesion"])

    @property
    def zero_tactile_inputs(self) -> bool:
        return bool(CARRY_V2_CONDITION_SPECS[self.condition]["zero_tactile_inputs"])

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

    def stage1_control_intervals(self) -> int:
        return self.settle_until_interval + len(STAGE1_TAXIS_SPECS) * self.stage1_episode_steps

    def stage2_control_intervals(self) -> int:
        return self.settle_until_interval + len(TRAIN_CARRY_V2_SPECS) * self.stage2_episode_steps

    @property
    def approved_budget(self) -> bool:
        ref = replace(
            CarryV2Config(),
            seed=self.seed,
            condition=self.condition,
            trial_timeout_seconds=self.trial_timeout_seconds,
            suite_timeout_seconds=self.suite_timeout_seconds,
            compare_timeout_seconds=self.compare_timeout_seconds,
        )
        return self == ref


def _template_parity_key(cfg: CarryV2Config) -> CarryV2Config:
    return replace(
        cfg,
        seed=0,
        condition="curr_tactile_adhesion",
        trial_timeout_seconds=10800.0,
        suite_timeout_seconds=14400.0,
        compare_timeout_seconds=1800.0,
    )


def _config_from_dict(data: Mapping[str, object]) -> CarryV2Config:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return CarryV2Config(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def build_carry_v2_physics_config(
    config: CarryV2Config,
    *,
    bond_normal_drag: float | None = None,
    quadratic_drag: float | None = None,
) -> InertialPhysicsConfig:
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


def build_initial_carry_v2_population(
    config: CarryV2Config,
) -> tuple[list[NEATGenome], InnovationTracker]:
    """Deterministic matched Gen-0 31-input population shared identically across all 3 conditions."""
    scaffold = ac._seed_uniform_scaffold(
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
            ac._initial_uniform_genome(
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


# ---------------------------------------------------------------------------
# Geometry, Single-Disk Placement, Carry Formula & Morphology Helpers
# ---------------------------------------------------------------------------


def compute_carry_step_delta(
    ds_t: float, g_min: float, proximity_threshold: float
) -> float:
    """Exact per-step carry delta: proximity-gated forward progress + unconditional backward penalty."""
    fwd = max(float(ds_t), 0.0) if float(g_min) <= float(proximity_threshold) else 0.0
    bwd = min(float(ds_t), 0.0)
    return float(fwd + bwd)


def build_passive_disk(
    com75: np.ndarray,
    cell_positions: Sequence[np.ndarray],
    disk_angle_deg: float,
    lat_offset: float,
    config: CarryV2Config,
    *,
    clearance: float | None = None,
    mass: float | None = None,
    align_to_front_cell: bool = False,
) -> tuple[PassiveParticle, np.ndarray, np.ndarray]:
    """Place single PassiveParticle('obj-0', r=0.75, m=1.0) guaranteeing g_0 >= gap."""
    rad = math.radians(float(disk_angle_deg))
    u_disk = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    u_perp = np.array([-u_disk[1], u_disk[0]], dtype=np.float64)
    r_disk = float(config.object_radius)
    eff_gap = float(config.object_gap if clearance is None else clearance)
    eff_mass = float(config.object_mass if mass is None else mass)

    projs = [
        float(
            (float(pos[0]) - float(com75[0])) * u_disk[0]
            + (float(pos[1]) - float(com75[1])) * u_disk[1]
        )
        for pos in cell_positions
    ]
    front_idx = max(range(len(projs)), key=lambda i: projs[i])
    max_proj = projs[front_idx]

    if align_to_front_cell:
        front_pos = np.asarray(cell_positions[front_idx], dtype=np.float64)
        center = front_pos + (0.5 + r_disk + eff_gap) * u_disk + float(lat_offset) * u_perp
    else:
        d_along = max_proj + 0.5 + r_disk + eff_gap
        center = com75 + d_along * u_disk + float(lat_offset) * u_perp

    disk = PassiveParticle(
        id="obj-0",
        position=center,
        velocity=np.zeros(2, dtype=np.float64),
        radius=r_disk,
        mass=eff_mass,
        stiffness=float(config.object_stiffness),
        max_strain=0.0,
    )
    return disk, u_disk, u_perp


def _compute_body_span(positions: Sequence[Sequence[float] | np.ndarray]) -> float:
    n = len(positions)
    if n < 2:
        return 0.0
    max_d = 0.0
    for i in range(n):
        xi, yi = float(positions[i][0]), float(positions[i][1])
        for j in range(i + 1, n):
            d = math.hypot(xi - float(positions[j][0]), yi - float(positions[j][1]))
            if d > max_d:
                max_d = d
    return float(max_d)


def _enclosure_angle_deg(
    cell_positions: Sequence[np.ndarray],
    near_mask: Sequence[bool],
    obj_pos: np.ndarray,
) -> float:
    angles: list[float] = []
    ox, oy = float(obj_pos[0]), float(obj_pos[1])
    for pos, is_near in zip(cell_positions, near_mask):
        if not is_near:
            continue
        dx = float(pos[0]) - ox
        dy = float(pos[1]) - oy
        if dx != 0.0 or dy != 0.0:
            angles.append(math.atan2(dy, dx))
    if len(angles) < 2:
        return 0.0
    angles.sort()
    gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
    gaps.append((2.0 * math.pi) - (angles[-1] - angles[0]))
    return float(max(0.0, 360.0 - math.degrees(max(gaps))))


def _system_com(world: BendingOrganismWorld) -> tuple[float, float]:
    parts = world._physics_particles()
    m_tot = 0.0
    sx = 0.0
    sy = 0.0
    for p in parts:
        m = float(p.mass)
        m_tot += m
        sx += m * float(p.position[0])
        sy += m * float(p.position[1])
    if m_tot <= 0.0:
        return 0.0, 0.0
    return sx / m_tot, sy / m_tot


def _cell_com(world: BendingOrganismWorld) -> tuple[float, float]:
    n = len(world.cells)
    if n == 0:
        return 0.0, 0.0
    sx = 0.0
    sy = 0.0
    for c in world.cells:
        sx += float(c.position[0])
        sy += float(c.position[1])
    return sx / n, sy / n


def _morphology_metrics(
    snap: Mapping[str, object], events: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    cells_rec = snap["cells"]
    assert isinstance(cells_rec, Sequence)
    cell_ids = [str(c["id"]) for c in cells_rec]
    bonds = snap["bonds"]
    adh_bonds = snap.get("adhesion_bonds", ())
    hinges = snap.get("hinges", ())
    assert (
        isinstance(bonds, Sequence)
        and isinstance(adh_bonds, Sequence)
        and isinstance(hinges, Sequence)
    )
    topo = body_topology_metrics(cell_ids, bonds, adh_bonds)
    positions = [c["position"] for c in cells_rec]
    span = _compute_body_span(positions)
    if not cells_rec:
        rg = 0.0
    else:
        pos = np.array(positions, dtype=np.float64)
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
        "body_span": float(span),
        "body_radius_gyration": float(rg),
        "growth_window_closed_rejections": int(gw_closed_rej),
    }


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
# Development & Episode / Arm Runners (Strict math.hypot + Live Field A)
# ---------------------------------------------------------------------------


def _develop_settled_adult(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: CarryV2Config,
    *,
    physics_config: InertialPhysicsConfig,
    adhesion_config: AdhesionConfig | None,
    zero_tactile_inputs: bool,
    mono_deadline: float,
    field_frame: Literal["world", "body_local"] = "body_local",
    tactile_frame: Literal["world", "body_local"] = "body_local",
    field_sigma: float | None = None,
) -> tuple[ac.ArenaWorld, int, float]:
    world = ac.ArenaWorld(
        cppn,
        growth_until_interval=config.growth_until_interval,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=False,
        max_cells=config.world_max_cells,
        physics_config=physics_config,
        homogeneous_mode=True,
        axial_only=False,
        adhesion_config=adhesion_config,
        field_sensing=True,
        field_sigma=config.scent_sigma if field_sigma is None else float(field_sigma),
        field_source=None,
        field_frame=field_frame,
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=config.goal_sigma,
        secondary_field_source=None,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame=tactile_frame,
        zero_tactile_inputs=zero_tactile_inputs,
    )
    prefix_steps = 0
    max_bond_len = 0.0
    for _ in range(config.settle_until_interval):
        world.step(deadline=mono_deadline)
        prefix_steps += 1
        diag = world.last_completed_snapshot.get("physics_diagnostics", {})
        max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
    return world, prefix_steps, max_bond_len


def _run_stage1_taxis_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    ep_spec: CarryV2EpisodeSpec,
    config: CarryV2Config,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    adhesion_config: AdhesionConfig | None,
    zero_tactile_inputs: bool,
    mono_deadline: float,
) -> dict[str, object]:
    """Run one Stage-1 200-interval Field-A taxis episode (no disk, Field B=None)."""
    rad = math.radians(float(ep_spec.goal_angle_deg))
    ugx, ugy = math.cos(rad), math.sin(rad)
    pos_beacon = (
        float(com_origin[0]) + float(config.stage1_beacon_distance) * ugx,
        float(com_origin[1]) + float(config.stage1_beacon_distance) * ugy,
    )
    world = ac.clone_adult_at_rest(
        cppn,
        adult_snap,
        world_max_cells=config.world_max_cells,
        solver_max_cells=config.solver_max_cells,
        physics_config=physics_config,
        growth_until_interval=config.growth_until_interval,
        adhesion_config=adhesion_config,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=config.stage1_field_sigma,
        field_source=pos_beacon,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=config.goal_sigma,
        secondary_field_source=None,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame="body_local",
        zero_tactile_inputs=zero_tactile_inputs,
    )
    start_n = len(world.cells)
    start_ev_len = len(world.events)
    cx0, cy0 = _cell_com(world)
    max_bond_len = 0.0
    completed = 0
    steps = int(config.stage1_episode_steps)
    try:
        for idx in range(steps):
            world.step(deadline=mono_deadline)
            completed = idx + 1
            diag = world.last_completed_snapshot.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
    except PhysicsFailure as exc:
        if exc.reason in ac.INELIGIBLE_PHYSICS_REASONS:
            return {
                "episode_id": ep_spec.episode_id,
                "status": "ineligible",
                "reason": exc.reason,
                "completed_steps": completed,
                "score": None,
                "body_goal_disp": None,
                "max_bond_length": float(max_bond_len),
            }
        raise

    adult_births = sum(
        1
        for ev in world.events[start_ev_len:]
        if ev.get("event") == "birth" and ev.get("status") == "born"
    )
    if adult_births != 0 or len(world.cells) != start_n:
        raise RuntimeError(f"adult birth during stage1 episode {ep_spec.episode_id}")

    cx1, cy1 = _cell_com(world)
    disp = (cx1 - cx0) * ugx + (cy1 - cy0) * ugy
    return {
        "episode_id": ep_spec.episode_id,
        "status": "eligible",
        "reason": None,
        "completed_steps": completed,
        "score": float(disp),
        "body_goal_disp": float(disp),
        "max_bond_length": float(max_bond_len),
    }


def _run_carry_v2_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    ep_spec: CarryV2EpisodeSpec,
    config: CarryV2Config,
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
    zero_field_a: bool = False,
    zero_field_b: bool = False,
    zero_tactile_inputs: bool = False,
    invert_tactile_force: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_waveforms: bool = False,
    on_world_created: Callable[[ac.ArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run one 31-input scented-disk + Goal Field B carry (or free-swim) episode."""
    eff_disk_angle = float(ep_spec.disk_angle_deg) + float(angle_shift_deg)
    eff_goal_angle = float(ep_spec.goal_angle_deg) + float(angle_shift_deg)
    g_rad = math.radians(eff_goal_angle)
    ugx, ugy = math.cos(g_rad), math.sin(g_rad)
    pos_goal = (
        float(com_origin[0]) + float(config.goal_distance) * ugx,
        float(com_origin[1]) + float(config.goal_distance) * ugy,
    )

    world = ac.clone_adult_at_rest(
        cppn,
        adult_snap,
        world_max_cells=config.world_max_cells,
        solver_max_cells=config.solver_max_cells,
        physics_config=physics_config,
        growth_until_interval=config.growth_until_interval,
        adhesion_config=adhesion_config,
        strip_adhesion=strip_adhesion,
        axial_only=axial_only,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        drive_off=drive_off,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=config.scent_sigma,
        field_source=None,
        zero_field_inputs=zero_field_a,
        field_frame=field_frame,
        bond_signaling=True,
        zero_bond_signals=zero_bond_signals,
        secondary_field_sensing=True,
        secondary_field_sigma=config.goal_sigma,
        secondary_field_source=pos_goal,
        zero_secondary_field_inputs=zero_field_b,
        tactile_sensing=True,
        tactile_force_scale=config.tactile_force_scale,
        tactile_frame=tactile_frame,
        zero_tactile_inputs=zero_tactile_inputs,
        invert_tactile_force=invert_tactile_force,
    )
    if on_world_created is not None:
        on_world_created(world)

    has_object = ep_spec.lat_offset is not None
    eff_clr = (
        ep_spec.clearance_override
        if clearance_override is None
        else float(clearance_override)
    )
    g_0: float | None = None
    p0_x = 0.0
    p0_y = 0.0
    p_prev_x = 0.0
    p_prev_y = 0.0

    if has_object:
        assert ep_spec.lat_offset is not None
        disk, _, _ = build_passive_disk(
            com_origin,
            [c.position for c in world.cells],
            eff_disk_angle,
            float(ep_spec.lat_offset),
            config,
            clearance=eff_clr,
            mass=float(ep_spec.object_mass),
            align_to_front_cell=ep_spec.align_to_front_cell,
        )
        world.set_passive_objects([disk])
        live_obj = world._passive_particles[0]
        p0_x = p_prev_x = float(live_obj.position[0])
        p0_y = p_prev_y = float(live_obj.position[1])
        r_obj = float(live_obj.radius)
        g_0 = min(
            math.hypot(float(c.position[0]) - p0_x, float(c.position[1]) - p0_y)
            - float(c.radius)
            - r_obj
            for c in world.cells
        )
        expected_min_clr = float(config.object_gap if eff_clr is None else eff_clr)
        if g_0 < expected_min_clr - 1e-9:
            raise RuntimeError(
                f"initial clearance violated for {ep_spec.episode_id}: g_0={g_0} < {expected_min_clr}"
            )
    else:
        r_obj = 0.0

    start_n_cells = len(world.cells)
    start_events_len = len(world.events)
    start_phys_steps = int(world.physics_steps)
    body_span = _compute_body_span([c.position for c in world.cells])

    cell_bonds_set = frozenset(
        b for b in world.physics_solver.bonds if b not in world._passive_bonds
    )
    cells = world.cells
    unbonded_cell_pairs = [
        (cells[i], cells[j], float(cells[i].radius) + float(cells[j].radius))
        for i in range(start_n_cells)
        for j in range(i + 1, start_n_cells)
        if PhysicalBond(cells[i].id, cells[j].id) not in cell_bonds_set
    ]
    hypot = math.hypot

    com0_x, com0_y = _cell_com(world)
    sys0_x, sys0_y = _system_com(world)
    max_sys_com_disp = 0.0
    max_bond_len = 0.0

    carry_progress = 0.0
    second_half_carry = 0.0
    min_g = g_0 if g_0 is not None else 0.0
    prox_intervals = 0
    object_contact_intervals = 0
    self_contact_intervals = 0
    tactile_nonzero_intervals = 0
    enclosure_angles: list[float] = []
    max_enclosure_deg = 0.0
    prox_thr = float(config.proximity_threshold)

    steps = int(config.stage2_episode_steps)
    half_step = steps // 2
    steady_offset = 5 if steps >= 6 else 0
    completed = 0

    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": [com0_x, com0_y],
                "disk_pos": [p0_x, p0_y] if has_object else None,
                "carry_progress": 0.0,
                "body_goal_disp": 0.0,
                "tactile_max_mag": 0.0,
            }
        )

    cmd_hist: list[list[float]] = []
    bend_hist: list[list[float]] = []

    try:
        for step_idx in range(steps):
            if has_object:
                # CRITICAL: Read live copied PassiveParticle from world._passive_particles[0].
                live_obj = world._passive_particles[0]
                world.set_field_source(live_obj.position)
            world.step(deadline=mono_deadline)
            completed = step_idx + 1

            cx, cy = _cell_com(world)
            sx, sy = _system_com(world)
            sys_disp = math.hypot(sx - sys0_x, sy - sys0_y)
            if sys_disp > max_sys_com_disp:
                max_sys_com_disp = sys_disp

            snap_now = world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            bl = float(diag.get("max_bond_length", 0.0))
            if bl > max_bond_len:
                max_bond_len = bl

            step_max_tac = 0.0
            for vec in world._last_unbonded_repulsion.values():
                mag = math.hypot(float(vec[0]), float(vec[1]))
                if mag > step_max_tac:
                    step_max_tac = mag
            if step_max_tac > 0.0:
                tactile_nonzero_intervals += 1

            for ca, cb, r_sum in unbonded_cell_pairs:
                pa = ca.position
                pb = cb.position
                if hypot(float(pa[0]) - float(pb[0]), float(pa[1]) - float(pb[1])) < r_sum:
                    self_contact_intervals += 1
                    break

            if has_object:
                live_obj = world._passive_particles[0]
                px = float(live_obj.position[0])
                py = float(live_obj.position[1])
                ds_t = (px - p_prev_x) * ugx + (py - p_prev_y) * ugy
                cell_gaps: list[float] = []
                g_now = float("inf")
                for c in world.cells:
                    g_c = (
                        math.hypot(float(c.position[0]) - px, float(c.position[1]) - py)
                        - float(c.radius)
                        - r_obj
                    )
                    cell_gaps.append(g_c)
                    if g_c < g_now:
                        g_now = g_c
                if g_now < min_g:
                    min_g = g_now
                if g_now < 0.0:
                    object_contact_intervals += 1
                if g_now <= prox_thr:
                    prox_intervals += 1
                near_mask = [g <= prox_thr for g in cell_gaps]
                if sum(1 for fl in near_mask if fl) >= 2:
                    ang_deg = _enclosure_angle_deg(
                        [c.position for c in world.cells], near_mask, live_obj.position
                    )
                    enclosure_angles.append(ang_deg)
                    if ang_deg > max_enclosure_deg:
                        max_enclosure_deg = ang_deg
                step_delta = compute_carry_step_delta(ds_t, g_now, prox_thr)
                carry_progress += step_delta
                if step_idx >= half_step:
                    second_half_carry += step_delta
                p_prev_x = px
                p_prev_y = py

            if record_waveforms and completed > steady_offset:
                cmd_hist.append(
                    [float(c["applied_contraction"]) for c in snap_now["cells"]]
                )
                bend_hist.append([float(c["applied_bend"]) for c in snap_now["cells"]])

            if record_frames and (
                completed % max(1, frame_stride) == 0 or step_idx == steps - 1
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": [cx, cy],
                        "disk_pos": [p_prev_x, p_prev_y] if has_object else None,
                        "carry_progress": float(carry_progress),
                        "body_goal_disp": float((cx - com0_x) * ugx + (cy - com0_y) * ugy),
                        "tactile_max_mag": float(step_max_tac),
                    }
                )

        # Keep final Field A synchronized with post-step live disk position.
        if has_object:
            world.set_field_source(world._passive_particles[0].position)
    except PhysicsFailure as exc:
        if exc.reason in ac.INELIGIBLE_PHYSICS_REASONS:
            rec_fail: dict[str, object] = {
                "episode_id": ep_spec.episode_id,
                "goal_shift_tag": ep_spec.goal_shift_tag,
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
                "second_half_carry": None,
                "net_obj_goal_disp": None,
                "body_goal_disp": None,
                "body_span": float(body_span),
                "carry_over_body_span": None,
                "proximity_ratio": None,
                "g_0": g_0,
                "min_g": None,
                "object_contact_intervals": int(object_contact_intervals),
                "self_contact_intervals": int(self_contact_intervals),
                "tactile_nonzero_intervals": int(tactile_nonzero_intervals),
                "enclosure_angle_deg": None,
                "max_enclosure_angle_deg": None,
                "max_system_com_displacement": float(max_sys_com_disp),
                "max_bond_length": float(max_bond_len),
                "pos_goal": list(pos_goal),
                "initial_disk_position": [p0_x, p0_y] if has_object else None,
                "fast_physics_intervals": int(world._fast_physics_intervals),
                "physics_steps_delta": int(world.physics_steps) - start_phys_steps,
                "numba_physics_substeps": int(world._numba_physics_substeps),
                "python_physics_substeps": int(world._python_physics_substeps),
            }
            if record_frames:
                rec_fail["frames"] = frames
            return rec_fail
        raise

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

    cx_end, cy_end = _cell_com(world)
    body_goal_disp = (cx_end - com0_x) * ugx + (cy_end - com0_y) * ugy
    if has_object:
        assert g_0 is not None
        net_obj_goal_disp = (p_prev_x - p0_x) * ugx + (p_prev_y - p0_y) * ugy
        denom_g0 = max(float(g_0), 1e-12)
        approach_term = (
            float(config.approach_cap)
            * max(0.0, 1.0 - max(float(min_g), 0.0) / denom_g0)
            if float(g_0) > 0.0
            else float(config.approach_cap)
        )
        ep_score = float(approach_term + carry_progress)
        prox_ratio = float(prox_intervals / float(steps))
        carry_over_span = (
            float(carry_progress / body_span) if body_span > 1e-12 else 0.0
        )
    else:
        net_obj_goal_disp = None
        approach_term = 0.0
        ep_score = float(body_goal_disp)
        prox_ratio = None
        carry_over_span = None

    rec: dict[str, object] = {
        "episode_id": ep_spec.episode_id,
        "goal_shift_tag": ep_spec.goal_shift_tag,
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
        "second_half_carry": float(second_half_carry) if has_object else None,
        "net_obj_goal_disp": float(net_obj_goal_disp) if has_object else None,
        "body_goal_disp": float(body_goal_disp),
        "body_span": float(body_span),
        "carry_over_body_span": carry_over_span,
        "proximity_ratio": prox_ratio,
        "g_0": g_0,
        "min_g": float(min_g) if has_object else None,
        "object_contact_intervals": int(object_contact_intervals),
        "self_contact_intervals": int(self_contact_intervals),
        "tactile_nonzero_intervals": int(tactile_nonzero_intervals),
        "enclosure_angle_deg": (
            float(np.mean(enclosure_angles)) if enclosure_angles else 0.0
        ),
        "max_enclosure_angle_deg": float(max_enclosure_deg),
        "max_system_com_displacement": float(max_sys_com_disp),
        "max_bond_length": float(max_bond_len),
        "pos_goal": list(pos_goal),
        "initial_disk_position": [p0_x, p0_y] if has_object else None,
        "fast_physics_intervals": int(world._fast_physics_intervals),
        "physics_steps_delta": int(world.physics_steps) - start_phys_steps,
        "numba_physics_substeps": int(world._numba_physics_substeps),
        "python_physics_substeps": int(world._python_physics_substeps),
    }
    if record_frames:
        rec["frames"] = frames
    if record_waveforms:
        rec["cmd_hist"] = cmd_hist
        rec["bend_hist"] = bend_hist
    return rec


def _run_carry_v2_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[CarryV2EpisodeSpec],
    config: CarryV2Config,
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
    zero_field_a: bool = False,
    zero_field_b: bool = False,
    zero_tactile_inputs: bool = False,
    invert_tactile_force: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_waveforms_first: bool = False,
    on_world_created: Callable[[ac.ArenaWorld], None] | None = None,
) -> dict[str, object]:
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
    h2s: list[float] = []
    net_objs: list[float] = []
    body_disps: list[float] = []
    c_over_spans: list[float] = []
    prox_ratios: list[float] = []
    encl_angles: list[float] = []
    max_encl_angles: list[float] = []
    sys_disps: list[float] = []
    obj_contacts: list[int] = []
    self_contacts: list[int] = []
    tac_nz_counts: list[int] = []
    p90_carries: list[float] = []
    m90_carries: list[float] = []

    for idx, sp in enumerate(specs):
        rec = _run_carry_v2_episode(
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
            zero_field_a=zero_field_a,
            zero_field_b=zero_field_b,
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
            body_disps.append(float(rec["body_goal_disp"]))  # type: ignore[arg-type]
            sys_disps.append(float(rec["max_system_com_displacement"]))  # type: ignore[arg-type]
            encl_angles.append(float(rec["enclosure_angle_deg"]))  # type: ignore[arg-type]
            max_encl_angles.append(float(rec["max_enclosure_angle_deg"]))  # type: ignore[arg-type]
            if rec["carry_progress"] is not None:
                c_val = float(rec["carry_progress"])  # type: ignore[arg-type]
                carries.append(c_val)
                if sp.goal_shift_tag == "plus90":
                    p90_carries.append(c_val)
                elif sp.goal_shift_tag == "minus90":
                    m90_carries.append(c_val)
            if rec["approach_term"] is not None:
                approaches.append(float(rec["approach_term"]))  # type: ignore[arg-type]
            if rec["second_half_carry"] is not None:
                h2s.append(float(rec["second_half_carry"]))  # type: ignore[arg-type]
            if rec["net_obj_goal_disp"] is not None:
                net_objs.append(float(rec["net_obj_goal_disp"]))  # type: ignore[arg-type]
            if rec["carry_over_body_span"] is not None:
                c_over_spans.append(float(rec["carry_over_body_span"]))  # type: ignore[arg-type]
            if rec["proximity_ratio"] is not None:
                prox_ratios.append(float(rec["proximity_ratio"]))  # type: ignore[arg-type]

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
        "plus90_mean_carry_progress": (
            float(np.mean(p90_carries)) if (all_elig and p90_carries) else None
        ),
        "minus90_mean_carry_progress": (
            float(np.mean(m90_carries)) if (all_elig and m90_carries) else None
        ),
        "mean_approach_term": float(np.mean(approaches)) if (all_elig and approaches) else None,
        "mean_second_half_carry": float(np.mean(h2s)) if (all_elig and h2s) else None,
        "mean_net_obj_goal_disp": float(np.mean(net_objs)) if (all_elig and net_objs) else None,
        "mean_body_goal_disp": float(np.mean(body_disps)) if (all_elig and body_disps) else None,
        "mean_carry_over_body_span": (
            float(np.mean(c_over_spans)) if (all_elig and c_over_spans) else None
        ),
        "mean_proximity_ratio": (
            float(np.mean(prox_ratios)) if (all_elig and prox_ratios) else None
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
        "max_system_com_displacement": (
            float(max(sys_disps)) if (all_elig and sys_disps) else None
        ),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation (Stage 1 Taxis & Stage 2 Carry), 19-Arm Battery, Classifier
# ---------------------------------------------------------------------------


def evaluate_carry_v2_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: CarryV2Config,
    *,
    stage: str = "stage2_carry",
    deadline: float | None = None,
) -> dict[str, object]:
    """Evaluate candidate under Stage 1 (2x200 taxis) or Stage 2 (4x280 scented carry)."""
    if stage not in ("stage1_taxis", "stage2_carry"):
        raise ValueError(f"unsupported stage: {stage!r}")
    cppn = genome.to_cppn()
    phys = build_carry_v2_physics_config(config)
    adh_cfg = config.adhesion_config_for_condition()
    z_tac = config.zero_tactile_inputs
    mono_dl = (
        time.monotonic() + config.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(config.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    diff_loci = int(slot_genome.differing_loci_from_default())
    p0_loci = int(ac._profile0_active_differing_loci(slot_genome))
    is_stage2 = stage == "stage2_carry"
    ep_order = [sp.episode_id for sp in (TRAIN_CARRY_V2_SPECS if is_stage2 else STAGE1_TAXIS_SPECS)]
    planned_intervals = (
        config.stage2_control_intervals() if is_stage2 else config.stage1_control_intervals()
    )

    try:
        dev_world, prefix_steps, max_bond_len = _develop_settled_adult(
            cppn,
            slot_genome,
            config,
            physics_config=phys,
            adhesion_config=adh_cfg,
            zero_tactile_inputs=z_tac,
            mono_deadline=mono_dl,
            field_sigma=config.scent_sigma if is_stage2 else config.stage1_field_sigma,
        )
    except PhysicsFailure as exc:
        if exc.reason in ac.INELIGIBLE_PHYSICS_REASONS:
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "stage": stage,
                "control_intervals": planned_intervals,
                "observed_field_frame": "body_local",
                "observed_tactile_frame": "body_local",
                "observed_tactile_active": not z_tac,
                "observed_adhesion_enabled": adh_cfg is not None,
                "episode_ids": ep_order,
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "training_score": None,
                "mean_carry_progress": None,
                "min_carry_progress": None,
                "mean_approach_term": None,
                "mean_second_half_carry": None,
                "mean_net_obj_goal_disp": None,
                "mean_body_goal_disp": None,
                "mean_carry_over_body_span": None,
                "mean_proximity_ratio": None,
                "mean_enclosure_angle_deg": None,
                "episode_scores": {k: None for k in ep_order},
                "episode_carries": {k: None for k in ep_order} if is_stage2 else None,
                "total_object_contact_intervals": 0 if is_stage2 else None,
                "total_self_contact_intervals": 0 if is_stage2 else None,
                "total_tactile_nonzero_intervals": 0 if is_stage2 else None,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": diff_loci,
                "profile0_active_loci": p0_loci,
                "max_bond_length": 0.0,
                "final_cells": 0,
                "bonds": 0,
                "hinges": 0,
                "adhesion_bond_count": 0,
                "lineage_bond_count": 0,
                "cycle_count": 0,
                "triangle_count": 0,
                "max_degree": 0,
                "branch_cells": 0,
                "topology_class": "failed_prefix",
                "body_span": 0.0,
                "body_radius_gyration": 0.0,
                "growth_window_closed_rejections": 0,
            }
        raise

    adult_snap = dev_world.snapshot()
    com75 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _morphology_metrics(adult_snap, dev_world.events)

    if not is_stage2:
        ep_recs: dict[str, dict[str, object]] = {}
        failed_eps: list[str] = []
        failed_reasons: list[str] = []
        scores: list[float] = []
        for sp in STAGE1_TAXIS_SPECS:
            r = _run_stage1_taxis_episode(
                cppn,
                adult_snap,
                com75,
                sp,
                config,
                slot_genome=slot_genome,
                physics_config=phys,
                adhesion_config=adh_cfg,
                zero_tactile_inputs=z_tac,
                mono_deadline=mono_dl,
            )
            ep_recs[sp.episode_id] = r
            max_bond_len = max(max_bond_len, float(r["max_bond_length"]))  # type: ignore[arg-type]
            if r["status"] != "eligible":
                failed_eps.append(sp.episode_id)
                failed_reasons.append(str(r["reason"]))
            else:
                scores.append(float(r["score"]))  # type: ignore[arg-type]

        all_elig = not failed_eps
        return {
            "status": "eligible" if all_elig else "ineligible",
            "reason": None if all_elig else failed_reasons[0],
            "stage": stage,
            "control_intervals": planned_intervals,
            "observed_field_frame": dev_world.field_frame,
            "observed_tactile_frame": dev_world.tactile_frame,
            "observed_tactile_active": not dev_world.zero_tactile_inputs,
            "observed_adhesion_enabled": dev_world.adhesion_config is not None,
            "episode_ids": ep_order,
            "failed_stage": None if all_elig else "episode",
            "failed_episodes": failed_eps,
            "failed_reasons": failed_reasons,
            "training_score": float(np.mean(scores)) if (all_elig and scores) else None,
            "mean_carry_progress": None,
            "min_carry_progress": None,
            "mean_approach_term": None,
            "mean_second_half_carry": None,
            "mean_net_obj_goal_disp": None,
            "mean_body_goal_disp": None,
            "mean_carry_over_body_span": None,
            "mean_proximity_ratio": None,
            "mean_enclosure_angle_deg": None,
            "episode_scores": {k: ep_recs[k]["score"] for k in ep_order},
            "episode_carries": None,
            "total_object_contact_intervals": None,
            "total_self_contact_intervals": None,
            "total_tactile_nonzero_intervals": None,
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

    # Stage 2: 4-episode scented carry
    arm_res = _run_carry_v2_arm(
        cppn,
        adult_snap,
        com75,
        TRAIN_CARRY_V2_SPECS,
        config,
        slot_genome=slot_genome,
        physics_config=phys,
        adhesion_config=adh_cfg,
        mono_deadline=mono_dl,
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
            "stage": stage,
            "control_intervals": planned_intervals,
            "observed_field_frame": dev_world.field_frame,
            "observed_tactile_frame": dev_world.tactile_frame,
            "observed_tactile_active": not dev_world.zero_tactile_inputs,
            "observed_adhesion_enabled": dev_world.adhesion_config is not None,
            "episode_ids": ep_order,
            "failed_stage": "episode",
            "failed_episodes": list(arm_res["failed_episodes"]),  # type: ignore[arg-type]
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "training_score": None,
            "mean_carry_progress": None,
            "min_carry_progress": None,
            "mean_approach_term": None,
            "mean_second_half_carry": None,
            "mean_net_obj_goal_disp": None,
            "mean_body_goal_disp": None,
            "mean_carry_over_body_span": None,
            "mean_proximity_ratio": None,
            "mean_enclosure_angle_deg": None,
            "episode_scores": dict(arm_res["episode_scores"]),  # type: ignore[arg-type]
            "episode_carries": dict(arm_res["episode_carries"]),  # type: ignore[arg-type]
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
        "stage": stage,
        "control_intervals": planned_intervals,
        "observed_field_frame": dev_world.field_frame,
        "observed_tactile_frame": dev_world.tactile_frame,
        "observed_tactile_active": not dev_world.zero_tactile_inputs,
        "observed_adhesion_enabled": dev_world.adhesion_config is not None,
        "episode_ids": ep_order,
        "failed_stage": None,
        "failed_episodes": [],
        "failed_reasons": [],
        "training_score": float(arm_res["mean_score"]),  # type: ignore[arg-type]
        "mean_carry_progress": float(arm_res["mean_carry_progress"]),  # type: ignore[arg-type]
        "min_carry_progress": float(arm_res["min_carry_progress"]),  # type: ignore[arg-type]
        "mean_approach_term": float(arm_res["mean_approach_term"]),  # type: ignore[arg-type]
        "mean_second_half_carry": float(arm_res["mean_second_half_carry"]),  # type: ignore[arg-type]
        "mean_net_obj_goal_disp": float(arm_res["mean_net_obj_goal_disp"]),  # type: ignore[arg-type]
        "mean_body_goal_disp": float(arm_res["mean_body_goal_disp"]),  # type: ignore[arg-type]
        "mean_carry_over_body_span": float(arm_res["mean_carry_over_body_span"]),  # type: ignore[arg-type]
        "mean_proximity_ratio": float(arm_res["mean_proximity_ratio"]),  # type: ignore[arg-type]
        "mean_enclosure_angle_deg": float(arm_res["mean_enclosure_angle_deg"]),  # type: ignore[arg-type]
        "episode_scores": dict(arm_res["episode_scores"]),  # type: ignore[arg-type]
        "episode_carries": dict(arm_res["episode_carries"]),  # type: ignore[arg-type]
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


def classify_carry_v2_champion(battery: Mapping[str, object]) -> dict[str, object]:
    """Pre-pilot fixed Slice 12-R classifier evaluated strictly on pure carry_progress."""
    required_failures = 0
    total_failures = 0
    for arm_spec in BATTERY_ARM_SPECS:
        arm_doc = battery[arm_spec.name]
        assert isinstance(arm_doc, Mapping)
        st = str(arm_doc.get("status"))
        if st in ("not_applicable", "skipped_no_adhesion"):
            continue
        if st != "eligible":
            total_failures += 1
            if arm_spec.required:
                required_failures += 1

    tr = battery["train_carry_4ep"]
    ortho = battery["heldout_ortho_carry_4ep"]
    goal_ortho = battery["heldout_goal_ortho_4ep"]
    tac_abl = battery["tactile_ablated"]
    tac_inv = battery["tactile_inverted"]
    fa_abl = battery["field_a_ablated"]
    fb_abl = battery["field_b_ablated"]
    frozen = battery["adult_frozen_drive"]
    iso = battery["train_adult_iso"]
    assert (
        isinstance(tr, Mapping)
        and isinstance(ortho, Mapping)
        and isinstance(goal_ortho, Mapping)
        and isinstance(tac_abl, Mapping)
        and isinstance(tac_inv, Mapping)
        and isinstance(fa_abl, Mapping)
        and isinstance(fb_abl, Mapping)
        and isinstance(frozen, Mapping)
        and isinstance(iso, Mapping)
    )

    carry = ac._opt_float(tr.get("mean_carry_progress"))
    carry_min = ac._opt_float(tr.get("min_carry_progress"))
    body_dx = ac._opt_float(tr.get("mean_body_goal_disp"))
    h2 = ac._opt_float(tr.get("mean_second_half_carry"))
    prox = ac._opt_float(tr.get("mean_proximity_ratio"))
    ortho_mean = ac._opt_float(ortho.get("mean_carry_progress"))
    goal_p90 = ac._opt_float(goal_ortho.get("plus90_mean_carry_progress"))
    goal_m90 = ac._opt_float(goal_ortho.get("minus90_mean_carry_progress"))
    tac_abl_m = ac._opt_float(tac_abl.get("mean_carry_progress"))
    tac_inv_m = ac._opt_float(tac_inv.get("mean_carry_progress"))
    fa_abl_m = ac._opt_float(fa_abl.get("mean_carry_progress"))
    fb_abl_m = ac._opt_float(fb_abl.get("mean_carry_progress"))
    frozen_max = ac._opt_float(frozen.get("max_abs_carry_progress"))
    iso_disp = ac._opt_float(iso.get("max_system_com_displacement"))

    d_tac_abl = None if (carry is None or tac_abl_m is None) else float(carry - tac_abl_m)
    d_tac_inv = None if (carry is None or tac_inv_m is None) else float(carry - tac_inv_m)
    d_fa_abl = None if (carry is None or fa_abl_m is None) else float(carry - fa_abl_m)
    d_fb_abl = None if (carry is None or fb_abl_m is None) else float(carry - fb_abl_m)

    frozen_ok = bool(frozen_max is not None and frozen_max <= 1e-9)
    iso_ok = bool(
        iso.get("status") == "eligible" and iso_disp is not None and iso_disp <= 1e-12
    )
    target_met = bool(required_failures == 0 and carry is not None and carry >= 2.50)

    if required_failures > 0:
        return {
            "required_arm_failures": required_failures,
            "total_battery_physics_failures": total_failures,
            "tactile_gain_over_ablated": d_tac_abl,
            "tactile_gain_over_inverted": d_tac_inv,
            "field_a_gain_over_ablated": d_fa_abl,
            "field_b_gain_over_ablated": d_fb_abl,
            "iso_eligible_and_conserved": iso_ok,
            "frozen_drive_zero": frozen_ok,
            "target_met": False,
            "is_goal_directed_tactile_carrier": False,
            "is_active_mobile_carrier": False,
            "is_partial_carrier": False,
            "summary_label": "battery_failed",
        }

    is_goal_directed = bool(
        carry is not None
        and carry_min is not None
        and body_dx is not None
        and h2 is not None
        and ortho_mean is not None
        and goal_p90 is not None
        and goal_m90 is not None
        and d_tac_abl is not None
        and carry >= 1.50
        and carry_min >= 0.80
        and body_dx >= 1.50
        and body_dx >= 0.50 * carry
        and h2 > 0.20
        and ortho_mean >= 0.80
        and goal_p90 >= 0.25
        and goal_m90 >= 0.25
        and d_tac_abl >= 0.25
        and frozen_ok
        and iso_ok
    )
    is_active_mobile = bool(
        carry is not None
        and carry_min is not None
        and body_dx is not None
        and h2 is not None
        and prox is not None
        and carry >= 1.50
        and carry_min >= 0.50
        and body_dx >= 1.50
        and body_dx >= 0.50 * carry
        and h2 > 0.20
        and prox >= 0.30
        and frozen_ok
        and iso_ok
    )
    is_partial = bool(
        carry is not None
        and body_dx is not None
        and carry >= 0.75
        and body_dx >= 0.50
        and frozen_ok
    )

    if is_goal_directed:
        label = "goal_directed_tactile_carrier"
    elif is_active_mobile:
        label = "active_mobile_carrier"
    elif is_partial:
        label = "partial_carrier"
    else:
        label = "non_carrier"

    return {
        "required_arm_failures": 0,
        "total_battery_physics_failures": total_failures,
        "tactile_gain_over_ablated": d_tac_abl,
        "tactile_gain_over_inverted": d_tac_inv,
        "field_a_gain_over_ablated": d_fa_abl,
        "field_b_gain_over_ablated": d_fb_abl,
        "iso_eligible_and_conserved": iso_ok,
        "frozen_drive_zero": frozen_ok,
        "target_met": target_met,
        "is_goal_directed_tactile_carrier": is_goal_directed,
        "is_active_mobile_carrier": is_active_mobile,
        "is_partial_carrier": is_partial,
        "summary_label": label,
    }


def run_carry_v2_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: CarryV2Config,
    *,
    deadline: float | None = None,
    frame_stride: int = 2,
) -> dict[str, object]:
    """Run the exact 19-arm Slice 12-R unified champion battery."""
    cppn = genome.to_cppn()
    base_phys = build_carry_v2_physics_config(config)
    iso_phys = build_carry_v2_physics_config(config, bond_normal_drag=0.0, quadratic_drag=0.0)
    adh_cfg = config.adhesion_config_for_condition()
    base_z_tac = config.zero_tactile_inputs

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        return time.monotonic() + min(
            config.rollout_timeout_seconds, cppn_runner._remaining(deadline)
        )

    dev_world, _, _ = _develop_settled_adult(
        cppn,
        slot_genome,
        config,
        physics_config=base_phys,
        adhesion_config=adh_cfg,
        zero_tactile_inputs=base_z_tac,
        mono_deadline=_mono_dl(),
    )
    adult_snap = dev_world.snapshot()
    com75 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _morphology_metrics(adult_snap, dev_world.events)
    frozen_c = {str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]}
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]}
    has_hinges = len(adult_snap.get("hinges", ())) > 0
    has_adhesion = int(morph["adhesion_bond_count"]) > 0

    spec_lookup: dict[str, tuple[CarryV2EpisodeSpec, ...]] = {
        "train_carry": TRAIN_CARRY_V2_SPECS,
        "heldout_ortho": HELDOUT_ORTHO_CARRY_SPECS,
        "heldout_wide": HELDOUT_WIDE_OFFSET_SPECS,
        "heldout_heavy": HELDOUT_HEAVY_OBJ_SPECS,
        "heldout_goal_ortho": HELDOUT_GOAL_ORTHO_SPECS,
        "heldout_goal_flip": HELDOUT_GOAL_FLIP_SPECS,
        "free_swim": NO_OBJECT_FREE_SWIM_SPECS,
    }

    arms_out: dict[str, dict[str, object]] = {}
    for arm_spec in BATTERY_ARM_SPECS:
        eff_z_tac = True if arm_spec.force_zero_tactile else base_z_tac
        if arm_spec.kind == "dev_default_interpreter":
            arms_out[arm_spec.name] = evaluate_carry_v2_candidate(
                genome,
                InterpreterGenome.default(),
                config,
                stage="stage2_carry",
                deadline=deadline,
            )
            continue
        if arm_spec.axial_only and not has_hinges:
            arms_out[arm_spec.name] = {
                "status": "not_applicable",
                "reason": "zero_hinges",
                "mean_carry_progress": None,
                "mean_score": None,
            }
            continue
        if arm_spec.strip_adhesion and not has_adhesion:
            arms_out[arm_spec.name] = {
                "status": "skipped_no_adhesion",
                "reason": "zero_adhesion_bonds",
                "mean_carry_progress": None,
                "mean_score": None,
            }
            continue
        if arm_spec.kind == "iso":
            iso_specs = (*TRAIN_CARRY_V2_SPECS, FORCED_CONTACT_ISO_SPEC)
            iso_res = _run_carry_v2_arm(
                cppn,
                adult_snap,
                com75,
                iso_specs,
                config,
                slot_genome=slot_genome,
                physics_config=iso_phys,
                adhesion_config=adh_cfg,
                mono_deadline=_mono_dl(),
                zero_tactile_inputs=base_z_tac,
            )
            forced_ep = iso_res["episodes"]["forced_contact_iso"]  # type: ignore[index]
            iso_res["forced_contact_object_contacts"] = int(
                forced_ep["object_contact_intervals"]  # type: ignore[index]
            )
            iso_res["forced_contact_max_sys_disp"] = forced_ep[
                "max_system_com_displacement"  # type: ignore[index]
            ]
            arms_out[arm_spec.name] = iso_res
            continue

        assert arm_spec.spec_key is not None
        arms_out[arm_spec.name] = _run_carry_v2_arm(
            cppn,
            adult_snap,
            com75,
            spec_lookup[arm_spec.spec_key],
            config,
            slot_genome=slot_genome,
            physics_config=base_phys,
            adhesion_config=adh_cfg,
            mono_deadline=_mono_dl(),
            clearance_override=arm_spec.clearance_override,
            axial_only=arm_spec.axial_only,
            strip_adhesion=arm_spec.strip_adhesion,
            zero_field_a=arm_spec.zero_field_a,
            zero_field_b=arm_spec.zero_field_b,
            zero_tactile_inputs=eff_z_tac,
            invert_tactile_force=arm_spec.invert_tactile_force,
            zero_bond_signals=arm_spec.zero_bond_signals,
            frozen_contraction_commands=(frozen_c if arm_spec.use_frozen_drive else None),
            frozen_bend_commands=(frozen_b if arm_spec.use_frozen_drive else None),
            record_frames=arm_spec.record_frames,
            frame_stride=frame_stride,
        )

    battery: dict[str, object] = {
        "schema_version": 1,
        "condition": config.condition,
        "stage2_start_gen": config.stage2_start_gen,
        "use_adhesion": config.use_adhesion,
        "zero_tactile_inputs": base_z_tac,
        "observed_field_frame": dev_world.field_frame,
        "observed_tactile_frame": dev_world.tactile_frame,
        "observed_tactile_active": not dev_world.zero_tactile_inputs,
        "observed_adhesion_enabled": dev_world.adhesion_config is not None,
        "training_score_formula": "mean_4ep_approach_term_plus_carry_progress",
        "homogeneous_mode": True,
        "settle_until_interval": config.settle_until_interval,
        "stage2_episode_steps": config.stage2_episode_steps,
        "com_origin": com75.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        "profile0_active_loci": int(ac._profile0_active_differing_loci(slot_genome)),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "adhesion_bonds": adult_snap.get("adhesion_bonds", []),
        "hinges": adult_snap["hinges"],
        **arms_out,
    }
    cls_doc = classify_carry_v2_champion(battery)
    battery["classification"] = cls_doc
    battery.update(cls_doc)
    return battery


# ---------------------------------------------------------------------------
# Part A: Pure 31-Input Body-Local Mobile Carrier (ZERO inputs 6..13 edges)
# ---------------------------------------------------------------------------


def _part_a_carry_v2_cppn() -> CPPNGenome:
    """11-cell pure 31-input body-local mobile carrier (wa=-2.50, wb=-1.00, wt=+10.0, 26->58=+12.0)."""
    half_len = 5
    theta = 0.60
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    cruise = 0.14
    boost = 6.0
    nodes = (
        NodeGene(31, "tanh", 0.10),       # state[0] oscillator
        NodeGene(32, "tanh", 0.0),        # state[1] oscillator
        NodeGene(33, "tanh", 0.0),        # state[2] bonded-neighbor wave + F_perp relay
        NodeGene(34, "tanh", 0.0),        # state[3] leaky tactile F_par memory
        NodeGene(35, "identity", 0.0),    # bud_gate
        NodeGene(36, "tanh", 0.0),        # bud_dx
        NodeGene(37, "identity", 0.0),    # bud_dy
        NodeGene(38, "tanh", 0.0),        # contraction
        NodeGene(39, "identity", 1.0),    # logit P0
        NodeGene(40, "identity", 0.0),    # logit P1
        NodeGene(41, "identity", 0.0),    # logit P2
        NodeGene(42, "tanh", 0.0),        # bend
        NodeGene(43, "tanh", 6.0 * (half_len - 0.5)),
        NodeGene(44, "tanh", 6.0 * (half_len - 0.5)),
        NodeGene(45, "gaussian", 0.0),
        NodeGene(46, "tanh", 0.0),
        NodeGene(47, "gaussian", -4.0 * half_len),
        NodeGene(48, "gaussian", 4.0 * half_len),
        NodeGene(58, "tanh", 0.0),
        NodeGene(59, "tanh", -6.0),
        NodeGene(60, "tanh", 6.0),
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "identity", 0.0),
        NodeGene(64, "tanh", -6.0),
        NodeGene(65, "tanh", 6.0),
        NodeGene(66, "tanh", 0.0),
        NodeGene(67, "tanh", 0.0),
        NodeGene(73, "tanh", -1.4),
        NodeGene(74, "gaussian", -0.45),
        NodeGene(75, "gaussian", 0.45),
        NodeGene(76, "tanh", 1.4),
        NodeGene(77, "gaussian", -0.35),
        NodeGene(78, "gaussian", 0.35),
    )
    conns = (
        ConnectionGene(2, 31, r * ct),
        ConnectionGene(3, 31, -r * st),
        ConnectionGene(2, 32, r * st),
        ConnectionGene(3, 32, r * ct),
        ConnectionGene(0, 43, -6.0),
        ConnectionGene(0, 44, 6.0),
        ConnectionGene(43, 35, 0.5),
        ConnectionGene(44, 35, 0.5),
        ConnectionGene(15, 35, -2.0),
        ConnectionGene(0, 45, 4.0),
        ConnectionGene(0, 46, 6.0),
        ConnectionGene(45, 36, 3.0),
        ConnectionGene(14, 36, -6.0),
        ConnectionGene(46, 36, 12.0),
        ConnectionGene(0, 47, 4.0),
        ConnectionGene(0, 48, 4.0),
        # Leaky tactile F_par memory (input 29 -> state[3]=34)
        ConnectionGene(5, 34, 1.65),
        ConnectionGene(29, 34, 20.0),
        # Wave-direction gate from Field A gA_par (19) + Field B gB_par (26)
        ConnectionGene(19, 58, 25.0),
        ConnectionGene(26, 58, 12.0),
        ConnectionGene(21, 59, 0.60),
        ConnectionGene(58, 59, 6.0),
        ConnectionGene(21, 60, 0.60),
        ConnectionGene(58, 60, -6.0),
        ConnectionGene(22, 61, 0.60),
        ConnectionGene(58, 61, -6.0),
        ConnectionGene(22, 62, 0.60),
        ConnectionGene(58, 62, 6.0),
        ConnectionGene(59, 63, 0.80),
        ConnectionGene(60, 63, 0.80),
        ConnectionGene(61, 63, 0.80),
        ConnectionGene(62, 63, 0.80),
        ConnectionGene(5, 73, 3.5),
        ConnectionGene(2, 74, 0.70),
        ConnectionGene(73, 74, -0.45),
        ConnectionGene(2, 75, 0.70),
        ConnectionGene(73, 75, 0.45),
        ConnectionGene(5, 76, 3.5),
        ConnectionGene(2, 77, 0.70),
        ConnectionGene(76, 77, -0.35),
        ConnectionGene(2, 78, 0.70),
        ConnectionGene(76, 78, 0.35),
        ConnectionGene(77, 64, cruise),
        ConnectionGene(78, 64, -cruise),
        ConnectionGene(74, 64, boost),
        ConnectionGene(75, 64, -boost),
        ConnectionGene(47, 64, 6.0),
        ConnectionGene(48, 64, 6.0),
        ConnectionGene(77, 65, cruise),
        ConnectionGene(78, 65, -cruise),
        ConnectionGene(74, 65, boost),
        ConnectionGene(75, 65, -boost),
        ConnectionGene(47, 65, -6.0),
        ConnectionGene(48, 65, -6.0),
        ConnectionGene(64, 33, 1.0),
        ConnectionGene(65, 33, 1.0),
        ConnectionGene(63, 66, 0.60),
        ConnectionGene(47, 66, 6.0),
        ConnectionGene(48, 66, 6.0),
        ConnectionGene(63, 67, 0.60),
        ConnectionGene(47, 67, -6.0),
        ConnectionGene(48, 67, -6.0),
        ConnectionGene(66, 33, 1.0),
        ConnectionGene(67, 33, 1.0),
        ConnectionGene(30, 33, 6.0),
        # Bend (42): traveling wave + Field A scent + Field B goal + Tactile F_perp centering
        ConnectionGene(63, 42, 3.5),
        ConnectionGene(20, 42, -2.50),
        ConnectionGene(27, 42, -1.00),
        ConnectionGene(30, 42, 10.0),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _part_a_adhered_carry_v2_cppn() -> CPPNGenome:
    """11-cell 2D adhered Part A body (9-cell spine + 2 central dorsal triangles) for 31 inputs."""
    spine_half = 4
    theta = 0.60
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    cruise = 2.0
    boost = 6.0
    nodes = (
        NodeGene(31, "tanh", 0.10),
        NodeGene(32, "tanh", 0.0),
        NodeGene(33, "tanh", 0.0),
        NodeGene(34, "tanh", 0.0),
        NodeGene(35, "identity", -1.0),
        NodeGene(36, "tanh", 0.0),
        NodeGene(37, "identity", 1.732),
        NodeGene(38, "tanh", 0.0),
        NodeGene(39, "identity", 1.0),
        NodeGene(40, "identity", 0.0),
        NodeGene(41, "identity", 0.0),
        NodeGene(42, "tanh", 0.0),
        NodeGene(43, "tanh", 6.0 * (spine_half - 0.5)),
        NodeGene(44, "tanh", 6.0 * (spine_half - 0.5)),
        NodeGene(45, "gaussian", 0.0),
        NodeGene(46, "tanh", 0.0),
        NodeGene(47, "gaussian", -4.0 * spine_half),
        NodeGene(48, "gaussian", 4.0 * spine_half),
        NodeGene(49, "gaussian", 0.0),
        NodeGene(51, "tanh", -14.0),
        NodeGene(52, "tanh", -22.0),
        NodeGene(58, "tanh", 0.0),
        NodeGene(59, "tanh", -6.0),
        NodeGene(60, "tanh", 6.0),
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "identity", 0.0),
        NodeGene(64, "tanh", -6.0),
        NodeGene(65, "tanh", 6.0),
        NodeGene(66, "tanh", 0.0),
        NodeGene(67, "tanh", 0.0),
        NodeGene(73, "tanh", -1.4),
        NodeGene(74, "gaussian", -0.45),
        NodeGene(75, "gaussian", 0.45),
        NodeGene(76, "tanh", 1.4),
        NodeGene(77, "gaussian", -0.35),
        NodeGene(78, "gaussian", 0.35),
    )
    conns = (
        ConnectionGene(2, 31, r * ct),
        ConnectionGene(3, 31, -r * st),
        ConnectionGene(2, 32, r * st),
        ConnectionGene(3, 32, r * ct),
        ConnectionGene(0, 43, -6.0),
        ConnectionGene(0, 44, 6.0),
        ConnectionGene(1, 49, 3.0),
        ConnectionGene(0, 45, 4.0),
        ConnectionGene(0, 46, 6.0),
        ConnectionGene(0, 47, 4.0),
        ConnectionGene(0, 48, 4.0),
        ConnectionGene(43, 35, 0.5),
        ConnectionGene(44, 35, 0.5),
        ConnectionGene(49, 35, 1.0),
        ConnectionGene(15, 35, -2.0),
        ConnectionGene(45, 35, 4.0),
        ConnectionGene(17, 35, -4.0),
        ConnectionGene(45, 51, 10.0),
        ConnectionGene(15, 51, 10.0),
        ConnectionGene(16, 51, -10.0),
        ConnectionGene(45, 52, 10.0),
        ConnectionGene(15, 52, 10.0),
        ConnectionGene(16, 52, 10.0),
        ConnectionGene(17, 52, -10.0),
        ConnectionGene(45, 36, 3.0),
        ConnectionGene(14, 36, -6.0),
        ConnectionGene(46, 36, 12.0),
        ConnectionGene(51, 36, 3.0),
        ConnectionGene(52, 36, -3.0),
        ConnectionGene(51, 37, 0.866),
        ConnectionGene(52, 37, 0.866),
        ConnectionGene(5, 34, 1.65),
        ConnectionGene(29, 34, 20.0),
        ConnectionGene(19, 58, 25.0),
        ConnectionGene(26, 58, 12.0),
        ConnectionGene(21, 59, 0.60),
        ConnectionGene(58, 59, 6.0),
        ConnectionGene(21, 60, 0.60),
        ConnectionGene(58, 60, -6.0),
        ConnectionGene(22, 61, 0.60),
        ConnectionGene(58, 61, -6.0),
        ConnectionGene(22, 62, 0.60),
        ConnectionGene(58, 62, 6.0),
        ConnectionGene(59, 63, 0.80),
        ConnectionGene(60, 63, 0.80),
        ConnectionGene(61, 63, 0.80),
        ConnectionGene(62, 63, 0.80),
        ConnectionGene(5, 73, 3.5),
        ConnectionGene(2, 74, 0.70),
        ConnectionGene(73, 74, -0.45),
        ConnectionGene(2, 75, 0.70),
        ConnectionGene(73, 75, 0.45),
        ConnectionGene(5, 76, 3.5),
        ConnectionGene(2, 77, 0.70),
        ConnectionGene(76, 77, -0.35),
        ConnectionGene(2, 78, 0.70),
        ConnectionGene(76, 78, 0.35),
        ConnectionGene(77, 64, cruise),
        ConnectionGene(78, 64, -cruise),
        ConnectionGene(74, 64, boost),
        ConnectionGene(75, 64, -boost),
        ConnectionGene(47, 64, 6.0),
        ConnectionGene(48, 64, 6.0),
        ConnectionGene(77, 65, cruise),
        ConnectionGene(78, 65, -cruise),
        ConnectionGene(74, 65, boost),
        ConnectionGene(75, 65, -boost),
        ConnectionGene(47, 65, -6.0),
        ConnectionGene(48, 65, -6.0),
        ConnectionGene(64, 33, 1.0),
        ConnectionGene(65, 33, 1.0),
        ConnectionGene(63, 66, 0.60),
        ConnectionGene(47, 66, 6.0),
        ConnectionGene(48, 66, 6.0),
        ConnectionGene(63, 67, 0.60),
        ConnectionGene(47, 67, -6.0),
        ConnectionGene(48, 67, -6.0),
        ConnectionGene(66, 33, 1.0),
        ConnectionGene(67, 33, 1.0),
        ConnectionGene(30, 33, 6.0),
        ConnectionGene(63, 42, 3.5),
        ConnectionGene(20, 42, -2.50),
        ConnectionGene(27, 42, -1.00),
        ConnectionGene(30, 42, 10.0),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _timing_16cell_adhered_cppn() -> CPPNGenome:
    theta = 1.15
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(31, "tanh", 0.25),
        NodeGene(32, "tanh", 0.0),
        NodeGene(33, "tanh", 0.0),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "identity", 1.0),
        NodeGene(36, "identity", 0.1),
        NodeGene(37, "identity", 0.0),
        NodeGene(38, "tanh", 0.0),
        NodeGene(39, "identity", 1.0),
        NodeGene(40, "identity", 0.0),
        NodeGene(41, "identity", 0.0),
        NodeGene(42, "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, 31, r * ct),
        ConnectionGene(3, 31, -r * st),
        ConnectionGene(2, 32, r * st),
        ConnectionGene(3, 32, r * ct),
        ConnectionGene(2, 36, 1.0),
        ConnectionGene(3, 37, 1.0),
        ConnectionGene(2, 42, 0.8),
        ConnectionGene(3, 38, 0.3),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def measure_16cell_adhered_timing(
    config: CarryV2Config, *, deadline: float | None = None
) -> dict[str, object]:
    """Post-warmup 16-cell adhered + disk + live Field A + metrics wall-time & Numba delta check."""
    backend_prov = ac.warmup_numba_kernels()
    is_numba = backend_prov["effective_physics_backend"] == "numba"

    cppn = _timing_16cell_adhered_cppn()
    slots = InterpreterGenome.default()
    phys = build_carry_v2_physics_config(config)
    adh_cfg = AdhesionConfig(config.adhesion_radius, config.max_bond_degree)
    mono_dl = (
        time.monotonic() + config.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(config.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    t0 = time.perf_counter()
    dev, _, _ = _develop_settled_adult(
        cppn,
        slots,
        config,
        physics_config=phys,
        adhesion_config=adh_cfg,
        zero_tactile_inputs=False,
        mono_deadline=mono_dl,
    )
    prefix_fast = int(dev._fast_physics_intervals)
    prefix_phys_steps = int(dev.physics_steps)
    prefix_nb = int(dev._numba_physics_substeps)
    prefix_py = int(dev._python_physics_substeps)
    snap75 = dev.snapshot()
    com75 = np.mean([c.position for c in dev.cells], axis=0)
    morph = _morphology_metrics(snap75, dev.events)

    arm = _run_carry_v2_arm(
        cppn,
        snap75,
        com75,
        TRAIN_CARRY_V2_SPECS,
        config,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=adh_cfg,
        mono_deadline=mono_dl,
    )
    elapsed = time.perf_counter() - t0

    ep_recs = [arm["episodes"][sp.episode_id] for sp in TRAIN_CARRY_V2_SPECS]  # type: ignore[index]
    ep_fast = [int(r["fast_physics_intervals"]) for r in ep_recs]  # type: ignore[arg-type]
    expected_ep = [int(config.stage2_episode_steps)] * len(TRAIN_CARRY_V2_SPECS)

    all_fast = (
        arm["status"] == "eligible"
        and int(morph["final_cells"]) == config.world_max_cells
        and int(morph["adhesion_bond_count"]) > 0
        and prefix_fast == config.settle_until_interval
        and ep_fast == expected_ep
    )

    if is_numba:
        numba_delta_ok = (
            prefix_py == 0
            and prefix_nb == prefix_phys_steps
            and all(
                int(r["python_physics_substeps"]) == 0
                and int(r["numba_physics_substeps"]) == int(r["physics_steps_delta"])
                for r in ep_recs
            )
        )
    else:
        numba_delta_ok = True

    planned_evals = config.population_size * (config.generations + 1)
    pessimistic_trial_s = elapsed * float(planned_evals) * ac.CONTENTION_FACTOR
    pess_3x_s = pessimistic_trial_s * 3.0
    margin_3x_ok = pess_3x_s <= config.trial_timeout_seconds

    return {
        "status": str(arm["status"]),
        "final_cells": int(morph["final_cells"]),
        "adhesion_bond_count": int(morph["adhesion_bond_count"]),
        "prefix_fast_physics_intervals": prefix_fast,
        "expected_prefix_intervals": int(config.settle_until_interval),
        "episode_fast_physics_intervals": ep_fast,
        "expected_episode_intervals": expected_ep,
        "all_intervals_fast_path": bool(all_fast),
        "effective_physics_backend": str(backend_prov["effective_physics_backend"]),
        "prefix_numba_substeps": prefix_nb,
        "prefix_python_substeps": prefix_py,
        "prefix_physics_steps": prefix_phys_steps,
        "episode_numba_substeps": [int(r["numba_physics_substeps"]) for r in ep_recs],
        "episode_python_substeps": [int(r["python_physics_substeps"]) for r in ep_recs],
        "episode_physics_steps_delta": [int(r["physics_steps_delta"]) for r in ep_recs],
        "numba_delta_verified": bool(numba_delta_ok),
        "single_candidate_elapsed_seconds": float(elapsed),
        "planned_evals_per_trial": int(planned_evals),
        "contention_factor": ac.CONTENTION_FACTOR,
        "pessimistic_trial_seconds": float(pessimistic_trial_s),
        "pessimistic_trial_3x_seconds": float(pess_3x_s),
        "trial_timeout_seconds": float(config.trial_timeout_seconds),
        "trial_timeout_3x_margin_ok": bool(margin_3x_ok),
    }


# ---------------------------------------------------------------------------
# Visualization: Single-Disk 4-Panel GIF + Keyframe, Part A PNG, Comparison PNG
# ---------------------------------------------------------------------------


def _save_4panel_carry_v2_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    bonds: Sequence[Sequence[str]],
    adhesion_bonds: Sequence[Sequence[str]],
    panel_entries: Sequence[tuple[str, Mapping[str, object]]],
    com_origin: Sequence[float],
    disk_radius: float,
    label_prefix: str,
    fps: int = 6,
    keyframe_png_path: Path | None = None,
) -> None:
    if len(panel_entries) != 4:
        raise ValueError(f"expected 4 panel entries, got {len(panel_entries)}")
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    adh_set = {PhysicalBond(str(u), str(v)) for u, v in adhesion_bonds}
    origin = np.asarray(com_origin, dtype=np.float64)
    n_frames = max(len(ep["frames"]) for _, ep in panel_entries)  # type: ignore[index]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 11.4))
    panel_artists = []

    for ax, (panel_title, ep_doc) in zip(axes.flat, panel_entries):
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_cell_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        disk_pts = np.asarray([f["disk_pos"] for f in frames_list], dtype=np.float64)
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        pos_goal = ep_doc.get("pos_goal")

        xs = [origin[0], *all_cell_pts[:, :, 0].ravel(), *disk_pts[:, 0].ravel()]
        ys = [origin[1], *all_cell_pts[:, :, 1].ravel(), *disk_pts[:, 1].ravel()]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        half = max(0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), 4.5) + 1.3
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x (cell diameters)", fontsize=8.5)
        ax.set_ylabel("y (cell diameters)", fontsize=8.5)

        if pos_goal is not None:
            gx, gy = float(pos_goal[0]), float(pos_goal[1])  # type: ignore[index]
            dx_g, dy_g = gx - origin[0], gy - origin[1]
            dn = math.hypot(dx_g, dy_g)
            if dn > 1e-9:
                ux, uy = dx_g / dn, dy_g / dn
                ax.annotate(
                    "",
                    xy=(cx + 0.78 * half * ux, cy + 0.78 * half * uy),
                    xytext=(cx + 0.52 * half * ux, cy + 0.52 * half * uy),
                    arrowprops={"arrowstyle": "->", "color": _GOAL_COLOR, "lw": 2.3},
                    zorder=4,
                )
            if abs(gx - cx) <= half and abs(gy - cy) <= half:
                ax.scatter([gx], [gy], color=_GOAL_COLOR, marker="*", s=160, zorder=5)

        ax.scatter([origin[0]], [origin[1]], color="black", marker="+", s=65, zorder=4)
        ax.add_patch(
            patches.Circle(
                (float(disk_pts[0, 0]), float(disk_pts[0, 1])),
                float(disk_radius),
                facecolor="none",
                edgecolor=_DISK_COLOR,
                linewidth=1.1,
                linestyle=":",
                alpha=0.55,
                zorder=3,
            )
        )
        (cell_trail,) = ax.plot([], [], color="#3a86ff", linewidth=1.7, alpha=0.70, zorder=3)
        (disk_trail,) = ax.plot([], [], color=_DISK_COLOR, linewidth=2.3, alpha=0.90, zorder=4)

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

        cell_circles = []
        for ci in range(len(cell_ids)):
            circ = patches.Circle(
                (float(all_cell_pts[0, ci, 0]), float(all_cell_pts[0, ci, 1])),
                0.5,
                facecolor=_HEAD_COLOR if ci == 0 else _CELL_COLOR,
                edgecolor="black",
                linewidth=0.7,
                alpha=0.84,
                zorder=7,
            )
            ax.add_patch(circ)
            cell_circles.append(circ)

        disk_circle = patches.Circle(
            (float(disk_pts[0, 0]), float(disk_pts[0, 1])),
            float(disk_radius),
            facecolor=_DISK_COLOR,
            edgecolor="black",
            linewidth=1.0,
            alpha=0.80,
            zorder=8,
        )
        ax.add_patch(disk_circle)

        stat_txt = ax.text(
            0.02,
            0.97,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.87},
            zorder=9,
        )
        cp_val = ep_doc.get("carry_progress")
        bdx_val = ep_doc.get("body_goal_disp")
        cp_s = "n/a" if cp_val is None else f"{float(cp_val):+.2f}"  # type: ignore[arg-type]
        bdx_s = "n/a" if bdx_val is None else f"{float(bdx_val):+.2f}"  # type: ignore[arg-type]
        ax.set_title(f"{panel_title}  (carry={cp_s}, body_dx={bdx_s})", fontsize=8.9)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                disk_pts,
                ep_doc,
                cell_trail,
                disk_trail,
                bond_lines,
                cell_circles,
                disk_circle,
                stat_txt,
            )
        )

    fig.suptitle(label_prefix, fontsize=10.0, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    def update(frame_idx: int):
        artists = []
        for (
            frames_list,
            com_pts,
            disk_pts,
            ep_doc,
            cell_trail,
            disk_trail,
            bond_lines,
            cell_circles,
            disk_circle,
            stat_txt,
        ) in panel_artists:
            fi = min(frame_idx, len(frames_list) - 1)
            fr = frames_list[fi]
            c_pts = np.asarray(fr["positions"], dtype=np.float64)
            d_pt = disk_pts[fi]
            cell_trail.set_data(com_pts[: fi + 1, 0], com_pts[: fi + 1, 1])
            disk_trail.set_data(disk_pts[: fi + 1, 0], disk_pts[: fi + 1, 1])
            for ln, b in zip(bond_lines, bonds):
                i0, i1 = idx_map[str(b[0])], idx_map[str(b[1])]
                ln.set_data([c_pts[i0, 0], c_pts[i1, 0]], [c_pts[i0, 1], c_pts[i1, 1]])
            for circ, pt in zip(cell_circles, c_pts):
                circ.center = (float(pt[0]), float(pt[1]))
            disk_circle.center = (float(d_pt[0]), float(d_pt[1]))
            stat_txt.set_text(
                f"t={fr['interval']}  carry={float(fr['carry_progress']):+.2f}  "
                f"bdx={float(fr['body_goal_disp']):+.2f}\n"
                f"max|F_tac|={float(fr['tactile_max_mag']):.2f}  "
                f"prox={float(ep_doc.get('proximity_ratio') or 0.0):.2f}"
            )
            artists.extend(
                [cell_trail, disk_trail, *bond_lines, *cell_circles, disk_circle, stat_txt]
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
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.8))
    ax_bar, ax_ep, ax_info = axes

    tr = summary["train_live"]
    fa = summary["field_a_ablated"]
    fb = summary["field_b_ablated"]
    ta = summary["tactile_ablated"]
    ti = summary["tactile_inverted"]
    rot = summary["rotation_90deg_invariance"]
    adh = summary["adhered_part_a"]
    t16 = summary["timing_16cell_adhered"]
    assert (
        isinstance(tr, Mapping)
        and isinstance(fa, Mapping)
        and isinstance(fb, Mapping)
        and isinstance(ta, Mapping)
        and isinstance(ti, Mapping)
        and isinstance(rot, Mapping)
        and isinstance(adh, Mapping)
        and isinstance(t16, Mapping)
    )

    items = (
        ("Live\nmean\n>=2.50", tr["mean_carry_progress"], "tab:blue"),
        ("Live\nmin\n>=2.00", tr["min_carry_progress"], "#1d3557"),
        ("Body dx\n>=3.00", tr["mean_body_goal_disp"], "#2a9d8f"),
        ("2nd half\n>=0.80", tr["mean_second_half_carry"], "seagreen"),
        ("dField A\n>=0.50", summary["live_minus_field_a_abl"], "teal"),
        ("dField B\n>=0.10", summary["live_minus_field_b_abl"], "darkorange"),
        ("dTac inv\n>=0.50", summary["live_minus_tactile_inv"], "firebrick"),
        ("dTac abl\n(rec)", summary["live_minus_tactile_abl"], "gray"),
        ("2D Adh\ncarry>0", adh["mean_carry_progress"], _ADHESION_COLOR),
    )
    xi = np.arange(len(items))
    vals = [0.0 if v is None else float(v) for _, v, _ in items]  # type: ignore[arg-type]
    ax_bar.bar(xi, vals, color=[c for _, _, c in items], width=0.65)
    for xp, (_, rv, _), val in zip(xi, items, vals):
        lbl = "FAIL" if rv is None else f"{val:+.2f}"
        ax_bar.text(xp, val + (0.06 if val >= 0 else -0.14), lbl, ha="center", va="bottom", fontsize=7.0)
    ax_bar.axhline(0.0, color="black", linewidth=0.8)
    ax_bar.set_xticks(xi, [x[0] for x in items], fontsize=7.0)
    ax_bar.set_ylabel("Pure carry_progress / body_dx (cells)")
    ax_bar.set_title(
        f"Part A 31-in Gate (all_passed={summary['all_passed']}, relpos=0)", fontsize=9.2
    )
    ax_bar.grid(True, alpha=0.25, axis="y")

    ep_ids = [sp.episode_id for sp in TRAIN_CARRY_V2_SPECS]
    xe = np.arange(len(ep_ids))
    w = 0.16
    for off, arm_d, lbl, col in (
        (-2 * w, tr, "Live", "tab:blue"),
        (-1 * w, fa, "Field A abl", "teal"),
        (0.0, fb, "Field B abl", "darkorange"),
        (1 * w, ta, "Tactile abl", "gray"),
        (2 * w, ti, "Tactile inv", "firebrick"),
    ):
        ax_ep.bar(
            xe + off,
            [float(arm_d["episode_carries"][k] or 0.0) for k in ep_ids],  # type: ignore[index]
            width=w,
            color=col,
            label=lbl,
        )
    ax_ep.axhline(2.0, color="tab:blue", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_ep.set_xticks(xe, ["E +0.50", "E -0.50", "W +0.50", "W -0.50"], fontsize=8.2)
    ax_ep.set_ylabel("Pure carry_progress (cells)")
    ax_ep.set_title("Per-Episode Scent/Goal/Tactile Causal Contrasts", fontsize=9.2)
    ax_ep.legend(fontsize=7.3, ncol=2)
    ax_ep.grid(True, alpha=0.25, axis="y")

    bp = summary["backend_provenance"]
    pw = summary["power_status"]
    assert isinstance(bp, Mapping) and isinstance(pw, Mapping)
    txt = (
        f"Backend & Power:\n"
        f"  physics={bp['effective_physics_backend']}, cppn={bp['effective_cppn_backend']}\n"
        f"  numba={bp['numba_version']}, llvmlite={bp['llvmlite_version']}\n"
        f"  power={pw['power_source']} (AC={pw['ac_line_status']}, bat={pw['battery_percent']}%)\n\n"
        f"16-Cell Adhered + Disk Post-Warmup Benchmark:\n"
        f"  cells={t16['final_cells']}, adh={t16['adhesion_bond_count']}, "
        f"fast={t16['all_intervals_fast_path']}, nb_delta={t16['numba_delta_verified']}\n"
        f"  1 cand = {t16['single_candidate_elapsed_seconds']:.3f}s\n"
        f"  1200x1.7x3 = {t16['pessimistic_trial_3x_seconds']:.1f}s vs {t16['trial_timeout_seconds']:.0f}s\n\n"
        f"Physics & Rotation Controls:\n"
        f"  rot90 local={rot['body_local_max_abs_carry_diff']:.2e}, "
        f"world={rot['world_max_abs_carry_diff']:.3f}\n"
        f"  frozen_drive max|carry|={summary['adult_frozen_drive']['max_abs_carry_progress']:.2e}\n"
        f"  near_recoil (clr=0.15)={summary['adult_near_recoil_check']['max_abs_carry_progress']:.2e}\n"
        f"  iso COM={summary['train_adult_iso']['max_system_com_displacement']:.2e}, "
        f"forced_iso={summary['forced_contact_iso']['max_system_com_displacement']:.2e} "
        f"(ct={summary['forced_contact_iso']['total_object_contact_intervals']})"
    )
    ax_info.axis("off")
    ax_info.text(
        0.02,
        0.97,
        txt,
        ha="left",
        va="top",
        fontsize=8.0,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd"},
    )
    ax_info.set_title("Numba Timing, Rotation & Conservation", fontsize=9.2)

    fig.suptitle(
        "Slice 12-R Part A: Pure 31-Input Body-Local Scented Disk + Goal B Mobile Carry Gate",
        fontsize=10.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Early Part A Gate Runner
# ---------------------------------------------------------------------------


def run_part_a_diagnostics(
    out_dir: str | Path,
    *,
    config: CarryV2Config | None = None,
    check_wallclock_margin: bool = True,
) -> dict[str, object]:
    """Run formal Slice 12-R Early Part A Gate BEFORE --pilot (NEVER relaxes thresholds)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = CarryV2Config() if config is None else config
    base_phys = build_carry_v2_physics_config(cfg)
    iso_phys = build_carry_v2_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_carry_v2_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + max(cfg.rollout_timeout_seconds * 12.0, 900.0)

    relpos_edges = [c for c in cppn.connections if 6 <= c.source <= 13]

    # Develop primary Part A body (11-cell tree)
    dev_world, _, _ = _develop_settled_adult(
        cppn,
        default_slots,
        cfg,
        physics_config=base_phys,
        adhesion_config=None,
        zero_tactile_inputs=False,
        mono_deadline=dl,
    )
    snap75 = dev_world.snapshot()
    com75 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _morphology_metrics(snap75, dev_world.events)
    frozen_c = {str(c["id"]): float(c["applied_contraction"]) for c in snap75["cells"]}
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in snap75["cells"]}

    # 1. Live + causal ablations
    tr_live = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, record_frames=True, frame_stride=2,
    )
    tr_fa_abl = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, zero_field_a=True,
    )
    tr_fb_abl = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, zero_field_b=True,
    )
    tr_tac_abl = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, zero_tactile_inputs=True,
    )
    tr_tac_inv = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, invert_tactile_force=True,
    )
    tr_frozen = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, frozen_contraction_commands=frozen_c, frozen_bend_commands=frozen_b,
    )
    tr_near_recoil = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, clearance_override=0.15,
        frozen_contraction_commands=frozen_c, frozen_bend_commands=frozen_b,
    )

    live_m = ac._opt_float(tr_live.get("mean_carry_progress"))
    live_min = ac._opt_float(tr_live.get("min_carry_progress"))
    live_bdx = ac._opt_float(tr_live.get("mean_body_goal_disp"))
    live_h2 = ac._opt_float(tr_live.get("mean_second_half_carry"))
    live_prox = ac._opt_float(tr_live.get("mean_proximity_ratio"))
    fa_m = ac._opt_float(tr_fa_abl.get("mean_carry_progress"))
    fb_m = ac._opt_float(tr_fb_abl.get("mean_carry_progress"))
    ta_m = ac._opt_float(tr_tac_abl.get("mean_carry_progress"))
    ti_m = ac._opt_float(tr_tac_inv.get("mean_carry_progress"))
    froz_max = ac._opt_float(tr_frozen.get("max_abs_carry_progress"))

    d_fa = None if (live_m is None or fa_m is None) else float(live_m - fa_m)
    d_fb = None if (live_m is None or fb_m is None) else float(live_m - fb_m)
    d_ta = None if (live_m is None or ta_m is None) else float(live_m - ta_m)
    d_ti = None if (live_m is None or ti_m is None) else float(live_m - ti_m)

    # 2. 90-degree rotation invariance (body_local tactile_frame <= 1e-6 vs world >= 0.15)
    rot_loc = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, field_frame="body_local", tactile_frame="body_local",
        rotate_90deg=True,
    )
    orig_wld = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, field_frame="body_local", tactile_frame="world",
        rotate_90deg=False,
    )
    rot_wld = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=None,
        mono_deadline=dl, field_frame="body_local", tactile_frame="world",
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
        "scope_note": "Strictly for Part A (ZERO edges from world-frame inputs 6..13); NEVER claimed for evolved champions.",
        "body_local_max_abs_carry_diff": loc_rot_diff,
        "world_max_abs_carry_diff": wld_rot_diff,
        "checks": {
            "body_local_le_1e_6": bool(loc_rot_diff is not None and loc_rot_diff <= 1e-6),
            "world_breaks_ge_0_15": bool(wld_rot_diff is not None and wld_rot_diff >= 0.15),
        },
    }
    rotation_90deg["passed"] = all(rotation_90deg["checks"].values())  # type: ignore[union-attr]

    # 3. Isotropic COM conservation (normal + forced-contact clearance=-0.02, lat=0.0)
    adult_iso = _run_carry_v2_arm(
        cppn, snap75, com75, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=iso_phys, adhesion_config=None,
        mono_deadline=dl,
    )
    forced_iso = _run_carry_v2_arm(
        cppn, snap75, com75, (FORCED_CONTACT_ISO_SPEC,), cfg,
        slot_genome=default_slots, physics_config=iso_phys, adhesion_config=None,
        mono_deadline=dl,
    )

    # 4. 2D Adhesion Part A body check
    adh_cppn = _part_a_adhered_carry_v2_cppn()
    adh_cfg = AdhesionConfig(cfg.adhesion_radius, cfg.max_bond_degree)
    dev_adh, _, _ = _develop_settled_adult(
        adh_cppn, default_slots, cfg,
        physics_config=base_phys, adhesion_config=adh_cfg,
        zero_tactile_inputs=False, mono_deadline=dl,
    )
    snap_adh = dev_adh.snapshot()
    com_adh = np.mean([c.position for c in dev_adh.cells], axis=0)
    morph_adh = _morphology_metrics(snap_adh, dev_adh.events)
    adh_live = _run_carry_v2_arm(
        adh_cppn, snap_adh, com_adh, TRAIN_CARRY_V2_SPECS, cfg,
        slot_genome=default_slots, physics_config=base_phys, adhesion_config=adh_cfg,
        mono_deadline=dl,
    )
    adh_summary = {
        **morph_adh,
        "status": adh_live["status"],
        "mean_carry_progress": adh_live["mean_carry_progress"],
        "min_carry_progress": adh_live["min_carry_progress"],
        "mean_body_goal_disp": adh_live["mean_body_goal_disp"],
        "episode_carries": adh_live["episode_carries"],
        "total_object_contact_intervals": adh_live["total_object_contact_intervals"],
        "total_tactile_nonzero_intervals": adh_live["total_tactile_nonzero_intervals"],
    }

    # 5. Post-warmup 16-cell adhered + disk + live Field A timing & Numba delta verification
    timing_16 = measure_16cell_adhered_timing(cfg, deadline=dl)

    checks = {
        "zero_relpos_edges": len(relpos_edges) == 0,
        "train_carry_mean_ge_2_50": bool(live_m is not None and live_m >= 2.50),
        "train_carry_min_ge_2_00": bool(live_min is not None and live_min >= 2.00),
        "body_goal_disp_mean_ge_3_00": bool(live_bdx is not None and live_bdx >= 3.00),
        "second_half_carry_mean_ge_0_80": bool(live_h2 is not None and live_h2 >= 0.80),
        "proximity_ratio_ge_0_45": bool(live_prox is not None and live_prox >= 0.45),
        "all_4_eps_object_contact_gt_0": bool(tr_live["all_episodes_contacted"]),
        "adult_frozen_drive_le_1e_12": bool(froz_max is not None and froz_max <= 1e-12),
        "live_minus_field_a_abl_ge_0_50": bool(d_fa is not None and d_fa >= 0.50),
        "live_minus_field_b_abl_ge_0_10": bool(d_fb is not None and d_fb >= 0.10),
        "live_minus_tactile_inv_ge_0_50": bool(d_ti is not None and d_ti >= 0.50),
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
            and adh_live["mean_body_goal_disp"] is not None
            and float(adh_live["mean_body_goal_disp"]) > 0.0  # type: ignore[arg-type]
        ),
        "timing_16cell_fast_path_ok": bool(timing_16["all_intervals_fast_path"]),
        "numba_delta_verified": bool(timing_16["numba_delta_verified"]),
        "timing_16cell_3x_margin_ok": bool(timing_16["trial_timeout_3x_margin_ok"]),
    }
    all_passed = all(
        v
        for k, v in checks.items()
        if check_wallclock_margin or k != "timing_16cell_3x_margin_ok"
    )

    prov = ac.build_arena_provenance(
        time.perf_counter() + 120.0, extra_source_paths=(_SELF_REL_PATH,)
    )
    power_status = ac.get_power_status()
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "checks": checks,
        "relpos_input_edges_count": len(relpos_edges),
        "template": asdict(cfg),
        "provenance": prov,
        "backend_provenance": prov["backend_provenance"],
        "power_status": power_status,
        "com_origin": com75.tolist(),
        "cell_ids": [str(c["id"]) for c in snap75["cells"]],
        **morph,
        "bonds": snap75["bonds"],
        "adhesion_bonds": snap75.get("adhesion_bonds", []),
        "hinges": snap75["hinges"],
        "live_minus_field_a_abl": d_fa,
        "live_minus_field_b_abl": d_fb,
        "live_minus_tactile_abl": d_ta,
        "live_minus_tactile_inv": d_ti,
        "train_live": tr_live,
        "field_a_ablated": tr_fa_abl,
        "field_b_ablated": tr_fb_abl,
        "tactile_ablated": tr_tac_abl,
        "tactile_inverted": tr_tac_inv,
        "adult_frozen_drive": tr_frozen,
        "adult_near_recoil_check": tr_near_recoil,
        "rotation_90deg_invariance": rotation_90deg,
        "train_adult_iso": adult_iso,
        "forced_contact_iso": forced_iso,
        "adhered_part_a": adh_summary,
        "timing_16cell_adhered": timing_16,
    }
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    _plot_part_a_mechanism(out / "part_a_carry_v2_mechanism.png", summary)
    tr_eps = tr_live["episodes"]
    assert isinstance(tr_eps, Mapping)
    _save_4panel_carry_v2_gif(
        out / "part_a_carry_v2.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        adhesion_bonds=summary["adhesion_bonds"],  # type: ignore[arg-type]
        panel_entries=(
            ("1. East 0 deg (+0.50)", tr_eps["ep0_east_left"]),
            ("2. East 0 deg (-0.50)", tr_eps["ep1_east_right"]),
            ("3. West 180 deg (+0.50)", tr_eps["ep2_west_left"]),
            ("4. West 180 deg (-0.50)", tr_eps["ep3_west_right"]),
        ),
        com_origin=com75.tolist(),
        disk_radius=cfg.object_radius,
        label_prefix=(
            f"Slice 12-R Part A Mobile Carrier "
            f"(live={live_m or 0.0:+.2f}, bdx={live_bdx or 0.0:+.2f}, "
            f"dA={d_fa or 0.0:+.2f}, dB={d_fb or 0.0:+.2f}, dTi={d_ti or 0.0:+.2f}, passed={all_passed})"
        ),
        fps=6,
        keyframe_png_path=out / "part_a_carry_v2_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Bounded Trial Runner (Delegates Loop to arena_common.run_neat_curriculum_trial)
# ---------------------------------------------------------------------------


def run_carry_v2_trial(config: CarryV2Config, out_dir: str | Path) -> Path:
    if not isinstance(config, CarryV2Config):
        raise ValueError("config must be a CarryV2Config")
    deadline = time.perf_counter() + config.trial_timeout_seconds
    prov = ac.build_arena_provenance(deadline, extra_source_paths=(_SELF_REL_PATH,))

    config_doc: dict[str, object] = {
        "schema_version": 1,
        "experiment": "neat_tactile_carry_v2_slice12r",
        "condition": config.condition,
        "stage2_start_gen": config.stage2_start_gen,
        "uses_curriculum": config.uses_curriculum,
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
        "stage1_episode_ids": [sp.episode_id for sp in STAGE1_TAXIS_SPECS],
        "stage2_episode_ids": [sp.episode_id for sp in TRAIN_CARRY_V2_SPECS],
        "stage1_control_intervals_per_candidate": config.stage1_control_intervals(),
        "stage2_control_intervals_per_candidate": config.stage2_control_intervals(),
        "max_connections_counts": "enabled",
        "speciation_uses_interpreter": False,
        "approved_budget": config.approved_budget,
        "config": asdict(config),
    }

    def _eval(
        genome: NEATGenome, slot_genome: InterpreterGenome, stage: str, dl: float
    ) -> dict[str, object]:
        return evaluate_carry_v2_candidate(
            genome, slot_genome, config, stage=stage, deadline=dl
        )

    def _summarize(
        generation: int,
        stage: str,
        completed: int,
        cum_intervals: int,
        cum_s2_evals: int,
        pending_records: list[dict[str, object]],
        current: list[ac.LocomotionCandidate],
        species_count: int,
    ) -> dict[str, object]:
        elig_scores = [
            float(c.displacement)
            for c in current
            if c.status == "eligible" and c.displacement is not None
        ]
        all_evs = [r["evaluation"] for r in pending_records]
        elig_evs = [e for e in all_evs if e["status"] == "eligible"]  # type: ignore[index]
        is_s2 = stage == "stage2_carry"
        if is_s2:
            carries = [float(e["mean_carry_progress"]) for e in elig_evs]  # type: ignore[index]
            max_c: float | None = float(max(carries))
            med_c: float | None = float(np.median(carries))
            m_bdx: float | None = float(np.mean([float(e["mean_body_goal_disp"]) for e in elig_evs]))  # type: ignore[index]
            m_h2: float | None = float(np.mean([float(e["mean_second_half_carry"]) for e in elig_evs]))  # type: ignore[index]
            m_prox: float | None = float(np.mean([float(e["mean_proximity_ratio"]) for e in elig_evs]))  # type: ignore[index]
        else:
            max_c = med_c = m_bdx = m_h2 = m_prox = None

        return {
            "generation": generation,
            "evaluations": completed,
            "cumulative_control_intervals": cum_intervals,
            "cumulative_stage2_evals": cum_s2_evals,
            "eligible_count": len(elig_scores),
            "ineligible_count": config.population_size - len(elig_scores),
            "max_training_score": float(max(elig_scores)),
            "median_training_score": float(np.median(elig_scores)),
            "max_carry_progress": max_c,
            "median_carry_progress": med_c,
            "mean_body_goal_disp": m_bdx,
            "mean_second_half_carry": m_h2,
            "mean_proximity_ratio": m_prox,
            "species_count": species_count,
            "mean_final_cells": float(np.mean([int(e["final_cells"]) for e in all_evs])),  # type: ignore[index]
            "max_final_cells": int(max(int(e["final_cells"]) for e in all_evs)),  # type: ignore[index]
            "mean_hinges": float(np.mean([int(e["hinges"]) for e in all_evs])),  # type: ignore[index]
            "mean_adhesion_bonds": float(np.mean([int(e["adhesion_bond_count"]) for e in all_evs])),  # type: ignore[index]
            "mean_cycle_count": float(np.mean([int(e["cycle_count"]) for e in all_evs])),  # type: ignore[index]
            "mean_differing_slot_loci": float(np.mean([int(e["differing_slot_loci"]) for e in all_evs])),  # type: ignore[index]
            "mean_profile0_active_loci": float(np.mean([int(e["profile0_active_loci"]) for e in all_evs])),  # type: ignore[index]
        }

    def _run_battery(
        champ_g: NEATGenome,
        champ_slots: InterpreterGenome,
        champ_info: dict[str, object],
        dl: float,
    ) -> dict[str, object]:
        bat = run_carry_v2_champion_battery(champ_g, champ_slots, config, deadline=dl)
        bat["champion_id"] = champ_info["candidate_id"]
        bat["champion_generation"] = champ_info["generation"]
        bat["champion_stage"] = champ_info["stage"]
        bat["champion_slot"] = champ_info["slot"]
        bat["champion_training_score"] = champ_info["training_score"]
        bat["champion_carry_progress"] = champ_info["mean_carry_progress"]
        bat["champion_genotype"] = champ_g.to_dict()
        return bat

    def _verify_obs(evals: list[dict[str, object]]) -> dict[str, object]:
        ac._require(
            {str(e["observed_field_frame"]) for e in evals} == {"body_local"}
            and {str(e["observed_tactile_frame"]) for e in evals} == {"body_local"}
            and {bool(e["observed_tactile_active"]) for e in evals} == {config.tactile_active}
            and {bool(e["observed_adhesion_enabled"]) for e in evals} == {config.use_adhesion},
            "runtime observed config mismatch across trial evaluations",
        )
        return {
            "observed_field_frame": "body_local",
            "observed_tactile_frame": "body_local",
            "observed_tactile_active": config.tactile_active,
            "observed_adhesion_enabled": config.use_adhesion,
        }

    return ac.run_neat_curriculum_trial(
        out_dir=out_dir,
        seed=config.seed,
        population_size=config.population_size,
        generations=config.generations,
        selected_parents=config.selected_parents,
        crossover_prob=config.crossover_prob,
        interspecies_mate_prob=config.interspecies_mate_prob,
        slot_mutation_prob=config.slot_mutation_prob,
        mutation=config.mutation,
        structural=config.structural,
        compatibility=config.compatibility,
        stage2_start_gen=config.stage2_start_gen,
        build_initial_population=lambda: build_initial_carry_v2_population(config),
        evaluate_candidate=_eval,
        metric_names=_METRIC_NAMES,
        int_metric_names=_INT_METRIC_NAMES,
        stage2_only_metric_names=_STAGE2_ONLY_METRIC_NAMES,
        summarize_generation=_summarize,
        config_doc=config_doc,
        provenance=prov,
        trial_timeout_seconds=config.trial_timeout_seconds,
        stage1_label="stage1_taxis",
        stage2_label="stage2_carry",
        run_champion_battery=_run_battery,
        status_extra={
            "condition": config.condition,
            "observed_field_frame": None,
            "observed_tactile_frame": None,
            "observed_tactile_active": None,
            "observed_adhesion_enabled": None,
        },
        verify_observed=_verify_obs,
    )


def _run_carry_v2_trial_worker(config: CarryV2Config, out_dir: str | Path) -> Path:
    """Top-level pickle-safe worker entrypoint for parallel_trials.run_suite_trials."""
    return run_carry_v2_trial(config, out_dir)


# ---------------------------------------------------------------------------
# Loader, Replay Verifier, 3-Axis Comparison, Plots & Split Pilot/Prod CLI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoadedCarryV2Trial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path,
    expected_cfg: CarryV2Config,
    suite_prov: Mapping[str, object],
) -> _LoadedCarryV2Trial:
    status = ac._read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    ac._require(
        status["status"] == "completed"
        and status["observed_field_frame"] == "body_local"
        and status["observed_tactile_frame"] == "body_local"
        and status["observed_tactile_active"] is expected_cfg.tactile_active
        and status["observed_adhesion_enabled"] is expected_cfg.use_adhesion
        and status["failure"] is None
        and status["active_candidate"] is None
        and int(status["completed_evaluations"]) == planned
        and int(status["last_completed_generation"]) == expected_cfg.generations,
        f"{path}: incomplete trial or observed config mismatch",
    )
    cfg_doc = ac._read_json(path / "config.json")
    saved_cfg = _config_from_dict(cfg_doc["config"])
    ac._require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_tactile_carry_v2_slice12r"
        and cfg_doc["condition"] == expected_cfg.condition
        and int(cfg_doc["stage2_start_gen"]) == expected_cfg.stage2_start_gen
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
    ac.verify_arena_provenance_match(
        ac._read_json(path / "provenance.json"),
        suite_prov,
        label_left=str(path),
        label_right="suite_provenance",
    )

    tracker_dict = ac._read_json(path / "tracker.json")
    ac._require(
        InnovationTracker.from_dict(tracker_dict).to_dict() == tracker_dict,
        f"{path}: malformed tracker.json",
    )
    ac._read_json(path / "parent_pools.json")
    ac._read_csv(path / "species_summary.csv")
    battery = ac._read_json(path / "champion_battery.json")

    ac._require(
        battery.get("condition") == expected_cfg.condition
        and int(battery["champion_generation"]) >= expected_cfg.stage2_start_gen
        and battery.get("champion_stage") == "stage2_carry"
        and battery.get("observed_tactile_active") is expected_cfg.tactile_active
        and battery.get("observed_adhesion_enabled") is expected_cfg.use_adhesion,
        f"{path}: champion_battery metadata/stage mismatch",
    )

    iso_arm = battery["train_adult_iso"]
    iso_max = iso_arm.get("max_system_com_displacement")
    ac._require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: train_adult_iso system COM displacement exceeded 1e-12",
    )
    for ep_k, ep_v in iso_arm.get("episodes", {}).items():
        if isinstance(ep_v, Mapping) and ep_v.get("status") == "eligible":
            ep_d = ep_v.get("max_system_com_displacement")
            ac._require(
                ep_d is not None and float(ep_d) <= 1e-12,
                f"{path}: train_adult_iso episode {ep_k} exceeded 1e-12",
            )

    if expected_cfg.zero_tactile_inputs:
        tr_c = battery["train_carry_4ep"].get("mean_carry_progress")
        abl_c = battery["tactile_ablated"].get("mean_carry_progress")
        inv_c = battery["tactile_inverted"].get("mean_carry_progress")
        if tr_c is not None and abl_c is not None:
            ac._require(
                abs(float(tr_c) - float(abl_c)) <= 1e-12,
                f"{path}: curr_no_tactile_adhesion live != tactile_ablated",
            )
        if tr_c is not None and inv_c is not None:
            ac._require(
                abs(float(tr_c) - float(inv_c)) <= 1e-12,
                f"{path}: curr_no_tactile_adhesion live != tactile_inverted",
            )

    recomputed_cls = classify_carry_v2_champion(battery)
    ac._require(
        recomputed_cls == battery["classification"],
        f"{path}: champion classification mismatch",
    )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    ac._require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    inelig_reasons: Counter[str] = Counter()
    default_interp = InterpreterGenome.default().to_dict()

    for line in lines:
        row = json.loads(line)
        ac._require(
            row.get("observed_tactile_active") is expected_cfg.tactile_active
            and row.get("observed_adhesion_enabled") is expected_cfg.use_adhesion,
            f"{path}: candidate {row['candidate_id']} observed mismatch",
        )
        ac._require(
            NEATGenome.from_dict(row["genotype"]).to_dict() == row["genotype"]
            and InterpreterGenome.from_dict(row["interpreter_genotype"]).to_dict()
            == row["interpreter_genotype"],
            f"{path}: genotype round-trip mismatch at {row['candidate_id']}",
        )
        if row["generation"] == 0:
            ac._require(
                row["interpreter_genotype"] == default_interp,
                f"{path}: gen-0 interpreter not default at {row['candidate_id']}",
            )
        if row["status"] == "ineligible":
            ac._require(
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
    go = battery["heldout_goal_ortho_4ep"]

    trial_summary: dict[str, object] = {
        "condition": expected_cfg.condition,
        "stage2_start_gen": expected_cfg.stage2_start_gen,
        "uses_curriculum": expected_cfg.uses_curriculum,
        "zero_tactile_inputs": expected_cfg.zero_tactile_inputs,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "cumulative_control_intervals": int(metrics["cumulative_control_intervals"][-1]),
        "cumulative_stage2_evals": int(metrics["cumulative_stage2_evals"][-1]),
        "champion_id": battery["champion_id"],
        "champion_generation": int(battery["champion_generation"]),
        "champion_training_score": float(battery["champion_training_score"]),
        "summary_label": str(cls["summary_label"]),
        "target_met": bool(cls["target_met"]),
        "is_goal_directed_tactile_carrier": bool(cls["is_goal_directed_tactile_carrier"]),
        "is_active_mobile_carrier": bool(cls["is_active_mobile_carrier"]),
        "is_partial_carrier": bool(cls["is_partial_carrier"]),
        "required_arm_failures": int(cls["required_arm_failures"]),
        "total_battery_physics_failures": int(cls["total_battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_adhesion_bonds": int(battery["adhesion_bond_count"]),
        "champion_cycle_count": int(battery["cycle_count"]),
        "champion_triangle_count": int(battery["triangle_count"]),
        "champion_body_span": float(battery["body_span"]),
        "champion_topology_class": str(battery["topology_class"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "champion_profile0_active_loci": int(battery["profile0_active_loci"]),
        # Trained carry & mobility
        "train_score_mean": ac._opt_float(tr.get("mean_score")),
        "train_carry_mean": ac._opt_float(tr.get("mean_carry_progress")),
        "train_carry_min": ac._opt_float(tr.get("min_carry_progress")),
        "train_approach_mean": ac._opt_float(tr.get("mean_approach_term")),
        "train_second_half_carry": ac._opt_float(tr.get("mean_second_half_carry")),
        "train_net_obj_goal_disp": ac._opt_float(tr.get("mean_net_obj_goal_disp")),
        "train_body_goal_disp": ac._opt_float(tr.get("mean_body_goal_disp")),
        "train_carry_over_body_span": ac._opt_float(tr.get("mean_carry_over_body_span")),
        "train_proximity_ratio": ac._opt_float(tr.get("mean_proximity_ratio")),
        "train_enclosure_angle_deg": ac._opt_float(tr.get("mean_enclosure_angle_deg")),
        "train_object_contact_intervals": int(tr.get("total_object_contact_intervals", 0)),
        "train_self_contact_intervals": int(tr.get("total_self_contact_intervals", 0)),
        "train_tactile_nonzero_intervals": int(tr.get("total_tactile_nonzero_intervals", 0)),
        # Held-out generalization
        "heldout_ortho_carry_mean": ac._opt_float(
            battery["heldout_ortho_carry_4ep"].get("mean_carry_progress")
        ),
        "heldout_wide_carry_mean": ac._opt_float(
            battery["heldout_wide_offset_4ep"].get("mean_carry_progress")
        ),
        "heldout_heavy_carry_mean": ac._opt_float(
            battery["heldout_heavy_obj_2ep"].get("mean_carry_progress")
        ),
        "heldout_goal_ortho_carry_mean": ac._opt_float(go.get("mean_carry_progress")),
        "heldout_goal_ortho_p90": ac._opt_float(go.get("plus90_mean_carry_progress")),
        "heldout_goal_ortho_m90": ac._opt_float(go.get("minus90_mean_carry_progress")),
        "heldout_goal_flip_carry_mean": ac._opt_float(
            battery["heldout_goal_flip_2ep"].get("mean_carry_progress")
        ),
        # Causal ablations
        "tactile_ablated_carry_mean": ac._opt_float(
            battery["tactile_ablated"].get("mean_carry_progress")
        ),
        "tactile_inverted_carry_mean": ac._opt_float(
            battery["tactile_inverted"].get("mean_carry_progress")
        ),
        "tactile_gain_over_ablated": ac._opt_float(cls["tactile_gain_over_ablated"]),
        "tactile_gain_over_inverted": ac._opt_float(cls["tactile_gain_over_inverted"]),
        "field_a_ablated_carry_mean": ac._opt_float(
            battery["field_a_ablated"].get("mean_carry_progress")
        ),
        "field_b_ablated_carry_mean": ac._opt_float(
            battery["field_b_ablated"].get("mean_carry_progress")
        ),
        "field_a_gain_over_ablated": ac._opt_float(cls["field_a_gain_over_ablated"]),
        "field_b_gain_over_ablated": ac._opt_float(cls["field_b_gain_over_ablated"]),
        "both_fields_ablated_carry_mean": ac._opt_float(
            battery["both_fields_ablated"].get("mean_carry_progress")
        ),
        "signaling_ablated_carry_mean": ac._opt_float(
            battery["signaling_ablated"].get("mean_carry_progress")
        ),
        "no_object_free_swim_body_dx": ac._opt_float(
            battery["no_object_free_swim"].get("mean_body_goal_disp")
        ),
        "adult_frozen_drive_max_abs_carry": ac._opt_float(
            battery["adult_frozen_drive"].get("max_abs_carry_progress")
        ),
        "adult_near_recoil_max_abs_carry": ac._opt_float(
            battery["adult_near_recoil_check"].get("max_abs_carry_progress")
        ),
        "adult_axial_only_carry_mean": ac._opt_float(
            battery["adult_axial_only"].get("mean_carry_progress")
        ),
        "adult_adhesion_removed_status": str(
            battery["adult_adhesion_removed"]["status"]
        ),
        "adult_adhesion_removed_carry_mean": ac._opt_float(
            battery["adult_adhesion_removed"].get("mean_carry_progress")
        ),
        "dev_default_interpreter_carry_mean": ac._opt_float(
            battery["dev_default_interpreter"].get("mean_carry_progress")
        ),
        "train_adult_iso_status": str(battery["train_adult_iso"]["status"]),
        "train_adult_iso_max_sys_disp": ac._opt_float(
            battery["train_adult_iso"].get("max_system_com_displacement")
        ),
        "train_adult_iso_forced_contacts": int(
            battery["train_adult_iso"].get("forced_contact_object_contacts", 0)
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
    }
    return _LoadedCarryV2Trial(
        rows=rows,
        initial_pairs=initial_pairs,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_carry_v2_champion_replay(
    battery: Mapping[str, object],
    config: CarryV2Config,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_carry_v2_candidate(
        genome, slot_genome, config, stage="stage2_carry", deadline=deadline
    )
    ac._require(
        eval_res["status"] == "eligible"
        and eval_res["training_score"] == battery["champion_training_score"]
        and eval_res["mean_carry_progress"] == battery["champion_carry_progress"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_carry_v2_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    for k in (
        "champion_id",
        "champion_generation",
        "champion_stage",
        "champion_slot",
        "champion_training_score",
        "champion_carry_progress",
        "champion_genotype",
    ):
        replayed[k] = battery[k]
    ac._require(
        replayed == battery,
        f"champion battery replay mismatch for {config.condition} seed {config.seed}",
    )
    return {
        "condition": config.condition,
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "champion_generation": int(battery["champion_generation"]),  # type: ignore[arg-type]
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "carry_progress": float(eval_res["mean_carry_progress"]),  # type: ignore[arg-type]
        "summary_label": str(replayed["summary_label"]),
        "matched": True,
    }


def _best_stage2_through_gen(
    rows: Sequence[Mapping[str, object]], max_gen: int
) -> dict[str, object]:
    best_row: Mapping[str, object] | None = None
    best_key: tuple[float, int, int] | None = None
    for r in rows:
        g = int(r["generation"])  # type: ignore[arg-type]
        if g > max_gen or r.get("stage") != "stage2_carry" or r.get("status") != "eligible":
            continue
        sc = float(r["training_score"])  # type: ignore[arg-type]
        key = (-sc, g, int(r["slot"]))  # type: ignore[arg-type]
        if best_key is None or key < best_key:
            best_key = key
            best_row = r
    if best_row is None:
        return {
            "max_gen": max_gen,
            "best_candidate_id": None,
            "best_training_score": None,
            "best_carry_progress": None,
            "best_body_goal_disp": None,
        }
    return {
        "max_gen": max_gen,
        "best_candidate_id": str(best_row["candidate_id"]),
        "best_training_score": float(best_row["training_score"]),  # type: ignore[arg-type]
        "best_carry_progress": float(best_row["mean_carry_progress"]),  # type: ignore[arg-type]
        "best_body_goal_disp": float(best_row["mean_body_goal_disp"]),  # type: ignore[arg-type]
    }


def _compute_three_axis_comparison(
    loaded_by_key: Mapping[tuple[str, int], _LoadedCarryV2Trial],
    seeds: Sequence[int],
) -> dict[str, object]:
    """Compare curr_tactile_adhesion vs scratch_tactile_adhesion across 3 matched budget axes."""
    axis_total: list[dict[str, object]] = []
    axis_intervals: list[dict[str, object]] = []
    axis_stage2: list[dict[str, object]] = []

    for seed in seeds:
        curr = loaded_by_key[("curr_tactile_adhesion", seed)]
        scr = loaded_by_key[("scratch_tactile_adhesion", seed)]
        curr_final_gen = int(curr.metrics["generation"][-1])
        scr_final_gen = int(scr.metrics["generation"][-1])
        curr_final_int = int(curr.metrics["cumulative_control_intervals"][-1])
        curr_final_s2 = int(curr.metrics["cumulative_stage2_evals"][-1])

        # Axis 1: Matched total evaluations (final gen vs final gen)
        c1 = _best_stage2_through_gen(curr.rows, curr_final_gen)
        s1 = _best_stage2_through_gen(scr.rows, scr_final_gen)
        d1 = (
            None
            if (c1["best_carry_progress"] is None or s1["best_carry_progress"] is None)
            else float(c1["best_carry_progress"]) - float(s1["best_carry_progress"])  # type: ignore[arg-type]
        )
        axis_total.append(
            {
                "seed": seed,
                "curr_evals": int(curr.metrics["evaluations"][-1]),
                "scratch_evals": int(scr.metrics["evaluations"][-1]),
                "curr_carry": c1["best_carry_progress"],
                "scratch_carry": s1["best_carry_progress"],
                "delta_curr_minus_scratch": d1,
            }
        )

        # Axis 2: Matched cumulative control intervals (~1.09M at full budget)
        scr_ints = scr.metrics["cumulative_control_intervals"]
        le_idx = [i for i, v in enumerate(scr_ints) if int(v) <= curr_final_int]
        match_int_gen = int(le_idx[-1]) if le_idx else 0
        s2_int = _best_stage2_through_gen(scr.rows, match_int_gen)
        d2 = (
            None
            if (c1["best_carry_progress"] is None or s2_int["best_carry_progress"] is None)
            else float(c1["best_carry_progress"]) - float(s2_int["best_carry_progress"])  # type: ignore[arg-type]
        )
        axis_intervals.append(
            {
                "seed": seed,
                "curr_control_intervals": curr_final_int,
                "scratch_matched_gen": match_int_gen,
                "scratch_control_intervals": int(scr_ints[match_int_gen]),
                "curr_carry": c1["best_carry_progress"],
                "scratch_carry": s2_int["best_carry_progress"],
                "delta_curr_minus_scratch": d2,
            }
        )

        # Axis 3: Matched Stage-2 carry evaluations (720 at full budget)
        scr_s2 = scr.metrics["cumulative_stage2_evals"]
        le_s2 = [i for i, v in enumerate(scr_s2) if int(v) <= curr_final_s2]
        match_s2_gen = int(le_s2[-1]) if le_s2 else 0
        s3_ev = _best_stage2_through_gen(scr.rows, match_s2_gen)
        d3 = (
            None
            if (c1["best_carry_progress"] is None or s3_ev["best_carry_progress"] is None)
            else float(c1["best_carry_progress"]) - float(s3_ev["best_carry_progress"])  # type: ignore[arg-type]
        )
        axis_stage2.append(
            {
                "seed": seed,
                "curr_stage2_evals": curr_final_s2,
                "scratch_matched_gen": match_s2_gen,
                "scratch_stage2_evals": int(scr_s2[match_s2_gen]),
                "curr_carry": c1["best_carry_progress"],
                "scratch_carry": s3_ev["best_carry_progress"],
                "delta_curr_minus_scratch": d3,
            }
        )

    def _agg(rows_a: list[dict[str, object]]) -> dict[str, object]:
        cv = [float(r["curr_carry"]) for r in rows_a if r["curr_carry"] is not None]  # type: ignore[arg-type]
        sv = [float(r["scratch_carry"]) for r in rows_a if r["scratch_carry"] is not None]  # type: ignore[arg-type]
        dv = [float(r["delta_curr_minus_scratch"]) for r in rows_a if r["delta_curr_minus_scratch"] is not None]  # type: ignore[arg-type]
        return {
            "per_seed": rows_a,
            "curr_mean_carry": float(np.mean(cv)) if cv else None,
            "scratch_mean_carry": float(np.mean(sv)) if sv else None,
            "mean_delta_curr_minus_scratch": float(np.mean(dv)) if dv else None,
            "curr_wins": sum(1 for x in dv if x > 0.0),
            "n_seeds": len(dv),
        }

    return {
        "matched_total_evals": _agg(axis_total),
        "matched_control_intervals": _agg(axis_intervals),
        "matched_stage2_evals": _agg(axis_stage2),
    }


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
        "goal_directed_tactile_carrier": 3,
        "active_mobile_carrier": 2,
        "partial_carrier": 1,
        "non_carrier": 0,
        "battery_failed": -1,
    }

    def _key(item: tuple[str, int, dict[str, object]]):
        _, seed, bat = item
        lbl = str(bat.get("summary_label", "non_carrier"))
        carry = bat.get("train_carry_4ep", {}).get("mean_carry_progress")  # type: ignore[union-attr]
        bdx = bat.get("train_carry_4ep", {}).get("mean_body_goal_disp")  # type: ignore[union-attr]
        return (
            rank_map.get(lbl, 0),
            -1e9 if carry is None else float(carry),  # type: ignore[arg-type]
            -1e9 if bdx is None else float(bdx),  # type: ignore[arg-type]
            -int(seed),
        )

    cond, seed, chosen = max(pool, key=_key)
    tr = chosen["train_carry_4ep"]
    c_m = tr.get("mean_carry_progress")  # type: ignore[union-attr]
    bdx_m = tr.get("mean_body_goal_disp")  # type: ignore[union-attr]
    label = (
        f"{cond} s{seed} ({chosen['champion_id']}, {chosen['summary_label']}, "
        f"carry={0.0 if c_m is None else float(c_m):+.2f}, "
        f"bdx={0.0 if bdx_m is None else float(bdx_m):+.2f}, "
        f"adh={chosen['adhesion_bond_count']})"
    )
    return cond, seed, chosen, label


def _plot_carry_v2_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
    three_axis: Mapping[str, object],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6))
    ax_tr, ax_3ax, ax_gen, ax_mob = axes.flat

    short_names = [
        "curr_tactile_adhesion\n(2-stage + tactile)",
        "curr_no_tactile_adhesion\n(2-stage, no tactile)",
        "scratch_tactile_adhesion\n(scratch + tactile)",
    ]
    xc = np.arange(len(CARRY_V2_CONDITIONS))

    def _means(key: str) -> list[float]:
        out = []
        for cond in CARRY_V2_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["condition"] == cond and r[key] is not None
            ]
            out.append(float(np.mean(vals)) if vals else 0.0)
        return out

    # Panel 1: Trained carry & causal ablations
    w1 = 0.13
    for off, key, lbl, col in (
        (-2.5 * w1, "train_carry_mean", "Live Carry Mean", "tab:blue"),
        (-1.5 * w1, "train_carry_min", "Live Carry Min", "#1d3557"),
        (-0.5 * w1, "tactile_ablated_carry_mean", "Tactile Ablated", "gray"),
        (0.5 * w1, "tactile_inverted_carry_mean", "Tactile Inverted", "firebrick"),
        (1.5 * w1, "field_a_ablated_carry_mean", "Field A Ablated", "teal"),
        (2.5 * w1, "field_b_ablated_carry_mean", "Field B Ablated", "darkorange"),
    ):
        ax_tr.bar(xc + off, _means(key), width=w1, color=col, label=lbl)
    ax_tr.axhline(0.0, color="black", linewidth=0.8)
    ax_tr.axhline(1.50, color="tab:blue", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_tr.set_xticks(xc, short_names, fontsize=8.0)
    ax_tr.set_ylabel("Pure carry_progress (cells)")
    ax_tr.set_title(f"Trained Carry & Causal Ablations (n={len(seeds)}/cond)")
    ax_tr.legend(fontsize=7.1, ncol=2)
    ax_tr.grid(alpha=0.3, axis="y")

    # Panel 2: 3-Axis Curriculum vs Scratch comparison
    ax_labels = ("Matched Total\nEvals (1,200)", "Matched Control\nIntervals (~1.09M)", "Matched Stage-2\nEvals (720)")
    ax_keys = ("matched_total_evals", "matched_control_intervals", "matched_stage2_evals")
    x3 = np.arange(3)
    curr_v = [float(three_axis[k]["curr_mean_carry"] or 0.0) for k in ax_keys]  # type: ignore[index]
    scr_v = [float(three_axis[k]["scratch_mean_carry"] or 0.0) for k in ax_keys]  # type: ignore[index]
    ax_3ax.bar(x3 - 0.18, curr_v, width=0.34, color="tab:blue", label="curr_tactile_adhesion")
    ax_3ax.bar(x3 + 0.18, scr_v, width=0.34, color="tab:purple", label="scratch_tactile_adhesion")
    for i, (cv, sv) in enumerate(zip(curr_v, scr_v)):
        ax_3ax.text(i - 0.18, cv + 0.03, f"{cv:+.2f}", ha="center", va="bottom", fontsize=7.6)
        ax_3ax.text(i + 0.18, sv + 0.03, f"{sv:+.2f}", ha="center", va="bottom", fontsize=7.6)
    ax_3ax.axhline(0.0, color="black", linewidth=0.8)
    ax_3ax.set_xticks(x3, ax_labels, fontsize=8.2)
    ax_3ax.set_ylabel("Best Stage-2 carry_progress (cells)")
    ax_3ax.set_title("3-Axis Curriculum vs Scratch Comparison")
    ax_3ax.legend(fontsize=7.8)
    ax_3ax.grid(alpha=0.3, axis="y")

    # Panel 3: Held-out generalization including goal_ortho +90/-90
    w3 = 0.14
    for off, key, lbl, col in (
        (-2.0 * w3, "heldout_ortho_carry_mean", "Ortho 90/270", "tab:purple"),
        (-1.0 * w3, "heldout_wide_carry_mean", "Wide (±0.90)", "darkorange"),
        (0.0 * w3, "heldout_heavy_carry_mean", "Heavy (m=2.0)", "brown"),
        (1.0 * w3, "heldout_goal_ortho_p90", "Goal B +90°", "#2a9d8f"),
        (2.0 * w3, "heldout_goal_ortho_m90", "Goal B -90°", "#e76f51"),
    ):
        ax_gen.bar(xc + off, _means(key), width=w3, color=col, label=lbl)
    ax_gen.axhline(0.0, color="black", linewidth=0.8)
    ax_gen.axhline(0.25, color="#2a9d8f", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_gen.set_xticks(xc, short_names, fontsize=8.0)
    ax_gen.set_ylabel("Pure carry_progress (cells)")
    ax_gen.set_title("Held-Out Generalization & Rotated Goal B (±90°)")
    ax_gen.legend(fontsize=7.2, ncol=2)
    ax_gen.grid(alpha=0.3, axis="y")

    # Panel 4: Mobility, Proximity Ratio, 2D Adhesion & Labels
    w4 = 0.18
    for off, key, lbl, col in (
        (-1.5 * w4, "train_body_goal_disp", "Body goal dx", "#2a9d8f"),
        (-0.5 * w4, "train_second_half_carry", "2nd-half carry", "seagreen"),
        (0.5 * w4, "train_proximity_ratio", "Proximity ratio", "tab:blue"),
        (1.5 * w4, "champion_adhesion_bonds", "Adhesion bonds", _ADHESION_COLOR),
    ):
        ax_mob.bar(xc + off, _means(key), width=w4, color=col, label=lbl)
    for i_a, cond in enumerate(CARRY_V2_CONDITIONS):
        counts = Counter(
            str(r["summary_label"]) for r in per_trial if r["condition"] == cond
        )
        cls_txt = "\n".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        ax_mob.text(
            float(i_a),
            0.03,
            cls_txt,
            transform=ax_mob.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.6,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.86},
        )
    ax_mob.axhline(0.0, color="black", linewidth=0.8)
    ax_mob.set_xticks(xc, short_names, fontsize=8.0)
    ax_mob.set_ylabel("Cells / Ratio / Count")
    ax_mob.set_title("Mobility, Proximity Ratio, 2D Adhesion & Labels")
    ax_mob.legend(fontsize=7.3)
    ax_mob.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Slice 12-R: 31-Input Scented Disk + Goal Field B + Local Tactile Mobile Carry",
        fontsize=11.6,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _pilot_seed0_adult_iso_ok(battery: Mapping[str, object]) -> bool:
    if int(battery.get("required_arm_failures", 1)) != 0:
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
    compare_timeout_seconds: float,
) -> dict[str, object]:
    pilot_analysis_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + compare_timeout_seconds
    manifest = ac._read_json(pilot_suite_dir / "suite.json")
    tpl = _config_from_dict(manifest["template"])
    prov = manifest["provenance"]

    init_ref = None
    per_trial: list[dict[str, object]] = []
    replays: list[dict[str, object]] = []

    for cond in CARRY_V2_CONDITIONS:
        cppn_runner._remaining(deadline)
        cfg = replace(tpl, seed=0, condition=cond)
        loaded = _load_and_verify_trial(
            pilot_suite_dir / "first" / cond / "seed_0", cfg, prov
        )
        if init_ref is None:
            init_ref = loaded.initial_pairs
        else:
            ac._require(
                loaded.initial_pairs == init_ref,
                "pilot seed-0 initial population mismatch across conditions",
            )
        replays.append(
            verify_carry_v2_champion_replay(loaded.battery, cfg, deadline=deadline)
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


def compare_carry_v2_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
    require_physics_backend: str | None = None,
) -> dict[str, object]:
    """Unified Slice 12-R comparator (0->pilot_suite, 1..2->prod_suite) with full SHA-256 & 4-key backend checks."""
    root = Path(run_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status: dict[str, object] = {"status": "running", "failure": None}
    cppn_runner._write_json(out / "status.json", status)

    try:
        gate = ac._read_json(root / "pilot_gate.json")
        pilot_suite_dir = root / "pilot_suite"
        prod_suite_dir = root / "prod_suite"
        pilot_manifest = ac._read_json(pilot_suite_dir / "suite.json")
        prod_manifest = ac._read_json(prod_suite_dir / "suite.json")

        pilot_tpl = _config_from_dict(pilot_manifest["template"])
        prod_tpl = _config_from_dict(prod_manifest["template"])
        gate_tpl = _config_from_dict(gate["template"])
        eff_timeout = (
            prod_tpl.compare_timeout_seconds
            if compare_timeout_seconds is None
            else float(compare_timeout_seconds)
        )
        deadline = started + eff_timeout

        ac._require(
            gate.get("schema_version") == 1 and gate.get("passed") is True,
            "pilot_gate.json did not pass",
        )
        ac._verify_pilot_suite_file_hashes(
            pilot_suite_dir, gate["pilot_suite_file_sha256"]
        )
        ac._require(
            pilot_manifest["schema_version"] == 1
            and pilot_manifest["suite_role"] == "pilot"
            and pilot_manifest["status"] == "trials_completed"
            and ac._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
            and int(pilot_manifest["completed_trials"]) == len(CARRY_V2_CONDITIONS)
            and pilot_manifest["failure"] is None,
            "pilot_suite incomplete or plan mismatch",
        )
        ac._require(
            prod_manifest["schema_version"] == 1
            and prod_manifest["suite_role"] == "production"
            and prod_manifest["status"] == "trials_completed"
            and ac._seeds_tuple(prod_manifest["seeds"]) == PRODUCTION_REMAINING_SEEDS
            and int(prod_manifest["completed_trials"]) == 2 * len(CARRY_V2_CONDITIONS)
            and prod_manifest["failure"] is None,
            "prod_suite incomplete or plan mismatch",
        )

        # Full provenance & strict 4-key backend_provenance match across gate, pilot, prod, part_a, and current!
        current_prov = ac.build_arena_provenance(
            deadline, extra_source_paths=(_SELF_REL_PATH,)
        )
        ac.check_required_physics_backend(
            current_prov["backend_provenance"],  # type: ignore[arg-type]
            require_physics_backend,
        )
        ac.verify_arena_provenance_match(
            gate["provenance"], pilot_manifest["provenance"],
            label_left="pilot_gate", label_right="pilot_suite",
        )
        ac.verify_arena_provenance_match(
            pilot_manifest["provenance"], prod_manifest["provenance"],
            label_left="pilot_suite", label_right="prod_suite",
        )
        ac.verify_arena_provenance_match(
            pilot_manifest["provenance"], current_prov,
            label_left="pilot_suite", label_right="current_repo",
            exclude_paths=(_SELF_REL_PATH,),
        )
        ac.verify_backend_provenance_match(
            pilot_manifest["backend_provenance"], prod_manifest["backend_provenance"],
            label_left="pilot_suite", label_right="prod_suite",
        )
        ac.verify_backend_provenance_match(
            pilot_manifest["backend_provenance"],
            current_prov["backend_provenance"],  # type: ignore[arg-type]
            label_left="pilot_suite", label_right="current_backend",
        )
        part_a_path = root / "part_a" / "part_a_summary.json"
        if part_a_path.exists():
            part_a_doc = ac._read_json(part_a_path)
            ac.verify_arena_provenance_match(
                part_a_doc["provenance"], pilot_manifest["provenance"],
                label_left="part_a_summary", label_right="pilot_suite",
            )

        ac._require(
            _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
            and _template_parity_key(pilot_tpl) == _template_parity_key(prod_tpl),
            "pilot and production template config mismatch",
        )

        loaded_by_key: dict[tuple[str, int], _LoadedCarryV2Trial] = {}
        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        tactile_deltas: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in ALL_SEEDS:
            seed_suite_dir = pilot_suite_dir if seed == 0 else prod_suite_dir
            seed_init_ref = None
            by_cond: dict[str, _LoadedCarryV2Trial] = {}
            for cond in CARRY_V2_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(prod_tpl, seed=seed, condition=cond)
                loaded = _load_and_verify_trial(
                    seed_suite_dir / "first" / cond / f"seed_{seed}",
                    cfg,
                    pilot_manifest["provenance"],
                )
                if seed_init_ref is None:
                    seed_init_ref = loaded.initial_pairs
                else:
                    ac._require(
                        loaded.initial_pairs == seed_init_ref,
                        f"seed {seed}: initial population mismatch across conditions",
                    )
                restored_genotypes += len(loaded.rows)
                by_cond[cond] = loaded
                loaded_by_key[(cond, seed)] = loaded
                battery_entries.append((cond, seed, loaded.battery))
                per_trial.append(loaded.summary)
                if verify_replays:
                    replay_records.append(
                        verify_carry_v2_champion_replay(
                            loaded.battery, cfg, deadline=deadline
                        )
                    )

            s_ct = by_cond["curr_tactile_adhesion"].summary
            s_cnt = by_cond["curr_no_tactile_adhesion"].summary
            dc = (
                None
                if (s_ct["train_carry_mean"] is None or s_cnt["train_carry_mean"] is None)
                else float(s_ct["train_carry_mean"]) - float(s_cnt["train_carry_mean"])  # type: ignore[arg-type]
            )
            tactile_deltas.append(
                {
                    "seed": seed,
                    "curr_tactile_carry": s_ct["train_carry_mean"],
                    "curr_no_tactile_carry": s_cnt["train_carry_mean"],
                    "delta_carry_mean": dc,
                }
            )

        three_axis = _compute_three_axis_comparison(loaded_by_key, ALL_SEEDS)

        cppn_runner._remaining(deadline)
        ac._write_csv(out / "summary.csv", per_trial)
        _plot_carry_v2_comparison(
            out / "carry_v2_comparison.png", ALL_SEEDS, per_trial, three_axis
        )

        def _render_champ_gif(
            gif_name: str, key_name: str, bat: Mapping[str, object], lbl: str
        ) -> None:
            tr_eps = bat["train_carry_4ep"]["episodes"]  # type: ignore[index]
            _save_4panel_carry_v2_gif(
                out / gif_name,
                cell_ids=bat["cell_ids"],  # type: ignore[arg-type]
                bonds=bat["bonds"],  # type: ignore[arg-type]
                adhesion_bonds=bat.get("adhesion_bonds", ()),  # type: ignore[arg-type]
                panel_entries=(
                    ("1. East 0 deg (+0.50)", tr_eps["ep0_east_left"]),
                    ("2. East 0 deg (-0.50)", tr_eps["ep1_east_right"]),
                    ("3. West 180 deg (+0.50)", tr_eps["ep2_west_left"]),
                    ("4. West 180 deg (-0.50)", tr_eps["ep3_west_right"]),
                ),
                com_origin=bat["com_origin"],  # type: ignore[arg-type]
                disk_radius=prod_tpl.object_radius,
                label_prefix=lbl,
                fps=6,
                keyframe_png_path=out / key_name,
            )

        gifs_generated: dict[str, dict[str, object]] = {}
        for gif_key, cond_f, prefix in (
            ("best_curr_tactile", "curr_tactile_adhesion", "Best curr_tactile"),
            ("best_scratch_tactile", "scratch_tactile_adhesion", "Best scratch_tactile"),
            ("best_curr_no_tactile", "curr_no_tactile_adhesion", "Best curr_no_tactile"),
        ):
            bc, bs, bbat, blbl = _select_best_champion(
                battery_entries, filter_cond=cond_f
            )
            _render_champ_gif(
                f"{gif_key}.gif",
                f"{gif_key}_keyframe.png",
                bbat,
                f"{prefix}: {blbl}",
            )
            gifs_generated[gif_key] = {
                "condition": bc,
                "seed": bs,
                "champion_id": bbat["champion_id"],
                "summary_label": bbat["summary_label"],
            }

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in CARRY_V2_CONDITIONS:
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
                "mean_train_score": _mean_opt("train_score_mean"),
                "mean_train_carry": _mean_opt("train_carry_mean"),
                "mean_train_carry_min": _mean_opt("train_carry_min"),
                "mean_train_approach": _mean_opt("train_approach_mean"),
                "mean_body_goal_disp": _mean_opt("train_body_goal_disp"),
                "mean_second_half_carry": _mean_opt("train_second_half_carry"),
                "mean_proximity_ratio": _mean_opt("train_proximity_ratio"),
                "mean_tactile_gain_over_ablated": _mean_opt("tactile_gain_over_ablated"),
                "mean_tactile_gain_over_inverted": _mean_opt("tactile_gain_over_inverted"),
                "mean_field_a_gain_over_ablated": _mean_opt("field_a_gain_over_ablated"),
                "mean_field_b_gain_over_ablated": _mean_opt("field_b_gain_over_ablated"),
                "mean_heldout_ortho_carry": _mean_opt("heldout_ortho_carry_mean"),
                "mean_heldout_wide_carry": _mean_opt("heldout_wide_carry_mean"),
                "mean_heldout_heavy_carry": _mean_opt("heldout_heavy_carry_mean"),
                "mean_heldout_goal_ortho_p90": _mean_opt("heldout_goal_ortho_p90"),
                "mean_heldout_goal_ortho_m90": _mean_opt("heldout_goal_ortho_m90"),
                "mean_champion_cells": _mean_opt("champion_cells"),
                "mean_champion_adhesion_bonds": _mean_opt("champion_adhesion_bonds"),
                "mean_champion_cycle_count": _mean_opt("champion_cycle_count"),
                "max_train_adult_iso_sys_disp": (
                    float(np.max(iso_vals)) if iso_vals else None
                ),
                "target_met_count": sum(1 for r in c_rows if r["target_met"]),
                "summary_label_counts": dict(
                    Counter(str(r["summary_label"]) for r in c_rows)
                ),
                "total_ineligible": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
            }

        planned = prod_tpl.population_size * (prod_tpl.generations + 1)
        tac_dvals = [float(d["delta_carry_mean"]) for d in tactile_deltas if d["delta_carry_mean"] is not None]  # type: ignore[arg-type]
        summary: dict[str, object] = {
            "status": "completed",
            "experiment": "neat_tactile_carry_v2_slice12r",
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
            "backend_provenance": pilot_manifest["backend_provenance"],
            "initial_populations_match": True,
            "three_axis_curriculum_vs_scratch": three_axis,
            "causal_tactile_comparison": {
                "treatment": "curr_tactile_adhesion",
                "control": "curr_no_tactile_adhesion",
                "per_seed_deltas": tactile_deltas,
                "mean_delta_carry_mean": float(np.mean(tac_dvals)) if tac_dvals else None,
            },
            "champion_replays_verified": len(replay_records),
            "champion_replay_matches": (
                all(bool(r["matched"]) for r in replay_records) if verify_replays else None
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
        }
        cppn_runner._write_json(out / "summary.json", summary)
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
        return summary
    except ac._SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        cppn_runner._write_json(out / "status.json", status)
        raise


def _make_orchestrator_kwargs(
    template: CarryV2Config,
    *,
    max_workers: int,
    suite_timeout_seconds: float | None,
    compare_timeout_seconds: float | None,
    require_physics_backend: str | None,
) -> dict[str, object]:
    eff_suite_to = (
        template.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    eff_cmp_to = (
        template.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    cfg_t = replace(
        template,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
    )

    def _build_tasks(suite_dir: Path, seeds: Sequence[int]) -> list[ac.SuiteTrialTask]:
        tasks: list[ac.SuiteTrialTask] = []
        for rep in REPLICATES:
            for seed in seeds:
                for cond in CARRY_V2_CONDITIONS:
                    out = suite_dir / rep / cond / f"seed_{seed}"
                    tasks.append(
                        ac.SuiteTrialTask(
                            label=str(out.relative_to(suite_dir)),
                            out_dir=out,
                            config=replace(cfg_t, seed=seed, condition=cond),
                            template_trial_timeout=cfg_t.trial_timeout_seconds,
                        )
                    )
        return tasks

    def _pilot_checks(
        pilot_suite_dir: Path, pilot_ver: Mapping[str, object]
    ) -> dict[str, bool]:
        bats = {
            c: ac._read_json(pilot_suite_dir / "first" / c / "seed_0" / "champion_battery.json")
            for c in CARRY_V2_CONDITIONS
        }
        return {
            "all_3_seed0_adult_iso_le_1e_12": all(
                _pilot_seed0_adult_iso_ok(bats[c]) for c in CARRY_V2_CONDITIONS
            )
        }

    def _pilot_desc(pilot_ver: Mapping[str, object]) -> dict[str, object]:
        per_c = {str(r["condition"]): r for r in pilot_ver["per_trial"]}  # type: ignore[union-attr]
        return {
            cond: {
                "champion_id": per_c[cond]["champion_id"],
                "champion_generation": per_c[cond]["champion_generation"],
                "champion_training_score": per_c[cond]["champion_training_score"],
                "train_carry_mean": per_c[cond]["train_carry_mean"],
                "train_body_goal_disp": per_c[cond]["train_body_goal_disp"],
                "train_proximity_ratio": per_c[cond]["train_proximity_ratio"],
                "tactile_gain_over_ablated": per_c[cond]["tactile_gain_over_ablated"],
                "champion_adhesion_bonds": per_c[cond]["champion_adhesion_bonds"],
                "summary_label": per_c[cond]["summary_label"],
                "target_met": per_c[cond]["target_met"],
                "total_ineligible": int(per_c[cond]["total_ineligible"]),
                "required_arm_failures": int(per_c[cond]["required_arm_failures"]),
            }
            for cond in CARRY_V2_CONDITIONS
        }

    return dict(
        worker_module="experiments.body_observation.neat_tactile_carry_v2",
        worker_func="_run_carry_v2_trial_worker",
        template_dict=asdict(cfg_t),
        template_key=_template_parity_key(cfg_t),
        template_key_from_dict=lambda d: _template_parity_key(_config_from_dict(d)),
        pilot_seeds=PILOT_SEEDS,
        production_seeds=PRODUCTION_REMAINING_SEEDS,
        conditions=CARRY_V2_CONDITIONS,
        replicates=REPLICATES,
        build_tasks=_build_tasks,
        trial_timeout_seconds=cfg_t.trial_timeout_seconds,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
        max_workers=max_workers,
        approved_budget_for_seeds=lambda s: (
            (ac._seeds_tuple(s) in (PILOT_SEEDS, PRODUCTION_REMAINING_SEEDS))
            and cfg_t.approved_budget
        ),
        run_part_a=lambda pa_dir: run_part_a_diagnostics(pa_dir, config=cfg_t),
        verify_pilot_analysis=_verify_pilot_only_analysis,
        pilot_operational_checks=_pilot_checks,
        pilot_descriptive_stats=_pilot_desc,
        run_unified_analysis=lambda r, o, t: compare_carry_v2_suite(
            r,
            o,
            compare_timeout_seconds=t,
            verify_replays=True,
            require_physics_backend=require_physics_backend,
        ),
        extra_source_paths=(_SELF_REL_PATH,),
        require_physics_backend=require_physics_backend,
        inline_callable=_run_carry_v2_trial_worker,
    )


def run_pilot_suite(
    run_root: str | Path,
    *,
    template: CarryV2Config | None = None,
    max_workers: int = 3,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
    require_physics_backend: str | None = None,
) -> dict[str, object]:
    cfg_t = CarryV2Config() if template is None else template
    kw = _make_orchestrator_kwargs(
        cfg_t,
        max_workers=max_workers,
        suite_timeout_seconds=suite_timeout_seconds,
        compare_timeout_seconds=compare_timeout_seconds,
        require_physics_backend=require_physics_backend,
    )
    return ac.run_split_pilot_production(
        mode="pilot", run_root=run_root, analysis_out_dir=None, **kw  # type: ignore[arg-type]
    )


def run_production_suite(
    run_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    template: CarryV2Config | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
    require_physics_backend: str | None = None,
) -> dict[str, object]:
    cfg_t = CarryV2Config() if template is None else template
    kw = _make_orchestrator_kwargs(
        cfg_t,
        max_workers=max_workers,
        suite_timeout_seconds=suite_timeout_seconds,
        compare_timeout_seconds=compare_timeout_seconds,
        require_physics_backend=require_physics_backend,
    )
    return ac.run_split_pilot_production(
        mode="production", run_root=run_root, analysis_out_dir=out_dir, **kw  # type: ignore[arg-type]
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--part-a", "--part-a-only", dest="part_a", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--production", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--suite-timeout", type=float, default=14400.0)
    parser.add_argument("--compare-timeout", type=float, default=1800.0)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument(
        "--allow-any-backend",
        action="store_true",
        help="Allow non-Numba backend (tests/diagnostics); production CLI defaults to numba.",
    )
    args = parser.parse_args(argv)

    cfg = (
        CarryV2Config()
        if args.config_json is None
        else _config_from_dict(ac._read_json(args.config_json))
    )
    req_backend = None if args.allow_any_backend else "numba"

    if args.part_a:
        ac.check_required_physics_backend(ac.get_backend_provenance(), req_backend)
        args.run_root.mkdir(parents=True, exist_ok=True)
        part_a = run_part_a_diagnostics(args.run_root / "part_a", config=cfg)
        print(
            json.dumps(
                {
                    "all_passed": part_a["all_passed"],
                    "checks": part_a["checks"],
                    "live_carry_mean": part_a["train_live"]["mean_carry_progress"],
                    "live_carry_min": part_a["train_live"]["min_carry_progress"],
                    "live_body_goal_disp": part_a["train_live"]["mean_body_goal_disp"],
                    "live_second_half_carry": part_a["train_live"]["mean_second_half_carry"],
                    "live_proximity_ratio": part_a["train_live"]["mean_proximity_ratio"],
                    "live_minus_field_a_abl": part_a["live_minus_field_a_abl"],
                    "live_minus_field_b_abl": part_a["live_minus_field_b_abl"],
                    "live_minus_tactile_abl": part_a["live_minus_tactile_abl"],
                    "live_minus_tactile_inv": part_a["live_minus_tactile_inv"],
                    "rotation_90deg_invariance": part_a["rotation_90deg_invariance"],
                    "adult_frozen_drive_max_abs": part_a["adult_frozen_drive"]["max_abs_carry_progress"],
                    "adult_near_recoil_max_abs": part_a["adult_near_recoil_check"]["max_abs_carry_progress"],
                    "adult_iso_max_sys_disp": part_a["train_adult_iso"]["max_system_com_displacement"],
                    "forced_iso_max_sys_disp": part_a["forced_contact_iso"]["max_system_com_displacement"],
                    "forced_iso_contacts": part_a["forced_contact_iso"]["total_object_contact_intervals"],
                    "adhered_part_a": part_a["adhered_part_a"],
                    "timing_16cell_adhered": part_a["timing_16cell_adhered"],
                    "power_status": part_a["power_status"],
                    "backend_provenance": part_a["backend_provenance"],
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
            template=cfg,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
            require_physics_backend=req_backend,
        )
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            sys.exit(1)
        return

    if args.production:
        summary = run_production_suite(
            args.run_root,
            out_dir=args.out_dir,
            template=cfg,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
            require_physics_backend=req_backend,
        )
    else:
        out_dir = args.run_root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_carry_v2_suite(
            args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
            require_physics_backend=req_backend,
        )
    print(
        f"Slice 12-R mobile carry v2 completed: {summary['trials']} trials "
        f"(pilot={summary['pilot_trials']}, prod={summary['production_trials']}), "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"total_suite_elapsed={summary['total_suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
