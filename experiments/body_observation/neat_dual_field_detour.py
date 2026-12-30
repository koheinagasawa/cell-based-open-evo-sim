"""Strategy D Isolated-Arena Track Slice 11: 2-channel attractant/repellent differentiation & zero-shot hazard avoidance."""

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
from simulation.bending_organism import BendingOrganismWorld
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
from simulation.fields import FieldChannel
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

FieldFrame = Literal["world", "body_local"]
DualFieldCondition = Literal[
    "dual_field_local",
    "attract_only_control",
    "dual_field_world_control",
]
DUAL_CONDITIONS: tuple[DualFieldCondition, ...] = (
    "dual_field_local",
    "attract_only_control",
    "dual_field_world_control",
)
DUAL_CONDITION_SPECS: dict[DualFieldCondition, dict[str, object]] = {
    "dual_field_local": {
        "field_frame": "body_local",
        "zero_secondary_field_inputs": False,
    },
    "attract_only_control": {
        "field_frame": "body_local",
        "zero_secondary_field_inputs": True,
    },
    "dual_field_world_control": {
        "field_frame": "world",
        "zero_secondary_field_inputs": False,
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
    "species_count",
    "mean_final_cells",
    "max_final_cells",
    "mean_hinges",
    "mean_episode_displacement",
    "mean_differing_slot_loci",
    "mean_profile0_active_loci",
)

_FOOD_COLOR = "#2a9d8f"
_TOXIN_COLOR = "#d62828"
_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_BOND_COLOR = "#222222"


# ---------------------------------------------------------------------------
# Episode Specifications & Declarative 18-Arm Unified Champion Battery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualFieldEpisodeSpec:
    episode_id: str
    kind: Literal["food", "toxin", "detour"]
    food_angle_deg: float | None
    toxin_angle_deg: float | None
    display_label: str
    mirror_pair_key: str | None = None
    toxin_side: Literal["left", "right"] | None = None


TRAIN_DISCRIM_SPECS: tuple[DualFieldEpisodeSpec, ...] = (
    DualFieldEpisodeSpec("ep0_food_0", "food", 0.0, None, "Food A @0 deg"),
    DualFieldEpisodeSpec("ep1_food_180", "food", 180.0, None, "Food A @180 deg"),
    DualFieldEpisodeSpec("ep2_toxin_0", "toxin", None, 0.0, "Toxin B @0 deg"),
    DualFieldEpisodeSpec("ep3_toxin_180", "toxin", None, 180.0, "Toxin B @180 deg"),
)

HELDOUT_ORTHO_DISCRIM_SPECS: tuple[DualFieldEpisodeSpec, ...] = (
    DualFieldEpisodeSpec("ep0_food_90", "food", 90.0, None, "Food A @90 deg"),
    DualFieldEpisodeSpec("ep1_food_270", "food", 270.0, None, "Food A @270 deg"),
    DualFieldEpisodeSpec("ep2_toxin_90", "toxin", None, 90.0, "Toxin B @90 deg"),
    DualFieldEpisodeSpec("ep3_toxin_270", "toxin", None, 270.0, "Toxin B @270 deg"),
)

HELDOUT_DIAG_DISCRIM_SPECS: tuple[DualFieldEpisodeSpec, ...] = (
    DualFieldEpisodeSpec("ep0_food_45", "food", 45.0, None, "Food A @45 deg"),
    DualFieldEpisodeSpec("ep1_food_225", "food", 225.0, None, "Food A @225 deg"),
    DualFieldEpisodeSpec("ep2_toxin_45", "toxin", None, 45.0, "Toxin B @45 deg"),
    DualFieldEpisodeSpec("ep3_toxin_225", "toxin", None, 225.0, "Toxin B @225 deg"),
)

FOOD_ONLY_4DIR_SPECS: tuple[DualFieldEpisodeSpec, ...] = (
    DualFieldEpisodeSpec("food_0", "food", 0.0, None, "Food A @0 deg"),
    DualFieldEpisodeSpec("food_90", "food", 90.0, None, "Food A @90 deg"),
    DualFieldEpisodeSpec("food_180", "food", 180.0, None, "Food A @180 deg"),
    DualFieldEpisodeSpec("food_270", "food", 270.0, None, "Food A @270 deg"),
)

TOXIN_ONLY_4DIR_SPECS: tuple[DualFieldEpisodeSpec, ...] = (
    DualFieldEpisodeSpec("toxin_0", "toxin", None, 0.0, "Toxin B @0 deg"),
    DualFieldEpisodeSpec("toxin_90", "toxin", None, 90.0, "Toxin B @90 deg"),
    DualFieldEpisodeSpec("toxin_180", "toxin", None, 180.0, "Toxin B @180 deg"),
    DualFieldEpisodeSpec("toxin_270", "toxin", None, 270.0, "Toxin B @270 deg"),
)


def _build_detour_specs(
    base_angles: tuple[float, ...], offset_deg: float
) -> tuple[DualFieldEpisodeSpec, ...]:
    specs: list[DualFieldEpisodeSpec] = []
    for base in base_angles:
        b_int = int(round(base))
        specs.append(
            DualFieldEpisodeSpec(
                episode_id=f"det_{b_int}_pos",
                kind="detour",
                food_angle_deg=float(base),
                toxin_angle_deg=float(base + offset_deg),
                display_label=f"Detour {b_int} deg (+{offset_deg:g} deg B)",
                mirror_pair_key=str(b_int),
                toxin_side="left",
            )
        )
        specs.append(
            DualFieldEpisodeSpec(
                episode_id=f"det_{b_int}_neg",
                kind="detour",
                food_angle_deg=float(base),
                toxin_angle_deg=float(base - offset_deg),
                display_label=f"Detour {b_int} deg (-{offset_deg:g} deg B)",
                mirror_pair_key=str(b_int),
                toxin_side="right",
            )
        )
    return tuple(specs)


DETOUR_0_180_SPECS: tuple[DualFieldEpisodeSpec, ...] = _build_detour_specs(
    (0.0, 180.0), 12.0
)
DETOUR_90_270_SPECS: tuple[DualFieldEpisodeSpec, ...] = _build_detour_specs(
    (90.0, 270.0), 12.0
)


@dataclass(frozen=True)
class DualBatteryArmSpec:
    name: str
    kind: Literal["discrim", "detour", "dev_default_interpreter"]
    spec_key: str | None = None
    use_iso_physics: bool = False
    drive_off: bool = False
    axial_only: bool = False
    zero_field_inputs: bool = False
    invert_field_gradient: bool = False
    force_zero_secondary: bool = False
    invert_secondary_field_gradient: bool = False
    zero_bond_signals: bool = False
    use_frozen_drive: bool = False
    record_frames: bool = False


BATTERY_ARM_SPECS: tuple[DualBatteryArmSpec, ...] = (
    DualBatteryArmSpec(
        "train_discrim_4ep", "discrim", "train_discrim", record_frames=True
    ),
    DualBatteryArmSpec(
        "heldout_ortho_discrim_4ep", "discrim", "heldout_ortho_discrim"
    ),
    DualBatteryArmSpec(
        "heldout_diag_discrim_4ep", "discrim", "heldout_diag_discrim"
    ),
    DualBatteryArmSpec("food_only_4dir", "discrim", "food_only_4dir"),
    DualBatteryArmSpec("toxin_only_4dir", "discrim", "toxin_only_4dir"),
    DualBatteryArmSpec(
        "toxin_only_grad_inv",
        "discrim",
        "toxin_only_4dir",
        invert_secondary_field_gradient=True,
    ),
    DualBatteryArmSpec(
        "food_only_grad_inv",
        "discrim",
        "food_only_4dir",
        invert_field_gradient=True,
    ),
    DualBatteryArmSpec(
        "zeroshot_detour_0_180", "detour", "detour_0_180", record_frames=True
    ),
    DualBatteryArmSpec("zeroshot_detour_90_270", "detour", "detour_90_270"),
    DualBatteryArmSpec(
        "zeroshot_detour_secondary_ablated",
        "detour",
        "detour_0_180",
        force_zero_secondary=True,
    ),
    DualBatteryArmSpec(
        "zeroshot_detour_secondary_grad_inv",
        "detour",
        "detour_0_180",
        invert_secondary_field_gradient=True,
    ),
    DualBatteryArmSpec(
        "train_both_fields_ablated",
        "discrim",
        "train_discrim",
        zero_field_inputs=True,
        force_zero_secondary=True,
    ),
    DualBatteryArmSpec(
        "train_signaling_ablated",
        "discrim",
        "train_discrim",
        zero_bond_signals=True,
    ),
    DualBatteryArmSpec(
        "train_adult_iso", "discrim", "train_discrim", use_iso_physics=True
    ),
    DualBatteryArmSpec("train_drive_off", "discrim", "train_discrim", drive_off=True),
    DualBatteryArmSpec(
        "train_frozen_drive", "discrim", "train_discrim", use_frozen_drive=True
    ),
    DualBatteryArmSpec("train_axial_only", "discrim", "train_discrim", axial_only=True),
    DualBatteryArmSpec("dev_default_interpreter", "dev_default_interpreter"),
)
ALL_BATTERY_ARM_NAMES: tuple[str, ...] = tuple(spec.name for spec in BATTERY_ARM_SPECS)


# ---------------------------------------------------------------------------
# Cooperative-Mixin Dual-Field Arena World (Preserves step_many Fast-Path)
# ---------------------------------------------------------------------------


class _ForwardDualField(BendingOrganismWorld):
    """Cooperative mixin injecting field_frame and secondary_field_* into BendingOrganismWorld."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            field_frame=self._requested_field_frame,
            secondary_field_sensing=self._requested_secondary_field_sensing,
            secondary_field_sigma=self._requested_secondary_field_sigma,
            secondary_field_source=self._requested_secondary_field_source,
            zero_secondary_field_inputs=self._requested_zero_secondary_field_inputs,
            invert_secondary_field_gradient=self._requested_invert_secondary_field_gradient,
            **kwargs,
        )


class _DualFieldArenaWorld(nt._TaxisArenaWorld, _ForwardDualField):
    """Isolated-arena 28-input dual-field world without overriding physics solver hooks."""

    def __init__(
        self,
        *args,
        field_frame: FieldFrame = "body_local",
        secondary_field_sensing: bool = True,
        secondary_field_sigma: float = 4.0,
        secondary_field_source: Sequence[float] | None = None,
        zero_secondary_field_inputs: bool = False,
        invert_secondary_field_gradient: bool = False,
        **kwargs,
    ) -> None:
        self._requested_field_frame: FieldFrame = field_frame
        self._requested_secondary_field_sensing: bool = secondary_field_sensing
        self._requested_secondary_field_sigma: float = secondary_field_sigma
        self._requested_secondary_field_source: Sequence[float] | None = (
            secondary_field_source
        )
        self._requested_zero_secondary_field_inputs: bool = zero_secondary_field_inputs
        self._requested_invert_secondary_field_gradient: bool = (
            invert_secondary_field_gradient
        )
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# Configuration & Initial 28-Input Population
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualFieldDetourConfig:
    seed: int = 0
    dual_condition: DualFieldCondition = "dual_field_local"
    population_size: int = 20
    generations: int = 25
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    slot_mutation_prob: float = 0.05
    growth_until_interval: int = 35
    settle_until_interval: int = 55
    episode_steps: int = 200
    food_distance: float = 5.5
    food_sigma: float = 5.5
    toxin_distance: float = 5.0
    toxin_sigma: float = 4.0
    detour_food_distance: float = 7.0
    detour_food_sigma: float = 7.0
    detour_toxin_distance: float = 4.0
    detour_toxin_sigma: float = 1.1
    detour_offset_deg: float = 12.0
    hazard_lambda: float = 10.0
    hazard_tau: float = 0.25
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = _MIN_EDGES_PER_OUTPUT
    weight_init_scale: float = 1.5
    bias_init_scale: float = 1.0
    max_cells: int = 16
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 90.0
    trial_timeout_seconds: float = 7200.0
    suite_timeout_seconds: float = 10800.0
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
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if (
            not isinstance(self.dual_condition, str)
            or self.dual_condition not in DUAL_CONDITION_SPECS
        ):
            raise ValueError(f"dual_condition must be one of {DUAL_CONDITIONS}")
        if self.min_edges_per_output > _INPUT_SIZE:
            raise ValueError(f"min_edges_per_output must be <= {_INPUT_SIZE}")
        if not (
            self.min_edges_per_output * _OUTPUT_SIZE
            <= self.initial_edge_count
            <= _INPUT_SIZE * _OUTPUT_SIZE
        ):
            raise ValueError(
                "initial_edge_count must be in "
                "[min_edges_per_output * output_size, input_size * output_size]"
            )
        if self.max_cells > 64:
            raise ValueError("max_cells must be <= 64")
        if self.selected_parents > self.population_size:
            raise ValueError("selected_parents must not exceed population_size")
        if self.growth_until_interval > self.settle_until_interval:
            raise ValueError("require growth_until_interval <= settle_until_interval")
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
            "food_distance",
            "food_sigma",
            "toxin_distance",
            "toxin_sigma",
            "detour_food_distance",
            "detour_food_sigma",
            "detour_toxin_distance",
            "detour_toxin_sigma",
            "detour_offset_deg",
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
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)
        if not isinstance(self.hazard_tau, Real) or isinstance(self.hazard_tau, bool):
            raise ValueError("hazard_tau must be a finite real number in (0, 1)")
        tau_val = float(self.hazard_tau)
        if not math.isfinite(tau_val) or not (0.0 < tau_val < 1.0):
            raise ValueError("hazard_tau must be in (0, 1)")
        object.__setattr__(self, "hazard_tau", tau_val)
        for d_name in (
            "hazard_lambda",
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
            raise ValueError(
                f"structural.max_connections must be >= {self.initial_edge_count}"
            )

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
    def field_frame(self) -> FieldFrame:
        return DUAL_CONDITION_SPECS[self.dual_condition]["field_frame"]  # type: ignore[return-value]

    @property
    def zero_secondary_field_inputs(self) -> bool:
        return bool(
            DUAL_CONDITION_SPECS[self.dual_condition]["zero_secondary_field_inputs"]
        )

    @property
    def secondary_sensing_active(self) -> bool:
        return not self.zero_secondary_field_inputs

    def total_control_intervals(self) -> int:
        return self.settle_until_interval + len(TRAIN_DISCRIM_SPECS) * self.episode_steps

    def detour_specs(self, base_angles: tuple[float, ...]) -> tuple[DualFieldEpisodeSpec, ...]:
        if math.isclose(self.detour_offset_deg, 12.0, abs_tol=1e-12):
            if base_angles == (0.0, 180.0):
                return DETOUR_0_180_SPECS
            if base_angles == (90.0, 270.0):
                return DETOUR_90_270_SPECS
        return _build_detour_specs(base_angles, self.detour_offset_deg)

    def hazard_radius(self, sigma_b: float | None = None) -> float:
        s = self.detour_toxin_sigma if sigma_b is None else float(sigma_b)
        return float(s * math.sqrt(2.0 * math.log(1.0 / self.hazard_tau)))

    @property
    def approved_budget(self) -> bool:
        return _matches_approved_evolution_budget(self)


def _matches_approved_evolution_budget(cfg: DualFieldDetourConfig) -> bool:
    ref = replace(
        DualFieldDetourConfig(),
        seed=cfg.seed,
        dual_condition=cfg.dual_condition,
        trial_timeout_seconds=cfg.trial_timeout_seconds,
        suite_timeout_seconds=cfg.suite_timeout_seconds,
        compare_timeout_seconds=cfg.compare_timeout_seconds,
    )
    return cfg == ref


def _template_parity_key(cfg: DualFieldDetourConfig) -> DualFieldDetourConfig:
    return replace(
        cfg,
        seed=0,
        dual_condition="dual_field_local",
        trial_timeout_seconds=7200.0,
        suite_timeout_seconds=10800.0,
        compare_timeout_seconds=1200.0,
    )


def _dual_config_from_dict(data: Mapping[str, object]) -> DualFieldDetourConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return DualFieldDetourConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def build_dual_physics_config(
    config: DualFieldDetourConfig,
    *,
    bond_normal_drag: float | None = None,
    quadratic_drag: float | None = None,
) -> InertialPhysicsConfig:
    return nt.build_taxis_physics_config(
        config,  # type: ignore[arg-type]
        bond_normal_drag=bond_normal_drag,
        quadratic_drag=quadratic_drag,
    )


def build_initial_dual_population(
    config: DualFieldDetourConfig,
) -> tuple[list[NEATGenome], InnovationTracker]:
    """Generate deterministic matched Gen-0 28-input population using nt's uniform scaffold."""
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


# ---------------------------------------------------------------------------
# Adult Cloning & Independent-Harness Dual-Field Episode Runner
# ---------------------------------------------------------------------------


def _clone_dual_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    config: DualFieldDetourConfig,
    *,
    field_frame: FieldFrame,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    field_sigma: float,
    secondary_field_sigma: float,
    pos_a: Sequence[float] | None = None,
    pos_b: Sequence[float] | None = None,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_secondary_field_inputs: bool = False,
    invert_secondary_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
) -> _DualFieldArenaWorld:
    """Clone settled homogeneous adult at zero velocity while strictly forwarding dual-field flags."""
    adult = _DualFieldArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=drive_off,
        max_cells=physics_config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=True,
        axial_only=axial_only,
        field_sensing=True,
        field_sigma=float(field_sigma),
        field_source=None,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        field_frame=field_frame,
        bond_signaling=True,
        zero_bond_signals=zero_bond_signals,
        secondary_field_sensing=True,
        secondary_field_sigma=float(secondary_field_sigma),
        secondary_field_source=None,
        zero_secondary_field_inputs=zero_secondary_field_inputs,
        invert_secondary_field_gradient=invert_secondary_field_gradient,
        growth_until_interval=config.growth_until_interval,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    if adult.field_frame != field_frame:
        raise RuntimeError(
            f"cloned adult field_frame mismatch: {adult.field_frame!r} != {field_frame!r}"
        )
    if (
        not adult.secondary_field_sensing
        or adult.zero_secondary_field_inputs != zero_secondary_field_inputs
    ):
        raise RuntimeError("cloned adult secondary field configuration mismatch")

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

    bonds = tuple(
        PhysicalBond(str(u), str(v)) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    hinges = (
        ()
        if axial_only
        else tuple(
            AngularHinge(str(f), str(p), str(s), float(ang))
            for f, p, s, ang in source_snapshot.get("hinges", ())  # type: ignore[union-attr]
        )
    )
    adult.physics_solver = InertialPhysicsSolver(
        bonds, config=physics_config, hinges=hinges
    )
    adult.set_field_source(pos_a)
    adult.set_secondary_field_source(pos_b)
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def _run_dual_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    *,
    ep_spec: DualFieldEpisodeSpec,
    pos_a: np.ndarray | None,
    pos_b: np.ndarray | None,
    ep_food_sigma: float,
    ep_toxin_sigma: float,
    ep_toxin_distance: float | None,
    steps: int,
    config: DualFieldDetourConfig,
    field_frame: FieldFrame,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_secondary_field_inputs: bool = False,
    invert_secondary_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_com_trace: bool = False,
    record_waveforms: bool = False,
    on_world_created: Callable[[_DualFieldArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run one 28-input dual-field episode with independent harness-side toxin scoring."""
    world = _clone_dual_adult_at_rest(
        cppn,
        adult_snap,
        config,
        field_frame=field_frame,
        slot_genome=slot_genome,
        physics_config=physics_config,
        field_sigma=ep_food_sigma,
        secondary_field_sigma=ep_toxin_sigma,
        pos_a=pos_a,
        pos_b=pos_b,
        drive_off=drive_off,
        axial_only=axial_only,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        zero_secondary_field_inputs=zero_secondary_field_inputs,
        invert_secondary_field_gradient=invert_secondary_field_gradient,
        zero_bond_signals=zero_bond_signals,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    if world.field_frame != field_frame:
        raise RuntimeError(
            f"episode field_frame mismatch: {world.field_frame!r} != {field_frame!r}"
        )
    if on_world_created is not None:
        on_world_created(world)

    # Verify runtime secondary inputs at step 0 BEFORE stepping.
    step0_max_abs_sec = max(
        float(np.max(np.abs(world.inputs_for(c.id)[25:28]))) for c in world.cells
    )
    if pos_b is not None and not zero_secondary_field_inputs:
        if not (step0_max_abs_sec > 0.0):
            raise RuntimeError(
                f"expected non-zero secondary field inputs at step 0 for {ep_spec.episode_id}, "
                f"got {step0_max_abs_sec}"
            )
    else:
        if step0_max_abs_sec != 0.0:
            raise RuntimeError(
                f"expected exact 0.0 secondary field inputs at step 0 for {ep_spec.episode_id}, "
                f"got {step0_max_abs_sec}"
            )

    observed_frame = world.field_frame
    observed_sec_active = not world.zero_secondary_field_inputs
    com_start = np.mean([c.position for c in world.cells], axis=0)

    # Unit vectors relative to COM(55).
    u_a: np.ndarray | None = None
    u_a_left: np.ndarray | None = None
    if pos_a is not None:
        da = np.asarray(pos_a, dtype=np.float64) - com_start
        na = float(np.linalg.norm(da))
        if na > 0.0:
            u_a = da / na
            u_a_left = np.array([-float(u_a[1]), float(u_a[0])], dtype=np.float64)

    u_b: np.ndarray | None = None
    ch_b: FieldChannel | None = None
    t55_max_val_b: float | None = None
    if pos_b is not None:
        db = np.asarray(pos_b, dtype=np.float64) - com_start
        nb = float(np.linalg.norm(db))
        if nb > 0.0:
            u_b = db / nb
        # Dedicated harness-side FieldChannel independent of world sensing/zero flags.
        ch_b = FieldChannel(
            name="score_tox", dim_space=2, sigma=float(ep_toxin_sigma), decay=1.0
        )
        ch_b.deposit(np.asarray(pos_b, dtype=np.float64), 1.0)
        t55_max_val_b = max(float(ch_b.sample(c.position)[0]) for c in world.cells)

    tau = float(config.hazard_tau)
    lam = float(config.hazard_lambda)
    prev_com = com_start.copy()
    last_com = com_start.copy()
    food_progress = 0.0
    flee_progress = 0.0
    cell_max_excess_sum = 0.0
    cell_mean_excess_sum = 0.0
    peak_val_b = 0.0 if t55_max_val_b is None else float(t55_max_val_b)
    path_len = 0.0
    max_bond_len = 0.0

    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": com_start.tolist(),
                "pos_a": None if pos_a is None else np.asarray(pos_a, dtype=float).tolist(),
                "pos_b": None if pos_b is None else np.asarray(pos_b, dtype=float).tolist(),
                "max_val_b": 0.0 if t55_max_val_b is None else float(t55_max_val_b),
            }
        )
    com_trace: list[list[float]] = [com_start.tolist()] if record_com_trace else []
    cmd_hist: list[list[float]] = []
    bend_hist: list[list[float]] = []
    steady_offset = 5 if steps >= 6 else 0

    completed = 0
    try:
        for step_idx in range(steps):
            world.step(deadline=mono_deadline)
            completed = step_idx + 1
            com_now = np.mean([c.position for c in world.cells], axis=0)
            d_com = com_now - prev_com
            if u_a is not None:
                food_progress += float(np.dot(d_com, u_a))
            if u_b is not None:
                flee_progress -= float(np.dot(d_com, u_b))

            step_max_val_b = 0.0
            if ch_b is not None:
                vals_b = [float(ch_b.sample(c.position)[0]) for c in world.cells]
                step_max_val_b = max(vals_b)
                peak_val_b = max(peak_val_b, step_max_val_b)
                excesses = [max(0.0, v - tau) for v in vals_b]
                cell_max_excess_sum += max(excesses)
                cell_mean_excess_sum += sum(excesses) / float(len(excesses))

            path_len += float(np.hypot(float(d_com[0]), float(d_com[1])))
            prev_com = com_now
            last_com = com_now
            snap_now = world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
            if record_com_trace:
                com_trace.append(com_now.tolist())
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
                        "pos_a": None
                        if pos_a is None
                        else np.asarray(pos_a, dtype=float).tolist(),
                        "pos_b": None
                        if pos_b is None
                        else np.asarray(pos_b, dtype=float).tolist(),
                        "max_val_b": float(step_max_val_b),
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            rec_fail: dict[str, object] = {
                "episode_id": ep_spec.episode_id,
                "kind": ep_spec.kind,
                "status": "ineligible",
                "reason": exc.reason,
                "observed_field_frame": observed_frame,
                "observed_secondary_sensing": observed_sec_active,
                "step0_max_abs_secondary": float(step0_max_abs_sec),
                "completed_steps": completed,
                "score": None,
                "food_progress": None,
                "flee_progress": None,
                "cell_max_exposure": None,
                "cell_mean_exposure": None,
                "toxin_penalty": None,
                "t55_max_val_B": t55_max_val_b,
                "peak_val_B": None,
                "lat_deflect": None,
                "full_bypass_achieved": None,
                "com_displacement": None,
                "path_length": float(path_len),
                "max_bond_length": float(max_bond_len),
                "pos_a": None
                if pos_a is None
                else np.asarray(pos_a, dtype=float).tolist(),
                "pos_b": None
                if pos_b is None
                else np.asarray(pos_b, dtype=float).tolist(),
                "toxin_sigma": float(ep_toxin_sigma),
            }
            if record_frames:
                rec_fail["frames"] = frames
            if record_com_trace:
                rec_fail["com_trace"] = com_trace
            return rec_fail
        raise

    cell_max_exp = (cell_max_excess_sum / float(steps)) if ch_b is not None else 0.0
    cell_mean_exp = (cell_mean_excess_sum / float(steps)) if ch_b is not None else 0.0
    tox_penalty = lam * cell_max_exp
    net_dcom = last_com - com_start
    com_disp = float(np.hypot(float(net_dcom[0]), float(net_dcom[1])))
    lat_deflect = (
        None if u_a_left is None else float(np.dot(net_dcom, u_a_left))
    )

    if ep_spec.kind == "food":
        score = float(food_progress)
    elif ep_spec.kind == "toxin":
        score = float(flee_progress)
    else:
        score = float(food_progress - tox_penalty)

    full_bypass = (
        None
        if (ep_spec.kind != "detour" or ep_toxin_distance is None)
        else bool(food_progress > float(ep_toxin_distance))
    )

    rec: dict[str, object] = {
        "episode_id": ep_spec.episode_id,
        "kind": ep_spec.kind,
        "status": "eligible",
        "reason": None,
        "observed_field_frame": observed_frame,
        "observed_secondary_sensing": observed_sec_active,
        "step0_max_abs_secondary": float(step0_max_abs_sec),
        "completed_steps": completed,
        "score": float(score),
        "food_progress": None if u_a is None else float(food_progress),
        "flee_progress": None if u_b is None else float(flee_progress),
        "cell_max_exposure": None if ch_b is None else float(cell_max_exp),
        "cell_mean_exposure": None if ch_b is None else float(cell_mean_exp),
        "toxin_penalty": None if ch_b is None else float(tox_penalty),
        "t55_max_val_B": t55_max_val_b,
        "peak_val_B": None if ch_b is None else float(peak_val_b),
        "lat_deflect": lat_deflect,
        "full_bypass_achieved": full_bypass,
        "com_displacement": float(com_disp),
        "path_length": float(path_len),
        "max_bond_length": float(max_bond_len),
        "pos_a": None if pos_a is None else np.asarray(pos_a, dtype=float).tolist(),
        "pos_b": None if pos_b is None else np.asarray(pos_b, dtype=float).tolist(),
        "toxin_sigma": float(ep_toxin_sigma),
    }
    if record_frames:
        rec["frames"] = frames
    if record_com_trace:
        rec["com_trace"] = com_trace
    if record_waveforms:
        rec["cmd_hist"] = cmd_hist
        rec["bend_hist"] = bend_hist
    return rec


def _run_discrim_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[DualFieldEpisodeSpec],
    config: DualFieldDetourConfig,
    *,
    field_frame: FieldFrame,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_secondary_field_inputs: bool = False,
    invert_secondary_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_com_trace: bool = False,
    record_waveforms_first: bool = False,
    rotate_90deg: bool = False,
    on_world_created: Callable[[_DualFieldArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run a 4-episode discrimination (food-only / toxin-only / mixed) arm."""
    eff_snap = (
        nlf._rotate_adult_snapshot_90deg(adult_snap) if rotate_90deg else adult_snap
    )
    eff_origin = nlf._rot90_vec(com_origin) if rotate_90deg else np.asarray(com_origin, dtype=np.float64)

    episodes: dict[str, dict[str, object]] = {}
    failed_eps: list[str] = []
    failed_reasons: list[str] = []
    ep_scores: list[float] = []
    food_scores: list[float] = []
    flee_scores: list[float] = []
    com_disps: list[float] = []
    com_traces: list[list[list[float]]] = []
    observed_frames: set[str] = set()
    observed_sec: set[bool] = set()

    for idx, sp in enumerate(specs):
        pos_a = (
            None
            if sp.food_angle_deg is None
            else nt._beacon_position(
                eff_origin,
                sp.food_angle_deg + (90.0 if rotate_90deg else 0.0),
                config.food_distance,
            )
        )
        pos_b = (
            None
            if sp.toxin_angle_deg is None
            else nt._beacon_position(
                eff_origin,
                sp.toxin_angle_deg + (90.0 if rotate_90deg else 0.0),
                config.toxin_distance,
            )
        )
        rec = _run_dual_episode(
            cppn,
            eff_snap,
            ep_spec=sp,
            pos_a=pos_a,
            pos_b=pos_b,
            ep_food_sigma=config.food_sigma,
            ep_toxin_sigma=config.toxin_sigma,
            ep_toxin_distance=None,
            steps=config.episode_steps,
            config=config,
            field_frame=field_frame,
            slot_genome=slot_genome,
            physics_config=physics_config,
            mono_deadline=mono_deadline,
            drive_off=drive_off,
            axial_only=axial_only,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            zero_secondary_field_inputs=zero_secondary_field_inputs,
            invert_secondary_field_gradient=invert_secondary_field_gradient,
            zero_bond_signals=zero_bond_signals,
            frozen_contraction_commands=frozen_contraction_commands,
            frozen_bend_commands=frozen_bend_commands,
            record_frames=record_frames,
            frame_stride=frame_stride,
            record_com_trace=record_com_trace or (zero_field_inputs and zero_secondary_field_inputs),
            record_waveforms=(record_waveforms_first and idx == 0),
            on_world_created=on_world_created,
        )
        observed_frames.add(str(rec["observed_field_frame"]))
        observed_sec.add(bool(rec["observed_secondary_sensing"]))
        episodes[sp.episode_id] = rec
        if rec["status"] != "eligible":
            failed_eps.append(sp.episode_id)
            failed_reasons.append(str(rec["reason"]))
        else:
            sc = float(rec["score"])  # type: ignore[arg-type]
            ep_scores.append(sc)
            com_disps.append(float(rec["com_displacement"]))  # type: ignore[arg-type]
            if sp.kind == "food":
                food_scores.append(sc)
            elif sp.kind == "toxin":
                flee_scores.append(sc)
            if "com_trace" in rec:
                com_traces.append(rec["com_trace"])  # type: ignore[arg-type]

    if observed_frames != {field_frame}:
        raise RuntimeError(
            f"discrim arm observed_field_frames {observed_frames!r} != {{{field_frame!r}}}"
        )
    expected_sec = not zero_secondary_field_inputs
    if observed_sec != {expected_sec}:
        raise RuntimeError(
            f"discrim arm observed_secondary_sensing {observed_sec!r} != {{{expected_sec!r}}}"
        )

    all_elig = not failed_eps
    bit_identical: bool | None = None
    if len(com_traces) == len(specs) and len(com_traces) >= 2:
        bit_identical = all(tr == com_traces[0] for tr in com_traces[1:])
    if not record_com_trace:
        for ep_rec in episodes.values():
            ep_rec.pop("com_trace", None)

    return {
        "status": "eligible" if all_elig else "ineligible",
        "reason": None if all_elig else failed_reasons[0],
        "observed_field_frame": field_frame,
        "observed_secondary_sensing": expected_sec,
        "failed_episodes": failed_eps,
        "failed_reasons": failed_reasons,
        "episode_ids": [sp.episode_id for sp in specs],
        "episode_scores": {sp.episode_id: episodes[sp.episode_id]["score"] for sp in specs},
        "all_scores": ep_scores if all_elig else [],
        "mean_score": (float(np.mean(ep_scores)) if all_elig and ep_scores else None),
        "min_score": (float(min(ep_scores)) if all_elig and ep_scores else None),
        "food_mean": (float(np.mean(food_scores)) if all_elig and food_scores else None),
        "food_min": (float(min(food_scores)) if all_elig and food_scores else None),
        "flee_mean": (float(np.mean(flee_scores)) if all_elig and flee_scores else None),
        "flee_min": (float(min(flee_scores)) if all_elig and flee_scores else None),
        "mean_com_displacement": (
            float(np.mean(com_disps)) if all_elig and com_disps else None
        ),
        "max_com_displacement": (
            float(max(com_disps)) if all_elig and com_disps else None
        ),
        "trajectories_bit_identical": bit_identical,
        "episodes": episodes,
    }


def _run_detour_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[DualFieldEpisodeSpec],
    config: DualFieldDetourConfig,
    *,
    field_frame: FieldFrame,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_secondary_field_inputs: bool = False,
    invert_secondary_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    record_frames: bool = False,
    frame_stride: int = 2,
    record_com_trace: bool = False,
    rotate_90deg: bool = False,
) -> dict[str, object]:
    """Run a mirror-balanced 4-episode zero-shot simultaneous hazard-avoidance arm."""
    eff_snap = (
        nlf._rotate_adult_snapshot_90deg(adult_snap) if rotate_90deg else adult_snap
    )
    eff_origin = nlf._rot90_vec(com_origin) if rotate_90deg else np.asarray(com_origin, dtype=np.float64)

    episodes: dict[str, dict[str, object]] = {}
    failed_eps: list[str] = []
    failed_reasons: list[str] = []
    scores: list[float] = []
    food_progs: list[float] = []
    cell_max_exps: list[float] = []
    cell_mean_exps: list[float] = []
    tox_pens: list[float] = []
    t55_vals: list[float] = []
    peak_vals: list[float] = []
    com_disps: list[float] = []
    full_bypasses: list[bool] = []
    pair_deflects: dict[str, dict[str, float]] = {}
    observed_frames: set[str] = set()
    observed_sec: set[bool] = set()

    for sp in specs:
        assert sp.food_angle_deg is not None and sp.toxin_angle_deg is not None
        pos_a = nt._beacon_position(
            eff_origin,
            sp.food_angle_deg + (90.0 if rotate_90deg else 0.0),
            config.detour_food_distance,
        )
        pos_b = nt._beacon_position(
            eff_origin,
            sp.toxin_angle_deg + (90.0 if rotate_90deg else 0.0),
            config.detour_toxin_distance,
        )
        rec = _run_dual_episode(
            cppn,
            eff_snap,
            ep_spec=sp,
            pos_a=pos_a,
            pos_b=pos_b,
            ep_food_sigma=config.detour_food_sigma,
            ep_toxin_sigma=config.detour_toxin_sigma,
            ep_toxin_distance=config.detour_toxin_distance,
            steps=config.episode_steps,
            config=config,
            field_frame=field_frame,
            slot_genome=slot_genome,
            physics_config=physics_config,
            mono_deadline=mono_deadline,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            zero_secondary_field_inputs=zero_secondary_field_inputs,
            invert_secondary_field_gradient=invert_secondary_field_gradient,
            zero_bond_signals=zero_bond_signals,
            record_frames=record_frames,
            frame_stride=frame_stride,
            record_com_trace=record_com_trace,
        )
        observed_frames.add(str(rec["observed_field_frame"]))
        observed_sec.add(bool(rec["observed_secondary_sensing"]))
        episodes[sp.episode_id] = rec
        if rec["t55_max_val_B"] is not None:
            t55_vals.append(float(rec["t55_max_val_B"]))  # type: ignore[arg-type]
        if rec["status"] != "eligible":
            failed_eps.append(sp.episode_id)
            failed_reasons.append(str(rec["reason"]))
        else:
            scores.append(float(rec["score"]))  # type: ignore[arg-type]
            food_progs.append(float(rec["food_progress"]))  # type: ignore[arg-type]
            cell_max_exps.append(float(rec["cell_max_exposure"]))  # type: ignore[arg-type]
            cell_mean_exps.append(float(rec["cell_mean_exposure"]))  # type: ignore[arg-type]
            tox_pens.append(float(rec["toxin_penalty"]))  # type: ignore[arg-type]
            peak_vals.append(float(rec["peak_val_B"]))  # type: ignore[arg-type]
            com_disps.append(float(rec["com_displacement"]))  # type: ignore[arg-type]
            full_bypasses.append(bool(rec["full_bypass_achieved"]))
            if sp.mirror_pair_key is not None and sp.toxin_side is not None and rec["lat_deflect"] is not None:
                pair_deflects.setdefault(sp.mirror_pair_key, {})[sp.toxin_side] = float(
                    rec["lat_deflect"]  # type: ignore[arg-type]
                )

    if observed_frames != {field_frame}:
        raise RuntimeError(
            f"detour arm observed_field_frames {observed_frames!r} != {{{field_frame!r}}}"
        )
    expected_sec = not zero_secondary_field_inputs
    if observed_sec != {expected_sec}:
        raise RuntimeError(
            f"detour arm observed_secondary_sensing {observed_sec!r} != {{{expected_sec!r}}}"
        )

    all_elig = not failed_eps
    pair_diffs = [
        sides["right"] - sides["left"]
        for sides in pair_deflects.values()
        if "right" in sides and "left" in sides
    ]
    mirror_deflect = (
        float(np.mean(pair_diffs)) if (all_elig and pair_diffs) else None
    )
    max_t55 = float(max(t55_vals)) if t55_vals else None

    return {
        "status": "eligible" if all_elig else "ineligible",
        "reason": None if all_elig else failed_reasons[0],
        "observed_field_frame": field_frame,
        "observed_secondary_sensing": expected_sec,
        "failed_episodes": failed_eps,
        "failed_reasons": failed_reasons,
        "episode_ids": [sp.episode_id for sp in specs],
        "episode_scores": {sp.episode_id: episodes[sp.episode_id]["score"] for sp in specs},
        "all_scores": scores if all_elig else [],
        "mean_score": (float(np.mean(scores)) if all_elig and scores else None),
        "min_score": (float(min(scores)) if all_elig and scores else None),
        "mean_food_progress": (
            float(np.mean(food_progs)) if all_elig and food_progs else None
        ),
        "mean_cell_max_exposure": (
            float(np.mean(cell_max_exps)) if all_elig and cell_max_exps else None
        ),
        "mean_cell_mean_exposure": (
            float(np.mean(cell_mean_exps)) if all_elig and cell_mean_exps else None
        ),
        "mean_toxin_penalty": (
            float(np.mean(tox_pens)) if all_elig and tox_pens else None
        ),
        "max_t55_max_val_B": max_t55,
        "max_peak_val_B": (float(max(peak_vals)) if all_elig and peak_vals else None),
        "mirror_deflect": mirror_deflect,
        "any_full_bypass": (any(full_bypasses) if all_elig and full_bypasses else None),
        "all_full_bypass": (all(full_bypasses) if all_elig and full_bypasses else None),
        "mean_com_displacement": (
            float(np.mean(com_disps)) if all_elig and com_disps else None
        ),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, 18-Arm Unified Champion Battery & Pre-Declared Classifier
# ---------------------------------------------------------------------------


def evaluate_dual_field_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: DualFieldDetourConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Develop t=0..settle_until_interval, then evaluate 4 antipodal food/toxin episodes."""
    cppn = genome.to_cppn()
    phys = build_dual_physics_config(config)
    eff_frame = config.field_frame
    z_sec = config.zero_secondary_field_inputs
    mono_deadline = (
        time.monotonic() + config.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(config.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    diff_loci = int(slot_genome.differing_loci_from_default())
    p0_loci = int(nt._profile0_active_differing_loci(slot_genome))
    ep_order = [sp.episode_id for sp in TRAIN_DISCRIM_SPECS]

    dev_world = _DualFieldArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        axial_only=False,
        field_sensing=True,
        field_sigma=config.food_sigma,
        field_source=None,
        zero_field_inputs=False,
        invert_field_gradient=False,
        field_frame=eff_frame,
        bond_signaling=True,
        zero_bond_signals=False,
        secondary_field_sensing=True,
        secondary_field_sigma=config.toxin_sigma,
        secondary_field_source=None,
        zero_secondary_field_inputs=z_sec,
        invert_secondary_field_gradient=False,
        growth_until_interval=config.growth_until_interval,
    )
    if dev_world.field_frame != eff_frame:
        raise RuntimeError(
            f"dev_world field_frame mismatch: {dev_world.field_frame!r} != {eff_frame!r}"
        )
    observed_frame = dev_world.field_frame
    observed_sec = not dev_world.zero_secondary_field_inputs
    if observed_sec != config.secondary_sensing_active:
        raise RuntimeError("dev_world observed_secondary_sensing mismatch")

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
            morph_inelig = nt._morphology_metrics(dev_world)
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "observed_field_frame": observed_frame,
                "observed_secondary_sensing": observed_sec,
                "episode_ids": ep_order,
                "episode_steps": int(config.episode_steps),
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "training_score": None,
                "food_mean": None,
                "food_min": None,
                "flee_mean": None,
                "flee_min": None,
                "episode_scores": {k: None for k in ep_order},
                "mean_episode_displacement": None,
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
    morph = nt._morphology_metrics(dev_world)

    arm_res = _run_discrim_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_DISCRIM_SPECS,
        config,
        field_frame=eff_frame,
        slot_genome=slot_genome,
        physics_config=phys,
        mono_deadline=mono_deadline,
        zero_secondary_field_inputs=z_sec,
        record_waveforms_first=True,
    )
    ep_map = arm_res["episodes"]
    assert isinstance(ep_map, Mapping)
    for k in ep_order:
        max_bond_len = max(max_bond_len, float(ep_map[k]["max_bond_length"]))  # type: ignore[arg-type]
    ep_scores = {k: ep_map[k]["score"] for k in ep_order}

    if arm_res["status"] != "eligible":
        return {
            "status": "ineligible",
            "reason": str(arm_res["reason"]),
            "observed_field_frame": observed_frame,
            "observed_secondary_sensing": observed_sec,
            "episode_ids": ep_order,
            "episode_steps": int(config.episode_steps),
            "failed_stage": "episode",
            "failed_episodes": list(arm_res["failed_episodes"]),  # type: ignore[arg-type]
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "completed_prefix_intervals": int(prefix_steps),
            "training_score": None,
            "food_mean": None,
            "food_min": None,
            "flee_mean": None,
            "flee_min": None,
            "episode_scores": ep_scores,
            "mean_episode_displacement": None,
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
        "observed_field_frame": observed_frame,
        "observed_secondary_sensing": observed_sec,
        "episode_ids": ep_order,
        "episode_steps": int(config.episode_steps),
        "failed_stage": None,
        "failed_episodes": [],
        "failed_reasons": [],
        "completed_prefix_intervals": int(prefix_steps),
        "training_score": float(arm_res["mean_score"]),  # type: ignore[arg-type]
        "food_mean": float(arm_res["food_mean"]),  # type: ignore[arg-type]
        "food_min": float(arm_res["food_min"]),  # type: ignore[arg-type]
        "flee_mean": float(arm_res["flee_mean"]),  # type: ignore[arg-type]
        "flee_min": float(arm_res["flee_min"]),  # type: ignore[arg-type]
        "episode_scores": ep_scores,
        "mean_episode_displacement": float(arm_res["mean_com_displacement"]),  # type: ignore[arg-type]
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


def classify_dual_field_champion(battery: Mapping[str, object]) -> dict[str, object]:
    """Pre-declared Slice 11 champion classifier cleanly separating approach-vs-flee and zero-shot detour."""
    shared_non_iso_failures = 0
    total_failures = 0
    for arm_name in ALL_BATTERY_ARM_NAMES:
        arm_doc = battery[arm_name]
        assert isinstance(arm_doc, Mapping)
        st = str(arm_doc.get("status"))
        if st == "not_applicable":
            continue
        if st != "eligible":
            total_failures += 1
            if arm_name != "train_adult_iso":
                shared_non_iso_failures += 1

    tau = float(battery.get("hazard_tau", 0.25))  # type: ignore[arg-type]
    det_r_b = float(battery.get("detour_toxin_distance", 4.0))  # type: ignore[arg-type]
    det_arm = battery["zeroshot_detour_0_180"]
    det_abl = battery["zeroshot_detour_secondary_ablated"]
    det_90 = battery["zeroshot_detour_90_270"]
    assert isinstance(det_arm, Mapping) and isinstance(det_abl, Mapping) and isinstance(det_90, Mapping)

    max_t55_b = nlc._opt_float(det_arm.get("max_t55_max_val_B"))
    body_length_confounded = bool(max_t55_b is not None and max_t55_b >= tau)
    abl_exp = nlc._opt_float(det_abl.get("mean_cell_max_exposure"))
    det_exp = nlc._opt_float(det_arm.get("mean_cell_max_exposure"))
    toxin_unencountered = bool(abl_exp is not None and abl_exp == 0.0)
    det_score = nlc._opt_float(det_arm.get("mean_score"))
    abl_score = nlc._opt_float(det_abl.get("mean_score"))
    det_food = nlc._opt_float(det_arm.get("mean_food_progress"))

    score_gain = (
        None if (det_score is None or abl_score is None) else float(det_score - abl_score)
    )
    exp_red = (
        None if (det_exp is None or abl_exp is None) else float(abl_exp - det_exp)
    )
    full_bypass = bool(det_food is not None and det_food > det_r_b)

    if shared_non_iso_failures > 0:
        return {
            "shared_non_iso_failures": shared_non_iso_failures,
            "total_battery_physics_failures": total_failures,
            "is_approach_flee_differentiated": False,
            "is_4dir_approach_flee": False,
            "is_zeroshot_hazard_avoider": False,
            "body_length_confounded": body_length_confounded,
            "toxin_unencountered": toxin_unencountered,
            "full_bypass_achieved": full_bypass,
            "detour_score_gain_over_ablated": score_gain,
            "detour_exposure_reduction": exp_red,
            "zeroshot_detour_mirror_deflect": nlc._opt_float(det_arm.get("mirror_deflect")),
            "zeroshot_detour_ortho_mirror_deflect": nlc._opt_float(det_90.get("mirror_deflect")),
            "summary_label": "battery_failed",
        }

    train_arm = battery["train_discrim_4ep"]
    ortho_arm = battery["heldout_ortho_discrim_4ep"]
    food_inv_arm = battery["food_only_grad_inv"]
    tox_inv_arm = battery["toxin_only_grad_inv"]
    assert (
        isinstance(train_arm, Mapping)
        and isinstance(ortho_arm, Mapping)
        and isinstance(food_inv_arm, Mapping)
        and isinstance(tox_inv_arm, Mapping)
    )
    tr_eps = train_arm["episodes"]
    assert isinstance(tr_eps, Mapping)

    train_food_mean = float(train_arm["food_mean"])  # type: ignore[arg-type]
    train_food_0 = float(tr_eps["ep0_food_0"]["score"])  # type: ignore[index]
    train_food_180 = float(tr_eps["ep1_food_180"]["score"])  # type: ignore[index]
    train_flee_mean = float(train_arm["flee_mean"])  # type: ignore[arg-type]
    train_flee_0 = float(tr_eps["ep2_toxin_0"]["score"])  # type: ignore[index]
    train_flee_180 = float(tr_eps["ep3_toxin_180"]["score"])  # type: ignore[index]
    food_inv_mean = float(food_inv_arm["mean_score"])  # type: ignore[arg-type]
    tox_inv_flee = float(tox_inv_arm["mean_score"])  # type: ignore[arg-type]
    ortho_food_mean = float(ortho_arm["food_mean"])  # type: ignore[arg-type]
    ortho_flee_mean = float(ortho_arm["flee_mean"])  # type: ignore[arg-type]

    is_approach_flee = bool(
        train_food_mean > 0.30
        and train_food_0 > 0.15
        and train_food_180 > 0.15
        and train_flee_mean > 0.30
        and train_flee_0 > 0.15
        and train_flee_180 > 0.15
        and food_inv_mean < train_food_mean
        and tox_inv_flee < 0.0
    )
    is_4dir = bool(
        is_approach_flee and ortho_food_mean > 0.20 and ortho_flee_mean > 0.20
    )
    is_zeroshot = bool(
        det_score is not None
        and abl_score is not None
        and det_exp is not None
        and abl_exp is not None
        and det_food is not None
        and det_score > abl_score + 0.05
        and det_exp < abl_exp
        and det_food > 0.25
        and not body_length_confounded
    )

    if is_approach_flee and is_zeroshot:
        label = "full_dual_channel_avoider"
    elif is_4dir:
        label = "4dir_approach_flee"
    elif is_approach_flee:
        label = "approach_flee_differentiated"
    elif train_food_mean > 0.25 or train_flee_mean > 0.25:
        label = "single_channel_responder"
    else:
        label = "non_responder"

    return {
        "shared_non_iso_failures": 0,
        "total_battery_physics_failures": total_failures,
        "is_approach_flee_differentiated": is_approach_flee,
        "is_4dir_approach_flee": is_4dir,
        "is_zeroshot_hazard_avoider": is_zeroshot,
        "body_length_confounded": body_length_confounded,
        "toxin_unencountered": toxin_unencountered,
        "full_bypass_achieved": full_bypass,
        "detour_score_gain_over_ablated": score_gain,
        "detour_exposure_reduction": exp_red,
        "zeroshot_detour_mirror_deflect": nlc._opt_float(det_arm.get("mirror_deflect")),
        "zeroshot_detour_ortho_mirror_deflect": nlc._opt_float(det_90.get("mirror_deflect")),
        "summary_label": label,
    }


def run_dual_field_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: DualFieldDetourConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 2,
) -> dict[str, object]:
    """Run the explicit 18-arm unified Slice 11 champion battery under config's sensing/frame flags."""
    cppn = genome.to_cppn()
    eff_frame = config.field_frame
    base_z_sec = config.zero_secondary_field_inputs
    base_phys = build_dual_physics_config(config)
    iso_phys = build_dual_physics_config(
        config, bond_normal_drag=0.0, quadratic_drag=0.0
    )

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    dev_world = _DualFieldArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=base_phys.dt,
        drive_off=False,
        max_cells=base_phys.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        axial_only=False,
        field_sensing=True,
        field_sigma=config.food_sigma,
        field_source=None,
        zero_field_inputs=False,
        invert_field_gradient=False,
        field_frame=eff_frame,
        bond_signaling=True,
        zero_bond_signals=False,
        secondary_field_sensing=True,
        secondary_field_sigma=config.toxin_sigma,
        secondary_field_source=None,
        zero_secondary_field_inputs=base_z_sec,
        invert_secondary_field_gradient=False,
        growth_until_interval=config.growth_until_interval,
    )
    observed_frame = dev_world.field_frame
    observed_sec = not dev_world.zero_secondary_field_inputs
    if observed_frame != eff_frame or observed_sec != config.secondary_sensing_active:
        raise RuntimeError("battery dev_world frame/secondary_sensing mismatch")

    dl_dev = _mono_dl()
    for _ in range(config.settle_until_interval):
        dev_world.step(deadline=dl_dev)
    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = nt._morphology_metrics(dev_world)
    frozen_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]
    }
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]}
    has_hinges = len(adult_snap.get("hinges", ())) > 0

    spec_lookup: dict[str, tuple[DualFieldEpisodeSpec, ...]] = {
        "train_discrim": TRAIN_DISCRIM_SPECS,
        "heldout_ortho_discrim": HELDOUT_ORTHO_DISCRIM_SPECS,
        "heldout_diag_discrim": HELDOUT_DIAG_DISCRIM_SPECS,
        "food_only_4dir": FOOD_ONLY_4DIR_SPECS,
        "toxin_only_4dir": TOXIN_ONLY_4DIR_SPECS,
        "detour_0_180": config.detour_specs((0.0, 180.0)),
        "detour_90_270": config.detour_specs((90.0, 270.0)),
    }

    arms_out: dict[str, dict[str, object]] = {}
    for arm_spec in BATTERY_ARM_SPECS:
        eff_z_sec = True if arm_spec.force_zero_secondary else base_z_sec
        if arm_spec.kind == "dev_default_interpreter":
            arms_out[arm_spec.name] = evaluate_dual_field_candidate(
                genome, InterpreterGenome.default(), config, deadline=deadline
            )
        elif arm_spec.kind == "discrim":
            if arm_spec.axial_only and not has_hinges:
                arms_out[arm_spec.name] = {
                    "status": "not_applicable",
                    "reason": "zero_hinges",
                    "observed_field_frame": observed_frame,
                    "observed_secondary_sensing": not eff_z_sec,
                    "mean_score": None,
                }
                continue
            assert arm_spec.spec_key is not None
            arms_out[arm_spec.name] = _run_discrim_arm(
                cppn,
                adult_snap,
                com55,
                spec_lookup[arm_spec.spec_key],
                config,
                field_frame=eff_frame,
                slot_genome=slot_genome,
                physics_config=iso_phys if arm_spec.use_iso_physics else base_phys,
                mono_deadline=_mono_dl(),
                drive_off=arm_spec.drive_off,
                axial_only=arm_spec.axial_only,
                zero_field_inputs=arm_spec.zero_field_inputs,
                invert_field_gradient=arm_spec.invert_field_gradient,
                zero_secondary_field_inputs=eff_z_sec,
                invert_secondary_field_gradient=arm_spec.invert_secondary_field_gradient,
                zero_bond_signals=arm_spec.zero_bond_signals,
                frozen_contraction_commands=(
                    frozen_c if arm_spec.use_frozen_drive else None
                ),
                frozen_bend_commands=frozen_b if arm_spec.use_frozen_drive else None,
                record_frames=arm_spec.record_frames,
                frame_stride=frame_stride,
            )
        elif arm_spec.kind == "detour":
            assert arm_spec.spec_key is not None
            arms_out[arm_spec.name] = _run_detour_arm(
                cppn,
                adult_snap,
                com55,
                spec_lookup[arm_spec.spec_key],
                config,
                field_frame=eff_frame,
                slot_genome=slot_genome,
                physics_config=base_phys,
                mono_deadline=_mono_dl(),
                zero_field_inputs=arm_spec.zero_field_inputs,
                invert_field_gradient=arm_spec.invert_field_gradient,
                zero_secondary_field_inputs=eff_z_sec,
                invert_secondary_field_gradient=arm_spec.invert_secondary_field_gradient,
                zero_bond_signals=arm_spec.zero_bond_signals,
                record_frames=arm_spec.record_frames,
                frame_stride=frame_stride,
            )
        else:
            raise ValueError(f"unsupported arm kind: {arm_spec.kind!r}")

        arm_doc = arms_out[arm_spec.name]
        if arm_doc.get("observed_field_frame") != observed_frame:
            raise RuntimeError(f"battery arm {arm_spec.name} field_frame mismatch")
        if arm_doc.get("observed_secondary_sensing") != (not eff_z_sec):
            raise RuntimeError(
                f"battery arm {arm_spec.name} secondary_sensing mismatch"
            )

    battery: dict[str, object] = {
        "schema_version": 1,
        "dual_condition": config.dual_condition,
        "field_frame": eff_frame,
        "observed_field_frame": observed_frame,
        "zero_secondary_field_inputs": base_z_sec,
        "observed_secondary_sensing": observed_sec,
        "training_score_formula": "mean_4ep_food_and_flee",
        "homogeneous_mode": True,
        "settle_until_interval": config.settle_until_interval,
        "episode_steps": config.episode_steps,
        "food_distance": config.food_distance,
        "food_sigma": config.food_sigma,
        "toxin_distance": config.toxin_distance,
        "toxin_sigma": config.toxin_sigma,
        "detour_food_distance": config.detour_food_distance,
        "detour_food_sigma": config.detour_food_sigma,
        "detour_toxin_distance": config.detour_toxin_distance,
        "detour_toxin_sigma": config.detour_toxin_sigma,
        "detour_offset_deg": config.detour_offset_deg,
        "hazard_lambda": config.hazard_lambda,
        "hazard_tau": config.hazard_tau,
        "hazard_radius": config.hazard_radius(),
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        "profile0_active_loci": int(nt._profile0_active_differing_loci(slot_genome)),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "hinges": adult_snap["hinges"],
        **arms_out,
    }
    cls_doc = classify_dual_field_champion(battery)
    battery["classification"] = cls_doc
    battery.update(cls_doc)
    return battery


# ---------------------------------------------------------------------------
# Fast-Path Timing Probe (BOTH body_local and world on 4-Episode Training Path)
# ---------------------------------------------------------------------------


def _measure_single_frame_fast_path(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: DualFieldDetourConfig,
    *,
    field_frame: FieldFrame,
    deadline: float | None = None,
) -> dict[str, object]:
    cond: DualFieldCondition = (
        "dual_field_local" if field_frame == "body_local" else "dual_field_world_control"
    )
    cfg = replace(config, dual_condition=cond)
    phys = build_dual_physics_config(cfg)
    mono_dl = (
        time.monotonic() + cfg.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(cfg.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    t0 = time.perf_counter()
    dev_world = _DualFieldArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.food_sigma,
        field_source=None,
        field_frame=field_frame,
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=cfg.toxin_sigma,
        secondary_field_source=None,
        zero_secondary_field_inputs=False,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=mono_dl)
    prefix_fast = int(dev_world._fast_physics_intervals)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    final_cells = len(dev_world.cells)

    captured_worlds: list[_DualFieldArenaWorld] = []
    arm_res = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame=field_frame,
        slot_genome=slot_genome,
        physics_config=phys,
        mono_deadline=mono_dl,
        zero_secondary_field_inputs=False,
        on_world_created=captured_worlds.append,
    )
    elapsed = time.perf_counter() - t0

    ep_fast = [int(w._fast_physics_intervals) for w in captured_worlds]
    ep_frames = [w.field_frame for w in captured_worlds]
    expected_ep_steps = [cfg.episode_steps] * len(TRAIN_DISCRIM_SPECS)
    total_intervals = cfg.total_control_intervals()
    planned_evals = cfg.population_size * (cfg.generations + 1)
    optimistic_trial_s = elapsed * float(planned_evals)
    pessimistic_6w_trial_s = optimistic_trial_s * _CONTENTION_FACTOR
    all_fast = (
        arm_res["status"] == "eligible"
        and dev_world.field_frame == field_frame
        and all(f == field_frame for f in ep_frames)
        and prefix_fast == cfg.settle_until_interval
        and ep_fast == expected_ep_steps
    )
    return {
        "field_frame": field_frame,
        "observed_field_frame": dev_world.field_frame,
        "episode_observed_field_frames": ep_frames,
        "status": str(arm_res["status"]),
        "final_cells": int(final_cells),
        "total_intervals": int(total_intervals),
        "prefix_fast_physics_intervals": prefix_fast,
        "expected_prefix_intervals": int(cfg.settle_until_interval),
        "episode_fast_physics_intervals": ep_fast,
        "expected_episode_intervals": expected_ep_steps,
        "all_intervals_fast_path": bool(all_fast),
        "single_candidate_elapsed_seconds": float(elapsed),
        "seconds_per_interval": float(elapsed / float(total_intervals)),
        "planned_evals_per_trial": int(planned_evals),
        "optimistic_trial_seconds": float(optimistic_trial_s),
        "contention_factor": _CONTENTION_FACTOR,
        "pessimistic_6worker_trial_seconds": float(pessimistic_6w_trial_s),
        "pessimistic_6worker_trial_minutes": float(pessimistic_6w_trial_s / 60.0),
    }


def measure_dual_fast_path_and_timing(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: DualFieldDetourConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    local_res = _measure_single_frame_fast_path(
        cppn, slot_genome, config, field_frame="body_local", deadline=deadline
    )
    world_res = _measure_single_frame_fast_path(
        cppn, slot_genome, config, field_frame="world", deadline=deadline
    )
    return {
        "body_local": local_res,
        "world": world_res,
        "local_to_world_elapsed_ratio": float(
            local_res["single_candidate_elapsed_seconds"]  # type: ignore[arg-type]
        )
        / max(float(world_res["single_candidate_elapsed_seconds"]), 1e-12),  # type: ignore[arg-type]
        "all_intervals_fast_path": bool(
            local_res["all_intervals_fast_path"] and world_res["all_intervals_fast_path"]
        ),
    }


# ---------------------------------------------------------------------------
# Part A: Fixed 28-Input Body-Local Dual-Field Swimmer (ZERO inputs 6..13 edges)
# ---------------------------------------------------------------------------


def _part_a_dual_field_local_cppn() -> CPPNGenome:
    """5-cell body-local dual-field swimmer (28 inputs -> outputs 28..39).

    ZERO edges from world-frame neighbor rel_pos inputs 6..13; ZERO cross/dot gaussian nodes.
    Field A (19=gA_par, 20=gA_perp) attracts via (+25->55, -0.85->39, -0.90->66/67);
    Field B (26=gB_par, 27=gB_perp) repels with opposite signs (-200->55, +0.85->39, +0.90->66/67),
    reflecting the narrower short-range hazard kernel (sigma_B=1.1 vs sigma_A=7.0).
    """
    n_cells = 5
    theta = 0.65
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(28, "tanh", 0.10),       # state[0] oscillator
        NodeGene(29, "tanh", 0.0),        # state[1] oscillator
        NodeGene(30, "tanh", 0.0),        # state[2] bonded-neighbor traveling-wave relay
        NodeGene(31, "tanh", 5.0),        # state[3] age >= 1 flag
        NodeGene(32, "identity", 0.0),    # bud_gate
        NodeGene(33, "identity", 1.0),    # bud_dx (+x)
        NodeGene(34, "identity", 0.0),    # bud_dy
        NodeGene(35, "identity", 0.0),    # contraction
        NodeGene(36, "identity", 1.0),    # logit P0
        NodeGene(37, "identity", 0.0),    # logit P1
        NodeGene(38, "identity", 0.0),    # logit P2
        NodeGene(39, "tanh", 0.0),        # bend
        # Growth length stop & endpoint indicators
        NodeGene(40, "tanh", 6.0 * (n_cells - 1.5)),
        NodeGene(41, "gaussian", 0.0),                  # head (dev_x == 0)
        NodeGene(42, "gaussian", -4.0 * (n_cells - 1)), # tail (dev_x == n_cells - 1)
        # Bidirectional wave-direction gate: +gA_par - gB_par
        NodeGene(55, "tanh", 0.0),
        NodeGene(56, "tanh", -6.0),
        NodeGene(57, "tanh", 6.0),
        NodeGene(58, "tanh", -6.0),
        NodeGene(59, "tanh", 6.0),
        NodeGene(60, "identity", 0.0),    # active upstream neighbor signal
        # Endpoint pacemaker vs interior relay into state[2] (30)
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "tanh", 0.0),
        NodeGene(64, "tanh", 0.0),
        # Lateral steering contraction coupling: (-gA_perp + gB_perp) * active_sig -> 35
        NodeGene(66, "gaussian", 0.0),
        NodeGene(67, "gaussian", 0.0),
        NodeGene(68, "tanh", 0.0),
    )
    conns = (
        # 2D rotation oscillator
        ConnectionGene(2, 28, r * ct),
        ConnectionGene(3, 28, -r * st),
        ConnectionGene(2, 29, r * st),
        ConnectionGene(3, 29, r * ct),
        # 5-cell linear chain development
        ConnectionGene(0, 40, -6.0),
        ConnectionGene(40, 32, 1.0),
        ConnectionGene(5, 32, -2.0),
        # Head / tail indicators
        ConnectionGene(0, 41, 4.0),
        ConnectionGene(0, 42, 4.0),
        # Wave-direction gate: attract A (+25), strongly repel short-range B (-200)
        ConnectionGene(19, 55, 25.0),
        ConnectionGene(26, 55, -200.0),
        # Upstream neighbor signal selection (sig0=21, sig1=22)
        ConnectionGene(21, 56, 2.5),
        ConnectionGene(55, 56, 6.0),
        ConnectionGene(21, 57, 2.5),
        ConnectionGene(55, 57, -6.0),
        ConnectionGene(22, 58, 2.5),
        ConnectionGene(55, 58, -6.0),
        ConnectionGene(22, 59, 2.5),
        ConnectionGene(55, 59, 6.0),
        ConnectionGene(56, 60, 0.5),
        ConnectionGene(57, 60, 0.5),
        ConnectionGene(58, 60, 0.5),
        ConnectionGene(59, 60, 0.5),
        # Endpoint oscillator injection & interior relay into state[2] (30)
        ConnectionGene(2, 61, 4.0),
        ConnectionGene(41, 61, 6.0),
        ConnectionGene(42, 61, 6.0),
        ConnectionGene(2, 62, 4.0),
        ConnectionGene(41, 62, -6.0),
        ConnectionGene(42, 62, -6.0),
        ConnectionGene(61, 30, 2.5),
        ConnectionGene(62, 30, 2.5),
        ConnectionGene(60, 63, 2.5),
        ConnectionGene(41, 63, 6.0),
        ConnectionGene(42, 63, 6.0),
        ConnectionGene(60, 64, 2.5),
        ConnectionGene(41, 64, -6.0),
        ConnectionGene(42, 64, -6.0),
        ConnectionGene(63, 30, 1.5),
        ConnectionGene(64, 30, 1.5),
        # Non-saturated traveling wave + opposite-sign A/B lateral bend steering (39)
        ConnectionGene(60, 39, 1.30),
        ConnectionGene(20, 39, -0.85),
        ConnectionGene(27, 39, 0.85),
        # Opposite-sign A/B lateral contraction steering coupling -> output 35
        ConnectionGene(20, 66, -0.90),
        ConnectionGene(27, 66, 0.90),
        ConnectionGene(60, 66, -0.65),
        ConnectionGene(20, 67, -0.90),
        ConnectionGene(27, 67, 0.90),
        ConnectionGene(60, 67, 0.65),
        ConnectionGene(66, 68, 4.0),
        ConnectionGene(67, 68, -4.0),
        ConnectionGene(68, 35, 0.45),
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


# ---------------------------------------------------------------------------
# Visualization: Part A Mechanism PNG, 4-Panel GIF + Keyframe, Suite Comparison PNG
# ---------------------------------------------------------------------------


def _save_4panel_dual_field_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    bonds: Sequence[Sequence[str]],
    panel_entries: Sequence[tuple[str, Mapping[str, object]]],
    com_origin: Sequence[float],
    hazard_tau: float,
    label_prefix: str,
    fps: int = 6,
    keyframe_png_path: Path | None = None,
) -> None:
    """Render 4-panel dual-field GIF (Food 0°, Toxin 0°, Detour +12°, Detour -12°) + keyframe PNG."""
    if len(panel_entries) != 4:
        raise ValueError(f"expected exactly 4 panel entries, got {len(panel_entries)}")
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    origin = np.asarray(com_origin, dtype=np.float64)
    n_frames = max(len(ep["frames"]) for _, ep in panel_entries)  # type: ignore[index]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 11.4))
    panel_artists = []

    for ax, (panel_title, ep_doc) in zip(axes.flat, panel_entries):
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        pos_a = ep_doc.get("pos_a")
        pos_b = ep_doc.get("pos_b")
        sigma_b = float(ep_doc.get("toxin_sigma", 1.1))  # type: ignore[arg-type]
        r_haz = float(sigma_b * math.sqrt(2.0 * math.log(1.0 / hazard_tau)))

        xs = [origin[0], *all_pts[:, :, 0].ravel(), *com_pts[:, 0].ravel()]
        ys = [origin[1], *all_pts[:, :, 1].ravel(), *com_pts[:, 1].ravel()]
        if pos_a is not None:
            xs.append(float(pos_a[0]))  # type: ignore[index]
            ys.append(float(pos_a[1]))  # type: ignore[index]
        if pos_b is not None:
            xs.extend([float(pos_b[0]) - r_haz, float(pos_b[0]) + r_haz])  # type: ignore[index]
            ys.extend([float(pos_b[1]) - r_haz, float(pos_b[1]) + r_haz])  # type: ignore[index]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        half = max(0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), 3.2) + 0.9
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x (cell diameters)", fontsize=8.5)
        ax.set_ylabel("y (cell diameters)", fontsize=8.5)

        if pos_b is not None:
            bx, by = float(pos_b[0]), float(pos_b[1])  # type: ignore[index]
            if ep_doc.get("kind") == "detour":
                ax.add_patch(
                    patches.Circle(
                        (bx, by),
                        radius=r_haz,
                        facecolor=_TOXIN_COLOR,
                        edgecolor=_TOXIN_COLOR,
                        alpha=0.14,
                        linestyle="--",
                        linewidth=1.3,
                        zorder=1,
                    )
                )
                ax.add_patch(
                    patches.Circle(
                        (bx, by),
                        radius=r_haz,
                        fill=False,
                        edgecolor=_TOXIN_COLOR,
                        alpha=0.65,
                        linestyle="--",
                        linewidth=1.2,
                        zorder=2,
                    )
                )
            ax.scatter(
                [bx],
                [by],
                color=_TOXIN_COLOR,
                marker="X",
                s=130,
                edgecolors="black",
                linewidths=0.7,
                zorder=5,
                label="Toxin B",
            )
        if pos_a is not None:
            ax.scatter(
                [float(pos_a[0])],  # type: ignore[index]
                [float(pos_a[1])],  # type: ignore[index]
                color=_FOOD_COLOR,
                marker="*",
                s=190,
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
                label="Food A",
            )
        ax.scatter(
            [origin[0]], [origin[1]], color="black", marker="+", s=70, zorder=4
        )
        (trail_line,) = ax.plot(
            [], [], color="#3a86ff", linewidth=2.0, alpha=0.85, zorder=3
        )
        bond_lines = [
            ax.plot([], [], color=_BOND_COLOR, linewidth=2.0, zorder=6)[0]
            for _ in bonds
        ]
        cell_colors = [
            _HEAD_COLOR if i == 0 else _CELL_COLOR for i in range(len(cell_ids))
        ]
        pts0 = all_pts[0]
        scat = ax.scatter(
            pts0[:, 0],
            pts0[:, 1],
            s=80,
            c=cell_colors,
            edgecolors="black",
            linewidths=0.6,
            zorder=7,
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
        sc_val = ep_doc.get("score")
        sc_str = "n/a" if sc_val is None else f"{float(sc_val):+.2f}"  # type: ignore[arg-type]
        ax.set_title(f"{panel_title}  (score={sc_str})", fontsize=9.2)
        panel_artists.append(
            (frames_list, com_pts, ep_doc, trail_line, bond_lines, scat, stat_txt)
        )

    fig.suptitle(label_prefix, fontsize=10.4, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    def update(frame_idx: int):
        artists = []
        for (
            frames_list,
            com_pts,
            ep_doc,
            trail_line,
            bond_lines,
            scat,
            stat_txt,
        ) in panel_artists:
            fi = min(frame_idx, len(frames_list) - 1)
            fr = frames_list[fi]
            pts = np.asarray(fr["positions"], dtype=np.float64)
            trail_line.set_data(com_pts[: fi + 1, 0], com_pts[: fi + 1, 1])
            for line, b in zip(bond_lines, bonds):
                i0, i1 = idx_map[str(b[0])], idx_map[str(b[1])]
                line.set_data([pts[i0, 0], pts[i1, 0]], [pts[i0, 1], pts[i1, 1]])
            scat.set_offsets(pts)
            dcom = float(np.hypot(*(com_pts[fi] - origin)))
            info = f"t={fr['interval']}  ||dCOM||={dcom:.2f}"
            if ep_doc.get("pos_b") is not None:
                info += f"\nmax_val_B={float(fr['max_val_b']):.2f}"
                if ep_doc.get("kind") == "detour" and ep_doc.get("cell_max_exposure") is not None:
                    info += f"  exp={float(ep_doc['cell_max_exposure']):.3f}"  # type: ignore[arg-type]
            stat_txt.set_text(info)
            artists.extend([trail_line, *bond_lines, scat, stat_txt])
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


def _plot_part_a_dual_field_mechanism(
    path: Path, part_a: Mapping[str, object]
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.8))
    ax_tr, ax_det, ax_bar = axes
    origin = np.asarray(part_a["com_origin"], dtype=np.float64)
    r_haz = float(part_a["hazard_radius"])  # type: ignore[arg-type]

    # Panel 1: 4 Training Episodes (Food 0/180 vs Toxin 0/180)
    tr = part_a["train_discrim_4ep"]
    assert isinstance(tr, Mapping)
    tr_styles = {
        "ep0_food_0": (_FOOD_COLOR, "-", "Food @0 (approach)"),
        "ep1_food_180": ("#1b7f79", "--", "Food @180 (approach)"),
        "ep2_toxin_0": (_TOXIN_COLOR, "-", "Toxin @0 (flee!)"),
        "ep3_toxin_180": ("#9d0208", "--", "Toxin @180 (flee!)"),
    }
    for ep_id, (col, ls, lbl) in tr_styles.items():
        ep = tr["episodes"][ep_id]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        ax_tr.plot(
            coms[:, 0],
            coms[:, 1],
            color=col,
            linestyle=ls,
            linewidth=2.3,
            label=f"{lbl} ({ep['score']:+.2f})",
        )
        if ep.get("pos_a") is not None:
            ax_tr.scatter(
                [ep["pos_a"][0]], [ep["pos_a"][1]], color=_FOOD_COLOR, marker="*", s=130
            )
        if ep.get("pos_b") is not None:
            ax_tr.scatter(
                [ep["pos_b"][0]], [ep["pos_b"][1]], color=_TOXIN_COLOR, marker="X", s=95
            )
    ax_tr.scatter([origin[0]], [origin[1]], color="black", marker="+", s=80, zorder=6)
    ax_tr.set_aspect("equal")
    ax_tr.grid(True, alpha=0.25)
    ax_tr.set_xlabel("x (cell diameters)")
    ax_tr.set_ylabel("y (cell diameters)")
    ax_tr.set_title("Trained 4-Ep Approach-vs-Flee (same +/-x coords!)", fontsize=9.2)
    ax_tr.legend(fontsize=7.3, loc="upper right")

    # Panel 2: Zero-Shot Simultaneous Detour (dual vs attract-only on 0 deg +-12 deg)
    det = part_a["zeroshot_detour_0_180"]
    det_abl = part_a["zeroshot_detour_secondary_ablated"]
    assert isinstance(det, Mapping) and isinstance(det_abl, Mapping)
    for ep_id, col, lbl in (
        ("det_0_pos", "tab:blue", "Dual: B @+12 deg"),
        ("det_0_neg", "tab:orange", "Dual: B @-12 deg"),
    ):
        ep = det["episodes"][ep_id]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        ax_det.plot(
            coms[:, 0],
            coms[:, 1],
            color=col,
            linewidth=2.3,
            label=f"{lbl} (sc={ep['score']:+.2f}, exp={ep['cell_max_exposure']:.3f})",
        )
        pb = ep["pos_b"]
        ax_det.add_patch(
            patches.Circle(
                (pb[0], pb[1]),
                radius=r_haz,
                fill=False,
                edgecolor=col,
                linestyle="--",
                alpha=0.55,
                linewidth=1.2,
            )
        )
        ax_det.scatter([pb[0]], [pb[1]], color=col, marker="X", s=85)
        if ep_id == "det_0_pos":
            pa = ep["pos_a"]
            ax_det.scatter([pa[0]], [pa[1]], color=_FOOD_COLOR, marker="*", s=160)
    # Overlay attract-only (secondary ablated) straight advance for visual contrast
    ep_abl0 = det_abl["episodes"]["det_0_pos"]  # type: ignore[index]
    if "frames" in ep_abl0:
        coms_abl = np.asarray([f["com"] for f in ep_abl0["frames"]], dtype=np.float64)
        ax_det.plot(
            coms_abl[:, 0],
            coms_abl[:, 1],
            color="gray",
            linestyle=":",
            linewidth=2.2,
            label=f"Attract-only (sc={ep_abl0['score']:+.2f}, exp={ep_abl0['cell_max_exposure']:.3f})",
        )
    ax_det.scatter([origin[0]], [origin[1]], color="black", marker="+", s=80, zorder=6)
    ax_det.set_aspect("equal")
    ax_det.grid(True, alpha=0.25)
    ax_det.set_xlabel("x (cell diameters)")
    ax_det.set_ylabel("y (cell diameters)")
    ax_det.set_title("Zero-Shot Simultaneous Hazard Avoidance (0 deg +-12 deg)", fontsize=9.2)
    ax_det.legend(fontsize=7.2, loc="upper left")

    # Panel 3: Part A Gate Bars
    rot90 = part_a["rotation_90deg_invariance"]
    assert isinstance(rot90, Mapping)
    bar_items = (
        ("Food\nmean\n>=0.70", tr["food_mean"], _FOOD_COLOR),
        ("Food\nmin\n>=0.60", tr["food_min"], "#1b7f79"),
        ("Flee\nmean\n>=0.70", tr["flee_mean"], _TOXIN_COLOR),
        ("Flee\nmin\n>=0.60", tr["flee_min"], "#9d0208"),
        ("Inv A\nfood\n<0", part_a["primary_grad_inv_food"]["mean_score"], "coral"),  # type: ignore[index]
        ("Inv B\nflee\n<0", part_a["secondary_grad_inv_flee"]["mean_score"], "firebrick"),  # type: ignore[index]
        ("Detour\ndual", det["mean_score"], "tab:blue"),
        ("Detour\natt-only", det_abl["mean_score"], "gray"),
        ("Att-only\npen\n>=0.15", det_abl["mean_toxin_penalty"], "tab:orange"),
        ("Mirror\ndeflect\n(desc)", det["mirror_deflect"], "tab:purple"),
        ("Rot90\nlocal\n<=1e-6", rot90["body_local_max_abs_score_diff"], "seagreen"),
        ("Rot90\nworld\n>=0.15", rot90["world_max_abs_score_diff"], "darkmagenta"),
    )
    labels = [x[0] for x in bar_items]
    raw_vals = [x[1] for x in bar_items]
    vals = [0.0 if v is None else float(v) for v in raw_vals]  # type: ignore[arg-type]
    cols = [x[2] for x in bar_items]
    xi = np.arange(len(labels))
    ax_bar.bar(xi, vals, color=cols, width=0.64)
    y_span = max(max(abs(v) for v in vals), 0.6)
    for x_p, raw_v, val in zip(xi, raw_vals, vals):
        lbl = (
            "FAIL"
            if raw_v is None
            else (f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.2f}")
        )
        va = "bottom" if val >= 0.0 else "top"
        dy = 0.03 * y_span if val >= 0.0 else -0.03 * y_span
        ax_bar.text(x_p, val + dy, lbl, ha="center", va=va, fontsize=6.7)
    ax_bar.axhline(0.0, color="black", linewidth=0.8)
    ax_bar.set_xticks(xi, labels, fontsize=6.9)
    ax_bar.set_ylabel("Progress / score / diff")
    ax_bar.set_title(
        f"Part A Gates (all_passed={part_a['all_passed']}, relpos_edges=0)", fontsize=9.2
    )
    ax_bar.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Slice 11 Part A: Fixed 28-Input Body-Local Dual-Field Swimmer (Approach-vs-Flee & Zero-Shot Avoidance)",
        fontsize=11.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part A Early Gate Runner
# ---------------------------------------------------------------------------


def run_part_a_diagnostics(
    out_dir: str | Path, *, config: DualFieldDetourConfig | None = None
) -> dict[str, object]:
    """Run formal Slice 11 Part A early gate BEFORE --pilot (NEVER lowers thresholds)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = DualFieldDetourConfig() if config is None else config
    base_phys = build_dual_physics_config(cfg)
    iso_phys = build_dual_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_dual_field_local_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + max(cfg.rollout_timeout_seconds * 12.0, 600.0)

    relpos_edges = [c for c in cppn.connections if 6 <= c.source <= 13]

    dev_world = _DualFieldArenaWorld(
        cppn,
        slot_genome=default_slots,
        seed=cfg.rollout_seed,
        physics_dt=base_phys.dt,
        max_cells=base_phys.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.food_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=cfg.toxin_sigma,
        secondary_field_source=None,
        zero_secondary_field_inputs=False,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=dl)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = nt._morphology_metrics(dev_world)

    # 1. Trained 4-episode approach-vs-flee + controls
    tr_live = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=2,
    )
    inv_a_food = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS[:2],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    inv_b_flee = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS[2:],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_secondary_field_gradient=True,
    )
    both_abl = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
        zero_secondary_field_inputs=True,
    )
    adult_iso = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=iso_phys,
        mono_deadline=dl,
    )
    train_checks = {
        "food_mean_ge_0_70": bool(
            tr_live["status"] == "eligible" and float(tr_live["food_mean"]) >= 0.70  # type: ignore[arg-type]
        ),
        "food_min_ge_0_60": bool(
            tr_live["status"] == "eligible" and float(tr_live["food_min"]) >= 0.60  # type: ignore[arg-type]
        ),
        "flee_mean_ge_0_70": bool(
            tr_live["status"] == "eligible" and float(tr_live["flee_mean"]) >= 0.70  # type: ignore[arg-type]
        ),
        "flee_min_ge_0_60": bool(
            tr_live["status"] == "eligible" and float(tr_live["flee_min"]) >= 0.60  # type: ignore[arg-type]
        ),
        "primary_grad_inv_food_lt_0": bool(
            inv_a_food["status"] == "eligible" and float(inv_a_food["mean_score"]) < 0.0  # type: ignore[arg-type]
        ),
        "secondary_grad_inv_flee_lt_0": bool(
            inv_b_flee["status"] == "eligible" and float(inv_b_flee["mean_score"]) < 0.0  # type: ignore[arg-type]
        ),
        "both_fields_ablated_bit_identical_and_zero": bool(
            both_abl["status"] == "eligible"
            and bool(both_abl.get("trajectories_bit_identical"))
            and abs(float(both_abl["mean_score"])) <= 1e-12  # type: ignore[arg-type]
        ),
        "adult_iso_le_1e_12": bool(
            adult_iso["status"] == "eligible"
            and float(adult_iso["max_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
        ),
    }
    tr_live["checks"] = train_checks
    tr_live["passed"] = all(train_checks.values())

    # 2. Zero-shot simultaneous detour (0/180 +-12 deg & orthogonal 90/270 +-12 deg)
    det_specs = cfg.detour_specs((0.0, 180.0))
    det_ortho_specs = cfg.detour_specs((90.0, 270.0))
    det_live = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_specs,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=2,
    )
    det_ortho = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_ortho_specs,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
    )
    det_att_only = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_specs,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_secondary_field_inputs=True,
        record_frames=True,
        frame_stride=2,
        record_com_trace=True,
    )
    att_mirror_bit_identical = bool(
        det_att_only["status"] == "eligible"
        and det_att_only["episodes"]["det_0_pos"]["com_trace"]  # type: ignore[index]
        == det_att_only["episodes"]["det_0_neg"]["com_trace"]  # type: ignore[index]
        and det_att_only["episodes"]["det_180_pos"]["com_trace"]  # type: ignore[index]
        == det_att_only["episodes"]["det_180_neg"]["com_trace"]  # type: ignore[index]
    )
    detour_checks = {
        "t55_max_val_B_lt_0_25_all_0_180": bool(
            det_live["status"] == "eligible"
            and det_live["max_t55_max_val_B"] is not None
            and float(det_live["max_t55_max_val_B"]) < cfg.hazard_tau  # type: ignore[arg-type]
        ),
        "t55_max_val_B_lt_0_25_all_90_270": bool(
            det_ortho["status"] == "eligible"
            and det_ortho["max_t55_max_val_B"] is not None
            and float(det_ortho["max_t55_max_val_B"]) < cfg.hazard_tau  # type: ignore[arg-type]
        ),
        "attract_only_penalty_ge_0_15": bool(
            det_att_only["status"] == "eligible"
            and float(det_att_only["mean_toxin_penalty"]) >= 0.15  # type: ignore[arg-type]
        ),
        "dual_exposure_lt_attract_only": bool(
            det_live["status"] == "eligible"
            and det_att_only["status"] == "eligible"
            and float(det_live["mean_cell_max_exposure"])  # type: ignore[arg-type]
            < float(det_att_only["mean_cell_max_exposure"])  # type: ignore[arg-type]
        ),
        "dual_score_gt_attract_only_plus_0_05": bool(
            det_live["status"] == "eligible"
            and det_att_only["status"] == "eligible"
            and float(det_live["mean_score"]) > float(det_att_only["mean_score"]) + 0.05  # type: ignore[arg-type]
        ),
        "attract_only_mirror_bit_identical_and_zero": bool(
            att_mirror_bit_identical
            and det_att_only["mirror_deflect"] is not None
            and abs(float(det_att_only["mirror_deflect"])) <= 1e-12  # type: ignore[arg-type]
        ),
    }
    det_live["checks"] = detour_checks
    det_live["passed"] = all(detour_checks.values())

    # 3. 90-deg rotation invariance (rotate ONLY physical positions + A + B by +90 deg)
    rot_loc_tr = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=True,
    )
    rot_loc_det = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_specs,
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=True,
    )
    orig_wld_tr = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="world",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=False,
    )
    rot_wld_tr = _run_discrim_arm(
        cppn,
        snap55,
        com55,
        TRAIN_DISCRIM_SPECS,
        cfg,
        field_frame="world",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=True,
    )
    orig_wld_det = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_specs,
        cfg,
        field_frame="world",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=False,
    )
    rot_wld_det = _run_detour_arm(
        cppn,
        snap55,
        com55,
        det_specs,
        cfg,
        field_frame="world",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        rotate_90deg=True,
    )

    def _max_diff(a_arm: Mapping[str, object], b_arm: Mapping[str, object]) -> float | None:
        if a_arm["status"] != "eligible" or b_arm["status"] != "eligible":
            return None
        return float(
            max(
                abs(float(x) - float(y))
                for x, y in zip(a_arm["all_scores"], b_arm["all_scores"])  # type: ignore[arg-type]
            )
        )

    loc_diffs = [
        d for d in (_max_diff(tr_live, rot_loc_tr), _max_diff(det_live, rot_loc_det)) if d is not None
    ]
    wld_diffs = [
        d
        for d in (_max_diff(orig_wld_tr, rot_wld_tr), _max_diff(orig_wld_det, rot_wld_det))
        if d is not None
    ]
    max_loc_rot = max(loc_diffs) if len(loc_diffs) == 2 else None
    max_wld_rot = max(wld_diffs) if len(wld_diffs) == 2 else None
    rot90_checks = {
        "body_local_rot90_max_diff_le_1e_6": bool(
            max_loc_rot is not None and max_loc_rot <= 1e-6
        ),
        "world_rot90_breaks_invariance_ge_0_15": bool(
            max_wld_rot is not None and max_wld_rot >= 0.15
        ),
    }
    rotation_90deg = {
        "scope_note": (
            "90-deg rotation invariance holds STRICTLY for Part A (ZERO edges from world-frame "
            "inputs 6..13); NEVER claimed for evolved champions whose inputs 6..13 remain world-frame."
        ),
        "body_local_max_abs_score_diff": max_loc_rot,
        "world_max_abs_score_diff": max_wld_rot,
        "checks": rot90_checks,
        "passed": all(rot90_checks.values()),
    }

    # 4. Fast-path & timing probe on ACTUAL 4-episode training path (BOTH frames)
    fast_timing = measure_dual_fast_path_and_timing(
        cppn, default_slots, cfg, deadline=dl
    )

    # 5. Positive-control unified 18-arm champion battery
    pos_battery = run_dual_field_champion_battery(
        _neat_from_cppn(cppn), default_slots, cfg, deadline=dl, frame_stride=2
    )

    five_cells_ok = int(morph["final_cells"]) == 5 and len(relpos_edges) == 0
    all_passed = bool(
        five_cells_ok
        and tr_live["passed"]
        and det_live["passed"]
        and rotation_90deg["passed"]
        and fast_timing["all_intervals_fast_path"]
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "five_cells_grown": int(morph["final_cells"]) == 5,
        "relpos_input_edges_count": len(relpos_edges),
        "field_frame": "body_local",
        "observed_field_frame": dev_world.field_frame,
        "hazard_radius": cfg.hazard_radius(),
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in snap55["cells"]],
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": snap55["bonds"],
        "hinges": snap55["hinges"],
        "train_discrim_4ep": tr_live,
        "primary_grad_inv_food": inv_a_food,
        "secondary_grad_inv_flee": inv_b_flee,
        "both_fields_ablated": both_abl,
        "adult_iso": adult_iso,
        "zeroshot_detour_0_180": det_live,
        "zeroshot_detour_90_270": det_ortho,
        "zeroshot_detour_secondary_ablated": det_att_only,
        "rotation_90deg_invariance": rotation_90deg,
        "fast_path_timing": fast_timing,
        "positive_control_classification": pos_battery["classification"],
    }
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    _plot_part_a_dual_field_mechanism(out / "part_a_dual_field_mechanism.png", summary)
    _save_4panel_dual_field_gif(
        out / "part_a_detour.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        panel_entries=(
            ("1. Food A @0 deg (approach)", tr_live["episodes"]["ep0_food_0"]),  # type: ignore[index]
            ("2. Toxin B @0 deg (same +x -> flee!)", tr_live["episodes"]["ep2_toxin_0"]),  # type: ignore[index]
            ("3. Zero-Shot Detour 0 deg (+12 deg B)", det_live["episodes"]["det_0_pos"]),  # type: ignore[index]
            ("4. Zero-Shot Detour 0 deg (-12 deg B)", det_live["episodes"]["det_0_neg"]),  # type: ignore[index]
        ),
        com_origin=com55.tolist(),
        hazard_tau=cfg.hazard_tau,
        label_prefix=(
            f"Slice 11 Part A Dual-Field Swimmer "
            f"(food={tr_live['food_mean'] or 0.0:+.2f}, flee={tr_live['flee_mean'] or 0.0:+.2f}, "
            f"detour={det_live['mean_score'] or 0.0:+.2f}, passed={all_passed})"
        ),
        fps=6,
        keyframe_png_path=out / "part_a_detour_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Extended Provenance & Metrics Writer
# ---------------------------------------------------------------------------


_EXTRA_PROVENANCE_PATHS: tuple[Path, ...] = (
    Path("experiments") / "body_observation" / "neat_dual_field_detour.py",
    Path("experiments") / "body_observation" / "neat_local_frame_chase.py",
    Path("experiments") / "body_observation" / "neat_taxis_evolution.py",
    Path("experiments") / "cppn_diagnostic" / "runner.py",
    Path("simulation") / "bending_organism.py",
    Path("simulation") / "fields.py",
    Path("simulation") / "world.py",
    Path("simulation") / "agent.py",
    Path("simulation") / "cell.py",
    Path("simulation") / "policies.py",
)


def _dual_field_provenance(deadline: float) -> dict[str, object]:
    """Extend nt._provenance() with fields/world/agent/cell/policies/runner/local_frame/self."""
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


def _write_dual_field_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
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
# Bounded Trial Runner & Separate-Suite Executor
# ---------------------------------------------------------------------------


def run_dual_field_trial(
    config: DualFieldDetourConfig, out_dir: str | Path
) -> Path:
    """Run one bounded Slice 11 28-input trial + unified 18-arm champion battery."""
    if not isinstance(config, DualFieldDetourConfig):
        raise ValueError("config must be a DualFieldDetourConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.trial_timeout_seconds

    status: dict[str, object] = {
        "status": "running",
        "observed_field_frame": None,
        "observed_secondary_sensing": None,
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
    observed_frames: set[str] = set()
    observed_secs: set[bool] = set()

    try:
        cppn_runner._remaining(deadline)
        gen0_genomes, tracker = build_initial_dual_population(config)
        config_doc: dict[str, object] = {
            "schema_version": 1,
            "experiment": "neat_dual_field_detour_slice11",
            "dual_condition": config.dual_condition,
            "field_frame": config.field_frame,
            "zero_secondary_field_inputs": config.zero_secondary_field_inputs,
            "observed_field_frame": None,
            "observed_secondary_sensing": None,
            "training_score_formula": "mean_4ep_food_and_flee",
            "input_size": _INPUT_SIZE,
            "output_size": _OUTPUT_SIZE,
            "output_ids": list(_OUTPUT_IDS),
            "episode_ids": [sp.episode_id for sp in TRAIN_DISCRIM_SPECS],
            "total_control_intervals_per_candidate": config.total_control_intervals(),
            "max_connections_counts": "enabled",
            "speciation_uses_interpreter": False,
            "approved_budget": config.approved_budget,
            "config": asdict(config),
        }
        cppn_runner._write_json(out / "config.json", config_doc)
        cppn_runner._write_json(out / "provenance.json", _dual_field_provenance(deadline))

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
                            inter = float(mate_rng.random()) < config.interspecies_mate_prob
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

                    eval_res = evaluate_dual_field_candidate(
                        genome, slot_genome, config, deadline=deadline
                    )
                    observed_frames.add(str(eval_res["observed_field_frame"]))
                    observed_secs.add(bool(eval_res["observed_secondary_sensing"]))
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
                            "eligible_size": len(sp_elig),
                            "max_training_score": float(max(sp_elig)) if sp_elig else 0.0,
                            "median_training_score": (
                                float(np.median(sp_elig)) if sp_elig else 0.0
                            ),
                        }
                    )

                evals_gen = [r["evaluation"] for r in pending_records]
                cell_counts = [int(ev["final_cells"]) for ev in evals_gen]  # type: ignore[index]
                hinge_counts = [int(ev["hinges"]) for ev in evals_gen]  # type: ignore[index]
                disp_vals = [
                    float(ev["mean_episode_displacement"])  # type: ignore[index]
                    for ev in evals_gen
                    if ev["mean_episode_displacement"] is not None  # type: ignore[index]
                ]
                loci_counts = [int(ev["differing_slot_loci"]) for ev in evals_gen]  # type: ignore[index]
                p0_counts = [int(ev["profile0_active_loci"]) for ev in evals_gen]  # type: ignore[index]
                elig_count = len(elig_scores)
                metrics.append(
                    (
                        generation,
                        completed,
                        elig_count,
                        config.population_size - elig_count,
                        float(max(elig_scores)),
                        float(np.median(elig_scores)),
                        len(sp_result.species),
                        float(np.mean(cell_counts)),
                        int(max(cell_counts)),
                        float(np.mean(hinge_counts)),
                        float(np.mean(disp_vals)) if disp_vals else 0.0,
                        float(np.mean(loci_counts)),
                        float(np.mean(p0_counts)),
                    )
                )
                _write_dual_field_metrics(out, metrics)
                _write_csv(out / "species_summary.csv", species_rows)
                cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

                gen_elapsed = time.perf_counter() - gen_t0
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": gen_elapsed,
                        "max_training_score": float(max(elig_scores)),
                        "eligible_count": elig_count,
                    }
                )
                cppn_runner._write_json(
                    out / "generation_timings.json", generation_timings
                )

                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)
                previous = current
                prev_slot_genomes = next_slot_map

        assert (
            best_overall_genome is not None
            and best_overall_slots is not None
            and best_overall_info is not None
        )
        ab_t0 = time.perf_counter()
        status["active_candidate"] = {
            "phase": "champion_battery",
            "champion_id": best_overall_info["candidate_id"],
        }
        cppn_runner._write_json(out / "status.json", status)
        battery = run_dual_field_champion_battery(
            best_overall_genome, best_overall_slots, config, deadline=deadline
        )
        observed_frames.add(str(battery["observed_field_frame"]))
        observed_secs.add(bool(battery["observed_secondary_sensing"]))
        if observed_frames != {config.field_frame}:
            raise RuntimeError(
                f"trial observed_field_frames {observed_frames!r} != {{{config.field_frame!r}}}"
            )
        if observed_secs != {config.secondary_sensing_active}:
            raise RuntimeError(
                f"trial observed_secondary_sensing {observed_secs!r} != {{{config.secondary_sensing_active!r}}}"
            )
        final_frame = next(iter(observed_frames))
        final_sec = next(iter(observed_secs))

        battery["champion_id"] = best_overall_info["candidate_id"]
        battery["champion_generation"] = best_overall_info["generation"]
        battery["champion_slot"] = best_overall_info["slot"]
        battery["champion_training_score"] = best_overall_info["training_score"]
        battery["champion_genotype"] = best_overall_genome.to_dict()
        cppn_runner._write_json(out / "champion_battery.json", battery)

        config_doc["observed_field_frame"] = final_frame
        config_doc["observed_secondary_sensing"] = final_sec
        cppn_runner._write_json(out / "config.json", config_doc)

        ab_elapsed = time.perf_counter() - ab_t0
        status["status"] = "completed"
        status["observed_field_frame"] = final_frame
        status["observed_secondary_sensing"] = final_sec
        status["active_candidate"] = None
        status["ablation_elapsed_seconds"] = ab_elapsed
        status["elapsed_seconds"] = time.perf_counter() - started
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


def execute_dual_field_suite(
    suite_dir: str | Path,
    *,
    seeds: Sequence[int],
    conditions: Sequence[DualFieldCondition] = DUAL_CONDITIONS,
    template: DualFieldDetourConfig | None = None,
    suite_timeout_seconds: float | None = None,
    max_workers: int = 1,
    suite_role: Literal["pilot", "production"] = "pilot",
) -> Path:
    """Execute trials into a fresh suite directory via parallel_trials.run_suite_trials."""
    seeds_t = nt._seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(DUAL_CONDITIONS)
        and len(cond_tuple) == len(DUAL_CONDITIONS),
        "conditions must be a permutation of DUAL_CONDITIONS",
    )
    template = DualFieldDetourConfig() if template is None else template
    if not isinstance(template, DualFieldDetourConfig):
        raise ValueError("template must be a DualFieldDetourConfig")
    eff_suite_timeout = (
        template.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    if (
        not isinstance(eff_suite_timeout, Real)
        or isinstance(eff_suite_timeout, bool)
        or not math.isfinite(eff_suite_timeout)
        or eff_suite_timeout <= 0.0
    ):
        raise ValueError("suite_timeout_seconds must be positive and finite")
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
        "conditions": list(DUAL_CONDITIONS),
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
        manifest["provenance"] = _dual_field_provenance(suite_deadline)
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
                            config=replace(template, seed=seed, dual_condition=cond),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_dual_field_detour",
            worker_func="run_dual_field_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=eff_suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_dual_field_trial,  # type: ignore[arg-type]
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
class _LoadedDualFieldTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path,
    expected_cfg: DualFieldDetourConfig,
    suite_prov: Mapping[str, object],
) -> _LoadedDualFieldTrial:
    status = _read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    _require(
        status["status"] == "completed"
        and status["observed_field_frame"] == expected_cfg.field_frame
        and status["observed_secondary_sensing"] is expected_cfg.secondary_sensing_active
        and status["failure"] is None
        and status["active_candidate"] is None
        and status["completed_evaluations"] == planned
        and status["last_completed_generation"] == expected_cfg.generations,
        f"{path}: incomplete trial, budget mismatch, or observed frame/secondary mismatch",
    )
    cfg_doc = _read_json(path / "config.json")
    saved_cfg = _dual_config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_dual_field_detour_slice11"
        and cfg_doc["dual_condition"] == expected_cfg.dual_condition
        and cfg_doc["field_frame"] == expected_cfg.field_frame
        and cfg_doc["zero_secondary_field_inputs"]
        is expected_cfg.zero_secondary_field_inputs
        and cfg_doc["observed_field_frame"] == expected_cfg.field_frame
        and cfg_doc["observed_secondary_sensing"]
        is expected_cfg.secondary_sensing_active
        and cfg_doc["input_size"] == _INPUT_SIZE
        and cfg_doc["output_size"] == _OUTPUT_SIZE
        and cfg_doc["max_connections_counts"] == "enabled"
        and cfg_doc["speciation_uses_interpreter"] is False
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
    parent_pools = _read_json(path / "parent_pools.json")
    species_csv = _read_csv(path / "species_summary.csv")
    battery = _read_json(path / "champion_battery.json")

    _require(
        battery.get("dual_condition") == expected_cfg.dual_condition
        and battery.get("field_frame") == expected_cfg.field_frame
        and battery.get("observed_field_frame") == expected_cfg.field_frame
        and battery.get("observed_secondary_sensing")
        is expected_cfg.secondary_sensing_active,
        f"{path}: champion_battery metadata mismatch",
    )
    for arm_spec in BATTERY_ARM_SPECS:
        arm_doc = battery[arm_spec.name]
        expected_arm_sec = (
            False if arm_spec.force_zero_secondary else expected_cfg.secondary_sensing_active
        )
        _require(
            arm_doc.get("observed_field_frame") == expected_cfg.field_frame
            and arm_doc.get("observed_secondary_sensing") is expected_arm_sec,
            f"{path}: battery arm {arm_spec.name} frame/secondary mismatch",
        )

    iso_arm = battery["train_adult_iso"]
    iso_max = iso_arm.get("max_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: train_adult_iso displacement exceeded 1e-12",
    )
    for ep_k, ep_v in iso_arm.get("episodes", {}).items():
        if isinstance(ep_v, Mapping) and ep_v.get("status") == "eligible":
            ep_d = ep_v.get("com_displacement")
            _require(
                ep_d is not None and float(ep_d) <= 1e-12,
                f"{path}: train_adult_iso episode {ep_k} exceeded 1e-12",
            )

    abl_arm = battery["train_both_fields_ablated"]
    if abl_arm["status"] == "eligible":
        _require(
            abs(float(abl_arm["mean_score"])) <= 1e-12
            and bool(abl_arm.get("trajectories_bit_identical")),
            f"{path}: train_both_fields_ablated invariant violated",
        )

    if expected_cfg.zero_secondary_field_inputs:
        tr_arm = battery["train_discrim_4ep"]
        if tr_arm["status"] == "eligible":
            _require(
                abs(float(tr_arm["flee_mean"])) <= 1e-12,
                f"{path}: attract_only_control nonzero flee_mean",
            )
        det_arm = battery["zeroshot_detour_0_180"]
        if det_arm["status"] == "eligible":
            _require(
                abs(float(det_arm["mirror_deflect"])) <= 1e-12,
                f"{path}: attract_only_control nonzero mirror_deflect",
            )

    recomputed_cls = classify_dual_field_champion(battery)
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
            row.get("observed_field_frame") == expected_cfg.field_frame
            and row.get("observed_secondary_sensing")
            is expected_cfg.secondary_sensing_active,
            f"{path}: candidate {row['candidate_id']} observed frame/secondary mismatch",
        )
        restored_cppn = NEATGenome.from_dict(row["genotype"])
        restored_interp = InterpreterGenome.from_dict(row["interpreter_genotype"])
        _require(
            restored_cppn.to_dict() == row["genotype"]
            and restored_interp.to_dict() == row["interpreter_genotype"],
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
    tr = battery["train_discrim_4ep"]
    ortho = battery["heldout_ortho_discrim_4ep"]
    diag = battery["heldout_diag_discrim_4ep"]
    det0 = battery["zeroshot_detour_0_180"]
    det90 = battery["zeroshot_detour_90_270"]
    det_abl = battery["zeroshot_detour_secondary_ablated"]
    det_inv = battery["zeroshot_detour_secondary_grad_inv"]

    trial_summary: dict[str, object] = {
        "dual_condition": expected_cfg.dual_condition,
        "field_frame": expected_cfg.field_frame,
        "observed_field_frame": str(battery["observed_field_frame"]),
        "observed_secondary_sensing": bool(battery["observed_secondary_sensing"]),
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "champion_id": battery["champion_id"],
        "champion_training_score": float(battery["champion_training_score"]),
        "summary_label": str(cls["summary_label"]),
        "is_approach_flee_differentiated": bool(cls["is_approach_flee_differentiated"]),
        "is_4dir_approach_flee": bool(cls["is_4dir_approach_flee"]),
        "is_zeroshot_hazard_avoider": bool(cls["is_zeroshot_hazard_avoider"]),
        "body_length_confounded": bool(cls["body_length_confounded"]),
        "toxin_unencountered": bool(cls["toxin_unencountered"]),
        "full_bypass_achieved": bool(cls["full_bypass_achieved"]),
        "shared_non_iso_failures": int(cls["shared_non_iso_failures"]),
        "total_battery_physics_failures": int(cls["total_battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "champion_profile0_active_loci": int(battery["profile0_active_loci"]),
        # Trained & Held-out Approach-vs-Flee
        "train_mean": nlc._opt_float(tr["mean_score"]),
        "train_food_mean": nlc._opt_float(tr["food_mean"]),
        "train_food_min": nlc._opt_float(tr["food_min"]),
        "train_flee_mean": nlc._opt_float(tr["flee_mean"]),
        "train_flee_min": nlc._opt_float(tr["flee_min"]),
        "ortho_food_mean": nlc._opt_float(ortho["food_mean"]),
        "ortho_flee_mean": nlc._opt_float(ortho["flee_mean"]),
        "diag_food_mean": nlc._opt_float(diag["food_mean"]),
        "diag_flee_mean": nlc._opt_float(diag["flee_mean"]),
        "food_4dir_mean": nlc._opt_float(battery["food_only_4dir"]["mean_score"]),
        "toxin_4dir_mean": nlc._opt_float(battery["toxin_only_4dir"]["mean_score"]),
        "food_grad_inv_mean": nlc._opt_float(battery["food_only_grad_inv"]["mean_score"]),
        "toxin_grad_inv_mean": nlc._opt_float(
            battery["toxin_only_grad_inv"]["mean_score"]
        ),
        # Zero-Shot Simultaneous Hazard Avoidance
        "detour_0_180_score": nlc._opt_float(det0["mean_score"]),
        "detour_0_180_food": nlc._opt_float(det0["mean_food_progress"]),
        "detour_0_180_exposure": nlc._opt_float(det0["mean_cell_max_exposure"]),
        "detour_0_180_penalty": nlc._opt_float(det0["mean_toxin_penalty"]),
        "detour_0_180_t55_max_val_B": nlc._opt_float(det0["max_t55_max_val_B"]),
        "detour_0_180_mirror_deflect": nlc._opt_float(det0["mirror_deflect"]),
        "detour_90_270_score": nlc._opt_float(det90["mean_score"]),
        "detour_90_270_exposure": nlc._opt_float(det90["mean_cell_max_exposure"]),
        "detour_90_270_mirror_deflect": nlc._opt_float(det90["mirror_deflect"]),
        "detour_sec_ablated_score": nlc._opt_float(det_abl["mean_score"]),
        "detour_sec_ablated_exposure": nlc._opt_float(
            det_abl["mean_cell_max_exposure"]
        ),
        "detour_sec_grad_inv_score": nlc._opt_float(det_inv["mean_score"]),
        "detour_sec_grad_inv_exposure": nlc._opt_float(
            det_inv["mean_cell_max_exposure"]
        ),
        "detour_score_gain_over_ablated": nlc._opt_float(
            cls["detour_score_gain_over_ablated"]
        ),
        "detour_exposure_reduction": nlc._opt_float(cls["detour_exposure_reduction"]),
        # Ablations
        "train_both_ablated_mean": nlc._opt_float(
            battery["train_both_fields_ablated"]["mean_score"]
        ),
        "train_signaling_ablated_mean": nlc._opt_float(
            battery["train_signaling_ablated"]["mean_score"]
        ),
        "train_adult_iso_status": str(battery["train_adult_iso"]["status"]),
        "train_adult_iso_max_disp": nlc._opt_float(
            battery["train_adult_iso"].get("max_com_displacement")
        ),
        "train_drive_off_mean": nlc._opt_float(battery["train_drive_off"]["mean_score"]),
        "train_frozen_drive_mean": nlc._opt_float(
            battery["train_frozen_drive"]["mean_score"]
        ),
        "train_axial_only_mean": nlc._opt_float(
            battery["train_axial_only"]["mean_score"]
        ),
        "dev_default_interpreter_mean": nlc._opt_float(
            battery["dev_default_interpreter"]["training_score"]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
    }
    return _LoadedDualFieldTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_dual_field_champion_replay(
    battery: Mapping[str, object],
    config: DualFieldDetourConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Reconstruct champion genotypes and verify deterministic bit-exact replay."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_dual_field_candidate(
        genome, slot_genome, config, deadline=deadline
    )
    _require(
        eval_res["status"] == "eligible"
        and eval_res["observed_field_frame"] == config.field_frame
        and eval_res["observed_secondary_sensing"] is config.secondary_sensing_active
        and eval_res["training_score"] == battery["champion_training_score"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_dual_field_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_training_score"] = battery["champion_training_score"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion battery replay mismatch for {config.dual_condition} seed {config.seed}",
    )
    return {
        "dual_condition": config.dual_condition,
        "field_frame": config.field_frame,
        "observed_field_frame": str(replayed["observed_field_frame"]),
        "observed_secondary_sensing": bool(replayed["observed_secondary_sensing"]),
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "summary_label": str(replayed["summary_label"]),
        "matched": True,
    }


def _pilot_seed0_adult_iso_ok(battery: Mapping[str, object]) -> bool:
    """Operational seed-0 momentum gate: 0 shared failures, >=1 eligible iso ep, all eligible <=1e-12."""
    if int(battery.get("shared_non_iso_failures", 1)) != 0:
        return False
    iso_arm = battery.get("train_adult_iso")
    if not isinstance(iso_arm, Mapping):
        return False
    iso_max = iso_arm.get("max_com_displacement")
    if iso_max is not None:
        m_val = float(iso_max)
        if not math.isfinite(m_val) or m_val > 1e-12:
            return False
    episodes = iso_arm.get("episodes")
    if not isinstance(episodes, Mapping) or not episodes:
        return False
    eligible_disps: list[float] = []
    for ep in episodes.values():
        if not isinstance(ep, Mapping):
            return False
        if ep.get("status") == "eligible":
            disp = ep.get("com_displacement")
            if disp is None:
                return False
            d_val = float(disp)
            if not math.isfinite(d_val) or d_val > 1e-12:
                return False
            eligible_disps.append(d_val)
    return len(eligible_disps) >= 1


def _eligible_iso_stats(battery: Mapping[str, object]) -> tuple[int, float | None]:
    iso_arm = battery.get("train_adult_iso")
    if not isinstance(iso_arm, Mapping):
        return 0, None
    episodes = iso_arm.get("episodes")
    if not isinstance(episodes, Mapping):
        return 0, None
    disps = [
        float(ep["com_displacement"])
        for ep in episodes.values()
        if isinstance(ep, Mapping)
        and ep.get("status") == "eligible"
        and ep.get("com_displacement") is not None
    ]
    return len(disps), (max(disps) if disps else None)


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
    tpl = _dual_config_from_dict(manifest["template"])
    prov = _provenance_identity(manifest["provenance"])

    init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
    per_trial: list[dict[str, object]] = []
    replays: list[dict[str, object]] = []
    frames_ok = True
    sec_ok = True

    for cond in DUAL_CONDITIONS:
        cppn_runner._remaining(deadline)
        cfg = replace(tpl, seed=0, dual_condition=cond)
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
        rep = verify_dual_field_champion_replay(loaded.battery, cfg, deadline=deadline)
        replays.append(rep)
        frames_ok = frames_ok and (rep["observed_field_frame"] == cfg.field_frame)
        sec_ok = sec_ok and (
            rep["observed_secondary_sensing"] is cfg.secondary_sensing_active
        )
        per_trial.append(loaded.summary)

    elapsed = time.perf_counter() - started
    out_doc: dict[str, object] = {
        "schema_version": 1,
        "status": "completed",
        "trials": len(per_trial),
        "initial_populations_match": True,
        "observed_field_frames_match": frames_ok,
        "observed_secondary_sensing_match": sec_ok,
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
    template: DualFieldDetourConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Run --pilot: Part A + seed 0 x 3 conditions into pilot_suite/ + operational pilot_gate.json."""
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    cfg_t = DualFieldDetourConfig() if template is None else template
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

    print(
        "[Pilot] Running Part A (28-input body_local approach-vs-flee + zero-shot detour + rot90 + fast-path)...",
        flush=True,
    )
    part_a = run_part_a_diagnostics(root / "part_a", config=cfg_t)
    print(f"[Pilot] Part A done: all_passed={part_a['all_passed']}", flush=True)
    if not part_a["all_passed"]:
        report: dict[str, object] = {
            "schema_version": 1,
            "passed": False,
            "halted_at": "part_a",
            "gates": {"part_a_passed": False},
            "part_a_passed": False,
            "template": asdict(cfg_t),
        }
        cppn_runner._write_json(root / "pilot_gate.json", report)
        return report

    print(
        f"[Pilot] Running seed 0 x 3 conditions into pilot_suite/ (workers={max_workers})...",
        flush=True,
    )
    pilot_suite_dir = root / "pilot_suite"
    execute_dual_field_suite(
        pilot_suite_dir,
        seeds=PILOT_SEEDS,
        conditions=DUAL_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="pilot",
    )
    pilot_ver = _verify_pilot_only_analysis(
        pilot_suite_dir,
        root / "pilot_analysis",
        compare_timeout_seconds=eff_cmp_to,
    )

    pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
    trial_timings = []
    for cond in DUAL_CONDITIONS:
        st = _read_json(pilot_suite_dir / "first" / cond / "seed_0" / "status.json")
        trial_timings.append(
            {
                "dual_condition": cond,
                "observed_field_frame": st["observed_field_frame"],
                "observed_secondary_sensing": st["observed_secondary_sensing"],
                "seed": 0,
                "elapsed_seconds": float(st["elapsed_seconds"]),
                "ablation_elapsed_seconds": float(st["ablation_elapsed_seconds"]),
            }
        )
    max_pilot_trial_s = max(float(t["elapsed_seconds"]) for t in trial_timings)
    pilot_compare_s = float(pilot_ver["pilot_compare_elapsed_seconds"])  # type: ignore[arg-type]
    per_cond = {str(r["dual_condition"]): r for r in pilot_ver["per_trial"]}  # type: ignore[union-attr]
    seed0_batteries = {
        c: _read_json(pilot_suite_dir / "first" / c / "seed_0" / "champion_battery.json")
        for c in DUAL_CONDITIONS
    }
    seed0_iso_stats = {
        c: _eligible_iso_stats(seed0_batteries[c]) for c in DUAL_CONDITIONS
    }

    all_iso_ok = all(
        _pilot_seed0_adult_iso_ok(seed0_batteries[c]) for c in DUAL_CONDITIONS
    )
    pessimistic_1wave_s = max_pilot_trial_s * _CONTENTION_FACTOR
    trial_margin_ok = pessimistic_1wave_s * 3.0 <= cfg_t.trial_timeout_seconds
    compare_margin_ok = (
        pilot_compare_s * 3.0 * _CONTENTION_FACTOR <= cfg_t.compare_timeout_seconds
    )

    gates = {
        "part_a_passed": bool(part_a["all_passed"]),
        "all_3_seed0_trials_completed": bool(
            pilot_ver["trials"] == len(DUAL_CONDITIONS)
        ),
        "initial_populations_match": bool(pilot_ver["initial_populations_match"]),
        "observed_field_frames_match": bool(pilot_ver["observed_field_frames_match"]),
        "observed_secondary_sensing_match": bool(
            pilot_ver["observed_secondary_sensing_match"]
        ),
        "all_3_seed0_champion_replays_bit_exact": bool(
            pilot_ver["champion_replays_verified"] == len(DUAL_CONDITIONS)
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
        "pessimistic_prod_1wave_minutes": float(pessimistic_1wave_s / 60.0),
        "pessimistic_prod_1wave_ceiling_minutes": float(
            (cfg_t.trial_timeout_seconds / 3.0) / 60.0
        ),
        "trial_timeout_seconds": float(cfg_t.trial_timeout_seconds),
        "pilot_compare_seconds": float(pilot_compare_s),
        "pessimistic_prod_compare_3x_seconds": float(
            pilot_compare_s * 3.0 * _CONTENTION_FACTOR
        ),
        "compare_timeout_seconds": float(cfg_t.compare_timeout_seconds),
        "trial_timings": trial_timings,
        "template": asdict(cfg_t),
        "provenance": pilot_manifest["provenance"],
        "pilot_suite_file_count": len(file_hashes),
        "pilot_suite_file_sha256": file_hashes,
        "seed0_descriptive_stats": {
            cond: {
                "field_frame": per_cond[cond]["field_frame"],
                "observed_field_frame": per_cond[cond]["observed_field_frame"],
                "observed_secondary_sensing": per_cond[cond][
                    "observed_secondary_sensing"
                ],
                "champion_id": per_cond[cond]["champion_id"],
                "champion_training_score": per_cond[cond]["champion_training_score"],
                "train_food_mean": per_cond[cond]["train_food_mean"],
                "train_flee_mean": per_cond[cond]["train_flee_mean"],
                "detour_0_180_score": per_cond[cond]["detour_0_180_score"],
                "detour_score_gain_over_ablated": per_cond[cond][
                    "detour_score_gain_over_ablated"
                ],
                "summary_label": per_cond[cond]["summary_label"],
                "train_adult_iso_status": per_cond[cond]["train_adult_iso_status"],
                "train_adult_iso_eligible_episodes": seed0_iso_stats[cond][0],
                "train_adult_iso_eligible_max_disp": seed0_iso_stats[cond][1],
                "total_ineligible": int(per_cond[cond]["total_ineligible"]),
                "shared_non_iso_failures": int(
                    per_cond[cond]["shared_non_iso_failures"]
                ),
            }
            for cond in DUAL_CONDITIONS
        },
    }
    cppn_runner._write_json(root / "pilot_gate.json", pilot_report)
    return pilot_report


def verify_pilot_gate_for_production(
    run_root: Path,
    expected_template: DualFieldDetourConfig,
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
        and pilot_manifest["completed_trials"] == len(DUAL_CONDITIONS)
        and pilot_manifest["total_trials"] == len(DUAL_CONDITIONS)
        and pilot_manifest["failure"] is None,
        "pilot_suite/suite.json incomplete or invalid",
    )

    gate_prov = _provenance_identity(gate["provenance"])
    pilot_prov = _provenance_identity(pilot_manifest["provenance"])
    current_prov = _provenance_identity(_dual_field_provenance(deadline))
    _require(gate_prov == pilot_prov, "pilot_gate provenance != pilot_suite provenance")
    _require(
        pilot_prov == current_prov,
        "current repo provenance != pilot provenance (edits or commits occurred after --pilot)",
    )

    gate_tpl = _dual_config_from_dict(gate["template"])
    pilot_tpl = _dual_config_from_dict(pilot_manifest["template"])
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
    template: DualFieldDetourConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Verify seed-0 pilot gate & SHA-256 BEFORE spawning workers, then run seeds 1,2 + ONE unified analysis."""
    root = Path(run_root)
    prod_suite_dir = root / "prod_suite"
    analysis_dir = root / "analysis" if out_dir is None else Path(out_dir)

    cfg_t = DualFieldDetourConfig() if template is None else template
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
    execute_dual_field_suite(
        prod_suite_dir,
        seeds=PRODUCTION_REMAINING_SEEDS,
        conditions=DUAL_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="production",
    )
    return compare_dual_field_suite(
        root,
        analysis_dir,
        compare_timeout_seconds=eff_cmp_to,
        verify_replays=True,
    )


def _select_best_dual_field_champion(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    local_only = [e for e in entries if e[0] == "dual_field_local"]
    pool = local_only if local_only else list(entries)
    rank_map = {
        "full_dual_channel_avoider": 4,
        "4dir_approach_flee": 3,
        "approach_flee_differentiated": 2,
        "single_channel_responder": 1,
        "non_responder": 0,
        "battery_failed": -1,
    }

    def _key(item: tuple[str, int, dict[str, object]]):
        _, seed, bat = item
        lbl = str(bat.get("summary_label", "non_responder"))
        gain = bat.get("detour_score_gain_over_ablated")
        tr_sc = bat.get("champion_training_score")
        return (
            rank_map.get(lbl, 0),
            -1e9 if gain is None else float(gain),  # type: ignore[arg-type]
            -1e9 if tr_sc is None else float(tr_sc),  # type: ignore[arg-type]
            -int(seed),
        )

    cond, seed, chosen = max(pool, key=_key)
    tr = chosen["train_discrim_4ep"]
    det = chosen["zeroshot_detour_0_180"]
    f_m = tr.get("food_mean")  # type: ignore[union-attr]
    fl_m = tr.get("flee_mean")  # type: ignore[union-attr]
    d_sc = det.get("mean_score")  # type: ignore[union-attr]
    label = (
        f"Best dual-field: {cond} s{seed} ({chosen['champion_id']}, {chosen['summary_label']}, "
        f"food={0.0 if f_m is None else float(f_m):+.2f}, "
        f"flee={0.0 if fl_m is None else float(fl_m):+.2f}, "
        f"detour={0.0 if d_sc is None else float(d_sc):+.2f})"
    )
    return (
        chosen,
        label,
        {
            "dual_condition": cond,
            "field_frame": chosen["field_frame"],
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "summary_label": chosen["summary_label"],
            "train_food_mean": nlc._opt_float(f_m),
            "train_flee_mean": nlc._opt_float(fl_m),
            "detour_0_180_score": nlc._opt_float(d_sc),
            "detour_score_gain_over_ablated": nlc._opt_float(
                chosen.get("detour_score_gain_over_ablated")
            ),
        },
    )


def _plot_dual_field_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.4))
    ax_tr, ax_gen, ax_det, ax_abl = axes.flat

    short_names = [
        "dual_field_local\n(body_local, A+B)",
        "attract_only_control\n(body_local, A only)",
        "dual_field_world_ctrl\n(world, A+B)",
    ]
    x_c = np.arange(len(DUAL_CONDITIONS))

    def _means(key: str) -> list[float]:
        out = []
        for cond in DUAL_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["dual_condition"] == cond and r[key] is not None
            ]
            out.append(float(np.mean(vals)) if vals else 0.0)
        return out

    # (0, 0) Trained Approach vs Flee + Gradient Inversion
    w1 = 0.16
    for off, key, lbl, col in (
        (-2.0 * w1, "train_food_mean", "Train Food (0/180)", _FOOD_COLOR),
        (-1.0 * w1, "train_flee_mean", "Train Flee (0/180)", _TOXIN_COLOR),
        (0.0 * w1, "train_mean", "Train 4-Ep Mean", "tab:blue"),
        (1.0 * w1, "food_grad_inv_mean", "Food Grad-Inv", "coral"),
        (2.0 * w1, "toxin_grad_inv_mean", "Toxin Grad-Inv (<0)", "firebrick"),
    ):
        ax_tr.bar(x_c + off, _means(key), width=w1, color=col, label=lbl)
    ax_tr.axhline(0.0, color="black", linewidth=0.8)
    ax_tr.axhline(0.30, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_tr.set_xticks(x_c, short_names, fontsize=8.2)
    ax_tr.set_ylabel("Directional progress (cells)")
    ax_tr.set_title(f"Trained Approach-vs-Flee & Gradient Inversion (n={len(seeds)}/cond)")
    ax_tr.legend(fontsize=7.3)
    ax_tr.grid(alpha=0.3, axis="y")

    # (0, 1) Held-out Orthogonal (90/270) & Diagonal (45/225) Generalization
    w2 = 0.18
    for off, key, lbl, col in (
        (-1.5 * w2, "ortho_food_mean", "Heldout 90/270 Food", _FOOD_COLOR),
        (-0.5 * w2, "ortho_flee_mean", "Heldout 90/270 Flee", _TOXIN_COLOR),
        (0.5 * w2, "diag_food_mean", "Heldout 45/225 Food", "#1b7f79"),
        (1.5 * w2, "diag_flee_mean", "Heldout 45/225 Flee", "#9d0208"),
    ):
        ax_gen.bar(x_c + off, _means(key), width=w2, color=col, label=lbl)
    ax_gen.axhline(0.0, color="black", linewidth=0.8)
    ax_gen.axhline(0.20, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_gen.set_xticks(x_c, short_names, fontsize=8.2)
    ax_gen.set_ylabel("Directional progress (cells)")
    ax_gen.set_title("Held-Out Direction Generalization (Orthogonal & Diagonal)")
    ax_gen.legend(fontsize=7.3)
    ax_gen.grid(alpha=0.3, axis="y")

    # (1, 0) Zero-Shot Simultaneous Hazard Avoidance + Label Counts
    for off, key, lbl, col in (
        (-2.0 * w1, "detour_0_180_score", "Detour 0/180 score", "tab:blue"),
        (-1.0 * w1, "detour_sec_ablated_score", "Detour B-ablated score", "gray"),
        (0.0 * w1, "detour_score_gain_over_ablated", "Gain over B-abl (>0.05)", "tab:purple"),
        (1.0 * w1, "detour_0_180_penalty", "Dual toxin penalty", "tab:orange"),
        (2.0 * w1, "detour_0_180_mirror_deflect", "Mirror deflect", "seagreen"),
    ):
        ax_det.bar(x_c + off, _means(key), width=w1, color=col, label=lbl)
    ax_det.axhline(0.0, color="black", linewidth=0.8)
    for i_a, cond in enumerate(DUAL_CONDITIONS):
        counts = Counter(
            str(r["summary_label"]) for r in per_trial if r["dual_condition"] == cond
        )
        cls_txt = "\n".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        ax_det.text(
            float(i_a),
            0.03,
            cls_txt,
            transform=ax_det.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85},
        )
    ax_det.set_xticks(x_c, short_names, fontsize=8.2)
    ax_det.set_ylabel("Detour score / penalty / deflection")
    ax_det.set_title("Zero-Shot Simultaneous Hazard Avoidance (Untrained Transfer) & Labels")
    ax_det.legend(fontsize=7.1)
    ax_det.grid(alpha=0.3, axis="y")

    # (1, 1) Causal Ablation Suite on Trained 4-Episode Task
    w3 = 0.13
    for off, key, lbl, col in (
        (-2.5 * w3, "train_mean", "Live 4-ep", "tab:blue"),
        (-1.5 * w3, "train_both_ablated_mean", "Both A+B ablated", "black"),
        (-0.5 * w3, "train_signaling_ablated_mean", "Signaling ablated", "tab:orange"),
        (0.5 * w3, "train_frozen_drive_mean", "Frozen drive", "goldenrod"),
        (1.5 * w3, "train_axial_only_mean", "Axial only", "tab:brown"),
        (2.5 * w3, "dev_default_interpreter_mean", "Default interp", "tab:pink"),
    ):
        ax_abl.bar(x_c + off, _means(key), width=w3, color=col, label=lbl)
    ax_abl.axhline(0.0, color="black", linewidth=0.8)
    ax_abl.set_xticks(x_c, short_names, fontsize=8.2)
    ax_abl.set_ylabel("4-episode mean score (cells)")
    ax_abl.set_title("Causal Ablation Suite on 4-Episode Task")
    ax_abl.legend(fontsize=7.1, ncol=2)
    ax_abl.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Slice 11: 2-Channel Attractant/Repellent Differentiation & Zero-Shot Hazard Avoidance",
        fontsize=11.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def compare_dual_field_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Unified comparator loading 0->pilot_suite and 1,2->prod_suite with full integrity & causal contrasts."""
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

        pilot_tpl = _dual_config_from_dict(pilot_manifest["template"])
        prod_tpl = _dual_config_from_dict(prod_manifest["template"])
        gate_tpl = _dual_config_from_dict(gate["template"])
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
            and pilot_manifest["completed_trials"] == len(DUAL_CONDITIONS)
            and pilot_manifest["total_trials"] == len(DUAL_CONDITIONS)
            and pilot_manifest["failure"] is None,
            "pilot_suite incomplete or plan mismatch",
        )
        _require(
            prod_manifest["schema_version"] == 1
            and prod_manifest["suite_role"] == "production"
            and prod_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(prod_manifest["seeds"]) == PRODUCTION_REMAINING_SEEDS
            and prod_manifest["completed_trials"] == 2 * len(DUAL_CONDITIONS)
            and prod_manifest["total_trials"] == 2 * len(DUAL_CONDITIONS)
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
            Path("experiments") / "body_observation" / "neat_dual_field_detour.py"
        )
        current_prov = _provenance_identity(_dual_field_provenance(deadline))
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
        sec_channel_deltas: list[dict[str, object]] = []
        frame_deltas: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in ALL_SEEDS:
            seed_suite_dir = pilot_suite_dir if seed == 0 else prod_suite_dir
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_rows: dict[str, dict[str, object]] = {}

            for cond in DUAL_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(prod_tpl, seed=seed, dual_condition=cond)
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
                        verify_dual_field_champion_replay(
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
                    **{f"label_{c}": seed_rows[c]["summary_label"] for c in DUAL_CONDITIONS},
                    **{f"train_{c}": seed_rows[c]["train_mean"] for c in DUAL_CONDITIONS},
                    **{f"food_{c}": seed_rows[c]["train_food_mean"] for c in DUAL_CONDITIONS},
                    **{f"flee_{c}": seed_rows[c]["train_flee_mean"] for c in DUAL_CONDITIONS},
                    **{
                        f"detour_{c}": seed_rows[c]["detour_0_180_score"]
                        for c in DUAL_CONDITIONS
                    },
                    **{
                        f"det_gain_{c}": seed_rows[c]["detour_score_gain_over_ablated"]
                        for c in DUAL_CONDITIONS
                    },
                }
            )

            loc_r = seed_rows["dual_field_local"]
            att_r = seed_rows["attract_only_control"]
            wld_r = seed_rows["dual_field_world_control"]

            def _diff(r1: Mapping[str, object], r2: Mapping[str, object], key: str) -> float | None:
                a, b = r1.get(key), r2.get(key)
                return None if (a is None or b is None) else float(a) - float(b)  # type: ignore[arg-type]

            sec_channel_deltas.append(
                {
                    "seed": seed,
                    "local_label": loc_r["summary_label"],
                    "attract_only_label": att_r["summary_label"],
                    "delta_train_mean": _diff(loc_r, att_r, "train_mean"),
                    "delta_train_food_mean": _diff(loc_r, att_r, "train_food_mean"),
                    "delta_train_flee_mean": _diff(loc_r, att_r, "train_flee_mean"),
                    "delta_detour_score": _diff(loc_r, att_r, "detour_0_180_score"),
                    "delta_detour_exposure": _diff(loc_r, att_r, "detour_0_180_exposure"),
                }
            )
            frame_deltas.append(
                {
                    "seed": seed,
                    "local_label": loc_r["summary_label"],
                    "world_label": wld_r["summary_label"],
                    "delta_train_mean": _diff(loc_r, wld_r, "train_mean"),
                    "delta_train_food_mean": _diff(loc_r, wld_r, "train_food_mean"),
                    "delta_train_flee_mean": _diff(loc_r, wld_r, "train_flee_mean"),
                    "delta_ortho_food_mean": _diff(loc_r, wld_r, "ortho_food_mean"),
                    "delta_ortho_flee_mean": _diff(loc_r, wld_r, "ortho_flee_mean"),
                    "delta_detour_score": _diff(loc_r, wld_r, "detour_0_180_score"),
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_dual_field_comparison(
            out / "dual_field_comparison.png", ALL_SEEDS, per_trial
        )

        cppn_runner._remaining(deadline)
        best_bat, best_lbl, best_meta = _select_best_dual_field_champion(battery_entries)
        tr_eps = best_bat["train_discrim_4ep"]["episodes"]  # type: ignore[index]
        det_eps = best_bat["zeroshot_detour_0_180"]["episodes"]  # type: ignore[index]
        _save_4panel_dual_field_gif(
            out / "best_dual_field.gif",
            cell_ids=best_bat["cell_ids"],  # type: ignore[arg-type]
            bonds=best_bat["bonds"],  # type: ignore[arg-type]
            panel_entries=(
                ("1. Food A @0 deg", tr_eps["ep0_food_0"]),
                ("2. Toxin B @0 deg (same +x!)", tr_eps["ep2_toxin_0"]),
                ("3. Zero-Shot Detour 0 deg (+12 deg B)", det_eps["det_0_pos"]),
                ("4. Zero-Shot Detour 0 deg (-12 deg B)", det_eps["det_0_neg"]),
            ),
            com_origin=best_bat["com_origin"],  # type: ignore[arg-type]
            hazard_tau=float(best_bat["hazard_tau"]),  # type: ignore[arg-type]
            label_prefix=best_lbl,
            fps=6,
            keyframe_png_path=out / "best_dual_field_keyframe.png",
        )

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in DUAL_CONDITIONS:
            c_rows = [r for r in per_trial if r["dual_condition"] == cond]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["train_adult_iso_max_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["train_adult_iso_max_disp"] is not None
            ]
            condition_aggregates[cond] = {
                "field_frame": DUAL_CONDITION_SPECS[cond]["field_frame"],
                "zero_secondary_field_inputs": DUAL_CONDITION_SPECS[cond][
                    "zero_secondary_field_inputs"
                ],
                "observed_field_frames": sorted(
                    {str(r["observed_field_frame"]) for r in c_rows}
                ),
                "observed_secondary_sensing_values": sorted(
                    {bool(r["observed_secondary_sensing"]) for r in c_rows}
                ),
                "mean_train_mean": _mean_opt("train_mean"),
                "mean_train_food_mean": _mean_opt("train_food_mean"),
                "mean_train_flee_mean": _mean_opt("train_flee_mean"),
                "mean_ortho_food_mean": _mean_opt("ortho_food_mean"),
                "mean_ortho_flee_mean": _mean_opt("ortho_flee_mean"),
                "mean_diag_food_mean": _mean_opt("diag_food_mean"),
                "mean_diag_flee_mean": _mean_opt("diag_flee_mean"),
                "mean_food_grad_inv": _mean_opt("food_grad_inv_mean"),
                "mean_toxin_grad_inv": _mean_opt("toxin_grad_inv_mean"),
                "mean_detour_0_180_score": _mean_opt("detour_0_180_score"),
                "mean_detour_0_180_food": _mean_opt("detour_0_180_food"),
                "mean_detour_0_180_exposure": _mean_opt("detour_0_180_exposure"),
                "mean_detour_0_180_penalty": _mean_opt("detour_0_180_penalty"),
                "mean_detour_0_180_mirror_deflect": _mean_opt(
                    "detour_0_180_mirror_deflect"
                ),
                "mean_detour_90_270_score": _mean_opt("detour_90_270_score"),
                "mean_detour_sec_ablated_score": _mean_opt("detour_sec_ablated_score"),
                "mean_detour_sec_ablated_exposure": _mean_opt(
                    "detour_sec_ablated_exposure"
                ),
                "mean_detour_score_gain_over_ablated": _mean_opt(
                    "detour_score_gain_over_ablated"
                ),
                "mean_detour_exposure_reduction": _mean_opt("detour_exposure_reduction"),
                "mean_signaling_ablated": _mean_opt("train_signaling_ablated_mean"),
                "mean_frozen_drive": _mean_opt("train_frozen_drive_mean"),
                "mean_axial_only": _mean_opt("train_axial_only_mean"),
                "mean_dev_default_interpreter": _mean_opt(
                    "dev_default_interpreter_mean"
                ),
                "max_train_adult_iso_disp": (
                    float(np.max(iso_vals)) if iso_vals else None
                ),
                "approach_flee_differentiated_count": int(
                    sum(1 for r in c_rows if r["is_approach_flee_differentiated"])
                ),
                "four_dir_approach_flee_count": int(
                    sum(1 for r in c_rows if r["is_4dir_approach_flee"])
                ),
                "zeroshot_hazard_avoider_count": int(
                    sum(1 for r in c_rows if r["is_zeroshot_hazard_avoider"])
                ),
                "body_length_confounded_count": int(
                    sum(1 for r in c_rows if r["body_length_confounded"])
                ),
                "toxin_unencountered_count": int(
                    sum(1 for r in c_rows if r["toxin_unencountered"])
                ),
                "full_bypass_achieved_count": int(
                    sum(1 for r in c_rows if r["full_bypass_achieved"])
                ),
                "summary_label_counts": dict(
                    Counter(str(r["summary_label"]) for r in c_rows)
                ),
                "mean_champion_cells": _mean_opt("champion_cells"),
                "mean_champion_hinges": _mean_opt("champion_hinges"),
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
            "experiment": "neat_dual_field_detour_slice11",
            "training_score_formula": "mean_4ep_food_and_flee",
            "honest_scope_note": (
                "Training directly selects ONLY 2-channel approach-vs-flee differentiation "
                "(single-field antipodal episodes). Simultaneous Field A + Field B detour "
                "batteries measure UNTRAINED zero-shot hazard avoidance / lateral deflection; "
                "full post-hazard bypass is reported only when food_progress > R_B."
            ),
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
            "causal_secondary_channel_comparison": {
                "treatment": "dual_field_local",
                "control": "attract_only_control",
                "per_seed_deltas": sec_channel_deltas,
                "mean_delta_train_mean": _dmean(sec_channel_deltas, "delta_train_mean"),
                "mean_delta_train_flee_mean": _dmean(
                    sec_channel_deltas, "delta_train_flee_mean"
                ),
                "mean_delta_detour_score": _dmean(
                    sec_channel_deltas, "delta_detour_score"
                ),
                "mean_delta_detour_exposure": _dmean(
                    sec_channel_deltas, "delta_detour_exposure"
                ),
            },
            "causal_frame_comparison": {
                "treatment": "dual_field_local",
                "control": "dual_field_world_control",
                "per_seed_deltas": frame_deltas,
                "mean_delta_train_mean": _dmean(frame_deltas, "delta_train_mean"),
                "mean_delta_ortho_food_mean": _dmean(
                    frame_deltas, "delta_ortho_food_mean"
                ),
                "mean_delta_ortho_flee_mean": _dmean(
                    frame_deltas, "delta_ortho_flee_mean"
                ),
                "mean_delta_detour_score": _dmean(frame_deltas, "delta_detour_score"),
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
            "best_dual_field_gif": best_meta,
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
        "--part-a-only",
        action="store_true",
        help="Run ONLY Part A early gate into --run-root.",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Run Part A + seed 0 x 3 conditions into pilot_suite/ + pilot_gate.json.",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Verify pilot_gate + seed-0 SHA-256s, run seeds 1..2 into prod_suite/, and run ONE unified analysis.",
    )
    mode.add_argument(
        "--analyze-only",
        action="store_true",
        help="Load 0->pilot_suite and 1,2->prod_suite, verify integrity & replays, and render plots/GIF.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of trial worker processes (default: 6).",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=10800.0,
        help="Cooperative suite-wide deadline in seconds (default: 10800.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=1200.0,
        help="Cooperative comparison/replay/plotting deadline in seconds (default: 1200.0).",
    )
    args = parser.parse_args(argv)

    if args.part_a_only:
        part_a = run_part_a_diagnostics(args.run_root)
        print(
            json.dumps(
                {
                    "all_passed": part_a["all_passed"],
                    "five_cells_grown": part_a["five_cells_grown"],
                    "relpos_input_edges_count": part_a["relpos_input_edges_count"],
                    "train_passed": part_a["train_discrim_4ep"]["passed"],
                    "train_checks": part_a["train_discrim_4ep"]["checks"],
                    "train_food_mean": part_a["train_discrim_4ep"]["food_mean"],
                    "train_food_min": part_a["train_discrim_4ep"]["food_min"],
                    "train_flee_mean": part_a["train_discrim_4ep"]["flee_mean"],
                    "train_flee_min": part_a["train_discrim_4ep"]["flee_min"],
                    "primary_grad_inv_food": part_a["primary_grad_inv_food"]["mean_score"],
                    "secondary_grad_inv_flee": part_a["secondary_grad_inv_flee"]["mean_score"],
                    "both_fields_ablated": part_a["both_fields_ablated"]["mean_score"],
                    "adult_iso_max_disp": part_a["adult_iso"]["max_com_displacement"],
                    "detour_passed": part_a["zeroshot_detour_0_180"]["passed"],
                    "detour_checks": part_a["zeroshot_detour_0_180"]["checks"],
                    "detour_dual_score": part_a["zeroshot_detour_0_180"]["mean_score"],
                    "detour_dual_food": part_a["zeroshot_detour_0_180"]["mean_food_progress"],
                    "detour_dual_exposure": part_a["zeroshot_detour_0_180"]["mean_cell_max_exposure"],
                    "detour_dual_mirror_deflect": part_a["zeroshot_detour_0_180"]["mirror_deflect"],
                    "detour_att_only_score": part_a["zeroshot_detour_secondary_ablated"]["mean_score"],
                    "detour_att_only_exposure": part_a["zeroshot_detour_secondary_ablated"]["mean_cell_max_exposure"],
                    "detour_att_only_penalty": part_a["zeroshot_detour_secondary_ablated"]["mean_toxin_penalty"],
                    "detour_att_only_mirror_deflect": part_a["zeroshot_detour_secondary_ablated"]["mirror_deflect"],
                    "t55_max_val_B_0_180": part_a["zeroshot_detour_0_180"]["max_t55_max_val_B"],
                    "t55_max_val_B_90_270": part_a["zeroshot_detour_90_270"]["max_t55_max_val_B"],
                    "rotation_90deg_invariance": part_a["rotation_90deg_invariance"],
                    "fast_path_timing": part_a["fast_path_timing"],
                    "positive_control_classification": part_a[
                        "positive_control_classification"
                    ],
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
        summary = compare_dual_field_suite(
            args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 11 dual-field detour completed: {summary['trials']} trials "
        f"(pilot={summary['pilot_trials']}, prod={summary['production_trials']}), "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"total_suite_elapsed={summary['total_suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
