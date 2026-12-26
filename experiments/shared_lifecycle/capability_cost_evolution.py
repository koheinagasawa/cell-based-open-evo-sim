"""Strategy D (Two-Track Hybrid) — Ecology Track, Slice 2: Capability-Derived Maintenance Cost.

Tests whether capability-derived per-cell maintenance costs (`CapabilityCostConfig`)
drive autonomous germline-soma differentiation (`P0` stem vs `P1` muscle / `P2` skeleton)
over 2,000 control intervals (6 seeds x 4 conditions = 24 runs + full independent replay)
in a single-resource pure linear RFT arena (`dt=0.005`, no soil fertility, no byproduct).

Causal & design honesty notes:
  - The capability-cost weights `(0.12, 0.35, 0.05, 0.10)` and actuation term
    `max_strain + max_bend_angle` are designer-chosen uniform physical weights (not claimed
    to have zero arbitrariness); they remove hard-coded profile IDs while leaving weight
    calibration as an explicit design choice.
  - `uniform_coevolution` sets uniform maintenance `0.585` to match founder `P0` stem cost.
    Once non-stem cells differentiate (`P1=0.250`, `P2=0.170 <= 0.585`), realized mean
    per-cell per-interval maintenance drops below `0.585`, so price-structure vs total-cost
    level remains partially confounded; realized per-cell per-interval maintenance paid is
    reported explicitly for every condition.
  - Tank B uses per-condition ecology-matched costs (`reproduce_min_energy=1e9`), preserving
    each condition's `capability_cost` or uniform `maintenance_cost` while suppressing
    reproduction in isolated seed-cell re-development (`max_age=None`, `assay_steps=120`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import platform
import sys
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation.parallel_trials import (
    SuiteTrialTask,
    run_suite_trials,
)
from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.bending_ecology_evolution import (
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _source_hashes as _ecology_source_hashes,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.interpreter_ecology_evolution import (
    _classify_slot_expression,
    _run_single_isolated_tank_interp,
)
from experiments.shared_lifecycle.multiniche_longrun_evolution import (
    _ASSAY_STATUSES,
    _DEFAULT_INTERP_15,
    _DEFAULT_INTERP_HASH,
    _collect_disk_usage,
    _combine_pair_status,
    _evaluate_tank_a_arm,
    _evaluate_tank_b_arm,
    _fmt_med_iqr,
    _load_and_validate_final_genomes,
    _read_metrics_csv,
    _require_finite_real,
    _require_pos_int,
    _summarize_tank_records,
    _weighted_mean,
    audit_operable_sensing_and_wiring,
    exact_rarefied_unique_count,
    interpreter_loci_vector,
    summarize_values,
)
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
)
from simulation.cppn import (
    CPPNGenome,
    MutationConfig,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import InertialPhysicsConfig
from simulation.shared_lifecycle import (
    CapabilityCostConfig,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)

_CONSERVATION_TOL = 1e-9
_PILOT_CONSERVATION_TOL = 5e-10
_DRIFT_TOL = 1e-9
_MAINTENANCE_TOL = 1e-9

BODY_PLAN_CATEGORIES: tuple[str, ...] = (
    "all_stem",
    "stem_plus_muscle",
    "stem_plus_skeleton",
    "three_tissue",
    "stemless",
)

PILOT_CONDITION_NAMES: tuple[str, ...] = (
    "capability_coevolution",
    "uniform_coevolution",
    "capability_homogeneous",
)


@dataclass(frozen=True)
class CapabilityCostCondition:
    name: str
    use_capability_cost: bool
    homogeneous_tissue: bool
    axial_only: bool
    interpreter_mutation: bool
    label: str
    color: str


CAPABILITY_COST_CONDITIONS: tuple[CapabilityCostCondition, ...] = (
    CapabilityCostCondition(
        name="capability_coevolution",
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        interpreter_mutation=True,
        label="Capability Coevolution",
        color="#1f77b4",
    ),
    CapabilityCostCondition(
        name="uniform_coevolution",
        use_capability_cost=False,
        homogeneous_tissue=False,
        axial_only=False,
        interpreter_mutation=True,
        label="Uniform Coevolution (0.585)",
        color="#ff7f0e",
    ),
    CapabilityCostCondition(
        name="capability_homogeneous",
        use_capability_cost=True,
        homogeneous_tissue=True,
        axial_only=False,
        interpreter_mutation=True,
        label="Capability Homogeneous",
        color="#2ca02c",
    ),
    CapabilityCostCondition(
        name="capability_fixed_interpreter",
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        interpreter_mutation=False,
        label="Capability Fixed Interp",
        color="#9467bd",
    ),
)

_CONDITION_BY_NAME: dict[str, CapabilityCostCondition] = {
    c.name: c for c in CAPABILITY_COST_CONDITIONS
}


@dataclass(frozen=True)
class CapabilityCostEvolutionConfig:
    """Standalone configuration for Strategy D Ecology Track Slice 2."""

    # Pure linear RFT physics
    dt: float = 0.005
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    spring_stiffness: float = 10.0
    repulsion_stiffness: float = 200.0
    max_strain: float = 0.20
    max_overlap: float = 0.45
    max_bond_ratio: float = 2.2
    max_speed: float = 15.0
    max_cells: int = 128

    # Evolution budget
    evolution_steps: int = 2000
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    timeout_seconds: float = 300.0

    # Single-resource arena (no soil fertility, no byproduct)
    evo_width: int = 9
    evo_height: int = 9
    evo_cell_size: float = 1.2
    evo_capacity: float = 5.0
    evo_regen_per_interval: float = 0.40
    evo_max_intake: float = 1.5
    evo_initial_fill: float = 1.0
    evo_diffusion_rate: float = 0.05

    # Costs, energy, and lifecycle
    capability_cost: CapabilityCostConfig = field(
        default_factory=lambda: CapabilityCostConfig(
            base_maintenance=0.12,
            reproduce_maintenance=0.35,
            bud_maintenance=0.05,
            actuation_maintenance_rate=0.10,
        )
    )
    uniform_maintenance_cost: float = 0.585
    contraction_cost_rate: float = 0.10
    bend_cost_rate: float = 0.10
    bud_cost: float = 1.0
    reproduce_cost: float = 2.0
    reproduce_min_energy: float = 4.0
    evo_initial_energy: float = 5.5
    evo_energy_max: float = 8.5
    evo_bond_energy_transfer_rate: float = 0.25
    evo_max_age: int = 80
    evo_corpse_return_fraction: float = 0.0
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
    )

    # Mutations
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(
            weight_probability=0.2,
            bias_probability=0.2,
            activation_probability=0.05,
            weight_std=0.1,
            bias_std=0.1,
        )
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(
            split_prob=0.10,
            add_prob=0.10,
            max_hidden=12,
            max_connections=36,
            add_weight_range=1.0,
        )
    )
    interpreter_slot_mutation_prob: float = 0.005

    # Dual-tank post-hoc seed-cell re-development assays & rarefaction
    rarefaction_depth: int = 10
    assay_steps: int = 120
    assay_max_cells: int = 32
    assay_min_post_dev_steps: int = 50
    assay_initial_energy: float = 28.0
    assay_maintenance_cost: float = 0.025
    assay_contraction_cost_rate: float = 0.01
    assay_bend_cost_rate: float = 0.01
    assay_bud_cost: float = 1.0
    assay_reproduce_min_energy: float = 1e9
    assay_timeout_seconds: float = 30.0
    assay_tank_b_grid_size: int = 95
    assay_tank_b_max_age: int | None = None

    def __post_init__(self) -> None:
        if self.dt not in (0.01, 0.005):
            raise ValueError("dt must be 0.01 or 0.005")
        _require_finite_real(self.drag, "drag", allow_zero=False)
        _require_finite_real(self.bond_normal_drag, "bond_normal_drag", allow_zero=True)
        qdrag = _require_finite_real(
            self.quadratic_drag, "quadratic_drag", allow_zero=True
        )
        if qdrag != 0.0:
            raise ValueError("quadratic_drag must be 0.0 for pure linear RFT")
        _require_pos_int(self.max_cells, "max_cells")
        _require_pos_int(self.evolution_steps, "evolution_steps")
        _require_finite_real(self.timeout_seconds, "timeout_seconds", allow_zero=False)
        if not self.seeds or any(
            not isinstance(s, Integral) or isinstance(s, bool) or int(s) < 0
            for s in self.seeds
        ):
            raise ValueError("seeds must be a non-empty tuple of nonnegative integers")
        if len(set(int(s) for s in self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates")
        _require_pos_int(self.evo_width, "evo_width")
        _require_pos_int(self.evo_height, "evo_height")
        _require_finite_real(self.evo_cell_size, "evo_cell_size", allow_zero=False)
        _require_finite_real(self.evo_capacity, "evo_capacity", allow_zero=False)
        _require_finite_real(self.evo_regen_per_interval, "evo_regen_per_interval")
        _require_finite_real(self.evo_max_intake, "evo_max_intake")
        _require_finite_real(self.evo_initial_fill, "evo_initial_fill")
        _require_finite_real(self.evo_diffusion_rate, "evo_diffusion_rate")
        if not isinstance(self.capability_cost, CapabilityCostConfig):
            raise ValueError("capability_cost must be a CapabilityCostConfig")
        _require_finite_real(self.uniform_maintenance_cost, "uniform_maintenance_cost")
        _require_finite_real(self.contraction_cost_rate, "contraction_cost_rate")
        _require_finite_real(self.bend_cost_rate, "bend_cost_rate")
        _require_finite_real(self.bud_cost, "bud_cost")
        _require_finite_real(self.reproduce_cost, "reproduce_cost")
        _require_finite_real(self.reproduce_min_energy, "reproduce_min_energy")
        _require_finite_real(
            self.evo_initial_energy, "evo_initial_energy", allow_zero=False
        )
        _require_finite_real(self.evo_energy_max, "evo_energy_max", allow_zero=False)
        if self.evo_energy_max < self.evo_initial_energy:
            raise ValueError("evo_energy_max must be >= evo_initial_energy")
        tr = _require_finite_real(
            self.evo_bond_energy_transfer_rate, "evo_bond_energy_transfer_rate"
        )
        if tr > 0.25:
            raise ValueError("evo_bond_energy_transfer_rate must be <= 0.25")
        _require_pos_int(self.evo_max_age, "evo_max_age")
        _require_finite_real(
            self.evo_corpse_return_fraction, "evo_corpse_return_fraction"
        )
        if not isinstance(self.separation_config, SeparationConfig):
            raise ValueError("separation_config must be a SeparationConfig")
        if not isinstance(self.mutation_config, MutationConfig):
            raise ValueError("mutation_config must be a MutationConfig")
        if not isinstance(self.structural_mutation_config, StructuralMutationConfig):
            raise ValueError(
                "structural_mutation_config must be a StructuralMutationConfig"
            )
        iprob = _require_finite_real(
            self.interpreter_slot_mutation_prob, "interpreter_slot_mutation_prob"
        )
        if iprob > 1.0:
            raise ValueError("interpreter_slot_mutation_prob must be in [0, 1]")
        _require_pos_int(self.rarefaction_depth, "rarefaction_depth")
        ast = _require_pos_int(self.assay_steps, "assay_steps")
        amin = _require_pos_int(
            self.assay_min_post_dev_steps, "assay_min_post_dev_steps"
        )
        if amin > ast:
            raise ValueError(
                f"assay_min_post_dev_steps ({amin}) must be <= assay_steps ({ast})"
            )
        _require_pos_int(self.assay_max_cells, "assay_max_cells")
        _require_finite_real(
            self.assay_initial_energy, "assay_initial_energy", allow_zero=False
        )
        _require_finite_real(self.assay_maintenance_cost, "assay_maintenance_cost")
        _require_finite_real(
            self.assay_contraction_cost_rate, "assay_contraction_cost_rate"
        )
        _require_finite_real(self.assay_bend_cost_rate, "assay_bend_cost_rate")
        _require_finite_real(self.assay_bud_cost, "assay_bud_cost")
        _require_finite_real(
            self.assay_reproduce_min_energy,
            "assay_reproduce_min_energy",
            allow_zero=False,
        )
        _require_finite_real(
            self.assay_timeout_seconds, "assay_timeout_seconds", allow_zero=False
        )
        _require_pos_int(self.assay_tank_b_grid_size, "assay_tank_b_grid_size")
        if self.assay_tank_b_max_age is not None:
            _require_pos_int(self.assay_tank_b_max_age, "assay_tank_b_max_age")
        # Eagerly validate nested configs.
        self.make_rft_physics_config()
        self.make_evo_resource_config()
        self.make_evo_cost_config(use_capability_cost=True)
        self.make_evo_cost_config(use_capability_cost=False)
        self.make_evo_death_config()
        self.make_tank_a_cost_config()
        self.make_tank_b_cost_config(use_capability_cost=True)
        self.make_tank_b_cost_config(use_capability_cost=False)

    def make_rft_physics_config(
        self,
        *,
        bond_normal_drag: float | None = None,
        max_cells: int | None = None,
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=self.dt,
            drag=self.drag,
            bond_normal_drag=(
                self.bond_normal_drag
                if bond_normal_drag is None
                else float(bond_normal_drag)
            ),
            quadratic_drag=self.quadratic_drag,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            max_speed=self.max_speed,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
        )

    def make_evo_resource_config(self) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=self.evo_regen_per_interval,
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=self.evo_initial_fill,
            diffusion_rate=self.evo_diffusion_rate,
        )

    def make_evo_cost_config(self, *, use_capability_cost: bool) -> EnergyCostConfig:
        if use_capability_cost:
            return EnergyCostConfig(
                maintenance_cost=0.0,
                contraction_cost_rate=self.contraction_cost_rate,
                bend_cost_rate=self.bend_cost_rate,
                bud_cost=self.bud_cost,
                reproduce_cost=self.reproduce_cost,
                reproduce_min_energy=self.reproduce_min_energy,
                capability_cost=self.capability_cost,
            )
        return EnergyCostConfig(
            maintenance_cost=self.uniform_maintenance_cost,
            contraction_cost_rate=self.contraction_cost_rate,
            bend_cost_rate=self.bend_cost_rate,
            bud_cost=self.bud_cost,
            reproduce_cost=self.reproduce_cost,
            reproduce_min_energy=self.reproduce_min_energy,
            capability_cost=None,
        )

    def make_evo_death_config(self) -> DeathConfig:
        return DeathConfig(
            kill_at_zero_energy=True,
            max_age=self.evo_max_age,
            corpse_return_fraction=self.evo_corpse_return_fraction,
        )

    def make_tank_a_resource_config(self) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=9,
            height=9,
            cell_size=1.0,
            capacity=0.0,
            regen_per_interval=0.0,
            max_intake_per_cell=0.0,
            initial_fill=0.0,
        )

    def make_tank_a_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.assay_maintenance_cost,
            contraction_cost_rate=self.assay_contraction_cost_rate,
            bend_cost_rate=self.assay_bend_cost_rate,
            bud_cost=self.assay_bud_cost,
            reproduce_cost=self.reproduce_cost,
            reproduce_min_energy=self.assay_reproduce_min_energy,
            capability_cost=None,
        )

    def make_tank_a_death_config(self) -> DeathConfig:
        return DeathConfig(
            kill_at_zero_energy=True,
            max_age=None,
            corpse_return_fraction=0.0,
        )

    def make_tank_b_resource_config(self) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=self.assay_tank_b_grid_size,
            height=self.assay_tank_b_grid_size,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=self.evo_capacity,
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=1.0,
            diffusion_rate=0.0,
        )

    def make_tank_b_cost_config(self, *, use_capability_cost: bool) -> EnergyCostConfig:
        return replace(
            self.make_evo_cost_config(use_capability_cost=use_capability_cost),
            reproduce_min_energy=self.assay_reproduce_min_energy,
        )

    def make_tank_b_death_config(self) -> DeathConfig:
        return DeathConfig(
            kill_at_zero_energy=True,
            max_age=self.assay_tank_b_max_age,
            corpse_return_fraction=0.0,
        )

    def make_assay_separation_config(self) -> SeparationConfig:
        return SeparationConfig(distance=self.separation_config.distance, speed=0.0)

    def tank_b_interior_limit(self) -> float:
        """Outer border threshold for Tank B: 0.5 * grid_size * cell_size - cell_size (55.8 for 95x95)."""
        return float(
            0.5 * self.assay_tank_b_grid_size * self.evo_cell_size - self.evo_cell_size
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seeds"] = [int(s) for s in self.seeds]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CapabilityCostEvolutionConfig:
        kwargs = dict(data)
        kwargs["seeds"] = tuple(int(s) for s in kwargs["seeds"])  # type: ignore[union-attr]
        kwargs["capability_cost"] = CapabilityCostConfig(
            **kwargs["capability_cost"]  # type: ignore[arg-type]
        )
        kwargs["separation_config"] = SeparationConfig(
            **kwargs["separation_config"]  # type: ignore[arg-type]
        )
        kwargs["mutation_config"] = MutationConfig(
            **kwargs["mutation_config"]  # type: ignore[arg-type]
        )
        kwargs["structural_mutation_config"] = StructuralMutationConfig(
            **kwargs["structural_mutation_config"]  # type: ignore[arg-type]
        )
        return cls(**kwargs)  # type: ignore[arg-type]


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_ecology_source_hashes(root))
    extra_relpaths = (
        "simulation/interpreter_genome.py",
        "experiments/shared_lifecycle/bending_ecology_evolution.py",
        "experiments/shared_lifecycle/interpreter_ecology_evolution.py",
        "experiments/shared_lifecycle/multiniche_longrun_evolution.py",
        "experiments/shared_lifecycle/capability_cost_evolution.py",
    )
    for rel in extra_relpaths:
        p = root / rel
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _canonical_cost_config_hash(cost_config: EnergyCostConfig) -> str:
    payload = json.dumps(
        asdict(cost_config), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _energy_cost_config_from_dict(data: Mapping[str, object]) -> EnergyCostConfig:
    kwargs = dict(data)
    raw_cap = kwargs.get("capability_cost")
    if raw_cap is not None:
        kwargs["capability_cost"] = CapabilityCostConfig(**raw_cap)  # type: ignore[arg-type]
    return EnergyCostConfig(**kwargs)  # type: ignore[arg-type]


def classify_body_plan(profile_counts: Mapping[int | str, int]) -> str:
    """Exhaustive 5-category body-plan classifier over {P0, P1, P2} cell counts."""
    p0 = int(profile_counts.get(0, profile_counts.get("0", 0)))
    p1 = int(profile_counts.get(1, profile_counts.get("1", 0)))
    p2 = int(profile_counts.get(2, profile_counts.get("2", 0)))
    if p0 < 0 or p1 < 0 or p2 < 0:
        raise ValueError("profile counts must be nonnegative")
    if p0 + p1 + p2 == 0:
        raise ValueError("cannot classify body plan with zero cells")
    if p0 == 0:
        return "stemless"
    if p1 > 0 and p2 > 0:
        return "three_tissue"
    if p1 > 0:
        return "stem_plus_muscle"
    if p2 > 0:
        return "stem_plus_skeleton"
    return "all_stem"


def classify_insitu_agents_from_snapshot(
    final_snapshot: Mapping[str, object],
) -> tuple[dict[str, int], dict[str, str]]:
    """Classify every surviving agent in final_snapshot.json into the 5 body-plan categories."""
    agents = final_snapshot.get("agents")
    cells = final_snapshot.get("cells")
    if not isinstance(agents, list) or not isinstance(cells, list):
        raise ValueError("final_snapshot missing agents/cells lists")
    profile_by_cell = {str(c["id"]): int(c["profile"]) for c in cells}
    counts = {cat: 0 for cat in BODY_PLAN_CATEGORIES}
    plan_by_agent: dict[str, str] = {}
    for agent in agents:
        aid = str(agent["id"])
        p_counts = {0: 0, 1: 0, 2: 0}
        for cid in agent["cell_ids"]:
            pid = profile_by_cell[str(cid)]
            p_counts[pid] = p_counts.get(pid, 0) + 1
        cat = classify_body_plan(p_counts)
        counts[cat] += 1
        plan_by_agent[aid] = cat
    if sum(counts.values()) != len(agents):
        raise RuntimeError("in-situ body-plan count mismatch")
    return counts, plan_by_agent


def summarize_tank_b_body_plans(pair_entries: Sequence[dict]) -> dict:
    """Summarize Tank B living body plans and non-living arms without crashing on extinct/failed."""
    cat_u = {cat: 0 for cat in BODY_PLAN_CATEGORIES}
    cat_w = {cat: 0 for cat in BODY_PLAN_CATEGORIES}
    uncl_u: dict[str, int] = {}
    uncl_w: dict[str, int] = {}
    total_u = 0
    total_w = 0
    for entry in pair_entries:
        w = int(entry["weight_total"])
        if w <= 0:
            continue
        total_u += 1
        total_w += w
        ev = entry["tank_b"]["evolved"]
        st = str(ev["status"])
        dev_cells = int(ev.get("dev_cells", 0))
        if st in ("ok", "unsettled_development") and dev_cells > 0:
            cat = classify_body_plan(ev["final_profile_counts"])
            cat_u[cat] += 1
            cat_w[cat] += w
        else:
            uncl_u[st] = uncl_u.get(st, 0) + 1
            uncl_w[st] = uncl_w.get(st, 0) + w

    classified_w = sum(cat_w.values())
    if sum(cat_u.values()) + sum(uncl_u.values()) != total_u:
        raise RuntimeError("Tank B unique body-plan accounting mismatch")
    if classified_w + sum(uncl_w.values()) != total_w:
        raise RuntimeError("Tank B weighted body-plan accounting mismatch")

    fracs = {
        cat: (float(cat_w[cat] / classified_w) if classified_w > 0 else None)
        for cat in BODY_PLAN_CATEGORIES
    }
    frac_diff = (
        float((classified_w - cat_w["all_stem"]) / classified_w)
        if classified_w > 0
        else None
    )
    return {
        "category_counts_unique": cat_u,
        "category_counts_weighted": cat_w,
        "unclassified_by_status_unique": dict(sorted(uncl_u.items())),
        "unclassified_by_status_weighted": dict(sorted(uncl_w.items())),
        "classified_weighted": int(classified_w),
        "total_unique": int(total_u),
        "total_weighted": int(total_w),
        "fractions_weighted": fracs,
        "frac_differentiated_weighted": frac_diff,
    }


def compute_body_plan_interpreter_hamming(
    labeled_interpreters: Sequence[tuple[str, InterpreterGenome]],
) -> dict[str, float | int | None]:
    """Mean element-level 27-locus Hamming distances within-condition & between body plans."""
    n = len(labeled_interpreters)
    if n < 2:
        return {
            "n_agents": n,
            "within_condition": None,
            "within_same_body_plan": None,
            "between_body_plans": None,
            "between_all_stem_and_differentiated": None,
        }

    # Group by (category, loci_vector) for exact, fast pairwise calculation.
    grouped: Counter[tuple[str, tuple[int, ...]]] = Counter(
        (str(cat), interpreter_loci_vector(interp))
        for cat, interp in labeled_interpreters
    )
    items = list(grouped.items())

    all_num = 0
    all_den = 0
    same_num = 0
    same_den = 0
    diff_num = 0
    diff_den = 0
    stem_diff_num = 0
    stem_diff_den = 0

    for i, ((cat_i, vec_i), cnt_i) in enumerate(items):
        # Pairs within identical (cat_i, vec_i) have distance 0.
        if cnt_i >= 2:
            self_pairs = cnt_i * (cnt_i - 1) // 2
            all_den += self_pairs
            same_den += self_pairs
        for j in range(i + 1, len(items)):
            (cat_j, vec_j), cnt_j = items[j]
            pairs = cnt_i * cnt_j
            dist = sum(1 for x, y in zip(vec_i, vec_j) if x != y)
            weighted = dist * pairs
            all_num += weighted
            all_den += pairs
            if cat_i == cat_j:
                same_num += weighted
                same_den += pairs
            else:
                diff_num += weighted
                diff_den += pairs
            if (cat_i == "all_stem") != (cat_j == "all_stem"):
                stem_diff_num += weighted
                stem_diff_den += pairs

    return {
        "n_agents": n,
        "within_condition": float(all_num / all_den) if all_den > 0 else None,
        "within_same_body_plan": float(same_num / same_den) if same_den > 0 else None,
        "between_body_plans": float(diff_num / diff_den) if diff_den > 0 else None,
        "between_all_stem_and_differentiated": (
            float(stem_diff_num / stem_diff_den) if stem_diff_den > 0 else None
        ),
    }


def verify_maintenance_accounting(
    *,
    series: Mapping[str, Sequence[float]],
    final_snapshot: Mapping[str, object],
    use_capability_cost: bool,
    homogeneous_tissue: bool,
    axial_only: bool,
    cfg: CapabilityCostEvolutionConfig,
    tol: float = _MAINTENANCE_TOL,
) -> dict:
    """Verify per-interval and cumulative maintenance accounting against capability/uniform costs."""
    reasons: list[str] = []
    required_cols = (
        "profile0_cells",
        "profile1_cells",
        "profile2_cells",
        "maintenance_paid",
        "cumulative_cell_deaths",
    )
    for col in required_cols:
        if col not in series:
            reasons.append(f"missing_metrics_column:{col}")
    if reasons:
        return {
            "passed": False,
            "reasons": reasons,
            "intervals_checked": 0,
            "total_cell_intervals": 0,
            "computed_maintenance_due": 0.0,
            "snapshot_maintenance_due": None,
            "cumulative_due_error": None,
            "cumulative_maintenance_paid": 0.0,
            "mean_maintenance_paid_per_cell_interval": None,
            "mean_maintenance_due_per_cell_interval": None,
            "max_negative_gap": 0.0,
            "max_excess_shortfall": 0.0,
        }

    p0_col = series["profile0_cells"]
    p1_col = series["profile1_cells"]
    p2_col = series["profile2_cells"]
    paid_col = series["maintenance_paid"]
    cum_deaths_col = series["cumulative_cell_deaths"]
    n = len(paid_col)
    if n == 0 or not (
        len(p0_col) == len(p1_col) == len(p2_col) == len(cum_deaths_col) == n
    ):
        reasons.append("metrics_column_length_mismatch_or_empty")
        return {
            "passed": False,
            "reasons": reasons,
            "intervals_checked": 0,
            "total_cell_intervals": 0,
            "computed_maintenance_due": 0.0,
            "snapshot_maintenance_due": None,
            "cumulative_due_error": None,
            "cumulative_maintenance_paid": 0.0,
            "mean_maintenance_paid_per_cell_interval": None,
            "mean_maintenance_due_per_cell_interval": None,
            "max_negative_gap": 0.0,
            "max_excess_shortfall": 0.0,
        }

    if use_capability_cost:
        cap = cfg.capability_cost
        if homogeneous_tissue:
            c0 = cap.maintenance_for(
                BENDING_HOMOGENEOUS_PRESET,
                can_reproduce=True,
                axial_only=axial_only,
            )
            c1 = 0.0
            c2 = 0.0
            c_max = c0
        else:
            c0 = cap.maintenance_for(
                BENDING_TISSUE_PRESETS[0],
                can_reproduce=True,
                axial_only=axial_only,
            )
            c1 = cap.maintenance_for(
                BENDING_TISSUE_PRESETS[1],
                can_reproduce=False,
                axial_only=axial_only,
            )
            c2 = cap.maintenance_for(
                BENDING_TISSUE_PRESETS[2],
                can_reproduce=False,
                axial_only=axial_only,
            )
            c_max = max(c0, c1, c2)
    else:
        c0 = c1 = c2 = float(cfg.uniform_maintenance_cost)
        c_max = c0

    sum_due = 0.0
    sum_paid = 0.0
    total_cell_intervals = 0
    max_neg_gap = 0.0
    max_excess_shortfall = 0.0
    first_neg_interval: int | None = None
    first_excess_interval: int | None = None
    non_zero_nonstem_homo = False

    for t in range(n):
        if t == 0:
            prev_p0, prev_p1, prev_p2 = 1, 0, 0
            deaths_t = float(cum_deaths_col[0])
        else:
            prev_p0 = int(round(float(p0_col[t - 1])))
            prev_p1 = int(round(float(p1_col[t - 1])))
            prev_p2 = int(round(float(p2_col[t - 1])))
            deaths_t = float(cum_deaths_col[t]) - float(cum_deaths_col[t - 1])
        if homogeneous_tissue and (prev_p1 != 0 or prev_p2 != 0):
            non_zero_nonstem_homo = True

        due_t = c0 * prev_p0 + c1 * prev_p1 + c2 * prev_p2
        paid_t = float(paid_col[t])
        gap_t = due_t - paid_t
        if gap_t < -tol:
            neg = -gap_t
            if neg > max_neg_gap:
                max_neg_gap = neg
            if first_neg_interval is None:
                first_neg_interval = t
        max_allowed_shortfall = c_max * max(0.0, deaths_t)
        if gap_t > max_allowed_shortfall + tol:
            excess = gap_t - max_allowed_shortfall
            if excess > max_excess_shortfall:
                max_excess_shortfall = excess
            if first_excess_interval is None:
                first_excess_interval = t

        sum_due += due_t
        sum_paid += paid_t
        total_cell_intervals += prev_p0 + prev_p1 + prev_p2

    if non_zero_nonstem_homo:
        reasons.append("non_stem_cells_present_in_homogeneous_condition")
    if first_neg_interval is not None:
        reasons.append(
            f"maintenance_paid_exceeded_due (first_interval={first_neg_interval}, max_gap={max_neg_gap:.3e})"
        )
    if first_excess_interval is not None:
        reasons.append(
            f"maintenance_shortfall_exceeded_cmax_deaths (first_interval={first_excess_interval}, max_excess={max_excess_shortfall:.3e})"
        )

    cum_bal = final_snapshot.get("cumulative_balance")
    snap_due: float | None = None
    due_err: float | None = None
    if not isinstance(cum_bal, Mapping) or "maintenance_due" not in cum_bal:
        reasons.append("missing_snapshot_cumulative_maintenance_due")
    else:
        snap_due = float(cum_bal["maintenance_due"])
        if not math.isfinite(snap_due):
            reasons.append("non_finite_snapshot_maintenance_due")
        else:
            due_err = abs(sum_due - snap_due)
            if due_err > tol:
                reasons.append(
                    f"cumulative_maintenance_due_mismatch (computed={sum_due:.9f}, snapshot={snap_due:.9f}, err={due_err:.3e})"
                )
        if "maintenance_paid" in cum_bal:
            snap_paid = float(cum_bal["maintenance_paid"])
            if not math.isfinite(snap_paid) or abs(sum_paid - snap_paid) > tol:
                reasons.append(
                    f"cumulative_maintenance_paid_mismatch (computed={sum_paid:.9f}, snapshot={snap_paid:.9f})"
                )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "intervals_checked": int(n),
        "total_cell_intervals": int(total_cell_intervals),
        "computed_maintenance_due": float(sum_due),
        "snapshot_maintenance_due": snap_due,
        "cumulative_due_error": due_err,
        "cumulative_maintenance_paid": float(sum_paid),
        "mean_maintenance_paid_per_cell_interval": (
            float(sum_paid / total_cell_intervals)
            if total_cell_intervals > 0
            else None
        ),
        "mean_maintenance_due_per_cell_interval": (
            float(sum_due / total_cell_intervals)
            if total_cell_intervals > 0
            else None
        ),
        "max_negative_gap": float(max_neg_gap),
        "max_excess_shortfall": float(max_excess_shortfall),
    }


def _compute_tank_a_arm_raw(
    genome_dict: dict,
    interpreter_genome_dict: dict,
    *,
    homogeneous_tissue: bool,
    axial_only: bool,
    cfg: CapabilityCostEvolutionConfig,
) -> tuple[dict, dict, float]:
    """Single-source Tank A raw runner (RFT + isotropic) returning (rft, iso, max_arm_seconds)."""
    genome = CPPNGenome.from_dict(genome_dict)
    interp = InterpreterGenome.from_dict(interpreter_genome_dict)
    res_a = cfg.make_tank_a_resource_config()
    cost_a = cfg.make_tank_a_cost_config()
    death_a = cfg.make_tank_a_death_config()
    sep = cfg.make_assay_separation_config()

    t0 = time.monotonic()
    tank_a_rft = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        resource_config=res_a,
        initial_energy=cfg.assay_initial_energy,
        energy_max=cfg.assay_initial_energy,
        cost_config=cost_a,
        death_config=death_a,
        separation_config=sep,
        bond_energy_transfer_rate=0.0,
        deadline=t0 + cfg.assay_timeout_seconds,
    )
    t1 = time.monotonic()
    tank_a_iso = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=0.0,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        resource_config=res_a,
        initial_energy=cfg.assay_initial_energy,
        energy_max=cfg.assay_initial_energy,
        cost_config=cost_a,
        death_config=death_a,
        separation_config=sep,
        bond_energy_transfer_rate=0.0,
        deadline=t1 + cfg.assay_timeout_seconds,
    )
    t2 = time.monotonic()
    return tank_a_rft, tank_a_iso, float(max(t1 - t0, t2 - t1))


def _compute_tank_b_arm_raw(
    genome_dict: dict,
    interpreter_genome_dict: dict,
    *,
    homogeneous_tissue: bool,
    axial_only: bool,
    tank_b_cost: EnergyCostConfig,
    cfg: CapabilityCostEvolutionConfig,
) -> tuple[dict, float]:
    """Single-source Tank B raw runner (per-condition ecology-matched cost) returning (rft, seconds)."""
    genome = CPPNGenome.from_dict(genome_dict)
    interp = InterpreterGenome.from_dict(interpreter_genome_dict)
    res_b = cfg.make_tank_b_resource_config()
    death_b = cfg.make_tank_b_death_config()
    sep = cfg.make_assay_separation_config()

    t0 = time.monotonic()
    tank_b_rft = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        resource_config=res_b,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        cost_config=tank_b_cost,
        death_config=death_b,
        separation_config=sep,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        deadline=t0 + cfg.assay_timeout_seconds,
    )
    t1 = time.monotonic()
    return tank_b_rft, float(t1 - t0)


def _run_assay_chunk_worker(chunk_payload: dict, out_dir: Path) -> None:
    """Top-level worker entry for Windows Job Object-contained parallel Tank A & Tank B chunks."""
    cfg = CapabilityCostEvolutionConfig.from_dict(chunk_payload["config"])
    results: dict[str, dict] = {}
    timings: dict[str, float] = {}
    for item in chunk_payload["items"]:
        key_str = str(item["task_key"])
        kind = str(item["kind"])
        homo = bool(item["homogeneous_tissue"])
        axial = bool(item["axial_only"])
        if kind == "tank_a":
            rft, iso, arm_s = _compute_tank_a_arm_raw(
                item["genome"],
                item["interpreter_genome"],
                homogeneous_tissue=homo,
                axial_only=axial,
                cfg=cfg,
            )
            results[key_str] = {"tank_a_rft": rft, "tank_a_iso": iso}
            timings[key_str] = arm_s
        elif kind == "tank_b":
            tb_cost = _energy_cost_config_from_dict(item["tank_b_cost"])
            rft, arm_s = _compute_tank_b_arm_raw(
                item["genome"],
                item["interpreter_genome"],
                homogeneous_tissue=homo,
                axial_only=axial,
                tank_b_cost=tb_cost,
                cfg=cfg,
            )
            results[key_str] = {"tank_b_rft": rft}
            timings[key_str] = arm_s
        else:
            raise ValueError(f"unknown assay task kind: {kind!r}")
    ensure_dir(out_dir)
    _write_json(out_dir / "chunk_results.json", {"results": results, "timings": timings})


def _precompute_assay_arms_parallel(
    *,
    tank_a_items: Sequence[dict],
    tank_b_items: Sequence[dict],
    cfg: CapabilityCostEvolutionConfig,
    assay_workers: int,
    tank_a_cache: dict[tuple[str, str, bool, bool], tuple[dict, dict]],
    tank_b_cache: dict[tuple[str, str, bool, bool, str], dict],
) -> float:
    """Precompute all unique Tank A and Tank B arms across contained workers; return max arm seconds."""
    all_items = sorted(
        [*tank_a_items, *tank_b_items],
        key=lambda x: str(x["task_key"]),
    )
    if not all_items or assay_workers <= 1:
        return 0.0

    n_chunks = min(len(all_items), max(assay_workers, assay_workers * 6))
    chunks = [all_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()
    max_arm_s = 0.0

    with tempfile.TemporaryDirectory(prefix="slice2_assay_chunks_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        tasks: list[SuiteTrialTask] = []
        chunk_dirs: list[Path] = []
        for idx, chunk in enumerate(chunks):
            cdir = tmp_root / f"chunk_{idx:03d}"
            chunk_dirs.append(cdir)
            payload = {"config": cfg_dict, "items": chunk}
            per_chunk_timeout = max(
                60.0, len(chunk) * 2.0 * float(cfg.assay_timeout_seconds)
            )
            tasks.append(
                SuiteTrialTask(
                    label=f"assay_chunk_{idx:03d}({len(chunk)}_tasks)",
                    out_dir=cdir,
                    config=payload,
                    template_trial_timeout=per_chunk_timeout,
                )
            )
        worker_manifest: dict[str, object] = {
            "status": "running",
            "completed_trials": 0,
        }
        suite_timeout = max(
            600.0, len(all_items) * 2.0 * float(cfg.assay_timeout_seconds)
        )
        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.shared_lifecycle.capability_cost_evolution",
            worker_func="_run_assay_chunk_worker",
            manifest=worker_manifest,
            manifest_path=tmp_root / "assay_pool_manifest.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=suite_timeout,
            max_workers=int(assay_workers),
        )
        key_lookup_a = {
            str(item["task_key"]): (
                str(item["genome_hash"]),
                str(item["interpreter_hash"]),
                bool(item["homogeneous_tissue"]),
                bool(item["axial_only"]),
            )
            for item in tank_a_items
        }
        key_lookup_b = {
            str(item["task_key"]): (
                str(item["genome_hash"]),
                str(item["interpreter_hash"]),
                bool(item["homogeneous_tissue"]),
                bool(item["axial_only"]),
                str(item["cost_config_hash"]),
            )
            for item in tank_b_items
        }
        for cdir in chunk_dirs:
            chunk_doc = json.loads(
                (cdir / "chunk_results.json").read_text(encoding="utf-8")
            )
            res_map = chunk_doc["results"]
            time_map = chunk_doc["timings"]
            for key_str, elapsed_s in time_map.items():
                if float(elapsed_s) > max_arm_s:
                    max_arm_s = float(elapsed_s)
            for key_str, bundle in res_map.items():
                if key_str in key_lookup_a:
                    tank_a_cache[key_lookup_a[key_str]] = (
                        bundle["tank_a_rft"],
                        bundle["tank_a_iso"],
                    )
                elif key_str in key_lookup_b:
                    tank_b_cache[key_lookup_b[key_str]] = bundle["tank_b_rft"]
                else:
                    raise RuntimeError(f"unexpected worker task key: {key_str}")
    return float(max_arm_s)


def _augment_arm_profile_fields(eval_arm: dict, *, raw_rft: dict, raw_iso: dict | None = None) -> dict:
    pcounts = eval_arm["final_profile_counts"]
    eval_arm["dev_p0_cells"] = int(pcounts["0"])
    eval_arm["dev_p1_cells"] = int(pcounts["1"])
    eval_arm["dev_p2_cells"] = int(pcounts["2"])
    eval_arm["rft_failure_reason"] = raw_rft["failure_reason"]
    if raw_iso is not None:
        eval_arm["iso_failure_reason"] = raw_iso["failure_reason"]
        eval_arm["rft_reproduce_events"] = int(raw_rft["reproduce_events"])
        eval_arm["iso_reproduce_events"] = int(raw_iso["reproduce_events"])
    return eval_arm


def run_dual_tank_assay_for_pair(
    *,
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    cfg: CapabilityCostEvolutionConfig,
    homogeneous_tissue: bool,
    axial_only: bool,
    tank_b_cost: EnergyCostConfig,
    genome_hash: str | None = None,
    tank_a_cache: dict[tuple[str, str, bool, bool], tuple[dict, dict]] | None = None,
    tank_b_cache: dict[tuple[str, str, bool, bool, str], dict] | None = None,
    strict_cache_only: bool = False,
    arm_timings_out: list[float] | None = None,
) -> dict:
    """Run Tank A (unfed RFT + isotropic + reset) and Tank B (ecology-matched cost RFT + reset)."""
    g_dict = genome.to_dict()
    g_hash = (
        genome_hash
        if genome_hash is not None
        else hashlib.sha256(
            json.dumps(g_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    i_dict = interpreter_genome.to_dict()
    i_hash = interpreter_genome.canonical_hash()
    is_default = interpreter_genome == _DEFAULT_INTERP_15
    cost_hash = _canonical_cost_config_hash(tank_b_cost)

    def _get_tank_a(interp_hash: str, interp_dict: dict) -> tuple[dict, dict]:
        key = (g_hash, interp_hash, bool(homogeneous_tissue), bool(axial_only))
        if tank_a_cache is not None and key in tank_a_cache:
            return tank_a_cache[key]
        if strict_cache_only:
            raise RuntimeError(f"Tank A cache miss during parallel aggregation: {key}")
        rft, iso, arm_s = _compute_tank_a_arm_raw(
            g_dict,
            interp_dict,
            homogeneous_tissue=homogeneous_tissue,
            axial_only=axial_only,
            cfg=cfg,
        )
        if arm_timings_out is not None:
            arm_timings_out.append(arm_s)
        if tank_a_cache is not None:
            tank_a_cache[key] = (rft, iso)
        return rft, iso

    def _get_tank_b(interp_hash: str, interp_dict: dict) -> dict:
        key = (
            g_hash,
            interp_hash,
            bool(homogeneous_tissue),
            bool(axial_only),
            cost_hash,
        )
        if tank_b_cache is not None and key in tank_b_cache:
            return tank_b_cache[key]
        if strict_cache_only:
            raise RuntimeError(f"Tank B cache miss during parallel aggregation: {key}")
        rft, arm_s = _compute_tank_b_arm_raw(
            g_dict,
            interp_dict,
            homogeneous_tissue=homogeneous_tissue,
            axial_only=axial_only,
            tank_b_cost=tank_b_cost,
            cfg=cfg,
        )
        if arm_timings_out is not None:
            arm_timings_out.append(arm_s)
        if tank_b_cache is not None:
            tank_b_cache[key] = rft
        return rft

    default_interp_dict = _DEFAULT_INTERP_15.to_dict()
    def_a_rft, def_a_iso = _get_tank_a(_DEFAULT_INTERP_HASH, default_interp_dict)
    def_b_rft = _get_tank_b(_DEFAULT_INTERP_HASH, default_interp_dict)

    if is_default:
        ev_a_rft, ev_a_iso = def_a_rft, def_a_iso
        ev_b_rft = def_b_rft
    else:
        ev_a_rft, ev_a_iso = _get_tank_a(i_hash, i_dict)
        ev_b_rft = _get_tank_b(i_hash, i_dict)

    t_settle_a = max(
        int(ev_a_rft["last_topo_step"]),
        int(ev_a_iso["last_topo_step"]),
        int(def_a_rft["last_topo_step"]),
        int(def_a_iso["last_topo_step"]),
    )
    eval_ev_a = _augment_arm_profile_fields(
        _evaluate_tank_a_arm(ev_a_rft, ev_a_iso, t_settle_common=t_settle_a, cfg=cfg),  # type: ignore[arg-type]
        raw_rft=ev_a_rft,
        raw_iso=ev_a_iso,
    )
    eval_def_a = _augment_arm_profile_fields(
        _evaluate_tank_a_arm(def_a_rft, def_a_iso, t_settle_common=t_settle_a, cfg=cfg),  # type: ignore[arg-type]
        raw_rft=def_a_rft,
        raw_iso=def_a_iso,
    )
    status_a = _combine_pair_status(eval_ev_a["status"], eval_def_a["status"])
    obs_a = set(eval_ev_a["observed_profiles"]) | set(eval_def_a["observed_profiles"])
    expr_a, diff_a, exp_slots_a, unexp_slots_a = _classify_slot_expression(
        interpreter_genome,
        observed_profiles=obs_a,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    delta_rft_disp_a = (
        float(eval_ev_a["rft_disp"] - eval_def_a["rft_disp"])
        if (eval_ev_a["rft_disp"] is not None and eval_def_a["rft_disp"] is not None)
        else None
    )
    delta_bend_a = float(eval_ev_a["mean_abs_bend"] - eval_def_a["mean_abs_bend"])
    delta_bend_a_post = (
        float(eval_ev_a["mean_abs_bend_post"] - eval_def_a["mean_abs_bend_post"])
        if (
            eval_ev_a["mean_abs_bend_post"] is not None
            and eval_def_a["mean_abs_bend_post"] is not None
        )
        else None
    )
    delta_non_stem_a = int(
        eval_ev_a["dev_non_stem_cells"] - eval_def_a["dev_non_stem_cells"]
    )

    t_settle_b = max(
        int(ev_b_rft["last_topo_step"]),
        int(def_b_rft["last_topo_step"]),
    )
    eval_ev_b = _augment_arm_profile_fields(
        _evaluate_tank_b_arm(ev_b_rft, t_settle_common=t_settle_b, cfg=cfg),  # type: ignore[arg-type]
        raw_rft=ev_b_rft,
    )
    eval_def_b = _augment_arm_profile_fields(
        _evaluate_tank_b_arm(def_b_rft, t_settle_common=t_settle_b, cfg=cfg),  # type: ignore[arg-type]
        raw_rft=def_b_rft,
    )
    status_b = _combine_pair_status(eval_ev_b["status"], eval_def_b["status"])
    obs_b = set(eval_ev_b["observed_profiles"]) | set(eval_def_b["observed_profiles"])
    expr_b, diff_b, exp_slots_b, unexp_slots_b = _classify_slot_expression(
        interpreter_genome,
        observed_profiles=obs_b,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    delta_rft_disp_b = (
        float(eval_ev_b["rft_disp"] - eval_def_b["rft_disp"])
        if (eval_ev_b["rft_disp"] is not None and eval_def_b["rft_disp"] is not None)
        else None
    )
    delta_non_stem_b = int(
        eval_ev_b["dev_non_stem_cells"] - eval_def_b["dev_non_stem_cells"]
    )

    def _living_body_plan(arm: dict) -> str | None:
        if arm["status"] in ("ok", "unsettled_development") and int(arm["dev_cells"]) > 0:
            return classify_body_plan(arm["final_profile_counts"])
        return None

    return {
        "genome_hash": g_hash,
        "interpreter_hash": i_hash,
        "is_default_interpreter": bool(is_default),
        "homogeneous_tissue": bool(homogeneous_tissue),
        "axial_only": bool(axial_only),
        "tank_a": {
            "status": status_a,
            "expression_class": expr_a,
            "differing_slots": diff_a,
            "expressed_slots": exp_slots_a,
            "unexpressed_slots": unexp_slots_a,
            "evolved": eval_ev_a,
            "default": eval_def_a,
            "delta_rft_disp": delta_rft_disp_a,
            "delta_dev_cells": int(eval_ev_a["dev_cells"] - eval_def_a["dev_cells"]),
            "delta_peak_cells": int(eval_ev_a["peak_cells"] - eval_def_a["peak_cells"]),
            "delta_dev_hinges": int(eval_ev_a["dev_hinges"] - eval_def_a["dev_hinges"]),
            "delta_p1_cells": int(eval_ev_a["dev_p1_cells"] - eval_def_a["dev_p1_cells"]),
            "delta_p2_cells": int(eval_ev_a["dev_p2_cells"] - eval_def_a["dev_p2_cells"]),
            "delta_non_stem_cells": delta_non_stem_a,
            "delta_dev_non_stem_cells": delta_non_stem_a,
            "delta_mean_abs_bend": delta_bend_a,
            "delta_mean_abs_bend_post": delta_bend_a_post,
        },
        "tank_b": {
            "cost_config_hash": cost_hash,
            "status": status_b,
            "expression_class": expr_b,
            "differing_slots": diff_b,
            "expressed_slots": exp_slots_b,
            "unexpressed_slots": unexp_slots_b,
            "evolved_body_plan": _living_body_plan(eval_ev_b),
            "default_body_plan": _living_body_plan(eval_def_b),
            "evolved": eval_ev_b,
            "default": eval_def_b,
            "delta_rft_disp": delta_rft_disp_b,
            "delta_dev_cells": int(eval_ev_b["dev_cells"] - eval_def_b["dev_cells"]),
            "delta_peak_cells": int(eval_ev_b["peak_cells"] - eval_def_b["peak_cells"]),
            "delta_dev_hinges": int(eval_ev_b["dev_hinges"] - eval_def_b["dev_hinges"]),
            "delta_p1_cells": int(eval_ev_b["dev_p1_cells"] - eval_def_b["dev_p1_cells"]),
            "delta_p2_cells": int(eval_ev_b["dev_p2_cells"] - eval_def_b["dev_p2_cells"]),
            "delta_non_stem_cells": delta_non_stem_b,
            "delta_dev_non_stem_cells": delta_non_stem_b,
            "delta_mean_abs_bend": float(
                eval_ev_b["mean_abs_bend"] - eval_def_b["mean_abs_bend"]
            ),
        },
    }


def evaluate_suite_acceptance(
    *,
    expected_pairs: Sequence[tuple[str, int]],
    run_records: Sequence[dict],
    condition_assay_stats: Mapping[str, dict],
    evolution_steps: int,
    tank_b_interior_limit: float = 55.8,
) -> dict:
    """Strict Slice 2 acceptance gate honoring confirmed assay failure policy."""
    by_key = {(str(r["condition"]), int(r["seed"])): r for r in run_records}
    failures: list[dict] = []
    verified_keys: list[tuple[str, int]] = []

    for cname, seed in expected_pairs:
        rec = by_key.get((cname, int(seed)))
        run_reasons: list[str] = []
        if rec is None:
            run_reasons.append("missing_run_record")
        else:
            if rec.get("status") != "completed":
                run_reasons.append(
                    f"status={rec.get('status')!r} (failure_reason={rec.get('failure_reason')!r})"
                )
            if rec.get("completed_intervals") != int(evolution_steps):
                run_reasons.append(
                    f"completed_intervals={rec.get('completed_intervals')} != {int(evolution_steps)}"
                )
            if rec.get("replay_exact_match") is not True:
                run_reasons.append(
                    f"replay_exact_match={rec.get('replay_exact_match')!r}"
                )
            if int(rec.get("non_stem_agent_births", -1)) != 0:
                run_reasons.append(
                    f"non_stem_agent_births={rec.get('non_stem_agent_births')}"
                )
            res_err = rec.get("max_resource_conservation_error")
            cell_err = rec.get("max_cell_energy_conservation_error")
            if (
                res_err is None
                or not math.isfinite(float(res_err))
                or float(res_err) > _CONSERVATION_TOL
            ):
                run_reasons.append(f"max_resource_conservation_error={res_err!r}")
            if (
                cell_err is None
                or not math.isfinite(float(cell_err))
                or float(cell_err) > _CONSERVATION_TOL
            ):
                run_reasons.append(f"max_cell_energy_conservation_error={cell_err!r}")
            if not rec.get("final_genomes_valid", False):
                run_reasons.append(
                    str(rec.get("final_genomes_error") or "invalid_final_genomes")
                )
            if not rec.get("final_snapshot_valid", False):
                run_reasons.append(
                    str(rec.get("final_snapshot_error") or "invalid_final_snapshot")
                )
            if not rec.get("maintenance_accounting_passed", False):
                run_reasons.append(
                    str(
                        rec.get("maintenance_accounting_error")
                        or "maintenance_accounting_failed"
                    )
                )
            if cname == "capability_fixed_interpreter":
                if int(rec.get("interpreter_mutations_total", 0)) != 0:
                    run_reasons.append(
                        f"fixed_interpreter mutations={rec.get('interpreter_mutations_total')}"
                    )
            if cname == "capability_homogeneous":
                if (
                    int(rec.get("final_profile1_cells", 0)) != 0
                    or int(rec.get("final_profile2_cells", 0)) != 0
                    or int(rec.get("non_stem_cell_intervals", 0)) != 0
                ):
                    run_reasons.append(
                        "homogeneous condition observed non-stem cells"
                    )

        if run_reasons:
            failures.append(
                {"condition": cname, "seed": int(seed), "reasons": run_reasons}
            )
        else:
            verified_keys.append((cname, int(seed)))

    condition_assay_gates: dict[str, dict] = {}
    for cname, astat in condition_assay_stats.items():
        cond_reasons: list[str] = []
        surv = int(astat.get("surviving_agents", 0))
        eval_pairs = int(astat.get("evaluated_pairs", 0))
        max_res = astat.get("max_residual")
        ta_repro = int(astat.get("tank_a_unexpected_reproduce", 0))
        tb_repro = int(astat.get("tank_b_unexpected_reproduce", 0))
        ta_to = int(astat.get("tank_a_timeout_failures", 0))
        tb_to = int(astat.get("tank_b_timeout_failures", 0))
        tb_max_coord = float(astat.get("tank_b_max_abs_coord", 0.0))

        if ta_repro > 0 or tb_repro > 0:
            cond_reasons.append(
                f"unexpected_reproduce (tank_a={ta_repro}, tank_b={tb_repro})"
            )
        if ta_to > 0 or tb_to > 0:
            cond_reasons.append(
                f"assay_timeout_failures (tank_a={ta_to}, tank_b={tb_to})"
            )
        if not math.isfinite(tb_max_coord) or tb_max_coord >= float(tank_b_interior_limit):
            cond_reasons.append(
                f"tank_b_boundary_contact (max_abs_coord={tb_max_coord:.4f} >= {tank_b_interior_limit:.4f})"
            )

        if surv == 0:
            d_status = "no_survivors"
        elif eval_pairs == 0:
            d_status = "not_evaluated"
            cond_reasons.append(
                f"analytical_drift_status=not_evaluated (surviving_agents={surv}, evaluated_pairs=0)"
            )
        elif (
            max_res is None
            or not math.isfinite(float(max_res))
            or float(max_res) > _DRIFT_TOL
        ):
            d_status = "failed"
            cond_reasons.append(
                f"analytical_drift_residual={max_res!r} > {_DRIFT_TOL}"
            )
        else:
            d_status = "passed"

        if cond_reasons:
            failures.append(
                {"condition": cname, "seed": None, "reasons": cond_reasons}
            )
        condition_assay_gates[cname] = {
            "analytical_drift_status": d_status,
            "surviving_agents": surv,
            "evaluated_pairs": eval_pairs,
            "max_residual": None if max_res is None else float(max_res),
            "tank_a_unexpected_reproduce": ta_repro,
            "tank_b_unexpected_reproduce": tb_repro,
            "tank_a_timeout_failures": ta_to,
            "tank_b_timeout_failures": tb_to,
            "tank_b_max_abs_coord": float(tb_max_coord),
            "tank_a_non_timeout_failures_by_reason": dict(
                sorted(astat.get("tank_a_non_timeout_failures_by_reason", {}).items())
            ),
            "tank_b_non_timeout_failures_by_reason": dict(
                sorted(astat.get("tank_b_non_timeout_failures_by_reason", {}).items())
            ),
        }

    return {
        "passed": len(failures) == 0 and len(verified_keys) == len(expected_pairs),
        "expected_runs": len(expected_pairs),
        "verified_runs": len(verified_keys),
        "failed_runs": len(expected_pairs) - len(verified_keys),
        "verified_keys": [[c, s] for c, s in verified_keys],
        "condition_assay_gates": condition_assay_gates,
        "failures": failures,
    }


def evaluate_pilot_gate(
    *,
    run_records: Sequence[dict],
    acceptance: Mapping[str, object],
    analysis_elapsed_seconds: float,
    max_single_assay_arm_seconds: float,
    expected_steps: int,
) -> dict:
    """Evaluate all Stage-0 3-condition Pilot Gate criteria strictly."""
    reasons: list[str] = []
    if not acceptance.get("passed", False):
        reasons.append("suite acceptance gate failed")
    if len(run_records) != len(PILOT_CONDITION_NAMES):
        reasons.append(
            f"expected {len(PILOT_CONDITION_NAMES)} pilot runs, got {len(run_records)}"
        )

    sum_main = 0.0
    sum_replay = 0.0
    per_run_timing: dict[str, dict] = {}
    for rec in run_records:
        cname = str(rec.get("condition"))
        elapsed = rec.get("elapsed_seconds")
        replay_elapsed = rec.get("replay_elapsed_seconds")
        res_err = rec.get("max_resource_conservation_error")
        cell_err = rec.get("max_cell_energy_conservation_error")

        if rec.get("status") != "completed":
            reasons.append(f"{cname}: status={rec.get('status')!r}")
        if rec.get("completed_intervals") != int(expected_steps):
            reasons.append(
                f"{cname}: completed_intervals={rec.get('completed_intervals')} != {expected_steps}"
            )
        if rec.get("replay_exact_match") is not True:
            reasons.append(
                f"{cname}: replay_exact_match={rec.get('replay_exact_match')!r}"
            )
        if bool(rec.get("extinct", True)) or int(rec.get("final_active_agents", 0)) <= 0:
            reasons.append(f"{cname}: pilot went extinct")
        if int(rec.get("non_stem_agent_births", -1)) != 0:
            reasons.append(
                f"{cname}: non_stem_agent_births={rec.get('non_stem_agent_births')}"
            )
        if not rec.get("maintenance_accounting_passed", False):
            reasons.append(f"{cname}: maintenance_accounting_failed")
        if elapsed is None or float(elapsed) > 150.0:
            reasons.append(f"{cname}: elapsed_seconds={elapsed!r} > 150.0")
        else:
            sum_main += float(elapsed)
        if replay_elapsed is None or float(replay_elapsed) > 150.0:
            reasons.append(
                f"{cname}: replay_elapsed_seconds={replay_elapsed!r} > 150.0"
            )
        else:
            sum_replay += float(replay_elapsed)
        if (
            res_err is None
            or not math.isfinite(float(res_err))
            or float(res_err) > _PILOT_CONSERVATION_TOL
        ):
            reasons.append(
                f"{cname}: max_resource_conservation_error={res_err!r} > {_PILOT_CONSERVATION_TOL}"
            )
        if (
            cell_err is None
            or not math.isfinite(float(cell_err))
            or float(cell_err) > _PILOT_CONSERVATION_TOL
        ):
            reasons.append(
                f"{cname}: max_cell_energy_conservation_error={cell_err!r} > {_PILOT_CONSERVATION_TOL}"
            )

        agates = acceptance.get("condition_assay_gates", {})
        cgate = agates.get(cname, {}) if isinstance(agates, Mapping) else {}
        if cgate.get("analytical_drift_status") != "passed" or int(
            cgate.get("evaluated_pairs", 0)
        ) <= 0:
            reasons.append(
                f"{cname}: analytical_drift_status={cgate.get('analytical_drift_status')!r}, "
                f"evaluated_pairs={cgate.get('evaluated_pairs')!r}"
            )

        per_run_timing[cname] = {
            "elapsed_seconds": None if elapsed is None else float(elapsed),
            "replay_elapsed_seconds": (
                None if replay_elapsed is None else float(replay_elapsed)
            ),
            "max_resource_conservation_error": (
                None if res_err is None else float(res_err)
            ),
            "max_cell_energy_conservation_error": (
                None if cell_err is None else float(cell_err)
            ),
            "peak_cells": int(rec.get("max_cells_observed", 0)),
            "total_births": int(rec.get("agent_births", 0)),
            "final_active_agents": int(rec.get("final_active_agents", 0)),
            "disk_usage_bytes": rec.get("disk_usage_bytes", {}),
        }

    if float(max_single_assay_arm_seconds) > 15.0:
        reasons.append(
            f"max_single_assay_arm_seconds={max_single_assay_arm_seconds:.2f} > 15.0"
        )

    n_pilot = max(1, len(run_records))
    extrap_analysis_min = (float(analysis_elapsed_seconds) / n_pilot) * 24.0 / 60.0
    if extrap_analysis_min > 20.0:
        reasons.append(
            f"extrapolated_24_run_analysis_minutes={extrap_analysis_min:.2f} > 20.0"
        )
    extrap_total_min = (
        ((sum_main + sum_replay) / n_pilot) * 24.0 / 60.0 + extrap_analysis_min
    )
    if extrap_total_min > 120.0:
        reasons.append(
            f"extrapolated_24_run_total_minutes={extrap_total_min:.2f} > 120.0"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "per_run": per_run_timing,
        "analysis_elapsed_seconds": float(analysis_elapsed_seconds),
        "max_single_assay_arm_seconds": float(max_single_assay_arm_seconds),
        "extrapolated_24_run_analysis_minutes": float(extrap_analysis_min),
        "extrapolated_24_run_total_minutes": float(extrap_total_min),
    }


def _plot_comparison_figure(
    *,
    out_path: Path,
    cfg: CapabilityCostEvolutionConfig,
    n_actual_seeds: int,
    conditions_meta: Sequence[dict],
    condition_summaries: Mapping[str, dict],
    series_by_condition: Mapping[str, list[dict[str, list[float]]]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=150)
    fig.suptitle(
        f"Strategy D Ecology Track Slice 2: Capability-Derived Maintenance Cost "
        f"({cfg.evolution_steps} intervals, dt={cfg.dt}, n_seeds={int(n_actual_seeds)})",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Total cells & non-stem (P1 + P2) cells median / IQR over time
    ax1 = axes[0, 0]
    has_ts = False
    for cm in conditions_meta:
        cname = cm["name"]
        color = cm["color"]
        label = cm["label"]
        slist = series_by_condition.get(cname, [])
        if not slist:
            continue
        min_len = min(len(s["control_interval"]) for s in slist)
        if min_len == 0:
            continue
        has_ts = True
        x = np.asarray(slist[0]["control_interval"][:min_len], dtype=float)
        cells_mat = np.asarray([s["cells"][:min_len] for s in slist], dtype=float)
        ns_mat = np.asarray(
            [
                [
                    p1 + p2
                    for p1, p2 in zip(
                        s["profile1_cells"][:min_len],
                        s["profile2_cells"][:min_len],
                    )
                ]
                for s in slist
            ],
            dtype=float,
        )
        c25, c50, c75 = np.percentile(cells_mat, [25, 50, 75], axis=0)
        ns50 = np.median(ns_mat, axis=0)
        ax1.plot(x, c50, color=color, linewidth=1.6, label=f"{label} (total)")
        ax1.fill_between(x, c25, c75, color=color, alpha=0.14)
        ax1.plot(
            x,
            ns50,
            color=color,
            linewidth=1.1,
            linestyle="--",
            label=f"{label} (non-stem)",
        )
    if not has_ts:
        ax1.text(
            0.5, 0.5, "No verified runs", ha="center", va="center", transform=ax1.transAxes
        )
    ax1.set_title("1. Population & Non-Stem Cells Over Time (Median / IQR)")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Cells")
    ax1.grid(alpha=0.25)
    if has_ts:
        ax1.legend(fontsize=7.0, loc="best", ncol=2)

    cnames = [cm["name"] for cm in conditions_meta]
    short_labels = [cm["label"].replace(" ", "\n") for cm in conditions_meta]
    x_pos = np.arange(len(cnames), dtype=float)

    # Panel 2: In-situ 5-category body-plan fractions (pooled across verified runs) + realized maint
    ax2 = axes[0, 1]
    bp_colors = {
        "all_stem": "#7f7f7f",
        "stem_plus_muscle": "#d62728",
        "stem_plus_skeleton": "#1f77b4",
        "three_tissue": "#2ca02c",
        "stemless": "#bcbd22",
    }
    bp_labels = {
        "all_stem": "All stem (P0)",
        "stem_plus_muscle": "Stem + Muscle (P0+P1)",
        "stem_plus_skeleton": "Stem + Skeleton (P0+P2)",
        "three_tissue": "Three-tissue (P0+P1+P2)",
        "stemless": "Stemless (P1/P2 only)",
    }
    bottoms = np.zeros(len(cnames), dtype=float)
    for cat in BODY_PLAN_CATEGORIES:
        vals = []
        for c in cnames:
            c_counts = condition_summaries.get(c, {}).get(
                "insitu_body_plan_counts_total", {}
            )
            tot = sum(int(v) for v in c_counts.values())
            vals.append(float(c_counts.get(cat, 0) / tot) if tot > 0 else 0.0)
        vals_arr = np.asarray(vals, dtype=float)
        ax2.bar(
            x_pos,
            vals_arr,
            width=0.55,
            bottom=bottoms,
            color=bp_colors[cat],
            label=bp_labels[cat],
        )
        bottoms += vals_arr
    for idx, c in enumerate(cnames):
        m_paid = (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("mean_maintenance_paid_per_cell_interval", {})
            .get("median")
        )
        if m_paid is not None:
            ax2.text(
                idx,
                min(1.03, float(bottoms[idx]) + 0.03),
                f"maint={m_paid:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_ylim(0.0, 1.16)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=7.5)
    ax2.set_title("2. In-Situ Body-Plan Composition & Realized Maintenance")
    ax2.set_ylabel("Fraction of surviving agents")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.0, loc="lower right")

    # Panel 3: Tank B Ecology-Matched Re-Developed Morphology (P0, P1, P2 & total dev_cells)
    ax3 = axes[1, 0]
    w4 = 0.20
    tb_tot = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_b_mean_dev_cells", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    tb_p0 = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_b_mean_dev_p0_cells", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    tb_p1 = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_b_mean_dev_p1_cells", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    tb_p2 = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_b_mean_dev_p2_cells", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    ax3.bar(x_pos - 1.5 * w4, tb_tot, w4, label="Total dev_cells", color="#4c78a8")
    ax3.bar(x_pos - 0.5 * w4, tb_p0, w4, label="P0 (stem)", color="#7f7f7f")
    ax3.bar(x_pos + 0.5 * w4, tb_p1, w4, label="P1 (muscle)", color="#d62728")
    ax3.bar(x_pos + 1.5 * w4, tb_p2, w4, label="P2 (skeleton)", color="#17becf")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=7.5)
    ax3.set_title("3. Tank B Ecology-Matched Re-Development (Per-Seed Median)")
    ax3.set_ylabel("Weighted mean cell count")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=7.5, loc="best")

    # Panel 4: Rarefied Diversity, Wiring Divergence & Tank A RFT Propulsion
    ax4 = axes[1, 1]
    rg = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("rarefied_unique_genomes", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    ri = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("rarefied_unique_interpreters", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    hb = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("hamming_between_body_plans", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    ta_disp = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_a_mean_rft_disp", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    ax4.bar(
        x_pos - 1.5 * w4,
        rg,
        w4,
        label=f"Rarefied genomes (k={cfg.rarefaction_depth})",
        color="#4c78a8",
    )
    ax4.bar(
        x_pos - 0.5 * w4,
        ri,
        w4,
        label=f"Rarefied interps (k={cfg.rarefaction_depth})",
        color="#f58518",
    )
    ax4.bar(
        x_pos + 0.5 * w4,
        hb,
        w4,
        label="Between-body-plan Hamming",
        color="#54a24b",
    )
    ax4.bar(
        x_pos + 1.5 * w4,
        ta_disp,
        w4,
        label="Tank A RFT disp",
        color="#e377c2",
    )
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(short_labels, fontsize=7.5)
    ax4.set_title("4. Diversity, Interpreter Divergence & Tank A RFT Propulsion")
    ax4.set_ylabel("Per-seed median")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(fontsize=7.0, loc="best")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_readme(
    *,
    out_path: Path,
    cfg: CapabilityCostEvolutionConfig,
    actual_seeds: Sequence[int],
    summary: Mapping[str, object],
    conditions_meta: Sequence[dict],
) -> None:
    acc = summary["acceptance"]
    cap = cfg.capability_cost
    lines = [
        "# Strategy D Ecology Track — Slice 2: Capability-Derived Maintenance Cost",
        "",
        "## Experiment Contract & Honesty Notes",
        "",
        f"- **Budget:** `{cfg.evolution_steps}` control intervals x `{len(actual_seeds)}` seeds (`{list(actual_seeds)}`) x `{len(conditions_meta)}` conditions, `dt={cfg.dt}`, `repulsion_stiffness={cfg.repulsion_stiffness}`, `max_overlap={cfg.max_overlap}`, `max_cells={cfg.max_cells}`, `timeout_seconds={cfg.timeout_seconds}`.",
        f"- **Capability cost weights (designer-chosen uniform physical weights):** `base={cap.base_maintenance}`, `reproduce={cap.reproduce_maintenance}`, `bud={cap.bud_maintenance}`, `actuation_rate={cap.actuation_maintenance_rate}` (`max_strain + max_bend_angle` when `can_contract=True`) -> `P0=0.585`, `P1=0.250`, `P2=0.170`, `Homogeneous=0.605`.",
        f"- **Uniform control (`uniform_coevolution`):** `maintenance_cost={cfg.uniform_maintenance_cost}` (matches founder `P0`). Price-structure vs total-cost level remains partially confounded once non-stem cells differentiate (`P1, P2 <= 0.585`); realized per-cell per-interval maintenance paid is reported explicitly below.",
        f"- **Tank B contract:** Per-condition ecology-matched cost (`reproduce_min_energy={cfg.assay_reproduce_min_energy}`), uniform `{cfg.assay_tank_b_grid_size}x{cfg.assay_tank_b_grid_size}` fed arena (interior limit `< {cfg.tank_b_interior_limit():.1f}`), `max_age={cfg.assay_tank_b_max_age}`, `assay_steps={cfg.assay_steps}`.",
        f"- **Structural mutation ceiling:** `max_hidden={cfg.structural_mutation_config.max_hidden}`, `max_connections={cfg.structural_mutation_config.max_connections}`.",
        "",
        "## Acceptance Gate",
        "",
        f"- **Passed:** `{acc['passed']}` (`{acc['verified_runs']}/{acc['expected_runs']}` verified runs)",
    ]
    if acc["failures"]:
        lines.append("- **Failures:**")
        for f in acc["failures"]:
            lines.append(
                f"  - `{f['condition']}` seed `{f['seed']}`: {', '.join(f['reasons'])}"
            )

    if summary.get("pilot_gate") is not None:
        pg = summary["pilot_gate"]
        lines.extend(
            [
                "",
                "## Stage-0 3-Condition Pilot Gate",
                "",
                f"- **Passed:** `{pg['passed']}`",
                f"- **Reasons:** `{pg['reasons']}`",
                f"- **Analysis elapsed / max single arm:** `{pg['analysis_elapsed_seconds']:.2f}s` / `{pg['max_single_assay_arm_seconds']:.2f}s` (limit <= 15.0s)",
                f"- **Extrapolated 24-run analysis / total wall time:** `{pg['extrapolated_24_run_analysis_minutes']:.2f} min` (<= 20.0) / `{pg['extrapolated_24_run_total_minutes']:.2f} min` (<= 120.0)",
            ]
        )

    lines.extend(
        [
            "",
            "## Per-Condition Summary (Per-Seed Medians & IQRs)",
            "",
            f"| Condition | Verified (Surv.) | Realized maint/cell-int | Final non-stem frac | In-situ diff. frac | Tank B dev_cells (P0 / P1 / P2) | Tank B diff. frac | Tank A RFT disp | Rarefied genomes (k={cfg.rarefaction_depth}) | Between-plan Hamming | Tank A/B non-timeout PhysicsFailure |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        ag = acc["condition_assay_gates"].get(cname, {})
        ta_nf = ag.get("tank_a_non_timeout_failures_by_reason", {})
        tb_nf = ag.get("tank_b_non_timeout_failures_by_reason", {})
        lines.append(
            f"| `{cname}` | {cd['verified_runs']} ({cd['surviving_runs']}) "
            f"| {_fmt_med_iqr(ps['mean_maintenance_paid_per_cell_interval'], 3)} "
            f"| {_fmt_med_iqr(ps['final_non_stem_cell_fraction'], 3)} "
            f"| {_fmt_med_iqr(ps['insitu_frac_differentiated'], 3)} "
            f"| {_fmt_med_iqr(ps['tank_b_mean_dev_cells'], 2)} "
            f"({_fmt_med_iqr(ps['tank_b_mean_dev_p0_cells'], 2)} / "
            f"{_fmt_med_iqr(ps['tank_b_mean_dev_p1_cells'], 2)} / "
            f"{_fmt_med_iqr(ps['tank_b_mean_dev_p2_cells'], 2)}) "
            f"| {_fmt_med_iqr(ps['tank_b_frac_differentiated'], 3)} "
            f"| {_fmt_med_iqr(ps['tank_a_mean_rft_disp'], 3)} "
            f"| {_fmt_med_iqr(ps['rarefied_unique_genomes'], 2)} "
            f"| {_fmt_med_iqr(ps['hamming_between_body_plans'], 2)} "
            f"| A={ta_nf or '{}'}, B={tb_nf or '{}'} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_capability_cost_suite(
    *,
    suite_dir: Path,
    analysis_out_dir: Path | None = None,
    assay_workers: int = 1,
    assay_tank_b_grid_size_override: int | None = None,
) -> dict:
    """Strictly validate all manifest-expected runs and compute maintenance, body plans, assays, and plot."""
    workers_int = _require_pos_int(assay_workers, "assay_workers")
    grid_override = (
        None
        if assay_tank_b_grid_size_override is None
        else _require_pos_int(
            assay_tank_b_grid_size_override, "assay_tank_b_grid_size_override"
        )
    )
    analysis_start = time.monotonic()
    s_dir = Path(suite_dir)
    manifest_path = s_dir / "suite_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing suite_manifest.json in {s_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = CapabilityCostEvolutionConfig.from_dict(manifest["config"])
    if grid_override is not None:
        cfg = replace(cfg, assay_tank_b_grid_size=grid_override)
    conditions_meta = list(manifest["conditions"])
    cond_meta_by_name = {str(c["name"]): c for c in conditions_meta}
    expected_entries = list(manifest["expected_runs"])
    expected_pairs = [(str(e["condition"]), int(e["seed"])) for e in expected_entries]
    actual_seeds = sorted({int(e["seed"]) for e in expected_entries})

    target_dir = s_dir if analysis_out_dir is None else Path(analysis_out_dir)
    if analysis_out_dir is not None:
        if target_dir.exists() and any(target_dir.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty analysis output directory: {target_dir}"
            )
        ensure_dir(target_dir)

    loaded_records: list[dict] = []
    final_genomes_by_key: dict[tuple[str, int], list[dict]] = {}
    final_snapshots_by_key: dict[tuple[str, int], dict] = {}
    series_by_key: dict[tuple[str, int], dict[str, list[float]]] = {}
    maint_audits_by_key: dict[tuple[str, int], dict] = {}
    run_dirs_by_key: dict[tuple[str, int], Path] = {}

    for entry in expected_entries:
        cname = str(entry["condition"])
        seed = int(entry["seed"])
        cmeta = cond_meta_by_name[cname]
        run_dir = s_dir / str(entry["run_relpath"])
        run_dirs_by_key[(cname, seed)] = run_dir
        rr_path = run_dir / "run_record.json"
        if not rr_path.is_file():
            loaded_records.append(
                {
                    "condition": cname,
                    "seed": seed,
                    "status": "failed",
                    "failure_reason": "missing_run_record",
                    "completed_intervals": 0,
                    "replay_exact_match": None,
                    "non_stem_agent_births": -1,
                    "max_resource_conservation_error": None,
                    "max_cell_energy_conservation_error": None,
                    "final_genomes_valid": False,
                    "final_genomes_error": "missing_run_record",
                    "final_snapshot_valid": False,
                    "final_snapshot_error": "missing_run_record",
                    "maintenance_accounting_passed": False,
                    "maintenance_accounting_error": "missing_run_record",
                }
            )
            continue
        try:
            rec = json.loads(rr_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            loaded_records.append(
                {
                    "condition": cname,
                    "seed": seed,
                    "status": "failed",
                    "failure_reason": f"unreadable_run_record: {exc}",
                    "completed_intervals": 0,
                    "replay_exact_match": None,
                    "non_stem_agent_births": -1,
                    "max_resource_conservation_error": None,
                    "max_cell_energy_conservation_error": None,
                    "final_genomes_valid": False,
                    "final_genomes_error": "unreadable_run_record",
                    "final_snapshot_valid": False,
                    "final_snapshot_error": "unreadable_run_record",
                    "maintenance_accounting_passed": False,
                    "maintenance_accounting_error": "unreadable_run_record",
                }
            )
            continue

        rec = dict(rec)
        rec["condition"] = cname
        rec["seed"] = seed
        expected_active = (
            int(rec["final_active_agents"])
            if "final_active_agents" in rec and rec["final_active_agents"] is not None
            else None
        )
        fg_ok, fg_err, fg_rows = _load_and_validate_final_genomes(
            run_dir, expected_active_agents=expected_active
        )
        metrics_path = run_dir / "metrics.csv"
        if fg_ok and not metrics_path.is_file():
            fg_ok = False
            fg_err = "missing_metrics_csv"

        snap_path = run_dir / "final_snapshot.json"
        snap_ok = False
        snap_err: str | None = None
        snap_doc: dict | None = None
        if not snap_path.is_file():
            snap_err = "missing_final_snapshot"
        else:
            try:
                snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
                if not isinstance(snap_doc, dict) or not isinstance(
                    snap_doc.get("agents"), list
                ):
                    snap_err = "invalid_final_snapshot_format"
                elif expected_active is not None and len(snap_doc["agents"]) != expected_active:
                    snap_err = (
                        f"final_snapshot_agent_count_mismatch "
                        f"({len(snap_doc['agents'])} != {expected_active})"
                    )
                else:
                    snap_ok = True
            except (OSError, ValueError) as exc:
                snap_err = f"unreadable_final_snapshot: {exc}"

        rec["final_genomes_valid"] = fg_ok
        rec["final_genomes_error"] = fg_err
        rec["final_snapshot_valid"] = snap_ok
        rec["final_snapshot_error"] = snap_err

        if fg_ok and snap_ok and snap_doc is not None:
            series = _read_metrics_csv(metrics_path)
            maint_audit = verify_maintenance_accounting(
                series=series,
                final_snapshot=snap_doc,
                use_capability_cost=bool(cmeta["use_capability_cost"]),
                homogeneous_tissue=bool(cmeta["homogeneous_tissue"]),
                axial_only=bool(cmeta["axial_only"]),
                cfg=cfg,
            )
            rec["maintenance_accounting_passed"] = bool(maint_audit["passed"])
            rec["maintenance_accounting_error"] = (
                None if maint_audit["passed"] else "; ".join(maint_audit["reasons"])
            )
            final_genomes_by_key[(cname, seed)] = fg_rows
            final_snapshots_by_key[(cname, seed)] = snap_doc
            series_by_key[(cname, seed)] = series
            maint_audits_by_key[(cname, seed)] = maint_audit
        else:
            rec["maintenance_accounting_passed"] = False
            rec["maintenance_accounting_error"] = fg_err or snap_err or "missing_artifacts"

        loaded_records.append(rec)

    pre_acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats={},
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )
    verified_key_set = {(c, int(s)) for c, s in pre_acceptance["verified_keys"]}

    tank_a_cache: dict[tuple[str, str, bool, bool], tuple[dict, dict]] = {}
    tank_b_cache: dict[tuple[str, str, bool, bool, str], dict] = {}
    arm_timings: list[float] = []
    max_single_assay_arm_seconds = 0.0

    # Precompute all unique Tank A and Tank B arms in parallel when assay_workers > 1.
    if workers_int > 1 and verified_key_set:
        default_interp_dict = _DEFAULT_INTERP_15.to_dict()
        unique_tank_a: dict[tuple[str, str, bool, bool], dict] = {}
        unique_tank_b: dict[tuple[str, str, bool, bool, str], dict] = {}
        for cname, seed in expected_pairs:
            if (cname, seed) not in verified_key_set:
                continue
            cmeta = cond_meta_by_name[cname]
            homo = bool(cmeta["homogeneous_tissue"])
            axial = bool(cmeta["axial_only"])
            tb_cost = cfg.make_tank_b_cost_config(
                use_capability_cost=bool(cmeta["use_capability_cost"])
            )
            tb_cost_dict = asdict(tb_cost)
            tb_cost_hash = _canonical_cost_config_hash(tb_cost)
            for row in final_genomes_by_key[(cname, seed)]:
                g_hash = str(row["genome_hash"])
                g_dict = row["genome"]
                i_dict = row["interpreter_genome"]
                i_hash = InterpreterGenome.from_dict(i_dict).canonical_hash()
                for ih, idict in (
                    (_DEFAULT_INTERP_HASH, default_interp_dict),
                    (i_hash, i_dict),
                ):
                    ka = (g_hash, ih, homo, axial)
                    if ka not in unique_tank_a:
                        unique_tank_a[ka] = {
                            "kind": "tank_a",
                            "task_key": f"A:{g_hash}:{ih}:{int(homo)}:{int(axial)}",
                            "genome_hash": g_hash,
                            "interpreter_hash": ih,
                            "homogeneous_tissue": homo,
                            "axial_only": axial,
                            "genome": g_dict,
                            "interpreter_genome": idict,
                        }
                    kb = (g_hash, ih, homo, axial, tb_cost_hash)
                    if kb not in unique_tank_b:
                        unique_tank_b[kb] = {
                            "kind": "tank_b",
                            "task_key": (
                                f"B:{g_hash}:{ih}:{int(homo)}:{int(axial)}:{tb_cost_hash}"
                            ),
                            "genome_hash": g_hash,
                            "interpreter_hash": ih,
                            "homogeneous_tissue": homo,
                            "axial_only": axial,
                            "cost_config_hash": tb_cost_hash,
                            "tank_b_cost": tb_cost_dict,
                            "genome": g_dict,
                            "interpreter_genome": idict,
                        }
        print(
            f"Precomputing {len(unique_tank_a)} unique Tank A arms + "
            f"{len(unique_tank_b)} unique Tank B arms across {workers_int} contained workers...",
            flush=True,
        )
        max_single_assay_arm_seconds = _precompute_assay_arms_parallel(
            tank_a_items=list(unique_tank_a.values()),
            tank_b_items=list(unique_tank_b.values()),
            cfg=cfg,
            assay_workers=workers_int,
            tank_a_cache=tank_a_cache,
            tank_b_cache=tank_b_cache,
        )

    per_run_analysis: dict[str, dict] = {}
    all_assays_payload: dict[str, dict] = {}
    condition_assay_stats: dict[str, dict] = {
        cm["name"]: {
            "surviving_agents": 0,
            "evaluated_pairs": 0,
            "max_residual": None,
            "tank_a_unexpected_reproduce": 0,
            "tank_b_unexpected_reproduce": 0,
            "tank_a_timeout_failures": 0,
            "tank_b_timeout_failures": 0,
            "tank_b_max_abs_coord": 0.0,
            "tank_a_non_timeout_failures_by_reason": {},
            "tank_b_non_timeout_failures_by_reason": {},
        }
        for cm in conditions_meta
    }
    series_by_condition: dict[str, list[dict[str, list[float]]]] = {
        cm["name"]: [] for cm in conditions_meta
    }
    records_by_key = {(r["condition"], int(r["seed"])): r for r in loaded_records}

    for cname, seed in expected_pairs:
        if (cname, seed) not in verified_key_set:
            continue
        cmeta = cond_meta_by_name[cname]
        homo = bool(cmeta["homogeneous_tissue"])
        axial = bool(cmeta["axial_only"])
        use_cap = bool(cmeta["use_capability_cost"])
        tb_cost = cfg.make_tank_b_cost_config(use_capability_cost=use_cap)

        rec = records_by_key[(cname, seed)]
        fg_rows = final_genomes_by_key[(cname, seed)]
        snap_doc = final_snapshots_by_key[(cname, seed)]
        series = series_by_key[(cname, seed)]
        maint_audit = maint_audits_by_key[(cname, seed)]
        series_by_condition[cname].append(series)

        # In-situ body-plan classification (exact sum == active agents)
        insitu_bp_counts, insitu_plan_by_agent = classify_insitu_agents_from_snapshot(
            snap_doc
        )

        # Max-cells cap-hit rate from metrics.csv
        cells_series = series.get("cells", [])
        cap_hits = sum(1 for v in cells_series if v >= float(cfg.max_cells))
        cap_hit_rate = float(cap_hits / len(cells_series)) if cells_series else 0.0

        max_conn_cap = int(cfg.structural_mutation_config.max_connections)
        max_hid_cap = int(cfg.structural_mutation_config.max_hidden)
        n_surv = len(fg_rows)
        conn_cap_count = 0
        hid_cap_count = 0
        genome_hashes: list[str] = []
        interp_hashes: list[str] = []
        pair_labels: list[str] = []
        labeled_interps: list[tuple[str, InterpreterGenome]] = []

        grouped: dict[tuple[str, str], dict] = {}
        for row in fg_rows:
            g_dict = row["genome"]
            i_dict = row["interpreter_genome"]
            if len(g_dict.get("connections", [])) >= max_conn_cap:
                conn_cap_count += 1
            if (len(g_dict.get("nodes", [])) - int(g_dict["output_size"])) >= max_hid_cap:
                hid_cap_count += 1
            interp = InterpreterGenome.from_dict(i_dict)
            g_hash = str(row["genome_hash"])
            i_hash = interp.canonical_hash()
            aid = str(row["id"])
            genome_hashes.append(g_hash)
            interp_hashes.append(i_hash)
            pair_labels.append(f"{g_hash}:{i_hash}")
            labeled_interps.append((insitu_plan_by_agent[aid], interp))

            pkey = (g_hash, i_hash)
            if pkey not in grouped:
                grouped[pkey] = {
                    "genome_hash": g_hash,
                    "interpreter_hash": i_hash,
                    "genome_dict": g_dict,
                    "interpreter_dict": i_dict,
                    "weight_total": 0,
                }
            grouped[pkey]["weight_total"] += 1

        hamming = compute_body_plan_interpreter_hamming(labeled_interps)
        rare_g = exact_rarefied_unique_count(genome_hashes, depth=cfg.rarefaction_depth)
        rare_i = exact_rarefied_unique_count(interp_hashes, depth=cfg.rarefaction_depth)
        rare_p = exact_rarefied_unique_count(pair_labels, depth=cfg.rarefaction_depth)

        pair_assay_entries: list[dict] = []
        run_ta_nf: dict[str, int] = {}
        run_tb_nf: dict[str, int] = {}

        for pkey in sorted(grouped.keys()):
            g_item = grouped[pkey]
            genome_obj = CPPNGenome.from_dict(g_item["genome_dict"])
            interp_obj = InterpreterGenome.from_dict(g_item["interpreter_dict"])
            assay = run_dual_tank_assay_for_pair(
                genome=genome_obj,
                interpreter_genome=interp_obj,
                cfg=cfg,
                homogeneous_tissue=homo,
                axial_only=axial,
                tank_b_cost=tb_cost,
                genome_hash=g_item["genome_hash"],
                tank_a_cache=tank_a_cache,
                tank_b_cache=tank_b_cache,
                strict_cache_only=(workers_int > 1),
                arm_timings_out=arm_timings,
            )
            if homo:
                audit_full = audit_operable_sensing_and_wiring(
                    g_item["genome_dict"],
                    g_item["interpreter_dict"],
                    observed_profiles={0},
                )
                audit_tb_obs = audit_full
            else:
                audit_full = audit_operable_sensing_and_wiring(
                    g_item["genome_dict"], g_item["interpreter_dict"]
                )
                obs_tb = assay["tank_b"]["evolved"]["observed_profiles"]
                audit_tb_obs = audit_operable_sensing_and_wiring(
                    g_item["genome_dict"],
                    g_item["interpreter_dict"],
                    observed_profiles=obs_tb,
                )
            pair_entry = {
                "genome_hash": g_item["genome_hash"],
                "interpreter_hash": g_item["interpreter_hash"],
                "weight_total": int(g_item["weight_total"]),
                "is_default_interpreter": bool(assay["is_default_interpreter"]),
                "audit_full": audit_full,
                "audit_tank_b_observed": audit_tb_obs,
                "tank_a": assay["tank_a"],
                "tank_b": assay["tank_b"],
            }
            pair_assay_entries.append(pair_entry)

        # Accumulate condition-level assay gate stats (including both evolved and default arms).
        astat = condition_assay_stats[cname]
        astat["surviving_agents"] += n_surv
        for pe in pair_assay_entries:
            is_def = bool(pe["is_default_interpreter"])
            ta_arms = (
                [pe["tank_a"]["evolved"]]
                if is_def
                else [pe["tank_a"]["evolved"], pe["tank_a"]["default"]]
            )
            tb_arms = (
                [pe["tank_b"]["evolved"]]
                if is_def
                else [pe["tank_b"]["evolved"], pe["tank_b"]["default"]]
            )
            for arm in ta_arms:
                astat["tank_a_unexpected_reproduce"] += int(arm["reproduce_events"])
                rft_fr = arm.get("rft_failure_reason")
                iso_fr = arm.get("iso_failure_reason")
                for sub_fr in (rft_fr, iso_fr):
                    if sub_fr == "timeout":
                        astat["tank_a_timeout_failures"] += 1
                    elif sub_fr is not None and arm["status"] == "failed":
                        reason_s = str(sub_fr)
                        run_ta_nf[reason_s] = run_ta_nf.get(reason_s, 0) + 1
                        astat["tank_a_non_timeout_failures_by_reason"][reason_s] = (
                            astat["tank_a_non_timeout_failures_by_reason"].get(
                                reason_s, 0
                            )
                            + 1
                        )
            for arm in tb_arms:
                astat["tank_b_unexpected_reproduce"] += int(arm["reproduce_events"])
                coord = float(arm["max_abs_coord"])
                if coord > float(astat["tank_b_max_abs_coord"]):
                    astat["tank_b_max_abs_coord"] = coord
                if arm["status"] == "failed":
                    fr = str(arm.get("failure_reason") or "unknown")
                    if fr == "timeout":
                        astat["tank_b_timeout_failures"] += 1
                    else:
                        run_tb_nf[fr] = run_tb_nf.get(fr, 0) + 1
                        astat["tank_b_non_timeout_failures_by_reason"][fr] = (
                            astat["tank_b_non_timeout_failures_by_reason"].get(fr, 0)
                            + 1
                        )

            if pe["tank_a"]["status"] == "ok":
                res_ev = pe["tank_a"]["evolved"]["iso_analytical_residual"]
                res_def = pe["tank_a"]["default"]["iso_analytical_residual"]
                if res_ev is not None and res_def is not None:
                    astat["evaluated_pairs"] += 1
                    pair_max = max(float(res_ev), float(res_def))
                    if (
                        astat["max_residual"] is None
                        or pair_max > astat["max_residual"]
                    ):
                        astat["max_residual"] = pair_max

        def _weighted_audit_frac(audit_key: str, field_name: str) -> float | None:
            return _weighted_mean(
                [
                    (1.0 if pe[audit_key][field_name] else 0.0, int(pe["weight_total"]))
                    for pe in pair_assay_entries
                ]
            )

        tank_a_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_a", weight_field="weight_total"
        )
        tank_b_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_b", weight_field="weight_total"
        )
        tank_b_bp = summarize_tank_b_body_plans(pair_assay_entries)

        # Profile-specific Tank B means and paired reset deltas over alive completed / ok subsets
        tb_alive = [
            pe
            for pe in pair_assay_entries
            if pe["tank_b"]["status"] in ("ok", "unsettled_development")
        ]
        ta_alive = [
            pe
            for pe in pair_assay_entries
            if pe["tank_a"]["status"] in ("ok", "unsettled_development")
        ]

        tb_mean_p0 = _weighted_mean(
            [(pe["tank_b"]["evolved"]["dev_p0_cells"], int(pe["weight_total"])) for pe in tb_alive]
        )
        tb_mean_p1 = _weighted_mean(
            [(pe["tank_b"]["evolved"]["dev_p1_cells"], int(pe["weight_total"])) for pe in tb_alive]
        )
        tb_mean_p2 = _weighted_mean(
            [(pe["tank_b"]["evolved"]["dev_p2_cells"], int(pe["weight_total"])) for pe in tb_alive]
        )
        tb_delta_p1 = _weighted_mean(
            [(pe["tank_b"]["delta_p1_cells"], int(pe["weight_total"])) for pe in tb_alive]
        )
        tb_delta_p2 = _weighted_mean(
            [(pe["tank_b"]["delta_p2_cells"], int(pe["weight_total"])) for pe in tb_alive]
        )
        ta_delta_p1 = _weighted_mean(
            [(pe["tank_a"]["delta_p1_cells"], int(pe["weight_total"])) for pe in ta_alive]
        )
        ta_delta_p2 = _weighted_mean(
            [(pe["tank_a"]["delta_p2_cells"], int(pe["weight_total"])) for pe in ta_alive]
        )

        run_assay_doc = {
            "condition": cname,
            "seed": seed,
            "surviving_agents": n_surv,
            "unique_pairs": len(pair_assay_entries),
            "insitu_body_plans": insitu_bp_counts,
            "tank_a": {
                "all": tank_a_all,
                "non_timeout_failures_by_reason": dict(sorted(run_ta_nf.items())),
            },
            "tank_b": {
                "all": tank_b_all,
                "body_plans": tank_b_bp,
                "non_timeout_failures_by_reason": dict(sorted(run_tb_nf.items())),
            },
            "pairs": pair_assay_entries,
        }
        assay_target = (
            run_dirs_by_key[(cname, seed)] / "developmental_assay.json"
            if analysis_out_dir is None
            else target_dir / "assays" / cname / f"seed_{seed}.json"
        )
        ensure_dir(assay_target.parent)
        _write_json(assay_target, run_assay_doc)

        run_key_str = f"{cname}/seed_{seed}"
        all_assays_payload[run_key_str] = run_assay_doc

        final_cells = int(rec["final_cells"])
        final_p0 = int(rec.get("final_profile0_cells", 0))
        final_p1 = int(rec.get("final_profile1_cells", 0))
        final_p2 = int(rec.get("final_profile2_cells", 0))
        final_non_stem = final_p1 + final_p2

        insitu_fracs = {
            cat: (float(insitu_bp_counts[cat] / n_surv) if n_surv > 0 else None)
            for cat in BODY_PLAN_CATEGORIES
        }
        insitu_frac_diff = (
            float((n_surv - insitu_bp_counts["all_stem"]) / n_surv)
            if n_surv > 0
            else None
        )

        per_run_analysis[run_key_str] = {
            "condition": cname,
            "seed": seed,
            "completed_intervals": int(rec["completed_intervals"]),
            "extinct": bool(rec["extinct"]),
            "agent_births": int(rec["agent_births"]),
            "buds": int(rec["buds"]),
            "cell_deaths": int(rec["cell_deaths"]),
            "max_generation": int(rec["max_generation"]),
            "max_cells_observed": int(rec["max_cells_observed"]),
            "max_cells_cap_hit_intervals": int(cap_hits),
            "max_cells_cap_hit_rate": float(cap_hit_rate),
            "final_cells": final_cells,
            "final_active_agents": int(rec["final_active_agents"]),
            "final_profile0_cells": final_p0,
            "final_profile1_cells": final_p1,
            "final_profile2_cells": final_p2,
            "final_non_stem_cells": int(final_non_stem),
            "final_non_stem_cell_fraction": (
                float(final_non_stem / final_cells) if final_cells > 0 else None
            ),
            "hinge_intervals": int(rec.get("hinge_intervals", 0)),
            "multicellular3_intervals": int(rec.get("multicellular3_intervals", 0)),
            "non_stem_cell_intervals": int(rec.get("non_stem_cell_intervals", 0)),
            "cumulative_intake": float(rec["cumulative_intake"]),
            "cumulative_maintenance_paid": float(rec["cumulative_maintenance_paid"]),
            "cumulative_maintenance_due": float(
                maint_audit["computed_maintenance_due"]
            ),
            "mean_maintenance_paid_per_cell_interval": maint_audit[
                "mean_maintenance_paid_per_cell_interval"
            ],
            "mean_maintenance_due_per_cell_interval": maint_audit[
                "mean_maintenance_due_per_cell_interval"
            ],
            "cumulative_bond_energy_transferred": float(
                rec["cumulative_bond_energy_transferred"]
            ),
            "structural_mutations_total": int(rec["structural_mutations_total"]),
            "structural_attempts_blocked": int(rec["structural_attempts_blocked"]),
            "final_mean_connections": float(rec["final_mean_connections"]),
            "final_mean_hidden_nodes": float(rec["final_mean_hidden_nodes"]),
            "final_max_connections_cap_fraction": (
                float(conn_cap_count / n_surv) if n_surv > 0 else 0.0
            ),
            "final_max_hidden_cap_fraction": (
                float(hid_cap_count / n_surv) if n_surv > 0 else 0.0
            ),
            "interpreter_mutations_total": int(
                rec.get("interpreter_mutations_total", 0)
            ),
            "unique_genome_hashes_final": int(rec["unique_genome_hashes_final"]),
            "unique_interpreter_hashes_final": int(
                rec.get("unique_interpreter_hashes_final", len(set(interp_hashes)))
            ),
            "rarefied_unique_genomes": rare_g,
            "rarefied_unique_interpreters": rare_i,
            "rarefied_unique_pairs": rare_p,
            "hamming_within_condition": hamming["within_condition"],
            "hamming_within_same_body_plan": hamming["within_same_body_plan"],
            "hamming_between_body_plans": hamming["between_body_plans"],
            "hamming_between_all_stem_and_differentiated": hamming[
                "between_all_stem_and_differentiated"
            ],
            "insitu_body_plan_counts": insitu_bp_counts,
            "insitu_frac_all_stem": insitu_fracs["all_stem"],
            "insitu_frac_stem_plus_muscle": insitu_fracs["stem_plus_muscle"],
            "insitu_frac_stem_plus_skeleton": insitu_fracs["stem_plus_skeleton"],
            "insitu_frac_three_tissue": insitu_fracs["three_tissue"],
            "insitu_frac_stemless": insitu_fracs["stemless"],
            "insitu_frac_differentiated": insitu_frac_diff,
            "frac_direct_env_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_env_sensing_reach"
            ),
            "frac_mediated_env_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_env_sensing_reach"
            ),
            "frac_direct_energy_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_energy_sensing_reach"
            ),
            "frac_mediated_energy_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_energy_sensing_reach"
            ),
            "frac_direct_env_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "direct_env_sensing_reach"
            ),
            "frac_mediated_env_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "state_mediated_env_sensing_reach"
            ),
            "frac_direct_energy_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "direct_energy_sensing_reach"
            ),
            "frac_mediated_energy_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "state_mediated_energy_sensing_reach"
            ),
            "frac_operable_bend_active_full": _weighted_audit_frac(
                "audit_full", "operable_bend_active"
            ),
            "frac_operable_bend_dynamic_full": _weighted_audit_frac(
                "audit_full", "operable_bend_dynamic"
            ),
            "frac_operable_logits_active_full": _weighted_audit_frac(
                "audit_full", "operable_logits_active"
            ),
            "frac_operable_bend_dynamic_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "operable_bend_dynamic"
            ),
            "tank_a_status_counts_unique": tank_a_all["status_counts_unique"],
            "tank_a_non_timeout_failures_by_reason": dict(sorted(run_ta_nf.items())),
            "tank_a_mean_rft_disp": tank_a_all["ok_summary"]["mean_rft_disp"],
            "tank_a_max_rft_disp": tank_a_all["ok_summary"]["max_rft_disp"],
            "tank_a_mean_delta_rft_disp": tank_a_all["ok_summary"][
                "mean_delta_rft_disp"
            ],
            "tank_a_mean_dev_cells": tank_a_all["completed_alive_summary"][
                "mean_dev_cells"
            ],
            "tank_a_mean_delta_dev_cells": tank_a_all["completed_alive_summary"][
                "mean_delta_dev_cells"
            ],
            "tank_a_mean_delta_p1_cells": ta_delta_p1,
            "tank_a_mean_delta_p2_cells": ta_delta_p2,
            "tank_a_mean_delta_non_stem_cells": tank_a_all["completed_alive_summary"][
                "mean_delta_dev_non_stem_cells"
            ],
            "tank_a_hit_bud_energy_limit_rate": tank_a_all["completed_alive_summary"][
                "hit_bud_energy_limit_rate"
            ],
            "tank_b_status_counts_unique": tank_b_all["status_counts_unique"],
            "tank_b_non_timeout_failures_by_reason": dict(sorted(run_tb_nf.items())),
            "tank_b_body_plan_counts_unique": tank_b_bp["category_counts_unique"],
            "tank_b_body_plan_counts_weighted": tank_b_bp["category_counts_weighted"],
            "tank_b_unclassified_by_status_unique": tank_b_bp[
                "unclassified_by_status_unique"
            ],
            "tank_b_unclassified_by_status_weighted": tank_b_bp[
                "unclassified_by_status_weighted"
            ],
            "tank_b_frac_all_stem": tank_b_bp["fractions_weighted"]["all_stem"],
            "tank_b_frac_stem_plus_muscle": tank_b_bp["fractions_weighted"][
                "stem_plus_muscle"
            ],
            "tank_b_frac_stem_plus_skeleton": tank_b_bp["fractions_weighted"][
                "stem_plus_skeleton"
            ],
            "tank_b_frac_three_tissue": tank_b_bp["fractions_weighted"]["three_tissue"],
            "tank_b_frac_stemless": tank_b_bp["fractions_weighted"]["stemless"],
            "tank_b_frac_differentiated": tank_b_bp["frac_differentiated_weighted"],
            "tank_b_mean_dev_cells": tank_b_all["completed_alive_summary"][
                "mean_dev_cells"
            ],
            "tank_b_mean_peak_cells": tank_b_all["completed_alive_summary"][
                "mean_peak_cells"
            ],
            "tank_b_mean_dev_hinges": tank_b_all["completed_alive_summary"][
                "mean_dev_hinges"
            ],
            "tank_b_mean_dev_p0_cells": tb_mean_p0,
            "tank_b_mean_dev_p1_cells": tb_mean_p1,
            "tank_b_mean_dev_p2_cells": tb_mean_p2,
            "tank_b_mean_dev_non_stem_cells": tank_b_all["completed_alive_summary"][
                "mean_dev_non_stem_cells"
            ],
            "tank_b_frac_with_non_stem": tank_b_all["completed_alive_summary"][
                "frac_with_non_stem"
            ],
            "tank_b_mean_abs_bend": tank_b_all["completed_alive_summary"][
                "mean_abs_bend"
            ],
            "tank_b_mean_delta_dev_cells": tank_b_all["completed_alive_summary"][
                "mean_delta_dev_cells"
            ],
            "tank_b_mean_delta_p1_cells": tb_delta_p1,
            "tank_b_mean_delta_p2_cells": tb_delta_p2,
            "tank_b_mean_delta_non_stem_cells": tank_b_all["completed_alive_summary"][
                "mean_delta_dev_non_stem_cells"
            ],
            "tank_b_mean_delta_mean_abs_bend": tank_b_all["completed_alive_summary"][
                "mean_delta_mean_abs_bend"
            ],
            "tank_b_mean_rft_disp": tank_b_all["ok_summary"]["mean_rft_disp"],
            "tank_b_mean_delta_rft_disp": tank_b_all["ok_summary"][
                "mean_delta_rft_disp"
            ],
            "tank_b_hit_cell_cap_rate": tank_b_all["completed_alive_summary"][
                "hit_cell_cap_rate"
            ],
            "tank_b_max_abs_coord": max(
                (
                    max(
                        float(pe["tank_b"]["evolved"]["max_abs_coord"]),
                        float(pe["tank_b"]["default"]["max_abs_coord"]),
                    )
                    for pe in pair_assay_entries
                ),
                default=0.0,
            ),
        }

    if arm_timings:
        max_single_assay_arm_seconds = max(
            max_single_assay_arm_seconds, max(arm_timings)
        )

    acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats=condition_assay_stats,
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )

    metric_keys_for_medians = (
        "agent_births",
        "buds",
        "cell_deaths",
        "max_generation",
        "max_cells_observed",
        "max_cells_cap_hit_rate",
        "final_cells",
        "final_active_agents",
        "final_profile0_cells",
        "final_profile1_cells",
        "final_profile2_cells",
        "final_non_stem_cells",
        "final_non_stem_cell_fraction",
        "hinge_intervals",
        "multicellular3_intervals",
        "non_stem_cell_intervals",
        "cumulative_intake",
        "cumulative_maintenance_paid",
        "cumulative_maintenance_due",
        "mean_maintenance_paid_per_cell_interval",
        "mean_maintenance_due_per_cell_interval",
        "cumulative_bond_energy_transferred",
        "structural_mutations_total",
        "structural_attempts_blocked",
        "final_mean_connections",
        "final_mean_hidden_nodes",
        "final_max_connections_cap_fraction",
        "final_max_hidden_cap_fraction",
        "interpreter_mutations_total",
        "unique_genome_hashes_final",
        "unique_interpreter_hashes_final",
        "rarefied_unique_genomes",
        "rarefied_unique_interpreters",
        "rarefied_unique_pairs",
        "hamming_within_condition",
        "hamming_within_same_body_plan",
        "hamming_between_body_plans",
        "hamming_between_all_stem_and_differentiated",
        "insitu_frac_all_stem",
        "insitu_frac_stem_plus_muscle",
        "insitu_frac_stem_plus_skeleton",
        "insitu_frac_three_tissue",
        "insitu_frac_stemless",
        "insitu_frac_differentiated",
        "frac_direct_env_sensing_full",
        "frac_mediated_env_sensing_full",
        "frac_direct_energy_sensing_full",
        "frac_mediated_energy_sensing_full",
        "frac_direct_env_sensing_tb_obs",
        "frac_mediated_env_sensing_tb_obs",
        "frac_direct_energy_sensing_tb_obs",
        "frac_mediated_energy_sensing_tb_obs",
        "frac_operable_bend_active_full",
        "frac_operable_bend_dynamic_full",
        "frac_operable_logits_active_full",
        "frac_operable_bend_dynamic_tb_obs",
        "tank_a_mean_rft_disp",
        "tank_a_max_rft_disp",
        "tank_a_mean_delta_rft_disp",
        "tank_a_mean_dev_cells",
        "tank_a_mean_delta_dev_cells",
        "tank_a_mean_delta_p1_cells",
        "tank_a_mean_delta_p2_cells",
        "tank_a_mean_delta_non_stem_cells",
        "tank_a_hit_bud_energy_limit_rate",
        "tank_b_frac_all_stem",
        "tank_b_frac_stem_plus_muscle",
        "tank_b_frac_stem_plus_skeleton",
        "tank_b_frac_three_tissue",
        "tank_b_frac_stemless",
        "tank_b_frac_differentiated",
        "tank_b_mean_dev_cells",
        "tank_b_mean_peak_cells",
        "tank_b_mean_dev_hinges",
        "tank_b_mean_dev_p0_cells",
        "tank_b_mean_dev_p1_cells",
        "tank_b_mean_dev_p2_cells",
        "tank_b_mean_dev_non_stem_cells",
        "tank_b_frac_with_non_stem",
        "tank_b_mean_abs_bend",
        "tank_b_mean_delta_dev_cells",
        "tank_b_mean_delta_p1_cells",
        "tank_b_mean_delta_p2_cells",
        "tank_b_mean_delta_non_stem_cells",
        "tank_b_mean_delta_mean_abs_bend",
        "tank_b_mean_rft_disp",
        "tank_b_mean_delta_rft_disp",
        "tank_b_hit_cell_cap_rate",
        "tank_b_max_abs_coord",
    )

    conditions_summary: dict[str, dict] = {}
    for cm in conditions_meta:
        cname = cm["name"]
        c_expected = [s for c, s in expected_pairs if c == cname]
        c_verified = [
            per_run_analysis[f"{cname}/seed_{s}"]
            for s in c_expected
            if (cname, s) in verified_key_set
        ]
        per_seed_medians = {
            mkey: summarize_values([r[mkey] for r in c_verified])
            for mkey in metric_keys_for_medians
        }
        tank_a_status_totals = {
            st: sum(r["tank_a_status_counts_unique"][st] for r in c_verified)
            for st in _ASSAY_STATUSES
        }
        tank_b_status_totals = {
            st: sum(r["tank_b_status_counts_unique"][st] for r in c_verified)
            for st in _ASSAY_STATUSES
        }
        insitu_bp_totals = {
            cat: sum(int(r["insitu_body_plan_counts"][cat]) for r in c_verified)
            for cat in BODY_PLAN_CATEGORIES
        }
        tb_bp_totals_w = {
            cat: sum(int(r["tank_b_body_plan_counts_weighted"][cat]) for r in c_verified)
            for cat in BODY_PLAN_CATEGORIES
        }
        tb_uncl_totals_w: dict[str, int] = {}
        for r in c_verified:
            for st, cnt in r["tank_b_unclassified_by_status_weighted"].items():
                tb_uncl_totals_w[st] = tb_uncl_totals_w.get(st, 0) + int(cnt)
        agate = acceptance["condition_assay_gates"][cname]
        conditions_summary[cname] = {
            "expected_runs": len(c_expected),
            "verified_runs": len(c_verified),
            "surviving_runs": sum(1 for r in c_verified if not r["extinct"]),
            "rarefaction_depth": int(cfg.rarefaction_depth),
            "rarefaction_eligible_runs": sum(
                1 for r in c_verified if r["rarefied_unique_genomes"] is not None
            ),
            "analytical_drift_status": agate["analytical_drift_status"],
            "analytical_drift_evaluated_pairs": int(agate["evaluated_pairs"]),
            "analytical_drift_max_residual": agate["max_residual"],
            "tank_a_non_timeout_failures_by_reason": agate[
                "tank_a_non_timeout_failures_by_reason"
            ],
            "tank_b_non_timeout_failures_by_reason": agate[
                "tank_b_non_timeout_failures_by_reason"
            ],
            "tank_a_status_counts_unique": tank_a_status_totals,
            "tank_b_status_counts_unique": tank_b_status_totals,
            "insitu_body_plan_counts_total": insitu_bp_totals,
            "tank_b_body_plan_counts_weighted_total": tb_bp_totals_w,
            "tank_b_unclassified_by_status_weighted_total": dict(
                sorted(tb_uncl_totals_w.items())
            ),
            "per_seed_medians": per_seed_medians,
            "per_seed_runs": c_verified,
        }

    analysis_elapsed = time.monotonic() - analysis_start
    pilot_gate: dict | None = None
    if manifest.get("mode") == "pilot":
        pilot_gate = evaluate_pilot_gate(
            run_records=loaded_records,
            acceptance=acceptance,
            analysis_elapsed_seconds=analysis_elapsed,
            max_single_assay_arm_seconds=max_single_assay_arm_seconds,
            expected_steps=cfg.evolution_steps,
        )

    summary = {
        "schema_version": 1,
        "mode": manifest.get("mode", "suite"),
        "design_notes": {
            "weights_origin": (
                "Designer-chosen uniform physical weights (0.12, 0.35, 0.05, 0.10) "
                "and actuation term (max_strain + max_bend_angle when can_contract=True)."
            ),
            "uniform_control_confound": (
                "uniform_coevolution uses 0.585 to match founder P0; once P1 (0.250) or "
                "P2 (0.170) differentiate, price structure and realized per-cell cost level "
                "remain partially confounded and are reported explicitly."
            ),
            "tank_b_cost_mode": "per_condition_ecology_matched",
            "assay_physics_failure_policy": "record_non_timeout_fail_timeout_and_repro",
        },
        "config": cfg.to_dict(),
        "acceptance": acceptance,
        "pilot_gate": pilot_gate,
        "conditions": conditions_summary,
        "assay_workers": int(workers_int),
        "analysis_elapsed_seconds": float(analysis_elapsed),
        "max_single_assay_arm_seconds": float(max_single_assay_arm_seconds),
        "source_hashes": manifest.get("source_hashes", {}),
        "git": manifest.get("git", {}),
    }

    _write_json(target_dir / "suite_summary.json", summary)
    _write_json(target_dir / "developmental_assays.json", all_assays_payload)
    _plot_comparison_figure(
        out_path=target_dir / "capability_cost_comparison.png",
        cfg=cfg,
        n_actual_seeds=len(actual_seeds),
        conditions_meta=conditions_meta,
        condition_summaries=conditions_summary,
        series_by_condition=series_by_condition,
    )
    _write_readme(
        out_path=target_dir / "README.md",
        cfg=cfg,
        actual_seeds=actual_seeds,
        summary=summary,
        conditions_meta=conditions_meta,
    )
    return summary


def run_capability_cost_suite(
    *,
    cfg: CapabilityCostEvolutionConfig,
    out_dir: Path,
    pilot: bool = False,
    assay_workers: int = 1,
) -> dict:
    """Run the Slice 2 24-run suite (or Stage-0 3-condition seed-0 pilot) + analysis."""
    workers_int = _require_pos_int(assay_workers, "assay_workers")
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty output directory: {out_path}"
        )
    ensure_dir(out_path)

    active_conditions = (
        tuple(_CONDITION_BY_NAME[name] for name in PILOT_CONDITION_NAMES)
        if pilot
        else CAPABILITY_COST_CONDITIONS
    )
    active_seeds = (cfg.seeds[0],) if pilot else cfg.seeds
    expected_runs = [
        {
            "condition": cond.name,
            "seed": int(seed),
            "run_relpath": f"runs/{cond.name}/seed_{seed}",
        }
        for cond in active_conditions
        for seed in active_seeds
    ]

    root = Path(__file__).resolve().parents[2]
    manifest = {
        "schema_version": 1,
        "mode": "pilot" if pilot else "suite",
        "config": cfg.to_dict(),
        "conditions": [asdict(c) for c in active_conditions],
        "expected_runs": expected_runs,
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "command": sys.argv,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    _write_json(out_path / "suite_manifest.json", manifest)

    founder = minimal_hinged_bending_founder_genome()
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config()
    death_cfg = cfg.make_evo_death_config()
    total_runs = len(expected_runs)
    run_idx = 0

    for cond in active_conditions:
        cost_cfg = cfg.make_evo_cost_config(
            use_capability_cost=cond.use_capability_cost
        )
        interp_prob = (
            cfg.interpreter_slot_mutation_prob if cond.interpreter_mutation else 0.0
        )
        for seed in active_seeds:
            run_idx += 1
            run_dir = out_path / "runs" / cond.name / f"seed_{seed}"
            print(
                f"[{run_idx}/{total_runs}] Starting {cond.name} seed={seed} "
                f"(steps={cfg.evolution_steps}, dt={cfg.dt}, max_cells={cfg.max_cells})...",
                flush=True,
            )
            try:
                rec = run_single_ecology(
                    condition=cond.name,
                    seed=int(seed),
                    genome=founder.copy(),
                    founder_kind="minimal_hinged_bending_founder_3cell",
                    resource_config=res_cfg,
                    cost_config=cost_cfg,
                    death_config=death_cfg,
                    separation_config=cfg.separation_config,
                    mutation_config=cfg.mutation_config,
                    structural_mutation_config=cfg.structural_mutation_config,
                    initial_energy=cfg.evo_initial_energy,
                    energy_max=cfg.evo_energy_max,
                    max_cells=cfg.max_cells,
                    control_steps=cfg.evolution_steps,
                    max_control_intervals=cfg.evolution_steps,
                    timeout_seconds=cfg.timeout_seconds,
                    out_dir=run_dir,
                    compact_events=True,
                    verify_replay=True,
                    bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
                    environment_sensing=True,
                    bond_signaling=False,
                    physics_config=phys_cfg,
                    tissue_bending=True,
                    homogeneous_tissue=cond.homogeneous_tissue,
                    axial_only=cond.axial_only,
                    profile_one_reproduce_enabled=False,
                    interpreter_genome=InterpreterGenome.default(
                        raw_size=15, include_reproduce=True
                    ),
                    interpreter_slot_mutation_prob=interp_prob,
                    save_final_genomes=True,
                    purpose=(
                        "Strategy D Ecology Track Slice 2: capability-derived maintenance "
                        "cost and autonomous germline-soma differentiation"
                    ),
                )
                rec["disk_usage_bytes"] = _collect_disk_usage(run_dir)
            except Exception as exc:
                ensure_dir(run_dir)
                rec = {
                    "condition": cond.name,
                    "seed": int(seed),
                    "status": "failed",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "completed_intervals": 0,
                    "extinct": True,
                    "replay_exact_match": (
                        False if "replay mismatch" in str(exc).lower() else None
                    ),
                    "replay_elapsed_seconds": None,
                    "elapsed_seconds": None,
                    "non_stem_agent_births": -1,
                    "max_resource_conservation_error": None,
                    "max_cell_energy_conservation_error": None,
                    "final_active_agents": 0,
                    "disk_usage_bytes": _collect_disk_usage(run_dir),
                }
            _write_json(run_dir / "run_record.json", rec)
            print(
                f"[{run_idx}/{total_runs}] Finished {cond.name} seed={seed}: "
                f"status={rec.get('status')} intervals={rec.get('completed_intervals')} "
                f"elapsed={rec.get('elapsed_seconds')}s "
                f"replay={rec.get('replay_exact_match')} ({rec.get('replay_elapsed_seconds')}s) "
                f"cells={rec.get('final_cells')} P0/P1/P2="
                f"{rec.get('final_profile0_cells')}/{rec.get('final_profile1_cells')}/"
                f"{rec.get('final_profile2_cells')}",
                flush=True,
            )

    print("Running post-hoc audits, dual-tank assays, and plotting...", flush=True)
    summary = analyze_capability_cost_suite(
        suite_dir=out_path,
        assay_workers=workers_int,
    )
    print(
        f"Done. acceptance.passed={summary['acceptance']['passed']} "
        f"(analysis_elapsed={summary['analysis_elapsed_seconds']:.2f}s, "
        f"max_arm={summary['max_single_assay_arm_seconds']:.2f}s, "
        f"assay_workers={workers_int})",
        flush=True,
    )
    if summary.get("pilot_gate") is not None:
        pg = summary["pilot_gate"]
        print(
            f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
            f"extrap_24_analysis={pg['extrapolated_24_run_analysis_minutes']:.2f}min "
            f"extrap_24_total={pg['extrapolated_24_run_total_minutes']:.2f}min",
            flush=True,
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strategy D Ecology Track Slice 2: capability-derived maintenance cost "
            "and autonomous germline-soma differentiation."
        )
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "Run Stage-0 3-condition seed-0 pilot (capability_coevolution, "
            "uniform_coevolution, capability_homogeneous) and evaluate pilot gate."
        ),
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Analyze an existing suite directory without re-running simulations.",
    )
    parser.add_argument(
        "--analysis-out-dir",
        type=Path,
        default=None,
        help="Empty output directory for --analyze-only artifacts.",
    )
    parser.add_argument("--evolution-steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--assay-steps", type=int, default=120)
    parser.add_argument("--assay-min-post-dev-steps", type=int, default=None)
    parser.add_argument("--assay-max-cells", type=int, default=32)
    parser.add_argument("--assay-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--assay-tank-b-grid-size", type=int, default=None)
    parser.add_argument("--assay-workers", type=int, default=1)
    parser.add_argument("--rarefaction-depth", type=int, default=10)
    args = parser.parse_args(argv)

    if args.analyze_only:
        if args.analysis_out_dir is None:
            parser.error("--analyze-only requires --analysis-out-dir")
        summary = analyze_capability_cost_suite(
            suite_dir=args.out_dir,
            analysis_out_dir=args.analysis_out_dir,
            assay_workers=args.assay_workers,
            assay_tank_b_grid_size_override=args.assay_tank_b_grid_size,
        )
        print(
            f"Analyze-only done. acceptance.passed={summary['acceptance']['passed']} "
            f"(analysis_elapsed={summary['analysis_elapsed_seconds']:.2f}s, "
            f"max_arm={summary['max_single_assay_arm_seconds']:.2f}s, "
            f"assay_workers={args.assay_workers})",
            flush=True,
        )
        if summary.get("pilot_gate") is not None:
            pg = summary["pilot_gate"]
            print(
                f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
                f"extrap_24_analysis={pg['extrapolated_24_run_analysis_minutes']:.2f}min "
                f"extrap_24_total={pg['extrapolated_24_run_total_minutes']:.2f}min",
                flush=True,
            )
        return 0 if summary["acceptance"]["passed"] else 1

    assay_min_post = (
        args.assay_min_post_dev_steps
        if args.assay_min_post_dev_steps is not None
        else min(50, max(1, args.assay_steps // 2))
    )
    cfg = CapabilityCostEvolutionConfig(
        evolution_steps=args.evolution_steps,
        seeds=tuple(args.seeds) if args.seeds is not None else (0, 1, 2, 3, 4, 5),
        timeout_seconds=args.timeout_seconds,
        assay_steps=args.assay_steps,
        assay_min_post_dev_steps=assay_min_post,
        assay_max_cells=args.assay_max_cells,
        assay_timeout_seconds=args.assay_timeout_seconds,
        assay_tank_b_grid_size=(
            95 if args.assay_tank_b_grid_size is None else args.assay_tank_b_grid_size
        ),
        rarefaction_depth=args.rarefaction_depth,
    )
    summary = run_capability_cost_suite(
        cfg=cfg,
        out_dir=args.out_dir,
        pilot=bool(args.pilot),
        assay_workers=args.assay_workers,
    )
    if args.pilot:
        pg = summary.get("pilot_gate")
        return 0 if (summary["acceptance"]["passed"] and pg and pg["passed"]) else 1
    return 0 if summary["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
