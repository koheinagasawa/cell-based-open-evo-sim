"""Strategy D (Two-Track Hybrid) — Ecology Track, Slice 1: Multi-Niche Long-Run Evolution.

Combines existing opt-in multi-niche mechanisms (`ByproductConfig` 2-trophic cross-feeding
+ `SoilFertilityConfig` dynamic soil mosaic) with 3-tissue developmental differentiation
(`tissue_bending=True`, pure linear RFT) and `InterpreterGenome` co-evolution (15 outputs,
27 mutable loci) over 2,500 control intervals (6 seeds x 3 conditions = 18 runs + full
independent replay).

Causal claim boundary (fixed for 3-condition design):
  Comparisons between `multiniche_coevolution` (excretion=0.80) and
  `single_resource_coevolution` (excretion=0.0) test 2-trophic cross-feeding
  (including recycled metabolic energy via Pool B and metabolic-flip load in the
  `excretion=0.0` control) over a shared dynamic-soil arena.

Tank B senescence note:
  Isolated seed-cell re-development disables `reproduce` (`reproduce_min_energy=1e9`).
  Under `assay_steps=120`, setting `max_age=80` in Tank B mathematically kills 100% of
  finite-body organisms (including the 3-cell founder at t=80..82) before t=120. Tank B
  therefore defaults to `DeathConfig(kill_at_zero_energy=True, max_age=None,
  corpse_return_fraction=0.0)` while preserving all ecology feeding, energy-cap,
  maintenance/action/bud costs, bond energy transfer (`0.2`), and starvation deaths.
  All 18 ecology runs keep `DeathConfig(kill_at_zero_energy=True, max_age=80,
  corpse_return_fraction=0.0)` verbatim.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Iterable, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation.parallel_trials import (
    SuiteTrialTask,
    run_suite_trials,
)
from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.bending_ecology import analytical_isotropic_drift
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
    _ancestors_of,
    _classify_slot_expression,
    _run_single_isolated_tank_interp,
    audit_interpreted_wiring,
)
from simulation.bending_organism import BENDING_TISSUE_PRESETS
from simulation.cppn import (
    CPPNGenome,
    MutationConfig,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import InertialPhysicsConfig
from simulation.shared_lifecycle import (
    BYPRODUCT_INPUT_SIZE,
    BYPRODUCT_SENSING_INPUT_IDS,
    ByproductConfig,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SoilFertilityConfig,
)

_CONSERVATION_TOL = 1e-9
_PILOT_CONSERVATION_TOL = 5e-10
_DRIFT_TOL = 1e-9
_DEFAULT_INTERP_15 = InterpreterGenome.default(raw_size=15, include_reproduce=True)
_DEFAULT_INTERP_HASH = _DEFAULT_INTERP_15.canonical_hash()
_ALL_INPUT_IDS: frozenset[int] = frozenset(range(0, 22))
_ENV_SENSING_INPUT_IDS: frozenset[int] = frozenset({18, 19, 20})
_ENERGY_INPUT_IDS: frozenset[int] = frozenset({21})
_BYPRODUCT_SENSING_INPUT_IDS: frozenset[int] = frozenset(BYPRODUCT_SENSING_INPUT_IDS)
_TUPLE_SLOTS: frozenset[str] = frozenset({"bud", "reproduce", "child_profile_logits"})
_ASSAY_STATUSES: tuple[str, ...] = (
    "ok",
    "unsettled_development",
    "extinct",
    "unexpected_reproduce",
    "failed",
)


@dataclass(frozen=True)
class MultiNicheCondition:
    name: str
    excretion_fraction: float
    interpreter_mutation: bool
    label: str
    color: str


MULTINICHE_CONDITIONS: tuple[MultiNicheCondition, ...] = (
    MultiNicheCondition(
        name="multiniche_coevolution",
        excretion_fraction=0.80,
        interpreter_mutation=True,
        label="Multi-niche Coevolution",
        color="#1f77b4",
    ),
    MultiNicheCondition(
        name="single_resource_coevolution",
        excretion_fraction=0.0,
        interpreter_mutation=True,
        label="Single-resource Coevolution",
        color="#ff7f0e",
    ),
    MultiNicheCondition(
        name="multiniche_fixed_interpreter",
        excretion_fraction=0.80,
        interpreter_mutation=False,
        label="Multi-niche Fixed Interp",
        color="#2ca02c",
    ),
)


def _require_pos_int(value: object, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _require_finite_real(
    value: object, name: str, *, allow_zero: bool = True
) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or (not allow_zero and val == 0.0):
        qual = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qual} and finite")
    return val


@dataclass(frozen=True)
class MultiNicheLongRunConfig:
    """Standalone configuration for Strategy D Ecology Track Slice 1."""

    # Pure linear RFT physics
    dt: float = 0.01
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    spring_stiffness: float = 10.0
    repulsion_stiffness: float = 100.0
    max_strain: float = 0.20
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    max_speed: float = 15.0
    max_cells: int = 128

    # Evolution budget
    evolution_steps: int = 2500
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    timeout_seconds: float = 300.0

    # Shared 9x9 dynamic-soil + 2-trophic byproduct arena
    evo_width: int = 9
    evo_height: int = 9
    evo_cell_size: float = 1.2
    evo_capacity: float = 4.5
    evo_regen_per_interval: float = 0.60
    evo_max_intake: float = 1.5
    evo_initial_fill: float = 1.0
    evo_diffusion_rate: float = 0.05
    soil_fertility_config: SoilFertilityConfig = field(
        default_factory=lambda: SoilFertilityConfig(
            initial_fertility=1.0,
            baseline_fertility=1.0,
            min_fertility=0.30,
            max_fertility=2.0,
            corpse_fertility_gain=0.40,
            harvest_depletion_rate=0.02,
            relaxation_rate=0.01,
        )
    )
    byproduct_capacity: float = 3.5
    byproduct_initial_fill: float = 0.0
    byproduct_excretion_fraction: float = 0.80
    byproduct_diffusion_rate: float = 0.10
    byproduct_decay_rate: float = 0.003

    # Costs, energy, and lifecycle
    evo_maintenance_cost: float = 0.40
    evo_contraction_cost_rate: float = 0.10
    evo_bend_cost_rate: float = 0.10
    evo_bud_cost: float = 1.0
    evo_reproduce_cost: float = 2.0
    evo_reproduce_min_energy: float = 4.0
    evo_initial_energy: float = 4.5
    evo_energy_max: float = 8.0
    evo_bond_energy_transfer_rate: float = 0.2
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
            max_hidden=6,
            max_connections=36,
            add_weight_range=1.0,
        )
    )
    metabolism_mutation_prob: float = 0.02
    interpreter_slot_mutation_prob: float = 0.005

    # Dual-condition post-hoc seed-cell re-development assays & rarefaction
    assay_steps: int = 120
    assay_min_post_dev_steps: int = 50
    assay_max_cells: int = 32
    assay_timeout_seconds: float = 30.0
    assay_initial_energy: float = 28.0
    assay_maintenance_cost: float = 0.025
    assay_contraction_cost_rate: float = 0.01
    assay_bend_cost_rate: float = 0.01
    assay_bud_cost: float = 1.0
    assay_reproduce_min_energy: float = 1e9
    assay_tank_b_grid_size: int = 95
    assay_tank_b_max_age: int | None = None
    rarefaction_depth: int = 10

    def __post_init__(self) -> None:
        if self.dt not in (0.01, 0.005):
            raise ValueError("dt must be 0.01 or 0.005")
        _require_finite_real(self.drag, "drag", allow_zero=False)
        _require_finite_real(self.bond_normal_drag, "bond_normal_drag", allow_zero=True)
        qdrag = _require_finite_real(self.quadratic_drag, "quadratic_drag", allow_zero=True)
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
        _require_finite_real(self.evo_initial_energy, "evo_initial_energy", allow_zero=False)
        _require_finite_real(self.evo_energy_max, "evo_energy_max", allow_zero=False)
        if self.evo_energy_max < self.evo_initial_energy:
            raise ValueError("evo_energy_max must be >= evo_initial_energy")
        _require_pos_int(self.evo_max_age, "evo_max_age")
        if not isinstance(self.soil_fertility_config, SoilFertilityConfig):
            raise ValueError("soil_fertility_config must be a SoilFertilityConfig")
        if not isinstance(self.separation_config, SeparationConfig):
            raise ValueError("separation_config must be a SeparationConfig")
        if not isinstance(self.mutation_config, MutationConfig):
            raise ValueError("mutation_config must be a MutationConfig")
        if not isinstance(self.structural_mutation_config, StructuralMutationConfig):
            raise ValueError(
                "structural_mutation_config must be a StructuralMutationConfig"
            )
        mprob = _require_finite_real(
            self.metabolism_mutation_prob, "metabolism_mutation_prob"
        )
        if mprob > 1.0:
            raise ValueError("metabolism_mutation_prob must be in [0, 1]")
        iprob = _require_finite_real(
            self.interpreter_slot_mutation_prob, "interpreter_slot_mutation_prob"
        )
        if iprob > 1.0:
            raise ValueError("interpreter_slot_mutation_prob must be in [0, 1]")
        ast = _require_pos_int(self.assay_steps, "assay_steps")
        amin = _require_pos_int(self.assay_min_post_dev_steps, "assay_min_post_dev_steps")
        if amin > ast:
            raise ValueError(
                f"assay_min_post_dev_steps ({amin}) must be <= assay_steps ({ast})"
            )
        _require_pos_int(self.assay_max_cells, "assay_max_cells")
        _require_finite_real(
            self.assay_timeout_seconds, "assay_timeout_seconds", allow_zero=False
        )
        _require_pos_int(self.assay_tank_b_grid_size, "assay_tank_b_grid_size")
        if self.assay_tank_b_max_age is not None:
            _require_pos_int(self.assay_tank_b_max_age, "assay_tank_b_max_age")
        _require_pos_int(self.rarefaction_depth, "rarefaction_depth")
        # Validate nested physics & resource configs eagerly.
        self.make_rft_physics_config()
        self.make_evo_resource_config(excretion_fraction=self.byproduct_excretion_fraction)
        self.make_evo_cost_config()
        self.make_evo_death_config()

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

    def make_evo_resource_config(
        self, *, excretion_fraction: float
    ) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=self.evo_regen_per_interval,
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=self.evo_initial_fill,
            diffusion_rate=self.evo_diffusion_rate,
            soil_fertility=self.soil_fertility_config,
            byproduct=ByproductConfig(
                capacity=self.byproduct_capacity,
                initial_fill=self.byproduct_initial_fill,
                excretion_fraction=float(excretion_fraction),
                diffusion_rate=self.byproduct_diffusion_rate,
                decay_rate=self.byproduct_decay_rate,
            ),
        )

    def make_evo_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.evo_maintenance_cost,
            contraction_cost_rate=self.evo_contraction_cost_rate,
            bend_cost_rate=self.evo_bend_cost_rate,
            bud_cost=self.evo_bud_cost,
            reproduce_cost=self.evo_reproduce_cost,
            reproduce_min_energy=self.evo_reproduce_min_energy,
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
            reproduce_cost=self.evo_reproduce_cost,
            reproduce_min_energy=self.assay_reproduce_min_energy,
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

    def make_tank_b_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.evo_maintenance_cost,
            contraction_cost_rate=self.evo_contraction_cost_rate,
            bend_cost_rate=self.evo_bend_cost_rate,
            bud_cost=self.evo_bud_cost,
            reproduce_cost=self.evo_reproduce_cost,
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

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seeds"] = [int(s) for s in self.seeds]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> MultiNicheLongRunConfig:
        kwargs = dict(data)
        kwargs["seeds"] = tuple(int(s) for s in kwargs["seeds"])
        kwargs["soil_fertility_config"] = SoilFertilityConfig(
            **kwargs["soil_fertility_config"]
        )
        kwargs["separation_config"] = SeparationConfig(**kwargs["separation_config"])
        kwargs["mutation_config"] = MutationConfig(**kwargs["mutation_config"])
        kwargs["structural_mutation_config"] = StructuralMutationConfig(
            **kwargs["structural_mutation_config"]
        )
        return cls(**kwargs)


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_ecology_source_hashes(root))
    extra_relpaths = (
        "simulation/interpreter_genome.py",
        "experiments/shared_lifecycle/bending_ecology_evolution.py",
        "experiments/shared_lifecycle/interpreter_ecology_evolution.py",
        "experiments/shared_lifecycle/multiniche_longrun_evolution.py",
    )
    for rel in extra_relpaths:
        p = root / rel
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def is_slot_operable(profile_id: int, slot_name: str) -> bool:
    """Derive physically operable (profile, slot) rules directly from BENDING_TISSUE_PRESETS."""
    pid = int(profile_id)
    preset = BENDING_TISSUE_PRESETS[pid]
    if slot_name in ("bud", "child_profile_logits"):
        return bool(preset.can_bud)
    if slot_name == "contraction":
        return bool(preset.can_contract)
    if slot_name == "bend":
        return float(preset.max_bend_angle) > 0.0
    if slot_name == "reproduce":
        return pid == 0
    return False


def audit_operable_sensing_and_wiring(
    genome_dict: dict,
    interpreter_genome_dict: dict,
    *,
    observed_profiles: Iterable[int] | None = None,
) -> dict:
    """Audit direct and state-mediated structural reachability on physically operable slots.

    Separates external environment sensing {18, 19, 20} (local, grad_x, grad_y) from
    internal normalized energy {21}, and supports restricting to Tank-B observed_profiles.
    """
    base = audit_interpreted_wiring(genome_dict, interpreter_genome_dict)
    input_size = int(genome_dict["input_size"])
    all_input_ids = frozenset(range(0, input_size))
    has_byproduct_inputs = input_size == BYPRODUCT_INPUT_SIZE
    output_ids = [int(x) for x in genome_dict["output_ids"]]
    connections = genome_dict.get("connections", [])
    incoming: dict[int, list[int]] = {}
    for c in connections:
        if c.get("enabled", True):
            incoming.setdefault(int(c["target"]), []).append(int(c["source"]))

    direct_cache: dict[int, set[int]] = {}

    def _direct_inputs(nid: int) -> set[int]:
        if nid not in direct_cache:
            direct_cache[nid] = _ancestors_of(nid, incoming) & all_input_ids
        return direct_cache[nid]

    # Fixed-point expansion through recurrent state[0..3]:
    # output_ids[k] writes state[k], which feeds input (2 + k) on the next control interval.
    state_inputs: list[set[int]] = [set(_direct_inputs(output_ids[k])) for k in range(4)]
    changed = True
    while changed:
        changed = False
        for k in range(4):
            before = len(state_inputs[k])
            for j in range(4):
                if (2 + j) in state_inputs[k]:
                    state_inputs[k] |= state_inputs[j]
            if len(state_inputs[k]) > before:
                changed = True

    def _mediated_inputs(nid: int) -> set[int]:
        med = set(_direct_inputs(nid))
        for j in range(4):
            if (2 + j) in med:
                med |= state_inputs[j]
        return med

    allowed_profiles = (
        {0, 1, 2}
        if observed_profiles is None
        else {int(p) for p in observed_profiles if int(p) in (0, 1, 2)}
    )

    env_direct_slots: list[str] = []
    env_mediated_slots: list[str] = []
    energy_direct_slots: list[str] = []
    energy_mediated_slots: list[str] = []
    byproduct_direct_slots: list[str] = []
    byproduct_mediated_slots: list[str] = []
    operable_bend_active = False
    operable_bend_dynamic = False
    operable_logits_active = False

    for pid in sorted(allowed_profiles):
        p_rep = base["profiles"][str(pid)]
        for s_name, s_info in p_rep.items():
            if not is_slot_operable(pid, s_name):
                continue
            node_ids = (
                list(s_info["output_node_ids"])
                if s_name in _TUPLE_SLOTS
                else [int(s_info["output_node_id"])]
            )
            dir_union: set[int] = set()
            med_union: set[int] = set()
            for nid in node_ids:
                dir_union |= _direct_inputs(nid)
                med_union |= _mediated_inputs(nid)
            label = f"P{pid}.{s_name}"
            if dir_union & _ENV_SENSING_INPUT_IDS:
                env_direct_slots.append(label)
            if med_union & _ENV_SENSING_INPUT_IDS:
                env_mediated_slots.append(label)
            if dir_union & _ENERGY_INPUT_IDS:
                energy_direct_slots.append(label)
            if med_union & _ENERGY_INPUT_IDS:
                energy_mediated_slots.append(label)
            if has_byproduct_inputs:
                if dir_union & _BYPRODUCT_SENSING_INPUT_IDS:
                    byproduct_direct_slots.append(label)
                if med_union & _BYPRODUCT_SENSING_INPUT_IDS:
                    byproduct_mediated_slots.append(label)
            if s_name == "bend":
                operable_bend_active = operable_bend_active or bool(s_info["active"])
                operable_bend_dynamic = operable_bend_dynamic or bool(
                    s_info["dynamic_routed"]
                )
            if s_name == "child_profile_logits":
                operable_logits_active = operable_logits_active or bool(
                    s_info["active"]
                )

    result = {
        "observed_profiles": sorted(allowed_profiles),
        "differing_loci_from_default": int(base["differing_loci_from_default"]),
        "remapped_slots": list(base["remapped_slots"]),
        "direct_env_sensing_reach": bool(env_direct_slots),
        "state_mediated_env_sensing_reach": bool(env_mediated_slots),
        "active_env_sensing_reach": bool(env_mediated_slots),
        "direct_energy_sensing_reach": bool(energy_direct_slots),
        "state_mediated_energy_sensing_reach": bool(energy_mediated_slots),
        "active_energy_sensing_reach": bool(energy_mediated_slots),
        "env_direct_slots": env_direct_slots,
        "env_mediated_slots": env_mediated_slots,
        "energy_direct_slots": energy_direct_slots,
        "energy_mediated_slots": energy_mediated_slots,
        "operable_bend_active": operable_bend_active,
        "operable_bend_dynamic": operable_bend_dynamic,
        "operable_logits_active": operable_logits_active,
    }
    if has_byproduct_inputs:
        result.update(
            {
                "direct_byproduct_sensing_reach": bool(byproduct_direct_slots),
                "state_mediated_byproduct_sensing_reach": bool(byproduct_mediated_slots),
                "active_byproduct_sensing_reach": bool(byproduct_mediated_slots),
                "byproduct_direct_slots": byproduct_direct_slots,
                "byproduct_mediated_slots": byproduct_mediated_slots,
            }
        )
    return result


def interpreter_loci_vector(interp: InterpreterGenome) -> tuple[int, ...]:
    """Flatten a 15-output include_reproduce=True InterpreterGenome into its 27 scalar loci."""
    if interp.raw_size != 15 or not interp.include_reproduce:
        raise ValueError(
            "interpreter_loci_vector expects a 15-output include_reproduce=True InterpreterGenome"
        )
    vec: list[int] = []
    for pid in (0, 1, 2):
        pmap = interp.profiles[pid]
        slots = (
            ("bud", "contraction", "reproduce", "child_profile_logits", "bend")
            if pid == 0
            else ("bud", "contraction", "child_profile_logits", "bend")
        )
        for s_name in slots:
            val = pmap[s_name]
            if isinstance(val, tuple):
                vec.extend(int(x) for x in val)
            else:
                vec.append(int(val))
    return tuple(vec)


def interpreter_hamming_distance(a: InterpreterGenome, b: InterpreterGenome) -> int:
    """Exact element-level 27-locus Hamming distance between two InterpreterGenomes."""
    va = interpreter_loci_vector(a)
    vb = interpreter_loci_vector(b)
    return sum(1 for x, y in zip(va, vb) if x != y)


def compute_niche_interpreter_hamming(
    t0_interpreters: Sequence[InterpreterGenome],
    t1_interpreters: Sequence[InterpreterGenome],
) -> dict[str, float | int | None]:
    """Mean element-level 27-locus Hamming distances within-T0, within-T1, and between-T0-T1."""
    v0 = [interpreter_loci_vector(g) for g in t0_interpreters]
    v1 = [interpreter_loci_vector(g) for g in t1_interpreters]

    def _mean_within(vecs: list[tuple[int, ...]]) -> float | None:
        n = len(vecs)
        if n < 2:
            return None
        total = 0
        pairs = 0
        for i in range(n):
            vi = vecs[i]
            for j in range(i + 1, n):
                vj = vecs[j]
                total += sum(1 for x, y in zip(vi, vj) if x != y)
                pairs += 1
        return float(total / pairs)

    def _mean_between(
        va_list: list[tuple[int, ...]], vb_list: list[tuple[int, ...]]
    ) -> float | None:
        if not va_list or not vb_list:
            return None
        total = 0
        for vi in va_list:
            for vj in vb_list:
                total += sum(1 for x, y in zip(vi, vj) if x != y)
        return float(total / (len(va_list) * len(vb_list)))

    return {
        "n_t0": len(v0),
        "n_t1": len(v1),
        "within_t0": _mean_within(v0),
        "within_t1": _mean_within(v1),
        "between_t0_t1": _mean_between(v0, v1),
    }


def exact_rarefied_unique_count(labels: Sequence[str], *, depth: int) -> float | None:
    """Exact hypergeometric expected unique count in a without-replacement sample of size `depth`."""
    k = _require_pos_int(depth, "depth")
    n = len(labels)
    if n < k:
        return None
    denom = math.comb(n, k)
    counts = Counter(labels)
    expected = 0.0
    for c in counts.values():
        prob_absent = math.comb(n - c, k) / denom if (n - c) >= k else 0.0
        expected += 1.0 - prob_absent
    return float(expected)


def summarize_values(values: Sequence[float | int | None]) -> dict[str, float | int | None]:
    """Per-seed robust summary (median, IQR, Q25, Q75, mean, min, max) excluding None."""
    clean = [
        float(v)
        for v in values
        if v is not None and math.isfinite(float(v))
    ]
    if not clean:
        return {
            "n": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(clean, dtype=float)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(len(clean)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _tank_morphology_fields(tank: dict) -> dict:
    states = tank["states"]
    final_hinges = int(states[-1]["hinges"]) if states else 0
    step_states = states[1:]
    mean_abs_bend_all = (
        float(sum(float(s["mean_abs_bend"]) for s in step_states) / len(step_states))
        if step_states
        else 0.0
    )
    raw_counts = tank["final_profile_counts"]
    profile_counts = {str(p): int(raw_counts.get(p, raw_counts.get(str(p), 0))) for p in (0, 1, 2)}
    return {
        "raw_status": str(tank["status"]),
        "failure_reason": tank["failure_reason"],
        "peak_cells": int(tank["peak_cells"]),
        "dev_cells": int(tank["final_cells"]),
        "dev_hinges": int(final_hinges),
        "final_profile_counts": profile_counts,
        "dev_non_stem_cells": int(profile_counts["1"] + profile_counts["2"]),
        "cell_deaths": int(tank["cell_deaths"]),
        "mean_abs_bend": float(mean_abs_bend_all),
        "hit_cell_cap": bool(tank["hit_cell_cap"]),
        "hit_bud_energy_limit": bool(tank["hit_bud_energy_limit"]),
        "observed_profiles": [int(p) for p in tank["observed_profiles"]],
        "last_topo_step": int(tank["last_topo_step"]),
        "reproduce_events": int(tank["reproduce_events"]),
        "max_abs_coord": float(tank["max_abs_coord"]),
    }


def _evaluate_tank_a_arm(
    rft: dict,
    iso: dict,
    *,
    t_settle_common: int,
    cfg: MultiNicheLongRunConfig,
) -> dict:
    morph = _tank_morphology_fields(rft)
    base = {
        **morph,
        "rft_status": str(rft["status"]),
        "iso_status": str(iso["status"]),
        "t_settle_common": int(t_settle_common),
        "n_post": 0,
        "rft_disp": None,
        "iso_disp": None,
        "iso_analytical_residual": None,
        "anisotropy_ratio": None,
        "mean_abs_bend_post": None,
        "hinge_intervals_post": 0,
    }
    if rft["status"] == "failed" or iso["status"] == "failed":
        base["status"] = "failed"
        base["failure_reason"] = rft["failure_reason"] or iso["failure_reason"]
        return base
    if rft["status"] == "extinct" or iso["status"] == "extinct":
        base["status"] = "extinct"
        base["failure_reason"] = "extinct"
        return base
    if rft["reproduce_events"] > 0 or iso["reproduce_events"] > 0:
        base["status"] = "unexpected_reproduce"
        base["failure_reason"] = "unexpected_reproduce"
        return base
    n_post = int(cfg.assay_steps - t_settle_common)
    base["n_post"] = n_post
    if n_post < cfg.assay_min_post_dev_steps:
        base["status"] = "unsettled_development"
        base["failure_reason"] = "unsettled_development"
        return base

    rft_s0 = rft["states"][t_settle_common]
    rft_s1 = rft["states"][cfg.assay_steps]
    iso_s0 = iso["states"][t_settle_common]
    iso_s1 = iso["states"][cfg.assay_steps]

    rft_disp = math.hypot(
        float(rft_s1["com_x"]) - float(rft_s0["com_x"]),
        float(rft_s1["com_y"]) - float(rft_s0["com_y"]),
    )
    iso_dx = float(iso_s1["com_x"]) - float(iso_s0["com_x"])
    iso_dy = float(iso_s1["com_y"]) - float(iso_s0["com_y"])
    iso_disp = math.hypot(iso_dx, iso_dy)

    substeps_per_interval = round(0.1 / cfg.dt)
    n_phys_substeps = n_post * substeps_per_interval
    pred_iso_x = analytical_isotropic_drift(
        float(iso_s0["v_com_x"]),
        drag=cfg.drag,
        dt=cfg.dt,
        substeps=n_phys_substeps,
    )
    pred_iso_y = analytical_isotropic_drift(
        float(iso_s0["v_com_y"]),
        drag=cfg.drag,
        dt=cfg.dt,
        substeps=n_phys_substeps,
    )
    iso_residual = math.hypot(iso_dx - pred_iso_x, iso_dy - pred_iso_y)
    post_rft_states = rft["states"][t_settle_common + 1 : cfg.assay_steps + 1]
    mean_abs_bend_post = (
        float(sum(float(s["mean_abs_bend"]) for s in post_rft_states) / len(post_rft_states))
        if post_rft_states
        else 0.0
    )
    hinge_intervals_post = sum(1 for s in post_rft_states if int(s["hinges"]) > 0)

    base.update(
        {
            "status": "ok",
            "failure_reason": None,
            "rft_disp": float(rft_disp),
            "iso_disp": float(iso_disp),
            "iso_analytical_residual": float(iso_residual),
            "anisotropy_ratio": float(rft_disp / max(iso_disp, 1e-12)),
            "mean_abs_bend_post": float(mean_abs_bend_post),
            "hinge_intervals_post": int(hinge_intervals_post),
        }
    )
    return base


def _evaluate_tank_b_arm(
    rft: dict,
    *,
    t_settle_common: int,
    cfg: MultiNicheLongRunConfig,
) -> dict:
    morph = _tank_morphology_fields(rft)
    base = {
        **morph,
        "t_settle_common": int(t_settle_common),
        "n_post": 0,
        "rft_disp": None,
        "mean_abs_bend_post": None,
        "hinge_intervals_post": 0,
    }
    if rft["status"] == "failed":
        base["status"] = "failed"
        base["failure_reason"] = rft["failure_reason"]
        return base
    if rft["status"] == "extinct":
        base["status"] = "extinct"
        base["failure_reason"] = "extinct"
        return base
    if rft["reproduce_events"] > 0:
        base["status"] = "unexpected_reproduce"
        base["failure_reason"] = "unexpected_reproduce"
        return base
    n_post = int(cfg.assay_steps - t_settle_common)
    base["n_post"] = n_post
    if n_post < cfg.assay_min_post_dev_steps:
        base["status"] = "unsettled_development"
        base["failure_reason"] = "unsettled_development"
        return base

    s0 = rft["states"][t_settle_common]
    s1 = rft["states"][cfg.assay_steps]
    rft_disp = math.hypot(
        float(s1["com_x"]) - float(s0["com_x"]),
        float(s1["com_y"]) - float(s0["com_y"]),
    )
    post_states = rft["states"][t_settle_common + 1 : cfg.assay_steps + 1]
    mean_abs_bend_post = (
        float(sum(float(s["mean_abs_bend"]) for s in post_states) / len(post_states))
        if post_states
        else 0.0
    )
    hinge_intervals_post = sum(1 for s in post_states if int(s["hinges"]) > 0)
    base.update(
        {
            "status": "ok",
            "failure_reason": None,
            "rft_disp": float(rft_disp),
            "mean_abs_bend_post": float(mean_abs_bend_post),
            "hinge_intervals_post": int(hinge_intervals_post),
        }
    )
    return base


def _combine_pair_status(ev_status: str, def_status: str) -> str:
    for st in ("failed", "unexpected_reproduce", "extinct", "unsettled_development"):
        if ev_status == st or def_status == st:
            return st
    return "ok"


def run_dual_tank_assay_for_pair(
    *,
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    cfg: MultiNicheLongRunConfig,
    genome_hash: str | None = None,
    tank_a_default_cache: dict[str, tuple[dict, dict]] | None = None,
    tank_b_default_cache: dict[str, dict] | None = None,
    tank_a_evolved_cache: dict[tuple[str, str], tuple[dict, dict]] | None = None,
    tank_b_evolved_cache: dict[tuple[str, str], dict] | None = None,
) -> dict:
    """Run Tank A (unfed RFT + isotropic + reset) and Tank B (fed RFT + reset) for one pair."""
    g_hash = (
        genome_hash
        if genome_hash is not None
        else hashlib.sha256(
            json.dumps(genome.to_dict(), sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
    )
    i_hash = interpreter_genome.canonical_hash()
    is_default = interpreter_genome == _DEFAULT_INTERP_15

    res_a = cfg.make_tank_a_resource_config()
    cost_a = cfg.make_tank_a_cost_config()
    death_a = cfg.make_tank_a_death_config()
    res_b = cfg.make_tank_b_resource_config()
    cost_b = cfg.make_tank_b_cost_config()
    death_b = cfg.make_tank_b_death_config()
    sep = cfg.make_assay_separation_config()

    def _run_tank_a(interp: InterpreterGenome) -> tuple[dict, dict]:
        rft = _run_single_isolated_tank_interp(
            genome,
            interp,
            cfg=cfg,  # type: ignore[arg-type]
            bond_normal_drag=cfg.bond_normal_drag,
            homogeneous_tissue=False,
            axial_only=False,
            resource_config=res_a,
            initial_energy=cfg.assay_initial_energy,
            energy_max=cfg.assay_initial_energy,
            cost_config=cost_a,
            death_config=death_a,
            separation_config=sep,
            bond_energy_transfer_rate=0.0,
            deadline=time.monotonic() + cfg.assay_timeout_seconds,
        )
        iso = _run_single_isolated_tank_interp(
            genome,
            interp,
            cfg=cfg,  # type: ignore[arg-type]
            bond_normal_drag=0.0,
            homogeneous_tissue=False,
            axial_only=False,
            resource_config=res_a,
            initial_energy=cfg.assay_initial_energy,
            energy_max=cfg.assay_initial_energy,
            cost_config=cost_a,
            death_config=death_a,
            separation_config=sep,
            bond_energy_transfer_rate=0.0,
            deadline=time.monotonic() + cfg.assay_timeout_seconds,
        )
        return rft, iso

    def _run_tank_b(interp: InterpreterGenome) -> dict:
        return _run_single_isolated_tank_interp(
            genome,
            interp,
            cfg=cfg,  # type: ignore[arg-type]
            bond_normal_drag=cfg.bond_normal_drag,
            homogeneous_tissue=False,
            axial_only=False,
            resource_config=res_b,
            initial_energy=cfg.evo_initial_energy,
            energy_max=cfg.evo_energy_max,
            cost_config=cost_b,
            death_config=death_b,
            separation_config=sep,
            bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
            deadline=time.monotonic() + cfg.assay_timeout_seconds,
        )

    # Default Tank A & Tank B arms (cached by genome_hash)
    if tank_a_default_cache is not None and g_hash in tank_a_default_cache:
        def_a_rft, def_a_iso = tank_a_default_cache[g_hash]
    else:
        def_a_rft, def_a_iso = _run_tank_a(_DEFAULT_INTERP_15)
        if tank_a_default_cache is not None:
            tank_a_default_cache[g_hash] = (def_a_rft, def_a_iso)

    if tank_b_default_cache is not None and g_hash in tank_b_default_cache:
        def_b_rft = tank_b_default_cache[g_hash]
    else:
        def_b_rft = _run_tank_b(_DEFAULT_INTERP_15)
        if tank_b_default_cache is not None:
            tank_b_default_cache[g_hash] = def_b_rft

    # Evolved arms (identity shortcut when interp == default)
    if is_default:
        ev_a_rft, ev_a_iso = def_a_rft, def_a_iso
        ev_b_rft = def_b_rft
    else:
        pair_key = (g_hash, i_hash)
        if tank_a_evolved_cache is not None and pair_key in tank_a_evolved_cache:
            ev_a_rft, ev_a_iso = tank_a_evolved_cache[pair_key]
        else:
            ev_a_rft, ev_a_iso = _run_tank_a(interpreter_genome)
            if tank_a_evolved_cache is not None:
                tank_a_evolved_cache[pair_key] = (ev_a_rft, ev_a_iso)

        if tank_b_evolved_cache is not None and pair_key in tank_b_evolved_cache:
            ev_b_rft = tank_b_evolved_cache[pair_key]
        else:
            ev_b_rft = _run_tank_b(interpreter_genome)
            if tank_b_evolved_cache is not None:
                tank_b_evolved_cache[pair_key] = ev_b_rft

    t_settle_a = max(
        int(ev_a_rft["last_topo_step"]),
        int(ev_a_iso["last_topo_step"]),
        int(def_a_rft["last_topo_step"]),
        int(def_a_iso["last_topo_step"]),
    )
    eval_ev_a = _evaluate_tank_a_arm(
        ev_a_rft, ev_a_iso, t_settle_common=t_settle_a, cfg=cfg
    )
    eval_def_a = _evaluate_tank_a_arm(
        def_a_rft, def_a_iso, t_settle_common=t_settle_a, cfg=cfg
    )
    status_a = _combine_pair_status(eval_ev_a["status"], eval_def_a["status"])
    obs_a = set(eval_ev_a["observed_profiles"]) | set(eval_def_a["observed_profiles"])
    expr_a, diff_a, exp_slots_a, unexp_slots_a = _classify_slot_expression(
        interpreter_genome,
        observed_profiles=obs_a,
        homogeneous_tissue=False,
        axial_only=False,
    )
    delta_rft_disp_a = (
        float(eval_ev_a["rft_disp"] - eval_def_a["rft_disp"])
        if (eval_ev_a["rft_disp"] is not None and eval_def_a["rft_disp"] is not None)
        else None
    )
    delta_bend_a = float(eval_ev_a["mean_abs_bend"] - eval_def_a["mean_abs_bend"])
    if (
        eval_ev_a["mean_abs_bend_post"] is not None
        and eval_def_a["mean_abs_bend_post"] is not None
    ):
        delta_bend_a_post: float | None = float(
            eval_ev_a["mean_abs_bend_post"] - eval_def_a["mean_abs_bend_post"]
        )
    else:
        delta_bend_a_post = None

    t_settle_b = max(
        int(ev_b_rft["last_topo_step"]),
        int(def_b_rft["last_topo_step"]),
    )
    eval_ev_b = _evaluate_tank_b_arm(ev_b_rft, t_settle_common=t_settle_b, cfg=cfg)
    eval_def_b = _evaluate_tank_b_arm(def_b_rft, t_settle_common=t_settle_b, cfg=cfg)
    status_b = _combine_pair_status(eval_ev_b["status"], eval_def_b["status"])
    obs_b = set(eval_ev_b["observed_profiles"]) | set(eval_def_b["observed_profiles"])
    expr_b, diff_b, exp_slots_b, unexp_slots_b = _classify_slot_expression(
        interpreter_genome,
        observed_profiles=obs_b,
        homogeneous_tissue=False,
        axial_only=False,
    )
    delta_rft_disp_b = (
        float(eval_ev_b["rft_disp"] - eval_def_b["rft_disp"])
        if (eval_ev_b["rft_disp"] is not None and eval_def_b["rft_disp"] is not None)
        else None
    )

    return {
        "genome_hash": g_hash,
        "interpreter_hash": i_hash,
        "is_default_interpreter": bool(is_default),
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
            "delta_dev_non_stem_cells": int(
                eval_ev_a["dev_non_stem_cells"] - eval_def_a["dev_non_stem_cells"]
            ),
            "delta_mean_abs_bend": delta_bend_a,
            "delta_mean_abs_bend_post": delta_bend_a_post,
        },
        "tank_b": {
            "status": status_b,
            "expression_class": expr_b,
            "differing_slots": diff_b,
            "expressed_slots": exp_slots_b,
            "unexpressed_slots": unexp_slots_b,
            "evolved": eval_ev_b,
            "default": eval_def_b,
            "delta_rft_disp": delta_rft_disp_b,
            "delta_dev_cells": int(eval_ev_b["dev_cells"] - eval_def_b["dev_cells"]),
            "delta_peak_cells": int(eval_ev_b["peak_cells"] - eval_def_b["peak_cells"]),
            "delta_dev_hinges": int(eval_ev_b["dev_hinges"] - eval_def_b["dev_hinges"]),
            "delta_dev_non_stem_cells": int(
                eval_ev_b["dev_non_stem_cells"] - eval_def_b["dev_non_stem_cells"]
            ),
            "delta_mean_abs_bend": float(
                eval_ev_b["mean_abs_bend"] - eval_def_b["mean_abs_bend"]
            ),
        },
    }


def evaluate_suite_acceptance(
    *,
    expected_pairs: Sequence[tuple[str, int]],
    run_records: Sequence[dict],
    condition_drift_stats: dict[str, dict],
    evolution_steps: int,
) -> dict:
    """Strict suite acceptance gate: zero silent skips or fallbacks."""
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
            if cname == "single_resource_coevolution":
                if float(rec.get("cumulative_intake_b", 0.0)) != 0.0:
                    run_reasons.append(
                        f"single_resource cumulative_intake_b={rec.get('cumulative_intake_b')}"
                    )
                if int(rec.get("type1_parent_births", 0)) != 0:
                    run_reasons.append(
                        f"single_resource type1_parent_births={rec.get('type1_parent_births')}"
                    )
                if int(rec.get("metabolism_1_to_0", 0)) != 0:
                    run_reasons.append(
                        f"single_resource metabolism_1_to_0={rec.get('metabolism_1_to_0')}"
                    )

        if run_reasons:
            failures.append(
                {"condition": cname, "seed": int(seed), "reasons": run_reasons}
            )
        else:
            verified_keys.append((cname, int(seed)))

    condition_drift_gates: dict[str, dict] = {}
    for cname, dstat in condition_drift_stats.items():
        surv = int(dstat.get("surviving_agents", 0))
        eval_pairs = int(dstat.get("evaluated_pairs", 0))
        max_res = dstat.get("max_residual")
        if surv == 0:
            d_status = "no_survivors"
        elif eval_pairs == 0:
            d_status = "not_evaluated"
            failures.append(
                {
                    "condition": cname,
                    "seed": None,
                    "reasons": [
                        f"analytical_drift_status=not_evaluated (surviving_agents={surv}, evaluated_pairs=0)"
                    ],
                }
            )
        elif (
            max_res is None
            or not math.isfinite(float(max_res))
            or float(max_res) > _DRIFT_TOL
        ):
            d_status = "failed"
            failures.append(
                {
                    "condition": cname,
                    "seed": None,
                    "reasons": [f"analytical_drift_residual={max_res!r} > {_DRIFT_TOL}"],
                }
            )
        else:
            d_status = "passed"
        condition_drift_gates[cname] = {
            "status": d_status,
            "surviving_agents": surv,
            "evaluated_pairs": eval_pairs,
            "max_residual": None if max_res is None else float(max_res),
        }

    return {
        "passed": len(failures) == 0 and len(verified_keys) == len(expected_pairs),
        "expected_runs": len(expected_pairs),
        "verified_runs": len(verified_keys),
        "failed_runs": len(expected_pairs) - len(verified_keys),
        "verified_keys": [[c, s] for c, s in verified_keys],
        "condition_drift_gates": condition_drift_gates,
        "failures": failures,
    }


def evaluate_pilot_gate(
    *,
    run_record: dict,
    acceptance: dict,
    analysis_elapsed_seconds: float,
    expected_steps: int,
) -> dict:
    """Evaluate all Stage-0 Pilot Gate criteria strictly."""
    reasons: list[str] = []
    if not acceptance.get("passed", False):
        reasons.append("suite acceptance gate failed")
    if run_record.get("status") != "completed":
        reasons.append(f"status={run_record.get('status')!r}")
    if run_record.get("completed_intervals") != int(expected_steps):
        reasons.append(
            f"completed_intervals={run_record.get('completed_intervals')} != {expected_steps}"
        )
    if run_record.get("replay_exact_match") is not True:
        reasons.append(f"replay_exact_match={run_record.get('replay_exact_match')!r}")
    if bool(run_record.get("extinct", True)):
        reasons.append("pilot went extinct")

    elapsed = run_record.get("elapsed_seconds")
    replay_elapsed = run_record.get("replay_elapsed_seconds")
    if elapsed is None or float(elapsed) > 150.0:
        reasons.append(f"elapsed_seconds={elapsed!r} > 150.0")
    if replay_elapsed is None or float(replay_elapsed) > 150.0:
        reasons.append(f"replay_elapsed_seconds={replay_elapsed!r} > 150.0")

    res_err = run_record.get("max_resource_conservation_error")
    cell_err = run_record.get("max_cell_energy_conservation_error")
    if (
        res_err is None
        or not math.isfinite(float(res_err))
        or float(res_err) > _PILOT_CONSERVATION_TOL
    ):
        reasons.append(
            f"max_resource_conservation_error={res_err!r} > {_PILOT_CONSERVATION_TOL}"
        )
    if (
        cell_err is None
        or not math.isfinite(float(cell_err))
        or float(cell_err) > _PILOT_CONSERVATION_TOL
    ):
        reasons.append(
            f"max_cell_energy_conservation_error={cell_err!r} > {_PILOT_CONSERVATION_TOL}"
        )

    extrap_assay_min = float(analysis_elapsed_seconds) * 18.0 / 60.0
    if extrap_assay_min > 20.0:
        reasons.append(
            f"extrapolated_18_run_assay_minutes={extrap_assay_min:.2f} > 20.0"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "elapsed_seconds": None if elapsed is None else float(elapsed),
        "replay_elapsed_seconds": (
            None if replay_elapsed is None else float(replay_elapsed)
        ),
        "analysis_elapsed_seconds": float(analysis_elapsed_seconds),
        "extrapolated_18_run_assay_minutes": float(extrap_assay_min),
        "max_resource_conservation_error": (
            None if res_err is None else float(res_err)
        ),
        "max_cell_energy_conservation_error": (
            None if cell_err is None else float(cell_err)
        ),
        "peak_cells": int(run_record.get("max_cells_observed", 0)),
        "total_births": int(run_record.get("agent_births", 0)),
        "disk_usage_bytes": run_record.get("disk_usage_bytes", {}),
    }


def _collect_disk_usage(run_dir: Path) -> dict[str, int]:
    files = (
        "events_lifecycle.json",
        "events_summary.json",
        "lineage.json",
        "final_snapshot.json",
        "final_genomes.json",
        "metrics.csv",
        "metrics.npz",
        "metadata.json",
    )
    usage: dict[str, int] = {}
    for name in files:
        p = run_dir / name
        usage[name] = int(p.stat().st_size) if p.is_file() else 0
    total = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
    usage["total_dir_bytes"] = int(total)
    return usage


def _read_metrics_csv(metrics_path: Path) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {}
    with metrics_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return series
        for col in reader.fieldnames:
            series[col] = []
        for row in reader:
            for col in reader.fieldnames:
                series[col].append(float(row[col]))
    return series


def _load_and_validate_final_genomes(
    run_dir: Path, *, expected_active_agents: int | None
) -> tuple[bool, str | None, list[dict]]:
    fg_path = run_dir / "final_genomes.json"
    if not fg_path.is_file():
        return False, "missing_final_genomes", []
    try:
        rows = json.loads(fg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable_final_genomes: {exc}", []
    if not isinstance(rows, list):
        return False, "invalid_final_genomes_format", []
    if expected_active_agents is not None and len(rows) != int(expected_active_agents):
        return (
            False,
            f"final_genomes_count_mismatch ({len(rows)} != {expected_active_agents})",
            [],
        )
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or "genome" not in row:
            return False, f"missing_genome_at_index_{idx}", []
        if "interpreter_genome" not in row or row["interpreter_genome"] is None:
            return False, f"missing_interpreter_genome_at_index_{idx}", []
        try:
            CPPNGenome.from_dict(row["genome"])
            InterpreterGenome.from_dict(row["interpreter_genome"])
        except Exception as exc:
            return False, f"invalid_genome_entry_{idx}: {exc}", []
    return True, None, rows


def _weighted_mean(values_and_weights: Sequence[tuple[float | None, int]]) -> float | None:
    num = 0.0
    den = 0
    for val, w in values_and_weights:
        if val is not None and math.isfinite(float(val)) and w > 0:
            num += float(val) * int(w)
            den += int(w)
    if den == 0:
        return None
    return float(num / den)


def _summarize_tank_records(
    pair_entries: Sequence[dict], *, tank_key: str, weight_field: str
) -> dict:
    status_counts = {st: 0 for st in _ASSAY_STATUSES}
    weighted_status_counts = {st: 0 for st in _ASSAY_STATUSES}
    for entry in pair_entries:
        w = int(entry[weight_field])
        if w <= 0:
            continue
        st = str(entry[tank_key]["status"])
        status_counts[st] = status_counts.get(st, 0) + 1
        weighted_status_counts[st] = weighted_status_counts.get(st, 0) + w

    ok_entries = [
        e for e in pair_entries if int(e[weight_field]) > 0 and e[tank_key]["status"] == "ok"
    ]
    alive_completed = [
        e
        for e in pair_entries
        if int(e[weight_field]) > 0
        and e[tank_key]["status"] in ("ok", "unsettled_development")
    ]

    def _agg(subset: Sequence[dict]) -> dict:
        weights = [int(e[weight_field]) for e in subset]
        ev = [e[tank_key]["evolved"] for e in subset]
        out: dict[str, object] = {
            "unique_pairs": len(subset),
            "weighted_agents": int(sum(weights)),
            "mean_dev_cells": _weighted_mean(
                [(x["dev_cells"], w) for x, w in zip(ev, weights)]
            ),
            "mean_peak_cells": _weighted_mean(
                [(x["peak_cells"], w) for x, w in zip(ev, weights)]
            ),
            "mean_dev_hinges": _weighted_mean(
                [(x["dev_hinges"], w) for x, w in zip(ev, weights)]
            ),
            "mean_dev_non_stem_cells": _weighted_mean(
                [(x["dev_non_stem_cells"], w) for x, w in zip(ev, weights)]
            ),
            "frac_with_non_stem": _weighted_mean(
                [(1.0 if x["dev_non_stem_cells"] > 0 else 0.0, w) for x, w in zip(ev, weights)]
            ),
            "frac_multicell_3plus": _weighted_mean(
                [(1.0 if x["dev_cells"] >= 3 else 0.0, w) for x, w in zip(ev, weights)]
            ),
            "mean_cell_deaths": _weighted_mean(
                [(x["cell_deaths"], w) for x, w in zip(ev, weights)]
            ),
            "mean_abs_bend": _weighted_mean(
                [(x["mean_abs_bend"], w) for x, w in zip(ev, weights)]
            ),
            "hit_cell_cap_rate": _weighted_mean(
                [(1.0 if x["hit_cell_cap"] else 0.0, w) for x, w in zip(ev, weights)]
            ),
            "hit_bud_energy_limit_rate": _weighted_mean(
                [
                    (1.0 if x["hit_bud_energy_limit"] else 0.0, w)
                    for x, w in zip(ev, weights)
                ]
            ),
            "mean_delta_dev_cells": _weighted_mean(
                [(e[tank_key]["delta_dev_cells"], w) for e, w in zip(subset, weights)]
            ),
            "mean_delta_dev_non_stem_cells": _weighted_mean(
                [
                    (e[tank_key]["delta_dev_non_stem_cells"], w)
                    for e, w in zip(subset, weights)
                ]
            ),
            "mean_delta_mean_abs_bend": _weighted_mean(
                [
                    (e[tank_key]["delta_mean_abs_bend"], w)
                    for e, w in zip(subset, weights)
                ]
            ),
            "mean_rft_disp": _weighted_mean(
                [(x["rft_disp"], w) for x, w in zip(ev, weights)]
            ),
            "max_rft_disp": (
                max((float(x["rft_disp"]) for x in ev if x["rft_disp"] is not None), default=None)
            ),
            "mean_delta_rft_disp": _weighted_mean(
                [(e[tank_key]["delta_rft_disp"], w) for e, w in zip(subset, weights)]
            ),
        }
        if tank_key == "tank_a":
            residuals = [
                float(x["iso_analytical_residual"])
                for x in ev
                if x["iso_analytical_residual"] is not None
            ]
            out["max_iso_analytical_residual"] = max(residuals) if residuals else None
        return out

    return {
        "status_counts_unique": status_counts,
        "status_counts_weighted": weighted_status_counts,
        "ok_summary": _agg(ok_entries),
        "completed_alive_summary": _agg(alive_completed),
    }


def _compute_arm_bundle_raw(
    genome_dict: dict,
    interpreter_genome_dict: dict,
    cfg: MultiNicheLongRunConfig,
) -> dict:
    """Compute the 3 deterministic isolated tanks (Tank A RFT+iso, Tank B RFT) for one (genome, interp)."""
    genome = CPPNGenome.from_dict(genome_dict)
    interp = InterpreterGenome.from_dict(interpreter_genome_dict)
    res_a = cfg.make_tank_a_resource_config()
    cost_a = cfg.make_tank_a_cost_config()
    death_a = cfg.make_tank_a_death_config()
    res_b = cfg.make_tank_b_resource_config()
    cost_b = cfg.make_tank_b_cost_config()
    death_b = cfg.make_tank_b_death_config()
    sep = cfg.make_assay_separation_config()

    tank_a_rft = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        resource_config=res_a,
        initial_energy=cfg.assay_initial_energy,
        energy_max=cfg.assay_initial_energy,
        cost_config=cost_a,
        death_config=death_a,
        separation_config=sep,
        bond_energy_transfer_rate=0.0,
        deadline=time.monotonic() + cfg.assay_timeout_seconds,
    )
    tank_a_iso = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=0.0,
        homogeneous_tissue=False,
        axial_only=False,
        resource_config=res_a,
        initial_energy=cfg.assay_initial_energy,
        energy_max=cfg.assay_initial_energy,
        cost_config=cost_a,
        death_config=death_a,
        separation_config=sep,
        bond_energy_transfer_rate=0.0,
        deadline=time.monotonic() + cfg.assay_timeout_seconds,
    )
    tank_b_rft = _run_single_isolated_tank_interp(
        genome,
        interp,
        cfg=cfg,  # type: ignore[arg-type]
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        resource_config=res_b,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        cost_config=cost_b,
        death_config=death_b,
        separation_config=sep,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        deadline=time.monotonic() + cfg.assay_timeout_seconds,
    )
    return {
        "tank_a_rft": tank_a_rft,
        "tank_a_iso": tank_a_iso,
        "tank_b_rft": tank_b_rft,
    }


def _run_assay_chunk_worker(chunk_payload: dict, out_dir: Path) -> None:
    """Top-level worker entry for Windows Job Object-contained parallel assay chunks."""
    cfg = MultiNicheLongRunConfig.from_dict(chunk_payload["config"])
    results: dict[str, dict] = {}
    for item in chunk_payload["items"]:
        key_str = f"{item['genome_hash']}:{item['interpreter_hash']}"
        results[key_str] = _compute_arm_bundle_raw(
            item["genome"], item["interpreter_genome"], cfg
        )
    ensure_dir(out_dir)
    _write_json(out_dir / "chunk_results.json", results)


def _precompute_assay_arms_parallel(
    *,
    arm_items: Sequence[dict],
    cfg: MultiNicheLongRunConfig,
    assay_workers: int,
    tank_a_def_cache: dict[str, tuple[dict, dict]],
    tank_b_def_cache: dict[str, dict],
    tank_a_ev_cache: dict[tuple[str, str], tuple[dict, dict]],
    tank_b_ev_cache: dict[tuple[str, str], dict],
) -> None:
    """Precompute all unique (genome_hash, interpreter_hash) tank bundles across contained workers."""
    if not arm_items or assay_workers <= 1:
        return
    ordered_items = sorted(
        arm_items,
        key=lambda x: (str(x["genome_hash"]), str(x["interpreter_hash"])),
    )
    n_chunks = min(len(ordered_items), max(assay_workers, assay_workers * 6))
    # Round-robin partitioning spreads large 32-cell and small 1-cell genomes evenly across chunks.
    chunks = [ordered_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()

    with tempfile.TemporaryDirectory(prefix="slice1_assay_chunks_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        tasks: list[SuiteTrialTask] = []
        chunk_dirs: list[Path] = []
        for idx, chunk in enumerate(chunks):
            cdir = tmp_root / f"chunk_{idx:03d}"
            chunk_dirs.append(cdir)
            payload = {"config": cfg_dict, "items": chunk}
            per_chunk_timeout = max(
                60.0, len(chunk) * 3.0 * float(cfg.assay_timeout_seconds)
            )
            tasks.append(
                SuiteTrialTask(
                    label=f"assay_chunk_{idx:03d}({len(chunk)}_arms)",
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
            600.0, len(ordered_items) * 3.0 * float(cfg.assay_timeout_seconds)
        )
        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.shared_lifecycle.multiniche_longrun_evolution",
            worker_func="_run_assay_chunk_worker",
            manifest=worker_manifest,
            manifest_path=tmp_root / "assay_pool_manifest.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=suite_timeout,
            max_workers=int(assay_workers),
        )
        for cdir in chunk_dirs:
            res_map = json.loads((cdir / "chunk_results.json").read_text(encoding="utf-8"))
            for key_str, bundle in res_map.items():
                g_hash, i_hash = key_str.split(":", 1)
                if i_hash == _DEFAULT_INTERP_HASH:
                    tank_a_def_cache[g_hash] = (bundle["tank_a_rft"], bundle["tank_a_iso"])
                    tank_b_def_cache[g_hash] = bundle["tank_b_rft"]
                else:
                    tank_a_ev_cache[(g_hash, i_hash)] = (
                        bundle["tank_a_rft"],
                        bundle["tank_a_iso"],
                    )
                    tank_b_ev_cache[(g_hash, i_hash)] = bundle["tank_b_rft"]


def _plot_comparison_figure(
    *,
    out_path: Path,
    cfg: MultiNicheLongRunConfig,
    n_actual_seeds: int,
    conditions_meta: Sequence[dict],
    condition_summaries: dict[str, dict],
    series_by_condition: dict[str, list[dict[str, list[float]]]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    fig.suptitle(
        f"Strategy D Ecology Track Slice 1 ({cfg.evolution_steps} intervals, "
        f"max_cells={cfg.max_cells}, n_seeds={int(n_actual_seeds)})",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Total cells & Type 1 cells median + IQR over time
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
        t1_mat = np.asarray([s["type1_cells"][:min_len] for s in slist], dtype=float)
        c25, c50, c75 = np.percentile(cells_mat, [25, 50, 75], axis=0)
        t50 = np.median(t1_mat, axis=0)
        ax1.plot(x, c50, color=color, linewidth=1.6, label=f"{label} (total)")
        ax1.fill_between(x, c25, c75, color=color, alpha=0.15)
        ax1.plot(
            x,
            t50,
            color=color,
            linewidth=1.1,
            linestyle="--",
            label=f"{label} (Type 1)",
        )
    if not has_ts:
        ax1.text(0.5, 0.5, "No verified runs", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("1. Population & 2-Trophic Dynamics (Median / IQR)")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Cells")
    ax1.grid(alpha=0.25)
    if has_ts:
        ax1.legend(fontsize=7.5, loc="best")

    # Panel 2: Rarefied diversity (k) & 27-locus niche Hamming divergence
    ax2 = axes[0, 1]
    cnames = [cm["name"] for cm in conditions_meta]
    short_labels = [cm["label"].replace(" ", "\n") for cm in conditions_meta]
    x_pos = np.arange(len(cnames), dtype=float)
    width = 0.24
    g_meds = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("rarefied_unique_genomes", {}).get("median") or 0.0)
        for c in cnames
    ]
    i_meds = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("rarefied_unique_interpreters", {}).get("median") or 0.0)
        for c in cnames
    ]
    h_meds = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("hamming_between_t0_t1", {}).get("median") or 0.0)
        for c in cnames
    ]
    ax2.bar(x_pos - width, g_meds, width, label=f"Rarefied genomes (k={cfg.rarefaction_depth})", color="#4c78a8")
    ax2.bar(x_pos, i_meds, width, label=f"Rarefied interps (k={cfg.rarefaction_depth})", color="#f58518")
    ax2.bar(x_pos + width, h_meds, width, label="Between-niche Hamming (27 loci)", color="#54a24b")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=8)
    ax2.set_title("2. Rarefied Diversity & Niche Interpreter Divergence")
    ax2.set_ylabel("Per-seed median")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="best")

    # Panel 3: Tank B Ecology-Matched Re-Developed Morphology
    ax3 = axes[1, 0]
    tb_cells = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("tank_b_mean_dev_cells", {}).get("median") or 0.0)
        for c in cnames
    ]
    tb_hinges = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("tank_b_mean_dev_hinges", {}).get("median") or 0.0)
        for c in cnames
    ]
    tb_nonstem = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("tank_b_mean_dev_non_stem_cells", {}).get("median") or 0.0)
        for c in cnames
    ]
    ax3.bar(x_pos - width, tb_cells, width, label="Tank B dev_cells", color="#1f77b4")
    ax3.bar(x_pos, tb_hinges, width, label="Tank B dev_hinges", color="#9467bd")
    ax3.bar(x_pos + width, tb_nonstem, width, label="Tank B non-stem cells", color="#d62728")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=8)
    ax3.set_title("3. Tank B Fed Re-Development Morphology (Per-Seed Median)")
    ax3.set_ylabel("Weighted mean count")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=7.5, loc="best")

    # Panel 4: Tank A RFT Propulsion & Operable Sensing Reachability
    ax4 = axes[1, 1]
    env_dir = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("frac_direct_env_sensing_full", {}).get("median") or 0.0)
        for c in cnames
    ]
    env_med = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("frac_mediated_env_sensing_full", {}).get("median") or 0.0)
        for c in cnames
    ]
    ene_med = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("frac_mediated_energy_sensing_full", {}).get("median") or 0.0)
        for c in cnames
    ]
    ta_disp = [
        (condition_summaries.get(c, {}).get("per_seed_medians", {})
         .get("tank_a_mean_rft_disp", {}).get("median") or 0.0)
        for c in cnames
    ]
    w4 = 0.20
    ax4.bar(x_pos - 1.5 * w4, env_dir, w4, label="Direct env {18..20}", color="#17becf")
    ax4.bar(x_pos - 0.5 * w4, env_med, w4, label="State-med env {18..20}", color="#1f77b4")
    ax4.bar(x_pos + 0.5 * w4, ene_med, w4, label="State-med energy {21}", color="#bcbd22")
    ax4.bar(x_pos + 1.5 * w4, ta_disp, w4, label="Tank A RFT disp", color="#e377c2")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(short_labels, fontsize=8)
    ax4.set_title("4. Operable Sensing Reach & Tank A RFT Propulsion")
    ax4.set_ylabel("Fraction / displacement")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(fontsize=7.5, loc="best")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_med_iqr(stat: dict | None, digits: int = 2) -> str:
    if not stat or stat.get("median") is None:
        return "N/A"
    return f"{stat['median']:.{digits}f} (IQR {stat['iqr']:.{digits}f}, n={stat['n']})"


def _write_readme(
    *,
    out_path: Path,
    cfg: MultiNicheLongRunConfig,
    actual_seeds: Sequence[int],
    summary: dict,
    conditions_meta: Sequence[dict],
) -> None:
    acc = summary["acceptance"]
    lines = [
        "# Strategy D Ecology Track — Slice 1: Multi-Niche Long-Run Evolution",
        "",
        "## Experiment Contract & Causal Boundary",
        "",
        f"- **Budget:** `{cfg.evolution_steps}` control intervals x `{len(actual_seeds)}` seeds (`{list(actual_seeds)}`) x `{len(conditions_meta)}` conditions, `max_cells={cfg.max_cells}`, `timeout_seconds={cfg.timeout_seconds}`.",
        f"- **Structural mutation ceiling:** `max_hidden={cfg.structural_mutation_config.max_hidden}`, `max_connections={cfg.structural_mutation_config.max_connections}`, `split_prob={cfg.structural_mutation_config.split_prob}`, `add_prob={cfg.structural_mutation_config.add_prob}`.",
        "- **Causal claim boundary:** 2-trophic cross-feeding (including recycled metabolic energy via Pool B and metabolic-flip load in the `excretion=0.0` control) over a shared dynamic-soil arena.",
        f"- **Tank B contract:** Uniform `{cfg.assay_tank_b_grid_size}x{cfg.assay_tank_b_grid_size}` fed grid (`±{0.5 * cfg.assay_tank_b_grid_size * cfg.evo_cell_size:.1f}` world units); isolated re-development disables `reproduce` (`reproduce_min_energy=1e9`), so Tank B uses `max_age={cfg.assay_tank_b_max_age}` with `kill_at_zero_energy=True` over `assay_steps={cfg.assay_steps}` while all ecology runs keep `max_age={cfg.evo_max_age}` verbatim.",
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
    if "pilot_gate" in summary and summary["pilot_gate"] is not None:
        pg = summary["pilot_gate"]
        lines.extend(
            [
                "",
                "## Stage-0 Pilot Gate",
                "",
                f"- **Passed:** `{pg['passed']}`",
                f"- **Main / Replay elapsed:** `{pg['elapsed_seconds']}` s / `{pg['replay_elapsed_seconds']}` s (limit <= 150.0 s)",
                f"- **Analysis elapsed / 18-run extrapolated:** `{pg['analysis_elapsed_seconds']:.2f}` s / `{pg['extrapolated_18_run_assay_minutes']:.2f}` min (limit <= 20.0 min)",
                f"- **Conservation errors (res / cell):** `{pg['max_resource_conservation_error']}` / `{pg['max_cell_energy_conservation_error']}` (limit <= 5e-10)",
                f"- **Peak cells / Total births:** `{pg['peak_cells']}` / `{pg['total_births']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Per-Condition Summary (Per-Seed Medians & IQRs)",
            "",
            "| Condition | Verified | Coexistence int. | Final T0 / T1 agents | Rarefied genomes (k="
            + str(cfg.rarefaction_depth)
            + ") | Rarefied interps | Hamming between T0-T1 | Tank B dev_cells | Tank B non-stem | Tank A RFT disp | Env sensing (direct / med.) | Max-conn cap frac |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        lines.append(
            f"| `{cname}` | {cd['verified_runs']} "
            f"| {_fmt_med_iqr(ps['coexistence_intervals'], 1)} "
            f"| {_fmt_med_iqr(ps['final_type0_agents'], 1)} / {_fmt_med_iqr(ps['final_type1_agents'], 1)} "
            f"| {_fmt_med_iqr(ps['rarefied_unique_genomes'], 2)} "
            f"| {_fmt_med_iqr(ps['rarefied_unique_interpreters'], 2)} "
            f"| {_fmt_med_iqr(ps['hamming_between_t0_t1'], 2)} "
            f"| {_fmt_med_iqr(ps['tank_b_mean_dev_cells'], 2)} "
            f"| {_fmt_med_iqr(ps['tank_b_mean_dev_non_stem_cells'], 2)} "
            f"| {_fmt_med_iqr(ps['tank_a_mean_rft_disp'], 4)} "
            f"| {_fmt_med_iqr(ps['frac_direct_env_sensing_full'], 3)} / {_fmt_med_iqr(ps['frac_mediated_env_sensing_full'], 3)} "
            f"| {_fmt_med_iqr(ps['final_max_connections_cap_fraction'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `suite_manifest.json`: expected `(condition, seed)` pairs and config provenance",
            "- `suite_summary.json`: acceptance gate, per-run records, and per-condition statistics",
            "- `developmental_assays.json`: Tank A and Tank B paired assay summaries per verified run",
            "- `multiniche_longrun_comparison.png`: 4-panel comparison figure",
            "- `runs/<condition>/seed_<k>/`: per-run `run_record.json`, `events_lifecycle.json`, `events_summary.json`, `metrics.csv`, `lineage.json`, `final_snapshot.json`, `final_genomes.json`, `metadata.json`",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def analyze_multiniche_longrun_suite(
    *,
    suite_dir: Path,
    analysis_out_dir: Path | None = None,
    assay_workers: int = 1,
    assay_tank_b_grid_size_override: int | None = None,
) -> dict:
    """Strictly validate all manifest-expected runs and compute audits, stats, assays, and figure."""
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
    cfg = MultiNicheLongRunConfig.from_dict(manifest["config"])
    if grid_override is not None:
        cfg = replace(cfg, assay_tank_b_grid_size=grid_override)
    conditions_meta = list(manifest["conditions"])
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

    # Shared deterministic caches across all verified runs
    tank_a_def_cache: dict[str, tuple[dict, dict]] = {}
    tank_b_def_cache: dict[str, dict] = {}
    tank_a_ev_cache: dict[tuple[str, str], tuple[dict, dict]] = {}
    tank_b_ev_cache: dict[tuple[str, str], dict] = {}

    loaded_records: list[dict] = []
    final_genomes_by_key: dict[tuple[str, int], list[dict]] = {}
    series_by_key: dict[tuple[str, int], dict[str, list[float]]] = {}
    run_dirs_by_key: dict[tuple[str, int], Path] = {}

    for entry in expected_entries:
        cname = str(entry["condition"])
        seed = int(entry["seed"])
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
                }
            )
            continue

        rec = dict(rec)
        rec["condition"] = cname
        rec["seed"] = seed
        fg_ok, fg_err, fg_rows = _load_and_validate_final_genomes(
            run_dir,
            expected_active_agents=(
                int(rec["final_active_agents"])
                if "final_active_agents" in rec and rec["final_active_agents"] is not None
                else None
            ),
        )
        metrics_path = run_dir / "metrics.csv"
        if fg_ok and not metrics_path.is_file():
            fg_ok = False
            fg_err = "missing_metrics_csv"
        rec["final_genomes_valid"] = fg_ok
        rec["final_genomes_error"] = fg_err
        loaded_records.append(rec)
        if fg_ok:
            final_genomes_by_key[(cname, seed)] = fg_rows
            series_by_key[(cname, seed)] = _read_metrics_csv(metrics_path)

    # First-pass verification (pre-drift) so failing/unverified runs are strictly excluded from assays.
    pre_acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_drift_stats={},
        evolution_steps=cfg.evolution_steps,
    )
    verified_key_set = {(c, int(s)) for c, s in pre_acceptance["verified_keys"]}

    # When assay_workers > 1, precompute all unique (genome_hash, interpreter_hash) tank
    # bundles in parallel across contained workers, then reuse identical parent aggregation.
    if workers_int > 1 and verified_key_set:
        default_interp_dict = _DEFAULT_INTERP_15.to_dict()
        unique_arms: dict[tuple[str, str], dict] = {}
        for cname, seed in expected_pairs:
            if (cname, seed) not in verified_key_set:
                continue
            for row in final_genomes_by_key[(cname, seed)]:
                g_hash = str(row["genome_hash"])
                g_dict = row["genome"]
                i_dict = row["interpreter_genome"]
                i_hash = InterpreterGenome.from_dict(i_dict).canonical_hash()
                def_key = (g_hash, _DEFAULT_INTERP_HASH)
                if def_key not in unique_arms:
                    unique_arms[def_key] = {
                        "genome_hash": g_hash,
                        "interpreter_hash": _DEFAULT_INTERP_HASH,
                        "genome": g_dict,
                        "interpreter_genome": default_interp_dict,
                    }
                ev_key = (g_hash, i_hash)
                if ev_key not in unique_arms:
                    unique_arms[ev_key] = {
                        "genome_hash": g_hash,
                        "interpreter_hash": i_hash,
                        "genome": g_dict,
                        "interpreter_genome": i_dict,
                    }
        print(
            f"Precomputing {len(unique_arms)} unique assay arm bundles across "
            f"{workers_int} contained workers (Tank B {cfg.assay_tank_b_grid_size}x{cfg.assay_tank_b_grid_size})...",
            flush=True,
        )
        _precompute_assay_arms_parallel(
            arm_items=list(unique_arms.values()),
            cfg=cfg,
            assay_workers=workers_int,
            tank_a_def_cache=tank_a_def_cache,
            tank_b_def_cache=tank_b_def_cache,
            tank_a_ev_cache=tank_a_ev_cache,
            tank_b_ev_cache=tank_b_ev_cache,
        )

    per_run_analysis: dict[str, dict] = {}
    all_assays_payload: dict[str, dict] = {}
    condition_drift_stats: dict[str, dict] = {
        cm["name"]: {
            "surviving_agents": 0,
            "evaluated_pairs": 0,
            "max_residual": None,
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
        rec = records_by_key[(cname, seed)]
        fg_rows = final_genomes_by_key[(cname, seed)]
        series = series_by_key[(cname, seed)]
        series_by_condition[cname].append(series)

        # Max-cells cap-hit rate from metrics.csv
        cells_series = series.get("cells", [])
        cap_hits = sum(1 for v in cells_series if v >= float(cfg.max_cells))
        cap_hit_rate = float(cap_hits / len(cells_series)) if cells_series else 0.0

        # Structural ceiling metrics & rarefaction & niche Hamming
        max_conn_cap = int(cfg.structural_mutation_config.max_connections)
        max_hid_cap = int(cfg.structural_mutation_config.max_hidden)
        n_surv = len(fg_rows)
        conn_cap_count = 0
        hid_cap_count = 0
        genome_hashes: list[str] = []
        interp_hashes: list[str] = []
        pair_labels: list[str] = []
        t0_interps: list[InterpreterGenome] = []
        t1_interps: list[InterpreterGenome] = []

        # Deduplicate (genome_hash, interpreter_hash) keeping exact per-metabolism_type multiplicity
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
            mt = int(row.get("metabolism_type", 0))
            genome_hashes.append(g_hash)
            interp_hashes.append(i_hash)
            pair_labels.append(f"{g_hash}:{i_hash}")
            if mt == 0:
                t0_interps.append(interp)
            else:
                t1_interps.append(interp)

            pkey = (g_hash, i_hash)
            if pkey not in grouped:
                grouped[pkey] = {
                    "genome_hash": g_hash,
                    "interpreter_hash": i_hash,
                    "genome_dict": g_dict,
                    "interpreter_dict": i_dict,
                    "weight_total": 0,
                    "weight_t0": 0,
                    "weight_t1": 0,
                }
            grouped[pkey]["weight_total"] += 1
            if mt == 0:
                grouped[pkey]["weight_t0"] += 1
            else:
                grouped[pkey]["weight_t1"] += 1

        hamming = compute_niche_interpreter_hamming(t0_interps, t1_interps)
        rare_g = exact_rarefied_unique_count(genome_hashes, depth=cfg.rarefaction_depth)
        rare_i = exact_rarefied_unique_count(interp_hashes, depth=cfg.rarefaction_depth)
        rare_p = exact_rarefied_unique_count(pair_labels, depth=cfg.rarefaction_depth)

        # Dual-tank assays + operable sensing reachability (full and Tank-B observed_profiles)
        pair_assay_entries: list[dict] = []
        for pkey in sorted(grouped.keys()):
            g_item = grouped[pkey]
            genome_obj = CPPNGenome.from_dict(g_item["genome_dict"])
            interp_obj = InterpreterGenome.from_dict(g_item["interpreter_dict"])
            assay = run_dual_tank_assay_for_pair(
                genome=genome_obj,
                interpreter_genome=interp_obj,
                cfg=cfg,
                genome_hash=g_item["genome_hash"],
                tank_a_default_cache=tank_a_def_cache,
                tank_b_default_cache=tank_b_def_cache,
                tank_a_evolved_cache=tank_a_ev_cache,
                tank_b_evolved_cache=tank_b_ev_cache,
            )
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
                "weight_t0": int(g_item["weight_t0"]),
                "weight_t1": int(g_item["weight_t1"]),
                "audit_full": audit_full,
                "audit_tank_b_observed": audit_tb_obs,
                "tank_a": assay["tank_a"],
                "tank_b": assay["tank_b"],
            }
            pair_assay_entries.append(pair_entry)

        # Update per-condition analytical isotropic drift stats from Tank A
        dstat = condition_drift_stats[cname]
        dstat["surviving_agents"] += n_surv
        for pe in pair_assay_entries:
            if pe["tank_a"]["status"] == "ok":
                res_ev = pe["tank_a"]["evolved"]["iso_analytical_residual"]
                res_def = pe["tank_a"]["default"]["iso_analytical_residual"]
                if res_ev is not None and res_def is not None:
                    dstat["evaluated_pairs"] += 1
                    pair_max = max(float(res_ev), float(res_def))
                    if dstat["max_residual"] is None or pair_max > dstat["max_residual"]:
                        dstat["max_residual"] = pair_max

        def _weighted_audit_frac(audit_key: str, field_name: str, w_field: str) -> float | None:
            return _weighted_mean(
                [
                    (1.0 if pe[audit_key][field_name] else 0.0, int(pe[w_field]))
                    for pe in pair_assay_entries
                ]
            )

        tank_a_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_a", weight_field="weight_total"
        )
        tank_a_t0 = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_a", weight_field="weight_t0"
        )
        tank_a_t1 = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_a", weight_field="weight_t1"
        )
        tank_b_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_b", weight_field="weight_total"
        )
        tank_b_t0 = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_b", weight_field="weight_t0"
        )
        tank_b_t1 = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_b", weight_field="weight_t1"
        )

        run_assay_doc = {
            "condition": cname,
            "seed": seed,
            "surviving_agents": n_surv,
            "unique_pairs": len(pair_assay_entries),
            "tank_a": {"all": tank_a_all, "type0": tank_a_t0, "type1": tank_a_t1},
            "tank_b": {"all": tank_b_all, "type0": tank_b_t0, "type1": tank_b_t1},
            "pairs": pair_assay_entries,
        }
        # Persist per-run assay record
        assay_target = (
            run_dirs_by_key[(cname, seed)] / "developmental_assay.json"
            if analysis_out_dir is None
            else target_dir / "assays" / cname / f"seed_{seed}.json"
        )
        ensure_dir(assay_target.parent)
        _write_json(assay_target, run_assay_doc)

        run_key_str = f"{cname}/seed_{seed}"
        all_assays_payload[run_key_str] = run_assay_doc
        per_run_analysis[run_key_str] = {
            "condition": cname,
            "seed": seed,
            "completed_intervals": int(rec["completed_intervals"]),
            "extinct": bool(rec["extinct"]),
            "agent_births": int(rec["agent_births"]),
            "max_generation": int(rec["max_generation"]),
            "max_cells_observed": int(rec["max_cells_observed"]),
            "max_cells_cap_hit_intervals": int(cap_hits),
            "max_cells_cap_hit_rate": float(cap_hit_rate),
            "final_cells": int(rec["final_cells"]),
            "final_active_agents": int(rec["final_active_agents"]),
            "final_type0_agents": int(rec["final_type0_agents"]),
            "final_type1_agents": int(rec["final_type1_agents"]),
            "coexistence_intervals": int(rec["coexistence_intervals"]),
            "final_coexistence": bool(rec["final_coexistence"]),
            "type1_births": int(rec["type1_births"]),
            "type1_parent_births": int(rec["type1_parent_births"]),
            "metabolism_0_to_1": int(rec["metabolism_0_to_1"]),
            "metabolism_1_to_0": int(rec["metabolism_1_to_0"]),
            "cumulative_intake_a": float(rec["cumulative_intake_a"]),
            "cumulative_intake_b": float(rec["cumulative_intake_b"]),
            "cumulative_byproduct_excreted": float(rec["cumulative_byproduct_excreted"]),
            "final_mean_fertility": float(rec["final_mean_fertility"]),
            "peak_max_fertility_observed": float(rec["peak_max_fertility_observed"]),
            "lowest_min_fertility_observed": float(rec["lowest_min_fertility_observed"]),
            "hinge_intervals": int(rec.get("hinge_intervals", 0)),
            "multicellular3_intervals": int(rec.get("multicellular3_intervals", 0)),
            "non_stem_cell_intervals": int(rec.get("non_stem_cell_intervals", 0)),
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
            "interpreter_mutations_total": int(rec.get("interpreter_mutations_total", 0)),
            "unique_genome_hashes_final": int(rec["unique_genome_hashes_final"]),
            "unique_interpreter_hashes_final": int(
                rec.get("unique_interpreter_hashes_final", len(set(interp_hashes)))
            ),
            "rarefied_unique_genomes": rare_g,
            "rarefied_unique_interpreters": rare_i,
            "rarefied_unique_pairs": rare_p,
            "hamming_within_t0": hamming["within_t0"],
            "hamming_within_t1": hamming["within_t1"],
            "hamming_between_t0_t1": hamming["between_t0_t1"],
            "frac_direct_env_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_env_sensing_reach", "weight_total"
            ),
            "frac_mediated_env_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_env_sensing_reach", "weight_total"
            ),
            "frac_direct_energy_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_energy_sensing_reach", "weight_total"
            ),
            "frac_mediated_energy_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_energy_sensing_reach", "weight_total"
            ),
            "frac_direct_env_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "direct_env_sensing_reach", "weight_total"
            ),
            "frac_mediated_env_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed",
                "state_mediated_env_sensing_reach",
                "weight_total",
            ),
            "frac_direct_energy_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "direct_energy_sensing_reach", "weight_total"
            ),
            "frac_mediated_energy_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed",
                "state_mediated_energy_sensing_reach",
                "weight_total",
            ),
            "frac_operable_bend_active_full": _weighted_audit_frac(
                "audit_full", "operable_bend_active", "weight_total"
            ),
            "frac_operable_bend_dynamic_full": _weighted_audit_frac(
                "audit_full", "operable_bend_dynamic", "weight_total"
            ),
            "frac_operable_logits_active_full": _weighted_audit_frac(
                "audit_full", "operable_logits_active", "weight_total"
            ),
            "frac_operable_bend_dynamic_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "operable_bend_dynamic", "weight_total"
            ),
            "tank_a_status_counts_unique": tank_a_all["status_counts_unique"],
            "tank_a_status_counts_weighted": tank_a_all["status_counts_weighted"],
            "tank_a_mean_rft_disp": tank_a_all["ok_summary"]["mean_rft_disp"],
            "tank_a_max_rft_disp": tank_a_all["ok_summary"]["max_rft_disp"],
            "tank_a_mean_delta_rft_disp": tank_a_all["ok_summary"]["mean_delta_rft_disp"],
            "tank_a_t0_mean_rft_disp": tank_a_t0["ok_summary"]["mean_rft_disp"],
            "tank_a_t1_mean_rft_disp": tank_a_t1["ok_summary"]["mean_rft_disp"],
            "tank_a_mean_dev_cells": tank_a_all["completed_alive_summary"]["mean_dev_cells"],
            "tank_a_hit_bud_energy_limit_rate": tank_a_all["completed_alive_summary"][
                "hit_bud_energy_limit_rate"
            ],
            "tank_b_status_counts_unique": tank_b_all["status_counts_unique"],
            "tank_b_status_counts_weighted": tank_b_all["status_counts_weighted"],
            "tank_b_mean_dev_cells": tank_b_all["completed_alive_summary"]["mean_dev_cells"],
            "tank_b_mean_peak_cells": tank_b_all["completed_alive_summary"]["mean_peak_cells"],
            "tank_b_mean_dev_hinges": tank_b_all["completed_alive_summary"]["mean_dev_hinges"],
            "tank_b_mean_dev_non_stem_cells": tank_b_all["completed_alive_summary"][
                "mean_dev_non_stem_cells"
            ],
            "tank_b_frac_with_non_stem": tank_b_all["completed_alive_summary"][
                "frac_with_non_stem"
            ],
            "tank_b_mean_abs_bend": tank_b_all["completed_alive_summary"]["mean_abs_bend"],
            "tank_b_mean_delta_dev_cells": tank_b_all["completed_alive_summary"][
                "mean_delta_dev_cells"
            ],
            "tank_b_mean_delta_dev_non_stem_cells": tank_b_all["completed_alive_summary"][
                "mean_delta_dev_non_stem_cells"
            ],
            "tank_b_mean_delta_mean_abs_bend": tank_b_all["completed_alive_summary"][
                "mean_delta_mean_abs_bend"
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
            "tank_b_t0_mean_dev_cells": tank_b_t0["completed_alive_summary"]["mean_dev_cells"],
            "tank_b_t1_mean_dev_cells": tank_b_t1["completed_alive_summary"]["mean_dev_cells"],
            "tank_b_t0_mean_dev_hinges": tank_b_t0["completed_alive_summary"]["mean_dev_hinges"],
            "tank_b_t1_mean_dev_hinges": tank_b_t1["completed_alive_summary"]["mean_dev_hinges"],
            "tank_b_t0_mean_dev_non_stem_cells": tank_b_t0["completed_alive_summary"][
                "mean_dev_non_stem_cells"
            ],
            "tank_b_t1_mean_dev_non_stem_cells": tank_b_t1["completed_alive_summary"][
                "mean_dev_non_stem_cells"
            ],
        }

    acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_drift_stats=condition_drift_stats,
        evolution_steps=cfg.evolution_steps,
    )

    # Condition-level per-seed summaries (strictly from verified runs only)
    metric_keys_for_medians = (
        "agent_births",
        "max_generation",
        "max_cells_observed",
        "max_cells_cap_hit_rate",
        "final_cells",
        "final_active_agents",
        "final_type0_agents",
        "final_type1_agents",
        "coexistence_intervals",
        "type1_births",
        "type1_parent_births",
        "cumulative_intake_a",
        "cumulative_intake_b",
        "hinge_intervals",
        "multicellular3_intervals",
        "non_stem_cell_intervals",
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
        "hamming_within_t0",
        "hamming_within_t1",
        "hamming_between_t0_t1",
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
        "tank_a_t0_mean_rft_disp",
        "tank_a_t1_mean_rft_disp",
        "tank_a_mean_dev_cells",
        "tank_a_hit_bud_energy_limit_rate",
        "tank_b_mean_dev_cells",
        "tank_b_mean_peak_cells",
        "tank_b_mean_dev_hinges",
        "tank_b_mean_dev_non_stem_cells",
        "tank_b_frac_with_non_stem",
        "tank_b_mean_abs_bend",
        "tank_b_mean_delta_dev_cells",
        "tank_b_mean_delta_dev_non_stem_cells",
        "tank_b_mean_delta_mean_abs_bend",
        "tank_b_hit_cell_cap_rate",
        "tank_b_max_abs_coord",
        "tank_b_t0_mean_dev_cells",
        "tank_b_t1_mean_dev_cells",
        "tank_b_t0_mean_dev_hinges",
        "tank_b_t1_mean_dev_hinges",
        "tank_b_t0_mean_dev_non_stem_cells",
        "tank_b_t1_mean_dev_non_stem_cells",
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
        dgate = acceptance["condition_drift_gates"][cname]
        conditions_summary[cname] = {
            "expected_runs": len(c_expected),
            "verified_runs": len(c_verified),
            "surviving_runs": sum(1 for r in c_verified if not r["extinct"]),
            "final_coexistence_runs": sum(
                1 for r in c_verified if r["final_coexistence"]
            ),
            "rarefaction_depth": int(cfg.rarefaction_depth),
            "rarefaction_eligible_runs": sum(
                1 for r in c_verified if r["rarefied_unique_genomes"] is not None
            ),
            "analytical_drift_status": dgate["status"],
            "analytical_drift_evaluated_pairs": int(dgate["evaluated_pairs"]),
            "analytical_drift_max_residual": dgate["max_residual"],
            "tank_a_status_counts_unique": tank_a_status_totals,
            "tank_b_status_counts_unique": tank_b_status_totals,
            "per_seed_medians": per_seed_medians,
            "per_seed_runs": c_verified,
        }

    analysis_elapsed = time.monotonic() - analysis_start
    pilot_gate: dict | None = None
    if manifest.get("mode") == "pilot" and loaded_records:
        pilot_gate = evaluate_pilot_gate(
            run_record=loaded_records[0],
            acceptance=acceptance,
            analysis_elapsed_seconds=analysis_elapsed,
            expected_steps=cfg.evolution_steps,
        )

    summary = {
        "schema_version": 1,
        "mode": manifest.get("mode", "suite"),
        "causal_claim_boundary": (
            "2-trophic cross-feeding (including recycled metabolic energy via Pool B "
            "and metabolic-flip load in the excretion=0.0 control) over a shared "
            "dynamic-soil arena"
        ),
        "config": cfg.to_dict(),
        "acceptance": acceptance,
        "pilot_gate": pilot_gate,
        "conditions": conditions_summary,
        "assay_workers": int(workers_int),
        "analysis_elapsed_seconds": float(analysis_elapsed),
        "source_hashes": manifest.get("source_hashes", {}),
        "git": manifest.get("git", {}),
    }

    _write_json(target_dir / "suite_summary.json", summary)
    _write_json(target_dir / "developmental_assays.json", all_assays_payload)
    _plot_comparison_figure(
        out_path=target_dir / "multiniche_longrun_comparison.png",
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


def run_multiniche_longrun_suite(
    *,
    cfg: MultiNicheLongRunConfig,
    out_dir: Path,
    pilot: bool = False,
    assay_workers: int = 1,
) -> dict:
    """Run the Slice 1 multi-niche long-run suite (or 1-seed Stage-0 pilot) + analysis."""
    workers_int = _require_pos_int(assay_workers, "assay_workers")
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty output directory: {out_path}"
        )
    ensure_dir(out_path)

    active_conditions = (
        (MULTINICHE_CONDITIONS[0],) if pilot else MULTINICHE_CONDITIONS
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
    cost_cfg = cfg.make_evo_cost_config()
    death_cfg = cfg.make_evo_death_config()
    total_runs = len(expected_runs)
    run_idx = 0

    for cond in active_conditions:
        res_cfg = cfg.make_evo_resource_config(
            excretion_fraction=(
                cfg.byproduct_excretion_fraction
                if cond.excretion_fraction > 0.0
                else 0.0
            )
        )
        interp_prob = (
            cfg.interpreter_slot_mutation_prob if cond.interpreter_mutation else 0.0
        )
        for seed in active_seeds:
            run_idx += 1
            run_dir = out_path / "runs" / cond.name / f"seed_{seed}"
            print(
                f"[{run_idx}/{total_runs}] Starting {cond.name} seed={seed} "
                f"(steps={cfg.evolution_steps}, max_cells={cfg.max_cells})...",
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
                    homogeneous_tissue=False,
                    axial_only=False,
                    initial_metabolism_type=0,
                    metabolism_mutation_prob=cfg.metabolism_mutation_prob,
                    interpreter_genome=InterpreterGenome.default(
                        raw_size=15, include_reproduce=True
                    ),
                    interpreter_slot_mutation_prob=interp_prob,
                    save_final_genomes=True,
                    purpose=(
                        "Strategy D Ecology Track Slice 1: 2-trophic cross-feeding "
                        "(including recycled Pool-B energy and metabolic-flip load in "
                        "excretion=0.0 control) over a dynamic-soil arena with "
                        "3-tissue bending + InterpreterGenome co-evolution"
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
                f"cells={rec.get('final_cells')} T0={rec.get('final_type0_agents')} "
                f"T1={rec.get('final_type1_agents')}",
                flush=True,
            )

    print("Running post-hoc audits, dual-tank assays, and plotting...", flush=True)
    summary = analyze_multiniche_longrun_suite(
        suite_dir=out_path,
        assay_workers=workers_int,
    )
    print(
        f"Done. acceptance.passed={summary['acceptance']['passed']} "
        f"(analysis_elapsed={summary['analysis_elapsed_seconds']:.2f}s, "
        f"assay_workers={workers_int})",
        flush=True,
    )
    if summary.get("pilot_gate") is not None:
        pg = summary["pilot_gate"]
        print(
            f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
            f"extrap_18_assay={pg['extrapolated_18_run_assay_minutes']:.2f}min",
            flush=True,
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strategy D Ecology Track Slice 1: multi-niche long-run co-evolution."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run Stage-0 1-seed pilot (multiniche_coevolution, seed=0) and check pilot gate.",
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
    parser.add_argument("--evolution-steps", type=int, default=2500)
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
        summary = analyze_multiniche_longrun_suite(
            suite_dir=args.out_dir,
            analysis_out_dir=args.analysis_out_dir,
            assay_workers=args.assay_workers,
            assay_tank_b_grid_size_override=args.assay_tank_b_grid_size,
        )
        print(
            f"Analyze-only done. acceptance.passed={summary['acceptance']['passed']} "
            f"(analysis_elapsed={summary['analysis_elapsed_seconds']:.2f}s, "
            f"assay_workers={args.assay_workers})",
            flush=True,
        )
        if summary.get("pilot_gate") is not None:
            pg = summary["pilot_gate"]
            print(
                f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
                f"extrap_18_assay={pg['extrapolated_18_run_assay_minutes']:.2f}min",
                flush=True,
            )
        return 0 if summary["acceptance"]["passed"] else 1

    assay_min_post = (
        args.assay_min_post_dev_steps
        if args.assay_min_post_dev_steps is not None
        else min(50, max(1, args.assay_steps // 2))
    )
    cfg = MultiNicheLongRunConfig(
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
    summary = run_multiniche_longrun_suite(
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
