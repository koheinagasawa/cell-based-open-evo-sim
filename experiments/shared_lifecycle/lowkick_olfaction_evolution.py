"""Strategy D (Two-Track Hybrid) — Ecology Track, Slice 4 Revised (Option 2):
`11x11` Dynamic Soil Mosaic x `speed=0.80` x Amplified Weight-Scale
(`weight_std=0.4`, `add_weight_range=3.0`) 3-Condition Causal Olfaction Audit.

Note on revision from initial Slice 4 Option A pilot (`outputs/lowkick_olfaction_slice4_pilot_s0`):
  - The initial `speed=0.35` pilot failed Stage-0 Pilot Gate because both low-kick
    seed-0 runs (`lowkick_zero_wired` and `lowkick_zero_wired_ablated`) went extinct
    under natal soil depletion + ~70% birth_overlap crowding, while surviving `speed=0.80`
    at 2,000 intervals exceeded per-run/analysis timing gates.
  - Revised Option 2 keeps the `11x11` dynamic soil mosaic + `evo_max_age=100` +
    amplified weight-scale background fixed at `SeparationConfig(1.5, 0.80)` across
    3 conditions x 6 seeds (`0..5`) x `1,500` intervals = `18` runs (Stage-2 `400`
    intervals, max `144` arms across 6 workers), and explicitly reports BOTH all-6-seed
    (`0..5`) AND out-of-sample holdout-5-seed (`1..5`) summaries to prevent seed-0
    selection bias.

Shared fixed background regime across all 3 Part B conditions:
  - `11x11` arena (`regen_per_interval=0.55`) with dynamic `SoilFertilityConfig`
    (`initial=1.0, baseline=1.0, min=0.35, max=2.0, corpse_gain=0.45,
    harvest_depletion=0.02, relaxation=0.01`), `evo_max_age=100`,
    `SeparationConfig(distance=1.5, speed=0.80)`, passive excretion plume
    (`ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)`, `intake_b == 0.0`),
    capability maintenance costs (`CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)`),
    and amplified mutation scale (`weight_std=0.4`, `bias_std=0.1`, `add_weight_range=3.0`).
  - Part A: Reused hand-built mechanism proof (`handbuilt_plume_avoiding_genome`,
    500 intervals, ON vs ABLATED vs NO_EXCRETION flag-integrity parity) evaluated
    under Slice 4 Option 2's `11x11` dynamic soil mosaic + `speed=0.80`.
  - Part B: 3 conditions x 6 seeds (`0..5`) x `1,500` intervals = `18` runs:
      1. `soil_zero_wired_on`: zero-wired founder (15 edges), `zero_byproduct_inputs=False`
      2. `soil_zero_wired_ablated`: zero-wired founder (15 edges), `zero_byproduct_inputs=True`
      3. `soil_unwired_on`: unwired founder (11 edges), `zero_byproduct_inputs=False`
  - Post-hoc analysis:
      * Effective wiring audit after `strip_zero_weight_edges` (excluding `|w| <= 1e-12`
        and dead-end branches without a live directed path to `output_ids`),
        4-state seeded edge classification (`negative`, `positive`, `zero`, `absent`),
        and exact lineage provenance (`seeded` intact / split-chain vs `de_novo`).
      * Primary functional metric: conditional functional chemotaxis response
        (`probe_functional_chemotaxis`) with recurrent `state[0..3]` rollout,
        benchmarked against `soil_zero_wired_ablated` neutral drift.
      * Condition-matched Tank A & Tank B isolated assays (paired interpreter reset).
      * Stage-2 multi-perturbation causal olfaction ablation (`400` intervals, 3 deterministic
        initial-condition perturbations) on ON conditions (`soil_zero_wired_on`, `soil_unwired_on`).
      * Dual reporting: All seeds (`0..5`) + Holdout seeds (`1..5`).
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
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
from experiments.shared_lifecycle.capability_cost_evolution import (
    BODY_PLAN_CATEGORIES,
    _canonical_cost_config_hash,
    _energy_cost_config_from_dict,
    classify_insitu_agents_from_snapshot,
    compute_body_plan_interpreter_hamming,
    summarize_tank_b_body_plans,
    verify_maintenance_accounting,
)
from experiments.shared_lifecycle.chemical_plume_evolution import (
    STAGE2_CLASSIFICATIONS,
    ChemicalPlumeEvolutionConfig,
    _CONSERVATION_TOL,
    _PILOT_CONSERVATION_TOL,
    _canonical_byproduct_config_hash,
    _compute_spatial_spread_from_snapshot,
    _compute_stage2_arm_raw,
    _compute_tank_a_arm_raw,
    _compute_tank_b_arm_raw,
    _read_birth_overlap_stats,
    _source_hashes as _slice3_source_hashes,
    classify_stage2_ablation,
    evaluate_suite_acceptance,
    handbuilt_plume_avoiding_genome,
    minimal_hinged_bending_founder_25in,
    run_dual_tank_assay_for_pair,
    run_part_a_mechanism_proof,
    select_stage2_representatives,
)
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.multiniche_longrun_evolution import (
    _ASSAY_STATUSES,
    _DEFAULT_INTERP_15,
    _DEFAULT_INTERP_HASH,
    _collect_disk_usage,
    _fmt_med_iqr,
    _load_and_validate_final_genomes,
    _read_metrics_csv,
    _require_finite_real,
    _require_pos_int,
    _summarize_tank_records,
    _weighted_mean,
    audit_operable_sensing_and_wiring,
    exact_rarefied_unique_count,
    interpreter_hamming_distance,
    summarize_values,
)
from simulation.bending_organism import BendingOrganismInterpreter
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import (
    BYPRODUCT_INPUT_SIZE,
    BYPRODUCT_SENSING_INPUT_IDS,
    ResourceGridConfig,
    SeparationConfig,
    SoilFertilityConfig,
)

_ZERO_WEIGHT_TOL = 1e-12
_META_FLOAT_TOL = 1e-12

_BASE_FOUNDER_25IN = minimal_hinged_bending_founder_25in()
_SEEDED_BUD_EDGES: tuple[tuple[int, int], ...] = (
    (23, int(_BASE_FOUNDER_25IN.output_ids[5])),  # (23, 30): chem_gx -> bud_dx
    (24, int(_BASE_FOUNDER_25IN.output_ids[6])),  # (24, 31): chem_gy -> bud_dy
)
_SEEDED_REPRO_EDGES: tuple[tuple[int, int], ...] = (
    (23, int(_BASE_FOUNDER_25IN.output_ids[9])),   # (23, 34): chem_gx -> repro_dx
    (24, int(_BASE_FOUNDER_25IN.output_ids[10])),  # (24, 35): chem_gy -> repro_dy
)
_SEEDED_GRAD_EDGES: tuple[tuple[int, int], ...] = (
    *_SEEDED_BUD_EDGES,
    *_SEEDED_REPRO_EDGES,
)
_SEEDED_GRAD_EDGES_SET: frozenset[tuple[int, int]] = frozenset(_SEEDED_GRAD_EDGES)

SEEDED_EDGE_STATES: tuple[str, ...] = ("negative", "positive", "zero", "absent")

_PROBE_GRADIENTS: tuple[tuple[float, float], ...] = (
    (0.2, 0.0),
    (-0.2, 0.0),
    (0.0, 0.2),
    (0.0, -0.2),
)
_PROBE_BURN_IN = 15
_PROBE_MEASURE_STEPS = 20

PILOT_CONDITION_NAMES: tuple[str, ...] = (
    "soil_zero_wired_on",
    "soil_zero_wired_ablated",
)

STAGE2_ELIGIBLE_CONDITIONS: tuple[str, ...] = (
    "soil_zero_wired_on",
    "soil_unwired_on",
)


def zero_wired_founder_25in() -> CPPNGenome:
    """25->15 founder with 4 zero-weight seeded chemical-gradient edges (15 connections total)."""
    base = minimal_hinged_bending_founder_25in()
    seeded_conns = tuple(ConnectionGene(src, dst, 0.0) for src, dst in _SEEDED_GRAD_EDGES)
    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=base.nodes,
        connections=base.connections + seeded_conns,
        output_ids=base.output_ids,
    )


def founder_for_kind(founder_kind: str) -> tuple[CPPNGenome, str]:
    """Return (founder_genome, canonical_metadata_founder_kind) for a condition's founder_kind."""
    if founder_kind == "zero_wired":
        return zero_wired_founder_25in(), "zero_wired_founder_25in"
    if founder_kind == "unwired":
        return minimal_hinged_bending_founder_25in(), "minimal_hinged_bending_founder_25in"
    raise ValueError(f"unsupported founder_kind: {founder_kind!r}")


@dataclass(frozen=True)
class LowKickCondition:
    name: str
    founder_kind: str
    zero_byproduct_inputs: bool
    label: str
    color: str
    use_capability_cost: bool = True
    homogeneous_tissue: bool = False
    axial_only: bool = False

    def __post_init__(self) -> None:
        if self.founder_kind not in ("zero_wired", "unwired"):
            raise ValueError(
                f"founder_kind must be 'zero_wired' or 'unwired', got {self.founder_kind!r}"
            )
        if not isinstance(self.zero_byproduct_inputs, bool):
            raise ValueError("zero_byproduct_inputs must be a boolean")


LOWKICK_OLFACTION_CONDITIONS: tuple[LowKickCondition, ...] = (
    LowKickCondition(
        name="soil_zero_wired_on",
        founder_kind="zero_wired",
        zero_byproduct_inputs=False,
        label="Soil Zero-Wired ON",
        color="#1f77b4",
    ),
    LowKickCondition(
        name="soil_zero_wired_ablated",
        founder_kind="zero_wired",
        zero_byproduct_inputs=True,
        label="Soil Zero-Wired Ablated",
        color="#ff7f0e",
    ),
    LowKickCondition(
        name="soil_unwired_on",
        founder_kind="unwired",
        zero_byproduct_inputs=False,
        label="Soil Unwired ON",
        color="#2ca02c",
    ),
)

_CONDITION_BY_NAME: dict[str, LowKickCondition] = {
    c.name: c for c in LOWKICK_OLFACTION_CONDITIONS
}


@dataclass(frozen=True)
class LowKickOlfactionConfig(ChemicalPlumeEvolutionConfig):
    """Single-source configuration for Strategy D Ecology Track Slice 4 Revised (Option 2)."""

    # Evolution & Stage-2 budgets (Option 2)
    evolution_steps: int = 1500
    stage2_steps: int = 400

    # Expanded 11x11 arena with dynamic soil fertility mosaic & extended lifespan
    evo_width: int = 11
    evo_height: int = 11
    evo_regen_per_interval: float = 0.55
    evo_max_age: int = 100

    # Single source of truth for separation kick (speed=0.80 across Part A, Part B, Stage-2)
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.80)
    )

    # Amplified weight-scale mutation regime (keeping bias_std=0.1 and add_prob=0.10)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(
            weight_probability=0.2,
            bias_probability=0.2,
            activation_probability=0.05,
            weight_std=0.4,
            bias_std=0.1,
        )
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(
            split_prob=0.10,
            add_prob=0.10,
            max_hidden=12,
            max_connections=36,
            add_weight_range=3.0,
        )
    )

    # Slice 4 additions (no dual-ownership fields)
    soil_fertility_config: SoilFertilityConfig = field(
        default_factory=lambda: SoilFertilityConfig(
            initial_fertility=1.0,
            baseline_fertility=1.0,
            min_fertility=0.35,
            max_fertility=2.0,
            corpse_fertility_gain=0.45,
            harvest_depletion_rate=0.02,
            relaxation_rate=0.01,
        )
    )
    pilot_max_cells_cap_hit_rate: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.soil_fertility_config, SoilFertilityConfig):
            raise ValueError("soil_fertility_config must be a SoilFertilityConfig")
        cap_rate = _require_finite_real(
            self.pilot_max_cells_cap_hit_rate, "pilot_max_cells_cap_hit_rate"
        )
        if cap_rate > 1.0:
            raise ValueError("pilot_max_cells_cap_hit_rate must be in [0, 1]")
        super().__post_init__()
        self.make_evo_resource_config()

    def make_evo_resource_config(
        self,
        *,
        excretion_fraction: float | None = None,
        resource_initial_fill: float | None = None,
    ) -> ResourceGridConfig:
        return replace(
            super().make_evo_resource_config(
                excretion_fraction=excretion_fraction,
                resource_initial_fill=resource_initial_fill,
            ),
            soil_fertility=self.soil_fertility_config,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LowKickOlfactionConfig:
        kwargs = dict(data)
        raw_sf = kwargs.get("soil_fertility_config")
        if not isinstance(raw_sf, Mapping):
            raise ValueError("soil_fertility_config must be a mapping")
        kwargs["soil_fertility_config"] = SoilFertilityConfig(**raw_sf)  # type: ignore[arg-type]
        return super().from_dict(kwargs)  # type: ignore[return-value]


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_slice3_source_hashes(root))
    rel = "experiments/shared_lifecycle/lowkick_olfaction_evolution.py"
    hashes[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    return hashes


# ---------------------------------------------------------------------------
# Zero-weight edge stripping, dead-end pruning, provenance & functional probe
# ---------------------------------------------------------------------------


def strip_zero_weight_edges(
    genome_dict: Mapping[str, object],
    *,
    tol: float = _ZERO_WEIGHT_TOL,
) -> dict:
    """Return a copy of genome_dict excluding disabled/zero-weight edges and dead-end branches.

    A dead-end edge is any remaining non-zero edge whose target node has no directed path
    through remaining non-zero edges to any node in `output_ids`. This prevents a split of a
    zero-weight seeded edge (`src -> h (w=1)` + `h -> out (w=0)`) from leaving a dead-end
    `src -> h` edge counted as active byproduct wiring.
    """
    raw_conns = genome_dict.get("connections", [])
    assert isinstance(raw_conns, Sequence)
    active: list[dict] = [
        dict(c)
        for c in raw_conns
        if c.get("enabled", True) and abs(float(c["weight"])) > float(tol)
    ]

    output_set = {int(x) for x in genome_dict["output_ids"]}  # type: ignore[union-attr]
    rev_adj: dict[int, list[int]] = {}
    for c in active:
        rev_adj.setdefault(int(c["target"]), []).append(int(c["source"]))

    live_nodes: set[int] = set(output_set)
    queue: deque[int] = deque(output_set)
    while queue:
        cur = queue.popleft()
        for src in rev_adj.get(cur, ()):
            if src not in live_nodes:
                live_nodes.add(src)
                queue.append(src)

    pruned = [c for c in active if int(c["target"]) in live_nodes]
    result = dict(genome_dict)
    result["nodes"] = [dict(n) for n in genome_dict.get("nodes", [])]  # type: ignore[union-attr]
    result["output_ids"] = [int(x) for x in genome_dict["output_ids"]]  # type: ignore[union-attr]
    result["connections"] = pruned
    return result


def select_effective_stage2_representatives(
    final_genomes_rows: Sequence[Mapping[str, object]],
    *,
    max_lineages: int = 2,
) -> list[dict]:
    """Select Stage-2 representatives using zero-weight/dead-end-stripped genomes,
    then resolve each selected representative back to its original unstripped genome."""
    orig_by_pair: dict[tuple[str, str], tuple[dict, dict]] = {}
    stripped_rows: list[dict] = []
    for row in final_genomes_rows:
        g_dict = row["genome"]
        i_dict = row["interpreter_genome"]
        assert isinstance(g_dict, dict) and isinstance(i_dict, dict)
        g_hash = str(row["genome_hash"])
        i_hash = InterpreterGenome.from_dict(i_dict).canonical_hash()
        orig_by_pair.setdefault((g_hash, i_hash), (g_dict, i_dict))
        stripped_row = dict(row)
        stripped_row["genome"] = strip_zero_weight_edges(g_dict)
        stripped_rows.append(stripped_row)

    selected = select_stage2_representatives(stripped_rows, max_lineages=max_lineages)
    resolved: list[dict] = []
    for rep in selected:
        pkey = (str(rep["genome_hash"]), str(rep["interpreter_hash"]))
        orig_g, orig_i = orig_by_pair[pkey]
        resolved.append(
            {
                **rep,
                "genome": orig_g,
                "interpreter_genome": orig_i,
            }
        )
    return resolved


def apply_structural_mutation_to_provenance(
    parent_origins: Mapping[tuple[int, int], str],
    structural_mutation: Mapping[str, object] | None,
) -> dict[tuple[int, int], str]:
    """Advance per-edge provenance across one agent_birth structural_mutation record."""
    cur = dict(parent_origins)
    if not isinstance(structural_mutation, Mapping) or not bool(
        structural_mutation.get("applied", False)
    ):
        return cur
    op = str(structural_mutation.get("operation", "none"))
    ch = structural_mutation.get("change")
    if not isinstance(ch, Mapping):
        return cur
    if op == "split":
        rem = (int(ch["removed"]["source"]), int(ch["removed"]["target"]))
        inc = (int(ch["incoming"]["source"]), int(ch["incoming"]["target"]))
        out = (int(ch["outgoing"]["source"]), int(ch["outgoing"]["target"]))
        parent_tag = cur.pop(rem, "unknown")
        cur[inc] = parent_tag
        cur[out] = parent_tag
    elif op == "add":
        added = (int(ch["source"]), int(ch["target"]))
        cur[added] = "de_novo"
    return cur


def build_lineage_edge_provenance(
    *,
    lineage_rows: Sequence[Mapping[str, object]],
    events_lifecycle: Sequence[Mapping[str, object]],
    founder_genome: Mapping[str, object],
) -> dict[str, dict[tuple[int, int], str]]:
    """Trace per-edge provenance ('seeded' vs 'de_novo' vs 'founder_other') for every agent."""
    birth_sm_by_child: dict[str, Mapping[str, object] | None] = {}
    for ev in events_lifecycle:
        if ev.get("event") == "agent_birth" and ev.get("status") == "born":
            cid = ev.get("child_agent_id")
            if cid is not None:
                sm = ev.get("structural_mutation")
                birth_sm_by_child[str(cid)] = sm if isinstance(sm, Mapping) else None

    root_origins: dict[tuple[int, int], str] = {}
    for c in founder_genome.get("connections", []):  # type: ignore[union-attr]
        if c.get("enabled", True):
            edge = (int(c["source"]), int(c["target"]))
            root_origins[edge] = (
                "seeded" if edge in _SEEDED_GRAD_EDGES_SET else "founder_other"
            )

    origins_by_agent: dict[str, dict[tuple[int, int], str]] = {}
    sorted_rows = sorted(lineage_rows, key=lambda r: int(r["agent_order"]))
    for row in sorted_rows:
        aid = str(row["id"])
        pid = row.get("parent_agent_id")
        if pid is None:
            origins_by_agent[aid] = dict(root_origins)
        else:
            parent_map = origins_by_agent[str(pid)]
            origins_by_agent[aid] = apply_structural_mutation_to_provenance(
                parent_map, birth_sm_by_child.get(aid)
            )
    return origins_by_agent


def _classify_edge_weight_state(weight: float | None, *, tol: float = _ZERO_WEIGHT_TOL) -> str:
    if weight is None:
        return "absent"
    if weight < -float(tol):
        return "negative"
    if weight > float(tol):
        return "positive"
    return "zero"


def audit_effective_byproduct_wiring(
    genome_dict: Mapping[str, object],
    interpreter_genome_dict: dict,
    *,
    observed_profiles: Iterable[int] | None = None,
    lineage_provenance: Mapping[tuple[int, int], str] | None = None,
) -> dict:
    """Audit effective (zero-stripped, dead-end-pruned) byproduct wiring, seeded edge states,
    and seeded-descendant vs de-novo edge provenance."""
    raw_weights: dict[tuple[int, int], float] = {}
    for c in genome_dict.get("connections", []):  # type: ignore[union-attr]
        if c.get("enabled", True):
            raw_weights[(int(c["source"]), int(c["target"]))] = float(c["weight"])

    seeded_edge_states: dict[str, str] = {}
    seeded_edge_weights: dict[str, float | None] = {}
    seeded_edge_provenance: dict[str, str | None] = {}
    for src, dst in _SEEDED_GRAD_EDGES:
        label = f"{src}->{dst}"
        w = raw_weights.get((src, dst))
        seeded_edge_weights[label] = w
        seeded_edge_states[label] = _classify_edge_weight_state(w)
        if w is None:
            seeded_edge_provenance[label] = None
        elif lineage_provenance is None:
            seeded_edge_provenance[label] = "unknown"
        else:
            seeded_edge_provenance[label] = str(
                lineage_provenance.get((src, dst), "unknown")
            )

    seeded_bud_edge_states = {
        f"{s}->{d}": seeded_edge_states[f"{s}->{d}"] for s, d in _SEEDED_BUD_EDGES
    }
    seeded_repro_edge_states = {
        f"{s}->{d}": seeded_edge_states[f"{s}->{d}"] for s, d in _SEEDED_REPRO_EDGES
    }
    seeded_bud_state_counts = {
        st: sum(1 for v in seeded_bud_edge_states.values() if v == st)
        for st in SEEDED_EDGE_STATES
    }
    seeded_repro_state_counts = {
        st: sum(1 for v in seeded_repro_edge_states.values() if v == st)
        for st in SEEDED_EDGE_STATES
    }

    stripped = strip_zero_weight_edges(genome_dict)
    base_audit = audit_operable_sensing_and_wiring(
        stripped, interpreter_genome_dict, observed_profiles=observed_profiles
    )

    eff_bp_edges: list[dict] = []
    eff_seeded_coord = 0
    eff_non_seeded_coord = 0
    eff_seeded_desc = 0
    eff_seeded_split_desc = 0
    eff_de_novo = 0
    eff_recreated_seeded_de_novo = 0
    eff_unknown_prov = 0

    for c in stripped["connections"]:
        src = int(c["source"])
        dst = int(c["target"])
        if src not in BYPRODUCT_SENSING_INPUT_IDS:
            continue
        is_seeded_coord = (src, dst) in _SEEDED_GRAD_EDGES_SET
        prov = (
            "unknown"
            if lineage_provenance is None
            else str(lineage_provenance.get((src, dst), "unknown"))
        )
        eff_bp_edges.append(
            {
                "source": src,
                "target": dst,
                "weight": float(c["weight"]),
                "is_seeded_coord": is_seeded_coord,
                "provenance": prov,
            }
        )
        if is_seeded_coord:
            eff_seeded_coord += 1
        else:
            eff_non_seeded_coord += 1
        if prov == "seeded":
            eff_seeded_desc += 1
            if not is_seeded_coord:
                eff_seeded_split_desc += 1
        elif prov == "de_novo":
            eff_de_novo += 1
            if is_seeded_coord:
                eff_recreated_seeded_de_novo += 1
        else:
            eff_unknown_prov += 1

    # Origin-isolated operable reachability (seeded-origin vs de-novo-origin {22,23,24} edges)
    seeded_origin_reach: bool | None = None
    de_novo_origin_reach: bool | None = None
    if lineage_provenance is not None:
        if eff_seeded_desc > 0:
            seeded_only_dict = dict(stripped)
            seeded_only_dict["connections"] = [
                c
                for c in stripped["connections"]
                if int(c["source"]) not in BYPRODUCT_SENSING_INPUT_IDS
                or lineage_provenance.get((int(c["source"]), int(c["target"]))) == "seeded"
            ]
            seeded_origin_reach = bool(
                audit_operable_sensing_and_wiring(
                    seeded_only_dict,
                    interpreter_genome_dict,
                    observed_profiles=observed_profiles,
                ).get("active_byproduct_sensing_reach", False)
            )
        else:
            seeded_origin_reach = False

        if eff_de_novo > 0:
            denovo_only_dict = dict(stripped)
            denovo_only_dict["connections"] = [
                c
                for c in stripped["connections"]
                if int(c["source"]) not in BYPRODUCT_SENSING_INPUT_IDS
                or lineage_provenance.get((int(c["source"]), int(c["target"]))) == "de_novo"
            ]
            de_novo_origin_reach = bool(
                audit_operable_sensing_and_wiring(
                    denovo_only_dict,
                    interpreter_genome_dict,
                    observed_profiles=observed_profiles,
                ).get("active_byproduct_sensing_reach", False)
            )
        else:
            de_novo_origin_reach = False

    return {
        "observed_profiles": list(base_audit["observed_profiles"]),
        "provenance_available": lineage_provenance is not None,
        "effective_direct_byproduct_sensing_reach": bool(
            base_audit.get("direct_byproduct_sensing_reach", False)
        ),
        "effective_mediated_byproduct_sensing_reach": bool(
            base_audit.get("state_mediated_byproduct_sensing_reach", False)
        ),
        "effective_byproduct_sensing_reach": bool(
            base_audit.get("active_byproduct_sensing_reach", False)
        ),
        "effective_byproduct_direct_slots": list(
            base_audit.get("byproduct_direct_slots", [])
        ),
        "effective_byproduct_mediated_slots": list(
            base_audit.get("byproduct_mediated_slots", [])
        ),
        "effective_direct_env_sensing_reach": bool(
            base_audit.get("direct_env_sensing_reach", False)
        ),
        "effective_mediated_env_sensing_reach": bool(
            base_audit.get("state_mediated_env_sensing_reach", False)
        ),
        "operable_bend_dynamic": bool(base_audit.get("operable_bend_dynamic", False)),
        "seeded_edge_states": seeded_edge_states,
        "seeded_edge_weights": seeded_edge_weights,
        "seeded_edge_provenance": seeded_edge_provenance,
        "seeded_bud_edge_states": seeded_bud_edge_states,
        "seeded_repro_edge_states": seeded_repro_edge_states,
        "seeded_bud_state_counts": seeded_bud_state_counts,
        "seeded_repro_state_counts": seeded_repro_state_counts,
        "effective_byproduct_edges": eff_bp_edges,
        "effective_byproduct_edge_count": int(len(eff_bp_edges)),
        "effective_seeded_coord_edge_count": int(eff_seeded_coord),
        "effective_non_seeded_coord_edge_count": int(eff_non_seeded_coord),
        "effective_seeded_descendant_edge_count": int(eff_seeded_desc),
        "effective_seeded_split_descendant_edge_count": int(eff_seeded_split_desc),
        "effective_de_novo_edge_count": int(eff_de_novo),
        "effective_recreated_seeded_coord_de_novo_count": int(
            eff_recreated_seeded_de_novo
        ),
        "effective_unknown_provenance_edge_count": int(eff_unknown_prov),
        "effective_seeded_origin_reach": seeded_origin_reach,
        "effective_de_novo_origin_reach": de_novo_origin_reach,
    }


def probe_functional_chemotaxis(
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
) -> dict:
    """Conditional functional chemotaxis response on a canonical Profile 0 stem cell.

    Runs a recurrent `state[0..3]` rollout (burn_in=15 + measure=20 steps) under each
    of 4 fixed synthetic plume gradients `(+0.2, 0), (-0.2, 0), (0, +0.2), (0, -0.2)`
    and computes mean `u_hat(g) · g_hat` separately for `reproduce` and `bud` directions.
    Alignment is defined as 0.0 whenever `||u|| <= 1e-12` (counted explicitly).
    """
    if genome.input_size != BYPRODUCT_INPUT_SIZE or genome.output_size != 15:
        raise ValueError("probe_functional_chemotaxis requires a 25->15 CPPNGenome")
    if interpreter_genome.raw_size != 15 or not interpreter_genome.include_reproduce:
        raise ValueError(
            "probe_functional_chemotaxis requires a 15-output include_reproduce=True InterpreterGenome"
        )

    interp_p0 = BendingOrganismInterpreter(
        slot_defs=interpreter_genome.to_slot_defs(0),
        raw_size=15,
    )
    repro_dots: list[float] = []
    bud_dots: list[float] = []
    repro_zero_steps = 0
    bud_zero_steps = 0
    per_gradient: dict[str, dict[str, float | int]] = {}

    base_inp = np.zeros(BYPRODUCT_INPUT_SIZE, dtype=np.float64)
    # Canonical Profile 0 stem-cell input vector:
    # dev=(0,0), relative=0 (6..13), mask=0 (14..17),
    # res_local=0.5, res_gx=0.0, res_gy=0.0, norm_energy=0.7, chem_local=0.45
    base_inp[18] = 0.5
    base_inp[19] = 0.0
    base_inp[20] = 0.0
    base_inp[21] = 0.7
    base_inp[22] = 0.45

    total_steps = _PROBE_BURN_IN + _PROBE_MEASURE_STEPS
    for gx, gy in _PROBE_GRADIENTS:
        gnorm = math.hypot(gx, gy)
        ghat_x = gx / gnorm
        ghat_y = gy / gnorm
        state = np.zeros(4, dtype=np.float64)
        g_repro: list[float] = []
        g_bud: list[float] = []
        g_repro_zero = 0
        g_bud_zero = 0

        for step_idx in range(total_steps):
            inp = base_inp.copy()
            inp[2:6] = state
            inp[23] = gx
            inp[24] = gy
            raw = genome.activate(inp)
            slots = interp_p0.interpret(raw, profile=0)
            next_state = np.asarray(slots["state"], dtype=np.float64).copy()

            if step_idx >= _PROBE_BURN_IN:
                r_vec = np.asarray(slots["reproduce"][1:3], dtype=np.float64)
                r_norm = math.hypot(float(r_vec[0]), float(r_vec[1]))
                if r_norm <= _ZERO_WEIGHT_TOL:
                    r_align = 0.0
                    repro_zero_steps += 1
                    g_repro_zero += 1
                else:
                    r_align = float(
                        (float(r_vec[0]) / r_norm) * ghat_x
                        + (float(r_vec[1]) / r_norm) * ghat_y
                    )
                repro_dots.append(r_align)
                g_repro.append(r_align)

                b_vec = np.asarray(slots["bud"][1:3], dtype=np.float64)
                b_norm = math.hypot(float(b_vec[0]), float(b_vec[1]))
                if b_norm <= _ZERO_WEIGHT_TOL:
                    b_align = 0.0
                    bud_zero_steps += 1
                    g_bud_zero += 1
                else:
                    b_align = float(
                        (float(b_vec[0]) / b_norm) * ghat_x
                        + (float(b_vec[1]) / b_norm) * ghat_y
                    )
                bud_dots.append(b_align)
                g_bud.append(b_align)

            state = next_state

        g_label = f"({gx:+.1f},{gy:+.1f})"
        per_gradient[g_label] = {
            "repro_alignment": float(sum(g_repro) / len(g_repro)),
            "bud_alignment": float(sum(g_bud) / len(g_bud)),
            "repro_zero_vector_steps": int(g_repro_zero),
            "bud_zero_vector_steps": int(g_bud_zero),
        }

    return {
        "repro_alignment": float(sum(repro_dots) / len(repro_dots)),
        "bud_alignment": float(sum(bud_dots) / len(bud_dots)),
        "repro_zero_vector_steps": int(repro_zero_steps),
        "bud_zero_vector_steps": int(bud_zero_steps),
        "measured_steps": int(len(repro_dots)),
        "burn_in_steps": int(_PROBE_BURN_IN),
        "measure_steps_per_gradient": int(_PROBE_MEASURE_STEPS),
        "per_gradient": per_gradient,
    }


# ---------------------------------------------------------------------------
# Events stats, saturation helpers, and per-stage metadata verification
# ---------------------------------------------------------------------------


def _read_events_stats(events_summary_path: Path) -> tuple[bool, str | None, dict]:
    """Read birth_overlap stats (reused) plus cell_limit rejection counts from events_summary.json."""
    ok, err, base = _read_birth_overlap_stats(events_summary_path)
    if not ok:
        return False, err, {}
    doc = json.loads(events_summary_path.read_text(encoding="utf-8"))
    cell_limit_bud = 0
    cell_limit_birth = 0
    for row in doc.get("counts", []):
        if row.get("status") == "rejected" and row.get("reason") == "cell_limit":
            ev = row.get("event")
            cnt = int(row.get("count", 0))
            if ev == "bud":
                cell_limit_bud += cnt
            elif ev == "agent_birth":
                cell_limit_birth += cnt
    out = dict(base)
    out.update(
        {
            "cell_limit_bud_rejections": int(cell_limit_bud),
            "cell_limit_birth_rejections": int(cell_limit_birth),
            "cell_limit_rejections": int(cell_limit_bud + cell_limit_birth),
        }
    )
    return True, None, out


def _compute_cap_hit_rate(
    series: Mapping[str, Sequence[float]],
    max_cells: int,
) -> float | None:
    cells_series = series.get("cells")
    if not cells_series:
        return None
    cap_hits = sum(1 for v in cells_series if float(v) >= float(max_cells))
    return float(cap_hits / len(cells_series))


def _mapping_matches(actual: object, expected: Mapping[str, object]) -> bool:
    if not isinstance(actual, Mapping):
        return False
    if set(actual.keys()) != set(expected.keys()):
        return False
    for k, exp_v in expected.items():
        act_v = actual[k]
        if exp_v is None:
            if act_v is not None:
                return False
        elif isinstance(exp_v, bool):
            if not isinstance(act_v, bool) or act_v is not exp_v:
                return False
        elif isinstance(exp_v, Mapping):
            if not _mapping_matches(act_v, exp_v):
                return False
        elif isinstance(exp_v, (int, float)):
            if isinstance(act_v, bool) or not isinstance(act_v, (int, float)):
                return False
            if not math.isfinite(float(act_v)) or abs(float(act_v) - float(exp_v)) > _META_FLOAT_TOL:
                return False
        else:
            if act_v != exp_v:
                return False
    return True


def verify_run_metadata(
    meta_path: Path,
    *,
    expected_cfg: LowKickOlfactionConfig,
    expected_zero_byproduct_inputs: bool,
    expected_founder_kind: str,
    expect_mutations: bool,
) -> tuple[bool, list[str]]:
    """Verify exact Slice 4 contract fields in a run's metadata.json."""
    reasons: list[str] = []
    if not meta_path.is_file():
        return False, ["missing_metadata_json"]
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return False, ["invalid_metadata_json_format"]
    except (OSError, ValueError) as exc:
        return False, [f"unreadable_metadata_json: {exc}"]

    exp_sep = asdict(expected_cfg.separation_config)
    if not _mapping_matches(meta.get("separation_config"), exp_sep):
        reasons.append(
            f"metadata.separation_config={meta.get('separation_config')!r} != {exp_sep!r}"
        )

    exp_death = asdict(expected_cfg.make_evo_death_config())
    if not _mapping_matches(meta.get("death_config"), exp_death):
        reasons.append(
            f"metadata.death_config={meta.get('death_config')!r} != {exp_death!r}"
        )

    res_meta = meta.get("resource_config")
    exp_sf = asdict(expected_cfg.soil_fertility_config)
    if not isinstance(res_meta, Mapping):
        reasons.append("metadata.resource_config missing or invalid")
    else:
        if not _mapping_matches(res_meta.get("soil_fertility"), exp_sf):
            reasons.append(
                f"metadata.resource_config.soil_fertility={res_meta.get('soil_fertility')!r} != {exp_sf!r}"
            )
        if int(res_meta.get("width", -1)) != int(expected_cfg.evo_width) or int(
            res_meta.get("height", -1)
        ) != int(expected_cfg.evo_height):
            reasons.append(
                f"metadata.resource_config dims=({res_meta.get('width')},{res_meta.get('height')}) "
                f"!= ({expected_cfg.evo_width},{expected_cfg.evo_height})"
            )
        regen_val = res_meta.get("regen_per_interval")
        if (
            isinstance(regen_val, bool)
            or not isinstance(regen_val, (int, float))
            or abs(float(regen_val) - float(expected_cfg.evo_regen_per_interval)) > _META_FLOAT_TOL
        ):
            reasons.append(
                f"metadata.resource_config.regen_per_interval={regen_val!r} != {expected_cfg.evo_regen_per_interval!r}"
            )

    if meta.get("byproduct_sensing") is not True:
        reasons.append(f"metadata.byproduct_sensing={meta.get('byproduct_sensing')!r} != True")
    if meta.get("zero_byproduct_inputs") is not bool(expected_zero_byproduct_inputs):
        reasons.append(
            f"metadata.zero_byproduct_inputs={meta.get('zero_byproduct_inputs')!r} "
            f"!= {bool(expected_zero_byproduct_inputs)!r}"
        )
    if meta.get("founder_kind") != expected_founder_kind:
        reasons.append(
            f"metadata.founder_kind={meta.get('founder_kind')!r} != {expected_founder_kind!r}"
        )

    if expect_mutations:
        exp_mut = asdict(expected_cfg.mutation_config)
        exp_sm = asdict(expected_cfg.structural_mutation_config)
        if not _mapping_matches(meta.get("mutation_config"), exp_mut):
            reasons.append(
                f"metadata.mutation_config={meta.get('mutation_config')!r} != {exp_mut!r}"
            )
        if not _mapping_matches(meta.get("structural_mutation_config"), exp_sm):
            reasons.append(
                f"metadata.structural_mutation_config={meta.get('structural_mutation_config')!r} != {exp_sm!r}"
            )
    else:
        if meta.get("mutation_config") is not None:
            reasons.append(
                f"metadata.mutation_config={meta.get('mutation_config')!r} != None"
            )
        if meta.get("structural_mutation_config") is not None:
            reasons.append(
                f"metadata.structural_mutation_config={meta.get('structural_mutation_config')!r} != None"
            )

    return len(reasons) == 0, reasons


# ---------------------------------------------------------------------------
# Newly owned Slice 4 parallel worker and dispatchers (Job Object contained)
# ---------------------------------------------------------------------------


def _run_slice4_worker(chunk_payload: dict, out_dir: Path) -> None:
    """Top-level worker entry for Windows Job Object-contained Tank A, Tank B, and Stage-2 chunks."""
    cfg = LowKickOlfactionConfig.from_dict(chunk_payload["config"])
    results: dict[str, dict] = {}
    timings: dict[str, float] = {}
    for item in chunk_payload["items"]:
        key_str = str(item["task_key"])
        kind = str(item["kind"])
        if kind == "tank_a":
            rft, iso, arm_s = _compute_tank_a_arm_raw(
                item["genome"],
                item["interpreter_genome"],
                homogeneous_tissue=bool(item["homogeneous_tissue"]),
                axial_only=bool(item["axial_only"]),
                zero_byproduct_inputs=bool(item["zero_byproduct_inputs"]),
                cfg=cfg,
            )
            results[key_str] = {"tank_a_rft": rft, "tank_a_iso": iso}
            timings[key_str] = arm_s
        elif kind == "tank_b":
            tb_cost = _energy_cost_config_from_dict(item["tank_b_cost"])
            rft, arm_s = _compute_tank_b_arm_raw(
                item["genome"],
                item["interpreter_genome"],
                homogeneous_tissue=bool(item["homogeneous_tissue"]),
                axial_only=bool(item["axial_only"]),
                zero_byproduct_inputs=bool(item["zero_byproduct_inputs"]),
                tank_b_cost=tb_cost,
                cfg=cfg,
            )
            results[key_str] = {"tank_b_rft": rft}
            timings[key_str] = arm_s
        elif kind == "stage2":
            arm_doc, arm_s = _compute_stage2_arm_raw(
                genome_dict=item["genome"],
                interpreter_genome_dict=item["interpreter_genome"],
                perturbation_name=str(item["perturbation_name"]),
                resource_initial_fill=float(item["resource_initial_fill"]),
                initial_energy=float(item["initial_energy"]),
                zero_byproduct_inputs=bool(item["zero_byproduct_inputs"]),
                out_dir=Path(item["arm_out_dir"]),
                label=str(item["label"]),
                cfg=cfg,
            )
            results[key_str] = {"stage2_arm": arm_doc}
            timings[key_str] = arm_s
        else:
            raise ValueError(f"unknown slice4 worker task kind: {kind!r}")
    ensure_dir(out_dir)
    _write_json(out_dir / "chunk_results.json", {"results": results, "timings": timings})


def _precompute_assay_arms_parallel(
    *,
    tank_a_items: Sequence[dict],
    tank_b_items: Sequence[dict],
    cfg: LowKickOlfactionConfig,
    assay_workers: int,
    tank_a_cache: dict[tuple[str, str, bool, bool, bool], tuple[dict, dict]],
    tank_b_cache: dict[tuple[str, str, bool, bool, bool, str, str], dict],
) -> float:
    all_items = sorted(
        [*tank_a_items, *tank_b_items],
        key=lambda x: str(x["task_key"]),
    )
    if not all_items or assay_workers <= 1:
        return 0.0

    # Two balanced waves per worker avoid redundant Python/matplotlib startup overhead.
    n_chunks = min(len(all_items), max(assay_workers, assay_workers * 2))
    chunks = [all_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()
    max_arm_s = 0.0

    with tempfile.TemporaryDirectory(prefix="slice4_assay_chunks_") as tmp_root_str:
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
            worker_module="experiments.shared_lifecycle.lowkick_olfaction_evolution",
            worker_func="_run_slice4_worker",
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
                bool(item["zero_byproduct_inputs"]),
            )
            for item in tank_a_items
        }
        key_lookup_b = {
            str(item["task_key"]): (
                str(item["genome_hash"]),
                str(item["interpreter_hash"]),
                bool(item["homogeneous_tissue"]),
                bool(item["axial_only"]),
                bool(item["zero_byproduct_inputs"]),
                str(item["cost_config_hash"]),
                str(item["byproduct_config_hash"]),
            )
            for item in tank_b_items
        }
        for cdir in chunk_dirs:
            chunk_doc = json.loads(
                (cdir / "chunk_results.json").read_text(encoding="utf-8")
            )
            res_map = chunk_doc["results"]
            time_map = chunk_doc["timings"]
            for elapsed_s in time_map.values():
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
                    raise RuntimeError(f"unexpected assay worker task key: {key_str}")
    return float(max_arm_s)


def _execute_stage2_arms_parallel(
    *,
    stage2_items: Sequence[dict],
    cfg: LowKickOlfactionConfig,
    assay_workers: int,
) -> tuple[dict[str, dict], list[float]]:
    if not stage2_items:
        return {}, []
    sorted_items = sorted(stage2_items, key=lambda x: str(x["task_key"]))
    results_map: dict[str, dict] = {}
    timings: list[float] = []

    if assay_workers <= 1:
        for item in sorted_items:
            arm_doc, arm_s = _compute_stage2_arm_raw(
                genome_dict=item["genome"],
                interpreter_genome_dict=item["interpreter_genome"],
                perturbation_name=str(item["perturbation_name"]),
                resource_initial_fill=float(item["resource_initial_fill"]),
                initial_energy=float(item["initial_energy"]),
                zero_byproduct_inputs=bool(item["zero_byproduct_inputs"]),
                out_dir=Path(item["arm_out_dir"]),
                label=str(item["label"]),
                cfg=cfg,
            )
            results_map[str(item["task_key"])] = arm_doc
            timings.append(float(arm_s))
        return results_map, timings

    n_chunks = min(len(sorted_items), max(assay_workers, assay_workers * 2))
    chunks = [sorted_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()

    with tempfile.TemporaryDirectory(prefix="slice4_stage2_chunks_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        tasks: list[SuiteTrialTask] = []
        chunk_dirs: list[Path] = []
        for idx, chunk in enumerate(chunks):
            cdir = tmp_root / f"chunk_{idx:03d}"
            chunk_dirs.append(cdir)
            payload = {"config": cfg_dict, "items": chunk}
            per_chunk_timeout = max(
                120.0, len(chunk) * 1.5 * float(cfg.stage2_timeout_seconds)
            )
            tasks.append(
                SuiteTrialTask(
                    label=f"stage2_chunk_{idx:03d}({len(chunk)}_arms)",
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
            900.0, len(sorted_items) * 1.5 * float(cfg.stage2_timeout_seconds)
        )
        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.shared_lifecycle.lowkick_olfaction_evolution",
            worker_func="_run_slice4_worker",
            manifest=worker_manifest,
            manifest_path=tmp_root / "stage2_pool_manifest.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=suite_timeout,
            max_workers=int(assay_workers),
        )
        for cdir in chunk_dirs:
            chunk_doc = json.loads(
                (cdir / "chunk_results.json").read_text(encoding="utf-8")
            )
            for key_str, bundle in chunk_doc["results"].items():
                results_map[str(key_str)] = bundle["stage2_arm"]
            for elapsed_s in chunk_doc["timings"].values():
                timings.append(float(elapsed_s))
    return results_map, timings


# ---------------------------------------------------------------------------
# Wrapped acceptance gate (with per-stage metadata verification) & Pilot Gate
# ---------------------------------------------------------------------------


def evaluate_lowkick_acceptance(
    *,
    expected_pairs: Sequence[tuple[str, int]],
    run_records: Sequence[dict],
    condition_assay_stats: Mapping[str, dict],
    part_a_summary: Mapping[str, object] | None,
    stage2_summary: Mapping[str, object] | None,
    part_a_metadata_failures: Sequence[str],
    part_b_metadata_failures: Mapping[tuple[str, int], Sequence[str]],
    stage2_metadata_failures: Sequence[str],
    evolution_steps: int,
    tank_b_interior_limit: float = 55.8,
) -> dict:
    """Wrap reused evaluate_suite_acceptance with strict per-stage metadata.json checks."""
    base = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=run_records,
        condition_assay_stats=condition_assay_stats,
        part_a_summary=part_a_summary,
        stage2_summary=stage2_summary,
        evolution_steps=evolution_steps,
        tank_b_interior_limit=tank_b_interior_limit,
    )
    failures = [dict(f) for f in base["failures"]]
    verified_keys = [(str(c), int(s)) for c, s in base["verified_keys"]]

    if part_a_metadata_failures:
        failures.append(
            {
                "condition": "part_a_metadata",
                "seed": 0,
                "reasons": list(part_a_metadata_failures),
            }
        )

    bad_part_b: set[tuple[str, int]] = set()
    for (cname, seed), reasons in sorted(part_b_metadata_failures.items()):
        if reasons:
            bad_part_b.add((str(cname), int(seed)))
            failures.append(
                {
                    "condition": str(cname),
                    "seed": int(seed),
                    "reasons": list(reasons),
                }
            )

    if bad_part_b:
        verified_keys = [k for k in verified_keys if k not in bad_part_b]

    if stage2_metadata_failures:
        failures.append(
            {
                "condition": "stage2_metadata",
                "seed": None,
                "reasons": list(stage2_metadata_failures),
            }
        )

    return {
        **base,
        "passed": len(failures) == 0 and len(verified_keys) == len(expected_pairs),
        "expected_runs": len(expected_pairs),
        "verified_runs": len(verified_keys),
        "failed_runs": len(expected_pairs) - len(verified_keys),
        "verified_keys": [[c, s] for c, s in verified_keys],
        "failures": failures,
    }


def _check_pilot_on_ablated_divergence(
    *,
    run_dirs_by_key: Mapping[tuple[str, int], Path],
    pilot_seed: int,
) -> dict:
    """Verify soil_zero_wired_on vs soil_zero_wired_ablated actually diverge on pilot_seed."""
    on_dir = run_dirs_by_key.get(("soil_zero_wired_on", int(pilot_seed)))
    ab_dir = run_dirs_by_key.get(("soil_zero_wired_ablated", int(pilot_seed)))
    result: dict[str, object] = {
        "pilot_seed": int(pilot_seed),
        "events_diverged": False,
        "final_positions_diverged": False,
        "passed": False,
        "error": None,
    }
    if on_dir is None or ab_dir is None:
        result["error"] = "missing_on_or_ablated_run_dir"
        return result
    ev_on_p = on_dir / "events_lifecycle.json"
    ev_ab_p = ab_dir / "events_lifecycle.json"
    sn_on_p = on_dir / "final_snapshot.json"
    sn_ab_p = ab_dir / "final_snapshot.json"
    for p in (ev_on_p, ev_ab_p, sn_on_p, sn_ab_p):
        if not p.is_file():
            result["error"] = f"missing_artifact:{p.name}"
            return result
    try:
        ev_on = json.loads(ev_on_p.read_text(encoding="utf-8"))
        ev_ab = json.loads(ev_ab_p.read_text(encoding="utf-8"))
        sn_on = json.loads(sn_on_p.read_text(encoding="utf-8"))
        sn_ab = json.loads(sn_ab_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        result["error"] = f"unreadable_artifact:{exc}"
        return result

    pos_on = sorted(
        (str(c["id"]), float(c["position"][0]), float(c["position"][1]))
        for c in sn_on.get("cells", [])
    )
    pos_ab = sorted(
        (str(c["id"]), float(c["position"][0]), float(c["position"][1]))
        for c in sn_ab.get("cells", [])
    )
    ev_div = ev_on != ev_ab
    pos_div = pos_on != pos_ab
    result["events_diverged"] = bool(ev_div)
    result["final_positions_diverged"] = bool(pos_div)
    result["passed"] = bool(ev_div and pos_div)
    return result


def evaluate_pilot_gate(
    *,
    part_a_summary: Mapping[str, object] | None,
    run_records: Sequence[dict],
    acceptance: Mapping[str, object],
    divergence_check: Mapping[str, object],
    cfg: LowKickOlfactionConfig,
    assay_workers: int,
    pilot_analysis_total_seconds: float,
    pilot_stage2_seconds: float,
    max_single_assay_arm_seconds: float,
    measured_stage2_arms: int,
    mean_stage2_arm_seconds: float | None,
    max_single_stage2_arm_seconds: float,
    stage2_timeout_failures: int,
    n_full_conditions: int = len(LOWKICK_OLFACTION_CONDITIONS),
    n_stage2_conditions: int = len(STAGE2_ELIGIBLE_CONDITIONS),
) -> dict:
    """Evaluate all Stage-0 Pilot Gate criteria with dynamic suite-size multipliers."""
    reasons: list[str] = []
    if part_a_summary is None or not bool(part_a_summary.get("passed", False)):
        reasons.append(
            f"part_a failed: {None if part_a_summary is None else part_a_summary.get('reasons')}"
        )
    else:
        for aname, arec in part_a_summary.get("runs", {}).items():  # type: ignore[union-attr]
            for err_k in (
                "max_resource_conservation_error",
                "max_cell_energy_conservation_error",
            ):
                ev = arec.get(err_k)
                if (
                    ev is None
                    or not math.isfinite(float(ev))
                    or float(ev) > _PILOT_CONSERVATION_TOL
                ):
                    reasons.append(
                        f"{aname}: {err_k}={ev!r} > {_PILOT_CONSERVATION_TOL}"
                    )

    if not acceptance.get("passed", False):
        reasons.append("suite acceptance gate failed")

    n_pilot_expected = len(PILOT_CONDITION_NAMES)
    if len(run_records) != n_pilot_expected:
        reasons.append(
            f"expected {n_pilot_expected} pilot Part B runs, got {len(run_records)}"
        )

    if not bool(divergence_check.get("passed", False)):
        reasons.append(
            f"soil_zero_wired_on vs soil_zero_wired_ablated failed to diverge "
            f"(events_diverged={divergence_check.get('events_diverged')}, "
            f"final_positions_diverged={divergence_check.get('final_positions_diverged')}, "
            f"error={divergence_check.get('error')})"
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
        cap_hit = rec.get("max_cells_cap_hit_rate")

        if rec.get("status") != "completed":
            reasons.append(f"{cname}: status={rec.get('status')!r}")
        if rec.get("completed_intervals") != int(cfg.evolution_steps):
            reasons.append(
                f"{cname}: completed_intervals={rec.get('completed_intervals')} != {cfg.evolution_steps}"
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
        if float(rec.get("cumulative_intake_b", -1.0)) != 0.0:
            reasons.append(
                f"{cname}: cumulative_intake_b={rec.get('cumulative_intake_b')!r} != 0.0"
            )
        if not rec.get("maintenance_accounting_passed", False):
            reasons.append(f"{cname}: maintenance_accounting_failed")
        if not rec.get("metadata_valid", False):
            reasons.append(f"{cname}: metadata_verification_failed")
        if (
            cap_hit is None
            or not math.isfinite(float(cap_hit))
            or float(cap_hit) > float(cfg.pilot_max_cells_cap_hit_rate)
        ):
            reasons.append(
                f"{cname}: max_cells_cap_hit_rate={cap_hit!r} > {cfg.pilot_max_cells_cap_hit_rate}"
            )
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
        if (
            cgate.get("analytical_drift_status") != "passed"
            or int(cgate.get("evaluated_pairs", 0)) <= 0
        ):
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
            "max_cells_cap_hit_rate": None if cap_hit is None else float(cap_hit),
            "cell_limit_rejections": int(rec.get("cell_limit_rejections", 0)),
            "total_births": int(rec.get("agent_births", 0)),
            "final_active_agents": int(rec.get("final_active_agents", 0)),
            "disk_usage_bytes": rec.get("disk_usage_bytes", {}),
        }

    if float(max_single_assay_arm_seconds) > 15.0:
        reasons.append(
            f"max_single_assay_arm_seconds={max_single_assay_arm_seconds:.2f} > 15.0"
        )
    if int(measured_stage2_arms) <= 0 or mean_stage2_arm_seconds is None:
        reasons.append("measured_stage2_arms == 0 (Stage-2 timing not measured)")
    if float(max_single_stage2_arm_seconds) > 60.0:
        reasons.append(
            f"max_single_stage2_arm_seconds={max_single_stage2_arm_seconds:.2f} > 60.0"
        )
    if int(stage2_timeout_failures) > 0:
        reasons.append(f"stage2_timeout_failures={stage2_timeout_failures} > 0")

    part_a_s = (
        float(part_a_summary.get("elapsed_seconds", 0.0))
        if part_a_summary is not None
        else 0.0
    )
    pilot_non_stage2_s = max(
        0.0, float(pilot_analysis_total_seconds) - float(pilot_stage2_seconds)
    )
    n_pilot_part_b = max(1, len(run_records))
    n_full_seeds = len(cfg.seeds)
    full_suite_runs = int(n_full_conditions) * int(n_full_seeds)
    max_stage2_arms = (
        int(n_stage2_conditions)
        * int(n_full_seeds)
        * int(cfg.stage2_max_lineages_per_run)
        * len(cfg.stage2_perturbations)
        * 2
    )
    eff_mean_s2 = (
        0.0 if mean_stage2_arm_seconds is None else float(mean_stage2_arm_seconds)
    )
    extrap_analysis_min = (
        (pilot_non_stage2_s / float(n_pilot_part_b)) * float(full_suite_runs)
        + eff_mean_s2 * float(max_stage2_arms) / float(max(1, int(assay_workers)))
    ) / 60.0
    extrap_total_min = (
        part_a_s / 60.0
        + (((sum_main + sum_replay) / float(n_pilot_part_b)) * float(full_suite_runs))
        / 60.0
        + extrap_analysis_min
    )
    if extrap_analysis_min > 20.0:
        reasons.append(
            f"extrapolated_full_analysis_minutes={extrap_analysis_min:.2f} > 20.0"
        )
    if extrap_total_min > 120.0:
        reasons.append(
            f"extrapolated_full_total_minutes={extrap_total_min:.2f} > 120.0"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "divergence_check": dict(divergence_check),
        "per_run": per_run_timing,
        "pilot_part_b_runs": int(len(run_records)),
        "full_suite_runs": int(full_suite_runs),
        "n_stage2_conditions_full": int(n_stage2_conditions),
        "part_a_elapsed_seconds": float(part_a_s),
        "pilot_analysis_total_seconds": float(pilot_analysis_total_seconds),
        "pilot_stage2_seconds": float(pilot_stage2_seconds),
        "pilot_non_stage2_seconds": float(pilot_non_stage2_s),
        "max_single_assay_arm_seconds": float(max_single_assay_arm_seconds),
        "measured_stage2_arms": int(measured_stage2_arms),
        "mean_stage2_arm_seconds": mean_stage2_arm_seconds,
        "max_single_stage2_arm_seconds": float(max_single_stage2_arm_seconds),
        "max_stage2_arms_full_suite": int(max_stage2_arms),
        "extrapolated_full_analysis_minutes": float(extrap_analysis_min),
        "extrapolated_full_total_minutes": float(extrap_total_min),
    }


# ---------------------------------------------------------------------------
# Plotting & README
# ---------------------------------------------------------------------------


def _plot_comparison_figure(
    *,
    out_path: Path,
    cfg: LowKickOlfactionConfig,
    n_actual_seeds: int,
    conditions_meta: Sequence[dict],
    condition_summaries: Mapping[str, dict],
    series_by_condition: Mapping[str, list[dict[str, list[float]]]],
    stage2_summary: Mapping[str, object],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0), dpi=150)
    fig.suptitle(
        f"Strategy D Ecology Track Slice 4 (Option 2): 11x11 Soil Mosaic x speed={cfg.separation_config.speed:.2f} "
        f"Olfaction Audit ({cfg.evolution_steps} intervals, Stage-2 {cfg.stage2_steps} intervals, n_seeds={int(n_actual_seeds)})",
        fontsize=11.3,
        fontweight="bold",
    )

    # Panel 1: Active cells over time (median / IQR) with max_cells cap line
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
        c25, c50, c75 = np.percentile(cells_mat, [25, 50, 75], axis=0)
        ax1.plot(x, c50, color=color, linewidth=1.6, label=label)
        ax1.fill_between(x, c25, c75, color=color, alpha=0.14)
    ax1.axhline(
        float(cfg.max_cells),
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label=f"max_cells={cfg.max_cells}",
    )
    if not has_ts:
        ax1.text(
            0.5, 0.5, "No verified runs", ha="center", va="center", transform=ax1.transAxes
        )
    ax1.set_title("1. Active Cells Over Time (Median / IQR Across Seeds)")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Active cells")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.2, loc="lower right")

    cnames = [cm["name"] for cm in conditions_meta]
    short_labels = [cm["label"].replace(" ", "\n") for cm in conditions_meta]
    x_pos = np.arange(len(cnames), dtype=float)

    # Panel 2: Cumulative intake, agent births & birth_overlap rejection rate
    ax2 = axes[0, 1]
    w2 = 0.26
    intake_med = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("cumulative_intake", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    births_med = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("agent_births", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    overlap_med = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("birth_overlap_rejection_rate", {})
            .get("median")
            or 0.0
        )
        * 100.0
        for c in cnames
    ]
    ax2.bar(x_pos - w2, intake_med, w2, color="#4c78a8", label="Cum. intake")
    ax2.bar(x_pos, births_med, w2, color="#54a24b", label="Agent births")
    ax2_r = ax2.twinx()
    ax2_r.bar(
        x_pos + w2,
        overlap_med,
        w2,
        color="#e45756",
        alpha=0.85,
        label="birth_overlap rej. (%)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=7.2)
    ax2.set_title("2. Ecological Intake, Births & Crowding Rejection (Median)")
    ax2.set_ylabel("Intake / Births")
    ax2_r.set_ylabel("birth_overlap rejection (%)")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.8, loc="upper right")

    # Panel 3: Conditional Functional Chemotaxis Response (repro & bud alignment, median +/- IQR)
    ax3 = axes[1, 0]
    w3 = 0.30
    repro_stats = [
        condition_summaries.get(c, {})
        .get("per_seed_medians", {})
        .get("functional_repro_alignment", {})
        for c in cnames
    ]
    bud_stats = [
        condition_summaries.get(c, {})
        .get("per_seed_medians", {})
        .get("functional_bud_alignment", {})
        for c in cnames
    ]
    repro_med = [float(s.get("median") or 0.0) for s in repro_stats]
    repro_lo = [
        max(0.0, float(s.get("median") or 0.0) - float(s.get("q25") or 0.0))
        for s in repro_stats
    ]
    repro_hi = [
        max(0.0, float(s.get("q75") or 0.0) - float(s.get("median") or 0.0))
        for s in repro_stats
    ]
    bud_med = [float(s.get("median") or 0.0) for s in bud_stats]
    bud_lo = [
        max(0.0, float(s.get("median") or 0.0) - float(s.get("q25") or 0.0))
        for s in bud_stats
    ]
    bud_hi = [
        max(0.0, float(s.get("q75") or 0.0) - float(s.get("median") or 0.0))
        for s in bud_stats
    ]
    ax3.axhline(0.0, color="#333333", linewidth=1.0, linestyle="-")
    ax3.axhline(
        -0.05,
        color="#2ca02c",
        linewidth=1.0,
        linestyle="--",
        label="Pre-declared threshold (-0.05)",
    )
    ax3.bar(
        x_pos - w3 / 2,
        repro_med,
        w3,
        yerr=[repro_lo, repro_hi],
        capsize=3,
        color="#1f77b4",
        label="reproduce alignment",
    )
    ax3.bar(
        x_pos + w3 / 2,
        bud_med,
        w3,
        yerr=[bud_lo, bud_hi],
        capsize=3,
        color="#17becf",
        label="bud alignment",
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=7.2)
    ax3.set_title("3. Conditional Functional Chemotaxis Response (Median / IQR)")
    ax3.set_ylabel("Mean u_hat · g_hat (< 0 = down-gradient)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=7.0, loc="best")

    # Panel 4: Stage-2 Causal Olfaction Ablation Breakdown (3 non-ablated conditions)
    ax4 = axes[1, 1]
    by_cond = stage2_summary.get("by_condition", {})
    s2_conds = [c for c in STAGE2_ELIGIBLE_CONDITIONS if c in by_cond]
    if s2_conds:
        xs = np.arange(len(s2_conds), dtype=float)
        cat_colors = {
            "adaptive_olfaction": "#2ca02c",
            "neutral_hitchhiking": "#7f7f7f",
            "deleterious_olfaction": "#d62728",
            "no_active_olfaction_edges": "#bcbd22",
            "assay_failed": "#9467bd",
        }
        bottoms = np.zeros(len(s2_conds), dtype=float)
        for cat in STAGE2_CLASSIFICATIONS:
            vals = np.asarray(
                [
                    float(by_cond[c].get("classification_counts", {}).get(cat, 0))
                    for c in s2_conds
                ],
                dtype=float,
            )
            ax4.bar(
                xs,
                vals,
                width=0.45,
                bottom=bottoms,
                color=cat_colors[cat],
                label=cat,
            )
            bottoms += vals
        ax4.set_xticks(xs)
        ax4.set_xticklabels([c.replace("_", "\n") for c in s2_conds], fontsize=7.5)
        ax4.set_ylabel("Count (reps / runs w/o edges)")
        ax4.legend(fontsize=6.6, loc="upper right")
    else:
        ax4.text(
            0.5,
            0.5,
            "No Stage-2 conditions",
            ha="center",
            va="center",
            transform=ax4.transAxes,
        )
    ax4.set_title(
        f"4. Stage-2 Multi-Perturbation Causal Ablation ({cfg.stage2_steps} intervals, speed={cfg.separation_config.speed:.2f})"
    )
    ax4.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_readme(
    *,
    out_path: Path,
    cfg: LowKickOlfactionConfig,
    actual_seeds: Sequence[int],
    summary: Mapping[str, object],
    conditions_meta: Sequence[dict],
) -> None:
    acc = summary["acceptance"]
    pa = summary.get("part_a")
    s2 = summary.get("stage2_summary", {})
    fc = summary.get("functional_chemotaxis_summary", {})
    hs = summary.get("holdout_summary", {})
    lines = [
        "# Strategy D Ecology Track — Slice 4 Revised (Option 2): 11x11 Dynamic Soil Mosaic Olfaction Causal Audit",
        "",
        "## Experiment Contract & Causal Honesty Notes",
        "",
        "- **Revision note (explicitly labeled):** Initial Slice 4 Option A pilot (`outputs/lowkick_olfaction_slice4_pilot_s0`, `speed=0.35`, `2,000` intervals) failed Stage-0 Pilot Gate because both `speed=0.35` seed-0 runs went extinct under natal soil depletion + ~70% `birth_overlap` crowding and surviving `speed=0.80` exceeded per-run/analysis timing gates. Approved revised **Option 2** evaluates 3 conditions at `speed=0.80` for `1,500` intervals (Stage-2 `400` intervals) and reports BOTH all seeds (`0..5`) and strict out-of-sample holdout seeds (`1..5`, excluding seed 0 which was observed at `2,000` intervals in the initial pilot).",
        f"- **Budget:** Part A `{cfg.part_a_steps}` intervals (3 runs) + Part B `{cfg.evolution_steps}` intervals x `{len(actual_seeds)}` seeds (`{list(actual_seeds)}`) x `{len(conditions_meta)}` conditions, Stage-2 `{cfg.stage2_steps}` intervals (`verify_replay=False`), `dt={cfg.dt}`, `max_cells={cfg.max_cells}`, `timeout_seconds={cfg.timeout_seconds}`.",
        f"- **Shared fixed background regime:** `{cfg.evo_width}x{cfg.evo_height}` dynamic soil fertility mosaic (`regen={cfg.evo_regen_per_interval}`, `SoilFertilityConfig={asdict(cfg.soil_fertility_config)}`), `evo_max_age={cfg.evo_max_age}`, `SeparationConfig(distance={cfg.separation_config.distance}, speed={cfg.separation_config.speed})`, passive excretion plume (`ByproductConfig={asdict(cfg.make_byproduct_config())}`, `intake_b == 0.0`), capability maintenance costs, and amplified weight-scale mutation (`weight_std={cfg.mutation_config.weight_std}`, `bias_std={cfg.mutation_config.bias_std}`, `add_weight_range={cfg.structural_mutation_config.add_weight_range}`). Do NOT claim isolated causal proof of mutation scale or soil vs Slice 3.",
        "- **Causal scope boundaries:** `soil_zero_wired_on` vs `soil_zero_wired_ablated` is the matched single-factor causal olfaction pair; `soil_unwired_on` vs `soil_zero_wired_on` compares structural edge discovery and also differs in initial edge count (`11` vs `15`) without a matched ablated arm.",
        "- **Stage-2 & Tank terminology:** Stage-2 evaluates representatives at the shared `separation_config.speed` (`0.80`) across 3 deterministic initial-condition perturbations (`NOT` independent random seeds). Tank A/B default comparison is a **paired interpreter reset**. Reused Part A figure header / `purpose` retains the Slice 3 label while running on Slice 4 Option 2's `11x11` dynamic soil + `speed=0.80` (`max_age=100`).",
        "- **Effective wiring & saturation reporting:** Raw `ecology.py` `final_byproduct_edge_*` counts are NOT used as olfaction acquisition evidence; all wiring metrics use `strip_zero_weight_edges` (removing `|w| <= 1e-12` and dead-end branches). `max_cells_cap_hit_rate <= 0.05` is a hard gate in Stage-0 pilot and transparently reported without failing `acceptance.passed` in the production suite.",
        "",
        "## Acceptance Gate",
        "",
        f"- **Passed:** `{acc['passed']}` (`{acc['verified_runs']}/{acc['expected_runs']}` verified Part B runs)",
    ]
    if pa is not None:
        lines.append(
            f"- **Part A Mechanism Proof:** `passed={pa['passed']}`, "
            f"flag-integrity parity (`ablated == no_excretion`) `passed={pa['flag_integrity_parity']['passed']}`, "
            f"interior `offset · chem_grad` ON=`{pa['gradient_alignment']['part_a_plume_on']['mean_interior_dot']}` "
            f"vs ABLATED=`{pa['gradient_alignment']['part_a_plume_ablated']['mean_interior_dot']}`."
        )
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
                "## Stage-0 Pilot Gate",
                "",
                f"- **Passed:** `{pg['passed']}`",
                f"- **Reasons:** `{pg['reasons']}`",
                f"- **ON vs Ablated seed-0 divergence:** `{pg['divergence_check']}`",
                f"- **Part A / Analysis / Stage-2 elapsed:** `{pg['part_a_elapsed_seconds']:.2f}s` / `{pg['pilot_analysis_total_seconds']:.2f}s` / `{pg['pilot_stage2_seconds']:.2f}s`",
                f"- **Max assay arm / Max Stage-2 arm / Measured Stage-2 arms:** `{pg['max_single_assay_arm_seconds']:.2f}s` (<= 15.0) / `{pg['max_single_stage2_arm_seconds']:.2f}s` (<= 60.0) / `{pg['measured_stage2_arms']}`",
                f"- **Extrapolated {pg['full_suite_runs']}-run analysis / total wall time:** `{pg['extrapolated_full_analysis_minutes']:.2f} min` (<= 20.0) / `{pg['extrapolated_full_total_minutes']:.2f} min` (<= 120.0)",
            ]
        )

    lines.extend(
        [
            "",
            f"## Part B Ecological & Saturation Summary — All Seeds (`{list(actual_seeds)}`, Per-Seed Medians & IQRs)",
            "",
            "| Condition | Verified (Surv.) | Cum. Intake | Agent Births | birth_overlap Rej. | Cap Hit Rate | cell_limit Rej. | Agent NN Dist | Occupied Tiles | Tank B Diff. Frac |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        lines.append(
            f"| `{cname}` | {cd['verified_runs']} ({cd['surviving_runs']}) "
            f"| {_fmt_med_iqr(ps['cumulative_intake'], 1)} "
            f"| {_fmt_med_iqr(ps['agent_births'], 1)} "
            f"| {_fmt_med_iqr(ps['birth_overlap_rejection_rate'], 3)} "
            f"| {_fmt_med_iqr(ps['max_cells_cap_hit_rate'], 4)} "
            f"| {_fmt_med_iqr(ps['cell_limit_rejections'], 1)} "
            f"| {_fmt_med_iqr(ps['final_mean_agent_nn_dist'], 3)} "
            f"| {_fmt_med_iqr(ps['final_occupied_tiles'], 1)} "
            f"| {_fmt_med_iqr(ps['tank_b_frac_differentiated'], 3)} |"
        )

    lines.extend(
        [
            "",
            f"## Conditional Functional Chemotaxis Response & Effective Wiring Provenance — All Seeds (`{list(actual_seeds)}`)",
            "",
            f"- **Pre-declared positive criterion (`soil_zero_wired_on` median `repro_alignment < -0.05` AND strictly more negative than `soil_zero_wired_ablated` on >= 4/6 paired surviving seeds):** `passed={fc.get('positive_criterion_passed')}` "
            f"(median=`{fc.get('soil_zero_wired_on_repro_median')}`, ablated_median=`{fc.get('soil_zero_wired_ablated_repro_median')}`, paired_more_negative=`{fc.get('paired_strictly_more_negative_count')}/{fc.get('paired_surviving_seeds')}`).",
            "",
            "| Condition | repro_alignment | bud_alignment | Eff. Direct Reach | Eff. Med. Reach | Eff. Seeded-Origin Reach | Eff. De-Novo Reach | Seeded Repro Neg/Pos/Zero/Abs |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        r_states = (
            f"{_fmt_med_iqr(ps['seeded_repro_frac_negative'], 2)} / "
            f"{_fmt_med_iqr(ps['seeded_repro_frac_positive'], 2)} / "
            f"{_fmt_med_iqr(ps['seeded_repro_frac_zero'], 2)} / "
            f"{_fmt_med_iqr(ps['seeded_repro_frac_absent'], 2)}"
        )
        lines.append(
            f"| `{cname}` "
            f"| {_fmt_med_iqr(ps['functional_repro_alignment'], 4)} "
            f"| {_fmt_med_iqr(ps['functional_bud_alignment'], 4)} "
            f"| {_fmt_med_iqr(ps['frac_effective_direct_byproduct_sensing_full'], 3)} "
            f"| {_fmt_med_iqr(ps['frac_effective_mediated_byproduct_sensing_full'], 3)} "
            f"| {_fmt_med_iqr(ps['frac_effective_seeded_origin_reach'], 3)} "
            f"| {_fmt_med_iqr(ps['frac_effective_de_novo_origin_reach'], 3)} "
            f"| {r_states} |"
        )

    lines.extend(
        [
            "",
            f"## Stage-2 Multi-Perturbation Causal Olfaction Ablation — All Seeds (`{list(actual_seeds)}`, `{cfg.stage2_steps}` intervals, `speed={cfg.separation_config.speed:.2f}`)",
            "",
            "| Condition | adaptive_olfaction | neutral_hitchhiking | deleterious_olfaction | no_active_olfaction_edges | assay_failed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cname, cdoc in s2.get("by_condition", {}).items():
        cc = cdoc.get("classification_counts", {})
        lines.append(
            f"| `{cname}` | {cc.get('adaptive_olfaction', 0)} | {cc.get('neutral_hitchhiking', 0)} "
            f"| {cc.get('deleterious_olfaction', 0)} | {cc.get('no_active_olfaction_edges', 0)} "
            f"| {cc.get('assay_failed', 0)} |"
        )

    # Holdout Seeds (excluding seed 0) section to prevent seed-0 selection bias
    h_seeds = hs.get("holdout_seeds", [])
    if h_seeds:
        h_fc = hs.get("functional_chemotaxis_summary", {})
        h_s2 = hs.get("stage2_summary", {})
        lines.extend(
            [
                "",
                f"## Holdout Seeds Summary (`{list(h_seeds)}`, Excluding Seed 0 Observed in Initial Pilot)",
                "",
                f"- **Holdout functional chemotaxis (`soil_zero_wired_on` vs `soil_zero_wired_ablated`):** "
                f"ON median=`{h_fc.get('soil_zero_wired_on_repro_median')}`, "
                f"Ablated median=`{h_fc.get('soil_zero_wired_ablated_repro_median')}`, "
                f"paired_more_negative=`{h_fc.get('paired_strictly_more_negative_count')}/{h_fc.get('paired_surviving_seeds')}`.",
                "",
                "| Condition (Holdout) | Verified (Surv.) | Cum. Intake | Agent Births | birth_overlap Rej. | Cap Hit Rate | repro_alignment | bud_alignment | Eff. Direct Reach | Tank B Diff. Frac |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cm in conditions_meta:
            cname = cm["name"]
            hcd = hs["conditions"][cname]
            hps = hcd["per_seed_medians"]
            lines.append(
                f"| `{cname}` | {hcd['verified_runs']} ({hcd['surviving_runs']}) "
                f"| {_fmt_med_iqr(hps['cumulative_intake'], 1)} "
                f"| {_fmt_med_iqr(hps['agent_births'], 1)} "
                f"| {_fmt_med_iqr(hps['birth_overlap_rejection_rate'], 3)} "
                f"| {_fmt_med_iqr(hps['max_cells_cap_hit_rate'], 4)} "
                f"| {_fmt_med_iqr(hps['functional_repro_alignment'], 4)} "
                f"| {_fmt_med_iqr(hps['functional_bud_alignment'], 4)} "
                f"| {_fmt_med_iqr(hps['frac_effective_direct_byproduct_sensing_full'], 3)} "
                f"| {_fmt_med_iqr(hps['tank_b_frac_differentiated'], 3)} |"
            )

        lines.extend(
            [
                "",
                f"### Holdout Stage-2 Causal Olfaction Ablation (`seeds={list(h_seeds)}`)",
                "",
                "| Condition (Holdout) | adaptive_olfaction | neutral_hitchhiking | deleterious_olfaction | no_active_olfaction_edges | assay_failed |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, cdoc in h_s2.get("by_condition", {}).items():
            cc = cdoc.get("classification_counts", {})
            lines.append(
                f"| `{cname}` | {cc.get('adaptive_olfaction', 0)} | {cc.get('neutral_hitchhiking', 0)} "
                f"| {cc.get('deleterious_olfaction', 0)} | {cc.get('no_active_olfaction_edges', 0)} "
                f"| {cc.get('assay_failed', 0)} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Suite analysis and execution
# ---------------------------------------------------------------------------


def analyze_lowkick_olfaction_suite(
    *,
    suite_dir: Path,
    analysis_out_dir: Path | None = None,
    assay_workers: int = 1,
    assay_tank_b_grid_size_override: int | None = None,
) -> dict:
    """Strictly validate Part A & Part B runs, metadata, saturation, effective wiring,
    conditional functional chemotaxis probe, Tank A/B assays, and Stage-2 ablations."""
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
    cfg = LowKickOlfactionConfig.from_dict(manifest["config"])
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

    part_a_dir = s_dir / "part_a"
    part_a_summary_path = part_a_dir / "part_a_summary.json"
    part_a_summary: dict | None = None
    if part_a_summary_path.is_file():
        part_a_summary = json.loads(part_a_summary_path.read_text(encoding="utf-8"))

    # Per-stage metadata verification: Part A
    part_a_metadata_failures: list[str] = []
    for arm_name, exp_zbp in (
        ("part_a_plume_on", False),
        ("part_a_plume_ablated", True),
        ("part_a_no_excretion", False),
    ):
        ok_m, m_reasons = verify_run_metadata(
            part_a_dir / arm_name / "metadata.json",
            expected_cfg=cfg,
            expected_zero_byproduct_inputs=exp_zbp,
            expected_founder_kind="handbuilt_plume_avoiding_25in",
            expect_mutations=False,
        )
        if not ok_m:
            part_a_metadata_failures.extend(f"{arm_name}: {r}" for r in m_reasons)

    loaded_records: list[dict] = []
    final_genomes_by_key: dict[tuple[str, int], list[dict]] = {}
    final_snapshots_by_key: dict[tuple[str, int], dict] = {}
    series_by_key: dict[tuple[str, int], dict[str, list[float]]] = {}
    maint_audits_by_key: dict[tuple[str, int], dict] = {}
    events_stats_by_key: dict[tuple[str, int], dict] = {}
    provenance_by_key: dict[tuple[str, int], dict[str, dict[tuple[int, int], str]]] = {}
    run_dirs_by_key: dict[tuple[str, int], Path] = {}
    part_b_metadata_failures: dict[tuple[str, int], list[str]] = {}

    for entry in expected_entries:
        cname = str(entry["condition"])
        seed = int(entry["seed"])
        cmeta = cond_meta_by_name[cname]
        _, expected_founder_kind = founder_for_kind(str(cmeta["founder_kind"]))
        run_dir = s_dir / str(entry["run_relpath"])
        run_dirs_by_key[(cname, seed)] = run_dir

        meta_ok, meta_reasons = verify_run_metadata(
            run_dir / "metadata.json",
            expected_cfg=cfg,
            expected_zero_byproduct_inputs=bool(cmeta["zero_byproduct_inputs"]),
            expected_founder_kind=expected_founder_kind,
            expect_mutations=True,
        )
        if not meta_ok:
            part_b_metadata_failures[(cname, seed)] = meta_reasons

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
                    "cumulative_intake_b": -1.0,
                    "max_resource_conservation_error": None,
                    "max_cell_energy_conservation_error": None,
                    "final_genomes_valid": False,
                    "final_genomes_error": "missing_run_record",
                    "final_snapshot_valid": False,
                    "final_snapshot_error": "missing_run_record",
                    "events_summary_valid": False,
                    "events_summary_error": "missing_run_record",
                    "maintenance_accounting_passed": False,
                    "maintenance_accounting_error": "missing_run_record",
                    "metadata_valid": meta_ok,
                    "max_cells_cap_hit_rate": None,
                    "cell_limit_rejections": 0,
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
                    "cumulative_intake_b": -1.0,
                    "max_resource_conservation_error": None,
                    "max_cell_energy_conservation_error": None,
                    "final_genomes_valid": False,
                    "final_genomes_error": "unreadable_run_record",
                    "final_snapshot_valid": False,
                    "final_snapshot_error": "unreadable_run_record",
                    "events_summary_valid": False,
                    "events_summary_error": "unreadable_run_record",
                    "maintenance_accounting_passed": False,
                    "maintenance_accounting_error": "unreadable_run_record",
                    "metadata_valid": meta_ok,
                    "max_cells_cap_hit_rate": None,
                    "cell_limit_rejections": 0,
                }
            )
            continue

        rec = dict(rec)
        rec["condition"] = cname
        rec["seed"] = seed
        rec["metadata_valid"] = meta_ok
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

        ev_ok, ev_err, ev_stats = _read_events_stats(run_dir / "events_summary.json")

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
                elif (
                    expected_active is not None
                    and len(snap_doc["agents"]) != expected_active
                ):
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
        rec["events_summary_valid"] = ev_ok
        rec["events_summary_error"] = ev_err
        rec["cell_limit_rejections"] = int(ev_stats.get("cell_limit_rejections", 0))
        rec["cell_limit_bud_rejections"] = int(
            ev_stats.get("cell_limit_bud_rejections", 0)
        )
        rec["cell_limit_birth_rejections"] = int(
            ev_stats.get("cell_limit_birth_rejections", 0)
        )

        # Compute max_cells_cap_hit_rate directly onto rec (None if metrics missing/empty)
        series_doc: dict[str, list[float]] | None = None
        if metrics_path.is_file():
            try:
                series_doc = _read_metrics_csv(metrics_path)
            except (OSError, ValueError):
                series_doc = None
        cap_hit_rate = (
            _compute_cap_hit_rate(series_doc, cfg.max_cells)
            if series_doc is not None
            else None
        )
        rec["max_cells_cap_hit_rate"] = cap_hit_rate

        if fg_ok and snap_ok and ev_ok and snap_doc is not None and series_doc is not None:
            maint_audit = verify_maintenance_accounting(
                series=series_doc,
                final_snapshot=snap_doc,
                use_capability_cost=bool(cmeta.get("use_capability_cost", True)),
                homogeneous_tissue=bool(cmeta.get("homogeneous_tissue", False)),
                axial_only=bool(cmeta.get("axial_only", False)),
                cfg=cfg,
            )
            rec["maintenance_accounting_passed"] = bool(maint_audit["passed"])
            rec["maintenance_accounting_error"] = (
                None if maint_audit["passed"] else "; ".join(maint_audit["reasons"])
            )
            final_genomes_by_key[(cname, seed)] = fg_rows
            final_snapshots_by_key[(cname, seed)] = snap_doc
            series_by_key[(cname, seed)] = series_doc
            maint_audits_by_key[(cname, seed)] = maint_audit
            events_stats_by_key[(cname, seed)] = ev_stats

            # Build per-agent lineage edge provenance from lineage.json + events_lifecycle.json
            lin_path = run_dir / "lineage.json"
            evl_path = run_dir / "events_lifecycle.json"
            if lin_path.is_file() and evl_path.is_file():
                try:
                    lin_rows = json.loads(lin_path.read_text(encoding="utf-8"))
                    evl_rows = json.loads(evl_path.read_text(encoding="utf-8"))
                    founder_g, _ = founder_for_kind(str(cmeta["founder_kind"]))
                    provenance_by_key[(cname, seed)] = build_lineage_edge_provenance(
                        lineage_rows=lin_rows,
                        events_lifecycle=evl_rows,
                        founder_genome=founder_g.to_dict(),
                    )
                except (OSError, ValueError, KeyError):
                    provenance_by_key[(cname, seed)] = {}
            else:
                provenance_by_key[(cname, seed)] = {}
        else:
            rec["maintenance_accounting_passed"] = False
            rec["maintenance_accounting_error"] = (
                fg_err or snap_err or ev_err or "missing_artifacts"
            )

        loaded_records.append(rec)

    pre_acceptance = evaluate_lowkick_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats={},
        part_a_summary={"passed": True, "reasons": []},
        stage2_summary=None,
        part_a_metadata_failures=[],
        part_b_metadata_failures=part_b_metadata_failures,
        stage2_metadata_failures=[],
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )
    verified_key_set = {(c, int(s)) for c, s in pre_acceptance["verified_keys"]}

    # Condition-matched Tank A & Tank B caches (paired interpreter reset)
    tank_a_cache: dict[tuple[str, str, bool, bool, bool], tuple[dict, dict]] = {}
    tank_b_cache: dict[tuple[str, str, bool, bool, bool, str, str], dict] = {}
    arm_timings: list[float] = []
    max_single_assay_arm_seconds = 0.0
    bp_hash = _canonical_byproduct_config_hash(cfg.make_byproduct_config())

    if workers_int > 1 and verified_key_set:
        default_interp_dict = _DEFAULT_INTERP_15.to_dict()
        unique_tank_a: dict[tuple[str, str, bool, bool, bool], dict] = {}
        unique_tank_b: dict[tuple[str, str, bool, bool, bool, str, str], dict] = {}
        for cname, seed in expected_pairs:
            if (cname, seed) not in verified_key_set:
                continue
            cmeta = cond_meta_by_name[cname]
            homo = bool(cmeta.get("homogeneous_tissue", False))
            axial = bool(cmeta.get("axial_only", False))
            zbp = bool(cmeta["zero_byproduct_inputs"])
            tb_cost = cfg.make_tank_b_cost_config(
                use_capability_cost=bool(cmeta.get("use_capability_cost", True))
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
                    ka = (g_hash, ih, homo, axial, zbp)
                    if ka not in unique_tank_a:
                        unique_tank_a[ka] = {
                            "kind": "tank_a",
                            "task_key": f"A:{g_hash}:{ih}:{int(homo)}:{int(axial)}:{int(zbp)}",
                            "genome_hash": g_hash,
                            "interpreter_hash": ih,
                            "homogeneous_tissue": homo,
                            "axial_only": axial,
                            "zero_byproduct_inputs": zbp,
                            "genome": g_dict,
                            "interpreter_genome": idict,
                        }
                    kb = (g_hash, ih, homo, axial, zbp, tb_cost_hash, bp_hash)
                    if kb not in unique_tank_b:
                        unique_tank_b[kb] = {
                            "kind": "tank_b",
                            "task_key": (
                                f"B:{g_hash}:{ih}:{int(homo)}:{int(axial)}:{int(zbp)}:{tb_cost_hash}:{bp_hash}"
                            ),
                            "genome_hash": g_hash,
                            "interpreter_hash": ih,
                            "homogeneous_tissue": homo,
                            "axial_only": axial,
                            "zero_byproduct_inputs": zbp,
                            "cost_config_hash": tb_cost_hash,
                            "byproduct_config_hash": bp_hash,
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
        homo = bool(cmeta.get("homogeneous_tissue", False))
        axial = bool(cmeta.get("axial_only", False))
        use_cap = bool(cmeta.get("use_capability_cost", True))
        zbp = bool(cmeta["zero_byproduct_inputs"])
        tb_cost = cfg.make_tank_b_cost_config(use_capability_cost=use_cap)

        rec = records_by_key[(cname, seed)]
        fg_rows = final_genomes_by_key[(cname, seed)]
        snap_doc = final_snapshots_by_key[(cname, seed)]
        series = series_by_key[(cname, seed)]
        maint_audit = maint_audits_by_key[(cname, seed)]
        ev_stats = events_stats_by_key[(cname, seed)]
        agent_prov_map = provenance_by_key.get((cname, seed), {})
        spread = _compute_spatial_spread_from_snapshot(snap_doc)
        series_by_condition[cname].append(series)

        insitu_bp_counts, insitu_plan_by_agent = classify_insitu_agents_from_snapshot(
            snap_doc
        )

        cap_hit_rate = rec["max_cells_cap_hit_rate"]
        max_conn_cap = int(cfg.structural_mutation_config.max_connections)
        max_hid_cap = int(cfg.structural_mutation_config.max_hidden)
        n_surv = len(fg_rows)
        conn_cap_count = 0
        hid_cap_count = 0
        genome_hashes: list[str] = []
        interp_hashes: list[str] = []
        pair_labels: list[str] = []
        labeled_interps: list[tuple[str, InterpreterGenome]] = []
        interp_dist_from_default: list[int] = []

        grouped: dict[tuple[str, str], dict] = {}
        agent_eff_audits_full: list[dict] = []
        agent_pair_keys: list[tuple[str, str]] = []
        agent_ids_order: list[str] = []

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
            interp_dist_from_default.append(
                interpreter_hamming_distance(interp, _DEFAULT_INTERP_15)
            )
            agent_ids_order.append(aid)
            pkey = (g_hash, i_hash)
            agent_pair_keys.append(pkey)

            eff_full = audit_effective_byproduct_wiring(
                g_dict,
                i_dict,
                lineage_provenance=agent_prov_map.get(aid) if agent_prov_map else None,
            )
            agent_eff_audits_full.append(eff_full)

            if pkey not in grouped:
                grouped[pkey] = {
                    "genome_hash": g_hash,
                    "interpreter_hash": i_hash,
                    "genome_dict": g_dict,
                    "interpreter_dict": i_dict,
                    "weight_total": 0,
                    "sample_agent_id": aid,
                }
            grouped[pkey]["weight_total"] += 1

        hamming = compute_body_plan_interpreter_hamming(labeled_interps)
        rare_g = exact_rarefied_unique_count(genome_hashes, depth=cfg.rarefaction_depth)
        rare_i = exact_rarefied_unique_count(interp_hashes, depth=cfg.rarefaction_depth)
        rare_p = exact_rarefied_unique_count(pair_labels, depth=cfg.rarefaction_depth)

        pair_assay_entries: list[dict] = []
        probe_by_pair: dict[tuple[str, str], dict] = {}
        obs_tb_by_pair: dict[tuple[str, str], list[int]] = {}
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
                zero_byproduct_inputs=zbp,
                tank_b_cost=tb_cost,
                genome_hash=g_item["genome_hash"],
                tank_a_cache=tank_a_cache,
                tank_b_cache=tank_b_cache,
                strict_cache_only=(workers_int > 1),
                arm_timings_out=arm_timings,
            )
            probe_res = probe_functional_chemotaxis(genome_obj, interp_obj)
            probe_by_pair[pkey] = probe_res

            sample_aid = g_item["sample_agent_id"]
            sample_prov = agent_prov_map.get(sample_aid) if agent_prov_map else None
            eff_audit_full = audit_effective_byproduct_wiring(
                g_item["genome_dict"],
                g_item["interpreter_dict"],
                lineage_provenance=sample_prov,
            )
            obs_tb = list(assay["tank_b"]["evolved"]["observed_profiles"])
            obs_tb_by_pair[pkey] = obs_tb
            eff_audit_tb = audit_effective_byproduct_wiring(
                g_item["genome_dict"],
                g_item["interpreter_dict"],
                observed_profiles=obs_tb,
                lineage_provenance=sample_prov,
            )

            pair_assay_entries.append(
                {
                    "genome_hash": g_item["genome_hash"],
                    "interpreter_hash": g_item["interpreter_hash"],
                    "weight_total": int(g_item["weight_total"]),
                    "is_default_interpreter": bool(assay["is_default_interpreter"]),
                    "zero_byproduct_inputs": zbp,
                    "effective_audit_full": eff_audit_full,
                    "effective_audit_tank_b_observed": eff_audit_tb,
                    "functional_chemotaxis": probe_res,
                    "tank_a": assay["tank_a"],
                    "tank_b": assay["tank_b"],
                }
            )

        # Exact per-agent Tank-B-observed effective wiring audit (preserving per-agent provenance)
        agent_eff_audits_tb = [
            audit_effective_byproduct_wiring(
                row["genome"],
                row["interpreter_genome"],
                observed_profiles=obs_tb_by_pair[pkey],
                lineage_provenance=agent_prov_map.get(aid) if agent_prov_map else None,
            )
            for row, pkey, aid in zip(fg_rows, agent_pair_keys, agent_ids_order)
        ]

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
                for sub_fr in (
                    arm.get("rft_failure_reason"),
                    arm.get("iso_failure_reason"),
                ):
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

        def _agent_bool_frac(audits: Sequence[dict], key: str) -> float | None:
            vals = [a[key] for a in audits if a.get(key) is not None]
            if not vals:
                return None
            return float(sum(1.0 for v in vals if v) / len(vals))

        def _agent_mean_num(audits: Sequence[dict], key: str) -> float | None:
            if not audits:
                return None
            return float(sum(float(a[key]) for a in audits) / len(audits))

        def _seeded_state_frac(
            audits: Sequence[dict], counts_key: str, state_name: str
        ) -> float | None:
            if not audits:
                return None
            # Each counts_key covers 2 edges (bud: 2 edges, repro: 2 edges)
            total_slots = 2 * len(audits)
            hits = sum(int(a[counts_key][state_name]) for a in audits)
            return float(hits / total_slots)

        func_repro_align = (
            float(
                sum(probe_by_pair[pk]["repro_alignment"] for pk in agent_pair_keys)
                / n_surv
            )
            if n_surv > 0
            else None
        )
        func_bud_align = (
            float(
                sum(probe_by_pair[pk]["bud_alignment"] for pk in agent_pair_keys)
                / n_surv
            )
            if n_surv > 0
            else None
        )
        func_repro_zero_frac = (
            float(
                sum(
                    probe_by_pair[pk]["repro_zero_vector_steps"]
                    / probe_by_pair[pk]["measured_steps"]
                    for pk in agent_pair_keys
                )
                / n_surv
            )
            if n_surv > 0
            else None
        )

        tank_a_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_a", weight_field="weight_total"
        )
        tank_b_all = _summarize_tank_records(
            pair_assay_entries, tank_key="tank_b", weight_field="weight_total"
        )
        tank_b_bp = summarize_tank_b_body_plans(pair_assay_entries)

        tb_alive = [
            pe
            for pe in pair_assay_entries
            if pe["tank_b"]["status"] in ("ok", "unsettled_development")
        ]
        tb_mean_p0 = _weighted_mean(
            [
                (pe["tank_b"]["evolved"]["dev_p0_cells"], int(pe["weight_total"]))
                for pe in tb_alive
            ]
        )
        tb_mean_p1 = _weighted_mean(
            [
                (pe["tank_b"]["evolved"]["dev_p1_cells"], int(pe["weight_total"]))
                for pe in tb_alive
            ]
        )
        tb_mean_p2 = _weighted_mean(
            [
                (pe["tank_b"]["evolved"]["dev_p2_cells"], int(pe["weight_total"]))
                for pe in tb_alive
            ]
        )

        run_assay_doc = {
            "condition": cname,
            "seed": seed,
            "zero_byproduct_inputs": zbp,
            "separation_speed": float(cfg.separation_config.speed),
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
            "maintenance_accounting_passed": bool(rec["maintenance_accounting_passed"]),
            "agent_births": int(rec["agent_births"]),
            "agent_birth_reserved": int(ev_stats["agent_birth_reserved"]),
            "birth_overlap_rejections": int(ev_stats["birth_overlap_rejections"]),
            "birth_overlap_rejection_rate": ev_stats["birth_overlap_rejection_rate"],
            "cell_limit_bud_rejections": int(ev_stats["cell_limit_bud_rejections"]),
            "cell_limit_birth_rejections": int(ev_stats["cell_limit_birth_rejections"]),
            "cell_limit_rejections": int(ev_stats["cell_limit_rejections"]),
            "buds": int(rec["buds"]),
            "cell_deaths": int(rec["cell_deaths"]),
            "max_generation": int(rec["max_generation"]),
            "max_cells_observed": int(rec["max_cells_observed"]),
            "max_cells_cap_hit_rate": None if cap_hit_rate is None else float(cap_hit_rate),
            "final_cells": final_cells,
            "final_active_agents": int(rec["final_active_agents"]),
            "final_profile0_cells": final_p0,
            "final_profile1_cells": final_p1,
            "final_profile2_cells": final_p2,
            "final_non_stem_cells": int(final_non_stem),
            "final_non_stem_cell_fraction": (
                float(final_non_stem / final_cells) if final_cells > 0 else None
            ),
            "final_mean_agent_nn_dist": spread["final_mean_agent_nn_dist"],
            "final_com_rms_radius": spread["final_com_rms_radius"],
            "final_occupied_tiles": int(spread["final_occupied_tiles"] or 0),
            "cumulative_intake": float(rec["cumulative_intake"]),
            "cumulative_intake_b": float(rec["cumulative_intake_b"]),
            "cumulative_byproduct_excreted": float(
                rec.get("cumulative_byproduct_excreted", 0.0)
            ),
            "cumulative_byproduct_diffused": float(
                rec.get("cumulative_byproduct_diffused", 0.0)
            ),
            "cumulative_byproduct_decayed": float(
                rec.get("cumulative_byproduct_decayed", 0.0)
            ),
            "final_total_byproduct": float(rec.get("final_total_byproduct", 0.0)),
            "final_mean_fertility": (
                float(series["mean_fertility"][-1])
                if series.get("mean_fertility")
                else None
            ),
            "final_min_fertility": (
                float(series["min_fertility"][-1])
                if series.get("min_fertility")
                else None
            ),
            "final_max_fertility": (
                float(series["max_fertility"][-1])
                if series.get("max_fertility")
                else None
            ),
            "mean_maintenance_paid_per_cell_interval": maint_audit[
                "mean_maintenance_paid_per_cell_interval"
            ],
            "structural_mutations_total": int(rec["structural_mutations_total"]),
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
            "mean_interpreter_hamming_from_default": (
                float(sum(interp_dist_from_default) / len(interp_dist_from_default))
                if interp_dist_from_default
                else None
            ),
            "rarefied_unique_genomes": rare_g,
            "rarefied_unique_interpreters": rare_i,
            "rarefied_unique_pairs": rare_p,
            "hamming_within_condition": hamming["within_condition"],
            "hamming_between_body_plans": hamming["between_body_plans"],
            "insitu_body_plan_counts": insitu_bp_counts,
            "insitu_frac_differentiated": insitu_frac_diff,
            # Effective (zero-stripped, dead-end-pruned) wiring & provenance metrics
            "mean_effective_byproduct_edges": _agent_mean_num(
                agent_eff_audits_full, "effective_byproduct_edge_count"
            ),
            "mean_effective_seeded_descendant_edges": _agent_mean_num(
                agent_eff_audits_full, "effective_seeded_descendant_edge_count"
            ),
            "mean_effective_seeded_split_descendant_edges": _agent_mean_num(
                agent_eff_audits_full, "effective_seeded_split_descendant_edge_count"
            ),
            "mean_effective_de_novo_edges": _agent_mean_num(
                agent_eff_audits_full, "effective_de_novo_edge_count"
            ),
            "frac_effective_direct_byproduct_sensing_full": _agent_bool_frac(
                agent_eff_audits_full, "effective_direct_byproduct_sensing_reach"
            ),
            "frac_effective_mediated_byproduct_sensing_full": _agent_bool_frac(
                agent_eff_audits_full, "effective_mediated_byproduct_sensing_reach"
            ),
            "frac_effective_byproduct_sensing_full": _agent_bool_frac(
                agent_eff_audits_full, "effective_byproduct_sensing_reach"
            ),
            "frac_effective_direct_byproduct_sensing_tb_obs": _agent_bool_frac(
                agent_eff_audits_tb, "effective_direct_byproduct_sensing_reach"
            ),
            "frac_effective_mediated_byproduct_sensing_tb_obs": _agent_bool_frac(
                agent_eff_audits_tb, "effective_mediated_byproduct_sensing_reach"
            ),
            "frac_effective_seeded_origin_reach": _agent_bool_frac(
                agent_eff_audits_full, "effective_seeded_origin_reach"
            ),
            "frac_effective_de_novo_origin_reach": _agent_bool_frac(
                agent_eff_audits_full, "effective_de_novo_origin_reach"
            ),
            "frac_effective_direct_env_sensing_full": _agent_bool_frac(
                agent_eff_audits_full, "effective_direct_env_sensing_reach"
            ),
            "frac_effective_mediated_env_sensing_full": _agent_bool_frac(
                agent_eff_audits_full, "effective_mediated_env_sensing_reach"
            ),
            "frac_operable_bend_dynamic_full": _agent_bool_frac(
                agent_eff_audits_full, "operable_bend_dynamic"
            ),
            # 4-state seeded edge fractions (bud vs reproduce separated)
            "seeded_repro_frac_negative": _seeded_state_frac(
                agent_eff_audits_full, "seeded_repro_state_counts", "negative"
            ),
            "seeded_repro_frac_positive": _seeded_state_frac(
                agent_eff_audits_full, "seeded_repro_state_counts", "positive"
            ),
            "seeded_repro_frac_zero": _seeded_state_frac(
                agent_eff_audits_full, "seeded_repro_state_counts", "zero"
            ),
            "seeded_repro_frac_absent": _seeded_state_frac(
                agent_eff_audits_full, "seeded_repro_state_counts", "absent"
            ),
            "seeded_bud_frac_negative": _seeded_state_frac(
                agent_eff_audits_full, "seeded_bud_state_counts", "negative"
            ),
            "seeded_bud_frac_positive": _seeded_state_frac(
                agent_eff_audits_full, "seeded_bud_state_counts", "positive"
            ),
            "seeded_bud_frac_zero": _seeded_state_frac(
                agent_eff_audits_full, "seeded_bud_state_counts", "zero"
            ),
            "seeded_bud_frac_absent": _seeded_state_frac(
                agent_eff_audits_full, "seeded_bud_state_counts", "absent"
            ),
            # Primary functional metric: conditional functional chemotaxis response
            "functional_repro_alignment": func_repro_align,
            "functional_bud_alignment": func_bud_align,
            "functional_repro_zero_vector_fraction": func_repro_zero_frac,
            # Dual-tank summaries
            "tank_a_status_counts_unique": tank_a_all["status_counts_unique"],
            "tank_a_mean_rft_disp": tank_a_all["ok_summary"]["mean_rft_disp"],
            "tank_a_mean_dev_cells": tank_a_all["completed_alive_summary"][
                "mean_dev_cells"
            ],
            "tank_b_status_counts_unique": tank_b_all["status_counts_unique"],
            "tank_b_body_plan_counts_weighted": tank_b_bp["category_counts_weighted"],
            "tank_b_unclassified_by_status_weighted": tank_b_bp[
                "unclassified_by_status_weighted"
            ],
            "tank_b_frac_differentiated": tank_b_bp["frac_differentiated_weighted"],
            "tank_b_mean_dev_cells": tank_b_all["completed_alive_summary"][
                "mean_dev_cells"
            ],
            "tank_b_mean_dev_p0_cells": tb_mean_p0,
            "tank_b_mean_dev_p1_cells": tb_mean_p1,
            "tank_b_mean_dev_p2_cells": tb_mean_p2,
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

    # -----------------------------------------------------------------------
    # Stage-2 Multi-Perturbation Causal Olfaction Ablation (shared speed=0.80)
    # -----------------------------------------------------------------------
    stage2_start = time.monotonic()
    stage2_root = target_dir / "stage2_ablations"
    stage2_items: list[dict] = []
    stage2_rep_plan: list[dict] = []
    runs_without_active_edges: list[tuple[str, int]] = []

    for cname, seed in expected_pairs:
        if cname not in STAGE2_ELIGIBLE_CONDITIONS:
            continue
        if (cname, seed) not in verified_key_set:
            continue
        rec = records_by_key[(cname, seed)]
        if bool(rec.get("extinct", True)) or int(rec.get("final_active_agents", 0)) <= 0:
            continue

        reps = select_effective_stage2_representatives(
            final_genomes_by_key[(cname, seed)],
            max_lineages=cfg.stage2_max_lineages_per_run,
        )
        if not reps:
            runs_without_active_edges.append((cname, seed))
            continue
        for r_idx, rep in enumerate(reps):
            rep_id = f"{cname}__seed_{seed}__rep_{r_idx}"
            rep_dir = stage2_root / cname / f"seed_{seed}" / f"rep_{r_idx}"
            stage2_rep_plan.append(
                {
                    "rep_id": rep_id,
                    "condition": cname,
                    "seed": int(seed),
                    "rep_index": int(r_idx),
                    "separation_speed": float(cfg.separation_config.speed),
                    "timing_only": False,
                    "selection_reason": rep["selection_reason"],
                    "genome_hash": rep["genome_hash"],
                    "interpreter_hash": rep["interpreter_hash"],
                    "surviving_count": int(rep["surviving_count"]),
                    "max_generation": int(rep["max_generation"]),
                    "total_cells": int(rep["total_cells"]),
                    "byproduct_edge_count": int(rep["byproduct_edge_count"]),
                    "byproduct_direct_slots": list(
                        rep["audit_full"].get("byproduct_direct_slots", [])
                    ),
                    "byproduct_mediated_slots": list(
                        rep["audit_full"].get("byproduct_mediated_slots", [])
                    ),
                }
            )
            for pname, pfill, penergy in cfg.stage2_perturbations:
                for zbp in (False, True):
                    arm_tag = "off" if zbp else "on"
                    stage2_items.append(
                        {
                            "kind": "stage2",
                            "task_key": f"S2:{rep_id}:{pname}:{arm_tag}",
                            "rep_id": rep_id,
                            "perturbation_name": pname,
                            "resource_initial_fill": float(pfill),
                            "initial_energy": float(penergy),
                            "zero_byproduct_inputs": zbp,
                            "arm_out_dir": str(rep_dir / f"{pname}_{arm_tag}"),
                            "label": rep_id,
                            "genome": rep["genome"],
                            "interpreter_genome": rep["interpreter_genome"],
                        }
                    )

    # Stage-0 Pilot timing-only fallback when seed 0 has 0 active-olfaction evolved reps
    timing_only_rep_id: str | None = None
    if manifest.get("mode") == "pilot" and not stage2_items and verified_key_set:
        timing_only_rep_id = "pilot_timing_only_handbuilt"
        hand_g = handbuilt_plume_avoiding_genome().to_dict()
        def_i = _DEFAULT_INTERP_15.to_dict()
        rep_dir = stage2_root / "pilot_timing_only_handbuilt"
        for pname, pfill, penergy in cfg.stage2_perturbations:
            for zbp in (False, True):
                arm_tag = "off" if zbp else "on"
                stage2_items.append(
                    {
                        "kind": "stage2",
                        "task_key": f"S2:{timing_only_rep_id}:{pname}:{arm_tag}",
                        "rep_id": timing_only_rep_id,
                        "perturbation_name": pname,
                        "resource_initial_fill": float(pfill),
                        "initial_energy": float(penergy),
                        "zero_byproduct_inputs": zbp,
                        "arm_out_dir": str(rep_dir / f"{pname}_{arm_tag}"),
                        "label": timing_only_rep_id,
                        "genome": hand_g,
                        "interpreter_genome": def_i,
                    }
                )

    if stage2_items:
        print(
            f"Running {len(stage2_items)} Stage-2 olfaction ablation arms "
            f"across {workers_int} worker(s)...",
            flush=True,
        )
    s2_results_map, s2_arm_timings = _execute_stage2_arms_parallel(
        stage2_items=stage2_items,
        cfg=cfg,
        assay_workers=workers_int,
    )
    stage2_elapsed = float(time.monotonic() - stage2_start)

    # Verify Stage-2 metadata.json for every executed Stage-2 arm
    stage2_metadata_failures: list[str] = []
    for item in stage2_items:
        ok_m, m_reasons = verify_run_metadata(
            Path(item["arm_out_dir"]) / "metadata.json",
            expected_cfg=cfg,
            expected_zero_byproduct_inputs=bool(item["zero_byproduct_inputs"]),
            expected_founder_kind=f"stage2_representative:{item['label']}",
            expect_mutations=False,
        )
        if not ok_m:
            stage2_metadata_failures.extend(
                f"{item['task_key']}: {r}" for r in m_reasons
            )

    stage2_by_condition: dict[str, dict] = {
        cname: {
            "separation_speed": float(cfg.separation_config.speed),
            "classification_counts": {k: 0 for k in STAGE2_CLASSIFICATIONS},
            "evaluated_representatives": 0,
            "runs_without_active_edges": [],
            "representatives": [],
        }
        for cname in STAGE2_ELIGIBLE_CONDITIONS
        if cname in cond_meta_by_name
    }
    for cname, seed in runs_without_active_edges:
        if cname in stage2_by_condition:
            stage2_by_condition[cname]["classification_counts"][
                "no_active_olfaction_edges"
            ] += 1
            stage2_by_condition[cname]["runs_without_active_edges"].append(int(seed))

    stage2_detail_payload: dict[str, object] = {
        "perturbations_note": (
            "Deterministic initial-condition robustness perturbations "
            "(name, resource_initial_fill, initial_energy), NOT independent random seeds. "
            "Each representative is evaluated at its source condition's kick_speed."
        ),
        "perturbations": [
            [str(n), float(f), float(e)] for n, f, e in cfg.stage2_perturbations
        ],
        "representatives": [],
        "timing_only_calibration": None,
    }
    s2_timeout_total = 0
    s2_assay_failed_total = 0

    for rep_meta in stage2_rep_plan:
        rep_id = rep_meta["rep_id"]
        pert_map: dict[str, dict] = {}
        for pname, _, _ in cfg.stage2_perturbations:
            pert_map[pname] = {
                "on": s2_results_map[f"S2:{rep_id}:{pname}:on"],
                "off": s2_results_map[f"S2:{rep_id}:{pname}:off"],
            }
        classified = classify_stage2_ablation(
            pert_map,
            rel_threshold=cfg.stage2_rel_threshold,
            abs_threshold=cfg.stage2_abs_threshold,
        )
        s2_timeout_total += int(classified["timeout_arm_count"])
        if classified["classification"] == "assay_failed":
            s2_assay_failed_total += 1
        cname = rep_meta["condition"]
        stage2_by_condition[cname]["classification_counts"][
            classified["classification"]
        ] += 1
        stage2_by_condition[cname]["evaluated_representatives"] += 1

        rep_summary_entry = {**rep_meta, **classified}
        stage2_by_condition[cname]["representatives"].append(rep_summary_entry)
        stage2_detail_payload["representatives"].append(  # type: ignore[union-attr]
            {**rep_summary_entry, "perturbations": pert_map}
        )

    if timing_only_rep_id is not None:
        pert_map_cal: dict[str, dict] = {}
        for pname, _, _ in cfg.stage2_perturbations:
            pert_map_cal[pname] = {
                "on": s2_results_map[f"S2:{timing_only_rep_id}:{pname}:on"],
                "off": s2_results_map[f"S2:{timing_only_rep_id}:{pname}:off"],
            }
        cal_classified = classify_stage2_ablation(
            pert_map_cal,
            rel_threshold=cfg.stage2_rel_threshold,
            abs_threshold=cfg.stage2_abs_threshold,
        )
        s2_timeout_total += int(cal_classified["timeout_arm_count"])
        if cal_classified["classification"] == "assay_failed":
            s2_assay_failed_total += 1
        stage2_detail_payload["timing_only_calibration"] = {
            "timing_only": True,
            "excluded_from_evolved_summary": True,
            "separation_speed": float(cfg.separation_config.speed),
            "genome_kind": "handbuilt_plume_avoiding_genome",
            **cal_classified,
            "perturbations": pert_map_cal,
        }

    measured_stage2_arms = len(s2_arm_timings)
    mean_stage2_arm_seconds = (
        float(sum(s2_arm_timings) / measured_stage2_arms)
        if measured_stage2_arms > 0
        else None
    )
    max_single_stage2_arm_seconds = (
        float(max(s2_arm_timings)) if s2_arm_timings else 0.0
    )

    stage2_summary = {
        "perturbations_note": (
            "Deterministic initial-condition robustness perturbations "
            "(name, resource_initial_fill, initial_energy), NOT independent random seeds. "
            "Evaluated at shared separation_config.speed."
        ),
        "excluded_conditions": ["soil_zero_wired_ablated"],
        "timing_only_used": timing_only_rep_id is not None,
        "timeout_failures": int(s2_timeout_total),
        "assay_failed_count": int(s2_assay_failed_total),
        "by_condition": stage2_by_condition,
    }

    acceptance = evaluate_lowkick_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats=condition_assay_stats,
        part_a_summary=part_a_summary,
        stage2_summary=stage2_summary,
        part_a_metadata_failures=part_a_metadata_failures,
        part_b_metadata_failures=part_b_metadata_failures,
        stage2_metadata_failures=stage2_metadata_failures,
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )

    metric_keys_for_medians = (
        "agent_births",
        "agent_birth_reserved",
        "birth_overlap_rejections",
        "birth_overlap_rejection_rate",
        "cell_limit_bud_rejections",
        "cell_limit_birth_rejections",
        "cell_limit_rejections",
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
        "final_mean_agent_nn_dist",
        "final_com_rms_radius",
        "final_occupied_tiles",
        "cumulative_intake",
        "cumulative_intake_b",
        "cumulative_byproduct_excreted",
        "cumulative_byproduct_diffused",
        "cumulative_byproduct_decayed",
        "final_total_byproduct",
        "final_mean_fertility",
        "final_min_fertility",
        "final_max_fertility",
        "mean_maintenance_paid_per_cell_interval",
        "structural_mutations_total",
        "final_mean_connections",
        "final_mean_hidden_nodes",
        "final_max_connections_cap_fraction",
        "final_max_hidden_cap_fraction",
        "interpreter_mutations_total",
        "mean_interpreter_hamming_from_default",
        "rarefied_unique_genomes",
        "rarefied_unique_interpreters",
        "rarefied_unique_pairs",
        "hamming_within_condition",
        "hamming_between_body_plans",
        "insitu_frac_differentiated",
        "mean_effective_byproduct_edges",
        "mean_effective_seeded_descendant_edges",
        "mean_effective_seeded_split_descendant_edges",
        "mean_effective_de_novo_edges",
        "frac_effective_direct_byproduct_sensing_full",
        "frac_effective_mediated_byproduct_sensing_full",
        "frac_effective_byproduct_sensing_full",
        "frac_effective_direct_byproduct_sensing_tb_obs",
        "frac_effective_mediated_byproduct_sensing_tb_obs",
        "frac_effective_seeded_origin_reach",
        "frac_effective_de_novo_origin_reach",
        "frac_effective_direct_env_sensing_full",
        "frac_effective_mediated_env_sensing_full",
        "frac_operable_bend_dynamic_full",
        "seeded_repro_frac_negative",
        "seeded_repro_frac_positive",
        "seeded_repro_frac_zero",
        "seeded_repro_frac_absent",
        "seeded_bud_frac_negative",
        "seeded_bud_frac_positive",
        "seeded_bud_frac_zero",
        "seeded_bud_frac_absent",
        "functional_repro_alignment",
        "functional_bud_alignment",
        "functional_repro_zero_vector_fraction",
        "tank_a_mean_rft_disp",
        "tank_a_mean_dev_cells",
        "tank_b_frac_differentiated",
        "tank_b_mean_dev_cells",
        "tank_b_mean_dev_p0_cells",
        "tank_b_mean_dev_p1_cells",
        "tank_b_mean_dev_p2_cells",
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
            cat: sum(
                int(r["tank_b_body_plan_counts_weighted"][cat]) for r in c_verified
            )
            for cat in BODY_PLAN_CATEGORIES
        }
        agate = acceptance["condition_assay_gates"][cname]
        conditions_summary[cname] = {
            "separation_speed": float(cfg.separation_config.speed),
            "founder_kind": str(cm["founder_kind"]),
            "expected_runs": len(c_expected),
            "verified_runs": len(c_verified),
            "surviving_runs": sum(1 for r in c_verified if not r["extinct"]),
            "rarefaction_depth": int(cfg.rarefaction_depth),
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
            "per_seed_medians": per_seed_medians,
            "per_seed_runs": c_verified,
        }

    def _compute_functional_chemotaxis_summary(
        seeds_subset: Sequence[int],
        cond_summaries: Mapping[str, dict],
    ) -> dict:
        p_surv = 0
        p_more_neg = 0
        p_paired: dict[str, dict[str, float | bool | None]] = {}
        for seed in seeds_subset:
            r_on = per_run_analysis.get(f"soil_zero_wired_on/seed_{seed}")
            r_ab = per_run_analysis.get(f"soil_zero_wired_ablated/seed_{seed}")
            v_on = (
                r_on["functional_repro_alignment"]
                if (r_on is not None and not r_on["extinct"])
                else None
            )
            v_ab = (
                r_ab["functional_repro_alignment"]
                if (r_ab is not None and not r_ab["extinct"])
                else None
            )
            strictly_more_neg: bool | None = None
            if v_on is not None and v_ab is not None:
                p_surv += 1
                strictly_more_neg = bool(float(v_on) < float(v_ab))
                if strictly_more_neg:
                    p_more_neg += 1
            p_paired[str(seed)] = {
                "soil_zero_wired_on": v_on,
                "soil_zero_wired_ablated": v_ab,
                "strictly_more_negative": strictly_more_neg,
            }
        on_med = (
            cond_summaries.get("soil_zero_wired_on", {})
            .get("per_seed_medians", {})
            .get("functional_repro_alignment", {})
            .get("median")
        )
        ab_med = (
            cond_summaries.get("soil_zero_wired_ablated", {})
            .get("per_seed_medians", {})
            .get("functional_repro_alignment", {})
            .get("median")
        )
        pos_pass = bool(
            on_med is not None and float(on_med) < -0.05 and p_more_neg >= 4
        )
        return {
            "metric_label": "conditional functional chemotaxis response",
            "seeds": [int(s) for s in seeds_subset],
            "pre_declared_repro_median_threshold": -0.05,
            "pre_declared_paired_seed_min_count": 4,
            "soil_zero_wired_on_repro_median": on_med,
            "soil_zero_wired_ablated_repro_median": ab_med,
            "paired_surviving_seeds": int(p_surv),
            "paired_strictly_more_negative_count": int(p_more_neg),
            "positive_criterion_passed": pos_pass,
            "per_seed_paired": p_paired,
        }

    functional_chemotaxis_summary = _compute_functional_chemotaxis_summary(
        actual_seeds, conditions_summary
    )

    # Strict out-of-sample holdout summary (excluding seed 0 observed in initial pilot)
    holdout_seeds = [int(s) for s in actual_seeds if int(s) != 0]
    holdout_seed_set = set(holdout_seeds)
    holdout_conditions: dict[str, dict] = {}
    for cm in conditions_meta:
        cname = cm["name"]
        h_expected = [s for c, s in expected_pairs if c == cname and int(s) in holdout_seed_set]
        h_verified = [
            per_run_analysis[f"{cname}/seed_{s}"]
            for s in h_expected
            if (cname, s) in verified_key_set
        ]
        holdout_conditions[cname] = {
            "expected_runs": len(h_expected),
            "verified_runs": len(h_verified),
            "surviving_runs": sum(1 for r in h_verified if not r["extinct"]),
            "per_seed_medians": {
                mkey: summarize_values([r[mkey] for r in h_verified])
                for mkey in metric_keys_for_medians
            },
        }
    holdout_stage2_by_cond: dict[str, dict] = {}
    for cname, cdoc in stage2_by_condition.items():
        h_counts = {k: 0 for k in STAGE2_CLASSIFICATIONS}
        h_reps = [r for r in cdoc["representatives"] if int(r["seed"]) in holdout_seed_set]
        for r in h_reps:
            h_counts[str(r["classification"])] += 1
        h_no_edge = [int(s) for s in cdoc["runs_without_active_edges"] if int(s) in holdout_seed_set]
        h_counts["no_active_olfaction_edges"] = len(h_no_edge)
        holdout_stage2_by_cond[cname] = {
            "separation_speed": float(cfg.separation_config.speed),
            "classification_counts": h_counts,
            "evaluated_representatives": len(h_reps),
            "runs_without_active_edges": h_no_edge,
            "representatives": h_reps,
        }
    holdout_summary = {
        "note": (
            "Strict out-of-sample holdout seeds excluding seed 0 (which was observed under "
            "2,000 intervals in the initial pilot outputs/lowkick_olfaction_slice4_pilot_s0)."
        ),
        "holdout_seeds": holdout_seeds,
        "conditions": holdout_conditions,
        "functional_chemotaxis_summary": _compute_functional_chemotaxis_summary(
            holdout_seeds, holdout_conditions
        ),
        "stage2_summary": {
            "by_condition": holdout_stage2_by_cond,
        },
    }

    analysis_elapsed = float(time.monotonic() - analysis_start)
    pilot_gate: dict | None = None
    if manifest.get("mode") == "pilot":
        pilot_seed = int(actual_seeds[0]) if actual_seeds else int(cfg.seeds[0])
        divergence_check = _check_pilot_on_ablated_divergence(
            run_dirs_by_key=run_dirs_by_key,
            pilot_seed=pilot_seed,
        )
        pilot_gate = evaluate_pilot_gate(
            part_a_summary=part_a_summary,
            run_records=loaded_records,
            acceptance=acceptance,
            divergence_check=divergence_check,
            cfg=cfg,
            assay_workers=workers_int,
            pilot_analysis_total_seconds=analysis_elapsed,
            pilot_stage2_seconds=stage2_elapsed,
            max_single_assay_arm_seconds=max_single_assay_arm_seconds,
            measured_stage2_arms=measured_stage2_arms,
            mean_stage2_arm_seconds=mean_stage2_arm_seconds,
            max_single_stage2_arm_seconds=max_single_stage2_arm_seconds,
            stage2_timeout_failures=s2_timeout_total,
        )

    summary = {
        "schema_version": 1,
        "mode": manifest.get("mode", "suite"),
        "config": cfg.to_dict(),
        "part_a": part_a_summary,
        "acceptance": acceptance,
        "pilot_gate": pilot_gate,
        "conditions": conditions_summary,
        "functional_chemotaxis_summary": functional_chemotaxis_summary,
        "stage2_summary": stage2_summary,
        "holdout_summary": holdout_summary,
        "assay_workers": int(workers_int),
        "analysis_elapsed_seconds": analysis_elapsed,
        "stage2_elapsed_seconds": stage2_elapsed,
        "max_single_assay_arm_seconds": float(max_single_assay_arm_seconds),
        "measured_stage2_arms": int(measured_stage2_arms),
        "mean_stage2_arm_seconds": mean_stage2_arm_seconds,
        "max_single_stage2_arm_seconds": float(max_single_stage2_arm_seconds),
        "source_hashes": manifest.get("source_hashes", {}),
        "git": manifest.get("git", {}),
    }

    _write_json(target_dir / "suite_summary.json", summary)
    _write_json(target_dir / "developmental_assays.json", all_assays_payload)
    _write_json(target_dir / "stage2_ablations.json", stage2_detail_payload)
    _plot_comparison_figure(
        out_path=target_dir / "lowkick_olfaction_comparison.png",
        cfg=cfg,
        n_actual_seeds=len(actual_seeds),
        conditions_meta=conditions_meta,
        condition_summaries=conditions_summary,
        series_by_condition=series_by_condition,
        stage2_summary=stage2_summary,
    )
    _write_readme(
        out_path=target_dir / "README.md",
        cfg=cfg,
        actual_seeds=actual_seeds,
        summary=summary,
        conditions_meta=conditions_meta,
    )
    return summary


def run_lowkick_olfaction_suite(
    *,
    cfg: LowKickOlfactionConfig,
    out_dir: Path,
    pilot: bool = False,
    assay_workers: int = 1,
) -> dict:
    """Run Slice 4 Option 2 Part A + Part B (18-run suite or 2-condition seed-0 Stage-0 pilot) + analysis."""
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
        else LOWKICK_OLFACTION_CONDITIONS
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

    # Part A: reused hand-built mechanism proof evaluated on Slice 4 Option 2's 11x11 soil + speed=0.80
    run_part_a_mechanism_proof(
        cfg=cfg,
        out_dir=out_path / "part_a",
        conservation_tol=_PILOT_CONSERVATION_TOL if pilot else _CONSERVATION_TOL,
    )

    # Part B: autonomous evolution runs
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    total_runs = len(expected_runs)
    run_idx = 0

    for cond in active_conditions:
        founder_g, founder_label = founder_for_kind(cond.founder_kind)
        for seed in active_seeds:
            run_idx += 1
            run_dir = out_path / "runs" / cond.name / f"seed_{seed}"
            print(
                f"[{run_idx}/{total_runs}] Starting {cond.name} seed={seed} "
                f"(steps={cfg.evolution_steps}, founder={cond.founder_kind}, "
                f"zero_bp={cond.zero_byproduct_inputs}, "
                f"kick_speed={cfg.separation_config.speed:.2f})...",
                flush=True,
            )
            try:
                rec = run_single_ecology(
                    condition=cond.name,
                    seed=int(seed),
                    genome=founder_g.copy(),
                    founder_kind=founder_label,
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
                    byproduct_sensing=True,
                    zero_byproduct_inputs=cond.zero_byproduct_inputs,
                    physics_config=phys_cfg,
                    tissue_bending=True,
                    homogeneous_tissue=cond.homogeneous_tissue,
                    axial_only=cond.axial_only,
                    profile_one_reproduce_enabled=False,
                    interpreter_genome=InterpreterGenome.default(
                        raw_size=15, include_reproduce=True
                    ),
                    interpreter_slot_mutation_prob=cfg.interpreter_slot_mutation_prob,
                    save_final_genomes=True,
                    purpose=(
                        "Strategy D Ecology Track Slice 4 Revised (Option 2): 11x11 dynamic soil "
                        "mosaic x speed=0.80 x amplified weight-scale olfaction causal audit"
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
                    "cumulative_intake_b": -1.0,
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
                f"cells={rec.get('final_cells')} peak={rec.get('max_cells_observed')} "
                f"births={rec.get('agent_births')}",
                flush=True,
            )

    print(
        "Running Slice 4 post-hoc audits, functional chemotaxis probe, "
        "condition-matched Tank A/B assays, Stage-2 ablations, and plotting...",
        flush=True,
    )
    summary = analyze_lowkick_olfaction_suite(
        suite_dir=out_path,
        assay_workers=workers_int,
    )
    print(
        f"Done. acceptance.passed={summary['acceptance']['passed']} "
        f"(analysis={summary['analysis_elapsed_seconds']:.2f}s, "
        f"stage2={summary['stage2_elapsed_seconds']:.2f}s, "
        f"max_assay_arm={summary['max_single_assay_arm_seconds']:.2f}s, "
        f"max_stage2_arm={summary['max_single_stage2_arm_seconds']:.2f}s, "
        f"workers={workers_int})",
        flush=True,
    )
    if summary.get("pilot_gate") is not None:
        pg = summary["pilot_gate"]
        print(
            f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
            f"extrap_full_analysis={pg['extrapolated_full_analysis_minutes']:.2f}min "
            f"extrap_full_total={pg['extrapolated_full_total_minutes']:.2f}min",
            flush=True,
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strategy D Ecology Track Slice 4 Revised (Option 2): 11x11 dynamic soil "
            "mosaic x speed=0.80 x amplified weight-scale 3-condition causal olfaction audit."
        )
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "Run Stage-0 pilot (Part A + seed-0 soil_zero_wired_on & "
            "soil_zero_wired_ablated + Tank A/B & Stage-2) and evaluate pilot gate."
        ),
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Analyze an existing suite directory without re-running Part A / Part B simulations.",
    )
    parser.add_argument(
        "--analysis-out-dir",
        type=Path,
        default=None,
        help="Empty output directory for --analyze-only artifacts.",
    )
    parser.add_argument("--evolution-steps", type=int, default=1500)
    parser.add_argument("--part-a-steps", type=int, default=500)
    parser.add_argument("--stage2-steps", type=int, default=400)
    parser.add_argument("--stage2-timeout-seconds", type=float, default=120.0)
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
        summary = analyze_lowkick_olfaction_suite(
            suite_dir=args.out_dir,
            analysis_out_dir=args.analysis_out_dir,
            assay_workers=args.assay_workers,
            assay_tank_b_grid_size_override=args.assay_tank_b_grid_size,
        )
        print(
            f"Analyze-only done. acceptance.passed={summary['acceptance']['passed']} "
            f"(analysis={summary['analysis_elapsed_seconds']:.2f}s, "
            f"stage2={summary['stage2_elapsed_seconds']:.2f}s, "
            f"workers={args.assay_workers})",
            flush=True,
        )
        if summary.get("pilot_gate") is not None:
            pg = summary["pilot_gate"]
            print(
                f"Stage-0 Pilot Gate: passed={pg['passed']} reasons={pg['reasons']} "
                f"extrap_full_analysis={pg['extrapolated_full_analysis_minutes']:.2f}min "
                f"extrap_full_total={pg['extrapolated_full_total_minutes']:.2f}min",
                flush=True,
            )
        return 0 if summary["acceptance"]["passed"] else 1

    assay_min_post = (
        args.assay_min_post_dev_steps
        if args.assay_min_post_dev_steps is not None
        else min(50, max(1, args.assay_steps // 2))
    )
    cfg = LowKickOlfactionConfig(
        evolution_steps=args.evolution_steps,
        part_a_steps=args.part_a_steps,
        stage2_steps=args.stage2_steps,
        stage2_timeout_seconds=args.stage2_timeout_seconds,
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
    summary = run_lowkick_olfaction_suite(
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
