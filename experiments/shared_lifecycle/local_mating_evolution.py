"""Strategy D (Two-Track Hybrid) — Ecology Track, Slice 5 (M1-a):
Local Facultative NEAT + `InterpreterGenome` Recombination in `SharedLifecycleWorld`.

Shared fixed background regime (composed from Slice 4 Option 2 `LowKickOlfactionConfig`
with `stage2_max_lineages_per_run=1`, max `108` Stage-2 arms across 3 conditions x 6 seeds):
  - `11x11` arena (`regen_per_interval=0.55`) with dynamic `SoilFertilityConfig`
    (`initial=1.0, baseline=1.0, min=0.35, max=2.0, corpse_gain=0.45,
    harvest_depletion=0.02, relaxation=0.01`), `evo_max_age=100`,
    `SeparationConfig(distance=1.5, speed=0.80)`, passive excretion plume
    (`ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)`, `intake_b == 0.0`),
    capability maintenance costs (`CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)`),
    and amplified mutation scale (`weight_std=0.4`, `bias_std=0.1`, `add_weight_range=3.0`).
  - Part A (500 intervals, unmutated, seed 0, `verify_replay=True`, vertical founders at
    `((0.0, -0.6), (0.0, 0.6))`):
      Deterministic recombination mechanism proof (NOT evolutionary advantage) comparing
      `part_a_asexual_neat (r_mate=0.0)` vs `part_a_local_mating (r_mate=2.0)`.
      Founder A carries `(23->34, -6.0)` only and Founder B carries `(24->35, -6.0)` only
      (both with `profile_logit[2]` node 38 bias `+1.0`). Local mating recombines the two
      complementary 1D partial sensors into the exact canonical dual-edge 2D plume-avoiding
      recombinant (verified by exact `genome_hash` match in `lineage.json` and
      `probe_functional_chemotaxis` all-4-gradient `< 0.0` alignment).
      Note: `founder_i_*` and `shared_scarce_tiles` track first-parent (maternal) lineage only.
  - Part B (3 conditions x 6 seeds `0..5` x `1,500` intervals = `18` runs, founder
    `minimal_hinged_bending_founder_25in()` unwired de novo, `compact_events=True`,
    `save_final_genomes=True`, `verify_replay=True`):
      1. `mating_local`: `LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0, compatibility_config=None)`
      2. `mating_speciated`: `LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0, compatibility_config=CompatibilityConfig(distance_threshold=0.75))`
      3. `asexual_neat_control`: `LocalMatingConfig(mating_radius=0.0, crossover_prob=1.0, compatibility_config=None)`
      Part B is framed as a **descriptive comparison** across recombination, innovation/species
      diversity, differentiation, and olfaction (not an arbitrary pass/fail primary hypothesis
      gate), while strictly enforcing `asexual_neat_control` `sexual_births == 0` in BOTH Pilot
      and Production acceptance.
      Note: `separation_distance=1.5 < mating_radius=2.0` permits kin/parent-offspring mating;
      `heterozygous_sexual_births` and `partner_compatibility_distance` quantify actual genetic
      recombination diversity rather than conflating kin matings with outcrossing.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.capability_cost_evolution import (
    BODY_PLAN_CATEGORIES,
    _canonical_cost_config_hash,
    classify_insitu_agents_from_snapshot,
    compute_body_plan_interpreter_hamming,
    summarize_tank_b_body_plans,
    verify_maintenance_accounting,
)
from experiments.shared_lifecycle.chemical_plume_evolution import (
    STAGE2_CLASSIFICATIONS,
    _CONSERVATION_TOL,
    _PILOT_CONSERVATION_TOL,
    _canonical_byproduct_config_hash,
    _compute_spatial_spread_from_snapshot,
    classify_stage2_ablation,
    evaluate_suite_acceptance,
    handbuilt_plume_avoiding_genome,
    minimal_hinged_bending_founder_25in,
    run_dual_tank_assay_for_pair,
)
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.lowkick_olfaction_evolution import (
    LowKickOlfactionConfig,
    _compute_cap_hit_rate,
    _execute_stage2_arms_parallel,
    _mapping_matches,
    _precompute_assay_arms_parallel,
    _read_events_stats,
    _source_hashes as _slice4_source_hashes,
    audit_effective_byproduct_wiring,
    probe_functional_chemotaxis,
    select_effective_stage2_representatives,
    verify_run_metadata,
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
    exact_rarefied_unique_count,
    interpreter_hamming_distance,
    summarize_values,
)
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    NEATGenome,
    NodeGene,
    speciate,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import LocalMatingConfig, _genome_hash

PART_A_FOUNDER_KIND = "part_a_complementary_chem_founders"
PART_B_FOUNDER_KIND = "minimal_hinged_bending_founder_25in"

STAGE2_ELIGIBLE_CONDITIONS: tuple[str, ...] = (
    "mating_local",
    "mating_speciated",
    "asexual_neat_control",
)


@dataclass(frozen=True)
class LocalMatingCondition:
    name: str
    label: str
    color: str
    zero_byproduct_inputs: bool = False
    use_capability_cost: bool = True
    homogeneous_tissue: bool = False
    axial_only: bool = False


LOCAL_MATING_CONDITIONS: tuple[LocalMatingCondition, ...] = (
    LocalMatingCondition(
        name="mating_local",
        label="NEAT Local Mating",
        color="#1f77b4",
    ),
    LocalMatingCondition(
        name="mating_speciated",
        label="NEAT Speciated Mating",
        color="#2ca02c",
    ),
    LocalMatingCondition(
        name="asexual_neat_control",
        label="NEAT Asexual Control",
        color="#ff7f0e",
    ),
)

_CONDITION_BY_NAME: dict[str, LocalMatingCondition] = {
    c.name: c for c in LOCAL_MATING_CONDITIONS
}


def _default_slice5_base_config() -> LowKickOlfactionConfig:
    """Slice 4 Option 2 defaults with explicit stage2_max_lineages_per_run=1 (max 108 arms)."""
    return LowKickOlfactionConfig(stage2_max_lineages_per_run=1)


@dataclass(frozen=True)
class LocalMatingEvolutionConfig:
    """Composition-based configuration for Strategy D Slice 5 (M1-a)."""

    base_config: LowKickOlfactionConfig = field(
        default_factory=_default_slice5_base_config
    )
    mating_local_config: LocalMatingConfig = field(
        default_factory=lambda: LocalMatingConfig(
            mating_radius=2.0, crossover_prob=1.0, compatibility_config=None
        )
    )
    mating_speciated_config: LocalMatingConfig = field(
        default_factory=lambda: LocalMatingConfig(
            mating_radius=2.0,
            crossover_prob=1.0,
            compatibility_config=CompatibilityConfig(distance_threshold=0.75),
        )
    )
    asexual_neat_config: LocalMatingConfig = field(
        default_factory=lambda: LocalMatingConfig(
            mating_radius=0.0, crossover_prob=1.0, compatibility_config=None
        )
    )
    part_a_founder_positions: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, -0.6),
        (0.0, 0.6),
    )
    pilot_max_analysis_minutes: float = 20.0

    def __post_init__(self) -> None:
        if not isinstance(self.base_config, LowKickOlfactionConfig):
            raise ValueError("base_config must be a LowKickOlfactionConfig")
        for fname in (
            "mating_local_config",
            "mating_speciated_config",
            "asexual_neat_config",
        ):
            if not isinstance(getattr(self, fname), LocalMatingConfig):
                raise ValueError(f"{fname} must be a LocalMatingConfig")
        if self.asexual_neat_config.mating_radius != 0.0:
            raise ValueError(
                "asexual_neat_config must have mating_radius == 0.0"
            )
        if self.mating_speciated_config.compatibility_config is None:
            raise ValueError(
                "mating_speciated_config must define compatibility_config"
            )
        if (
            not isinstance(self.part_a_founder_positions, Sequence)
            or isinstance(self.part_a_founder_positions, (str, bytes))
            or len(self.part_a_founder_positions) != 2
        ):
            raise ValueError("part_a_founder_positions must contain two 2D positions")
        norm_pos: list[tuple[float, float]] = []
        for pos in self.part_a_founder_positions:
            if (
                not isinstance(pos, Sequence)
                or isinstance(pos, (str, bytes))
                or len(pos) != 2
            ):
                raise ValueError("part_a_founder_positions entries must be 2D tuples")
            x, y = float(pos[0]), float(pos[1])
            if (
                isinstance(pos[0], bool)
                or isinstance(pos[1], bool)
                or not (math.isfinite(x) and math.isfinite(y))
            ):
                raise ValueError("part_a_founder_positions must be finite reals")
            norm_pos.append((x, y))
        if math.dist(norm_pos[0], norm_pos[1]) < 1.0:
            raise ValueError(
                "part_a_founder_positions must be at least 1.0 (one cell diameter) apart"
            )
        object.__setattr__(
            self, "part_a_founder_positions", (norm_pos[0], norm_pos[1])
        )
        max_an = _require_finite_real(
            self.pilot_max_analysis_minutes,
            "pilot_max_analysis_minutes",
            allow_zero=False,
        )
        object.__setattr__(self, "pilot_max_analysis_minutes", max_an)

    def mating_config_for(self, condition_name: str) -> LocalMatingConfig:
        if condition_name == "mating_local":
            return self.mating_local_config
        if condition_name == "mating_speciated":
            return self.mating_speciated_config
        if condition_name == "asexual_neat_control":
            return self.asexual_neat_config
        raise ValueError(f"unknown local mating condition: {condition_name!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "base_config": self.base_config.to_dict(),
            "mating_local_config": self.mating_local_config.to_dict(),
            "mating_speciated_config": self.mating_speciated_config.to_dict(),
            "asexual_neat_config": self.asexual_neat_config.to_dict(),
            "part_a_founder_positions": [
                list(p) for p in self.part_a_founder_positions
            ],
            "pilot_max_analysis_minutes": float(self.pilot_max_analysis_minutes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LocalMatingEvolutionConfig:
        expected_keys = {
            "base_config",
            "mating_local_config",
            "mating_speciated_config",
            "asexual_neat_config",
            "part_a_founder_positions",
            "pilot_max_analysis_minutes",
        }
        if not isinstance(data, Mapping) or set(data.keys()) != expected_keys:
            raise ValueError("invalid LocalMatingEvolutionConfig dictionary keys")
        raw_pos = data["part_a_founder_positions"]
        if not isinstance(raw_pos, Sequence) or len(raw_pos) != 2:
            raise ValueError("invalid part_a_founder_positions")
        pos_tuple = (
            (float(raw_pos[0][0]), float(raw_pos[0][1])),
            (float(raw_pos[1][0]), float(raw_pos[1][1])),
        )
        return cls(
            base_config=LowKickOlfactionConfig.from_dict(data["base_config"]),  # type: ignore[arg-type]
            mating_local_config=LocalMatingConfig.from_dict(
                data["mating_local_config"]  # type: ignore[arg-type]
            ),
            mating_speciated_config=LocalMatingConfig.from_dict(
                data["mating_speciated_config"]  # type: ignore[arg-type]
            ),
            asexual_neat_config=LocalMatingConfig.from_dict(
                data["asexual_neat_config"]  # type: ignore[arg-type]
            ),
            part_a_founder_positions=pos_tuple,
            pilot_max_analysis_minutes=float(data["pilot_max_analysis_minutes"]),  # type: ignore[arg-type]
        )


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_slice4_source_hashes(root))
    rel = "experiments/shared_lifecycle/local_mating_evolution.py"
    hashes[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    return hashes


# ---------------------------------------------------------------------------
# Part A: Complementary 1D Founders & Deterministic Recombination Mechanism Proof
# ---------------------------------------------------------------------------


def _with_p2_skeleton_bias(base: CPPNGenome) -> tuple[NodeGene, ...]:
    """Set node 38 (output_ids[13] = profile_logit[2]) bias to +1.0."""
    return tuple(
        NodeGene(n.id, n.activation, 1.0 if n.id == 38 else n.bias)
        for n in base.nodes
    )


def part_a_founder_a_genome() -> CPPNGenome:
    """25->15 Part A Founder A: P2 bias (+1.0 on node 38) + x-gradient edge (23->34, -6.0) only."""
    base = minimal_hinged_bending_founder_25in()
    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=_with_p2_skeleton_bias(base),
        connections=base.connections + (ConnectionGene(23, 34, -6.0),),
        output_ids=base.output_ids,
    )


def part_a_founder_b_genome() -> CPPNGenome:
    """25->15 Part A Founder B: P2 bias (+1.0 on node 38) + y-gradient edge (24->35, -6.0) only."""
    base = minimal_hinged_bending_founder_25in()
    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=_with_p2_skeleton_bias(base),
        connections=base.connections + (ConnectionGene(24, 35, -6.0),),
        output_ids=base.output_ids,
    )


def part_a_expected_dual_edge_genome() -> CPPNGenome:
    """Exact canonical dual-edge 2D plume-avoiding recombinant of Founder A and Founder B."""
    base = minimal_hinged_bending_founder_25in()
    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=_with_p2_skeleton_bias(base),
        connections=base.connections
        + (ConnectionGene(23, 34, -6.0), ConnectionGene(24, 35, -6.0)),
        output_ids=base.output_ids,
    )


def verify_local_mating_run_metadata(
    meta_path: Path,
    *,
    expected_cfg: LocalMatingEvolutionConfig,
    expected_mating_config: LocalMatingConfig | None,
    expected_zero_byproduct_inputs: bool,
    expected_founder_kind: str,
    expect_mutations: bool,
) -> tuple[bool, list[str]]:
    """Verify Slice 4 background contract AND exact mating_config in metadata.json."""
    ok, reasons = verify_run_metadata(
        meta_path,
        expected_cfg=expected_cfg.base_config,
        expected_zero_byproduct_inputs=expected_zero_byproduct_inputs,
        expected_founder_kind=expected_founder_kind,
        expect_mutations=expect_mutations,
    )
    all_reasons = list(reasons)
    if not meta_path.is_file():
        return False, all_reasons
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return False, all_reasons + ["invalid_metadata_json_format"]
    except (OSError, ValueError) as exc:
        return False, all_reasons + [f"unreadable_metadata_json: {exc}"]

    if expected_mating_config is None:
        if "mating_config" in meta:
            all_reasons.append(
                f"unexpected metadata.mating_config={meta.get('mating_config')!r} (expected omitted)"
            )
    else:
        exp_mc = expected_mating_config.to_dict()
        if not _mapping_matches(meta.get("mating_config"), exp_mc):
            all_reasons.append(
                f"metadata.mating_config={meta.get('mating_config')!r} != {exp_mc!r}"
            )
    return len(all_reasons) == 0, all_reasons


def run_part_a_recombination_proof(
    *,
    cfg: LocalMatingEvolutionConfig,
    out_dir: Path,
    conservation_tol: float = _CONSERVATION_TOL,
) -> dict:
    """Part A: Deterministic recombination mechanism proof (NOT evolutionary advantage).

    Runs two unmutated paired-founder rollouts (seed 0, vertical founder placement
    `cfg.part_a_founder_positions`, `verify_replay=True`):
      - `part_a_asexual_neat` (`r_mate = 0.0`): asexual NEAT baseline; must produce births
        with 0 sexual births and 0 dual-edge recombinants.
      - `part_a_local_mating` (`r_mate = 2.0`): local facultative mating; must produce
        >= 1 sexual birth and >= 1 exact canonical dual-edge recombinant (matched by
        `genome_hash` across `lineage.json`), whose `probe_functional_chemotaxis` exhibits
        negative `repro_alignment` on all 4 gradients and beats `min(A, B) - 0.1`.
    """
    t0 = time.monotonic()
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty Part A directory: {out_path}"
        )
    ensure_dir(out_path)

    base = cfg.base_config
    founder_a = part_a_founder_a_genome()
    founder_b = part_a_founder_b_genome()
    expected_dual = part_a_expected_dual_edge_genome()
    expected_dual_hash = _genome_hash(expected_dual)
    default_interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    probe_a = probe_functional_chemotaxis(founder_a, default_interp)
    probe_b = probe_functional_chemotaxis(founder_b, default_interp)
    probe_dual = probe_functional_chemotaxis(expected_dual, default_interp)

    phys_cfg = base.make_rft_physics_config()
    res_cfg = base.make_evo_resource_config()
    cost_cfg = base.make_evo_cost_config(use_capability_cost=True)
    death_cfg = base.make_evo_death_config()

    run_specs = (
        ("part_a_asexual_neat", cfg.asexual_neat_config),
        ("part_a_local_mating", cfg.mating_local_config),
    )

    runs_doc: dict[str, dict] = {}
    reasons: list[str] = []

    for run_name, mating_cfg in run_specs:
        rdir = out_path / run_name
        rec = run_single_ecology(
            condition=run_name,
            seed=0,
            genome=founder_a.copy(),
            second_genome=founder_b.copy(),
            founder_positions=cfg.part_a_founder_positions,
            founder_kind=PART_A_FOUNDER_KIND,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=base.separation_config,
            mutation_config=None,
            structural_mutation_config=None,
            mating_config=mating_cfg,
            initial_energy=base.evo_initial_energy,
            energy_max=base.evo_energy_max,
            max_cells=base.max_cells,
            control_steps=base.part_a_steps,
            max_control_intervals=base.part_a_steps,
            timeout_seconds=base.timeout_seconds,
            out_dir=rdir,
            compact_events=True,
            verify_replay=True,
            bond_energy_transfer_rate=base.evo_bond_energy_transfer_rate,
            environment_sensing=True,
            bond_signaling=False,
            byproduct_sensing=True,
            zero_byproduct_inputs=False,
            physics_config=phys_cfg,
            tissue_bending=True,
            homogeneous_tissue=False,
            axial_only=False,
            profile_one_reproduce_enabled=False,
            interpreter_genome=default_interp,
            interpreter_slot_mutation_prob=0.0,
            save_final_genomes=True,
            purpose=(
                "Strategy D Slice 5 Part A: deterministic local NEAT recombination "
                "mechanism proof (not evolutionary advantage); founder_i_* and "
                "shared_scarce_tiles reflect first-parent (maternal) lineage only"
            ),
        )
        lineage_rows = json.loads((rdir / "lineage.json").read_text(encoding="utf-8"))
        recombinant_rows = [
            row
            for row in lineage_rows
            if row.get("parent_agent_id") is not None
            and str(row.get("genome_hash")) == expected_dual_hash
        ]
        first_recomb_interval = (
            min(int(r["birth_control_interval"]) for r in recombinant_rows)
            if recombinant_rows
            else None
        )
        surviving_recombs = sum(1 for r in recombinant_rows if bool(r.get("alive")))
        meta_ok, meta_reasons = verify_local_mating_run_metadata(
            rdir / "metadata.json",
            expected_cfg=cfg,
            expected_mating_config=mating_cfg,
            expected_zero_byproduct_inputs=False,
            expected_founder_kind=PART_A_FOUNDER_KIND,
            expect_mutations=False,
        )

        rec_out = dict(rec)
        rec_out["dual_edge_recombinant_births"] = int(len(recombinant_rows))
        rec_out["dual_edge_recombinant_surviving"] = int(surviving_recombs)
        rec_out["first_dual_edge_recombinant_interval"] = first_recomb_interval
        rec_out["metadata_valid"] = bool(meta_ok)
        rec_out["metadata_reasons"] = list(meta_reasons)
        runs_doc[run_name] = rec_out
        _write_json(rdir / "run_record.json", rec_out)

        if rec_out.get("status") != "completed":
            reasons.append(f"{run_name}: status={rec_out.get('status')!r}")
        if rec_out.get("completed_intervals") != int(base.part_a_steps):
            reasons.append(
                f"{run_name}: completed_intervals={rec_out.get('completed_intervals')} != {base.part_a_steps}"
            )
        if rec_out.get("replay_exact_match") is not True:
            reasons.append(
                f"{run_name}: replay_exact_match={rec_out.get('replay_exact_match')!r}"
            )
        if int(rec_out.get("non_stem_agent_births", -1)) != 0:
            reasons.append(
                f"{run_name}: non_stem_agent_births={rec_out.get('non_stem_agent_births')}"
            )
        if float(rec_out.get("cumulative_intake_b", -1.0)) != 0.0:
            reasons.append(
                f"{run_name}: cumulative_intake_b={rec_out.get('cumulative_intake_b')!r} != 0.0"
            )
        for err_k in (
            "max_resource_conservation_error",
            "max_cell_energy_conservation_error",
        ):
            ev = rec_out.get(err_k)
            if ev is None or not math.isfinite(float(ev)) or float(ev) > float(conservation_tol):
                reasons.append(f"{run_name}: {err_k}={ev!r} > {conservation_tol}")
        if not meta_ok:
            reasons.append(f"{run_name}: metadata_invalid={meta_reasons}")

    asex = runs_doc["part_a_asexual_neat"]
    mate = runs_doc["part_a_local_mating"]
    if int(asex.get("agent_births", 0)) < 1:
        reasons.append(
            f"part_a_asexual_neat: agent_births={asex.get('agent_births')} < 1"
        )
    if int(asex.get("sexual_births", -1)) != 0:
        reasons.append(
            f"part_a_asexual_neat: sexual_births={asex.get('sexual_births')} != 0"
        )
    if int(asex.get("dual_edge_recombinant_births", -1)) != 0:
        reasons.append(
            f"part_a_asexual_neat: dual_edge_recombinant_births={asex.get('dual_edge_recombinant_births')} != 0"
        )
    if int(mate.get("sexual_births", 0)) < 1:
        reasons.append(
            f"part_a_local_mating: sexual_births={mate.get('sexual_births')} < 1"
        )
    if int(mate.get("dual_edge_recombinant_births", 0)) < 1:
        reasons.append(
            f"part_a_local_mating: dual_edge_recombinant_births={mate.get('dual_edge_recombinant_births')} < 1"
        )

    # Probe gate on exact canonical dual-edge recombinant.
    dual_per_grad = probe_dual["per_gradient"]
    all_4_negative = all(
        float(v["repro_alignment"]) < 0.0 for v in dual_per_grad.values()
    )
    min_founder_align = min(
        float(probe_a["repro_alignment"]), float(probe_b["repro_alignment"])
    )
    dual_align = float(probe_dual["repro_alignment"])
    beats_founders = dual_align < (min_founder_align - 0.1)
    if not all_4_negative:
        reasons.append(
            f"dual-edge recombinant probe not negative on all 4 gradients: {dual_per_grad}"
        )
    if not beats_founders:
        reasons.append(
            f"dual-edge recombinant repro_alignment={dual_align:.4f} not < min(A,B)-0.1 ({min_founder_align - 0.1:.4f})"
        )

    elapsed = float(time.monotonic() - t0)
    summary = {
        "schema_version": 1,
        "evidence_label": (
            "deterministic_recombination_mechanism_proof_not_evolutionary_advantage"
        ),
        "maternal_lineage_note": (
            "Paired-founder series founder_i_* and shared_scarce_tiles track "
            "first-parent (maternal) lineage only; biparental ancestry is recorded "
            "in lineage.json via second_parent_agent_id."
        ),
        "founder_positions": [list(p) for p in cfg.part_a_founder_positions],
        "expected_dual_edge_genome_hash": expected_dual_hash,
        "functional_chemotaxis_probe": {
            "founder_a": probe_a,
            "founder_b": probe_b,
            "dual_edge_recombinant": probe_dual,
            "all_four_gradients_negative": bool(all_4_negative),
            "min_founder_repro_alignment": float(min_founder_align),
            "dual_repro_alignment": float(dual_align),
            "beats_min_founder_by_0_1": bool(beats_founders),
        },
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "elapsed_seconds": elapsed,
        "runs": runs_doc,
    }
    _write_json(out_path / "part_a_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# NEAT final_genomes validation, acceptance, and Stage-0 Pilot Gate
# ---------------------------------------------------------------------------


def _load_and_validate_neat_final_genomes(
    run_dir: Path, *, expected_active_agents: int | None
) -> tuple[bool, str | None, list[dict]]:
    ok, err, rows = _load_and_validate_final_genomes(
        run_dir, expected_active_agents=expected_active_agents
    )
    if not ok:
        return False, err, []
    for idx, row in enumerate(rows):
        if "neat_genome" not in row or row["neat_genome"] is None:
            return False, f"missing_neat_genome_at_index_{idx}", []
        try:
            NEATGenome.from_dict(row["neat_genome"])
        except Exception as exc:
            return False, f"invalid_neat_genome_entry_{idx}: {exc}", []
    return True, None, rows


def _extract_mating_event_diagnostics(
    events_lifecycle_path: Path,
) -> tuple[bool, str | None, dict]:
    if not events_lifecycle_path.is_file():
        return False, "missing_events_lifecycle", {}
    try:
        events = json.loads(events_lifecycle_path.read_text(encoding="utf-8"))
        if not isinstance(events, list):
            return False, "invalid_events_lifecycle_format", {}
    except (OSError, ValueError) as exc:
        return False, f"unreadable_events_lifecycle: {exc}", {}

    mated_compat_dists: list[float] = []
    mated_spatial_dists: list[float] = []
    interp_xover_differing = 0
    for ev in events:
        if ev.get("event") == "agent_birth" and ev.get("status") == "born":
            if ev.get("mated"):
                cd = ev.get("partner_compatibility_distance")
                if cd is not None:
                    mated_compat_dists.append(float(cd))
                md = ev.get("mating_distance")
                if md is not None:
                    mated_spatial_dists.append(float(md))
                ix = ev.get("interpreter_crossover")
                if isinstance(ix, dict) and int(ix.get("differing_slots", 0)) > 0:
                    interp_xover_differing += 1

    return (
        True,
        None,
        {
            "partner_compatibility_distance_summary": summarize_values(
                mated_compat_dists
            ),
            "mean_mating_distance": (
                float(sum(mated_spatial_dists) / len(mated_spatial_dists))
                if mated_spatial_dists
                else None
            ),
            "interpreter_crossover_differing_events": int(interp_xover_differing),
        },
    )


def evaluate_local_mating_acceptance(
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
    """Strict acceptance gate across Part A, Part B, Tank A/B, Stage-2, metadata, and asexual_neat_control."""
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

    # Enforce asexual_neat_control sexual_births == 0 in BOTH Pilot and Production acceptance!
    by_key = {(str(r["condition"]), int(r["seed"])): r for r in run_records}
    for cname, seed in expected_pairs:
        if cname == "asexual_neat_control":
            rec = by_key.get((cname, int(seed)))
            if rec is not None and rec.get("status") == "completed":
                sb = rec.get("sexual_births")
                if sb is None or int(sb) != 0:
                    bad_part_b.add((cname, int(seed)))
                    failures.append(
                        {
                            "condition": cname,
                            "seed": int(seed),
                            "reasons": [
                                f"asexual_neat_control sexual_births={sb!r} != 0"
                            ],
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


def evaluate_local_mating_pilot_gate(
    *,
    part_a_summary: Mapping[str, object] | None,
    run_records: Sequence[dict],
    per_run_analysis: Mapping[str, dict],
    acceptance: Mapping[str, object],
    cfg: LocalMatingEvolutionConfig,
    assay_workers: int,
    pilot_analysis_total_seconds: float,
    pilot_stage2_seconds: float,
    max_single_assay_arm_seconds: float,
    measured_stage2_arms: int,
    mean_stage2_arm_seconds: float | None,
    max_single_stage2_arm_seconds: float,
    stage2_timeout_failures: int,
) -> dict:
    """Evaluate all Stage-0 Pilot Gate criteria for Slice 5 (3 seed-0 conditions + Part A)."""
    base = cfg.base_config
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

    n_pilot_expected = len(LOCAL_MATING_CONDITIONS)
    if len(run_records) != n_pilot_expected:
        reasons.append(
            f"expected {n_pilot_expected} pilot Part B runs, got {len(run_records)}"
        )

    sum_main = 0.0
    sum_replay = 0.0
    per_run_timing: dict[str, dict] = {}
    speciated_filter_untriggered = False
    mating_local_compat_dist: dict | None = None

    for rec in run_records:
        cname = str(rec.get("condition"))
        seed = int(rec.get("seed", 0))
        elapsed = rec.get("elapsed_seconds")
        replay_elapsed = rec.get("replay_elapsed_seconds")
        res_err = rec.get("max_resource_conservation_error")
        cell_err = rec.get("max_cell_energy_conservation_error")
        cap_hit = rec.get("max_cells_cap_hit_rate")
        sex_births = rec.get("sexual_births")
        incompat_skips = rec.get("incompatible_mating_skips")

        if rec.get("status") != "completed":
            reasons.append(f"{cname}: status={rec.get('status')!r}")
        if rec.get("completed_intervals") != int(base.evolution_steps):
            reasons.append(
                f"{cname}: completed_intervals={rec.get('completed_intervals')} != {base.evolution_steps}"
            )
        if rec.get("replay_exact_match") is not True:
            reasons.append(
                f"{cname}: replay_exact_match={rec.get('replay_exact_match')!r}"
            )
        if (
            bool(rec.get("extinct", True))
            or int(rec.get("final_cells", 0)) <= 0
            or int(rec.get("final_active_agents", 0)) <= 0
        ):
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
            or float(cap_hit) > float(base.pilot_max_cells_cap_hit_rate)
        ):
            reasons.append(
                f"{cname}: max_cells_cap_hit_rate={cap_hit!r} > {base.pilot_max_cells_cap_hit_rate}"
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

        cgate = acceptance.get("condition_assay_gates", {}).get(cname, {})  # type: ignore[union-attr]
        if (
            cgate.get("analytical_drift_status") != "passed"
            or int(cgate.get("evaluated_pairs", 0)) <= 0
        ):
            reasons.append(
                f"{cname}: analytical_drift_status={cgate.get('analytical_drift_status')!r}, "
                f"evaluated_pairs={cgate.get('evaluated_pairs')!r}"
            )

        # Mating-specific Pilot criteria
        if cname == "asexual_neat_control":
            if sex_births is None or int(sex_births) != 0:
                reasons.append(
                    f"asexual_neat_control: sexual_births={sex_births!r} != 0"
                )
        elif cname == "mating_local":
            if sex_births is None or int(sex_births) <= 0:
                reasons.append(
                    f"mating_local: sexual_births={sex_births!r} <= 0"
                )
            an_row = per_run_analysis.get(f"{cname}/seed_{seed}")
            if an_row is not None:
                mating_local_compat_dist = an_row.get(
                    "partner_compatibility_distance_summary"
                )
        elif cname == "mating_speciated":
            if sex_births is None or int(sex_births) <= 0:
                reasons.append(
                    f"mating_speciated: sexual_births={sex_births!r} <= 0"
                )
            if incompat_skips is None or int(incompat_skips) <= 0:
                speciated_filter_untriggered = True
                reasons.append(
                    f"mating_speciated: filter_untriggered (incompatible_mating_skips={incompat_skips!r} == 0); "
                    "halt for threshold recalibration before launching production"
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
            "sexual_births": None if sex_births is None else int(sex_births),
            "heterozygous_sexual_births": rec.get("heterozygous_sexual_births"),
            "incompatible_mating_skips": (
                None if incompat_skips is None else int(incompat_skips)
            ),
            "mean_partner_compatibility_distance": rec.get(
                "mean_partner_compatibility_distance"
            ),
            "total_innovations": rec.get("total_innovations"),
            "final_cells": int(rec.get("final_cells", 0)),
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
    n_full_conditions = len(LOCAL_MATING_CONDITIONS)
    n_stage2_conditions = len(STAGE2_ELIGIBLE_CONDITIONS)
    n_full_seeds = len(base.seeds)
    full_suite_runs = int(n_full_conditions) * int(n_full_seeds)
    max_stage2_arms = (
        int(n_stage2_conditions)
        * int(n_full_seeds)
        * int(base.stage2_max_lineages_per_run)
        * len(base.stage2_perturbations)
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
    if extrap_analysis_min > float(cfg.pilot_max_analysis_minutes):
        reasons.append(
            f"extrapolated_full_analysis_minutes={extrap_analysis_min:.2f} > {cfg.pilot_max_analysis_minutes:.1f}"
        )
    if extrap_total_min > 120.0:
        reasons.append(
            f"extrapolated_full_total_minutes={extrap_total_min:.2f} > 120.0"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "mating_speciated_filter_untriggered": bool(speciated_filter_untriggered),
        "mating_local_partner_compatibility_distance_summary": mating_local_compat_dist,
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
        "pilot_max_analysis_minutes": float(cfg.pilot_max_analysis_minutes),
        "extrapolated_full_analysis_minutes": float(extrap_analysis_min),
        "extrapolated_full_total_minutes": float(extrap_total_min),
    }


# ---------------------------------------------------------------------------
# Plotting & README
# ---------------------------------------------------------------------------


def _plot_part_a_figure(
    *,
    out_path: Path,
    part_a_summary: Mapping[str, object] | None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=150)
    fig.suptitle(
        "Strategy D Slice 5 Part A: Deterministic Local NEAT Recombination Mechanism Proof\n"
        "(Unmutated complementary 1D founders; mechanism verification, NOT evolutionary advantage)",
        fontsize=10.8,
        fontweight="bold",
    )

    ax1, ax2 = axes
    if part_a_summary is None or "runs" not in part_a_summary:
        for ax in axes:
            ax.text(0.5, 0.5, "Part A summary missing", ha="center", va="center")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    runs = part_a_summary["runs"]  # type: ignore[index]
    asex = runs.get("part_a_asexual_neat", {})
    mate = runs.get("part_a_local_mating", {})

    labels = ["Asexual NEAT\n(r_mate = 0.0)", "Local Mating\n(r_mate = 2.0)"]
    x = np.arange(2, dtype=float)
    w = 0.25
    total_b = [int(asex.get("agent_births", 0)), int(mate.get("agent_births", 0))]
    sex_b = [int(asex.get("sexual_births", 0)), int(mate.get("sexual_births", 0))]
    recomb_b = [
        int(asex.get("dual_edge_recombinant_births", 0)),
        int(mate.get("dual_edge_recombinant_births", 0)),
    ]
    b1 = ax1.bar(x - w, total_b, w, color="#4c78a8", label="Total agent births")
    b2 = ax1.bar(x, sex_b, w, color="#54a24b", label="Sexual births")
    b3 = ax1.bar(
        x + w, recomb_b, w, color="#e45756", label="Exact dual-edge recombinants"
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max(1.0, 0.02 * max(total_b + [1])),
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    ax1.set_ylim(0.0, max(1.0, float(max(total_b + [1])) * 1.28))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Count over rollout")
    ax1.set_title("1. Offspring Births & Dual-Edge Recombinant Creation")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper right")

    probe = part_a_summary.get("functional_chemotaxis_probe", {})
    p_a = probe.get("founder_a", {})
    p_b = probe.get("founder_b", {})
    p_d = probe.get("dual_edge_recombinant", {})
    grad_keys = ["(+0.2,+0.0)", "(-0.2,+0.0)", "(+0.0,+0.2)", "(+0.0,-0.2)"]
    g_labels = ["+x", "-x", "+y", "-y", "Mean"]
    gx = np.arange(len(g_labels), dtype=float)
    gw = 0.25

    def _vals(p_doc: Mapping[str, object]) -> list[float]:
        pg = p_doc.get("per_gradient", {})
        arr = [
            float(pg.get(k, {}).get("repro_alignment", 0.0))  # type: ignore[union-attr]
            for k in grad_keys
        ]
        arr.append(float(p_doc.get("repro_alignment", 0.0)))
        return arr

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.bar(gx - gw, _vals(p_a), gw, color="#ff7f0e", label="Founder A (23->34 only)")
    ax2.bar(gx, _vals(p_b), gw, color="#9467bd", label="Founder B (24->35 only)")
    ax2.bar(
        gx + gw,
        _vals(p_d),
        gw,
        color="#2ca02c",
        label="Dual-Edge Recombinant (23->34 + 24->35)",
    )
    ax2.set_ylim(-1.10, 1.05)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_labels, fontsize=8.8)
    ax2.set_ylabel("repro_alignment (u_hat · g_hat; < 0 = avoid)")
    ax2.set_title("2. Functional Chemotaxis Probe Across 4 Plume Gradients")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.4, loc="upper right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_comparison_figure(
    *,
    out_path: Path,
    cfg: LocalMatingEvolutionConfig,
    n_actual_seeds: int,
    conditions_meta: Sequence[dict],
    condition_summaries: Mapping[str, dict],
    series_by_condition: Mapping[str, list[dict[str, list[float]]]],
    stage2_summary: Mapping[str, object],
) -> None:
    base = cfg.base_config
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=150)
    spec_thresh = (
        cfg.mating_speciated_config.compatibility_config.distance_threshold
        if cfg.mating_speciated_config.compatibility_config is not None
        else 0.0
    )
    fig.suptitle(
        f"Strategy D Slice 5 (M1-a): Local Facultative NEAT + InterpreterGenome Recombination\n"
        f"11x11 Soil Mosaic x speed={base.separation_config.speed:.2f}, r_mate={cfg.mating_local_config.mating_radius:.1f}, "
        f"delta_t<{spec_thresh:.2f} ({base.evolution_steps} intervals, n_seeds={int(n_actual_seeds)}, descriptive comparison)",
        fontsize=11.0,
        fontweight="bold",
    )

    # Panel 1: Active cells over time (median / IQR)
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
        float(base.max_cells),
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label=f"max_cells={base.max_cells}",
    )
    if not has_ts:
        ax1.text(
            0.5, 0.5, "No verified runs", ha="center", va="center", transform=ax1.transAxes
        )
    ax1.set_title("1. Active Cells Over Time (Median / IQR Across Seeds)")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Active cells")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.4, loc="lower right")

    cnames = [cm["name"] for cm in conditions_meta]
    short_labels = [cm["label"].replace(" ", "\n") for cm in conditions_meta]
    x_pos = np.arange(len(cnames), dtype=float)

    def _med(c: str, key: str) -> float:
        val = (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get(key, {})
            .get("median")
        )
        return 0.0 if val is None else float(val)

    # Panel 2: Recombination & mating activity (mating rate %, heterozygous births, skips)
    ax2 = axes[0, 1]
    w2 = 0.26
    sex_med = [_med(c, "sexual_births") for c in cnames]
    het_med = [_med(c, "heterozygous_sexual_births") for c in cnames]
    skip_med = [_med(c, "incompatible_mating_skips") for c in cnames]
    ax2.bar(x_pos - w2, sex_med, w2, color="#4c78a8", label="Sexual births (med)")
    ax2.bar(x_pos, het_med, w2, color="#54a24b", label="Heterozygous sexual (med)")
    ax2.bar(
        x_pos + w2, skip_med, w2, color="#e45756", label="Incompatible skips (med)"
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=7.6)
    ax2.set_ylabel("Event count (per-seed median)")
    ax2.set_title("2. Local Mating, Heterozygous Recombination & Compatibility Skips")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.2, loc="upper right")

    # Panel 3: NEAT innovation & species diversity
    ax3 = axes[1, 0]
    w3 = 0.25
    tot_inn = [_med(c, "total_innovations") for c in cnames]
    uniq_inn = [_med(c, "unique_innovations_final") for c in cnames]
    sp_cnt = [_med(c, "final_species_count") for c in cnames]
    ax3.bar(x_pos - w3, tot_inn, w3, color="#1f77b4", label="Total innovations")
    ax3.bar(x_pos, uniq_inn, w3, color="#17becf", label="Unique innovations (final)")
    ax3_r = ax3.twinx()
    ax3_r.bar(
        x_pos + w3,
        sp_cnt,
        w3,
        color="#9467bd",
        alpha=0.85,
        label="Final species count",
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=7.6)
    ax3.set_ylabel("Innovation count (median)")
    ax3_r.set_ylabel("Species count (median)")
    ax3.set_title("3. NEAT Innovation History & Final Species Diversity")
    ax3.grid(axis="y", alpha=0.25)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="upper left")

    # Panel 4: Differentiation (Tank B) & Stage-2 Causal Olfaction Breakdown
    ax4 = axes[1, 1]
    by_cond = stage2_summary.get("by_condition", {})
    s2_conds = [c for c in cnames if c in by_cond]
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
                xs - 0.16,
                vals,
                width=0.30,
                bottom=bottoms,
                color=cat_colors[cat],
                label=cat,
            )
            bottoms += vals
        ax4_r = ax4.twinx()
        tb_diff = [_med(c, "tank_b_frac_differentiated") * 100.0 for c in s2_conds]
        ax4_r.bar(
            xs + 0.18,
            tb_diff,
            width=0.28,
            color="#ff9896",
            edgecolor="#d62728",
            alpha=0.85,
            label="Tank B diff. (%)",
        )
        ax4.set_ylim(0.0, max(1.35, float(np.max(bottoms)) * 1.40))
        ax4_r.set_ylim(0.0, 135.0)
        ax4_r.set_ylabel("Tank B differentiated (%)")
        ax4.set_xticks(xs)
        ax4.set_xticklabels(
            [_CONDITION_BY_NAME[c].label.replace(" ", "\n") for c in s2_conds],
            fontsize=7.6,
        )
        ax4.set_ylabel("Stage-2 count (reps / no-edge runs)")
        h1, l1 = ax4.get_legend_handles_labels()
        h2, l2 = ax4_r.get_legend_handles_labels()
        ax4.legend(h1 + h2, l1 + l2, fontsize=6.4, loc="upper right")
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
        f"4. Stage-2 Olfaction Ablation ({base.stage2_steps} steps, max 1 rep/run) & Tank B Differentiation"
    )
    ax4.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_readme(
    *,
    out_path: Path,
    cfg: LocalMatingEvolutionConfig,
    actual_seeds: Sequence[int],
    summary: Mapping[str, object],
    conditions_meta: Sequence[dict],
) -> None:
    base = cfg.base_config
    acc = summary["acceptance"]
    pa = summary.get("part_a")
    s2 = summary.get("stage2_summary", {})
    spec_thresh = (
        cfg.mating_speciated_config.compatibility_config.distance_threshold
        if cfg.mating_speciated_config.compatibility_config is not None
        else None
    )
    lines = [
        "# Strategy D Ecology Track — Slice 5 (M1-a): Local Facultative NEAT + `InterpreterGenome` Recombination",
        "",
        "## Experiment Contract & Causal Honesty Notes",
        "",
        f"- **Budget:** Part A `{base.part_a_steps}` intervals (2 runs, unmutated) + Part B `{base.evolution_steps}` intervals x `{len(actual_seeds)}` seeds (`{list(actual_seeds)}`) x `{len(conditions_meta)}` conditions, Stage-2 `{base.stage2_steps}` intervals (`stage2_max_lineages_per_run={base.stage2_max_lineages_per_run}`, `verify_replay=False`), `dt={base.dt}`, `max_cells={base.max_cells}`, `timeout_seconds={base.timeout_seconds}`.",
        f"- **Shared fixed background (composed Slice 4 Option 2):** `{base.evo_width}x{base.evo_height}` dynamic soil fertility mosaic (`regen={base.evo_regen_per_interval}`), `evo_max_age={base.evo_max_age}`, `SeparationConfig(distance={base.separation_config.distance}, speed={base.separation_config.speed})`, passive excretion plume (`ByproductConfig={asdict(base.make_byproduct_config())}`, `intake_b == 0.0`), capability maintenance costs, amplified mutation (`weight_std={base.mutation_config.weight_std}`, `add_weight_range={base.structural_mutation_config.add_weight_range}`), and unwired de-novo founder (`{PART_B_FOUNDER_KIND}`).",
        f"- **Mating conditions:** `mating_local` (`r_mate={cfg.mating_local_config.mating_radius}`, unfiltered), `mating_speciated` (`r_mate={cfg.mating_speciated_config.mating_radius}`, strict `delta < {spec_thresh}`), `asexual_neat_control` (`r_mate=0.0`, strictly enforced `sexual_births == 0`).",
        "- **Part A framing:** Deterministic recombination mechanism proof (NOT evolutionary advantage). Paired-founder metrics (`founder_i_*`, `shared_scarce_tiles`) reflect **first-parent (maternal) lineage only**; biparental ancestry is recorded via `second_parent_agent_id` in `lineage.json`.",
        "- **Part B framing & kin-mating caveat:** Descriptive comparison across recombination, innovation/species diversity, differentiation, and olfaction (not an arbitrary pass/fail hypothesis gate). Because `separation_distance=1.5 < mating_radius=2.0`, newly spawned offspring and parents may fall within `mating_radius`; therefore `heterozygous_sexual_births`, `mean_nonshared_edges_inherited`, and `partner_compatibility_distance` are reported alongside `sexual_births`.",
        "- **Nonshared edges definition:** `nonshared_edges_inherited` counts enabled connection innovations present in the post-crossover child and partner (`parent_b`) that were NOT enabled in the maternal parent (`parent_a`).",
        "",
        "## Acceptance Gate",
        "",
        f"- **Passed:** `{acc['passed']}` (`{acc['verified_runs']}/{acc['expected_runs']}` verified Part B runs)",
    ]
    if pa is not None:
        pa_asex = pa["runs"]["part_a_asexual_neat"]
        pa_mate = pa["runs"]["part_a_local_mating"]
        pa_pr = pa["functional_chemotaxis_probe"]
        lines.append(
            f"- **Part A Mechanism Proof:** `passed={pa['passed']}`, "
            f"asexual births=`{pa_asex['agent_births']}` (sexual=`{pa_asex['sexual_births']}`, dual-edge=`{pa_asex['dual_edge_recombinant_births']}`), "
            f"local_mating births=`{pa_mate['agent_births']}` (sexual=`{pa_mate['sexual_births']}`, dual-edge=`{pa_mate['dual_edge_recombinant_births']}`, first_t=`{pa_mate['first_dual_edge_recombinant_interval']}`), "
            f"probe `repro_alignment` A=`{pa_pr['founder_a']['repro_alignment']:.3f}`, B=`{pa_pr['founder_b']['repro_alignment']:.3f}`, dual=`{pa_pr['dual_edge_recombinant']['repro_alignment']:.3f}` (all 4 `< 0`: `{pa_pr['all_four_gradients_negative']}`)."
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
                f"- **mating_speciated filter_untriggered:** `{pg['mating_speciated_filter_untriggered']}`",
                f"- **mating_local partner compatibility distance summary:** `{pg['mating_local_partner_compatibility_distance_summary']}`",
                f"- **Part A / Analysis / Stage-2 elapsed:** `{pg['part_a_elapsed_seconds']:.2f}s` / `{pg['pilot_analysis_total_seconds']:.2f}s` / `{pg['pilot_stage2_seconds']:.2f}s`",
                f"- **Max assay arm / Max Stage-2 arm / Measured Stage-2 arms:** `{pg['max_single_assay_arm_seconds']:.2f}s` (<= 15.0) / `{pg['max_single_stage2_arm_seconds']:.2f}s` (<= 60.0) / `{pg['measured_stage2_arms']}`",
                f"- **Extrapolated {pg['full_suite_runs']}-run analysis / total wall time:** `{pg['extrapolated_full_analysis_minutes']:.2f} min` (<= {pg['pilot_max_analysis_minutes']:.1f}) / `{pg['extrapolated_full_total_minutes']:.2f} min` (<= 120.0)",
            ]
        )

    lines.extend(
        [
            "",
            f"## Part B Recombination & Diversity Summary (`{list(actual_seeds)}`, Per-Seed Medians & IQRs)",
            "",
            "| Condition | Verified (Surv.) | Sexual Births | Mating Rate | Het. Sexual | Mean Compat. Dist | Mean Nonshared Edges | Incompat. Skips | Total Innov. | Final Uniq. Innov. | Final Species | Rarefied Genomes |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        lines.append(
            f"| `{cname}` | {cd['verified_runs']} ({cd['surviving_runs']}) "
            f"| {_fmt_med_iqr(ps['sexual_births'], 1)} "
            f"| {_fmt_med_iqr(ps['mating_rate'], 3)} "
            f"| {_fmt_med_iqr(ps['heterozygous_sexual_births'], 1)} "
            f"| {_fmt_med_iqr(ps['mean_partner_compatibility_distance'], 3)} "
            f"| {_fmt_med_iqr(ps['mean_nonshared_edges_inherited'], 3)} "
            f"| {_fmt_med_iqr(ps['incompatible_mating_skips'], 1)} "
            f"| {_fmt_med_iqr(ps['total_innovations'], 1)} "
            f"| {_fmt_med_iqr(ps['unique_innovations_final'], 1)} "
            f"| {_fmt_med_iqr(ps['final_species_count'], 1)} "
            f"| {_fmt_med_iqr(ps['rarefied_unique_genomes'], 2)} |"
        )

    lines.extend(
        [
            "",
            f"## Part B Ecology, Differentiation & Olfaction Summary (`{list(actual_seeds)}`, Per-Seed Medians & IQRs)",
            "",
            "| Condition | Cum. Intake | Agent Births | Cap Hit Rate | Max Total Conns | Skipped Limit Innov. | Tank B Diff. Frac | Tank A RFT Disp | Func. Repro Align | Stage-2 Adaptive / Neutral / Del. / No-Edge |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    by_cond_s2 = s2.get("by_condition", {})
    for cm in conditions_meta:
        cname = cm["name"]
        cd = summary["conditions"][cname]
        ps = cd["per_seed_medians"]
        s2c = by_cond_s2.get(cname, {}).get("classification_counts", {})
        s2_str = (
            f"{s2c.get('adaptive_olfaction', 0)} / {s2c.get('neutral_hitchhiking', 0)} / "
            f"{s2c.get('deleterious_olfaction', 0)} / {s2c.get('no_active_olfaction_edges', 0)}"
        )
        lines.append(
            f"| `{cname}` "
            f"| {_fmt_med_iqr(ps['cumulative_intake'], 1)} "
            f"| {_fmt_med_iqr(ps['agent_births'], 1)} "
            f"| {_fmt_med_iqr(ps['max_cells_cap_hit_rate'], 4)} "
            f"| {_fmt_med_iqr(ps['max_total_connections_observed'], 1)} "
            f"| {_fmt_med_iqr(ps['skipped_limit_innovations_total'], 1)} "
            f"| {_fmt_med_iqr(ps['tank_b_frac_differentiated'], 3)} "
            f"| {_fmt_med_iqr(ps['tank_a_mean_rft_disp'], 4)} "
            f"| {_fmt_med_iqr(ps['functional_repro_alignment'], 4)} "
            f"| {s2_str} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Post-Hoc Analysis & Suite Execution
# ---------------------------------------------------------------------------


def analyze_local_mating_suite(
    *,
    suite_dir: Path,
    analysis_out_dir: Path | None = None,
    assay_workers: int = 1,
    assay_tank_b_grid_size_override: int | None = None,
) -> dict:
    """Analyze a Slice 5 suite directory (supports --analyze-only into a fresh directory)."""
    analysis_start = time.monotonic()
    workers_int = _require_pos_int(assay_workers, "assay_workers")
    s_dir = Path(suite_dir)
    manifest_path = s_dir / "suite_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"suite_manifest.json not found in {s_dir}")

    target_dir = s_dir if analysis_out_dir is None else Path(analysis_out_dir)
    if analysis_out_dir is not None:
        if target_dir.exists() and any(target_dir.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty analysis_out_dir: {target_dir}"
            )
        ensure_dir(target_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = LocalMatingEvolutionConfig.from_dict(manifest["config"])
    if assay_tank_b_grid_size_override is not None:
        cfg = replace(
            cfg,
            base_config=replace(
                cfg.base_config,
                assay_tank_b_grid_size=int(assay_tank_b_grid_size_override),
            ),
        )
    base = cfg.base_config

    conditions_meta: list[dict] = list(manifest["conditions"])
    cond_meta_by_name = {str(cm["name"]): cm for cm in conditions_meta}
    expected_entries: list[dict] = list(manifest["expected_runs"])
    expected_pairs = [
        (str(e["condition"]), int(e["seed"])) for e in expected_entries
    ]
    actual_seeds = sorted({int(e["seed"]) for e in expected_entries})

    # Verify Part A summary AND Part A metadata.json (including mating_config!)
    part_a_dir = s_dir / "part_a"
    part_a_summary_path = part_a_dir / "part_a_summary.json"
    part_a_summary: dict | None = None
    if part_a_summary_path.is_file():
        try:
            part_a_summary = json.loads(
                part_a_summary_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            part_a_summary = None

    part_a_metadata_failures: list[str] = []
    for pa_name, pa_mating_cfg in (
        ("part_a_asexual_neat", cfg.asexual_neat_config),
        ("part_a_local_mating", cfg.mating_local_config),
    ):
        ok_pa, pa_reasons = verify_local_mating_run_metadata(
            part_a_dir / pa_name / "metadata.json",
            expected_cfg=cfg,
            expected_mating_config=pa_mating_cfg,
            expected_zero_byproduct_inputs=False,
            expected_founder_kind=PART_A_FOUNDER_KIND,
            expect_mutations=False,
        )
        if not ok_pa:
            part_a_metadata_failures.extend(f"{pa_name}: {r}" for r in pa_reasons)

    # Load and validate all Part B runs
    loaded_records: list[dict] = []
    final_genomes_by_key: dict[tuple[str, int], list[dict]] = {}
    final_snapshots_by_key: dict[tuple[str, int], dict] = {}
    series_by_key: dict[tuple[str, int], dict[str, list[float]]] = {}
    maint_audits_by_key: dict[tuple[str, int], dict] = {}
    events_stats_by_key: dict[tuple[str, int], dict] = {}
    mating_ev_diag_by_key: dict[tuple[str, int], dict] = {}
    run_dirs_by_key: dict[tuple[str, int], Path] = {}
    part_b_metadata_failures: dict[tuple[str, int], list[str]] = {}

    for entry in expected_entries:
        cname = str(entry["condition"])
        seed = int(entry["seed"])
        cmeta = cond_meta_by_name[cname]
        expected_mating_cfg = cfg.mating_config_for(cname)
        run_dir = s_dir / str(entry["run_relpath"])
        run_dirs_by_key[(cname, seed)] = run_dir

        meta_ok, meta_reasons = verify_local_mating_run_metadata(
            run_dir / "metadata.json",
            expected_cfg=cfg,
            expected_mating_config=expected_mating_cfg,
            expected_zero_byproduct_inputs=bool(cmeta["zero_byproduct_inputs"]),
            expected_founder_kind=PART_B_FOUNDER_KIND,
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
        fg_ok, fg_err, fg_rows = _load_and_validate_neat_final_genomes(
            run_dir, expected_active_agents=expected_active
        )
        metrics_path = run_dir / "metrics.csv"
        if fg_ok and not metrics_path.is_file():
            fg_ok = False
            fg_err = "missing_metrics_csv"

        ev_ok, ev_err, ev_stats = _read_events_stats(run_dir / "events_summary.json")
        mev_ok, mev_err, mev_diag = _extract_mating_event_diagnostics(
            run_dir / "events_lifecycle.json"
        )
        if ev_ok and not mev_ok:
            ev_ok = False
            ev_err = mev_err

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

        series_doc: dict[str, list[float]] | None = None
        if metrics_path.is_file():
            try:
                series_doc = _read_metrics_csv(metrics_path)
            except (OSError, ValueError):
                series_doc = None
        cap_hit_rate = (
            _compute_cap_hit_rate(series_doc, base.max_cells)
            if series_doc is not None
            else None
        )
        rec["max_cells_cap_hit_rate"] = cap_hit_rate

        if (
            fg_ok
            and snap_ok
            and ev_ok
            and snap_doc is not None
            and series_doc is not None
        ):
            maint_audit = verify_maintenance_accounting(
                series=series_doc,
                final_snapshot=snap_doc,
                use_capability_cost=bool(cmeta.get("use_capability_cost", True)),
                homogeneous_tissue=bool(cmeta.get("homogeneous_tissue", False)),
                axial_only=bool(cmeta.get("axial_only", False)),
                cfg=base,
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
            mating_ev_diag_by_key[(cname, seed)] = mev_diag
        else:
            rec["maintenance_accounting_passed"] = False
            rec["maintenance_accounting_error"] = (
                fg_err or snap_err or ev_err or "missing_artifacts"
            )

        loaded_records.append(rec)

    pre_acceptance = evaluate_local_mating_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats={},
        part_a_summary={"passed": True, "reasons": []},
        stage2_summary=None,
        part_a_metadata_failures=[],
        part_b_metadata_failures=part_b_metadata_failures,
        stage2_metadata_failures=[],
        evolution_steps=base.evolution_steps,
        tank_b_interior_limit=base.tank_b_interior_limit(),
    )
    verified_key_set = {(c, int(s)) for c, s in pre_acceptance["verified_keys"]}

    # Condition-matched Tank A & Tank B caches (reusing Slice 4's _precompute_assay_arms_parallel)
    tank_a_cache: dict[tuple[str, str, bool, bool, bool], tuple[dict, dict]] = {}
    tank_b_cache: dict[tuple[str, str, bool, bool, bool, str, str], dict] = {}
    arm_timings: list[float] = []
    max_single_assay_arm_seconds = 0.0
    bp_hash = _canonical_byproduct_config_hash(base.make_byproduct_config())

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
            tb_cost = base.make_tank_b_cost_config(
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
            cfg=base,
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
    spec_compat_cfg = cfg.mating_speciated_config.compatibility_config
    assert spec_compat_cfg is not None

    for cname, seed in expected_pairs:
        if (cname, seed) not in verified_key_set:
            continue
        cmeta = cond_meta_by_name[cname]
        homo = bool(cmeta.get("homogeneous_tissue", False))
        axial = bool(cmeta.get("axial_only", False))
        use_cap = bool(cmeta.get("use_capability_cost", True))
        zbp = bool(cmeta["zero_byproduct_inputs"])
        tb_cost = base.make_tank_b_cost_config(use_capability_cost=use_cap)

        rec = records_by_key[(cname, seed)]
        fg_rows = final_genomes_by_key[(cname, seed)]
        snap_doc = final_snapshots_by_key[(cname, seed)]
        series = series_by_key[(cname, seed)]
        maint_audit = maint_audits_by_key[(cname, seed)]
        ev_stats = events_stats_by_key[(cname, seed)]
        mev_diag = mating_ev_diag_by_key[(cname, seed)]
        spread = _compute_spatial_spread_from_snapshot(snap_doc)
        series_by_condition[cname].append(series)

        insitu_bp_counts, insitu_plan_by_agent = classify_insitu_agents_from_snapshot(
            snap_doc
        )

        cap_hit_rate = rec["max_cells_cap_hit_rate"]
        max_conn_cap = int(base.structural_mutation_config.max_connections)
        max_hid_cap = int(base.structural_mutation_config.max_hidden)
        n_surv = len(fg_rows)
        conn_cap_count = 0
        hid_cap_count = 0
        genome_hashes: list[str] = []
        neat_hashes: list[str] = []
        interp_hashes: list[str] = []
        pair_labels: list[str] = []
        labeled_interps: list[tuple[str, InterpreterGenome]] = []
        interp_dist_from_default: list[int] = []
        surviving_neats: list[NEATGenome] = []
        total_conn_counts: list[int] = []
        disabled_conn_counts: list[int] = []

        grouped: dict[tuple[str, str], dict] = {}
        agent_eff_audits_full: list[dict] = []
        agent_pair_keys: list[tuple[str, str]] = []

        for row in fg_rows:
            g_dict = row["genome"]
            i_dict = row["interpreter_genome"]
            ng = NEATGenome.from_dict(row["neat_genome"])
            surviving_neats.append(ng)
            tot_c = len(ng.connections)
            en_c = sum(1 for c in ng.connections if c.enabled)
            total_conn_counts.append(tot_c)
            disabled_conn_counts.append(tot_c - en_c)
            if en_c >= max_conn_cap:
                conn_cap_count += 1
            if (len(ng.nodes) - ng.output_size) >= max_hid_cap:
                hid_cap_count += 1

            interp = InterpreterGenome.from_dict(i_dict)
            g_hash = str(row["genome_hash"])
            nh = hashlib.sha256(
                json.dumps(row["neat_genome"], sort_keys=True, allow_nan=False).encode(
                    "utf-8"
                )
            ).hexdigest()
            i_hash = interp.canonical_hash()
            aid = str(row["id"])
            genome_hashes.append(g_hash)
            neat_hashes.append(nh)
            interp_hashes.append(i_hash)
            pair_labels.append(f"{g_hash}:{i_hash}")
            labeled_interps.append((insitu_plan_by_agent[aid], interp))
            interp_dist_from_default.append(
                interpreter_hamming_distance(interp, _DEFAULT_INTERP_15)
            )
            pkey = (g_hash, i_hash)
            agent_pair_keys.append(pkey)

            # Do NOT call Slice 4's "removed"-based provenance walker (NEAT splits use "disabled").
            eff_full = audit_effective_byproduct_wiring(
                g_dict, i_dict, lineage_provenance=None
            )
            agent_eff_audits_full.append(eff_full)

            if pkey not in grouped:
                grouped[pkey] = {
                    "genome_hash": g_hash,
                    "interpreter_hash": i_hash,
                    "genome_dict": g_dict,
                    "interpreter_dict": i_dict,
                    "weight_total": 0,
                }
            grouped[pkey]["weight_total"] += 1

        # Guarded NEAT innovation diversity & leader-based speciation on surviving genomes.
        unique_innovations_final = len(
            {c.innovation for ng in surviving_neats for c in ng.connections}
        )
        unique_enabled_innovations_final = len(
            {
                c.innovation
                for ng in surviving_neats
                for c in ng.connections
                if c.enabled
            }
        )
        if surviving_neats:
            spec_res = speciate(surviving_neats, spec_compat_cfg)
            final_species_count = int(len(spec_res.species))
            final_largest_species_fraction: float | None = float(
                max(len(sp.member_indices) for sp in spec_res.species)
                / len(surviving_neats)
            )
        else:
            final_species_count = 0
            final_largest_species_fraction = None

        hamming = compute_body_plan_interpreter_hamming(labeled_interps)
        rare_g = exact_rarefied_unique_count(
            genome_hashes, depth=base.rarefaction_depth
        )
        rare_ng = exact_rarefied_unique_count(
            neat_hashes, depth=base.rarefaction_depth
        )
        rare_i = exact_rarefied_unique_count(
            interp_hashes, depth=base.rarefaction_depth
        )
        rare_p = exact_rarefied_unique_count(
            pair_labels, depth=base.rarefaction_depth
        )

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
                cfg=base,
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

            eff_audit_full = audit_effective_byproduct_wiring(
                g_item["genome_dict"],
                g_item["interpreter_dict"],
                lineage_provenance=None,
            )
            obs_tb = list(assay["tank_b"]["evolved"]["observed_profiles"])
            obs_tb_by_pair[pkey] = obs_tb
            eff_audit_tb = audit_effective_byproduct_wiring(
                g_item["genome_dict"],
                g_item["interpreter_dict"],
                observed_profiles=obs_tb,
                lineage_provenance=None,
            )

            pair_assay_entries.append(
                {
                    "genome_hash": g_item["genome_hash"],
                    "interpreter_hash": g_item["interpreter_hash"],
                    "weight_total": int(g_item["weight_total"]),
                    "is_default_interpreter": bool(assay["is_default_interpreter"]),
                    "zero_byproduct_inputs": zbp,
                    "effective_wiring_full": eff_audit_full,
                    "effective_wiring_tb_observed": eff_audit_tb,
                    "functional_chemotaxis_probe": probe_res,
                    "tank_a": assay["tank_a"],
                    "tank_b": assay["tank_b"],
                }
            )

        # Exact per-agent Tank-B-observed effective wiring audit
        agent_eff_audits_tb: list[dict] = []
        for idx, row in enumerate(fg_rows):
            pkey = agent_pair_keys[idx]
            agent_eff_audits_tb.append(
                audit_effective_byproduct_wiring(
                    row["genome"],
                    row["interpreter_genome"],
                    observed_profiles=obs_tb_by_pair[pkey],
                    lineage_provenance=None,
                )
            )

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
            if not audits:
                return None
            return float(sum(1 for a in audits if bool(a.get(key))) / len(audits))

        def _agent_mean_num(audits: Sequence[dict], key: str) -> float | None:
            if not audits:
                return None
            return float(sum(float(a[key]) for a in audits) / len(audits))

        func_repro_align = (
            float(
                sum(float(probe_by_pair[pk]["repro_alignment"]) for pk in agent_pair_keys)
                / n_surv
            )
            if n_surv > 0
            else None
        )
        func_bud_align = (
            float(
                sum(float(probe_by_pair[pk]["bud_alignment"]) for pk in agent_pair_keys)
                / n_surv
            )
            if n_surv > 0
            else None
        )
        func_repro_zero_frac = (
            float(
                sum(
                    float(probe_by_pair[pk]["repro_zero_vector_steps"])
                    / max(1, int(probe_by_pair[pk]["measured_steps"]))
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
            "separation_speed": float(base.separation_config.speed),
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
        sex_b = int(rec["sexual_births"])
        het_sex_b = int(rec["heterozygous_sexual_births"])
        incompat_skips = int(rec["incompatible_mating_skips"])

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
            "max_cells_cap_hit_rate": (
                None if cap_hit_rate is None else float(cap_hit_rate)
            ),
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
            "final_total_byproduct": float(rec.get("final_total_byproduct", 0.0)),
            "final_mean_fertility": (
                float(series["mean_fertility"][-1])
                if series.get("mean_fertility")
                else None
            ),
            "mean_maintenance_paid_per_cell_interval": maint_audit[
                "mean_maintenance_paid_per_cell_interval"
            ],
            # Mating & NEAT recombination metrics
            "mating_radius": float(rec["mating_radius"]),
            "sexual_births": sex_b,
            "asexual_births": int(rec["asexual_births"]),
            "mating_rate": rec["mating_rate"],
            "heterozygous_sexual_births": het_sex_b,
            "recombination_practically_unexercised": bool(
                sex_b > 0 and het_sex_b == 0
            ),
            "mean_partner_compatibility_distance": rec[
                "mean_partner_compatibility_distance"
            ],
            "partner_compatibility_distance_summary": mev_diag[
                "partner_compatibility_distance_summary"
            ],
            "mean_mating_distance": mev_diag["mean_mating_distance"],
            "mean_nonshared_edges_inherited": rec["mean_nonshared_edges_inherited"],
            "incompatible_mating_skips": incompat_skips,
            "filter_untriggered": bool(
                cname == "mating_speciated" and incompat_skips == 0
            ),
            "interpreter_crossover_differing_events": int(
                mev_diag["interpreter_crossover_differing_events"]
            ),
            "total_innovations": int(rec["total_innovations"]),
            "unique_innovations_final": int(unique_innovations_final),
            "unique_enabled_innovations_final": int(unique_enabled_innovations_final),
            "final_species_count": int(final_species_count),
            "final_largest_species_fraction": final_largest_species_fraction,
            "max_total_connections_observed": int(
                rec["max_total_connections_observed"]
            ),
            "final_mean_total_connections": (
                float(sum(total_conn_counts) / n_surv) if n_surv > 0 else 0.0
            ),
            "final_mean_disabled_connections": (
                float(sum(disabled_conn_counts) / n_surv) if n_surv > 0 else 0.0
            ),
            "skipped_cycle_innovations_total": int(
                rec["skipped_cycle_innovations_total"]
            ),
            "skipped_limit_innovations_total": int(
                rec["skipped_limit_innovations_total"]
            ),
            # Structural & interpreter diversity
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
            "rarefied_unique_neat_genomes": rare_ng,
            "rarefied_unique_interpreters": rare_i,
            "rarefied_unique_pairs": rare_p,
            "hamming_within_condition": hamming["within_condition"],
            "hamming_between_body_plans": hamming["between_body_plans"],
            "insitu_body_plan_counts": insitu_bp_counts,
            "insitu_frac_differentiated": insitu_frac_diff,
            # Effective byproduct wiring & functional chemotaxis probe
            "mean_effective_byproduct_edges": _agent_mean_num(
                agent_eff_audits_full, "effective_byproduct_edge_count"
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
            "frac_operable_bend_dynamic_full": _agent_bool_frac(
                agent_eff_audits_full, "operable_bend_dynamic"
            ),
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
    # Stage-2 Multi-Perturbation Causal Olfaction Ablation (reusing Slice 4 worker via cfg.base_config)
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
            max_lineages=base.stage2_max_lineages_per_run,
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
                    "separation_speed": float(base.separation_config.speed),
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
            for pname, pfill, penergy in base.stage2_perturbations:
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

    # Stage-0 Pilot timing-only fallback when 0 active-olfaction evolved reps exist
    timing_only_rep_id: str | None = None
    if manifest.get("mode") == "pilot" and not stage2_items and verified_key_set:
        timing_only_rep_id = "pilot_timing_only_handbuilt"
        hand_g = handbuilt_plume_avoiding_genome().to_dict()
        def_i = _DEFAULT_INTERP_15.to_dict()
        rep_dir = stage2_root / "pilot_timing_only_handbuilt"
        for pname, pfill, penergy in base.stage2_perturbations:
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
        cfg=base,
        assay_workers=workers_int,
    )
    stage2_elapsed = float(time.monotonic() - stage2_start)

    stage2_metadata_failures: list[str] = []
    for item in stage2_items:
        ok_m, m_reasons = verify_local_mating_run_metadata(
            Path(item["arm_out_dir"]) / "metadata.json",
            expected_cfg=cfg,
            expected_mating_config=None,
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
            "separation_speed": float(base.separation_config.speed),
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
            "(name, resource_initial_fill, initial_energy), NOT independent random seeds."
        ),
        "perturbations": [
            [str(n), float(f), float(e)] for n, f, e in base.stage2_perturbations
        ],
        "representatives": [],
        "timing_only_calibration": None,
    }
    s2_timeout_total = 0
    s2_assay_failed_total = 0

    for rep_meta in stage2_rep_plan:
        rep_id = rep_meta["rep_id"]
        pert_map: dict[str, dict] = {}
        for pname, _, _ in base.stage2_perturbations:
            pert_map[pname] = {
                "on": s2_results_map[f"S2:{rep_id}:{pname}:on"],
                "off": s2_results_map[f"S2:{rep_id}:{pname}:off"],
            }
        classified = classify_stage2_ablation(
            pert_map,
            rel_threshold=base.stage2_rel_threshold,
            abs_threshold=base.stage2_abs_threshold,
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
        for pname, _, _ in base.stage2_perturbations:
            pert_map_cal[pname] = {
                "on": s2_results_map[f"S2:{timing_only_rep_id}:{pname}:on"],
                "off": s2_results_map[f"S2:{timing_only_rep_id}:{pname}:off"],
            }
        classified_cal = classify_stage2_ablation(
            pert_map_cal,
            rel_threshold=base.stage2_rel_threshold,
            abs_threshold=base.stage2_abs_threshold,
        )
        s2_timeout_total += int(classified_cal["timeout_arm_count"])
        stage2_detail_payload["timing_only_calibration"] = {
            "rep_id": timing_only_rep_id,
            "timing_only": True,
            **classified_cal,
            "perturbations": pert_map_cal,
        }

    measured_stage2_arms = len(s2_arm_timings)
    mean_stage2_arm_seconds = (
        float(sum(s2_arm_timings) / measured_stage2_arms)
        if measured_stage2_arms > 0
        else None
    )
    max_single_stage2_arm_seconds = (
        float(max(s2_arm_timings)) if measured_stage2_arms > 0 else 0.0
    )

    stage2_summary = {
        "total_evaluated_representatives": len(stage2_rep_plan),
        "timing_only_calibration_used": timing_only_rep_id is not None,
        "timeout_failures": int(s2_timeout_total),
        "assay_failed_representatives": int(s2_assay_failed_total),
        "by_condition": stage2_by_condition,
    }

    acceptance = evaluate_local_mating_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats=condition_assay_stats,
        part_a_summary=part_a_summary,
        stage2_summary=stage2_summary,
        part_a_metadata_failures=part_a_metadata_failures,
        part_b_metadata_failures=part_b_metadata_failures,
        stage2_metadata_failures=stage2_metadata_failures,
        evolution_steps=base.evolution_steps,
        tank_b_interior_limit=base.tank_b_interior_limit(),
    )

    metric_keys_for_medians = (
        "agent_births",
        "sexual_births",
        "asexual_births",
        "mating_rate",
        "heterozygous_sexual_births",
        "mean_partner_compatibility_distance",
        "mean_mating_distance",
        "mean_nonshared_edges_inherited",
        "incompatible_mating_skips",
        "interpreter_crossover_differing_events",
        "total_innovations",
        "unique_innovations_final",
        "unique_enabled_innovations_final",
        "final_species_count",
        "final_largest_species_fraction",
        "max_total_connections_observed",
        "final_mean_total_connections",
        "final_mean_disabled_connections",
        "skipped_cycle_innovations_total",
        "skipped_limit_innovations_total",
        "birth_overlap_rejection_rate",
        "cell_limit_rejections",
        "max_cells_cap_hit_rate",
        "cumulative_intake",
        "final_cells",
        "final_active_agents",
        "final_non_stem_cell_fraction",
        "final_mean_agent_nn_dist",
        "final_occupied_tiles",
        "final_mean_fertility",
        "mean_maintenance_paid_per_cell_interval",
        "structural_mutations_total",
        "final_mean_connections",
        "final_mean_hidden_nodes",
        "final_max_connections_cap_fraction",
        "final_max_hidden_cap_fraction",
        "interpreter_mutations_total",
        "mean_interpreter_hamming_from_default",
        "rarefied_unique_genomes",
        "rarefied_unique_neat_genomes",
        "rarefied_unique_interpreters",
        "rarefied_unique_pairs",
        "hamming_within_condition",
        "hamming_between_body_plans",
        "insitu_frac_differentiated",
        "mean_effective_byproduct_edges",
        "frac_effective_direct_byproduct_sensing_full",
        "frac_effective_mediated_byproduct_sensing_full",
        "frac_effective_byproduct_sensing_full",
        "frac_effective_direct_byproduct_sensing_tb_obs",
        "frac_effective_mediated_byproduct_sensing_tb_obs",
        "frac_operable_bend_dynamic_full",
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
            st: sum(
                int(r["tank_a_status_counts_unique"].get(st, 0)) for r in c_verified
            )
            for st in _ASSAY_STATUSES
        }
        tank_b_status_totals = {
            st: sum(
                int(r["tank_b_status_counts_unique"].get(st, 0)) for r in c_verified
            )
            for st in _ASSAY_STATUSES
        }
        insitu_bp_totals = {
            cat: sum(
                int(r["insitu_body_plan_counts"].get(cat, 0)) for r in c_verified
            )
            for cat in BODY_PLAN_CATEGORIES
        }
        tb_bp_totals_w = {
            cat: sum(
                int(r["tank_b_body_plan_counts_weighted"].get(cat, 0))
                for r in c_verified
            )
            for cat in BODY_PLAN_CATEGORIES
        }
        agate = acceptance["condition_assay_gates"][cname]
        conditions_summary[cname] = {
            "mating_config": cfg.mating_config_for(cname).to_dict(),
            "expected_runs": len(c_expected),
            "verified_runs": len(c_verified),
            "surviving_runs": sum(1 for r in c_verified if not r["extinct"]),
            "filter_untriggered_seeds": [
                int(r["seed"]) for r in c_verified if r.get("filter_untriggered")
            ],
            "recombination_practically_unexercised_seeds": [
                int(r["seed"])
                for r in c_verified
                if r.get("recombination_practically_unexercised")
            ],
            "rarefaction_depth": int(base.rarefaction_depth),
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

    analysis_elapsed = float(time.monotonic() - analysis_start)
    pilot_gate: dict | None = None
    if manifest.get("mode") == "pilot":
        pilot_gate = evaluate_local_mating_pilot_gate(
            part_a_summary=part_a_summary,
            run_records=loaded_records,
            per_run_analysis=per_run_analysis,
            acceptance=acceptance,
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
        "experiment": "strategy_d_slice5_m1a_local_mating",
        "evaluation_framing": "descriptive_comparison",
        "mode": manifest.get("mode", "suite"),
        "config": cfg.to_dict(),
        "part_a": part_a_summary,
        "acceptance": acceptance,
        "pilot_gate": pilot_gate,
        "conditions": conditions_summary,
        "stage2_summary": stage2_summary,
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
    _plot_part_a_figure(
        out_path=target_dir / "part_a_mechanism.png",
        part_a_summary=part_a_summary,
    )
    _plot_comparison_figure(
        out_path=target_dir / "local_mating_comparison.png",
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


def run_local_mating_suite(
    *,
    cfg: LocalMatingEvolutionConfig,
    out_dir: Path,
    pilot: bool = False,
    assay_workers: int = 1,
) -> dict:
    """Run Slice 5 Part A + Part B (18-run suite or 3-condition seed-0 Pilot) + analysis."""
    workers_int = _require_pos_int(assay_workers, "assay_workers")
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty output directory: {out_path}"
        )
    ensure_dir(out_path)

    base = cfg.base_config
    active_conditions = LOCAL_MATING_CONDITIONS
    active_seeds = (base.seeds[0],) if pilot else base.seeds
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

    # Part A: deterministic recombination mechanism proof
    print(
        f"Running Part A recombination mechanism proof ({base.part_a_steps} intervals, 2 runs)...",
        flush=True,
    )
    pa_doc = run_part_a_recombination_proof(
        cfg=cfg,
        out_dir=out_path / "part_a",
        conservation_tol=_PILOT_CONSERVATION_TOL if pilot else _CONSERVATION_TOL,
    )
    print(
        f"Part A done: passed={pa_doc['passed']} elapsed={pa_doc['elapsed_seconds']:.2f}s "
        f"asex_recomb={pa_doc['runs']['part_a_asexual_neat']['dual_edge_recombinant_births']} "
        f"mate_recomb={pa_doc['runs']['part_a_local_mating']['dual_edge_recombinant_births']}",
        flush=True,
    )

    # Part B: autonomous NEAT local mating vs speciated vs asexual control
    founder_g = minimal_hinged_bending_founder_25in()
    phys_cfg = base.make_rft_physics_config()
    res_cfg = base.make_evo_resource_config()
    cost_cfg = base.make_evo_cost_config(use_capability_cost=True)
    death_cfg = base.make_evo_death_config()
    total_runs = len(expected_runs)
    run_idx = 0

    for cond in active_conditions:
        mating_cfg = cfg.mating_config_for(cond.name)
        for seed in active_seeds:
            run_idx += 1
            run_dir = out_path / "runs" / cond.name / f"seed_{seed}"
            print(
                f"[{run_idx}/{total_runs}] Starting {cond.name} seed={seed} "
                f"(steps={base.evolution_steps}, r_mate={mating_cfg.mating_radius}, "
                f"compat={None if mating_cfg.compatibility_config is None else mating_cfg.compatibility_config.distance_threshold})...",
                flush=True,
            )
            try:
                rec = run_single_ecology(
                    condition=cond.name,
                    seed=int(seed),
                    genome=founder_g.copy(),
                    founder_kind=PART_B_FOUNDER_KIND,
                    resource_config=res_cfg,
                    cost_config=cost_cfg,
                    death_config=death_cfg,
                    separation_config=base.separation_config,
                    mutation_config=base.mutation_config,
                    structural_mutation_config=base.structural_mutation_config,
                    mating_config=mating_cfg,
                    initial_energy=base.evo_initial_energy,
                    energy_max=base.evo_energy_max,
                    max_cells=base.max_cells,
                    control_steps=base.evolution_steps,
                    max_control_intervals=base.evolution_steps,
                    timeout_seconds=base.timeout_seconds,
                    out_dir=run_dir,
                    compact_events=True,
                    verify_replay=True,
                    bond_energy_transfer_rate=base.evo_bond_energy_transfer_rate,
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
                    interpreter_slot_mutation_prob=base.interpreter_slot_mutation_prob,
                    save_final_genomes=True,
                    purpose=(
                        "Strategy D Ecology Track Slice 5 (M1-a): Local facultative NEAT "
                        "+ InterpreterGenome recombination descriptive comparison"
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
                    "final_cells": 0,
                    "disk_usage_bytes": _collect_disk_usage(run_dir),
                }
            _write_json(run_dir / "run_record.json", rec)
            print(
                f"[{run_idx}/{total_runs}] Finished {cond.name} seed={seed}: "
                f"status={rec.get('status')} intervals={rec.get('completed_intervals')} "
                f"elapsed={rec.get('elapsed_seconds')}s "
                f"replay={rec.get('replay_exact_match')} ({rec.get('replay_elapsed_seconds')}s) "
                f"cells={rec.get('final_cells')} births={rec.get('agent_births')} "
                f"sexual={rec.get('sexual_births')} het={rec.get('heterozygous_sexual_births')} "
                f"skips={rec.get('incompatible_mating_skips')} innov={rec.get('total_innovations')}",
                flush=True,
            )

    print(
        "Running Slice 5 post-hoc NEAT diversity/speciation audits, functional chemotaxis probe, "
        "Tank A/B assays, Stage-2 ablations, and plotting...",
        flush=True,
    )
    summary = analyze_local_mating_suite(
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
            f"filter_untriggered={pg['mating_speciated_filter_untriggered']} "
            f"extrap_full_analysis={pg['extrapolated_full_analysis_minutes']:.2f}min "
            f"extrap_full_total={pg['extrapolated_full_total_minutes']:.2f}min",
            flush=True,
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strategy D Slice 5 (M1-a): Local Facultative NEAT + InterpreterGenome "
            "Recombination in SharedLifecycleWorld."
        )
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run Stage-0 pilot (Part A + 3 seed-0 Part B runs + Tank A/B & Stage-2) and evaluate pilot gate.",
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
    parser.add_argument("--stage2-max-lineages", type=int, default=1)
    parser.add_argument("--stage2-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--mating-radius", type=float, default=2.0)
    parser.add_argument("--speciation-threshold", type=float, default=0.75)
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
        summary = analyze_local_mating_suite(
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
    base_kwargs: dict[str, object] = {
        "evolution_steps": args.evolution_steps,
        "part_a_steps": args.part_a_steps,
        "stage2_steps": args.stage2_steps,
        "stage2_max_lineages_per_run": args.stage2_max_lineages,
        "stage2_timeout_seconds": args.stage2_timeout_seconds,
        "timeout_seconds": args.timeout_seconds,
        "assay_steps": args.assay_steps,
        "assay_min_post_dev_steps": assay_min_post,
        "assay_max_cells": args.assay_max_cells,
        "assay_timeout_seconds": args.assay_timeout_seconds,
        "rarefaction_depth": args.rarefaction_depth,
    }
    if args.seeds is not None:
        base_kwargs["seeds"] = tuple(int(s) for s in args.seeds)
    if args.assay_tank_b_grid_size is not None:
        base_kwargs["assay_tank_b_grid_size"] = int(args.assay_tank_b_grid_size)

    base_cfg = LowKickOlfactionConfig(**base_kwargs)  # type: ignore[arg-type]
    pilot_max_an = 20.0 if int(args.stage2_max_lineages) <= 1 else 30.0
    cfg = LocalMatingEvolutionConfig(
        base_config=base_cfg,
        mating_local_config=LocalMatingConfig(
            mating_radius=float(args.mating_radius),
            crossover_prob=1.0,
            compatibility_config=None,
        ),
        mating_speciated_config=LocalMatingConfig(
            mating_radius=float(args.mating_radius),
            crossover_prob=1.0,
            compatibility_config=CompatibilityConfig(
                distance_threshold=float(args.speciation_threshold)
            ),
        ),
        asexual_neat_config=LocalMatingConfig(
            mating_radius=0.0,
            crossover_prob=1.0,
            compatibility_config=None,
        ),
        pilot_max_analysis_minutes=pilot_max_an,
    )
    summary = run_local_mating_suite(
        cfg=cfg,
        out_dir=args.out_dir,
        pilot=bool(args.pilot),
        assay_workers=args.assay_workers,
    )
    if args.pilot:
        pg = summary.get("pilot_gate")
        return 0 if (pg is not None and pg.get("passed")) else 1
    return 0 if summary["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
