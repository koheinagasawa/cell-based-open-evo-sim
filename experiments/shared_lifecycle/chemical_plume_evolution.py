"""Strategy D (Two-Track Hybrid) — Ecology Track, Slice 3 (Option 3B-i):
Passive Metabolic Excretion Plume Chemical Field Olfaction (`byproduct_sensing=True`, 25 inputs).

Tests whether passive metabolic excretion plumes (Resource B, zero harvest toxicity penalty,
reflective zero-flux Neumann boundary sensing on inputs {22, 23, 24}) enable:
  - Part A: Hand-built mechanism proof (`handbuilt_plume_avoiding_genome`, 500 intervals,
    ON vs ABLATED vs NO_EXCRETION flag-integrity parity check, pre-step chemical gradient
    alignment on reserved `agent_birth` attempts).
  - Part B: Autonomous evolution across 3 conditions x 6 seeds x 2,000 intervals = 18 runs
    (`olfaction_coevolution`, `olfaction_ablated_control`, `olfaction_fixed_interpreter`),
    starting from the unmutated 25-input founder (`minimal_hinged_bending_founder_25in`) with
    Slice 2 capability-derived maintenance costs (`CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)`).
  - Condition-matched Tank A & Tank B isolated assays (`zero_byproduct_inputs` matched to
    each condition's ecology setting).
  - Stage-2 multi-perturbation causal olfaction ablation on up to 2 active-olfaction
    representatives per surviving `olfaction_coevolution` / `olfaction_fixed_interpreter` run
    across 3 pre-declared deterministic initial-condition robustness perturbations
    (`baseline`, `lower_stock`, `higher_energy` — NOT independent random seeds).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Integral, Real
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
from experiments.shared_lifecycle.capability_cost_evolution import (
    BODY_PLAN_CATEGORIES,
    CapabilityCostEvolutionConfig,
    _augment_arm_profile_fields,
    _canonical_cost_config_hash,
    _energy_cost_config_from_dict,
    classify_body_plan,
    classify_insitu_agents_from_snapshot,
    compute_body_plan_interpreter_hamming,
    summarize_tank_b_body_plans,
    verify_maintenance_accounting,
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
    _tank_morphology_fields,
    _weighted_mean,
    audit_operable_sensing_and_wiring,
    exact_rarefied_unique_count,
    interpreter_hamming_distance,
    summarize_values,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    NodeGene,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import (
    BYPRODUCT_INPUT_SIZE,
    BYPRODUCT_SENSING_INPUT_IDS,
    SENSING_INPUT_SIZE,
    ByproductConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SharedLifecycleWorld,
)

_CONSERVATION_TOL = 1e-9
_PILOT_CONSERVATION_TOL = 5e-10
_DRIFT_TOL = 1e-9

_BYPRODUCT_BALANCE_KEYS: frozenset[str] = frozenset(
    {
        "byproduct_before",
        "byproduct_after",
        "byproduct_excreted",
        "byproduct_diffused",
        "byproduct_decayed",
    }
)

STAGE2_CLASSIFICATIONS: tuple[str, ...] = (
    "adaptive_olfaction",
    "deleterious_olfaction",
    "neutral_hitchhiking",
    "no_active_olfaction_edges",
    "assay_failed",
)

PILOT_CONDITION_NAMES: tuple[str, ...] = (
    "olfaction_coevolution",
    "olfaction_ablated_control",
)


@dataclass(frozen=True)
class ChemicalPlumeCondition:
    name: str
    zero_byproduct_inputs: bool
    interpreter_mutation: bool
    label: str
    color: str
    use_capability_cost: bool = True
    homogeneous_tissue: bool = False
    axial_only: bool = False


CHEMICAL_PLUME_CONDITIONS: tuple[ChemicalPlumeCondition, ...] = (
    ChemicalPlumeCondition(
        name="olfaction_coevolution",
        zero_byproduct_inputs=False,
        interpreter_mutation=True,
        label="Olfaction Coevolution",
        color="#1f77b4",
    ),
    ChemicalPlumeCondition(
        name="olfaction_ablated_control",
        zero_byproduct_inputs=True,
        interpreter_mutation=True,
        label="Olfaction Ablated (Control)",
        color="#ff7f0e",
    ),
    ChemicalPlumeCondition(
        name="olfaction_fixed_interpreter",
        zero_byproduct_inputs=False,
        interpreter_mutation=False,
        label="Olfaction Fixed Interp",
        color="#9467bd",
    ),
)

_CONDITION_BY_NAME: dict[str, ChemicalPlumeCondition] = {
    c.name: c for c in CHEMICAL_PLUME_CONDITIONS
}


@dataclass(frozen=True)
class ChemicalPlumeEvolutionConfig(CapabilityCostEvolutionConfig):
    """Single-source configuration for Strategy D Ecology Track Slice 3 (Option 3B-i)."""

    # Passive metabolic excretion plume (zero harvest toxicity penalty)
    byproduct_capacity: float = 3.0
    byproduct_initial_fill: float = 0.0
    byproduct_excretion_fraction: float = 0.50
    byproduct_diffusion_rate: float = 0.15
    byproduct_decay_rate: float = 0.10

    # Part A mechanism proof budget
    part_a_steps: int = 500

    # Stage-2 multi-perturbation causal olfaction ablation
    # Note: stage2_perturbations are deterministic initial-condition robustness perturbations
    # (name, resource_initial_fill, initial_energy), NOT independent random seeds.
    stage2_steps: int = 500
    stage2_timeout_seconds: float = 120.0
    stage2_max_lineages_per_run: int = 2
    stage2_rel_threshold: float = 0.10
    stage2_abs_threshold: float = 50.0
    stage2_perturbations: tuple[tuple[str, float, float], ...] = (
        ("baseline", 1.0, 5.5),
        ("lower_stock", 0.8, 5.5),
        ("higher_energy", 1.0, 7.0),
    )

    def __post_init__(self) -> None:
        _require_finite_real(
            self.byproduct_capacity, "byproduct_capacity", allow_zero=False
        )
        bfill = _require_finite_real(self.byproduct_initial_fill, "byproduct_initial_fill")
        if bfill > 1.0:
            raise ValueError("byproduct_initial_fill must be in [0, 1]")
        bexc = _require_finite_real(
            self.byproduct_excretion_fraction, "byproduct_excretion_fraction"
        )
        if bexc > 1.0:
            raise ValueError("byproduct_excretion_fraction must be in [0, 1]")
        bdiff = _require_finite_real(
            self.byproduct_diffusion_rate, "byproduct_diffusion_rate"
        )
        if bdiff > 0.25:
            raise ValueError("byproduct_diffusion_rate must be in [0, 0.25]")
        bdec = _require_finite_real(self.byproduct_decay_rate, "byproduct_decay_rate")
        if bdec > 1.0:
            raise ValueError("byproduct_decay_rate must be in [0, 1]")
        _require_pos_int(self.part_a_steps, "part_a_steps")
        _require_pos_int(self.stage2_steps, "stage2_steps")
        _require_finite_real(
            self.stage2_timeout_seconds, "stage2_timeout_seconds", allow_zero=False
        )
        _require_pos_int(self.stage2_max_lineages_per_run, "stage2_max_lineages_per_run")
        _require_finite_real(self.stage2_rel_threshold, "stage2_rel_threshold")
        _require_finite_real(self.stage2_abs_threshold, "stage2_abs_threshold")

        if not isinstance(self.stage2_perturbations, tuple) or not self.stage2_perturbations:
            raise ValueError("stage2_perturbations must be a non-empty tuple")
        seen_names: set[str] = set()
        for item in self.stage2_perturbations:
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError(
                    "each stage2_perturbations entry must be (name, resource_initial_fill, initial_energy)"
                )
            pname, pfill, penergy = item
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError("stage2_perturbations names must be nonempty strings")
            if pname in seen_names:
                raise ValueError(
                    f"duplicate stage2_perturbations name: {pname!r}"
                )
            seen_names.add(pname)
            fval = _require_finite_real(pfill, f"stage2_perturbations[{pname}].fill")
            if fval > 1.0:
                raise ValueError(
                    f"stage2_perturbations[{pname}].fill must be in [0, 1]"
                )
            eval_ = _require_finite_real(
                penergy, f"stage2_perturbations[{pname}].initial_energy", allow_zero=False
            )
            if eval_ > float(self.evo_energy_max):
                raise ValueError(
                    f"stage2_perturbations[{pname}].initial_energy ({eval_}) must be <= evo_energy_max ({self.evo_energy_max})"
                )

        super().__post_init__()
        self.make_byproduct_config()
        self.make_tank_a_resource_config()
        self.make_tank_b_resource_config()

    def make_byproduct_config(
        self, *, excretion_fraction: float | None = None
    ) -> ByproductConfig:
        return ByproductConfig(
            capacity=self.byproduct_capacity,
            initial_fill=self.byproduct_initial_fill,
            excretion_fraction=(
                self.byproduct_excretion_fraction
                if excretion_fraction is None
                else float(excretion_fraction)
            ),
            diffusion_rate=self.byproduct_diffusion_rate,
            decay_rate=self.byproduct_decay_rate,
        )

    def make_evo_resource_config(
        self,
        *,
        excretion_fraction: float | None = None,
        resource_initial_fill: float | None = None,
    ) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=self.evo_regen_per_interval,
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=(
                self.evo_initial_fill
                if resource_initial_fill is None
                else float(resource_initial_fill)
            ),
            diffusion_rate=self.evo_diffusion_rate,
            byproduct=self.make_byproduct_config(excretion_fraction=excretion_fraction),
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
            byproduct=ByproductConfig(
                capacity=0.0,
                initial_fill=0.0,
                excretion_fraction=0.0,
                diffusion_rate=0.0,
                decay_rate=0.0,
            ),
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
            byproduct=self.make_byproduct_config(),
        )

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["stage2_perturbations"] = [
            [str(name), float(fill), float(energy)]
            for name, fill, energy in self.stage2_perturbations
        ]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ChemicalPlumeEvolutionConfig:
        kwargs = dict(data)
        raw_perts = kwargs.get("stage2_perturbations")
        if not isinstance(raw_perts, Sequence) or isinstance(raw_perts, (str, bytes)):
            raise ValueError("stage2_perturbations must be a sequence")
        kwargs["stage2_perturbations"] = tuple(
            (str(p[0]), float(p[1]), float(p[2]))  # type: ignore[index]
            for p in raw_perts
        )
        # Reuse parent conversion logic for inherited fields.
        kwargs["seeds"] = tuple(int(s) for s in kwargs["seeds"])  # type: ignore[union-attr]
        from simulation.cppn import MutationConfig, StructuralMutationConfig
        from simulation.shared_lifecycle import CapabilityCostConfig, SeparationConfig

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
        "experiments/shared_lifecycle/chemical_plume_evolution.py",
    )
    for rel in extra_relpaths:
        p = root / rel
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _canonical_byproduct_config_hash(byproduct_config: ByproductConfig) -> str:
    payload = json.dumps(
        asdict(byproduct_config), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def minimal_hinged_bending_founder_25in() -> CPPNGenome:
    """25->15 founder built programmatically by shifting all node IDs >= 22 by +3."""
    base = minimal_hinged_bending_founder_genome()
    assert base.input_size == SENSING_INPUT_SIZE == 22
    delta = BYPRODUCT_INPUT_SIZE - SENSING_INPUT_SIZE
    assert delta == 3
    nodes = tuple(
        NodeGene(n.id + delta, n.activation, n.bias)
        for n in base.nodes
    )
    connections = tuple(
        ConnectionGene(
            c.source + delta if c.source >= SENSING_INPUT_SIZE else c.source,
            c.target + delta if c.target >= SENSING_INPUT_SIZE else c.target,
            c.weight,
        )
        for c in base.connections
    )
    output_ids = tuple(oid + delta for oid in base.output_ids)
    return CPPNGenome(
        input_size=BYPRODUCT_INPUT_SIZE,
        output_size=base.output_size,
        nodes=nodes,
        connections=connections,
        output_ids=output_ids,
    )


def handbuilt_plume_avoiding_genome() -> CPPNGenome:
    """25->15 Part A mechanism genome: P2 skeleton bias + negative chemical-gradient reproduction steering."""
    base = minimal_hinged_bending_founder_25in()
    # output_ids[13] = node 38 (profile_logit[2]), output_ids[9..10] = nodes 34..35 (reproduce_dx/dy).
    nodes = tuple(
        NodeGene(n.id, n.activation, 1.0 if n.id == 38 else n.bias)
        for n in base.nodes
    )
    connections = base.connections + (
        ConnectionGene(23, 34, -6.0),
        ConnectionGene(24, 35, -6.0),
    )
    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=nodes,
        connections=connections,
        output_ids=base.output_ids,
    )


def _read_birth_overlap_stats(events_summary_path: Path) -> tuple[bool, str | None, dict]:
    if not events_summary_path.is_file():
        return False, "missing_events_summary", {}
    try:
        doc = json.loads(events_summary_path.read_text(encoding="utf-8"))
        counts_list = doc.get("counts")
        if not isinstance(counts_list, list):
            return False, "invalid_events_summary_format", {}
    except (OSError, ValueError) as exc:
        return False, f"unreadable_events_summary: {exc}", {}

    reserved = 0
    born = 0
    overlap_rej = 0
    for row in counts_list:
        ev = row.get("event")
        st = row.get("status")
        rsn = row.get("reason")
        cnt = int(row.get("count", 0))
        if ev == "agent_birth" and st == "reserved":
            reserved += cnt
        elif ev == "agent_birth" and st == "born":
            born += cnt
        elif ev == "agent_birth" and st == "rejected" and rsn == "birth_overlap":
            overlap_rej += cnt
    rate = float(overlap_rej / reserved) if reserved > 0 else None
    return (
        True,
        None,
        {
            "agent_birth_reserved": int(reserved),
            "agent_birth_born": int(born),
            "birth_overlap_rejections": int(overlap_rej),
            "birth_overlap_rejection_rate": rate,
        },
    )


def _compute_spatial_spread_from_snapshot(
    final_snapshot: Mapping[str, object],
) -> dict[str, float | int | None]:
    """Compute final agent-COM mean nearest-neighbor distance and occupied tile count."""
    agents = final_snapshot.get("agents")
    cells = final_snapshot.get("cells")
    if not isinstance(agents, list) or not isinstance(cells, list):
        return {
            "final_mean_agent_nn_dist": None,
            "final_com_rms_radius": None,
            "final_occupied_tiles": 0,
        }
    pos_by_cell = {
        str(c["id"]): (float(c["position"][0]), float(c["position"][1]))
        for c in cells
    }
    coms: list[tuple[float, float]] = []
    for ag in agents:
        cids = ag.get("cell_ids", [])
        if not cids:
            continue
        xs = [pos_by_cell[str(cid)][0] for cid in cids if str(cid) in pos_by_cell]
        ys = [pos_by_cell[str(cid)][1] for cid in cids if str(cid) in pos_by_cell]
        if xs:
            coms.append((float(sum(xs) / len(xs)), float(sum(ys) / len(ys))))

    nn_mean: float | None = None
    rms_radius: float | None = None
    if len(coms) >= 2:
        pts = np.asarray(coms, dtype=float)
        diff = pts[:, None, :] - pts[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dist_mat, np.inf)
        nn_mean = float(np.mean(np.min(dist_mat, axis=1)))
        centroid = np.mean(pts, axis=0)
        rms_radius = float(np.sqrt(np.mean(np.sum((pts - centroid) ** 2, axis=1))))

    res = final_snapshot.get("resources")
    occ_tiles = 0
    if isinstance(res, Mapping) and cells:
        origin = res.get("origin")
        csize = float(res.get("cell_size", 1.0))
        w = int(res.get("width", 0))
        h = int(res.get("height", 0))
        if isinstance(origin, Sequence) and len(origin) >= 2 and csize > 0.0:
            ox, oy = float(origin[0]), float(origin[1])
            tiles: set[tuple[int, int]] = set()
            for x, y in pos_by_cell.values():
                ix = int(math.floor((x - ox) / csize))
                iy = int(math.floor((y - oy) / csize))
                if 0 <= ix < w and 0 <= iy < h:
                    tiles.add((iy, ix))
            occ_tiles = len(tiles)

    return {
        "final_mean_agent_nn_dist": nn_mean,
        "final_com_rms_radius": rms_radius,
        "final_occupied_tiles": int(occ_tiles),
    }


def _strip_byproduct_balance_history(
    balance_history: Sequence[Mapping[str, object]],
) -> list[dict]:
    return [
        {k: v for k, v in row.items() if k not in _BYPRODUCT_BALANCE_KEYS}
        for row in balance_history
    ]


def _run_part_a_instrumentation_pass(
    *,
    genome: CPPNGenome,
    cfg: ChemicalPlumeEvolutionConfig,
    zero_byproduct_inputs: bool,
    excretion_fraction: float,
) -> dict:
    """Read-only instrumentation pass sampling pre-step real reflect gradients on reserved births."""
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config(excretion_fraction=excretion_fraction)
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    world = SharedLifecycleWorld(
        genome.copy(),
        seed=0,
        physics_dt=phys_cfg.dt,
        physics_config=phys_cfg,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        structural_mutation_config=None,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        max_control_intervals=cfg.part_a_steps,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        byproduct_sensing=True,
        zero_byproduct_inputs=zero_byproduct_inputs,
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=False,
        profile_one_reproduce_enabled=False,
        interpreter_genome=interp,
        interpreter_slot_mutation_prob=0.0,
    )
    assert world.resource_grid is not None
    w_tiles = int(res_cfg.width)
    h_tiles = int(res_cfg.height)
    deadline = time.monotonic() + float(cfg.timeout_seconds)

    interior_dots: list[float] = []
    interior_nonzero_dots: list[float] = []
    edge_dots: list[float] = []
    status = "completed"
    failure_reason: str | None = None

    for _ in range(int(cfg.part_a_steps)):
        if world.extinct:
            break
        # Capture exact pre-step reflect chemical gradient before world.step() senses & steps.
        pre_grad: dict[str, tuple[tuple[int, int] | None, tuple[float, float, float]]] = {}
        for cell in world.cells:
            t_idx = world.resource_grid.tile_index(cell.position)
            grad_triple = world.resource_grid.sense_local(
                cell.position, metabolism_type=1, boundary="reflect"
            )
            pre_grad[cell.id] = (t_idx, grad_triple)
        ev_start = len(world.events)
        try:
            world.step(deadline=deadline)
        except TimeoutError as exc:
            status = "timeout"
            failure_reason = str(exc)
            break
        except Exception as exc:
            status = "failed"
            failure_reason = f"{type(exc).__name__}: {exc}"
            break

        for ev in world.events[ev_start:]:
            if ev.get("event") == "agent_birth" and ev.get("status") == "reserved":
                pid = str(ev["parent_cell_id"])
                off = ev["offset"]
                t_idx, (_, gx, gy) = pre_grad[pid]
                dot = float(off[0] * gx + off[1] * gy)
                if t_idx is not None:
                    iy, ix = t_idx
                    if 1 <= ix <= w_tiles - 2 and 1 <= iy <= h_tiles - 2:
                        interior_dots.append(dot)
                        if gx != 0.0 or gy != 0.0:
                            interior_nonzero_dots.append(dot)
                    else:
                        edge_dots.append(dot)

    return {
        "status": status,
        "failure_reason": failure_reason,
        "interior_reserved_samples": len(interior_dots),
        "mean_interior_dot": (
            float(sum(interior_dots) / len(interior_dots)) if interior_dots else None
        ),
        "interior_nonzero_grad_samples": len(interior_nonzero_dots),
        "mean_interior_dot_nonzero": (
            float(sum(interior_nonzero_dots) / len(interior_nonzero_dots))
            if interior_nonzero_dots
            else None
        ),
        "edge_reserved_samples": len(edge_dots),
        "mean_edge_dot": (
            float(sum(edge_dots) / len(edge_dots)) if edge_dots else None
        ),
        "events": world.events,
        "agent_lineage": world.agent_lineage,
        "final_snapshot": world.snapshot(),
        "balance_history": world.balance_history,
    }


def _plot_part_a_figure(
    *,
    out_path: Path,
    cfg: ChemicalPlumeEvolutionConfig,
    part_a_summary: Mapping[str, object],
    series_by_arm: Mapping[str, dict[str, list[float]]],
    snapshots_by_arm: Mapping[str, dict],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    fig.suptitle(
        f"Slice 3 Part A: Hand-Built Plume Avoidance Mechanism Proof "
        f"({cfg.part_a_steps} intervals, dt={cfg.dt}, reflect boundary)",
        fontsize=12,
        fontweight="bold",
    )

    arm_specs = (
        ("part_a_plume_on", "Plume ON (excr=0.50)", "#1f77b4", "-"),
        ("part_a_plume_ablated", "Plume Ablated (zero bp inputs)", "#ff7f0e", "-"),
        ("part_a_no_excretion", "No Excretion (parity check)", "#2ca02c", "--"),
    )

    # Panel 1: Active cells & cumulative intake over time
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    has_ts = False
    for aname, alabel, acolor, als in arm_specs:
        ser = series_by_arm.get(aname)
        if not ser or not ser.get("control_interval"):
            continue
        has_ts = True
        x = np.asarray(ser["control_interval"], dtype=float)
        cells = np.asarray(ser["cells"], dtype=float)
        intake = np.cumsum(np.asarray(ser["intake"], dtype=float))
        ax1.plot(x, cells, color=acolor, linestyle=als, linewidth=1.5, label=f"{alabel} (cells)")
        ax1_r.plot(
            x,
            intake,
            color=acolor,
            linestyle=":" if als == "-" else "-.",
            linewidth=1.3,
            alpha=0.85,
            label=f"{alabel} (cum intake)",
        )
    ax1.set_title("1. Population & Cumulative Intake Over Time")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Active cells")
    ax1_r.set_ylabel("Cumulative intake")
    ax1.grid(alpha=0.25)
    if has_ts:
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper left")

    # Panel 2: Cumulative intake, births & birth_overlap rejection rate
    ax2 = axes[0, 1]
    runs_map = part_a_summary.get("runs", {})
    labels_short = ["Plume ON", "Plume Ablated", "No Excretion\n(parity check)"]
    x_pos = np.arange(3, dtype=float)
    births_vals = [
        float(runs_map.get(a[0], {}).get("agent_births", 0)) for a in arm_specs
    ]
    overlap_vals = [
        float(
            runs_map.get(a[0], {}).get("birth_overlap_rejection_rate") or 0.0
        )
        * 100.0
        for a in arm_specs
    ]
    w2 = 0.35
    ax2.bar(x_pos - w2 / 2, births_vals, w2, color="#4c78a8", label="Agent births")
    ax2_r = ax2.twinx()
    ax2_r.bar(
        x_pos + w2 / 2,
        overlap_vals,
        w2,
        color="#e45756",
        alpha=0.85,
        label="birth_overlap rej. (%)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_short, fontsize=8.0)
    ax2.set_title("2. Reproduction & Birth-Overlap Rejection Rate")
    ax2.set_ylabel("Agent births")
    ax2_r.set_ylabel("birth_overlap rejection (%)")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")

    # Panel 3: Pre-step offset · chem_grad on reserved agent_birth attempts
    ax3 = axes[1, 0]
    gmap = part_a_summary.get("gradient_alignment", {})
    on_g = gmap.get("part_a_plume_on", {})
    ab_g = gmap.get("part_a_plume_ablated", {})
    cats = ["Interior tiles", "Edge tiles"]
    xc = np.arange(2, dtype=float)
    on_dots = [
        float(on_g.get("mean_interior_dot") or 0.0),
        float(on_g.get("mean_edge_dot") or 0.0),
    ]
    ab_dots = [
        float(ab_g.get("mean_interior_dot") or 0.0),
        float(ab_g.get("mean_edge_dot") or 0.0),
    ]
    ax3.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax3.bar(xc - 0.18, on_dots, 0.34, color="#1f77b4", label="Plume ON")
    ax3.bar(xc + 0.18, ab_dots, 0.34, color="#ff7f0e", label="Plume Ablated")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(
        [
            f"Interior\n(n={on_g.get('interior_reserved_samples', 0)} / {ab_g.get('interior_reserved_samples', 0)})",
            f"Edge\n(n={on_g.get('edge_reserved_samples', 0)} / {ab_g.get('edge_reserved_samples', 0)})",
        ],
        fontsize=8.0,
    )
    ax3.set_title("3. Reserved-Birth Pre-Step Alignment (offset · chem_grad)")
    ax3.set_ylabel("Mean dot product (< 0 = down-gradient)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8.0, loc="best")

    # Panel 4: Final cell spatial layout & byproduct plume heatmap (Plume ON vs Ablated)
    ax4 = axes[1, 1]
    snap_on = snapshots_by_arm.get("part_a_plume_on")
    snap_ab = snapshots_by_arm.get("part_a_plume_ablated")
    if snap_on and isinstance(snap_on.get("resources"), Mapping):
        res_on = snap_on["resources"]
        bp = res_on.get("byproduct_amounts")
        if bp is not None:
            arr = np.asarray(bp, dtype=float)
            ox, oy = float(res_on["origin"][0]), float(res_on["origin"][1])
            csize = float(res_on["cell_size"])
            extent = (
                ox,
                ox + arr.shape[1] * csize,
                oy,
                oy + arr.shape[0] * csize,
            )
            im = ax4.imshow(
                arr,
                origin="lower",
                extent=extent,
                cmap="YlOrBr",
                alpha=0.65,
                vmin=0.0,
                vmax=float(cfg.byproduct_capacity),
            )
            fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04, label="ON Byproduct B")
        cells_on = snap_on.get("cells", [])
        if cells_on:
            ax4.scatter(
                [c["position"][0] for c in cells_on],
                [c["position"][1] for c in cells_on],
                s=18,
                color="#1f77b4",
                edgecolors="white",
                linewidths=0.4,
                label=f"ON cells (n={len(cells_on)})",
            )
    if snap_ab:
        cells_ab = snap_ab.get("cells", [])
        if cells_ab:
            ax4.scatter(
                [c["position"][0] for c in cells_ab],
                [c["position"][1] for c in cells_ab],
                s=18,
                marker="x",
                color="#d62728",
                linewidths=1.0,
                label=f"Ablated cells (n={len(cells_ab)})",
            )
    ax4.set_title("4. Final Spatial Distribution (ON Plume Heatmap + Cells)")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")
    ax4.set_aspect("equal", adjustable="box")
    ax4.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_part_a_mechanism_proof(
    *,
    cfg: ChemicalPlumeEvolutionConfig,
    out_dir: Path,
    conservation_tol: float = _CONSERVATION_TOL,
) -> dict:
    """Execute Part A hand-built mechanism proof (ON, ABLATED, NO_EXCRETION parity check)."""
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty Part A directory: {out_path}"
        )
    ensure_dir(out_path)

    part_a_t0 = time.monotonic()
    genome = handbuilt_plume_avoiding_genome()
    phys_cfg = cfg.make_rft_physics_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    arm_defs = (
        ("part_a_plume_on", False, cfg.byproduct_excretion_fraction),
        ("part_a_plume_ablated", True, cfg.byproduct_excretion_fraction),
        ("part_a_no_excretion", False, 0.0),
    )

    runs_out: dict[str, dict] = {}
    grad_out: dict[str, dict] = {}
    inst_by_arm: dict[str, dict] = {}
    series_by_arm: dict[str, dict[str, list[float]]] = {}
    snapshots_by_arm: dict[str, dict] = {}
    reasons: list[str] = []

    for aname, zero_bp, exc_frac in arm_defs:
        arm_dir = out_path / aname
        res_cfg = cfg.make_evo_resource_config(excretion_fraction=exc_frac)
        print(
            f"[Part A] Running {aname} (steps={cfg.part_a_steps}, zero_bp={zero_bp}, exc={exc_frac})...",
            flush=True,
        )
        try:
            rec = run_single_ecology(
                condition=aname,
                seed=0,
                genome=genome.copy(),
                founder_kind="handbuilt_plume_avoiding_25in",
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=None,
                structural_mutation_config=None,
                initial_energy=cfg.evo_initial_energy,
                energy_max=cfg.evo_energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.part_a_steps,
                max_control_intervals=cfg.part_a_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=arm_dir,
                compact_events=True,
                verify_replay=True,
                bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
                environment_sensing=True,
                bond_signaling=False,
                byproduct_sensing=True,
                zero_byproduct_inputs=zero_bp,
                physics_config=phys_cfg,
                tissue_bending=True,
                homogeneous_tissue=False,
                axial_only=False,
                profile_one_reproduce_enabled=False,
                interpreter_genome=interp,
                interpreter_slot_mutation_prob=0.0,
                save_final_genomes=True,
                purpose=(
                    "Slice 3 Part A hand-built plume-avoidance mechanism proof "
                    "(not an evolved organism)"
                ),
            )
        except Exception as exc:
            ensure_dir(arm_dir)
            rec = {
                "condition": aname,
                "seed": 0,
                "status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "completed_intervals": 0,
                "extinct": True,
                "replay_exact_match": (
                    False if "replay mismatch" in str(exc).lower() else None
                ),
                "max_resource_conservation_error": None,
                "max_cell_energy_conservation_error": None,
                "cumulative_intake": 0.0,
                "cumulative_intake_b": 0.0,
                "agent_births": 0,
                "final_active_agents": 0,
                "final_cells": 0,
            }

        ev_ok, ev_err, overlap_stats = _read_birth_overlap_stats(
            arm_dir / "events_summary.json"
        )
        snap_path = arm_dir / "final_snapshot.json"
        metrics_path = arm_dir / "metrics.csv"
        maint_passed = False
        maint_err: str | None = None
        spread = {
            "final_mean_agent_nn_dist": None,
            "final_com_rms_radius": None,
            "final_occupied_tiles": 0,
        }
        if snap_path.is_file() and metrics_path.is_file():
            snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
            ser_doc = _read_metrics_csv(metrics_path)
            snapshots_by_arm[aname] = snap_doc
            series_by_arm[aname] = ser_doc
            spread = _compute_spatial_spread_from_snapshot(snap_doc)
            ma = verify_maintenance_accounting(
                series=ser_doc,
                final_snapshot=snap_doc,
                use_capability_cost=True,
                homogeneous_tissue=False,
                axial_only=False,
                cfg=cfg,
            )
            maint_passed = bool(ma["passed"])
            maint_err = None if ma["passed"] else "; ".join(ma["reasons"])
        else:
            maint_err = "missing_snapshot_or_metrics"

        rec = dict(rec)
        rec.update(overlap_stats)
        rec.update(spread)
        rec["events_summary_valid"] = ev_ok
        rec["events_summary_error"] = ev_err
        rec["maintenance_accounting_passed"] = maint_passed
        rec["maintenance_accounting_error"] = maint_err
        _write_json(arm_dir / "run_record.json", rec)
        runs_out[aname] = rec

        if rec.get("status") != "completed":
            reasons.append(f"{aname}: status={rec.get('status')!r}")
        if rec.get("completed_intervals") != int(cfg.part_a_steps):
            reasons.append(
                f"{aname}: completed_intervals={rec.get('completed_intervals')} != {cfg.part_a_steps}"
            )
        if rec.get("replay_exact_match") is not True:
            reasons.append(f"{aname}: replay_exact_match={rec.get('replay_exact_match')!r}")
        if not maint_passed:
            reasons.append(f"{aname}: maintenance_accounting_failed ({maint_err})")
        if float(rec.get("cumulative_intake_b", -1.0)) != 0.0:
            reasons.append(
                f"{aname}: cumulative_intake_b={rec.get('cumulative_intake_b')!r} != 0.0"
            )
        res_err = rec.get("max_resource_conservation_error")
        cell_err = rec.get("max_cell_energy_conservation_error")
        if (
            res_err is None
            or not math.isfinite(float(res_err))
            or float(res_err) > float(conservation_tol)
        ):
            reasons.append(
                f"{aname}: max_resource_conservation_error={res_err!r} > {conservation_tol}"
            )
        if (
            cell_err is None
            or not math.isfinite(float(cell_err))
            or float(cell_err) > float(conservation_tol)
        ):
            reasons.append(
                f"{aname}: max_cell_energy_conservation_error={cell_err!r} > {conservation_tol}"
            )

        # Read-only instrumentation pass only when primary run completed cleanly.
        if rec.get("status") == "completed":
            inst = _run_part_a_instrumentation_pass(
                genome=genome,
                cfg=cfg,
                zero_byproduct_inputs=zero_bp,
                excretion_fraction=exc_frac,
            )
            inst_by_arm[aname] = inst
            grad_out[aname] = {
                "status": inst["status"],
                "interior_reserved_samples": int(inst["interior_reserved_samples"]),
                "mean_interior_dot": inst["mean_interior_dot"],
                "interior_nonzero_grad_samples": int(
                    inst["interior_nonzero_grad_samples"]
                ),
                "mean_interior_dot_nonzero": inst["mean_interior_dot_nonzero"],
                "edge_reserved_samples": int(inst["edge_reserved_samples"]),
                "mean_edge_dot": inst["mean_edge_dot"],
            }
            if inst["status"] != "completed":
                reasons.append(
                    f"{aname}: instrumentation pass status={inst['status']!r}"
                )
            elif aname in snapshots_by_arm and (
                inst["final_snapshot"]["cells"] != snapshots_by_arm[aname]["cells"]
            ):
                reasons.append(
                    f"{aname}: instrumentation snapshot diverged from run_single_ecology"
                )
        else:
            grad_out[aname] = {
                "status": str(rec.get("status")),
                "interior_reserved_samples": 0,
                "mean_interior_dot": None,
                "interior_nonzero_grad_samples": 0,
                "mean_interior_dot_nonzero": None,
                "edge_reserved_samples": 0,
                "mean_edge_dot": None,
            }

    # Exact flag-integrity parity check: part_a_plume_ablated == part_a_no_excretion.
    parity_doc = {
        "role": "flag_integrity_parity_check (part_a_plume_ablated vs part_a_no_excretion)",
        "passed": False,
        "events_equal": False,
        "lineage_equal": False,
        "cells_equal": False,
        "bonds_equal": False,
        "non_byproduct_balance_equal": False,
    }
    if "part_a_plume_ablated" in inst_by_arm and "part_a_no_excretion" in inst_by_arm:
        ia = inst_by_arm["part_a_plume_ablated"]
        in_ = inst_by_arm["part_a_no_excretion"]
        ev_eq = ia["events"] == in_["events"]
        lin_eq = ia["agent_lineage"] == in_["agent_lineage"]
        cells_eq = ia["final_snapshot"]["cells"] == in_["final_snapshot"]["cells"]
        bonds_eq = ia["final_snapshot"]["bonds"] == in_["final_snapshot"]["bonds"]
        bal_eq = _strip_byproduct_balance_history(
            ia["balance_history"]
        ) == _strip_byproduct_balance_history(in_["balance_history"])
        parity_doc.update(
            {
                "events_equal": bool(ev_eq),
                "lineage_equal": bool(lin_eq),
                "cells_equal": bool(cells_eq),
                "bonds_equal": bool(bonds_eq),
                "non_byproduct_balance_equal": bool(bal_eq),
                "passed": bool(ev_eq and lin_eq and cells_eq and bonds_eq and bal_eq),
            }
        )
    if not parity_doc["passed"]:
        reasons.append(f"flag_integrity_parity_failed: {parity_doc}")

    # Mechanism directional and demographic gates.
    r_on = runs_out["part_a_plume_on"]
    r_ab = runs_out["part_a_plume_ablated"]
    if bool(r_on.get("extinct", True)) or int(r_on.get("final_active_agents", 0)) <= 0:
        reasons.append("part_a_plume_on went extinct")
    if float(r_on.get("cumulative_intake", 0.0)) <= float(
        r_ab.get("cumulative_intake", 0.0)
    ):
        reasons.append(
            f"part_a_plume_on intake ({r_on.get('cumulative_intake')}) "
            f"<= ablated ({r_ab.get('cumulative_intake')})"
        )
    if int(r_on.get("agent_births", 0)) <= int(r_ab.get("agent_births", 0)):
        reasons.append(
            f"part_a_plume_on births ({r_on.get('agent_births')}) "
            f"<= ablated ({r_ab.get('agent_births')})"
        )

    g_on = grad_out["part_a_plume_on"]
    g_ab = grad_out["part_a_plume_ablated"]
    if int(g_on["interior_reserved_samples"]) <= 0:
        reasons.append("part_a_plume_on interior_reserved_samples == 0")
    elif g_on["mean_interior_dot"] is None or float(g_on["mean_interior_dot"]) >= 0.0:
        reasons.append(
            f"part_a_plume_on mean_interior_dot={g_on['mean_interior_dot']!r} >= 0.0"
        )
    if (
        g_on["mean_interior_dot"] is None
        or g_ab["mean_interior_dot"] is None
        or float(g_on["mean_interior_dot"]) >= float(g_ab["mean_interior_dot"])
    ):
        reasons.append(
            f"part_a_plume_on mean_interior_dot ({g_on['mean_interior_dot']!r}) "
            f">= ablated ({g_ab['mean_interior_dot']!r})"
        )

    part_a_elapsed = time.monotonic() - part_a_t0
    summary = {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "part_a_steps": int(cfg.part_a_steps),
        "elapsed_seconds": float(part_a_elapsed),
        "flag_integrity_parity": parity_doc,
        "gradient_alignment": grad_out,
        "runs": runs_out,
    }
    _write_json(out_path / "part_a_summary.json", summary)
    _plot_part_a_figure(
        out_path=out_path / "part_a_mechanism.png",
        cfg=cfg,
        part_a_summary=summary,
        series_by_arm=series_by_arm,
        snapshots_by_arm=snapshots_by_arm,
    )
    print(
        f"[Part A] Done: passed={summary['passed']} elapsed={part_a_elapsed:.2f}s "
        f"intake(on/ab)={r_on.get('cumulative_intake'):.1f}/{r_ab.get('cumulative_intake'):.1f} "
        f"births(on/ab)={r_on.get('agent_births')}/{r_ab.get('agent_births')} "
        f"interior_dot(on/ab)={g_on['mean_interior_dot']}/{g_ab['mean_interior_dot']} "
        f"parity={parity_doc['passed']}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Condition-matched Tank A & Tank B isolated assays + Stage-2 workers
# ---------------------------------------------------------------------------


def _compute_tank_a_arm_raw(
    genome_dict: dict,
    interpreter_genome_dict: dict,
    *,
    homogeneous_tissue: bool,
    axial_only: bool,
    zero_byproduct_inputs: bool,
    cfg: ChemicalPlumeEvolutionConfig,
) -> tuple[dict, dict, float]:
    """Single-source Tank A raw runner (RFT + isotropic, 25-input condition-matched)."""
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
        byproduct_sensing=True,
        zero_byproduct_inputs=zero_byproduct_inputs,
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
        byproduct_sensing=True,
        zero_byproduct_inputs=zero_byproduct_inputs,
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
    zero_byproduct_inputs: bool,
    tank_b_cost: EnergyCostConfig,
    cfg: ChemicalPlumeEvolutionConfig,
) -> tuple[dict, float]:
    """Single-source Tank B raw runner (condition-matched zero_byproduct_inputs & byproduct plume)."""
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
        byproduct_sensing=True,
        zero_byproduct_inputs=zero_byproduct_inputs,
        deadline=t0 + cfg.assay_timeout_seconds,
    )
    t1 = time.monotonic()
    return tank_b_rft, float(t1 - t0)


def _compute_stage2_trajectory_hash(
    *,
    events_lifecycle: Sequence[Mapping[str, object]],
    final_snapshot: Mapping[str, object],
) -> str:
    """Deterministic trajectory hash over non-directly-perturbed lifecycle & final position state."""
    filtered_events: list[dict] = []
    for ev in events_lifecycle:
        ename = ev.get("event")
        if ename not in ("agent_birth", "cell_death"):
            continue
        item: dict[str, object] = {
            "event": str(ename),
            "status": None if ev.get("status") is None else str(ev.get("status")),
            "control_interval": int(ev.get("control_interval", -1)),
        }
        for key in (
            "agent_id",
            "parent_agent_id",
            "child_agent_id",
            "cell_id",
            "parent_cell_id",
            "reason",
        ):
            if key in ev and ev[key] is not None:
                item[key] = str(ev[key])
        for vkey in ("position", "offset"):
            if vkey in ev and isinstance(ev[vkey], Sequence):
                item[vkey] = [round(float(x), 6) for x in ev[vkey]]
        filtered_events.append(item)

    cells = final_snapshot.get("cells", [])
    final_positions = sorted(
        (
            str(c["id"]),
            round(float(c["position"][0]), 6),
            round(float(c["position"][1]), 6),
        )
        for c in cells
        if isinstance(c, Mapping)
    )
    payload = json.dumps(
        {"events": filtered_events, "final_positions": final_positions},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_stage2_arm_raw(
    *,
    genome_dict: dict,
    interpreter_genome_dict: dict,
    perturbation_name: str,
    resource_initial_fill: float,
    initial_energy: float,
    zero_byproduct_inputs: bool,
    out_dir: Path,
    label: str,
    cfg: ChemicalPlumeEvolutionConfig,
) -> tuple[dict, float]:
    """Run one unmutated Stage-2 ablation arm and return deterministic metrics + elapsed seconds."""
    genome = CPPNGenome.from_dict(genome_dict)
    interp = InterpreterGenome.from_dict(interpreter_genome_dict)
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config(resource_initial_fill=resource_initial_fill)
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    arm_dir = Path(out_dir)

    t0 = time.monotonic()
    try:
        rec = run_single_ecology(
            condition=f"stage2_{label}_{perturbation_name}_{'off' if zero_byproduct_inputs else 'on'}",
            seed=0,
            genome=genome.copy(),
            founder_kind=f"stage2_representative:{label}",
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            structural_mutation_config=None,
            initial_energy=float(initial_energy),
            energy_max=cfg.evo_energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.stage2_steps,
            max_control_intervals=cfg.stage2_steps,
            timeout_seconds=cfg.stage2_timeout_seconds,
            out_dir=arm_dir,
            compact_events=True,
            verify_replay=False,
            bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
            environment_sensing=True,
            bond_signaling=False,
            byproduct_sensing=True,
            zero_byproduct_inputs=zero_byproduct_inputs,
            physics_config=phys_cfg,
            tissue_bending=True,
            homogeneous_tissue=False,
            axial_only=False,
            profile_one_reproduce_enabled=False,
            interpreter_genome=interp,
            interpreter_slot_mutation_prob=0.0,
            save_final_genomes=False,
            purpose=(
                "Slice 3 Stage-2 multi-perturbation causal olfaction ablation "
                "(deterministic initial-condition robustness perturbation, not independent RNG seed)"
            ),
        )
    except Exception as exc:
        elapsed_s = float(time.monotonic() - t0)
        return (
            {
                "status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "completed_intervals": 0,
                "extinct": True,
                "cumulative_intake": 0.0,
                "cumulative_intake_b": 0.0,
                "agent_births": 0,
                "final_active_agents": 0,
                "final_cells": 0,
                "birth_overlap_rejections": 0,
                "agent_birth_reserved": 0,
                "birth_overlap_rejection_rate": None,
                "final_mean_agent_nn_dist": None,
                "final_com_rms_radius": None,
                "final_occupied_tiles": 0,
                "trajectory_hash": None,
                "out_dir": str(arm_dir),
            },
            elapsed_s,
        )
    elapsed_s = float(time.monotonic() - t0)

    _, _, overlap = _read_birth_overlap_stats(arm_dir / "events_summary.json")
    snap_doc = json.loads((arm_dir / "final_snapshot.json").read_text(encoding="utf-8"))
    ev_life = json.loads(
        (arm_dir / "events_lifecycle.json").read_text(encoding="utf-8")
    )
    spread = _compute_spatial_spread_from_snapshot(snap_doc)
    traj_hash = _compute_stage2_trajectory_hash(
        events_lifecycle=ev_life, final_snapshot=snap_doc
    )

    arm_doc = {
        "status": str(rec.get("status")),
        "failure_reason": rec.get("failure_reason"),
        "completed_intervals": int(rec.get("completed_intervals", 0)),
        "extinct": bool(rec.get("extinct", True)),
        "cumulative_intake": float(rec.get("cumulative_intake", 0.0)),
        "cumulative_intake_b": float(rec.get("cumulative_intake_b", 0.0)),
        "agent_births": int(rec.get("agent_births", 0)),
        "final_active_agents": int(rec.get("final_active_agents", 0)),
        "final_cells": int(rec.get("final_cells", 0)),
        "birth_overlap_rejections": int(overlap.get("birth_overlap_rejections", 0)),
        "agent_birth_reserved": int(overlap.get("agent_birth_reserved", 0)),
        "birth_overlap_rejection_rate": overlap.get("birth_overlap_rejection_rate"),
        "final_mean_agent_nn_dist": spread["final_mean_agent_nn_dist"],
        "final_com_rms_radius": spread["final_com_rms_radius"],
        "final_occupied_tiles": int(spread["final_occupied_tiles"] or 0),
        "trajectory_hash": traj_hash,
        "out_dir": str(arm_dir),
    }
    return arm_doc, elapsed_s


def _run_slice3_worker(chunk_payload: dict, out_dir: Path) -> None:
    """Top-level worker entry for Windows Job Object-contained Tank A, Tank B, and Stage-2 chunks."""
    cfg = ChemicalPlumeEvolutionConfig.from_dict(chunk_payload["config"])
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
            raise ValueError(f"unknown slice3 worker task kind: {kind!r}")
    ensure_dir(out_dir)
    _write_json(out_dir / "chunk_results.json", {"results": results, "timings": timings})


def _precompute_assay_arms_parallel(
    *,
    tank_a_items: Sequence[dict],
    tank_b_items: Sequence[dict],
    cfg: ChemicalPlumeEvolutionConfig,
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

    n_chunks = min(len(all_items), max(assay_workers, assay_workers * 6))
    chunks = [all_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()
    max_arm_s = 0.0

    with tempfile.TemporaryDirectory(prefix="slice3_assay_chunks_") as tmp_root_str:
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
            worker_module="experiments.shared_lifecycle.chemical_plume_evolution",
            worker_func="_run_slice3_worker",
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
    cfg: ChemicalPlumeEvolutionConfig,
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

    n_chunks = min(len(sorted_items), max(assay_workers, assay_workers * 4))
    chunks = [sorted_items[i::n_chunks] for i in range(n_chunks)]
    cfg_dict = cfg.to_dict()

    with tempfile.TemporaryDirectory(prefix="slice3_stage2_chunks_") as tmp_root_str:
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
            worker_module="experiments.shared_lifecycle.chemical_plume_evolution",
            worker_func="_run_slice3_worker",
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
            for key_str, elapsed_s in chunk_doc["timings"].items():
                timings.append(float(elapsed_s))
    return results_map, timings


def run_dual_tank_assay_for_pair(
    *,
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    cfg: ChemicalPlumeEvolutionConfig,
    homogeneous_tissue: bool,
    axial_only: bool,
    zero_byproduct_inputs: bool,
    tank_b_cost: EnergyCostConfig,
    genome_hash: str | None = None,
    tank_a_cache: dict[tuple[str, str, bool, bool, bool], tuple[dict, dict]] | None = None,
    tank_b_cache: dict[tuple[str, str, bool, bool, bool, str, str], dict] | None = None,
    strict_cache_only: bool = False,
    arm_timings_out: list[float] | None = None,
) -> dict:
    """Run condition-matched Tank A & Tank B isolated assays for one (genome, interpreter) pair."""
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
    bp_hash = _canonical_byproduct_config_hash(cfg.make_byproduct_config())
    zbp = bool(zero_byproduct_inputs)

    def _get_tank_a(interp_hash: str, interp_dict: dict) -> tuple[dict, dict]:
        key = (g_hash, interp_hash, bool(homogeneous_tissue), bool(axial_only), zbp)
        if tank_a_cache is not None and key in tank_a_cache:
            return tank_a_cache[key]
        if strict_cache_only:
            raise RuntimeError(f"Tank A cache miss during parallel aggregation: {key}")
        rft, iso, arm_s = _compute_tank_a_arm_raw(
            g_dict,
            interp_dict,
            homogeneous_tissue=homogeneous_tissue,
            axial_only=axial_only,
            zero_byproduct_inputs=zbp,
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
            zbp,
            cost_hash,
            bp_hash,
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
            zero_byproduct_inputs=zbp,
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
    delta_non_stem_a = int(
        eval_ev_a["dev_non_stem_cells"] - eval_def_a["dev_non_stem_cells"]
    )

    t_settle_b = max(int(ev_b_rft["last_topo_step"]), int(def_b_rft["last_topo_step"]))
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
        "zero_byproduct_inputs": zbp,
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
            "delta_mean_abs_bend": float(
                eval_ev_a["mean_abs_bend"] - eval_def_a["mean_abs_bend"]
            ),
            "delta_mean_abs_bend_post": (
                float(eval_ev_a["mean_abs_bend_post"] - eval_def_a["mean_abs_bend_post"])
                if (
                    eval_ev_a["mean_abs_bend_post"] is not None
                    and eval_def_a["mean_abs_bend_post"] is not None
                )
                else None
            ),
            "morphology_evolved": _tank_morphology_fields(ev_a_rft),
        },
        "tank_b": {
            "cost_config_hash": cost_hash,
            "byproduct_config_hash": bp_hash,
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
            "morphology_evolved": _tank_morphology_fields(ev_b_rft),
        },
    }


# ---------------------------------------------------------------------------
# Stage-2 representative selection, multi-perturbation ablation & classifier
# ---------------------------------------------------------------------------


def select_stage2_representatives(
    final_genomes_rows: Sequence[Mapping[str, object]],
    *,
    max_lineages: int = 2,
) -> list[dict]:
    """Deterministically select up to max_lineages active-olfaction (genome, interpreter) pairs."""
    limit = _require_pos_int(max_lineages, "max_lineages")
    grouped: dict[tuple[str, str], dict] = {}
    for row in final_genomes_rows:
        g_dict = row["genome"]
        i_dict = row["interpreter_genome"]
        assert isinstance(g_dict, dict) and isinstance(i_dict, dict)
        g_hash = str(row["genome_hash"])
        i_hash = InterpreterGenome.from_dict(i_dict).canonical_hash()
        pkey = (g_hash, i_hash)
        if pkey not in grouped:
            audit = audit_operable_sensing_and_wiring(g_dict, i_dict)
            bp_edges = sum(
                1
                for c in g_dict.get("connections", [])
                if c.get("enabled", True)
                and int(c["source"]) in BYPRODUCT_SENSING_INPUT_IDS
            )
            grouped[pkey] = {
                "genome_hash": g_hash,
                "interpreter_hash": i_hash,
                "genome": g_dict,
                "interpreter_genome": i_dict,
                "surviving_count": 0,
                "max_generation": -1,
                "total_cells": 0,
                "min_agent_order": int(row["agent_order"]),
                "byproduct_edge_count": int(bp_edges),
                "audit_full": audit,
            }
        entry = grouped[pkey]
        entry["surviving_count"] += 1
        entry["max_generation"] = max(entry["max_generation"], int(row["generation"]))
        entry["total_cells"] += int(row["cell_count"])
        entry["min_agent_order"] = min(entry["min_agent_order"], int(row["agent_order"]))

    active_candidates = [
        item
        for item in grouped.values()
        if bool(item["audit_full"].get("active_byproduct_sensing_reach", False))
    ]
    if not active_candidates:
        return []

    def _abundant_key(item: dict) -> tuple:
        return (
            -int(item["surviving_count"]),
            -int(item["max_generation"]),
            -int(item["total_cells"]),
            int(item["min_agent_order"]),
            str(item["genome_hash"]),
            str(item["interpreter_hash"]),
        )

    def _edge_key(item: dict) -> tuple:
        return (
            -int(item["byproduct_edge_count"]),
            -int(item["surviving_count"]),
            -int(item["max_generation"]),
            -int(item["total_cells"]),
            int(item["min_agent_order"]),
            str(item["genome_hash"]),
            str(item["interpreter_hash"]),
        )

    selected: list[dict] = []
    first = min(active_candidates, key=_abundant_key)
    selected.append({**first, "selection_reason": "top_abundant"})
    if limit >= 2:
        remaining = [
            item
            for item in active_candidates
            if (item["genome_hash"], item["interpreter_hash"])
            != (first["genome_hash"], first["interpreter_hash"])
        ]
        if remaining:
            second = min(remaining, key=_edge_key)
            selected.append({**second, "selection_reason": "max_byproduct_edges"})
    return selected


def classify_stage2_ablation(
    perturbations: Mapping[str, Mapping[str, Mapping[str, object]]] | None,
    *,
    rel_threshold: float = 0.10,
    abs_threshold: float = 50.0,
) -> dict:
    """Classify one Stage-2 multi-perturbation causal olfaction ablation into the 5 fixed labels."""
    if perturbations is None:
        return {
            "classification": "no_active_olfaction_edges",
            "mean_on_intake": None,
            "mean_off_intake": None,
            "delta_intake": None,
            "relative_delta": None,
            "distinct_trajectory_count": 0,
            "distinct_on_gt_off_count": 0,
            "distinct_off_gt_on_count": 0,
            "timeout_arm_count": 0,
            "failed_arm_count": 0,
            "per_perturbation_deltas": {},
        }
    if not perturbations:
        return {
            "classification": "assay_failed",
            "mean_on_intake": None,
            "mean_off_intake": None,
            "delta_intake": None,
            "relative_delta": None,
            "distinct_trajectory_count": 0,
            "distinct_on_gt_off_count": 0,
            "distinct_off_gt_on_count": 0,
            "timeout_arm_count": 0,
            "failed_arm_count": 1,
            "per_perturbation_deltas": {},
        }

    timeout_arms = 0
    failed_arms = 0
    on_intakes: list[float] = []
    off_intakes: list[float] = []
    all_traj_keys: set[tuple[object, object]] = set()
    on_gt_off_keys: set[tuple[object, object]] = set()
    off_gt_on_keys: set[tuple[object, object]] = set()
    per_pert_deltas: dict[str, dict] = {}

    for pname in sorted(perturbations.keys()):
        pdoc = perturbations[pname]
        arm_on = pdoc["on"]
        arm_off = pdoc["off"]
        for arm in (arm_on, arm_off):
            st = str(arm.get("status"))
            if st != "completed":
                failed_arms += 1
                if st == "timeout" or arm.get("failure_reason") == "timeout":
                    timeout_arms += 1
        on_i = float(arm_on.get("cumulative_intake", 0.0))
        off_i = float(arm_off.get("cumulative_intake", 0.0))
        on_intakes.append(on_i)
        off_intakes.append(off_i)

        tkey = (arm_on.get("trajectory_hash"), arm_off.get("trajectory_hash"))
        all_traj_keys.add(tkey)
        if on_i > off_i:
            on_gt_off_keys.add(tkey)
        elif off_i > on_i:
            off_gt_on_keys.add(tkey)

        ov_on = arm_on.get("birth_overlap_rejection_rate")
        ov_off = arm_off.get("birth_overlap_rejection_rate")
        nn_on = arm_on.get("final_mean_agent_nn_dist")
        nn_off = arm_off.get("final_mean_agent_nn_dist")
        occ_on = arm_on.get("final_occupied_tiles")
        occ_off = arm_off.get("final_occupied_tiles")

        per_pert_deltas[pname] = {
            "intake_on": on_i,
            "intake_off": off_i,
            "delta_intake": float(on_i - off_i),
            "birth_overlap_rate_on": None if ov_on is None else float(ov_on),
            "birth_overlap_rate_off": None if ov_off is None else float(ov_off),
            "delta_birth_overlap_rate": (
                float(float(ov_on) - float(ov_off))
                if (ov_on is not None and ov_off is not None)
                else None
            ),
            "mean_agent_nn_dist_on": None if nn_on is None else float(nn_on),
            "mean_agent_nn_dist_off": None if nn_off is None else float(nn_off),
            "delta_mean_agent_nn_dist": (
                float(float(nn_on) - float(nn_off))
                if (nn_on is not None and nn_off is not None)
                else None
            ),
            "occupied_tiles_on": None if occ_on is None else int(occ_on),
            "occupied_tiles_off": None if occ_off is None else int(occ_off),
            "delta_occupied_tiles": (
                int(occ_on) - int(occ_off)
                if (occ_on is not None and occ_off is not None)
                else None
            ),
            "trajectory_hash_on": arm_on.get("trajectory_hash"),
            "trajectory_hash_off": arm_off.get("trajectory_hash"),
        }

    mean_on = float(sum(on_intakes) / len(on_intakes))
    mean_off = float(sum(off_intakes) / len(off_intakes))
    delta = float(mean_on - mean_off)
    rel = float(delta / max(mean_off, 1.0))

    if failed_arms > 0:
        label = "assay_failed"
    elif (
        delta >= float(abs_threshold)
        and rel >= float(rel_threshold)
        and len(on_gt_off_keys) >= 2
    ):
        label = "adaptive_olfaction"
    elif (
        delta <= -float(abs_threshold)
        and rel <= -float(rel_threshold)
        and len(off_gt_on_keys) >= 2
    ):
        label = "deleterious_olfaction"
    else:
        label = "neutral_hitchhiking"

    return {
        "classification": label,
        "mean_on_intake": mean_on,
        "mean_off_intake": mean_off,
        "delta_intake": delta,
        "relative_delta": rel,
        "distinct_trajectory_count": len(all_traj_keys),
        "distinct_on_gt_off_count": len(on_gt_off_keys),
        "distinct_off_gt_on_count": len(off_gt_on_keys),
        "timeout_arm_count": int(timeout_arms),
        "failed_arm_count": int(failed_arms),
        "per_perturbation_deltas": per_pert_deltas,
    }


def run_stage2_ablation_for_representative(
    *,
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    cfg: ChemicalPlumeEvolutionConfig,
    out_dir: Path,
    label: str = "rep",
) -> dict:
    """Run all Stage-2 initial-condition perturbations ON/OFF sequentially for one representative."""
    g_dict = genome.to_dict()
    i_dict = interpreter_genome.to_dict()
    perturbations_doc: dict[str, dict] = {}
    arm_timings: list[float] = []

    for pname, pfill, penergy in cfg.stage2_perturbations:
        arm_on, s_on = _compute_stage2_arm_raw(
            genome_dict=g_dict,
            interpreter_genome_dict=i_dict,
            perturbation_name=pname,
            resource_initial_fill=pfill,
            initial_energy=penergy,
            zero_byproduct_inputs=False,
            out_dir=Path(out_dir) / f"{pname}_on",
            label=label,
            cfg=cfg,
        )
        arm_off, s_off = _compute_stage2_arm_raw(
            genome_dict=g_dict,
            interpreter_genome_dict=i_dict,
            perturbation_name=pname,
            resource_initial_fill=pfill,
            initial_energy=penergy,
            zero_byproduct_inputs=True,
            out_dir=Path(out_dir) / f"{pname}_off",
            label=label,
            cfg=cfg,
        )
        arm_timings.extend([s_on, s_off])
        perturbations_doc[pname] = {"on": arm_on, "off": arm_off}

    classified = classify_stage2_ablation(
        perturbations_doc,
        rel_threshold=cfg.stage2_rel_threshold,
        abs_threshold=cfg.stage2_abs_threshold,
    )
    return {
        **classified,
        "label": label,
        "perturbations": perturbations_doc,
        "arm_timings_seconds": arm_timings,
    }


# ---------------------------------------------------------------------------
# Acceptance & Stage-0 Pilot Gate
# ---------------------------------------------------------------------------


def evaluate_suite_acceptance(
    *,
    expected_pairs: Sequence[tuple[str, int]],
    run_records: Sequence[dict],
    condition_assay_stats: Mapping[str, dict],
    part_a_summary: Mapping[str, object] | None,
    stage2_summary: Mapping[str, object] | None,
    evolution_steps: int,
    tank_b_interior_limit: float = 55.8,
) -> dict:
    """Strict Slice 3 acceptance gate across Part A, Part B runs, Tank A/B assays, and Stage-2."""
    by_key = {(str(r["condition"]), int(r["seed"])): r for r in run_records}
    failures: list[dict] = []
    verified_keys: list[tuple[str, int]] = []

    if part_a_summary is None or not bool(part_a_summary.get("passed", False)):
        pa_reasons = (
            ["missing_part_a_summary"]
            if part_a_summary is None
            else [str(x) for x in part_a_summary.get("reasons", ["part_a_failed"])]
        )
        failures.append(
            {"condition": "part_a", "seed": 0, "reasons": pa_reasons or ["part_a_failed"]}
        )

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
            if float(rec.get("cumulative_intake_b", -1.0)) != 0.0:
                run_reasons.append(
                    f"cumulative_intake_b={rec.get('cumulative_intake_b')!r} != 0.0"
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
            if not rec.get("events_summary_valid", False):
                run_reasons.append(
                    str(rec.get("events_summary_error") or "invalid_events_summary")
                )
            if not rec.get("maintenance_accounting_passed", False):
                run_reasons.append(
                    str(
                        rec.get("maintenance_accounting_error")
                        or "maintenance_accounting_failed"
                    )
                )
            if cname == "olfaction_fixed_interpreter":
                if int(rec.get("interpreter_mutations_total", 0)) != 0:
                    run_reasons.append(
                        f"fixed_interpreter mutations={rec.get('interpreter_mutations_total')}"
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
        if not math.isfinite(tb_max_coord) or tb_max_coord >= float(
            tank_b_interior_limit
        ):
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

    if stage2_summary is not None:
        s2_to = int(stage2_summary.get("timeout_failures", 0))
        s2_fail = int(stage2_summary.get("assay_failed_count", 0))
        if s2_to > 0 or s2_fail > 0:
            failures.append(
                {
                    "condition": "stage2_ablation",
                    "seed": None,
                    "reasons": [
                        f"stage2 failures (timeout_failures={s2_to}, assay_failed_count={s2_fail})"
                    ],
                }
            )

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
    part_a_summary: Mapping[str, object] | None,
    run_records: Sequence[dict],
    acceptance: Mapping[str, object],
    cfg: ChemicalPlumeEvolutionConfig,
    assay_workers: int,
    pilot_analysis_total_seconds: float,
    pilot_stage2_seconds: float,
    max_single_assay_arm_seconds: float,
    measured_stage2_arms: int,
    mean_stage2_arm_seconds: float | None,
    max_single_stage2_arm_seconds: float,
    stage2_timeout_failures: int,
) -> dict:
    """Evaluate all Stage-0 Pilot Gate criteria using the exact approved extrapolation formulas."""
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
                    reasons.append(f"{aname}: {err_k}={ev!r} > {_PILOT_CONSERVATION_TOL}")

    if not acceptance.get("passed", False):
        reasons.append("suite acceptance gate failed")
    if len(run_records) != len(PILOT_CONDITION_NAMES):
        reasons.append(
            f"expected {len(PILOT_CONDITION_NAMES)} pilot Part B runs, got {len(run_records)}"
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
    max_stage2_arms = (
        12 * int(cfg.stage2_max_lineages_per_run) * len(cfg.stage2_perturbations) * 2
    )
    eff_mean_s2 = 0.0 if mean_stage2_arm_seconds is None else float(mean_stage2_arm_seconds)
    extrap_analysis_min = (
        (pilot_non_stage2_s / 2.0) * 18.0
        + eff_mean_s2 * float(max_stage2_arms) / float(max(1, int(assay_workers)))
    ) / 60.0
    extrap_total_min = (
        part_a_s / 60.0
        + (((sum_main + sum_replay) / 2.0) * 18.0) / 60.0
        + extrap_analysis_min
    )
    if extrap_analysis_min > 20.0:
        reasons.append(
            f"extrapolated_18_run_analysis_minutes={extrap_analysis_min:.2f} > 20.0"
        )
    if extrap_total_min > 120.0:
        reasons.append(
            f"extrapolated_18_run_total_minutes={extrap_total_min:.2f} > 120.0"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "per_run": per_run_timing,
        "part_a_elapsed_seconds": float(part_a_s),
        "pilot_analysis_total_seconds": float(pilot_analysis_total_seconds),
        "pilot_stage2_seconds": float(pilot_stage2_seconds),
        "pilot_non_stage2_seconds": float(pilot_non_stage2_s),
        "max_single_assay_arm_seconds": float(max_single_assay_arm_seconds),
        "measured_stage2_arms": int(measured_stage2_arms),
        "mean_stage2_arm_seconds": mean_stage2_arm_seconds,
        "max_single_stage2_arm_seconds": float(max_single_stage2_arm_seconds),
        "max_stage2_arms_full_suite": int(max_stage2_arms),
        "extrapolated_18_run_analysis_minutes": float(extrap_analysis_min),
        "extrapolated_18_run_total_minutes": float(extrap_total_min),
    }


# ---------------------------------------------------------------------------
# Plotting & README
# ---------------------------------------------------------------------------


def _plot_comparison_figure(
    *,
    out_path: Path,
    cfg: ChemicalPlumeEvolutionConfig,
    n_actual_seeds: int,
    conditions_meta: Sequence[dict],
    condition_summaries: Mapping[str, dict],
    series_by_condition: Mapping[str, list[dict[str, list[float]]]],
    stage2_summary: Mapping[str, object],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=150)
    fig.suptitle(
        f"Strategy D Ecology Track Slice 3: Chemical Plume Olfaction "
        f"({cfg.evolution_steps} intervals, dt={cfg.dt}, n_seeds={int(n_actual_seeds)})",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Active cells & total byproduct plume over time (median / IQR)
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
    if not has_ts:
        ax1.text(
            0.5, 0.5, "No verified runs", ha="center", va="center", transform=ax1.transAxes
        )
    ax1.set_title("1. Population Over Time (Median / IQR Across Seeds)")
    ax1.set_xlabel("Control interval")
    ax1.set_ylabel("Active cells")
    ax1.grid(alpha=0.25)
    if has_ts:
        ax1.legend(fontsize=7.5, loc="best")

    cnames = [cm["name"] for cm in conditions_meta]
    short_labels = [cm["label"].replace(" ", "\n") for cm in conditions_meta]
    x_pos = np.arange(len(cnames), dtype=float)

    # Panel 2: Primary ecology metrics (intake, births, birth_overlap rej. rate, spatial NN dist)
    ax2 = axes[0, 1]
    w2 = 0.28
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
    ax2.set_xticklabels(short_labels, fontsize=7.5)
    ax2.set_title("2. Ecological Intake, Births & Crowding Rejection (Median)")
    ax2.set_ylabel("Intake / Births")
    ax2_r.set_ylabel("birth_overlap rejection (%)")
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="upper right")

    # Panel 3: Evolved {22..24} operable reachability + Tank B differentiated body-plan fraction
    ax3 = axes[1, 0]
    w3 = 0.24
    bp_dir = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("frac_direct_byproduct_sensing_full", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    bp_med = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("frac_mediated_byproduct_sensing_full", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    tb_diff = [
        (
            condition_summaries.get(c, {})
            .get("per_seed_medians", {})
            .get("tank_b_frac_differentiated", {})
            .get("median")
            or 0.0
        )
        for c in cnames
    ]
    ax3.bar(x_pos - w3, bp_dir, w3, color="#1f77b4", label="Direct {22..24} reach")
    ax3.bar(x_pos, bp_med, w3, color="#17becf", label="State-med. {22..24} reach")
    ax3.bar(x_pos + w3, tb_diff, w3, color="#2ca02c", label="Tank B diff. frac")
    ax3.set_ylim(0.0, 1.12)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_labels, fontsize=7.5)
    ax3.set_title("3. Operable Olfaction Wiring & Tank B Body-Plan Differentiation")
    ax3.set_ylabel("Fraction (per-seed median)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=7.5, loc="upper right")

    # Panel 4: Stage-2 Causal Olfaction Ablation Breakdown (coevolution vs fixed_interpreter only)
    ax4 = axes[1, 1]
    by_cond = stage2_summary.get("by_condition", {})
    s2_conds = [
        c
        for c in ("olfaction_coevolution", "olfaction_fixed_interpreter")
        if c in by_cond
    ]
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
        ax4.set_xticklabels([c.replace("_", "\n") for c in s2_conds], fontsize=8.0)
        ax4.set_ylabel("Count (reps / runs w/o edges)")
        ax4.legend(fontsize=6.8, loc="upper right")
    else:
        ax4.text(
            0.5,
            0.5,
            "No Stage-2 conditions",
            ha="center",
            va="center",
            transform=ax4.transAxes,
        )
    ax4.set_title("4. Stage-2 Multi-Perturbation Causal Ablation (Excl. Ablated Control)")
    ax4.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_readme(
    *,
    out_path: Path,
    cfg: ChemicalPlumeEvolutionConfig,
    actual_seeds: Sequence[int],
    summary: Mapping[str, object],
    conditions_meta: Sequence[dict],
) -> None:
    acc = summary["acceptance"]
    pa = summary.get("part_a")
    s2 = summary.get("stage2_summary", {})
    lines = [
        "# Strategy D Ecology Track — Slice 3 (Option 3B-i): Passive Excretion Plume Olfaction",
        "",
        "## Experiment Contract & Causal Honesty Notes",
        "",
        f"- **Budget:** Part A `{cfg.part_a_steps}` intervals (3 runs) + Part B `{cfg.evolution_steps}` intervals x `{len(actual_seeds)}` seeds (`{list(actual_seeds)}`) x `{len(conditions_meta)}` conditions, `dt={cfg.dt}`, `max_cells={cfg.max_cells}`, `timeout_seconds={cfg.timeout_seconds}`.",
        f"- **Chemical plume (`ByproductConfig`):** `capacity={cfg.byproduct_capacity}`, `initial_fill={cfg.byproduct_initial_fill}`, `excretion_fraction={cfg.byproduct_excretion_fraction}`, `diffusion_rate={cfg.byproduct_diffusion_rate}`, `decay_rate={cfg.byproduct_decay_rate}` (zero harvest toxicity penalty; Type 0 only, `intake_b == 0.0`).",
        "- **Boundary contract:** Resource A (`{18..20}`) keeps default `boundary='zero'` (matching off-grid harvest=0); Byproduct B (`{22..24}`) uses `boundary='reflect'` (matching `_diffuse_pool` zero-flux Neumann boundary so uniform plumes have zero edge gradient).",
        f"- **Stage-2 perturbations (deterministic initial-condition robustness perturbations, NOT independent random seeds):** `{list(cfg.stage2_perturbations)}`, `stage2_steps={cfg.stage2_steps}`, thresholds `delta >= {cfg.stage2_abs_threshold}` and `rel >= {cfg.stage2_rel_threshold}` across `>= 2` distinct-trajectory perturbations.",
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
                f"- **Part A / Analysis / Stage-2 elapsed:** `{pg['part_a_elapsed_seconds']:.2f}s` / `{pg['pilot_analysis_total_seconds']:.2f}s` / `{pg['pilot_stage2_seconds']:.2f}s`",
                f"- **Max assay arm / Max Stage-2 arm / Measured Stage-2 arms:** `{pg['max_single_assay_arm_seconds']:.2f}s` (<= 15.0) / `{pg['max_single_stage2_arm_seconds']:.2f}s` (<= 60.0) / `{pg['measured_stage2_arms']}`",
                f"- **Extrapolated 18-run analysis / total wall time:** `{pg['extrapolated_18_run_analysis_minutes']:.2f} min` (<= 20.0) / `{pg['extrapolated_18_run_total_minutes']:.2f} min` (<= 120.0)",
            ]
        )

    lines.extend(
        [
            "",
            "## Part B Primary Ecological & Wiring Summary (Per-Seed Medians & IQRs)",
            "",
            "| Condition | Verified (Surv.) | Cum. Intake | Agent Births | birth_overlap Rej. | Agent NN Dist | Occupied Tiles | Direct {22..24} Reach | Med. {22..24} Reach | Tank B Diff. Frac |",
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
            f"| {_fmt_med_iqr(ps['final_mean_agent_nn_dist'], 3)} "
            f"| {_fmt_med_iqr(ps['final_occupied_tiles'], 1)} "
            f"| {_fmt_med_iqr(ps['frac_direct_byproduct_sensing_full'], 3)} "
            f"| {_fmt_med_iqr(ps['frac_mediated_byproduct_sensing_full'], 3)} "
            f"| {_fmt_med_iqr(ps['tank_b_frac_differentiated'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Stage-2 Multi-Perturbation Causal Olfaction Ablation (`coevolution` vs `fixed_interpreter`)",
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

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Suite analysis and execution
# ---------------------------------------------------------------------------


def analyze_chemical_plume_suite(
    *,
    suite_dir: Path,
    analysis_out_dir: Path | None = None,
    assay_workers: int = 1,
    assay_tank_b_grid_size_override: int | None = None,
) -> dict:
    """Strictly validate Part A & Part B runs and compute Tank A/B assays, Stage-2 ablations, and plots."""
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
    cfg = ChemicalPlumeEvolutionConfig.from_dict(manifest["config"])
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

    part_a_summary_path = s_dir / "part_a" / "part_a_summary.json"
    part_a_summary: dict | None = None
    if part_a_summary_path.is_file():
        part_a_summary = json.loads(part_a_summary_path.read_text(encoding="utf-8"))

    loaded_records: list[dict] = []
    final_genomes_by_key: dict[tuple[str, int], list[dict]] = {}
    final_snapshots_by_key: dict[tuple[str, int], dict] = {}
    series_by_key: dict[tuple[str, int], dict[str, list[float]]] = {}
    maint_audits_by_key: dict[tuple[str, int], dict] = {}
    overlap_stats_by_key: dict[tuple[str, int], dict] = {}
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

        ev_ok, ev_err, ev_overlap = _read_birth_overlap_stats(
            run_dir / "events_summary.json"
        )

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

        if fg_ok and snap_ok and ev_ok and snap_doc is not None:
            series = _read_metrics_csv(metrics_path)
            maint_audit = verify_maintenance_accounting(
                series=series,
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
            series_by_key[(cname, seed)] = series
            maint_audits_by_key[(cname, seed)] = maint_audit
            overlap_stats_by_key[(cname, seed)] = ev_overlap
        else:
            rec["maintenance_accounting_passed"] = False
            rec["maintenance_accounting_error"] = (
                fg_err or snap_err or ev_err or "missing_artifacts"
            )

        loaded_records.append(rec)

    pre_acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats={},
        part_a_summary={"passed": True, "reasons": []},
        stage2_summary=None,
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )
    verified_key_set = {(c, int(s)) for c, s in pre_acceptance["verified_keys"]}

    # Condition-matched Tank A & Tank B caches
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
        ov_stats = overlap_stats_by_key[(cname, seed)]
        spread = _compute_spatial_spread_from_snapshot(snap_doc)
        series_by_condition[cname].append(series)

        insitu_bp_counts, insitu_plan_by_agent = classify_insitu_agents_from_snapshot(
            snap_doc
        )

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
        interp_dist_from_default: list[int] = []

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
            interp_dist_from_default.append(
                interpreter_hamming_distance(interp, _DEFAULT_INTERP_15)
            )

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
                zero_byproduct_inputs=zbp,
                tank_b_cost=tb_cost,
                genome_hash=g_item["genome_hash"],
                tank_a_cache=tank_a_cache,
                tank_b_cache=tank_b_cache,
                strict_cache_only=(workers_int > 1),
                arm_timings_out=arm_timings,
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
            pair_assay_entries.append(
                {
                    "genome_hash": g_item["genome_hash"],
                    "interpreter_hash": g_item["interpreter_hash"],
                    "weight_total": int(g_item["weight_total"]),
                    "is_default_interpreter": bool(assay["is_default_interpreter"]),
                    "zero_byproduct_inputs": zbp,
                    "audit_full": audit_full,
                    "audit_tank_b_observed": audit_tb_obs,
                    "tank_a": assay["tank_a"],
                    "tank_b": assay["tank_b"],
                }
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

        tb_alive = [
            pe
            for pe in pair_assay_entries
            if pe["tank_b"]["status"] in ("ok", "unsettled_development")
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

        run_assay_doc = {
            "condition": cname,
            "seed": seed,
            "zero_byproduct_inputs": zbp,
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
            "agent_birth_reserved": int(ov_stats["agent_birth_reserved"]),
            "birth_overlap_rejections": int(ov_stats["birth_overlap_rejections"]),
            "birth_overlap_rejection_rate": ov_stats["birth_overlap_rejection_rate"],
            "buds": int(rec["buds"]),
            "cell_deaths": int(rec["cell_deaths"]),
            "max_generation": int(rec["max_generation"]),
            "max_cells_observed": int(rec["max_cells_observed"]),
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
            "final_byproduct_edge_agents": int(
                rec.get("final_byproduct_edge_agents", 0)
            ),
            "final_mean_byproduct_edges": float(
                rec.get("final_mean_byproduct_edges", 0.0)
            ),
            "total_byproduct_edge_births": int(
                rec.get("total_byproduct_edge_births", 0)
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
            "frac_direct_env_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_env_sensing_reach"
            ),
            "frac_mediated_env_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_env_sensing_reach"
            ),
            "frac_direct_byproduct_sensing_full": _weighted_audit_frac(
                "audit_full", "direct_byproduct_sensing_reach"
            ),
            "frac_mediated_byproduct_sensing_full": _weighted_audit_frac(
                "audit_full", "state_mediated_byproduct_sensing_reach"
            ),
            "frac_direct_byproduct_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "direct_byproduct_sensing_reach"
            ),
            "frac_mediated_byproduct_sensing_tb_obs": _weighted_audit_frac(
                "audit_tank_b_observed", "state_mediated_byproduct_sensing_reach"
            ),
            "frac_operable_bend_dynamic_full": _weighted_audit_frac(
                "audit_full", "operable_bend_dynamic"
            ),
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
    # Stage-2 Multi-Perturbation Causal Olfaction Ablation
    # -----------------------------------------------------------------------
    stage2_start = time.monotonic()
    stage2_root = target_dir / "stage2_ablations"
    stage2_eligible_conditions = (
        "olfaction_coevolution",
        "olfaction_fixed_interpreter",
    )
    stage2_items: list[dict] = []
    stage2_rep_plan: list[dict] = []
    runs_without_active_edges: list[tuple[str, int]] = []

    for cname, seed in expected_pairs:
        if cname not in stage2_eligible_conditions:
            continue
        if (cname, seed) not in verified_key_set:
            continue
        rec = records_by_key[(cname, seed)]
        if bool(rec.get("extinct", True)) or int(rec.get("final_active_agents", 0)) <= 0:
            continue
        reps = select_stage2_representatives(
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

    # Stage-0 Pilot timing-only fallback when seed 0 has 0 active-olfaction evolved reps.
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

    stage2_by_condition: dict[str, dict] = {
        cname: {
            "classification_counts": {k: 0 for k in STAGE2_CLASSIFICATIONS},
            "evaluated_representatives": 0,
            "runs_without_active_edges": [],
            "representatives": [],
        }
        for cname in stage2_eligible_conditions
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

        # Deterministic summary entry (no wall-clock times or absolute paths).
        rep_summary_entry = {
            **rep_meta,
            **classified,
        }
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
            "(name, resource_initial_fill, initial_energy), NOT independent random seeds."
        ),
        "excluded_conditions": ["olfaction_ablated_control"],
        "timing_only_used": timing_only_rep_id is not None,
        "timeout_failures": int(s2_timeout_total),
        "assay_failed_count": int(s2_assay_failed_total),
        "by_condition": stage2_by_condition,
    }

    acceptance = evaluate_suite_acceptance(
        expected_pairs=expected_pairs,
        run_records=loaded_records,
        condition_assay_stats=condition_assay_stats,
        part_a_summary=part_a_summary,
        stage2_summary=stage2_summary,
        evolution_steps=cfg.evolution_steps,
        tank_b_interior_limit=cfg.tank_b_interior_limit(),
    )

    metric_keys_for_medians = (
        "agent_births",
        "agent_birth_reserved",
        "birth_overlap_rejections",
        "birth_overlap_rejection_rate",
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
        "final_byproduct_edge_agents",
        "final_mean_byproduct_edges",
        "total_byproduct_edge_births",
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
        "frac_direct_env_sensing_full",
        "frac_mediated_env_sensing_full",
        "frac_direct_byproduct_sensing_full",
        "frac_mediated_byproduct_sensing_full",
        "frac_direct_byproduct_sensing_tb_obs",
        "frac_mediated_byproduct_sensing_tb_obs",
        "frac_operable_bend_dynamic_full",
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

    analysis_elapsed = float(time.monotonic() - analysis_start)
    pilot_gate: dict | None = None
    if manifest.get("mode") == "pilot":
        pilot_gate = evaluate_pilot_gate(
            part_a_summary=part_a_summary,
            run_records=loaded_records,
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
    _plot_comparison_figure(
        out_path=target_dir / "chemical_plume_comparison.png",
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


def run_chemical_plume_suite(
    *,
    cfg: ChemicalPlumeEvolutionConfig,
    out_dir: Path,
    pilot: bool = False,
    assay_workers: int = 1,
) -> dict:
    """Run Slice 3 Part A + Part B (18-run suite or 2-condition seed-0 Stage-0 pilot) + analysis."""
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
        else CHEMICAL_PLUME_CONDITIONS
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

    # Part A: hand-built mechanism proof
    run_part_a_mechanism_proof(
        cfg=cfg,
        out_dir=out_path / "part_a",
        conservation_tol=_PILOT_CONSERVATION_TOL if pilot else _CONSERVATION_TOL,
    )

    # Part B: autonomous evolution runs
    founder = minimal_hinged_bending_founder_25in()
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    total_runs = len(expected_runs)
    run_idx = 0

    for cond in active_conditions:
        interp_prob = (
            cfg.interpreter_slot_mutation_prob if cond.interpreter_mutation else 0.0
        )
        for seed in active_seeds:
            run_idx += 1
            run_dir = out_path / "runs" / cond.name / f"seed_{seed}"
            print(
                f"[{run_idx}/{total_runs}] Starting {cond.name} seed={seed} "
                f"(steps={cfg.evolution_steps}, zero_bp={cond.zero_byproduct_inputs}, "
                f"interp_mut={interp_prob})...",
                flush=True,
            )
            try:
                rec = run_single_ecology(
                    condition=cond.name,
                    seed=int(seed),
                    genome=founder.copy(),
                    founder_kind="minimal_hinged_bending_founder_25in",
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
                    interpreter_slot_mutation_prob=interp_prob,
                    save_final_genomes=True,
                    purpose=(
                        "Strategy D Ecology Track Slice 3 (Option 3B-i): passive metabolic "
                        "excretion plume chemical field olfaction"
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
                f"cells={rec.get('final_cells')} births={rec.get('agent_births')} "
                f"bp_edge_agents={rec.get('final_byproduct_edge_agents')}",
                flush=True,
            )

    print("Running post-hoc audits, condition-matched Tank A/B assays, Stage-2 ablations, and plotting...", flush=True)
    summary = analyze_chemical_plume_suite(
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
            f"extrap_18_analysis={pg['extrapolated_18_run_analysis_minutes']:.2f}min "
            f"extrap_18_total={pg['extrapolated_18_run_total_minutes']:.2f}min",
            flush=True,
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strategy D Ecology Track Slice 3 (Option 3B-i): passive metabolic "
            "excretion plume chemical field olfaction."
        )
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "Run Stage-0 pilot (Part A + seed-0 olfaction_coevolution & "
            "olfaction_ablated_control + Tank A/B & Stage-2) and evaluate pilot gate."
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
    parser.add_argument("--evolution-steps", type=int, default=2000)
    parser.add_argument("--part-a-steps", type=int, default=500)
    parser.add_argument("--stage2-steps", type=int, default=500)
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
        summary = analyze_chemical_plume_suite(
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
                f"extrap_18_analysis={pg['extrapolated_18_run_analysis_minutes']:.2f}min "
                f"extrap_18_total={pg['extrapolated_18_run_total_minutes']:.2f}min",
                flush=True,
            )
        return 0 if summary["acceptance"]["passed"] else 1

    assay_min_post = (
        args.assay_min_post_dev_steps
        if args.assay_min_post_dev_steps is not None
        else min(50, max(1, args.assay_steps // 2))
    )
    cfg = ChemicalPlumeEvolutionConfig(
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
    summary = run_chemical_plume_suite(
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
