"""Long-horizon autonomous sensing evolution & post-hoc causal ablation audit (Diagnostic 14).

Separates:
- Stage 1 (3-arm 600-interval autonomous evolution on a 9x9 intermediate gradient):
    1) long_unconnected: 22-in unconnected founder (must discover wiring via add_connection)
    2) long_zero_wired: 22-in founder with 4 zero-weight gradient edges (identical initial
       behavior; removes the 1/232 structural search barrier)
    3) long_blind: 18-in blind control
- Stage 2 (automated post-hoc causal ablation audit, unmutated 300-step redevelopment):
    Reads final_genomes.json from each completed surviving Stage 1 run, deterministically
    selects <= 2 representatives (dominant + optional top_sensing), and assays
    evolved_on vs evolved_ablated (world-level zero_environment_inputs=True) vs
    initial_founder on both trained and harsh (poor=0.0) arenas to separate
    adaptive_sensing, neutral_hitchhiking, deleterious_sensing, no_active_sensing_edges,
    and blind evolutionary adaptation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.environment_sensing import (
    make_half_plane_regen_maps,
    minimal_multicellular_sensing_founder_genome,
)
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    StructuralMutationConfig,
)
from simulation.shared_lifecycle import (
    SENSING_INPUT_IDS,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


def zero_wired_sensing_founder_genome() -> CPPNGenome:
    """22->11 founder built from minimal_multicellular_sensing_founder_genome with 4 zero-weight gradient edges.

    Adds (19->27 [grad_x->bud_dx], 20->28 [grad_y->bud_dy], 19->31 [grad_x->reproduce_dx],
    20->32 [grad_y->reproduce_dy]) with weight=0.0 so unmutated behavior is bit-identical
    to the unconnected 18/22 founders while parameter mutation can tune gradient weights
    without crossing the 1/232 structural add_connection barrier.
    """
    base = minimal_multicellular_sensing_founder_genome()
    # Derive output targets from base.output_ids: [5]=bud_dx(27), [6]=bud_dy(28), [9]=repro_dx(31), [10]=repro_dy(32).
    bud_dx, bud_dy = base.output_ids[5], base.output_ids[6]
    repro_dx, repro_dy = base.output_ids[9], base.output_ids[10]
    grad_x, grad_y = SENSING_INPUT_IDS[1], SENSING_INPUT_IDS[2]
    extra = (
        ConnectionGene(grad_x, bud_dx, 0.0),
        ConnectionGene(grad_y, bud_dy, 0.0),
        ConnectionGene(grad_x, repro_dx, 0.0),
        ConnectionGene(grad_y, repro_dy, 0.0),
    )
    return CPPNGenome(
        base.input_size,
        base.output_size,
        base.nodes,
        (*base.connections, *extra),
        base.output_ids,
    )


def active_sensing_edges(genome: CPPNGenome) -> list[tuple[int, int, float]]:
    """Return non-zero-weight connections sourced from environment sensing inputs 18..21."""
    if genome.input_size < 22:
        return []
    return [
        (int(c.source), int(c.target), float(c.weight))
        for c in genome.connections
        if c.source in SENSING_INPUT_IDS and float(c.weight) != 0.0
    ]


def select_representative_evolved_genomes(
    final_genomes: list[dict], *, environment_sensing: bool
) -> dict[str, dict | None]:
    """Deterministically select dominant (and optional top_sensing) surviving genotype.

    Grouping key: genome_hash. Ranking: count desc -> max_generation desc ->
    total_cells desc -> min_agent_order asc. Strictly caps output at <= 2 representatives.
    """
    if not final_genomes:
        return {"dominant": None, "top_sensing": None}

    grouped: dict[str, list[dict]] = {}
    for entry in final_genomes:
        grouped.setdefault(str(entry["genome_hash"]), []).append(entry)

    candidates: list[dict] = []
    for ghash, entries in grouped.items():
        entries_sorted = sorted(entries, key=lambda e: int(e["agent_order"]))
        rep = entries_sorted[0]
        genome_obj = CPPNGenome.from_dict(rep["genome"])
        act_edges = active_sensing_edges(genome_obj) if environment_sensing else []
        candidates.append(
            {
                "genome_hash": ghash,
                "count": len(entries),
                "fraction": float(len(entries) / len(final_genomes)),
                "max_generation": max(int(e["generation"]) for e in entries),
                "total_cells": sum(int(e["cell_count"]) for e in entries),
                "min_agent_order": int(rep["agent_order"]),
                "representative_agent_id": str(rep["id"]),
                "active_sensing_edges": act_edges,
                "genome": rep["genome"],
            }
        )

    candidates.sort(
        key=lambda c: (
            -c["count"],
            -c["max_generation"],
            -c["total_cells"],
            c["min_agent_order"],
        )
    )
    dominant = candidates[0]
    top_sensing: dict | None = None
    if environment_sensing and not dominant["active_sensing_edges"]:
        for cand in candidates[1:]:
            if cand["active_sensing_edges"]:
                top_sensing = cand
                break
    return {"dominant": dominant, "top_sensing": top_sensing}


def classify_ablation_outcome(
    genome: CPPNGenome,
    on_rec: dict,
    ablated_rec: dict,
    *,
    rel_threshold: float = 0.10,
    abs_threshold: float = 50.0,
) -> str:
    """Classify post-hoc causal ablation result into 5 explicit outcomes."""
    if on_rec.get("status") != "completed" or ablated_rec.get("status") != "completed":
        return "assay_failed"
    if not active_sensing_edges(genome):
        return "no_active_sensing_edges"

    on_ext = bool(on_rec["extinct"])
    off_ext = bool(ablated_rec["extinct"])
    if (not on_ext) and off_ext:
        return "adaptive_sensing"
    if on_ext and (not off_ext):
        return "deleterious_sensing"

    on_in = float(on_rec["cumulative_intake"])
    off_in = float(ablated_rec["cumulative_intake"])
    if on_in >= off_in * (1.0 + rel_threshold) and (on_in - off_in) > abs_threshold:
        return "adaptive_sensing"
    if off_in >= on_in * (1.0 + rel_threshold) and (off_in - on_in) > abs_threshold:
        return "deleterious_sensing"
    return "neutral_hitchhiking"


@dataclass(frozen=True)
class EvolvedSensingAuditConfig:
    """Fixed budgets, arenas, and explicit classification thresholds for Diagnostic 14."""

    evolution_steps: int = 600
    assay_steps: int = 300
    timeout_seconds: float = 180.0  # per _execute_world call (~4x measured 44s max probe)
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 6.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 2.0
    rich_regen: float = 1.1
    poor_regen: float = 0.15
    switch_interval: int = 50
    harsh_rich_regen: float = 0.9
    harsh_poor_regen: float = 0.0
    harsh_switch_interval: int = 40
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    diffusion_rate: float = 0.10
    bond_energy_transfer_rate: float = 0.2
    maintenance_cost: float = 0.4
    max_age: int = 40
    corpse_return_fraction: float = 0.8
    ablation_rel_threshold: float = 0.10
    ablation_abs_threshold: float = 50.0
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.10, 0.25, 6, 20, 1.0)
    )
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
    )

    def __post_init__(self) -> None:
        for name in ("evolution_steps", "assay_steps"):
            val = getattr(self, name)
            if (
                not isinstance(val, Integral)
                or isinstance(val, bool)
                or not 1 <= val <= 1000
            ):
                raise ValueError(f"{name} must be an integer in [1, 1000]")
        for name in ("switch_interval", "harsh_switch_interval"):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("timeout_seconds", "ablation_rel_threshold", "ablation_abs_threshold"):
            val = getattr(self, name)
            if (
                not isinstance(val, Real)
                or isinstance(val, bool)
                or not math.isfinite(val)
                or val < 0.0
                or (name == "timeout_seconds" and val <= 0.0)
            ):
                raise ValueError(f"{name} must be finite and valid")
        if (
            not isinstance(self.seeds, tuple)
            or not self.seeds
            or any(
                not isinstance(s, Integral) or isinstance(s, bool) or s < 0
                for s in self.seeds
            )
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError(
                "seeds must be a non-empty tuple of unique nonnegative ints"
            )

    def make_trained_resource_config(self) -> ResourceGridConfig:
        p0, p1 = make_half_plane_regen_maps(
            self.resource_width,
            self.resource_height,
            rich=self.rich_regen,
            poor=self.poor_regen,
        )
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=0.5 * (self.rich_regen + self.poor_regen),
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            regen_maps=(p0, p1),
            regen_switch_interval=self.switch_interval,
            diffusion_rate=self.diffusion_rate,
        )

    def make_harsh_resource_config(self) -> ResourceGridConfig:
        p0, p1 = make_half_plane_regen_maps(
            self.resource_width,
            self.resource_height,
            rich=self.harsh_rich_regen,
            poor=self.harsh_poor_regen,
        )
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=0.5 * (self.harsh_rich_regen + self.harsh_poor_regen),
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            regen_maps=(p0, p1),
            regen_switch_interval=self.harsh_switch_interval,
            diffusion_rate=self.diffusion_rate,
        )

    def make_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.maintenance_cost,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "environment_sensing.py",
        Path("experiments") / "shared_lifecycle" / "evolved_sensing_audit.py",
    )
    return {
        str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in paths
    }


def _aggregate_stage1(records: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)
    aggregates: dict[str, dict] = {}
    for cond, runs in grouped.items():
        n = len(runs)
        completed = [r for r in runs if r["status"] == "completed"]
        n_comp = len(completed)
        survived = [r for r in completed if not r["extinct"]]
        n_surv = len(survived)
        aggregates[cond] = {
            "total_runs": n,
            "completed_runs": n_comp,
            "failed_runs": n - n_comp,
            "survived_runs": n_surv,
            "extinct_runs": n_comp - n_surv,
            "extinction_intervals": [
                r["extinction_interval"] for r in completed if r["extinct"]
            ],
            "mean_final_agents": (
                float(sum(r["final_active_agents"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_cells": (
                float(sum(r["final_cells"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_cumulative_intake": (
                float(sum(r["cumulative_intake"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_agent_births": (
                float(sum(r["agent_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_max_generation": (
                float(sum(r["max_generation"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "max_generation_any_seed": max(
                (int(r["max_generation"]) for r in completed), default=0
            ),
            "mean_final_sensing_edge_agents": (
                float(sum(r["final_sensing_edge_agents"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_total_sensing_edge_births": (
                float(sum(r["total_sensing_edge_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_elapsed_seconds": (
                float(sum(r["elapsed_seconds"] for r in runs) / n) if n else 0.0
            ),
        }
    return aggregates


def _plot_arena_evolution(
    out_dir: Path, stage1_records: list[dict], *, cfg: EvolvedSensingAuditConfig
) -> Path:
    styles = {
        "long_zero_wired": ("22-in zero-wired (param+struct)", "#2ca02c", "-"),
        "long_unconnected": ("22-in unconnected (add_prob=0.25)", "#1f77b4", "-"),
        "long_blind": ("18-in blind control", "#7f7f7f", "--"),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in stage1_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(4, 1, figsize=(11.2, 13.0), sharex=True)
    for cond, (label, color, style) in styles.items():
        runs = grouped.get(cond, [])
        completed = [r for r in runs if r["status"] == "completed"]
        if not completed:
            continue
        s_ag, s_cl, s_in, s_gn = [], [], [], []
        t_ref = None
        for rec in completed:
            npz_path = Path(rec["out_dir"]) / "metrics.npz"
            if not npz_path.is_file():
                continue
            with np.load(npz_path) as data:
                t = data["control_interval"]
                if len(t) == 0:
                    continue
                ag = data["active_agents"]
                cl = data["cells"]
                ink = data["cumulative_intake"]
                gn = data["max_generation"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                s_ag.append(ag)
                s_cl.append(cl)
                s_in.append(ink)
                s_gn.append(gn)
            axes[0].plot(t, ag, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, cl, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, ink, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, gn, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and s_ag:
            surv = sum(1 for r in completed if not r["extinct"])
            failed = len(runs) - len(completed)
            suffix = (
                f"{surv}/{len(completed)} alive"
                if failed == 0
                else f"{surv}/{len(completed)} alive, {failed} failed"
            )
            axes[0].plot(
                t_ref, np.mean(s_ag, axis=0), label=f"{label} ({suffix})",
                color=color, linestyle=style, linewidth=2.0,
            )
            axes[1].plot(t_ref, np.mean(s_cl, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[2].plot(t_ref, np.mean(s_in, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[3].plot(t_ref, np.mean(s_gn, axis=0), color=color, linestyle=style, linewidth=2.0)

    for ax in axes:
        for flip_t in range(cfg.switch_interval, cfg.evolution_steps, cfg.switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.5, alpha=0.3)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        f"Stage 1: {cfg.evolution_steps}-Step Autonomous Evolution "
        f"(rich={cfg.rich_regen}, poor={cfg.poor_regen}, T={cfg.switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Max Generation")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "arena_evolution_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_ablation_audit(
    out_dir: Path,
    stage2_assays: list[dict],
    founder_baselines: dict[str, dict],
    *,
    cfg: EvolvedSensingAuditConfig,
) -> Path:
    short_outcome = {
        "adaptive_sensing": "adapt",
        "deleterious_sensing": "delet",
        "neutral_hitchhiking": "neutral",
        "no_active_sensing_edges": "no_edge",
        "blind_control": "blind",
        "assay_failed": "failed",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 10.2))
    for ax, arena_name, title in (
        (
            axes[0],
            "trained",
            f"Stage 2 Causal Ablation Assay — Trained Arena "
            f"({cfg.rich_regen} / {cfg.poor_regen}, T={cfg.switch_interval})",
        ),
        (
            axes[1],
            "harsh",
            f"Stage 2 Causal Ablation Assay — Harsh Cliff Arena "
            f"({cfg.harsh_rich_regen} / {cfg.harsh_poor_regen}, T={cfg.harsh_switch_interval})",
        ),
    ):
        rows = [a for a in stage2_assays if a["arena"] == arena_name]
        f_base = founder_baselines.get(arena_name, {})
        f_in = float(f_base.get("cumulative_intake", 0.0)) if f_base.get("status") == "completed" else 0.0
        if not rows:
            ax.set_title(f"{title}\n(no surviving Stage 1 genomes to assay)")
            ax.axis("off")
            continue

        x = np.arange(len(rows))
        width = 0.36
        on_vals = [float(r["on_intake"]) for r in rows]
        off_vals = [float(r["ablated_intake"]) for r in rows]
        labels = [
            f"{r['source_condition'].replace('long_', '')}-s{r['source_seed']} ({r['role'][:3]})\n"
            f"[{short_outcome.get(r['outcome'], r['outcome'])}]"
            for r in rows
        ]
        b_on = ax.bar(x - width / 2, on_vals, width, label="evolved ON (env active)", color="#2ca02c", edgecolor="black", linewidth=0.6)
        b_off = ax.bar(x + width / 2, off_vals, width, label="evolved ABLATED (env=0 / blind)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
        ax.axhline(
            f_in, color="crimson", linestyle="--", linewidth=1.2,
            label=f"initial founder baseline (intake={f_in:.0f})",
        )
        top = max(max(on_vals, default=0.0), max(off_vals, default=0.0), f_in)
        if top > 0.0:
            ax.set_ylim(0.0, top * 1.18)
        for bars, ext_key in ((b_on, "on_extinct"), (b_off, "ablated_extinct")):
            for bar, r in zip(bars, rows):
                h = bar.get_height()
                tag = "X" if r[ext_key] else ""
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + (top * 0.02 if top > 0 else 5.0),
                    f"{h:.0f}{tag}",
                    ha="center", va="bottom", fontsize=7.8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0, rotation=22, ha="right")
        ax.set_ylabel(f"{cfg.assay_steps}-Step Cumulative Intake\n(X = extinct)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    plot_path = out_dir / "ablation_causal_audit.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_evolved_snapshots(out_dir: Path, stage1_records: list[dict]) -> Path:
    panels = [
        ("long_zero_wired", "22-in zero-wired"),
        ("long_unconnected", "22-in unconnected"),
        ("long_blind", "18-in blind control"),
    ]
    grouped: dict[str, list[dict]] = {}
    for rec in stage1_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, (cond, title) in zip(axes, panels):
        runs = [r for r in grouped.get(cond, []) if r["status"] == "completed"]
        if not runs:
            ax.set_title(f"{title}\n(no completed run)")
            ax.axis("off")
            continue
        rec = next((r for r in runs if not r["extinct"]), runs[0])
        snap = json.loads(
            (Path(rec["out_dir"]) / "final_snapshot.json").read_text(encoding="utf-8")
        )
        res = snap["resources"]
        amounts = np.asarray(res["amounts"], dtype=float)
        ox, oy = float(res["origin"][0]), float(res["origin"][1])
        x_max = ox + res["width"] * res["cell_size"]
        y_max = oy + res["height"] * res["cell_size"]
        ax.imshow(
            amounts, origin="lower", extent=[ox, x_max, oy, y_max],
            cmap="YlGn", vmin=0.0, vmax=float(res["capacity"]), aspect="equal",
        )
        ax.plot([ox, x_max, x_max, ox, ox], [oy, oy, y_max, y_max, oy],
                color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        gen_by_agent = {e["id"]: e["generation"] for e in snap["agent_lineage"]}
        cells = snap["cells"]
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for u, v in snap["bonds"]:
                p1, p2 = pos_by_id[u], pos_by_id[v]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2)
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            sc = ax.scatter(
                xs, ys, c=gens, cmap="viridis",
                vmin=min(gens), vmax=max(max(gens), min(gens) + 1),
                s=44, edgecolors="black", linewidths=0.6, zorder=3,
            )
            for xp, yp in zip(xs, ys):
                xlim_lo = min(xlim_lo, xp - 0.5)
                xlim_hi = max(xlim_hi, xp + 0.5)
                ylim_lo = min(ylim_lo, yp - 0.5)
                ylim_hi = max(ylim_hi, yp + 0.5)
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Gen")
        else:
            ax.text(
                0.5, 0.5, f"EXTINCT (t={rec['extinction_interval']})",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, fontweight="bold", color="crimson",
            )
        ax.set_title(
            f"{title} (seed={rec['seed']})\n"
            f"agents={rec['final_active_agents']}, cells={rec['final_cells']}, "
            f"gen={rec['max_generation']}, sens_ag={rec['final_sensing_edge_agents']}",
            fontsize=8.5,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle("Stage 1 Representative Final Spatial Snapshots", fontsize=11.5)
    fig.tight_layout()
    plot_path = out_dir / "evolved_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_evolved_sensing_audit_suite(
    out_dir: str | Path,
    *,
    config: EvolvedSensingAuditConfig | None = None,
) -> dict:
    """Execute Stage 1 3-arm long-horizon evolution and Stage 2 causal ablation assays."""
    cfg = EvolvedSensingAuditConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)
    suite_start = time.monotonic()

    trained_res = cfg.make_trained_resource_config()
    harsh_res = cfg.make_harsh_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    unconn_founder = minimal_multicellular_sensing_founder_genome()
    zero_founder = zero_wired_sensing_founder_genome()
    blind_founder = minimal_multicellular_reproducer_genome()

    stage1_purpose = (
        "Long-term branch diagnostic 14 Stage 1: 3-arm long-horizon autonomous sensing "
        "evolution comparison (long_unconnected vs long_zero_wired vs long_blind) to "
        "factorize structural-search sparsity from ecological selection pressure"
    )
    stage2_purpose = (
        "Long-term branch diagnostic 14 Stage 2: post-hoc unmutated causal ablation assay "
        "(evolved_on vs evolved_ablated via zero_environment_inputs=True vs initial_founder) "
        "separating adaptive_sensing, neutral_hitchhiking, deleterious_sensing, and blind adaptation"
    )

    arm_specs = [
        ("long_unconnected", unconn_founder, "minimal_multicellular_sensing_22", True),
        ("long_zero_wired", zero_founder, "zero_wired_sensing_22", True),
        ("long_blind", blind_founder, "minimal_multicellular_reproducer_18", False),
    ]

    stage1_records: list[dict] = []
    for cond, founder, fkind, env_sense in arm_specs:
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=founder,
                founder_kind=fkind,
                resource_config=trained_res,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                structural_mutation_config=cfg.structural_mutation_config,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.evolution_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / "stage1" / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                environment_sensing=env_sense,
                save_final_genomes=True,
                purpose=stage1_purpose,
            )
            stage1_records.append(rec)

    # Stage 2 founder baselines (trained & harsh arenas, unmutated)
    founder_baselines: dict[str, dict] = {}
    stage2_raw_records: list[dict] = []
    for arena_name, arena_res in (("trained", trained_res), ("harsh", harsh_res)):
        f_rec = run_single_ecology(
            condition=f"baseline_founder_{arena_name}",
            seed=0,
            genome=unconn_founder,
            founder_kind="minimal_multicellular_sensing_22",
            resource_config=arena_res,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            structural_mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.assay_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=out_path / "stage2" / f"founder_baseline_{arena_name}",
            verify_replay=True,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            zero_environment_inputs=False,
            purpose=stage2_purpose,
        )
        founder_baselines[arena_name] = f_rec
        stage2_raw_records.append(f_rec)

    # Stage 2 post-hoc causal ablation assays on completed surviving Stage 1 runs
    stage2_assays: list[dict] = []
    for s1 in stage1_records:
        if s1["status"] != "completed" or s1["extinct"]:
            continue
        fg_path = Path(s1["out_dir"]) / "final_genomes.json"
        if not fg_path.is_file():
            continue
        final_genomes = json.loads(fg_path.read_text(encoding="utf-8"))
        env_sense = bool(s1["environment_sensing"])
        selected = select_representative_evolved_genomes(
            final_genomes, environment_sensing=env_sense
        )
        for role in ("dominant", "top_sensing"):
            rep = selected[role]
            if rep is None:
                continue
            genome_obj = CPPNGenome.from_dict(rep["genome"])
            for arena_name, arena_res in (("trained", trained_res), ("harsh", harsh_res)):
                base_slug = f"{s1['condition']}_s{s1['seed']}_{role}_{arena_name}"
                f_base = founder_baselines[arena_name]
                f_ok = f_base["status"] == "completed"
                f_in = float(f_base["cumulative_intake"]) if f_ok else None
                if env_sense:
                    on_rec = run_single_ecology(
                        condition=f"assay_on_{base_slug}",
                        seed=0,
                        genome=genome_obj,
                        founder_kind=f"evolved_{s1['condition']}_{role}",
                        resource_config=arena_res,
                        cost_config=cost_cfg,
                        death_config=death_cfg,
                        separation_config=cfg.separation_config,
                        mutation_config=None,
                        structural_mutation_config=None,
                        initial_energy=cfg.initial_energy,
                        energy_max=cfg.energy_max,
                        max_cells=cfg.max_cells,
                        control_steps=cfg.assay_steps,
                        timeout_seconds=cfg.timeout_seconds,
                        out_dir=out_path / "stage2" / f"{base_slug}_on",
                        verify_replay=True,
                        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                        birth_profile=0,
                        profile_one_reproduce_enabled=True,
                        environment_sensing=True,
                        zero_environment_inputs=False,
                        purpose=stage2_purpose,
                    )
                    off_rec = run_single_ecology(
                        condition=f"assay_ablated_{base_slug}",
                        seed=0,
                        genome=genome_obj,
                        founder_kind=f"evolved_{s1['condition']}_{role}",
                        resource_config=arena_res,
                        cost_config=cost_cfg,
                        death_config=death_cfg,
                        separation_config=cfg.separation_config,
                        mutation_config=None,
                        structural_mutation_config=None,
                        initial_energy=cfg.initial_energy,
                        energy_max=cfg.energy_max,
                        max_cells=cfg.max_cells,
                        control_steps=cfg.assay_steps,
                        timeout_seconds=cfg.timeout_seconds,
                        out_dir=out_path / "stage2" / f"{base_slug}_ablated",
                        verify_replay=True,
                        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                        birth_profile=0,
                        profile_one_reproduce_enabled=True,
                        environment_sensing=True,
                        zero_environment_inputs=True,
                        purpose=stage2_purpose,
                    )
                    stage2_raw_records.extend((on_rec, off_rec))
                    outcome = classify_ablation_outcome(
                        genome_obj,
                        on_rec,
                        off_rec,
                        rel_threshold=cfg.ablation_rel_threshold,
                        abs_threshold=cfg.ablation_abs_threshold,
                    )
                    stage2_assays.append(
                        {
                            "source_condition": s1["condition"],
                            "source_seed": int(s1["seed"]),
                            "role": role,
                            "arena": arena_name,
                            "genome_hash": rep["genome_hash"],
                            "survivor_count": int(rep["count"]),
                            "survivor_fraction": float(rep["fraction"]),
                            "source_max_generation": int(rep["max_generation"]),
                            "active_sensing_edges": rep["active_sensing_edges"],
                            "outcome": outcome,
                            "on_status": on_rec["status"],
                            "ablated_status": off_rec["status"],
                            "on_extinct": bool(on_rec["extinct"]),
                            "on_extinction_interval": on_rec["extinction_interval"],
                            "ablated_extinct": bool(off_rec["extinct"]),
                            "ablated_extinction_interval": off_rec["extinction_interval"],
                            "on_intake": float(on_rec["cumulative_intake"]),
                            "ablated_intake": float(off_rec["cumulative_intake"]),
                            "intake_diff_on_minus_ablated": float(
                                on_rec["cumulative_intake"] - off_rec["cumulative_intake"]
                            ),
                            "on_max_generation": int(on_rec["max_generation"]),
                            "ablated_max_generation": int(off_rec["max_generation"]),
                            "founder_intake": f_in,
                            "founder_extinct": bool(f_base["extinct"]),
                            "blind_adaptation_gain": (
                                float(off_rec["cumulative_intake"] - f_in)
                                if f_in is not None and off_rec["status"] == "completed"
                                else None
                            ),
                        }
                    )
                else:
                    blind_rec = run_single_ecology(
                        condition=f"assay_blind_{base_slug}",
                        seed=0,
                        genome=genome_obj,
                        founder_kind=f"evolved_{s1['condition']}_{role}",
                        resource_config=arena_res,
                        cost_config=cost_cfg,
                        death_config=death_cfg,
                        separation_config=cfg.separation_config,
                        mutation_config=None,
                        structural_mutation_config=None,
                        initial_energy=cfg.initial_energy,
                        energy_max=cfg.energy_max,
                        max_cells=cfg.max_cells,
                        control_steps=cfg.assay_steps,
                        timeout_seconds=cfg.timeout_seconds,
                        out_dir=out_path / "stage2" / f"{base_slug}_blind",
                        verify_replay=True,
                        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                        birth_profile=0,
                        profile_one_reproduce_enabled=True,
                        environment_sensing=False,
                        zero_environment_inputs=False,
                        purpose=stage2_purpose,
                    )
                    stage2_raw_records.append(blind_rec)
                    stage2_assays.append(
                        {
                            "source_condition": s1["condition"],
                            "source_seed": int(s1["seed"]),
                            "role": role,
                            "arena": arena_name,
                            "genome_hash": rep["genome_hash"],
                            "survivor_count": int(rep["count"]),
                            "survivor_fraction": float(rep["fraction"]),
                            "source_max_generation": int(rep["max_generation"]),
                            "active_sensing_edges": [],
                            "outcome": (
                                "assay_failed"
                                if blind_rec["status"] != "completed"
                                else "blind_control"
                            ),
                            "on_status": blind_rec["status"],
                            "ablated_status": blind_rec["status"],
                            "on_extinct": bool(blind_rec["extinct"]),
                            "on_extinction_interval": blind_rec["extinction_interval"],
                            "ablated_extinct": bool(blind_rec["extinct"]),
                            "ablated_extinction_interval": blind_rec["extinction_interval"],
                            "on_intake": float(blind_rec["cumulative_intake"]),
                            "ablated_intake": float(blind_rec["cumulative_intake"]),
                            "intake_diff_on_minus_ablated": 0.0,
                            "on_max_generation": int(blind_rec["max_generation"]),
                            "ablated_max_generation": int(blind_rec["max_generation"]),
                            "founder_intake": f_in,
                            "founder_extinct": bool(f_base["extinct"]),
                            "blind_adaptation_gain": (
                                float(blind_rec["cumulative_intake"] - f_in)
                                if f_in is not None and blind_rec["status"] == "completed"
                                else None
                            ),
                        }
                    )

    all_records = [*stage1_records, *stage2_raw_records]
    failed_runs = [r for r in all_records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in all_records if r["replay_exact_match"] is not None]

    aggregates = _aggregate_stage1(stage1_records)
    outcome_counts: dict[str, dict[str, int]] = {}
    for a in stage2_assays:
        key = f"{a['source_condition']}:{a['arena']}"
        bucket = outcome_counts.setdefault(key, {})
        bucket[a["outcome"]] = bucket.get(a["outcome"], 0) + 1

    evo_plot = _plot_arena_evolution(out_path, stage1_records, cfg=cfg)
    audit_plot = _plot_ablation_audit(out_path, stage2_assays, founder_baselines, cfg=cfg)
    snap_plot = _plot_evolved_snapshots(out_path, stage1_records)

    root = Path(__file__).resolve().parents[2]
    total_elapsed = time.monotonic() - suite_start
    summary = {
        "experiment": "evolved_sensing_audit",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": len(replayed) == len(all_records)
        and all(r["replay_exact_match"] is True for r in replayed),
        "total_suite_elapsed_seconds": float(total_elapsed),
        "plots": {
            "arena_evolution_comparison": str(evo_plot),
            "ablation_causal_audit": str(audit_plot),
            "evolved_spatial_snapshots": str(snap_plot),
        },
        "stage1_aggregates": aggregates,
        "stage2_outcome_counts": outcome_counts,
        "founder_baselines": founder_baselines,
        "stage1_runs": stage1_records,
        "stage2_assays": stage2_assays,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 3-arm long-horizon autonomous sensing evolution & post-hoc causal ablation audit."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for experiment artifacts (must be empty or absent).",
    )
    parser.add_argument(
        "--evolution-steps",
        type=int,
        default=600,
        help="Control intervals for Stage 1 evolution runs (default: 600).",
    )
    parser.add_argument(
        "--assay-steps",
        type=int,
        default=300,
        help="Control intervals for Stage 2 unmutated ablation assays (default: 300).",
    )
    parser.add_argument(
        "--switch-interval",
        type=int,
        default=50,
        help="Half-plane flip interval for Stage 1 trained arena (default: 50).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated nonnegative integer seeds (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180.0,
        help="Per-_execute_world operational wall-clock timeout in seconds (default: 180).",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = EvolvedSensingAuditConfig(
        evolution_steps=args.evolution_steps,
        assay_steps=args.assay_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_evolved_sensing_audit_suite(args.out_dir, config=cfg)
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
