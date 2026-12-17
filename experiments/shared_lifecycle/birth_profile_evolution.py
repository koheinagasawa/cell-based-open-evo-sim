"""Autonomous birth_profile mutation and implicit selection for soma differentiation."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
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
from experiments.shared_lifecycle.multicellular_ecology import (
    make_checkerboard_regen_map,
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import MutationConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


@dataclass(frozen=True)
class BirthProfileEvolutionConfig:
    """Fixed budget and parameters for autonomous birth_profile mutation comparison."""

    control_steps: int = 300
    timeout_seconds: float = 120.0
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 6.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 2.0
    rich_regen: float = 0.9
    poor_regen: float = 0.0
    switch_interval: int = 20
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    bond_energy_transfer_rate: float = 0.2
    germline_maintenance_cost: float = 0.4
    soma_maintenance_cost: float = 0.25
    birth_profile_mutation_prob: float = 0.10
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    death_config: DeathConfig = field(
        default_factory=lambda: DeathConfig(kill_at_zero_energy=True, max_age=None)
    )
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
    )

    def __post_init__(self) -> None:
        if (
            not isinstance(self.control_steps, Integral)
            or isinstance(self.control_steps, bool)
            or not 1 <= self.control_steps <= 1000
        ):
            raise ValueError("control_steps must be an integer in [1, 1000]")
        if (
            not isinstance(self.switch_interval, Integral)
            or isinstance(self.switch_interval, bool)
            or self.switch_interval < 1
        ):
            raise ValueError("switch_interval must be a positive integer")
        if (
            not isinstance(self.timeout_seconds, Real)
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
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
        if (
            not isinstance(self.bond_energy_transfer_rate, Real)
            or isinstance(self.bond_energy_transfer_rate, bool)
            or not math.isfinite(self.bond_energy_transfer_rate)
            or not 0.0 <= self.bond_energy_transfer_rate <= 0.25
        ):
            raise ValueError("bond_energy_transfer_rate must be within [0, 0.25]")
        if (
            not isinstance(self.birth_profile_mutation_prob, Real)
            or isinstance(self.birth_profile_mutation_prob, bool)
            or not math.isfinite(self.birth_profile_mutation_prob)
            or not 0.0 <= self.birth_profile_mutation_prob <= 1.0
        ):
            raise ValueError("birth_profile_mutation_prob must be within [0, 1]")

    def make_flipping_resource_config(self) -> ResourceGridConfig:
        phase0 = make_checkerboard_regen_map(
            self.resource_width,
            self.resource_height,
            rich=self.rich_regen,
            poor=self.poor_regen,
        )
        phase1 = make_checkerboard_regen_map(
            self.resource_width,
            self.resource_height,
            rich=self.poor_regen,
            poor=self.rich_regen,
        )
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=0.5 * (self.rich_regen + self.poor_regen),
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            regen_maps=(phase0, phase1),
            regen_switch_interval=self.switch_interval,
        )

    def make_cost_config(self, *, lower_soma_maintenance: bool) -> EnergyCostConfig:
        soma_cost = (
            self.soma_maintenance_cost
            if lower_soma_maintenance
            else self.germline_maintenance_cost
        )
        return EnergyCostConfig(
            maintenance_cost=self.germline_maintenance_cost,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
            profile_maintenance_costs={
                0: self.germline_maintenance_cost,
                1: soma_cost,
            },
        )


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "multicellular_ecology.py",
        Path("experiments") / "shared_lifecycle" / "birth_profile_evolution.py",
    )
    return {
        str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in paths
    }


def _aggregate_by_condition(records: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)
    aggregates: dict[str, dict] = {}
    for cond, runs in grouped.items():
        n = len(runs)
        completed = [r for r in runs if r["status"] == "completed"]
        n_completed = len(completed)
        survived = [r for r in completed if not r["extinct"]]
        fertile_survived = [
            r
            for r in survived
            if r["final_active_agents"] > r["final_agents_without_profile0"]
        ]
        total_final_bp0 = sum(int(r["final_bp0_agents"]) for r in completed)
        total_final_bp1 = sum(int(r["final_bp1_agents"]) for r in completed)
        total_final_agents = total_final_bp0 + total_final_bp1
        aggregates[cond] = {
            "total_runs": n,
            "completed_runs": n_completed,
            "failed_runs": n - n_completed,
            "survived_runs": len(survived),
            "fertile_survived_runs": len(fertile_survived),
            "extinct_runs": n_completed - len(survived),
            "extinction_intervals": [
                r["extinction_interval"] for r in completed if r["extinct"]
            ],
            "mean_final_agents": (
                float(sum(r["final_active_agents"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_final_cells": (
                float(sum(r["final_cells"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_final_bp0_agents": (
                float(total_final_bp0 / n_completed) if n_completed else 0.0
            ),
            "mean_final_bp1_agents": (
                float(total_final_bp1 / n_completed) if n_completed else 0.0
            ),
            "mean_final_bp1_fraction_survived": (
                float(
                    sum(r["final_bp1_agent_fraction"] for r in survived) / len(survived)
                )
                if survived
                else 0.0
            ),
            "mean_final_bp1_fraction_all": (
                float(
                    sum(r["final_bp1_agent_fraction"] for r in completed) / n_completed
                )
                if n_completed
                else 0.0
            ),
            "pooled_final_bp1_fraction": (
                float(total_final_bp1 / total_final_agents)
                if total_final_agents > 0
                else 0.0
            ),
            "seeds_with_bp1_birth": sum(
                1 for r in completed if r["first_bp1_birth_interval"] is not None
            ),
            "seeds_with_final_bp1": sum(
                1 for r in completed if int(r["final_bp1_agents"]) > 0
            ),
            "seeds_bp1_dominant_final": sum(
                1
                for r in survived
                if int(r["final_bp1_agents"]) > int(r["final_bp0_agents"])
            ),
            "mean_bp_mutations_total": (
                float(
                    sum(r["birth_profile_mutations_total"] for r in completed)
                    / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_bp_0_to_1": (
                float(sum(r["birth_profile_0_to_1"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_bp_1_to_0": (
                float(sum(r["birth_profile_1_to_0"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_final_profile0_cells": (
                float(sum(r["final_profile0_cells"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_final_profile1_cells": (
                float(sum(r["final_profile1_cells"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_final_agents_without_profile0": (
                float(
                    sum(r["final_agents_without_profile0"] for r in completed)
                    / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_agent_births": (
                float(sum(r["agent_births"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_buds": (
                float(sum(r["buds"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_max_generation": (
                float(sum(r["max_generation"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "max_generation_any_seed": max(
                (r["max_generation"] for r in completed), default=0
            ),
        }
    return aggregates


def _plot_comparison(
    out_dir: Path, run_records: list[dict], *, switch_interval: int, control_steps: int
) -> Path:
    group_styles = {
        "bp_only_lower_maint": ("bp-only (m1=0.25)", "#2ca02c", "-"),
        "bp_only_equal_maint": ("bp-only (m1=0.40)", "#ff7f0e", "--"),
        "bp_cppn_lower_maint": ("bp+CPPN (m1=0.25)", "#1f77b4", "-"),
        "bp_cppn_equal_maint": ("bp+CPPN (m1=0.40)", "#d62728", "--"),
        "fixed_bp0_cppn": ("fixed bp=0 + CPPN", "#7f7f7f", ":"),
        "fixed_bp1_cppn": ("fixed bp=1 + CPPN (m1=0.25)", "#9467bd", "-."),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 13.5), sharex=True)
    for cond, (label, color, style) in group_styles.items():
        runs = grouped.get(cond, [])
        completed_runs = [r for r in runs if r["status"] == "completed"]
        if not completed_runs:
            continue
        series_agents = []
        series_bp1_frac = []
        series_p1_cells = []
        series_bp_muts = []
        t_ref = None
        for rec in completed_runs:
            npz_path = Path(rec["out_dir"]) / "metrics.npz"
            if not npz_path.is_file():
                continue
            with np.load(npz_path) as data:
                t = data["control_interval"]
                if len(t) == 0:
                    continue
                agents = data["active_agents"]
                bp1_agents = data["birth_profile1_agents"]
                bp1_frac = np.divide(
                    bp1_agents,
                    agents,
                    out=np.zeros_like(bp1_agents, dtype=float),
                    where=agents > 0,
                )
                p1_cells = data["profile1_cells"]
                bp_muts = data["cumulative_birth_profile_mutations"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                series_agents.append(agents)
                series_bp1_frac.append(bp1_frac)
                series_p1_cells.append(p1_cells)
                series_bp_muts.append(bp_muts)
            axes[0].plot(t, agents, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, bp1_frac, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, p1_cells, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, bp_muts, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and series_agents:
            survived = sum(1 for r in completed_runs if not r["extinct"])
            failed = len(runs) - len(completed_runs)
            suffix = (
                f"{survived}/{len(completed_runs)} alive"
                if failed == 0
                else f"{survived}/{len(completed_runs)} alive, {failed} failed"
            )
            mean_label = f"{label} ({suffix})"
            axes[0].plot(
                t_ref,
                np.mean(series_agents, axis=0),
                label=mean_label,
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[1].plot(
                t_ref,
                np.mean(series_bp1_frac, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[2].plot(
                t_ref,
                np.mean(series_p1_cells, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[3].plot(
                t_ref,
                np.mean(series_bp_muts, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )

    for ax in axes:
        for flip_t in range(switch_interval, control_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        f"Autonomous birth_profile Mutation Under Flipping Patchy Resources (T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_ylabel("bp=1 Agent Fraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylabel("Profile 1 Cells")
    axes[3].set_ylabel("Cumulative bp Mutations")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "birth_profile_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_summary(out_dir: Path, aggregates: dict[str, dict]) -> Path:
    order = [
        ("bp_only_lower_maint", "bp-only\nm1=0.25"),
        ("bp_only_equal_maint", "bp-only\nm1=0.40"),
        ("bp_cppn_lower_maint", "bp+CPPN\nm1=0.25"),
        ("bp_cppn_equal_maint", "bp+CPPN\nm1=0.40"),
        ("fixed_bp0_cppn", "fixed bp=0\nCPPN"),
        ("fixed_bp1_cppn", "fixed bp=1\nCPPN"),
    ]
    present = [(k, lbl) for k, lbl in order if k in aggregates]
    x = np.arange(len(present))
    labels = [lbl for _, lbl in present]
    colors = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728", "#7f7f7f", "#9467bd"][
        : len(present)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    surv_rates = [
        (
            100.0 * aggregates[k]["survived_runs"] / aggregates[k]["completed_runs"]
            if aggregates[k]["completed_runs"] > 0
            else 0.0
        )
        for k, _ in present
    ]
    bp1_frac_surv = [
        aggregates[k]["mean_final_bp1_fraction_survived"] for k, _ in present
    ]
    mean_agents = [aggregates[k]["mean_final_agents"] for k, _ in present]
    mean_bp_muts = [aggregates[k]["mean_bp_mutations_total"] for k, _ in present]

    for ax, vals, title, ylabel in (
        (axes[0, 0], surv_rates, "Survival Rate at Final Step (%)", "% Survived"),
        (
            axes[0, 1],
            bp1_frac_surv,
            "Mean Final bp=1 Agent Fraction (Survived)",
            "Fraction bp=1",
        ),
        (axes[1, 0], mean_agents, "Mean Final Active Agents (All Seeds)", "Active Agents"),
        (
            axes[1, 1],
            mean_bp_muts,
            "Mean Cumulative birth_profile Flips",
            "Flips / Run",
        ),
    ):
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        top = max(vals) if vals else 0.0
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (top * 0.02 if top > 0 else 0.05),
                f"{val:.1f}" if ylabel == "% Survived" else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        "Autonomous birth_profile Mutation Summary (Across Seeds)", fontsize=12
    )
    fig.tight_layout()
    plot_path = out_dir / "birth_profile_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_birth_profile_evolution_suite(
    out_dir: str | Path,
    *,
    config: BirthProfileEvolutionConfig | None = None,
) -> dict:
    """Run all 6 conditions across seeds with full independent replay verification."""
    cfg = BirthProfileEvolutionConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    multicell = minimal_multicellular_reproducer_genome()
    flip_res = cfg.make_flipping_resource_config()
    lower_cost = cfg.make_cost_config(lower_soma_maintenance=True)
    equal_cost = cfg.make_cost_config(lower_soma_maintenance=False)

    purpose = (
        "Long-term branch diagnostic 6: autonomous birth_profile (0<->1) mutation "
        "under flipping patchy resources with fixed non-reproducing Profile 1 "
        "interpreter, comparing lower soma maintenance (0.25) vs equal maintenance "
        "(0.40) from a hand-built multicellular bp=0 founder (not proof of interpreter "
        "evolution, de-novo multicellularity, or OEE)"
    )

    condition_specs = [
        (
            "bp_only_lower_maint",
            0,
            cfg.birth_profile_mutation_prob,
            None,
            lower_cost,
        ),
        (
            "bp_only_equal_maint",
            0,
            cfg.birth_profile_mutation_prob,
            None,
            equal_cost,
        ),
        (
            "bp_cppn_lower_maint",
            0,
            cfg.birth_profile_mutation_prob,
            cfg.mutation_config,
            lower_cost,
        ),
        (
            "bp_cppn_equal_maint",
            0,
            cfg.birth_profile_mutation_prob,
            cfg.mutation_config,
            equal_cost,
        ),
        (
            "fixed_bp0_cppn",
            0,
            0.0,
            cfg.mutation_config,
            lower_cost,
        ),
        (
            "fixed_bp1_cppn",
            1,
            0.0,
            cfg.mutation_config,
            lower_cost,
        ),
    ]

    records: list[dict] = []
    for cond, founder_bp, bp_prob, mut_cfg, cost_cfg in condition_specs:
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=multicell,
                founder_kind="minimal_multicellular_reproducer",
                resource_config=flip_res,
                cost_config=cost_cfg,
                death_config=cfg.death_config,
                separation_config=cfg.separation_config,
                mutation_config=mut_cfg,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.control_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=founder_bp,
                profile_one_reproduce_enabled=False,
                birth_profile_mutation_prob=bp_prob,
                purpose=purpose,
            )
            records.append(rec)

    aggregates = _aggregate_by_condition(records)
    comp_plot = _plot_comparison(
        out_path,
        records,
        switch_interval=cfg.switch_interval,
        control_steps=cfg.control_steps,
    )
    summary_plot = _plot_summary(out_path, aggregates)
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    summary = {
        "experiment": "birth_profile_evolution",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": bool(replayed)
        and all(r["replay_exact_match"] for r in replayed),
        "plots": {
            "birth_profile_comparison": str(comp_plot),
            "birth_profile_summary": str(summary_plot),
        },
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-seed autonomous birth_profile mutation comparison under "
            "flipping patchy finite resources."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for experiment artifacts (must be empty or absent).",
    )
    parser.add_argument(
        "--control-steps",
        type=int,
        default=300,
        help="Number of control intervals per run (default: 300).",
    )
    parser.add_argument(
        "--switch-interval",
        type=int,
        default=20,
        help="Control intervals per checkerboard phase flip (default: 20).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated nonnegative integer seeds (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--bp-mutation-prob",
        type=float,
        default=0.10,
        help="Offspring birth_profile flip probability in [0, 1] (default: 0.10).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Operational wall-clock timeout per run in seconds (default: 120).",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = BirthProfileEvolutionConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        birth_profile_mutation_prob=args.bp_mutation_prob,
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_birth_profile_evolution_suite(args.out_dir, config=cfg)
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
