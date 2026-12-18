"""Autonomous CPPN structural mutation comparison under fluctuating patchy resources."""

from __future__ import annotations

import argparse
import hashlib
import math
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
    minimal_reproducer_genome,
    run_single_ecology,
)
from experiments.shared_lifecycle.multicellular_ecology import (
    make_checkerboard_regen_map,
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import MutationConfig, StructuralMutationConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


@dataclass(frozen=True)
class StructuralEvolutionConfig:
    """Fixed budget and parameters for autonomous CPPN structural mutation comparison."""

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
    maintenance_cost: float = 0.4
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)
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
        if not isinstance(self.structural_mutation_config, StructuralMutationConfig):
            raise ValueError(
                "structural_mutation_config must be a StructuralMutationConfig"
            )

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
        Path("simulation") / "cppn.py",
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "multicellular_ecology.py",
        Path("experiments") / "shared_lifecycle" / "structural_evolution.py",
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
        n_survived = len(survived)
        aggregates[cond] = {
            "total_runs": n,
            "completed_runs": n_completed,
            "failed_runs": n - n_completed,
            "survived_runs": n_survived,
            "extinct_runs": n_completed - n_survived,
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
            "mean_cells_per_agent_final_survived": (
                float(
                    sum(r["mean_cells_per_agent_final"] for r in survived) / n_survived
                )
                if n_survived
                else 0.0
            ),
            "max_cells_per_agent_any_seed": max(
                (int(r["max_cells_per_agent_observed"]) for r in completed), default=0
            ),
            "seeds_with_buds": sum(1 for r in completed if int(r["buds"]) > 0),
            "seeds_with_3plus_cells": sum(
                1 for r in completed if r["observed_three_plus_cell_agent"]
            ),
            "seeds_with_final_3plus_cells": sum(
                1 for r in completed if int(r["final_three_plus_cell_agents"]) > 0
            ),
            "mean_structural_mutations": (
                float(
                    sum(r["structural_mutations_total"] for r in completed)
                    / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_splits_applied": (
                float(
                    sum(r["structural_splits_applied"] for r in completed)
                    / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_adds_applied": (
                float(
                    sum(r["structural_adds_applied"] for r in completed) / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_attempts_blocked": (
                float(
                    sum(r["structural_attempts_blocked"] for r in completed)
                    / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_final_hidden_survived": (
                float(
                    sum(r["final_mean_hidden_nodes"] for r in survived) / n_survived
                )
                if n_survived
                else 0.0
            ),
            "mean_final_connections_survived": (
                float(sum(r["final_mean_connections"] for r in survived) / n_survived)
                if n_survived
                else 0.0
            ),
            "max_hidden_any_seed": max(
                (int(r["max_hidden_nodes_observed"]) for r in completed), default=0
            ),
            "max_connections_any_seed": max(
                (int(r["max_connections_observed"]) for r in completed), default=0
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
                (int(r["max_generation"]) for r in completed), default=0
            ),
        }
    return aggregates


def _plot_comparison(
    out_dir: Path, run_records: list[dict], *, switch_interval: int, control_steps: int
) -> Path:
    group_styles = {
        "multicell_struct_only": ("multicell: struct only", "#2ca02c", "-"),
        "multicell_param_only": ("multicell: param only", "#7f7f7f", ":"),
        "multicell_param_plus_struct": ("multicell: param + struct", "#1f77b4", "-"),
        "unicell_param_only": ("unicell: param only", "#ff7f0e", "--"),
        "unicell_param_plus_struct": ("unicell: param + struct", "#d62728", "-"),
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
        series_mean_ca = []
        series_conns = []
        series_struct = []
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
                mean_ca = data["mean_cells_per_agent"]
                conns = np.where(agents > 0, data["mean_connections"], np.nan)
                struct_muts = data["cumulative_structural_mutations"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                series_agents.append(agents)
                series_mean_ca.append(mean_ca)
                series_conns.append(conns)
                series_struct.append(struct_muts)
            axes[0].plot(t, agents, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, mean_ca, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, conns, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, struct_muts, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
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
                np.mean(series_mean_ca, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            conns_stack = np.vstack(series_conns)
            valid_mask = np.any(~np.isnan(conns_stack), axis=0)
            mean_conns_active = np.full(conns_stack.shape[1], np.nan, dtype=float)
            if np.any(valid_mask):
                mean_conns_active[valid_mask] = np.nanmean(
                    conns_stack[:, valid_mask], axis=0
                )
            axes[2].plot(
                t_ref,
                mean_conns_active,
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[3].plot(
                t_ref,
                np.mean(series_struct, axis=0),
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
        f"Autonomous CPPN Structural Mutation Under Flipping Patchy Resources (T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_ylabel("Mean Cells / Agent")
    axes[2].set_ylabel("Mean Connections\n(Active Agents)")
    axes[3].set_ylabel("Cumulative Structural Ops")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "structural_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_summary(out_dir: Path, aggregates: dict[str, dict]) -> Path:
    order = [
        ("multicell_struct_only", "multicell\nstruct only"),
        ("multicell_param_only", "multicell\nparam only"),
        ("multicell_param_plus_struct", "multicell\nparam+struct"),
        ("unicell_param_only", "unicell\nparam only"),
        ("unicell_param_plus_struct", "unicell\nparam+struct"),
    ]
    present = [(k, lbl) for k, lbl in order if k in aggregates]
    x = np.arange(len(present))
    labels = [lbl for _, lbl in present]
    colors = ["#2ca02c", "#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"][: len(present)]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    surv_rates = [
        (
            100.0 * aggregates[k]["survived_runs"] / aggregates[k]["completed_runs"]
            if aggregates[k]["completed_runs"] > 0
            else 0.0
        )
        for k, _ in present
    ]
    max_ca = [float(aggregates[k]["max_cells_per_agent_any_seed"]) for k, _ in present]
    mean_conns = [
        aggregates[k]["mean_final_connections_survived"] for k, _ in present
    ]
    mean_struct = [aggregates[k]["mean_structural_mutations"] for k, _ in present]

    for ax, vals, title, ylabel in (
        (axes[0, 0], surv_rates, "Survival Rate at Final Step (%)", "% Survived"),
        (
            axes[0, 1],
            max_ca,
            "Max Cells / Agent Observed (Any Seed)",
            "Max Cells / Agent",
        ),
        (
            axes[1, 0],
            mean_conns,
            "Mean Final Connections (Survived Seeds)",
            "Connections",
        ),
        (
            axes[1, 1],
            mean_struct,
            "Mean Applied Structural Mutations / Run",
            "Applied Ops / Run",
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
            fmt = f"{val:.1f}" if ylabel == "% Survived" else (
                f"{int(val)}" if ylabel == "Max Cells / Agent" else f"{val:.2f}"
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (top * 0.02 if top > 0 else 0.05),
                fmt,
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        "Autonomous CPPN Structural Mutation Summary (Across Seeds)", fontsize=12
    )
    fig.tight_layout()
    plot_path = out_dir / "structural_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_structural_evolution_suite(
    out_dir: str | Path,
    *,
    config: StructuralEvolutionConfig | None = None,
) -> dict:
    """Run all 5 structural/control conditions across seeds with full independent replay."""
    cfg = StructuralEvolutionConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    multicell = minimal_multicellular_reproducer_genome()
    unicell = minimal_reproducer_genome()
    flip_res = cfg.make_flipping_resource_config()
    cost_cfg = cfg.make_cost_config()

    purpose = (
        "Long-term branch diagnostic 7: autonomous CPPN structural mutation "
        "(split_connection / add_connection) under flipping patchy finite resources "
        "with fixed omnipotent birth_profile=0 and uniform maintenance 0.40 "
        "(compares graph growth, 3+ cell morphology emergence, and survival against "
        "parameter-only controls; not proof of NEAT speciation, interpreter evolution, or OEE)"
    )

    condition_specs = [
        (
            "multicell_struct_only",
            multicell,
            "minimal_multicellular_reproducer",
            None,
            cfg.structural_mutation_config,
        ),
        (
            "multicell_param_only",
            multicell,
            "minimal_multicellular_reproducer",
            cfg.mutation_config,
            None,
        ),
        (
            "multicell_param_plus_struct",
            multicell,
            "minimal_multicellular_reproducer",
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
        (
            "unicell_param_only",
            unicell,
            "minimal_reproducer",
            cfg.mutation_config,
            None,
        ),
        (
            "unicell_param_plus_struct",
            unicell,
            "minimal_reproducer",
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
    ]

    records: list[dict] = []
    for cond, founder, founder_kind, mut_cfg, struct_cfg in condition_specs:
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=founder,
                founder_kind=founder_kind,
                resource_config=flip_res,
                cost_config=cost_cfg,
                death_config=cfg.death_config,
                separation_config=cfg.separation_config,
                mutation_config=mut_cfg,
                structural_mutation_config=struct_cfg,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.control_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                birth_profile_mutation_prob=0.0,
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
        "experiment": "structural_evolution",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": len(replayed) == len(records)
        and all(r["replay_exact_match"] is True for r in replayed),
        "plots": {
            "structural_comparison": str(comp_plot),
            "structural_summary": str(summary_plot),
        },
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-seed autonomous CPPN structural mutation comparison under "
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
        "--split-prob",
        type=float,
        default=0.10,
        help="Probability of split_connection per reproduction (default: 0.10).",
    )
    parser.add_argument(
        "--add-prob",
        type=float,
        default=0.10,
        help="Probability of add_connection per reproduction (default: 0.10).",
    )
    parser.add_argument(
        "--max-hidden",
        type=int,
        default=6,
        help="Maximum hidden nodes per genome (default: 6).",
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        default=20,
        help="Maximum connections per genome (default: 20).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Operational wall-clock timeout per run in seconds (default: 120).",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = StructuralEvolutionConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        structural_mutation_config=StructuralMutationConfig(
            split_prob=args.split_prob,
            add_prob=args.add_prob,
            max_hidden=args.max_hidden,
            max_connections=args.max_connections,
            add_weight_range=1.0,
        ),
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_structural_evolution_suite(args.out_dir, config=cfg)
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
