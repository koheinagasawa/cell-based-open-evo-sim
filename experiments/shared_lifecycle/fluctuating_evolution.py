"""Multi-seed autonomous evolution comparison under fluctuating vs static patchy resources."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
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
from simulation.cppn import MutationConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


@dataclass(frozen=True)
class FluctuatingEvolutionConfig:
    """Fixed budget and parameters for multi-seed mutated fluctuating vs static ecology."""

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
    mutate_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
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
            not isinstance(self.mutate_seeds, tuple)
            or not self.mutate_seeds
            or any(
                not isinstance(s, Integral) or isinstance(s, bool) or s < 0
                for s in self.mutate_seeds
            )
            or len(set(self.mutate_seeds)) != len(self.mutate_seeds)
        ):
            raise ValueError(
                "mutate_seeds must be a non-empty tuple of unique nonnegative ints"
            )
        if (
            not isinstance(self.bond_energy_transfer_rate, Real)
            or isinstance(self.bond_energy_transfer_rate, bool)
            or not math.isfinite(self.bond_energy_transfer_rate)
            or not 0.0 <= self.bond_energy_transfer_rate <= 0.25
        ):
            raise ValueError("bond_energy_transfer_rate must be within [0, 0.25]")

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

    def make_static_patchy_resource_config(self) -> ResourceGridConfig:
        phase0 = make_checkerboard_regen_map(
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
            regen_map=phase0,
        )

    def make_cost_config(self, *, lower_soma_maintenance: bool) -> EnergyCostConfig:
        profile_costs = (
            {0: self.germline_maintenance_cost, 1: self.soma_maintenance_cost}
            if lower_soma_maintenance
            else None
        )
        return EnergyCostConfig(
            maintenance_cost=self.germline_maintenance_cost,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
            profile_maintenance_costs=profile_costs,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "multicellular_ecology.py",
        Path("experiments") / "shared_lifecycle" / "fluctuating_evolution.py",
    )
    return {str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in paths}


def _enrich_morphology_stats(rec: dict) -> dict:
    snap_path = Path(rec["out_dir"]) / "final_snapshot.json"
    hist: dict[str, int] = {}
    if snap_path.is_file():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        counts = Counter(len(a["cell_ids"]) for a in snap["agents"])
        hist = {str(k): int(counts[k]) for k in sorted(counts)}
    rec["final_cells_per_agent_histogram"] = hist
    rec["final_multicellular_agents"] = sum(
        v for k, v in hist.items() if int(k) >= 2
    )
    rec["final_three_plus_cell_agents"] = sum(
        v for k, v in hist.items() if int(k) >= 3
    )
    rec["observed_three_plus_cell_agent"] = (
        int(rec["max_cells_per_agent_observed"]) >= 3
    )
    return rec


def _aggregate_by_condition(records: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)
    aggregates: dict[str, dict] = {}
    for cond, runs in grouped.items():
        n = len(runs)
        survived = [r for r in runs if not r["extinct"]]
        fertile_survived = [
            r
            for r in survived
            if r["final_active_agents"] > r["final_agents_without_profile0"]
        ]
        aggregates[cond] = {
            "total_runs": n,
            "survived_runs": len(survived),
            "fertile_survived_runs": len(fertile_survived),
            "extinct_runs": n - len(survived),
            "extinction_intervals": [
                r["extinction_interval"] for r in runs if r["extinct"]
            ],
            "mean_final_agents": float(sum(r["final_active_agents"] for r in runs) / n),
            "mean_final_cells": float(sum(r["final_cells"] for r in runs) / n),
            "mean_cells_per_agent_final_survived": (
                float(
                    sum(r["mean_cells_per_agent_final"] for r in survived)
                    / len(survived)
                )
                if survived
                else 0.0
            ),
            "mean_agent_births": float(sum(r["agent_births"] for r in runs) / n),
            "mean_buds": float(sum(r["buds"] for r in runs) / n),
            "mean_max_generation": float(sum(r["max_generation"] for r in runs) / n),
            "max_generation_any_seed": max((r["max_generation"] for r in runs), default=0),
            "max_cells_per_agent_any_seed": max(
                (r["max_cells_per_agent_observed"] for r in runs), default=0
            ),
            "seeds_with_buds": sum(1 for r in runs if r["buds"] > 0),
            "seeds_with_3plus_cells": sum(
                1 for r in runs if r["observed_three_plus_cell_agent"]
            ),
            "mean_unique_genomes_total": float(
                sum(r["unique_genome_hashes_total"] for r in runs) / n
            ),
            "mean_unique_genomes_final": float(
                sum(r["unique_genome_hashes_final"] for r in runs) / n
            ),
        }
    return aggregates


def _plot_evolution_comparison(
    out_dir: Path, run_records: list[dict], *, switch_interval: int, control_steps: int
) -> Path:
    group_styles = {
        "flip_multicell_mutate": ("flip + multicell + mutate", "#1f77b4", "-"),
        "static_multicell_mutate": ("static + multicell + mutate", "#1f77b4", "--"),
        "flip_soma_mutate": ("flip + soma P0/P1 + mutate", "#2ca02c", "-"),
        "flip_unicell_mutate": ("flip + unicell + mutate", "#d62728", "-"),
        "static_unicell_mutate": ("static + unicell + mutate", "#d62728", "--"),
        "flip_multicell_clone": ("flip + multicell + clone", "#7f7f7f", ":"),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 13.5), sharex=True)
    for cond, (label, color, style) in group_styles.items():
        runs = grouped.get(cond, [])
        if not runs:
            continue
        series_agents = []
        series_mean_ca = []
        series_births = []
        series_gen = []
        t_ref = None
        for rec in runs:
            npz_path = Path(rec["out_dir"]) / "metrics.npz"
            if not npz_path.is_file():
                continue
            data = np.load(npz_path)
            t = data["control_interval"]
            if len(t) == 0:
                continue
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                series_agents.append(data["active_agents"])
                series_mean_ca.append(data["mean_cells_per_agent"])
                series_births.append(data["cumulative_agent_births"])
                series_gen.append(data["max_generation"])
            # Plot faint individual seed trajectories.
            axes[0].plot(t, data["active_agents"], color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, data["mean_cells_per_agent"], color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, data["cumulative_agent_births"], color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, data["max_generation"], color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and series_agents:
            survived = sum(1 for r in runs if not r["extinct"])
            mean_label = f"{label} ({survived}/{len(runs)} alive)"
            axes[0].plot(t_ref, np.mean(series_agents, axis=0), label=mean_label, color=color, linestyle=style, linewidth=2.0)
            axes[1].plot(t_ref, np.mean(series_mean_ca, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[2].plot(t_ref, np.mean(series_births, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[3].plot(t_ref, np.mean(series_gen, axis=0), color=color, linestyle=style, linewidth=2.0)

    for ax in axes:
        for flip_t in range(switch_interval, control_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold = mean, faint = seeds)")
    axes[0].set_title(
        f"Multi-Seed Mutated Ecology: Flipping (T={switch_interval}) vs Static Patchy Grid"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_ylabel("Mean Cells / Agent")
    axes[2].set_ylabel("Cumulative Agent Births")
    axes[3].set_ylabel("Max Generation")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "evolution_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_evolution_summary(out_dir: Path, aggregates: dict[str, dict]) -> Path:
    order = [
        ("flip_multicell_mutate", "flip\nmulticell\nmut"),
        ("static_multicell_mutate", "static\nmulticell\nmut"),
        ("flip_soma_mutate", "flip\nsoma P0/P1\nmut"),
        ("flip_unicell_mutate", "flip\nunicell\nmut"),
        ("static_unicell_mutate", "static\nunicell\nmut"),
        ("flip_multicell_clone", "flip\nmulticell\nclone"),
    ]
    present = [(k, lbl) for k, lbl in order if k in aggregates]
    x = np.arange(len(present))
    labels = [lbl for _, lbl in present]
    colors = ["#1f77b4", "#6baed6", "#2ca02c", "#d62728", "#fb6a4a", "#7f7f7f"][: len(present)]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    surv_rates = [
        100.0 * aggregates[k]["survived_runs"] / aggregates[k]["total_runs"]
        for k, _ in present
    ]
    mean_agents = [aggregates[k]["mean_final_agents"] for k, _ in present]
    mean_ca = [aggregates[k]["mean_cells_per_agent_final_survived"] for k, _ in present]
    mean_gen = [aggregates[k]["mean_max_generation"] for k, _ in present]

    for ax, vals, title, ylabel in (
        (axes[0, 0], surv_rates, "Survival Rate at Final Step (%)", "% Survived"),
        (axes[0, 1], mean_agents, "Mean Final Active Agents (All Seeds)", "Active Agents"),
        (axes[1, 0], mean_ca, "Mean Final Cells/Agent (Survived Seeds)", "Cells / Agent"),
        (axes[1, 1], mean_gen, "Mean Max Generation (All Seeds)", "Max Generation"),
    ):
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (max(vals) * 0.02 if max(vals) > 0 else 0.05),
                f"{val:.1f}" if ylabel == "% Survived" else f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Fluctuating vs Static Mutated Ecology Summary (Across Seeds)", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "evolution_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_fluctuating_evolution_suite(
    out_dir: str | Path,
    *,
    config: FluctuatingEvolutionConfig | None = None,
) -> dict:
    """Run all 6 mutated/control groups across seeds with full independent replay verification."""
    cfg = FluctuatingEvolutionConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    unicell = minimal_reproducer_genome()
    multicell = minimal_multicellular_reproducer_genome()
    flip_res = cfg.make_flipping_resource_config()
    static_res = cfg.make_static_patchy_resource_config()
    uniform_cost = cfg.make_cost_config(lower_soma_maintenance=False)
    soma_cost = cfg.make_cost_config(lower_soma_maintenance=True)

    purpose = (
        "Long-term branch evolution experiment: multi-seed autonomous offspring mutation "
        "under periodically flipping vs static patchy finite resources without external "
        "rank selection (observes selection response & morphological maintenance/emergence "
        "from hand-built founders; not proof of de-novo origin of reproduction or OEE)"
    )

    group_specs = [
        (
            "flip_multicell_mutate",
            multicell,
            "minimal_multicellular_reproducer",
            flip_res,
            uniform_cost,
            0,
            True,
            cfg.mutation_config,
            cfg.mutate_seeds,
        ),
        (
            "static_multicell_mutate",
            multicell,
            "minimal_multicellular_reproducer",
            static_res,
            uniform_cost,
            0,
            True,
            cfg.mutation_config,
            cfg.mutate_seeds,
        ),
        (
            "flip_soma_mutate",
            multicell,
            "minimal_multicellular_reproducer",
            flip_res,
            soma_cost,
            1,
            False,
            cfg.mutation_config,
            cfg.mutate_seeds,
        ),
        (
            "flip_unicell_mutate",
            unicell,
            "minimal_reproducer",
            flip_res,
            uniform_cost,
            0,
            True,
            cfg.mutation_config,
            cfg.mutate_seeds,
        ),
        (
            "static_unicell_mutate",
            unicell,
            "minimal_reproducer",
            static_res,
            uniform_cost,
            0,
            True,
            cfg.mutation_config,
            cfg.mutate_seeds,
        ),
        (
            "flip_multicell_clone",
            multicell,
            "minimal_multicellular_reproducer",
            flip_res,
            uniform_cost,
            0,
            True,
            None,
            (cfg.mutate_seeds[0],),
        ),
    ]

    records: list[dict] = []
    for (
        cond,
        founder,
        founder_kind,
        res_cfg,
        cost_cfg,
        birth_profile,
        p1_repro,
        mut_cfg,
        seeds,
    ) in group_specs:
        for seed in seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=founder,
                founder_kind=founder_kind,
                resource_config=res_cfg,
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
                birth_profile=birth_profile,
                profile_one_reproduce_enabled=p1_repro,
                purpose=purpose,
            )
            records.append(_enrich_morphology_stats(rec))

    aggregates = _aggregate_by_condition(records)
    comp_plot = _plot_evolution_comparison(
        out_path,
        records,
        switch_interval=cfg.switch_interval,
        control_steps=cfg.control_steps,
    )
    summary_plot = _plot_evolution_summary(out_path, aggregates)
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    summary = {
        "experiment": "fluctuating_patchy_evolution",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": bool(replayed) and all(r["replay_exact_match"] for r in replayed),
        "plots": {
            "evolution_comparison": str(comp_plot),
            "evolution_summary": str(summary_plot),
        },
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-seed mutated fluctuating vs static patchy ecology comparison."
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
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Operational wall-clock timeout per run in seconds (default: 120).",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = FluctuatingEvolutionConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        mutate_seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_fluctuating_evolution_suite(args.out_dir, config=cfg)
    for cond, agg in summary["condition_aggregates"].items():
        print(
            f"{cond:26s} alive={agg['survived_runs']}/{agg['total_runs']} "
            f"fertile={agg['fertile_survived_runs']}/{agg['total_runs']} "
            f"mean_agents={agg['mean_final_agents']:.2f} "
            f"mean_cells={agg['mean_final_cells']:.2f} "
            f"mean_c/a(alive)={agg['mean_cells_per_agent_final_survived']:.2f} "
            f"max_c/a={agg['max_cells_per_agent_any_seed']} "
            f"mean_births={agg['mean_agent_births']:.1f} "
            f"mean_buds={agg['mean_buds']:.1f} "
            f"mean_gen={agg['mean_max_generation']:.1f} "
            f"buds_seeds={agg['seeds_with_buds']}/{agg['total_runs']} "
            f"3+seeds={agg['seeds_with_3plus_cells']}/{agg['total_runs']}"
        )
    return 0 if summary["all_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
