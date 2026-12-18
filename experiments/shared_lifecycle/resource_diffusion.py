"""Conservative 2D resource diffusion and corpse recycling interaction comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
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
from simulation.cppn import MutationConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


@dataclass(frozen=True)
class ResourceDiffusionConfig:
    """Fixed budget and parameters for 2D resource diffusion x corpse recycling."""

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
    max_age: int = 40
    diffusion_rate: float = 0.10
    corpse_return_fraction: float = 0.8
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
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
            not isinstance(self.max_age, Integral)
            or isinstance(self.max_age, bool)
            or self.max_age < 1
        ):
            raise ValueError("max_age must be a positive integer")
        if (
            not isinstance(self.diffusion_rate, Real)
            or isinstance(self.diffusion_rate, bool)
            or not math.isfinite(self.diffusion_rate)
            or not 0.0 <= self.diffusion_rate <= 0.25
        ):
            raise ValueError("diffusion_rate must be within [0, 0.25]")
        if (
            not isinstance(self.corpse_return_fraction, Real)
            or isinstance(self.corpse_return_fraction, bool)
            or not math.isfinite(self.corpse_return_fraction)
            or not 0.0 <= self.corpse_return_fraction <= 1.0
        ):
            raise ValueError("corpse_return_fraction must be within [0, 1]")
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

    def make_flipping_resource_config(self, *, diffusion_rate: float) -> ResourceGridConfig:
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
            diffusion_rate=diffusion_rate,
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
        Path("experiments") / "shared_lifecycle" / "multicellular_ecology.py",
        Path("experiments") / "shared_lifecycle" / "resource_diffusion.py",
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
        total_death_lost = sum(
            float(r["cumulative_death_energy_lost"]) for r in completed
        )
        total_corpse_ret = sum(
            float(r["cumulative_corpse_energy_returned"]) for r in completed
        )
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
            "mean_cumulative_intake": (
                float(sum(r["cumulative_intake"] for r in completed) / n_completed)
                if n_completed
                else 0.0
            ),
            "mean_cumulative_corpse_returned": (
                float(total_corpse_ret / n_completed) if n_completed else 0.0
            ),
            "pooled_corpse_return_efficiency": (
                float(total_corpse_ret / total_death_lost)
                if total_death_lost > 0.0
                else 0.0
            ),
            "mean_cumulative_resource_diffused": (
                float(
                    sum(r["cumulative_resource_diffused"] for r in completed)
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
            "mean_cell_deaths": (
                float(sum(r["cell_deaths"] for r in completed) / n_completed)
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
            "max_cells_per_agent_any_seed": max(
                (int(r["max_cells_per_agent_observed"]) for r in completed), default=0
            ),
        }
    return aggregates


def _plot_comparison(
    out_dir: Path,
    run_records: list[dict],
    *,
    switch_interval: int,
    control_steps: int,
    diffusion_rate: float = 0.10,
    corpse_return_fraction: float = 0.8,
) -> Path:
    d_lbl = f"{diffusion_rate:g}"
    f_lbl = f"{corpse_return_fraction:g}"
    group_styles = {
        "multicell_d0_c0": ("multicell d=0, f=0", "#7f7f7f", ":"),
        "multicell_d0_c8": (f"multicell d=0, f={f_lbl}", "#8c564b", "--"),
        "multicell_d10_c0": (f"multicell d={d_lbl}, f=0", "#1f77b4", "--"),
        "multicell_d10_c8": (f"multicell d={d_lbl}, f={f_lbl}", "#2ca02c", "-"),
        "unicell_d10_c0": (f"unicell d={d_lbl}, f=0", "#ff7f0e", "--"),
        "unicell_d10_c8": (f"unicell d={d_lbl}, f={f_lbl}", "#d62728", "-"),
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
        series_res = []
        series_intake = []
        series_corpse = []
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
                res = data["total_resource"]
                intake = data["cumulative_intake"]
                corpse = data["cumulative_corpse_energy_returned"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                series_agents.append(agents)
                series_res.append(res)
                series_intake.append(intake)
                series_corpse.append(corpse)
            axes[0].plot(t, agents, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, res, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, intake, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, corpse, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and series_agents:
            survived = sum(1 for r in completed_runs if not r["extinct"])
            failed = len(runs) - len(completed_runs)
            suffix = (
                f"{survived}/{len(completed_runs)} alive"
                if failed == 0
                else f"{survived}/{len(completed_runs)} alive, {failed} failed"
            )
            axes[0].plot(
                t_ref,
                np.mean(series_agents, axis=0),
                label=f"{label} ({suffix})",
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[1].plot(
                t_ref,
                np.mean(series_res, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[2].plot(
                t_ref,
                np.mean(series_intake, axis=0),
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[3].plot(
                t_ref,
                np.mean(series_corpse, axis=0),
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
        f"2D Resource Diffusion x Corpse Recycling Under Flipping Resources (T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_ylabel("Total Grid Resource")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Cumulative Corpse\nEnergy Returned")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "diffusion_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_summary(
    out_dir: Path,
    aggregates: dict[str, dict],
    *,
    diffusion_rate: float = 0.10,
    corpse_return_fraction: float = 0.8,
) -> Path:
    d_lbl = f"{diffusion_rate:g}"
    f_lbl = f"{corpse_return_fraction:g}"
    order = [
        ("multicell_d0_c0", "multi\nd=0,f=0"),
        ("multicell_d0_c8", f"multi\nd=0,f={f_lbl}"),
        ("multicell_d10_c0", f"multi\nd={d_lbl},f=0"),
        ("multicell_d10_c8", f"multi\nd={d_lbl},f={f_lbl}"),
        ("unicell_d10_c0", f"uni\nd={d_lbl},f=0"),
        ("unicell_d10_c8", f"uni\nd={d_lbl},f={f_lbl}"),
    ]
    present = [(k, lbl) for k, lbl in order if k in aggregates]
    x = np.arange(len(present))
    labels = [lbl for _, lbl in present]
    colors = ["#7f7f7f", "#8c564b", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"][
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
    mean_agents = [aggregates[k]["mean_final_agents"] for k, _ in present]
    mean_intake = [aggregates[k]["mean_cumulative_intake"] for k, _ in present]
    mean_corpse = [aggregates[k]["mean_cumulative_corpse_returned"] for k, _ in present]

    for ax, vals, title, ylabel in (
        (axes[0, 0], surv_rates, "Survival Rate at Final Step (%)", "% Survived"),
        (axes[0, 1], mean_agents, "Mean Final Active Agents (Completed)", "Active Agents"),
        (axes[1, 0], mean_intake, "Mean Cumulative Intake (Completed)", "Energy"),
        (
            axes[1, 1],
            mean_corpse,
            "Mean Cumulative Corpse Energy Returned",
            "Energy Returned",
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
            fmt = (
                f"{val:.1f}"
                if ylabel in ("% Survived", "Energy", "Energy Returned")
                else f"{val:.2f}"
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
        "2D Resource Diffusion x Corpse Recycling Summary (Across Seeds)", fontsize=12
    )
    fig.tight_layout()
    plot_path = out_dir / "diffusion_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_spatial_snapshots(
    out_dir: Path,
    run_records: list[dict],
    *,
    diffusion_rate: float = 0.10,
    corpse_return_fraction: float = 0.8,
) -> Path:
    d_lbl = f"{diffusion_rate:g}"
    f_lbl = f"{corpse_return_fraction:g}"
    panels = [
        ("multicell_d0_c0", "multicell d=0, f=0"),
        ("multicell_d0_c8", f"multicell d=0, f={f_lbl}"),
        ("multicell_d10_c0", f"multicell d={d_lbl}, f=0"),
        ("multicell_d10_c8", f"multicell d={d_lbl}, f={f_lbl}"),
        ("unicell_d10_c0", f"unicell d={d_lbl}, f=0"),
        ("unicell_d10_c8", f"unicell d={d_lbl}, f={f_lbl}"),
    ]
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))
    for ax, (cond, title) in zip(axes.flat, panels):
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
            amounts,
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlGn",
            vmin=0.0,
            vmax=float(res["capacity"]),
            aspect="equal",
        )
        ax.plot(
            [ox, x_max, x_max, ox, ox],
            [oy, oy, y_max, y_max, oy],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )
        gen_by_agent = {e["id"]: e["generation"] for e in snap["agent_lineage"]}
        cells = snap["cells"]
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    color="black",
                    linewidth=1.3,
                    zorder=2,
                )
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            sc = ax.scatter(
                xs,
                ys,
                c=gens,
                cmap="viridis",
                vmin=min(gens),
                vmax=max(max(gens), 1),
                s=44,
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
            for x_pos, y_pos in zip(xs, ys):
                xlim_lo = min(xlim_lo, x_pos - 0.5)
                xlim_hi = max(xlim_hi, x_pos + 0.5)
                ylim_lo = min(ylim_lo, y_pos - 0.5)
                ylim_hi = max(ylim_hi, y_pos + 0.5)
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Gen")
        else:
            ax.text(
                0.5,
                0.5,
                f"EXTINCT (t={rec['extinction_interval']})",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="crimson",
            )
        ax.set_title(
            f"{title} (seed={rec['seed']})\n"
            f"agents={rec['final_active_agents']}, cells={rec['final_cells']}, "
            f"gen={rec['max_generation']}, corpse={rec['cumulative_corpse_energy_returned']:.1f}",
            fontsize=8.0,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Final Spatial Distribution: 2D Resource Diffusion x Corpse Recycling",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_resource_diffusion_suite(
    out_dir: str | Path,
    *,
    config: ResourceDiffusionConfig | None = None,
) -> dict:
    """Run all 6 diffusion x corpse-recycling conditions across seeds with full replay."""
    cfg = ResourceDiffusionConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    unicell = minimal_reproducer_genome()
    multicell = minimal_multicellular_reproducer_genome()
    res_d0 = cfg.make_flipping_resource_config(diffusion_rate=0.0)
    res_d10 = cfg.make_flipping_resource_config(diffusion_rate=cfg.diffusion_rate)
    cost_cfg = cfg.make_cost_config()
    death_c0 = DeathConfig(
        kill_at_zero_energy=True, max_age=cfg.max_age, corpse_return_fraction=0.0
    )
    death_c8 = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    purpose = (
        "Long-term branch diagnostic 9: conservative 2D resource diffusion paired with "
        "local corpse energy recycling under flipping patchy resources and max_age=40 "
        "(multicell 2x2 factorial + unicell diffusion pair compared against Diagnostic 8 "
        "unicell d=0 baseline; not proof of soil chemistry, locomotion, or OEE)"
    )

    condition_specs = [
        ("multicell_d0_c0", multicell, "minimal_multicellular_reproducer", res_d0, death_c0),
        ("multicell_d0_c8", multicell, "minimal_multicellular_reproducer", res_d0, death_c8),
        ("multicell_d10_c0", multicell, "minimal_multicellular_reproducer", res_d10, death_c0),
        ("multicell_d10_c8", multicell, "minimal_multicellular_reproducer", res_d10, death_c8),
        ("unicell_d10_c0", unicell, "minimal_reproducer", res_d10, death_c0),
        ("unicell_d10_c8", unicell, "minimal_reproducer", res_d10, death_c8),
    ]

    records: list[dict] = []
    for cond, founder, founder_kind, res_cfg, death_cfg in condition_specs:
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=founder,
                founder_kind=founder_kind,
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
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
                purpose=purpose,
            )
            records.append(rec)

    aggregates = _aggregate_by_condition(records)
    comp_plot = _plot_comparison(
        out_path,
        records,
        switch_interval=cfg.switch_interval,
        control_steps=cfg.control_steps,
        diffusion_rate=cfg.diffusion_rate,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )
    summary_plot = _plot_summary(
        out_path,
        aggregates,
        diffusion_rate=cfg.diffusion_rate,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )
    spatial_plot = _plot_spatial_snapshots(
        out_path,
        records,
        diffusion_rate=cfg.diffusion_rate,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    summary = {
        "experiment": "resource_diffusion",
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
            "diffusion_comparison": str(comp_plot),
            "diffusion_summary": str(summary_plot),
            "final_spatial_snapshots": str(spatial_plot),
        },
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-seed 2D resource diffusion x corpse recycling comparison under "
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
        "--max-age",
        type=int,
        default=40,
        help="Lifespan death threshold in control intervals (default: 40).",
    )
    parser.add_argument(
        "--diffusion-rate",
        type=float,
        default=0.10,
        help="4-neighbor diffusion rate in [0, 0.25] (default: 0.10).",
    )
    parser.add_argument(
        "--corpse-return-fraction",
        type=float,
        default=0.8,
        help="Fraction of residual cell energy returned to tile on death (default: 0.8).",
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
    cfg = ResourceDiffusionConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        max_age=args.max_age,
        diffusion_rate=args.diffusion_rate,
        corpse_return_fraction=args.corpse_return_fraction,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_resource_diffusion_suite(args.out_dir, config=cfg)
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
