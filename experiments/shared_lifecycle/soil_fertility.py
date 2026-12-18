"""Opt-in dynamic soil fertility & niche construction diagnostic (Diagnostic 13).

Separates:
- Part A (hand-built 2x2 ecological mechanism comparison, not evolved): chemotactic
  22-input multicellular organisms on uniform marginal soil (initial effective regen 0.10)
  comparing static_soil vs humus_only (positive niche construction) vs depletion_only
  (negative niche construction) vs humus_plus_depletion (shifting mosaic).
- Part B (descriptive autonomous evolution comparison, 5 seeds): 22-input sensing founder
  with parameter + structural mutation on marginal soil (initial effective regen 0.25)
  comparing evolve_dynamic_soil vs evolve_static_soil.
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
import matplotlib.animation as animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.environment_sensing import (
    chemotaxis_multicellular_genome,
    minimal_multicellular_sensing_founder_genome,
)
from simulation.cppn import MutationConfig, StructuralMutationConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
    SoilFertilityConfig,
)


@dataclass(frozen=True)
class SoilFertilityExperimentConfig:
    """Fixed budgets and matched initial effective regeneration parameters for Diagnostic 13."""

    part_a_steps: int = 300
    part_b_steps: int = 300
    timeout_seconds: float = 120.0  # per-run operational timeout
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 6.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 2.0
    base_regen: float = 0.50
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    diffusion_rate: float = 0.10
    bond_energy_transfer_rate: float = 0.2
    maintenance_cost: float = 0.4
    max_age: int = 40
    corpse_return_fraction: float = 0.8

    # Part A soil parameters (initial effective regen = 0.50 * 0.20 = 0.10)
    part_a_baseline_fertility: float = 0.20
    part_a_min_fertility: float = 0.10
    part_a_max_fertility: float = 2.0
    part_a_corpse_gain: float = 0.60
    part_a_harvest_depletion: float = 0.08
    part_a_relaxation_rate: float = 0.005

    # Part B soil parameters (initial effective regen = 0.50 * 0.50 = 0.25)
    part_b_baseline_fertility: float = 0.50
    part_b_min_fertility: float = 0.10
    part_b_max_fertility: float = 2.0
    part_b_corpse_gain: float = 0.60
    part_b_harvest_depletion: float = 0.04
    part_b_relaxation_rate: float = 0.005

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)
    )
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
    )

    def __post_init__(self) -> None:
        for name in ("part_a_steps", "part_b_steps"):
            val = getattr(self, name)
            if (
                not isinstance(val, Integral)
                or isinstance(val, bool)
                or not 1 <= val <= 1000
            ):
                raise ValueError(f"{name} must be an integer in [1, 1000]")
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

    def make_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.maintenance_cost,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        )

    def make_part_a_resource_config(self, condition: str) -> ResourceGridConfig:
        if condition == "static_soil":
            return ResourceGridConfig(
                width=self.resource_width,
                height=self.resource_height,
                cell_size=self.cell_size,
                capacity=self.capacity,
                regen_per_interval=self.base_regen * self.part_a_baseline_fertility,
                max_intake_per_cell=self.max_intake_per_cell,
                initial_fill=self.initial_fill,
                diffusion_rate=self.diffusion_rate,
                soil_fertility=None,
            )
        factors = {
            "humus_only": (self.part_a_corpse_gain, 0.0),
            "depletion_only": (0.0, self.part_a_harvest_depletion),
            "humus_plus_depletion": (
                self.part_a_corpse_gain,
                self.part_a_harvest_depletion,
            ),
        }
        if condition not in factors:
            raise ValueError(f"unknown Part A condition: {condition}")
        gain, depl = factors[condition]
        sf = SoilFertilityConfig(
            initial_fertility=self.part_a_baseline_fertility,
            baseline_fertility=self.part_a_baseline_fertility,
            min_fertility=self.part_a_min_fertility,
            max_fertility=self.part_a_max_fertility,
            corpse_fertility_gain=gain,
            harvest_depletion_rate=depl,
            relaxation_rate=self.part_a_relaxation_rate,
        )
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=self.base_regen,
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            diffusion_rate=self.diffusion_rate,
            soil_fertility=sf,
        )

    def make_part_b_resource_config(self, condition: str) -> ResourceGridConfig:
        if condition == "evolve_static_soil":
            return ResourceGridConfig(
                width=self.resource_width,
                height=self.resource_height,
                cell_size=self.cell_size,
                capacity=self.capacity,
                regen_per_interval=self.base_regen * self.part_b_baseline_fertility,
                max_intake_per_cell=self.max_intake_per_cell,
                initial_fill=self.initial_fill,
                diffusion_rate=self.diffusion_rate,
                soil_fertility=None,
            )
        if condition == "evolve_dynamic_soil":
            sf = SoilFertilityConfig(
                initial_fertility=self.part_b_baseline_fertility,
                baseline_fertility=self.part_b_baseline_fertility,
                min_fertility=self.part_b_min_fertility,
                max_fertility=self.part_b_max_fertility,
                corpse_fertility_gain=self.part_b_corpse_gain,
                harvest_depletion_rate=self.part_b_harvest_depletion,
                relaxation_rate=self.part_b_relaxation_rate,
            )
            return ResourceGridConfig(
                width=self.resource_width,
                height=self.resource_height,
                cell_size=self.cell_size,
                capacity=self.capacity,
                regen_per_interval=self.base_regen,
                max_intake_per_cell=self.max_intake_per_cell,
                initial_fill=self.initial_fill,
                diffusion_rate=self.diffusion_rate,
                soil_fertility=sf,
            )
        raise ValueError(f"unknown Part B condition: {condition}")


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "environment_sensing.py",
        Path("experiments") / "shared_lifecycle" / "soil_fertility.py",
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
            "mean_cumulative_regenerated": (
                float(sum(r["cumulative_regenerated"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_agent_births": (
                float(sum(r["agent_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_buds": (
                float(sum(r["buds"] for r in completed) / n_comp) if n_comp else 0.0
            ),
            "mean_max_generation": (
                float(sum(r["max_generation"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "max_generation_any_seed": max(
                (int(r["max_generation"]) for r in completed), default=0
            ),
            "mean_final_mean_fertility": (
                float(sum(r["final_mean_fertility"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_peak_max_fertility": (
                float(sum(r["peak_max_fertility_observed"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_lowest_min_fertility": (
                float(sum(r["lowest_min_fertility_observed"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_total_sensing_edge_births": (
                float(sum(r["total_sensing_edge_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_sensing_edge_agents": (
                float(sum(r["final_sensing_edge_agents"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_elapsed_seconds": (
                float(sum(r["elapsed_seconds"] for r in runs) / n) if n else 0.0
            ),
        }
    return aggregates


def _plot_part_a_comparison(
    out_dir: Path, run_records: list[dict], *, cfg: SoilFertilityExperimentConfig
) -> Path:
    baseline_f = cfg.part_a_baseline_fertility
    eff_a = cfg.base_regen * baseline_f
    styles = {
        "static_soil": (f"static soil (eff regen={eff_a:.2f})", "#7f7f7f", ":"),
        "humus_only": (f"humus only (+{cfg.part_a_corpse_gain:.2f}/death)", "#2ca02c", "-"),
        "depletion_only": (
            f"depletion only (-{cfg.part_a_harvest_depletion:.2f}/intake)",
            "#d62728",
            "--",
        ),
        "humus_plus_depletion": ("humus + depletion (mosaic)", "#1f77b4", "-"),
    }
    by_cond = {r["condition"]: r for r in run_records if r["condition"] in styles}

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 12.8), sharex=True)
    for cond, (label, color, style) in styles.items():
        rec = by_cond.get(cond)
        if rec is None or rec["status"] != "completed":
            continue
        npz_path = Path(rec["out_dir"]) / "metrics.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path) as data:
            t = data["control_interval"]
            if len(t) == 0:
                continue
            agents = data["active_agents"]
            cells = data["cells"]
            intake = data["cumulative_intake"]
            f_mean = (
                data["mean_fertility"]
                if rec["soil_fertility_enabled"]
                else np.full_like(t, baseline_f, dtype=float)
            )
            f_max = (
                data["max_fertility"]
                if rec["soil_fertility_enabled"]
                else np.full_like(t, baseline_f, dtype=float)
            )
            f_min = (
                data["min_fertility"]
                if rec["soil_fertility_enabled"]
                else np.full_like(t, baseline_f, dtype=float)
            )
        status = (
            f"alive, intake={rec['cumulative_intake']:.0f}"
            if not rec["extinct"]
            else f"extinct t={rec['extinction_interval']}"
        )
        axes[0].plot(
            t, agents, label=f"{label} ({status})", color=color, linestyle=style, linewidth=2.0
        )
        axes[1].plot(t, cells, color=color, linestyle=style, linewidth=2.0)
        axes[2].plot(t, intake, color=color, linestyle=style, linewidth=2.0)
        axes[3].plot(t, f_mean, color=color, linestyle=style, linewidth=2.0)
        if rec["soil_fertility_enabled"]:
            axes[3].fill_between(t, f_min, f_max, color=color, alpha=0.12)

    axes[3].axhline(baseline_f, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    for ax in axes:
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents")
    axes[0].set_title(
        "Part A: 2x2 Soil Niche Construction Comparison (Hand-Built Chemotactic Organism, Not Evolved)"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5, ncol=2)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Soil Fertility\n(line=mean, band=min..max)")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "soil_niche_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_part_b_evolution(
    out_dir: Path, run_records: list[dict], *, cfg: SoilFertilityExperimentConfig
) -> Path:
    baseline_f = cfg.part_b_baseline_fertility
    eff_b = cfg.base_regen * baseline_f
    styles = {
        "evolve_dynamic_soil": ("evolve dynamic soil (humus+depl)", "#1f77b4", "-"),
        "evolve_static_soil": (
            f"evolve static soil (eff regen={eff_b:.2f})",
            "#7f7f7f",
            "--",
        ),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        if rec["condition"] in styles:
            grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 12.5), sharex=True)
    for cond, (label, color, style) in styles.items():
        runs = grouped.get(cond, [])
        completed = [r for r in runs if r["status"] == "completed"]
        if not completed:
            continue
        s_ag, s_cl, s_in, s_fm = [], [], [], []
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
                fm = (
                    data["mean_fertility"]
                    if rec["soil_fertility_enabled"]
                    else np.full_like(t, baseline_f, dtype=float)
                )
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                s_ag.append(ag)
                s_cl.append(cl)
                s_in.append(ink)
                s_fm.append(fm)
            axes[0].plot(t, ag, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, cl, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, ink, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, fm, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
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
            axes[3].plot(t_ref, np.mean(s_fm, axis=0), color=color, linestyle=style, linewidth=2.0)

    axes[3].axhline(baseline_f, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    for ax in axes:
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        "Part B: Descriptive 5-Seed Autonomous Evolution Comparison (Dynamic vs Static Marginal Soil)"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Mean Soil Fertility")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "soil_evolution_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_final_soil_snapshots(
    out_dir: Path, run_records: list[dict], *, cfg: SoilFertilityExperimentConfig
) -> Path:
    panels = [
        ("static_soil", "Part A: static soil (hand-built)"),
        ("humus_only", "Part A: humus only (hand-built)"),
        ("depletion_only", "Part A: depletion only (hand-built)"),
        ("humus_plus_depletion", "Part A: humus + depletion (hand-built)"),
    ]
    by_cond = {r["condition"]: r for r in run_records if r["condition"] in dict(panels)}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    for ax, (cond, title) in zip(axes.flat, panels):
        rec = by_cond.get(cond)
        if rec is None or rec["status"] != "completed":
            ax.set_title(f"{title}\n(no completed run)")
            ax.axis("off")
            continue
        snap = json.loads(
            (Path(rec["out_dir"]) / "final_snapshot.json").read_text(encoding="utf-8")
        )
        res = snap["resources"]
        ox, oy = float(res["origin"][0]), float(res["origin"][1])
        x_max = ox + res["width"] * res["cell_size"]
        y_max = oy + res["height"] * res["cell_size"]
        if res.get("fertility") is not None:
            field_arr = np.asarray(res["fertility"], dtype=float)
        else:
            field_arr = np.full(
                (res["height"], res["width"]), cfg.part_a_baseline_fertility, dtype=float
            )
        im = ax.imshow(
            field_arr,
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlOrBr",
            vmin=0.0,
            vmax=float(cfg.part_a_max_fertility),
            aspect="equal",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Soil Fertility")
        ax.plot(
            [ox, x_max, x_max, ox, ox],
            [oy, oy, y_max, y_max, oy],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )
        cells = snap["cells"]
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot(
                    [p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2
                )
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            ax.scatter(
                xs, ys, s=46, c="#1f77b4", edgecolors="white", linewidths=0.8, zorder=3
            )
            for x_pos, y_pos in zip(xs, ys):
                xlim_lo = min(xlim_lo, x_pos - 0.5)
                xlim_hi = max(xlim_hi, x_pos + 0.5)
                ylim_lo = min(ylim_lo, y_pos - 0.5)
                ylim_hi = max(ylim_hi, y_pos + 0.5)
        else:
            ax.text(
                0.5, 0.5, f"EXTINCT (t={rec['extinction_interval']})",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, fontweight="bold", color="crimson",
            )
        f_mean_disp = (
            rec["final_mean_fertility"]
            if rec["soil_fertility_enabled"]
            else cfg.part_a_baseline_fertility
        )
        ax.set_title(
            f"{title}\n"
            f"agents={rec['final_active_agents']}, cells={rec['final_cells']}, "
            f"intake={rec['cumulative_intake']:.0f}, f_mean={f_mean_disp:.2f}",
            fontsize=8.5,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Part A Final Soil Fertility Maps & Organisms (Hand-Built Mechanism Comparison, Not Evolved)",
        fontsize=11.5,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_soil_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_soil_niche_gif(
    out_path: str | Path,
    *,
    config: SoilFertilityExperimentConfig | None = None,
    frame_stride: int = 2,
    fps: int = 10,
) -> Path:
    """Render a synchronized 4-panel GIF of Part A soil fertility terraforming & depletion."""
    if (
        not isinstance(frame_stride, Integral)
        or isinstance(frame_stride, bool)
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer")
    if not isinstance(fps, Integral) or isinstance(fps, bool) or fps < 1:
        raise ValueError("fps must be a positive integer")

    gif_path = Path(out_path)
    if gif_path.exists():
        raise FileExistsError(f"refusing to overwrite existing GIF: {gif_path}")

    cfg = SoilFertilityExperimentConfig() if config is None else config
    chemo = chemotaxis_multicellular_genome()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    eff_a = cfg.base_regen * cfg.part_a_baseline_fertility
    panel_specs = [
        ("static_soil", f"Static Soil (eff regen={eff_a:.2f})"),
        ("humus_only", f"Humus Only (+{cfg.part_a_corpse_gain:.2f}/death)"),
        (
            "depletion_only",
            f"Depletion Only (-{cfg.part_a_harvest_depletion:.2f}/intake)",
        ),
        ("humus_plus_depletion", "Humus + Depletion (Mosaic)"),
    ]

    panel_runs = []
    for cond, label in panel_specs:
        res_cfg = cfg.make_part_a_resource_config(cond)
        world = SharedLifecycleWorld(
            chemo.copy(),
            seed=0,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
        )
        assert world.resource_grid is not None
        ox = float(world.resource_grid.origin_x)
        oy = float(world.resource_grid.origin_y)
        x_max = ox + res_cfg.width * res_cfg.cell_size
        y_max = oy + res_cfg.height * res_cfg.cell_size

        def capture(step_idx: int) -> dict:
            assert world.resource_grid is not None
            fert = (
                world.resource_grid.fertility.copy()
                if world.resource_grid.fertility is not None
                else np.full(
                    (res_cfg.height, res_cfg.width),
                    cfg.part_a_baseline_fertility,
                    dtype=float,
                )
            )
            pos_by_id = {
                c.id: (float(c.position[0]), float(c.position[1]))
                for c in world.cells
            }
            xy = np.asarray(
                [(float(c.position[0]), float(c.position[1])) for c in world.cells],
                dtype=float,
            ).reshape(-1, 2)
            bonds = [
                (pos_by_id[b.first], pos_by_id[b.second])
                for b in world.physics_solver.bonds
                if b.first in pos_by_id and b.second in pos_by_id
            ]
            return {
                "interval": int(step_idx),
                "fertility": fert,
                "xy": xy,
                "bonds": bonds,
                "agents": len(world.agents),
                "cells": len(world.cells),
                "f_mean": float(np.mean(fert)),
                "f_max": float(np.max(fert)),
                "intake": float(world.cumulative_balance["intake"]),
                "extinct": world.extinct,
            }

        frames = [capture(0)]
        ext_t: int | None = None
        panel_deadline = time.monotonic() + float(cfg.timeout_seconds)
        for step_idx in range(1, cfg.part_a_steps + 1):
            world.step(deadline=panel_deadline)
            if world.extinct and ext_t is None:
                ext_t = int(world.balance_history[-1]["control_interval"])
            if step_idx % frame_stride == 0 or step_idx == cfg.part_a_steps:
                frames.append(capture(step_idx))
        panel_runs.append((label, frames, ext_t, (ox, x_max, oy, y_max)))

    ensure_dir(gif_path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.6))
    suptitle = fig.suptitle("", fontsize=11.5, fontweight="bold")

    artists = []
    for ax, (label, frames, ext_t, (ox, x_max, oy, y_max)) in zip(axes.flat, panel_runs):
        xlim_lo, xlim_hi = ox - 0.3, x_max + 0.3
        ylim_lo, ylim_hi = oy - 0.3, y_max + 0.3
        for fr in frames:
            if len(fr["xy"]):
                xlim_lo = min(xlim_lo, float(np.min(fr["xy"][:, 0])) - 0.5)
                xlim_hi = max(xlim_hi, float(np.max(fr["xy"][:, 0])) + 0.5)
                ylim_lo = min(ylim_lo, float(np.min(fr["xy"][:, 1])) - 0.5)
                ylim_hi = max(ylim_hi, float(np.max(fr["xy"][:, 1])) + 0.5)
        im = ax.imshow(
            frames[0]["fertility"],
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlOrBr",
            vmin=0.0,
            vmax=float(cfg.part_a_max_fertility),
            aspect="equal",
        )
        ax.plot(
            [ox, x_max, x_max, ox, ox], [oy, oy, y_max, y_max, oy],
            color="black", linestyle="--", linewidth=0.8, alpha=0.55,
        )
        bond_lc = LineCollection([], colors="black", linewidths=1.35, zorder=2)
        ax.add_collection(bond_lc)
        cell_sc = ax.scatter(
            [], [], s=46, c="#1f77b4", edgecolors="white", linewidths=0.8, zorder=3
        )
        ext_text = ax.text(
            0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center",
            fontsize=12, fontweight="bold", color="crimson", zorder=5,
        )
        title_obj = ax.set_title("", fontsize=8.6)
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")
        artists.append((label, frames, ext_t, im, bond_lc, cell_sc, ext_text, title_obj))

    fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.04, wspace=0.14, hspace=0.22)
    n_frames = len(panel_runs[0][1])

    def update(f_idx: int):
        interval = panel_runs[0][1][f_idx]["interval"]
        suptitle.set_text(
            f"Part A: Soil Fertility Niche Construction (Hand-Built, Not Evolved)  |  interval = {interval:3d} / {cfg.part_a_steps}"
        )
        for label, frames, ext_t, im, bond_lc, cell_sc, ext_text, title_obj in artists:
            fr = frames[f_idx]
            im.set_data(fr["fertility"])
            bond_lc.set_segments(fr["bonds"])
            cell_sc.set_offsets(fr["xy"])
            ext_text.set_text(
                (f"EXTINCT (t={ext_t})" if ext_t is not None else "EXTINCT")
                if fr["extinct"]
                else ""
            )
            title_obj.set_text(
                f"{label}\n"
                f"agents={fr['agents']}, cells={fr['cells']}, "
                f"f_mean={fr['f_mean']:.2f} (max={fr['f_max']:.2f}), intake={fr['intake']:.0f}"
            )
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=int(1000 / fps), blit=False
    )
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=95)
    plt.close(fig)
    return gif_path


def run_soil_fertility_suite(
    out_dir: str | Path,
    *,
    config: SoilFertilityExperimentConfig | None = None,
    save_gif: bool = False,
) -> dict:
    """Execute Part A 2x2 niche construction comparison and Part B 5-seed evolution comparison."""
    cfg = SoilFertilityExperimentConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)
    suite_start = time.monotonic()

    chemo = chemotaxis_multicellular_genome()
    evo_founder = minimal_multicellular_sensing_founder_genome()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    purpose_a = (
        "Long-term branch diagnostic 13 Part A: hand-built ecological comparison (not evolved) "
        "testing 2x2 positive (corpse humus) x negative (harvest depletion) soil fertility niche "
        "construction under matched initial effective regeneration (0.10)"
    )
    purpose_b = (
        "Long-term branch diagnostic 13 Part B: descriptive 5-seed autonomous evolution comparison "
        "(22-input sensing + parameter & structural mutation) comparing dynamic soil fertility "
        "against static marginal soil under matched initial effective regeneration (0.25); "
        "not proof of evolved niche-construction strategies or OEE"
    )

    records: list[dict] = []
    for cond in ("static_soil", "humus_only", "depletion_only", "humus_plus_depletion"):
        rec = run_single_ecology(
            condition=cond,
            seed=0,
            genome=chemo,
            founder_kind="chemotaxis_multicellular_22",
            resource_config=cfg.make_part_a_resource_config(cond),
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.part_a_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=out_path / f"{cond}_seed0",
            verify_replay=True,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            purpose=purpose_a,
        )
        records.append(rec)

    for cond in ("evolve_dynamic_soil", "evolve_static_soil"):
        res_cfg = cfg.make_part_b_resource_config(cond)
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=evo_founder,
                founder_kind="minimal_multicellular_sensing_22",
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                structural_mutation_config=cfg.structural_mutation_config,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.part_b_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                environment_sensing=True,
                purpose=purpose_b,
            )
            records.append(rec)

    aggregates = _aggregate_by_condition(records)
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]

    part_a_plot = _plot_part_a_comparison(out_path, records, cfg=cfg)
    part_b_plot = _plot_part_b_evolution(out_path, records, cfg=cfg)
    spatial_plot = _plot_final_soil_snapshots(out_path, records, cfg=cfg)
    gif_plot = (
        save_soil_niche_gif(out_path / "soil_niche_animation.gif", config=cfg)
        if save_gif and not failed_runs
        else None
    )

    plots_payload: dict[str, str] = {
        "soil_niche_comparison": str(part_a_plot),
        "soil_evolution_comparison": str(part_b_plot),
        "final_soil_snapshots": str(spatial_plot),
    }
    if gif_plot is not None:
        plots_payload["soil_niche_animation"] = str(gif_plot)

    total_elapsed = time.monotonic() - suite_start
    summary = {
        "experiment": "soil_fertility",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": len(replayed) == len(records)
        and all(r["replay_exact_match"] is True for r in replayed),
        "total_suite_elapsed_seconds": float(total_elapsed),
        "plots": plots_payload,
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run dynamic soil fertility & niche construction diagnostic (Part A + Part B)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for experiment artifacts (must be empty or absent).",
    )
    parser.add_argument(
        "--part-a-steps",
        type=int,
        default=300,
        help="Control intervals for Part A 2x2 causal runs (default: 300).",
    )
    parser.add_argument(
        "--part-b-steps",
        type=int,
        default=300,
        help="Control intervals for Part B 5-seed evolution runs (default: 300).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated nonnegative integer seeds for Part B (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Per-run operational wall-clock timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Also render Part A 4-panel soil fertility GIF (soil_niche_animation.gif).",
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Render only Part A 4-panel soil fertility GIF into --out-dir.",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = SoilFertilityExperimentConfig(
        part_a_steps=args.part_a_steps,
        part_b_steps=args.part_b_steps,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    if args.gif_only:
        save_soil_niche_gif(args.out_dir / "soil_niche_animation.gif", config=cfg)
        return 0
    summary = run_soil_fertility_suite(
        args.out_dir, config=cfg, save_gif=args.save_gif
    )
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
