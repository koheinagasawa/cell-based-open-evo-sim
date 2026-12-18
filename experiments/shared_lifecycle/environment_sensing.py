"""Environment & energy sensing (22-input) chemotaxis mechanism and evolution comparison."""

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
import matplotlib.animation as animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.shared_lifecycle import (
    SENSING_INPUT_IDS,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def make_half_plane_regen_maps(
    width: int, height: int, *, rich: float, poor: float
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Build left-rich and right-rich half-plane regeneration maps with equal total budget."""
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 2:
        raise ValueError("width must be an integer >= 2")
    if not isinstance(height, Integral) or isinstance(height, bool) or height < 1:
        raise ValueError("height must be a positive integer")
    for name, val in (("rich", rich), ("poor", poor)):
        if (
            not isinstance(val, Real)
            or isinstance(val, bool)
            or not math.isfinite(val)
            or val < 0.0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    w = int(width)
    h = int(height)
    mid = w // 2
    mid_val = 0.5 * (float(rich) + float(poor))

    def row(left_rich: bool) -> tuple[float, ...]:
        vals: list[float] = []
        for ix in range(w):
            if w % 2 == 1 and ix == mid:
                vals.append(mid_val)
            elif (ix < mid) == left_rich:
                vals.append(float(rich))
            else:
                vals.append(float(poor))
        return tuple(vals)

    phase0 = tuple(row(True) for _ in range(h))
    phase1 = tuple(row(False) for _ in range(h))
    return phase0, phase1


def minimal_multicellular_sensing_founder_genome() -> CPPNGenome:
    """22->11 version of minimal_multicellular_reproducer_genome with inputs 18..21 unconnected."""
    nodes = (
        NodeGene(22, "tanh", 0.5),       # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 1.0),   # bud_gate (1 - mask[0])
        NodeGene(27, "identity", -0.05), # bud_dx
        NodeGene(28, "identity", 0.05),  # bud_dy
        NodeGene(29, "tanh", 0.0),       # contraction
        NodeGene(30, "identity", 1.0),   # reproduce_gate
        NodeGene(31, "identity", 0.05),  # reproduce_dx
        NodeGene(32, "identity", 0.05),  # reproduce_dy
    )
    connections = (
        ConnectionGene(2, 22, 0.6),
        ConnectionGene(3, 22, -0.9),
        ConnectionGene(2, 23, 0.9),
        ConnectionGene(3, 23, 0.6),
        ConnectionGene(14, 26, -1.0),
        ConnectionGene(3, 27, -1.0),
        ConnectionGene(2, 28, 1.0),
        ConnectionGene(2, 29, 0.2),
        ConnectionGene(2, 31, 1.0),
        ConnectionGene(3, 32, 1.0),
    )
    return CPPNGenome(22, 11, nodes, connections, tuple(range(22, 33)))


def chemotaxis_multicellular_genome() -> CPPNGenome:
    """Hand-built 22->11 chemotactic multicellular founder (mechanism test, not evolved).

    Wires sensed resource gradient (input 19=grad_x, input 20=grad_y) strongly (+4.0)
    to both bud_dx/dy (27, 28) and reproduce_dx/dy (31, 32), while retaining a small
    rotating state component (0.25) to avoid ray collisions when local gradient is flat.
    """
    nodes = (
        NodeGene(22, "tanh", 0.5),       # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 1.0),   # bud_gate (1 - mask[0])
        NodeGene(27, "identity", -0.02), # bud_dx
        NodeGene(28, "identity", 0.02),  # bud_dy
        NodeGene(29, "tanh", 0.0),       # contraction
        NodeGene(30, "identity", 1.0),   # reproduce_gate
        NodeGene(31, "identity", 0.02),  # reproduce_dx
        NodeGene(32, "identity", 0.02),  # reproduce_dy
    )
    connections = (
        ConnectionGene(2, 22, 0.6),
        ConnectionGene(3, 22, -0.9),
        ConnectionGene(2, 23, 0.9),
        ConnectionGene(3, 23, 0.6),
        ConnectionGene(14, 26, -1.0),
        # Small rotating baseline + strong resource-gradient steering for bud & reproduce
        ConnectionGene(3, 27, -0.25),
        ConnectionGene(2, 28, 0.25),
        ConnectionGene(19, 27, 4.0),
        ConnectionGene(20, 28, 4.0),
        ConnectionGene(2, 29, 0.2),
        ConnectionGene(2, 31, 0.25),
        ConnectionGene(3, 32, 0.25),
        ConnectionGene(19, 31, 4.0),
        ConnectionGene(20, 32, 4.0),
    )
    return CPPNGenome(22, 11, nodes, connections, tuple(range(22, 33)))


@dataclass(frozen=True)
class EnvironmentSensingConfig:
    """Fixed budget and parameters for environment-sensing mechanism & evolution comparison."""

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
    switch_interval: int = 40
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    diffusion_rate: float = 0.10
    bond_energy_transfer_rate: float = 0.2
    maintenance_cost: float = 0.4
    max_age: int = 40
    corpse_return_fraction: float = 0.8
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

    def make_resource_config(self) -> ResourceGridConfig:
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
        Path("experiments") / "shared_lifecycle" / "environment_sensing.py",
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
            "mean_cumulative_intake": (
                float(sum(r["cumulative_intake"] for r in completed) / n_completed)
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
                (int(r["max_generation"]) for r in completed), default=0
            ),
            "mean_final_sensing_edge_agents": (
                float(
                    sum(r["final_sensing_edge_agents"] for r in completed) / n_completed
                )
                if n_completed
                else 0.0
            ),
            "mean_final_sensing_edges_survived": (
                float(
                    sum(r["final_mean_sensing_edges"] for r in survived) / n_survived
                )
                if n_survived
                else 0.0
            ),
            "mean_total_sensing_edge_births": (
                float(
                    sum(r["total_sensing_edge_births"] for r in completed) / n_completed
                )
                if n_completed
                else 0.0
            ),
            "seeds_with_sensing_edge_birth": sum(
                1 for r in completed if int(r["total_sensing_edge_births"]) > 0
            ),
            "seeds_with_final_sensing_edge": sum(
                1 for r in completed if int(r["final_sensing_edge_agents"]) > 0
            ),
        }
    return aggregates


def _plot_comparison(
    out_dir: Path, run_records: list[dict], *, switch_interval: int, control_steps: int
) -> Path:
    group_styles = {
        "handbuilt_chemotaxis": ("handbuilt chemotaxis (22-in)", "#2ca02c", "-"),
        "handbuilt_chemotaxis_ablated": ("handbuilt ablated (inputs=0)", "#ff7f0e", "--"),
        "sensing_evolve": ("sensing evolve (22-in, param+struct)", "#1f77b4", "-"),
        "blind_evolve": ("blind evolve (18-in, param+struct)", "#7f7f7f", ":"),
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
        series_cells = []
        series_intake = []
        series_gen = []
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
                cells = data["cells"]
                intake = data["cumulative_intake"]
                gen = data["max_generation"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                series_agents.append(agents)
                series_cells.append(cells)
                series_intake.append(intake)
                series_gen.append(gen)
            axes[0].plot(t, agents, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, cells, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, intake, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, gen, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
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
            axes[1].plot(t_ref, np.mean(series_cells, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[2].plot(t_ref, np.mean(series_intake, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[3].plot(t_ref, np.mean(series_gen, axis=0), color=color, linestyle=style, linewidth=2.0)

    for ax in axes:
        for flip_t in range(switch_interval, control_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        f"Environment Sensing (22-in) Under Flipping Half-Plane Gradient (T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5, ncol=2)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Max Generation")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "sensing_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_summary(out_dir: Path, aggregates: dict[str, dict]) -> Path:
    order = [
        ("handbuilt_chemotaxis", "handbuilt\nchemotaxis"),
        ("handbuilt_chemotaxis_ablated", "handbuilt\nablated"),
        ("sensing_evolve", "sensing\nevolve (22)"),
        ("blind_evolve", "blind\nevolve (18)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in aggregates]
    x = np.arange(len(present))
    labels = [lbl for _, lbl in present]
    colors = ["#2ca02c", "#ff7f0e", "#1f77b4", "#7f7f7f"][: len(present)]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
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
    mean_gen = [aggregates[k]["mean_max_generation"] for k, _ in present]

    for ax, vals, title, ylabel in (
        (axes[0, 0], surv_rates, "Survival Rate at Final Step (%)", "% Survived"),
        (axes[0, 1], mean_agents, "Mean Final Active Agents (Completed)", "Active Agents"),
        (axes[1, 0], mean_intake, "Mean Cumulative Intake (Completed)", "Energy"),
        (axes[1, 1], mean_gen, "Mean Max Generation (Completed)", "Max Generation"),
    ):
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        top = max(vals) if vals else 0.0
        for bar, val in zip(bars, vals):
            fmt = f"{val:.1f}" if ylabel in ("% Survived", "Energy") else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (top * 0.02 if top > 0 else 0.05),
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.suptitle(
        "Environment Sensing (22-in) Mechanism & Evolution Summary", fontsize=12
    )
    fig.tight_layout()
    plot_path = out_dir / "sensing_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_spatial_snapshots(out_dir: Path, run_records: list[dict]) -> Path:
    panels = [
        ("handbuilt_chemotaxis", "handbuilt chemotaxis (22-in)"),
        ("handbuilt_chemotaxis_ablated", "handbuilt ablated (inputs=0)"),
        ("sensing_evolve", "sensing evolve (22-in)"),
        ("blind_evolve", "blind evolve (18-in)"),
    ]
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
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
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2)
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
                fontsize=11,
                fontweight="bold",
                color="crimson",
            )
        ax.set_title(
            f"{title} (seed={rec['seed']})\n"
            f"agents={rec['final_active_agents']}, cells={rec['final_cells']}, "
            f"gen={rec['max_generation']}, sens_ag={rec['final_sensing_edge_agents']}",
            fontsize=8.3,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Final Spatial Distribution Under Flipping Half-Plane Gradient",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _condition_specs(cfg: EnvironmentSensingConfig):
    chemo = chemotaxis_multicellular_genome()
    sensing_founder = minimal_multicellular_sensing_founder_genome()
    blind_founder = minimal_multicellular_reproducer_genome()
    return [
        (
            "handbuilt_chemotaxis",
            chemo,
            "chemotaxis_multicellular_22",
            True,
            False,
            None,
            None,
        ),
        (
            "handbuilt_chemotaxis_ablated",
            chemo,
            "chemotaxis_multicellular_22",
            True,
            True,
            None,
            None,
        ),
        (
            "sensing_evolve",
            sensing_founder,
            "minimal_multicellular_sensing_22",
            True,
            False,
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
        (
            "blind_evolve",
            blind_founder,
            "minimal_multicellular_reproducer",
            False,
            False,
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
    ]


def _capture_world_frame(
    world: SharedLifecycleWorld,
    interval: int,
    *,
    environment_sensing: bool,
) -> dict:
    assert world.resource_grid is not None
    sens_agents: set[str] = set()
    if environment_sensing:
        for aid, agent in world.agents.items():
            if any(c.source in SENSING_INPUT_IDS for c in agent.genome.connections):
                sens_agents.add(aid)
    active_ids: set[str] = set()
    pos_by_id: dict[str, tuple[float, float]] = {}
    plain_xy: list[tuple[float, float]] = []
    sens_xy: list[tuple[float, float]] = []
    max_gen = 0
    for cell in world.cells:
        active_ids.add(cell.agent_id)
        x, y = float(cell.position[0]), float(cell.position[1])
        pos_by_id[cell.id] = (x, y)
        gen = int(world._agent_lineage[cell.agent_id]["generation"])
        if gen > max_gen:
            max_gen = gen
        if cell.agent_id in sens_agents:
            sens_xy.append((x, y))
        else:
            plain_xy.append((x, y))
    bond_segments = [
        (pos_by_id[b.first], pos_by_id[b.second])
        for b in world.physics_solver.bonds
        if b.first in pos_by_id and b.second in pos_by_id
    ]
    return {
        "interval": int(interval),
        "amounts": world.resource_grid.amounts.copy(),
        "plain_xy": np.asarray(plain_xy, dtype=float).reshape(-1, 2),
        "sens_xy": np.asarray(sens_xy, dtype=float).reshape(-1, 2),
        "bonds": bond_segments,
        "active_agents": len(active_ids),
        "n_cells": len(world.cells),
        "sensing_agents": len(active_ids & sens_agents),
        "max_gen": max_gen,
        "extinct": len(world.cells) == 0,
    }


def save_environment_sensing_gif(
    out_path: str | Path,
    *,
    config: EnvironmentSensingConfig | None = None,
    seeds_by_condition: dict[str, int] | None = None,
    frame_stride: int = 2,
    fps: int = 10,
) -> Path:
    """Render a synchronized 4-panel GIF comparing all 4 environment-sensing conditions."""
    if not isinstance(frame_stride, Integral) or isinstance(frame_stride, bool) or frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if not isinstance(fps, Integral) or isinstance(fps, bool) or fps < 1:
        raise ValueError("fps must be a positive integer")

    cfg = EnvironmentSensingConfig() if config is None else config
    default_seeds = {
        "handbuilt_chemotaxis": 0,
        "handbuilt_chemotaxis_ablated": 0,
        "sensing_evolve": 4 if 4 in cfg.seeds else int(cfg.seeds[-1]),
        "blind_evolve": 4 if 4 in cfg.seeds else int(cfg.seeds[-1]),
    }
    if seeds_by_condition:
        default_seeds.update({k: int(v) for k, v in seeds_by_condition.items()})

    res_cfg = cfg.make_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )
    titles = {
        "handbuilt_chemotaxis": "handbuilt chemotaxis (22-in)",
        "handbuilt_chemotaxis_ablated": "handbuilt ablated (inputs=0)",
        "sensing_evolve": "sensing evolve (22-in, param+struct)",
        "blind_evolve": "blind evolve (18-in, param+struct)",
    }

    panel_runs: list[tuple[str, int, list[dict], int | None, tuple[float, float, float, float]]] = []
    for cond, founder, _kind, env_sense, zero_env, mut_cfg, struct_cfg in _condition_specs(cfg):
        seed = int(default_seeds[cond])
        world = SharedLifecycleWorld(
            founder.copy(),
            seed=seed,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=mut_cfg,
            structural_mutation_config=struct_cfg,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=env_sense,
            zero_environment_inputs=zero_env,
        )
        assert world.resource_grid is not None
        ox = float(world.resource_grid.origin_x)
        oy = float(world.resource_grid.origin_y)
        x_max = ox + res_cfg.width * res_cfg.cell_size
        y_max = oy + res_cfg.height * res_cfg.cell_size

        frames: list[dict] = [
            _capture_world_frame(world, 0, environment_sensing=env_sense)
        ]
        extinction_interval: int | None = None
        for step_idx in range(1, cfg.control_steps + 1):
            world.step()
            if world.extinct and extinction_interval is None:
                extinction_interval = step_idx
            if step_idx % frame_stride == 0 or step_idx == cfg.control_steps:
                frames.append(
                    _capture_world_frame(world, step_idx, environment_sensing=env_sense)
                )
        panel_runs.append((cond, seed, frames, extinction_interval, (ox, x_max, oy, y_max)))

    gif_path = Path(out_path)
    ensure_dir(gif_path.parent)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.8))
    suptitle = fig.suptitle("", fontsize=12.5, fontweight="bold")
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Cell (no sensing edge)",
            markerfacecolor="#1f77b4",
            markeredgecolor="black",
            markersize=7.5,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Cell (has sensing edge: in 18..21)",
            markerfacecolor="#ff3366",
            markeredgecolor="gold",
            markeredgewidth=1.4,
            markersize=8.0,
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.005),
    )

    artists = []
    for ax, (cond, seed, frames, ext_t, (ox, x_max, oy, y_max)) in zip(
        axes.flat, panel_runs
    ):
        xlim_lo, xlim_hi = ox - 0.3, x_max + 0.3
        ylim_lo, ylim_hi = oy - 0.3, y_max + 0.3
        for fr in frames:
            for arr in (fr["plain_xy"], fr["sens_xy"]):
                if len(arr):
                    xlim_lo = min(xlim_lo, float(np.min(arr[:, 0])) - 0.6)
                    xlim_hi = max(xlim_hi, float(np.max(arr[:, 0])) + 0.6)
                    ylim_lo = min(ylim_lo, float(np.min(arr[:, 1])) - 0.6)
                    ylim_hi = max(ylim_hi, float(np.max(arr[:, 1])) + 0.6)

        im = ax.imshow(
            frames[0]["amounts"],
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlGn",
            vmin=0.0,
            vmax=float(cfg.capacity),
            aspect="equal",
        )
        ax.plot(
            [ox, x_max, x_max, ox, ox],
            [oy, oy, y_max, y_max, oy],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.55,
        )
        bond_lc = LineCollection([], colors="black", linewidths=1.35, zorder=2)
        ax.add_collection(bond_lc)
        plain_sc = ax.scatter(
            [], [], s=46, c="#1f77b4", edgecolors="black", linewidths=0.7, zorder=3
        )
        sens_sc = ax.scatter(
            [], [], s=54, c="#ff3366", edgecolors="gold", linewidths=1.2, zorder=4
        )
        ext_text = ax.text(
            0.5,
            0.5,
            "",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="crimson",
            zorder=5,
        )
        title_obj = ax.set_title("", fontsize=8.8)
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")
        artists.append(
            (cond, seed, frames, ext_t, im, bond_lc, plain_sc, sens_sc, ext_text, title_obj)
        )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.07, wspace=0.14, hspace=0.20)
    n_frames = len(panel_runs[0][2])

    def update(f_idx: int):
        interval = panel_runs[0][2][f_idx]["interval"]
        if interval == 0:
            phase_label = "INIT (uniform fill)"
        elif ((interval - 1) // cfg.switch_interval) % 2 == 0:
            phase_label = "LEFT RICH  ◀"
        else:
            phase_label = "▶  RIGHT RICH"
        suptitle.set_text(
            f"22-Input Environment Sensing & Evolution  |  interval = {interval:3d} / {cfg.control_steps}  |  {phase_label}"
        )
        for cond, seed, frames, ext_t, im, bond_lc, plain_sc, sens_sc, ext_text, title_obj in artists:
            fr = frames[f_idx]
            im.set_data(fr["amounts"])
            bond_lc.set_segments(fr["bonds"])
            plain_sc.set_offsets(fr["plain_xy"])
            sens_sc.set_offsets(fr["sens_xy"])
            if fr["extinct"]:
                ext_text.set_text(
                    f"EXTINCT (t={ext_t})" if ext_t is not None else "EXTINCT"
                )
            else:
                ext_text.set_text("")
            title_obj.set_text(
                f"{titles[cond]} (seed={seed})\n"
                f"agents={fr['active_agents']}, cells={fr['n_cells']}, "
                f"sens_ag={fr['sensing_agents']}, max_gen={fr['max_gen']}"
            )
        return []

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=int(1000 / fps),
        blit=False,
    )
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=95)
    plt.close(fig)
    return gif_path


def run_environment_sensing_suite(
    out_dir: str | Path,
    *,
    config: EnvironmentSensingConfig | None = None,
    save_gif: bool = False,
) -> dict:
    """Run all 4 sensing mechanism & evolution conditions across seeds with full replay."""
    cfg = EnvironmentSensingConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    res_cfg = cfg.make_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    purpose = (
        "Long-term branch diagnostic 10: opt-in 22-input environment/energy sensing "
        "under flipping half-plane macro gradient with 2D diffusion and corpse recycling "
        "(hand-built chemotaxis vs zeroed-input ablation + 22-in sensing_evolve vs 18-in "
        "blind_evolve; not proof of active propulsion, communication, or OEE)"
    )

    condition_specs = _condition_specs(cfg)

    records: list[dict] = []
    for cond, founder, founder_kind, env_sense, zero_env, mut_cfg, struct_cfg in condition_specs:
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
                environment_sensing=env_sense,
                zero_environment_inputs=zero_env,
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
    spatial_plot = _plot_spatial_snapshots(out_path, records)
    gif_plot = (
        save_environment_sensing_gif(
            out_path / "environment_sensing_animation.gif", config=cfg
        )
        if save_gif
        else None
    )
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    plots_payload: dict[str, str] = {
        "sensing_comparison": str(comp_plot),
        "sensing_summary": str(summary_plot),
        "final_spatial_snapshots": str(spatial_plot),
    }
    if gif_plot is not None:
        plots_payload["environment_sensing_animation"] = str(gif_plot)
    summary = {
        "experiment": "environment_sensing",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": len(replayed) == len(records)
        and all(r["replay_exact_match"] is True for r in replayed),
        "plots": plots_payload,
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 22-input environment/energy sensing chemotaxis & evolution comparison."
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
        default=40,
        help="Control intervals per half-plane flip (default: 40).",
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
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Also render a 4-panel animation GIF (environment_sensing_animation.gif).",
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Render only the 4-panel animation GIF for representative seeds into --out-dir.",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = EnvironmentSensingConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    if args.gif_only:
        save_environment_sensing_gif(
            args.out_dir / "environment_sensing_animation.gif", config=cfg
        )
        return 0
    summary = run_environment_sensing_suite(
        args.out_dir, config=cfg, save_gif=args.save_gif
    )
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
