"""Opt-in 26-input bond-mediated cell-to-cell signaling diagnostic (Diagnostic 12).

Separates:
- Part A (hand-built mechanism verification, not evolved): somatic cell (Profile 1,
  sterile) senses grad_x into state[2] and relays tanh(state[2]) across the PhysicalBond
  to germline cell (Profile 0), steering reproduce_dx solely via nbr_signal[0] (input 22;
  no direct grad_x -> reproduce_dx edge), compared against zero_bond_signals=True ablation.
- Part B (descriptive autonomous evolution comparison, 5 seeds): 26-input signaling_evolve
  vs 22-input no_signaling_evolve under flipping half-plane macro gradient with parameter
  and structural mutation.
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
from matplotlib.lines import Line2D  # noqa: E402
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
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.shared_lifecycle import (
    SIGNAL_INPUT_IDS,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def minimal_multicellular_signaling_founder_genome() -> CPPNGenome:
    """26->11 version of minimal_multicellular_reproducer_genome with inputs 18..25 unconnected."""
    nodes = (
        NodeGene(26, "tanh", 0.5),       # state[0]
        NodeGene(27, "tanh", 0.0),       # state[1]
        NodeGene(28, "identity", 0.0),   # state[2] (bond signal channel)
        NodeGene(29, "identity", 0.0),   # state[3]
        NodeGene(30, "identity", 1.0),   # bud_gate (1 - mask[0])
        NodeGene(31, "identity", -0.05), # bud_dx
        NodeGene(32, "identity", 0.05),  # bud_dy
        NodeGene(33, "tanh", 0.0),       # contraction
        NodeGene(34, "identity", 1.0),   # reproduce_gate
        NodeGene(35, "identity", 0.05),  # reproduce_dx
        NodeGene(36, "identity", 0.05),  # reproduce_dy
    )
    connections = (
        ConnectionGene(2, 26, 0.6),
        ConnectionGene(3, 26, -0.9),
        ConnectionGene(2, 27, 0.9),
        ConnectionGene(3, 27, 0.6),
        ConnectionGene(14, 30, -1.0),
        ConnectionGene(3, 31, -1.0),
        ConnectionGene(2, 32, 1.0),
        ConnectionGene(2, 33, 0.2),
        ConnectionGene(2, 35, 1.0),
        ConnectionGene(3, 36, 1.0),
    )
    return CPPNGenome(26, 11, nodes, connections, tuple(range(26, 37)))


def soma_to_germline_relay_genome() -> CPPNGenome:
    """Hand-built 26->11 soma-to-germline bond-relay genome (mechanism verification, not evolved).

    Causal pathway:
      grad_x (input 19) -> state[2] (node 28, tanh) -> PhysicalBond -> nbr_signal[0] (input 22)
      -> reproduce_dx (node 35)
    No directed path exists from grad_x (19) to reproduce_dx (35); grad_y (20) -> reproduce_dy (36)
    is identical in both ON and ablated conditions for top/bottom grid-boundary retention.
    Paired with birth_profile=1, profile_one_reproduce_enabled=False so Profile 1 somatic cells
    sense and transmit while Profile 0 germline cells reproduce using the relayed bond signal.
    """
    nodes = (
        NodeGene(26, "tanh", 0.5),       # state[0]
        NodeGene(27, "tanh", 0.0),       # state[1]
        NodeGene(28, "tanh", 0.0),       # state[2] = tanh(6.0 * grad_x)
        NodeGene(29, "identity", 0.0),   # state[3]
        NodeGene(30, "identity", 1.0),   # bud_gate = 1 - mask[0]
        NodeGene(31, "identity", -0.02), # bud_dx (rotating, no grad)
        NodeGene(32, "identity", 0.02),  # bud_dy
        NodeGene(33, "tanh", 0.0),       # contraction
        NodeGene(34, "identity", 1.0),   # reproduce_gate
        NodeGene(35, "identity", 0.02),  # reproduce_dx (steered ONLY by nbr_signal[0] + baseline)
        NodeGene(36, "identity", 0.02),  # reproduce_dy (shared y-boundary retention)
    )
    connections = (
        ConnectionGene(2, 26, 0.6),
        ConnectionGene(3, 26, -0.9),
        ConnectionGene(2, 27, 0.9),
        ConnectionGene(3, 27, 0.6),
        # Somatic (and bonded) cell writes local grad_x into bond signal channel state[2]
        ConnectionGene(19, 28, 6.0),
        # Rotating 2-cell germline-soma body budding
        ConnectionGene(14, 30, -1.0),
        ConnectionGene(3, 31, -0.5),
        ConnectionGene(2, 32, 0.5),
        ConnectionGene(2, 33, 0.2),
        # Germline reproduces steered in x strictly by bonded partner's signal (input 22)
        ConnectionGene(2, 35, 0.25),
        ConnectionGene(22, 35, 5.0),
        # Shared y-boundary retention (identical in ON and zero_bond_signals=True)
        ConnectionGene(3, 36, 0.25),
        ConnectionGene(20, 36, 4.0),
    )
    return CPPNGenome(26, 11, nodes, connections, tuple(range(26, 37)))


@dataclass(frozen=True)
class BondSignalingConfig:
    """Fixed budget and parameters for bond-mediated signaling mechanism & evolution diagnostic."""

    control_steps: int = 300
    timeout_seconds: float = 120.0  # per-run operational timeout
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


def _condition_specs(cfg: BondSignalingConfig):
    relay = soma_to_germline_relay_genome()
    sig_founder = minimal_multicellular_signaling_founder_genome()
    nosig_founder = minimal_multicellular_sensing_founder_genome()
    return [
        # (cond, genome, founder_kind, bond_sig, zero_sig, birth_prof, p1_repro, mut_cfg, struct_cfg)
        (
            "relay_signaling_on",
            relay,
            "soma_to_germline_relay_26",
            True,
            False,
            1,
            False,
            None,
            None,
        ),
        (
            "relay_signaling_ablated",
            relay,
            "soma_to_germline_relay_26",
            True,
            True,
            1,
            False,
            None,
            None,
        ),
        (
            "signaling_evolve",
            sig_founder,
            "minimal_multicellular_signaling_26",
            True,
            False,
            0,
            True,
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
        (
            "no_signaling_evolve",
            nosig_founder,
            "minimal_multicellular_sensing_22",
            False,
            False,
            0,
            True,
            cfg.mutation_config,
            cfg.structural_mutation_config,
        ),
    ]


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "environment_sensing.py",
        Path("experiments") / "shared_lifecycle" / "bond_signaling.py",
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
            "mean_total_signaling_edge_births": (
                float(sum(r["total_signaling_edge_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_signaling_edge_agents": (
                float(sum(r["final_signaling_edge_agents"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_signaling_edges_survived": (
                float(sum(r["final_mean_signaling_edges"] for r in survived) / n_surv)
                if n_surv
                else 0.0
            ),
            "seeds_with_signaling_edge_birth": sum(
                1 for r in completed if int(r["total_signaling_edge_births"]) > 0
            ),
            "seeds_with_final_signaling_edge": sum(
                1 for r in completed if int(r["final_signaling_edge_agents"]) > 0
            ),
            "mean_elapsed_seconds": (
                float(sum(r["elapsed_seconds"] for r in runs) / n) if n else 0.0
            ),
        }
    return aggregates


def _plot_comparison(
    out_dir: Path, run_records: list[dict], *, switch_interval: int, control_steps: int
) -> Path:
    group_styles = {
        "relay_signaling_on": ("Part A: hand-built relay ON (26-in)", "#2ca02c", "-"),
        "relay_signaling_ablated": ("Part A: hand-built relay ablated (sig=0)", "#ff7f0e", "--"),
        "signaling_evolve": ("Part B: signaling evolve (26-in)", "#1f77b4", "-"),
        "no_signaling_evolve": ("Part B: no-signaling evolve (22-in)", "#7f7f7f", ":"),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in run_records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(4, 1, figsize=(11.2, 13.5), sharex=True)
    for cond, (label, color, style) in group_styles.items():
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
        for flip_t in range(switch_interval, control_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        f"Bond-Mediated Signaling (26-in): Part A Hand-Built Relay (Not Evolved) & Part B Evolution (T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.3, ncol=2)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Max Generation")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "signaling_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_summary(out_dir: Path, aggregates: dict[str, dict]) -> Path:
    order = [
        ("relay_signaling_on", "relay ON\n(hand-built)"),
        ("relay_signaling_ablated", "relay ablated\n(sig=0)"),
        ("signaling_evolve", "signaling\nevolve (26)"),
        ("no_signaling_evolve", "no-signaling\nevolve (22)"),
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
        if top > 0.0:
            ax.set_ylim(0.0, top * 1.14)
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
        "Bond-Mediated Signaling (26-in): Hand-Built Relay (Not Evolved) & Evolution Summary",
        fontsize=11.5,
    )
    fig.tight_layout()
    plot_path = out_dir / "signaling_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_spatial_snapshots(out_dir: Path, run_records: list[dict]) -> Path:
    panels = [
        ("relay_signaling_on", "Part A: hand-built relay ON (26-in)"),
        ("relay_signaling_ablated", "Part A: hand-built relay ablated (sig=0)"),
        ("signaling_evolve", "Part B: signaling evolve (26-in)"),
        ("no_signaling_evolve", "Part B: no-signaling evolve (22-in)"),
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
                ax.plot(
                    [p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2
                )
            p0_cells = [c for c in cells if c["profile"] == 0]
            p1_cells = [c for c in cells if c["profile"] != 0]
            all_gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            g_min, g_max = min(all_gens), max(max(all_gens), 1)
            sc = None
            if p0_cells:
                sc = ax.scatter(
                    [float(c["position"][0]) for c in p0_cells],
                    [float(c["position"][1]) for c in p0_cells],
                    c=[gen_by_agent.get(c["agent_id"], 0) for c in p0_cells],
                    cmap="viridis", vmin=g_min, vmax=g_max,
                    marker="o", s=48, edgecolors="black", linewidths=0.7, zorder=3,
                )
            if p1_cells:
                sc1 = ax.scatter(
                    [float(c["position"][0]) for c in p1_cells],
                    [float(c["position"][1]) for c in p1_cells],
                    c=[gen_by_agent.get(c["agent_id"], 0) for c in p1_cells],
                    cmap="viridis", vmin=g_min, vmax=g_max,
                    marker="s", s=44, edgecolors="black", linewidths=0.7, zorder=3,
                )
                if sc is None:
                    sc = sc1
            for c in cells:
                x_pos, y_pos = float(c["position"][0]), float(c["position"][1])
                xlim_lo = min(xlim_lo, x_pos - 0.5)
                xlim_hi = max(xlim_hi, x_pos + 0.5)
                ylim_lo = min(ylim_lo, y_pos - 0.5)
                ylim_hi = max(ylim_hi, y_pos + 0.5)
            if sc is not None:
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
            f"gen={rec['max_generation']}, sig_ag={rec['final_signaling_edge_agents']}",
            fontsize=8.3,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Final Spatial Distributions (Circles=Profile 0 Germline, Squares=Profile 1 Soma)",
        fontsize=11.5,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_bond_signaling_gif(
    out_path: str | Path,
    *,
    config: BondSignalingConfig | None = None,
    seeds_by_condition: dict[str, int] | None = None,
    frame_stride: int = 2,
    fps: int = 10,
) -> Path:
    """Render a synchronized 4-panel GIF comparing Part A relay and Part B evolution."""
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

    cfg = BondSignalingConfig() if config is None else config
    default_seeds = {
        "relay_signaling_on": int(cfg.seeds[0]),
        "relay_signaling_ablated": int(cfg.seeds[0]),
        "signaling_evolve": int(cfg.seeds[-1]),
        "no_signaling_evolve": int(cfg.seeds[-1]),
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
        "relay_signaling_on": "Part A: hand-built relay ON (not evolved)",
        "relay_signaling_ablated": "Part A: hand-built relay ablated (sig=0)",
        "signaling_evolve": "Part B: signaling evolve (26-in)",
        "no_signaling_evolve": "Part B: no-signaling evolve (22-in)",
    }

    panel_runs = []
    for (
        cond, founder, _kind, bond_sig, zero_sig, birth_prof, p1_repro, mut_cfg, struct_cfg
    ) in _condition_specs(cfg):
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
            birth_profile=birth_prof,
            profile_one_reproduce_enabled=p1_repro,
            environment_sensing=True,
            zero_environment_inputs=False,
            bond_signaling=bond_sig,
            zero_bond_signals=zero_sig,
        )
        assert world.resource_grid is not None
        ox = float(world.resource_grid.origin_x)
        oy = float(world.resource_grid.origin_y)
        x_max = ox + res_cfg.width * res_cfg.cell_size
        y_max = oy + res_cfg.height * res_cfg.cell_size

        def capture(step_idx: int) -> dict:
            assert world.resource_grid is not None
            sig_agents: set[str] = set()
            if bond_sig:
                for aid, ag in world.agents.items():
                    if any(c.source in SIGNAL_INPUT_IDS for c in ag.genome.connections):
                        sig_agents.add(aid)
            pos_by_id: dict[str, tuple[float, float]] = {}
            p0_plain, p0_sig, p1_cells_xy = [], [], []
            active_ids: set[str] = set()
            max_gen = 0
            for c in world.cells:
                active_ids.add(c.agent_id)
                pt = (float(c.position[0]), float(c.position[1]))
                pos_by_id[c.id] = pt
                g = int(world._agent_lineage[c.agent_id]["generation"])
                if g > max_gen:
                    max_gen = g
                if c.profile != 0:
                    p1_cells_xy.append(pt)
                elif c.agent_id in sig_agents:
                    p0_sig.append(pt)
                else:
                    p0_plain.append(pt)
            bonds = [
                (pos_by_id[b.first], pos_by_id[b.second])
                for b in world.physics_solver.bonds
                if b.first in pos_by_id and b.second in pos_by_id
            ]
            return {
                "interval": int(step_idx),
                "amounts": world.resource_grid.amounts.copy(),
                "p0_plain": np.asarray(p0_plain, dtype=float).reshape(-1, 2),
                "p0_sig": np.asarray(p0_sig, dtype=float).reshape(-1, 2),
                "p1_xy": np.asarray(p1_cells_xy, dtype=float).reshape(-1, 2),
                "bonds": bonds,
                "active_agents": len(active_ids),
                "n_cells": len(world.cells),
                "sig_agents": len(active_ids & sig_agents),
                "max_gen": max_gen,
                "extinct": world.extinct,
            }

        frames = [capture(0)]
        ext_t: int | None = None
        for step_idx in range(1, cfg.control_steps + 1):
            world.step()
            if world.extinct and ext_t is None:
                ext_t = int(world.balance_history[-1]["control_interval"])
            if step_idx % frame_stride == 0 or step_idx == cfg.control_steps:
                frames.append(capture(step_idx))
        panel_runs.append((cond, seed, frames, ext_t, (ox, x_max, oy, y_max)))

    ensure_dir(gif_path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.8))
    suptitle = fig.suptitle("", fontsize=12.0, fontweight="bold")
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Profile 0 (no sig edge)",
               markerfacecolor="#1f77b4", markeredgecolor="black", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Profile 0 (has sig edge: in 22..25)",
               markerfacecolor="#ff3366", markeredgecolor="gold", markeredgewidth=1.4, markersize=8.0),
        Line2D([0], [0], marker="s", color="w", label="Profile 1 Soma (sensor, sterile in Part A)",
               markerfacecolor="#2ca02c", markeredgecolor="black", markersize=7.0),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3, frameon=True,
        fontsize=8.8, bbox_to_anchor=(0.5, 0.005),
    )

    artists = []
    for ax, (cond, seed, frames, ext_t, (ox, x_max, oy, y_max)) in zip(axes.flat, panel_runs):
        xlim_lo, xlim_hi = ox - 0.3, x_max + 0.3
        ylim_lo, ylim_hi = oy - 0.3, y_max + 0.3
        for fr in frames:
            for arr in (fr["p0_plain"], fr["p0_sig"], fr["p1_xy"]):
                if len(arr):
                    xlim_lo = min(xlim_lo, float(np.min(arr[:, 0])) - 0.6)
                    xlim_hi = max(xlim_hi, float(np.max(arr[:, 0])) + 0.6)
                    ylim_lo = min(ylim_lo, float(np.min(arr[:, 1])) - 0.6)
                    ylim_hi = max(ylim_hi, float(np.max(arr[:, 1])) + 0.6)
        im = ax.imshow(
            frames[0]["amounts"], origin="lower", extent=[ox, x_max, oy, y_max],
            cmap="YlGn", vmin=0.0, vmax=float(cfg.capacity), aspect="equal",
        )
        ax.plot([ox, x_max, x_max, ox, ox], [oy, oy, y_max, y_max, oy],
                color="black", linestyle="--", linewidth=0.8, alpha=0.55)
        bond_lc = LineCollection([], colors="black", linewidths=1.35, zorder=2)
        ax.add_collection(bond_lc)
        p0_plain_sc = ax.scatter([], [], s=46, c="#1f77b4", edgecolors="black", linewidths=0.7, zorder=3)
        p0_sig_sc = ax.scatter([], [], s=54, c="#ff3366", edgecolors="gold", linewidths=1.2, zorder=4)
        p1_sc = ax.scatter([], [], s=42, marker="s", c="#2ca02c", edgecolors="black", linewidths=0.7, zorder=3)
        ext_text = ax.text(
            0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center",
            fontsize=12, fontweight="bold", color="crimson", zorder=5,
        )
        title_obj = ax.set_title("", fontsize=8.6)
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")
        artists.append(
            (cond, seed, frames, ext_t, im, bond_lc, p0_plain_sc, p0_sig_sc, p1_sc, ext_text, title_obj)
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
            f"26-Input Bond Signaling: Part A Hand-Built Relay & Part B Evolution  |  t = {interval:3d}/{cfg.control_steps}  |  {phase_label}"
        )
        for cond, seed, frames, ext_t, im, bond_lc, p0_pl, p0_sg, p1_s, ext_text, title_obj in artists:
            fr = frames[f_idx]
            im.set_data(fr["amounts"])
            bond_lc.set_segments(fr["bonds"])
            p0_pl.set_offsets(fr["p0_plain"])
            p0_sg.set_offsets(fr["p0_sig"])
            p1_s.set_offsets(fr["p1_xy"])
            ext_text.set_text(
                (f"EXTINCT (t={ext_t})" if ext_t is not None else "EXTINCT")
                if fr["extinct"]
                else ""
            )
            title_obj.set_text(
                f"{titles[cond]} (seed={seed})\n"
                f"agents={fr['active_agents']}, cells={fr['n_cells']}, "
                f"sig_ag={fr['sig_agents']}, max_gen={fr['max_gen']}"
            )
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=int(1000 / fps), blit=False
    )
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=95)
    plt.close(fig)
    return gif_path


def run_bond_signaling_suite(
    out_dir: str | Path,
    *,
    config: BondSignalingConfig | None = None,
    save_gif: bool = False,
) -> dict:
    """Run all 4 bond-signaling mechanism & evolution conditions across seeds with full replay."""
    cfg = BondSignalingConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)
    suite_start = time.monotonic()

    res_cfg = cfg.make_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )
    purpose_a = (
        "Long-term branch diagnostic 12 Part A: hand-built mechanism verification (not evolved) "
        "of opt-in 26-input PhysicalBond cell-to-cell signaling (somatic Profile 1 senses grad_x "
        "into state[2] and relays tanh(state[2]) across the bond to germline Profile 0 reproduce_dx; "
        "no direct grad_x -> reproduce_dx edge) vs zero_bond_signals=True ablation"
    )
    purpose_b = (
        "Long-term branch diagnostic 12 Part B: descriptive 5-seed autonomous evolution comparison "
        "(26-input signaling_evolve vs 22-input no_signaling_evolve; note 26 vs 22 structural "
        "mutation candidate-edge pool difference; n=5 descriptive comparison, not proof of OEE)"
    )

    records: list[dict] = []
    for (
        cond, founder, founder_kind, bond_sig, zero_sig, birth_prof, p1_repro, mut_cfg, struct_cfg
    ) in _condition_specs(cfg):
        purpose = purpose_a if cond.startswith("relay_") else purpose_b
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
                birth_profile=birth_prof,
                profile_one_reproduce_enabled=p1_repro,
                environment_sensing=True,
                zero_environment_inputs=False,
                bond_signaling=bond_sig,
                zero_bond_signals=zero_sig,
                purpose=purpose,
            )
            records.append(rec)

    aggregates = _aggregate_by_condition(records)
    comp_plot = _plot_comparison(
        out_path, records, switch_interval=cfg.switch_interval, control_steps=cfg.control_steps
    )
    summary_plot = _plot_summary(out_path, aggregates)
    spatial_plot = _plot_spatial_snapshots(out_path, records)

    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]

    # Pick a surviving representative seed for Part B GIF when all runs completed.
    gif_seeds: dict[str, int] = {}
    for cond in ("relay_signaling_on", "relay_signaling_ablated", "signaling_evolve", "no_signaling_evolve"):
        c_runs = [r for r in records if r["condition"] == cond and r["status"] == "completed"]
        rep = next((r for r in c_runs if not r["extinct"]), c_runs[0] if c_runs else None)
        if rep is not None:
            gif_seeds[cond] = int(rep["seed"])

    gif_plot = (
        save_bond_signaling_gif(
            out_path / "bond_signaling_animation.gif",
            config=cfg,
            seeds_by_condition=gif_seeds,
        )
        if save_gif and not failed_runs and len(gif_seeds) == 4
        else None
    )
    plots_payload: dict[str, str] = {
        "signaling_comparison": str(comp_plot),
        "signaling_summary": str(summary_plot),
        "final_spatial_snapshots": str(spatial_plot),
    }
    if gif_plot is not None:
        plots_payload["bond_signaling_animation"] = str(gif_plot)

    total_elapsed = time.monotonic() - suite_start
    summary = {
        "experiment": "bond_signaling",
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
        description="Run 26-input bond-mediated cell-to-cell signaling mechanism & evolution diagnostic."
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
        help="Half-plane flip interval in control steps (default: 40).",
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
        help="Per-run operational wall-clock timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Also render a 4-panel animation GIF (bond_signaling_animation.gif).",
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Render only the 4-panel animation GIF into --out-dir.",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = BondSignalingConfig(
        control_steps=args.control_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    if args.gif_only:
        save_bond_signaling_gif(
            args.out_dir / "bond_signaling_animation.gif", config=cfg
        )
        return 0
    summary = run_bond_signaling_suite(
        args.out_dir, config=cfg, save_gif=args.save_gif
    )
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
