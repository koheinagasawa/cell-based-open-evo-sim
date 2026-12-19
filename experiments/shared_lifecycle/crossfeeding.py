"""Opt-in minimal 2-resource cross-feeding & multi-lineage coexistence diagnostic (Diagnostic 15).

Separates:
- Part A (hand-built 3-condition mechanism proof, unmutated, seed 0):
  1. type1_alone: Type 1 founder alone on rich Resource A (B=0) -> starves (intake=0).
  2. type0_alone: Type 0 founder alone on Resource A -> thrives while unused B accumulates.
  3. coculture_crossfeeding: Paired Type 0 + Type 1 founders -> sustained 2-trophic
     coexistence (A -> Type 0 -> Excretion B -> Type 1) with higher total ecosystem intake.
- Part B (autonomous 2-trophic radiation from a single Type 0 founder, 5 seeds):
  1. radiation_with_excretion (excretion_fraction=0.80, metabolism_mutation_prob=0.10)
  2. radiation_no_excretion (excretion_fraction=0.0, causal control: intake_b == 0.0)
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
)
from simulation.cppn import ConnectionGene, CPPNGenome, MutationConfig, NodeGene
from simulation.shared_lifecycle import (
    ByproductConfig,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)

PART_A_CONDITIONS = (
    "type1_alone",
    "type0_alone",
    "coculture_crossfeeding",
)

PART_B_CONDITIONS = (
    "radiation_with_excretion",
    "radiation_no_excretion",
)


def energy_gated_sensing_genome() -> CPPNGenome:
    """Hand-built 22-input sensing founder with energy-gated budding & reproduction.

    Extends chemotaxis_multicellular_genome() with:
      - Limit-cycle state[0..1] oscillator (0.7, -1.3; 1.3, 0.7) so blocked cells
        rotate division axes instead of deadlocking on birth_overlap.
      - Energy-gated bud_gate (node 26, tanh bias -2.2) and reproduce_gate (node 30,
        tanh bias -1.9) driven by norm_energy (input 21, weight +4.0), preserving the
        2-cell mask[0] cap (input 14 -> node 26, weight -4.0).
      - Balanced rotation (0.8) + resource-gradient (1.5) steering on bud_dx/dy
        (nodes 27, 28) and reproduce_dx/dy (nodes 31, 32).
    """
    base = chemotaxis_multicellular_genome()
    nodes = []
    for n in base.nodes:
        if n.id == 22:
            nodes.append(NodeGene(22, "tanh", 0.2))
        elif n.id == 26:
            nodes.append(NodeGene(26, "tanh", -2.2))
        elif n.id == 30:
            nodes.append(NodeGene(30, "tanh", -1.9))
        else:
            nodes.append(n)
    conns = []
    for c in base.connections:
        if (c.source, c.target) == (2, 22):
            conns.append(ConnectionGene(2, 22, 0.7))
        elif (c.source, c.target) == (3, 22):
            conns.append(ConnectionGene(3, 22, -1.3))
        elif (c.source, c.target) == (2, 23):
            conns.append(ConnectionGene(2, 23, 1.3))
        elif (c.source, c.target) == (3, 23):
            conns.append(ConnectionGene(3, 23, 0.7))
        elif (c.source, c.target) == (14, 26):
            conns.append(ConnectionGene(14, 26, -4.0))
        elif (c.source, c.target) in ((3, 27), (2, 28), (2, 31), (3, 32)):
            sign = -1.0 if c.weight < 0 else 1.0
            conns.append(ConnectionGene(c.source, c.target, sign * 0.8))
        elif c.source in (19, 20):
            conns.append(ConnectionGene(c.source, c.target, 1.5))
        else:
            conns.append(c)
    conns.extend([ConnectionGene(21, 26, 4.0), ConnectionGene(21, 30, 4.0)])
    return CPPNGenome(22, 11, nodes, conns, base.output_ids)


@dataclass(frozen=True)
class CrossFeedingConfig:
    """Fixed budgets and thermodynamic cross-feeding parameters for Diagnostic 15."""

    part_a_steps: int = 300
    part_b_steps: int = 300
    timeout_seconds: float = 120.0  # per-run operational safeguard
    max_cells: int = 64
    initial_energy: float = 4.5
    energy_max: float = 8.0
    resource_width: int = 7
    resource_height: int = 7
    cell_size: float = 1.2
    capacity: float = 4.0
    regen_per_interval: float = 0.40
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    diffusion_rate: float = 0.05
    byproduct_capacity: float = 3.0
    byproduct_initial_fill: float = 0.0
    excretion_fraction: float = 0.80
    byproduct_diffusion_rate: float = 0.15
    byproduct_decay_rate: float = 0.005
    bond_energy_transfer_rate: float = 0.0
    maintenance_cost: float = 0.4
    contraction_cost_rate: float = 0.2
    bud_cost: float = 1.0
    reproduce_cost: float = 2.0
    reproduce_min_energy: float = 4.0
    max_age: int = 40
    corpse_return_fraction: float = 0.0
    metabolism_mutation_prob: float = 0.10
    part_a_founder_positions: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.55, 0.0),
        (0.55, 0.0),
    )
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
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
            raise ValueError("seeds must be a non-empty tuple of unique nonnegative integers")
        if (
            not isinstance(self.excretion_fraction, Real)
            or isinstance(self.excretion_fraction, bool)
            or not math.isfinite(self.excretion_fraction)
            or not 0.0 <= self.excretion_fraction <= 1.0
        ):
            raise ValueError("excretion_fraction must be within [0, 1]")
        if (
            not isinstance(self.metabolism_mutation_prob, Real)
            or isinstance(self.metabolism_mutation_prob, bool)
            or not math.isfinite(self.metabolism_mutation_prob)
            or not 0.0 <= self.metabolism_mutation_prob <= 1.0
        ):
            raise ValueError("metabolism_mutation_prob must be within [0, 1]")

    def make_resource_config(self, *, excretion_fraction: float) -> ResourceGridConfig:
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=self.regen_per_interval,
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            diffusion_rate=self.diffusion_rate,
            byproduct=ByproductConfig(
                capacity=self.byproduct_capacity,
                initial_fill=self.byproduct_initial_fill,
                excretion_fraction=excretion_fraction,
                diffusion_rate=self.byproduct_diffusion_rate,
                decay_rate=self.byproduct_decay_rate,
            ),
        )

    def make_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.maintenance_cost,
            contraction_cost_rate=self.contraction_cost_rate,
            bud_cost=self.bud_cost,
            reproduce_cost=self.reproduce_cost,
            reproduce_min_energy=self.reproduce_min_energy,
        )

    def make_death_config(self) -> DeathConfig:
        return DeathConfig(
            kill_at_zero_energy=True,
            max_age=self.max_age,
            corpse_return_fraction=self.corpse_return_fraction,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "crossfeeding.py",
    )
    return {
        str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in paths
    }


def _plot_part_a(out_dir: Path, part_a_records: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel 1: Type 0 vs Type 1 agent population trajectories.
    ax = axes[0]
    styles = {
        "type1_alone": ("Type 1 alone (T1)", "#d95f02", "--"),
        "type0_alone": ("Type 0 alone (T0)", "#1f78b4", "--"),
    }
    for cond, (label, color, ls) in styles.items():
        data = np.load(out_dir / "part_a" / cond / "metrics.npz")
        t = data["control_interval"]
        col = "type1_agents" if cond == "type1_alone" else "type0_agents"
        ax.plot(t, data[col], label=label, color=color, linestyle=ls, linewidth=1.7)
    co_data = np.load(out_dir / "part_a" / "coculture_crossfeeding" / "metrics.npz")
    t_co = co_data["control_interval"]
    ax.plot(
        t_co,
        co_data["type0_agents"],
        label="Coculture Type 0",
        color="#1b4f72",
        linewidth=2.2,
    )
    ax.plot(
        t_co,
        co_data["type1_agents"],
        label="Coculture Type 1",
        color="#e6550d",
        linewidth=2.2,
    )
    ax.set_title("Part A: Lineage Population (Unmutated)")
    ax.set_xlabel("Control interval")
    ax.set_ylabel("Active agents")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 2: Resource A & Byproduct B pool trajectories.
    ax = axes[1]
    t0_data = np.load(out_dir / "part_a" / "type0_alone" / "metrics.npz")
    ax.plot(
        t0_data["control_interval"],
        t0_data["total_byproduct"],
        label="Type 0 alone: Pool B (unused)",
        color="#6a51a3",
        linestyle="--",
        linewidth=1.9,
    )
    ax.plot(
        t_co,
        co_data["total_byproduct"],
        label="Coculture: Pool B (consumed)",
        color="#e6550d",
        linewidth=2.1,
    )
    ax.plot(
        t_co,
        co_data["total_resource"],
        label="Coculture: Pool A",
        color="#2ca25f",
        linewidth=1.7,
        alpha=0.85,
    )
    ax.set_title("Resource A & Excreted Pool B")
    ax.set_xlabel("Control interval")
    ax.set_ylabel("Total grid resource")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    # Panel 3: Stacked cumulative intake (Resource A + Resource B).
    ax = axes[2]
    labels = ["Type 1\nalone", "Type 0\nalone", "Coculture\n(T0 + T1)"]
    in_a = [
        float(part_a_records[c]["cumulative_intake_a"]) for c in PART_A_CONDITIONS
    ]
    in_b = [
        float(part_a_records[c]["cumulative_intake_b"]) for c in PART_A_CONDITIONS
    ]
    totals = [a + b for a, b in zip(in_a, in_b)]
    x = np.arange(len(labels))
    ax.bar(x, in_a, color="#2ca25f", label="Intake A (Type 0)")
    ax.bar(x, in_b, bottom=in_a, color="#e6550d", label="Intake B (Type 1)")
    max_tot = max(totals, default=1.0)
    ax.set_ylim(0.0, max(1.0, max_tot * 1.18))
    for xi, tot, b_val in zip(x, totals, in_b):
        txt = f"{tot:.0f}\n(B:{b_val:.0f})" if b_val > 0 else f"{tot:.0f}"
        ax.text(
            xi,
            tot + max_tot * 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cumulative intake")
    ax.set_title("Ecosystem Energy Intake Breakdown")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "part_a_crossfeeding.png", dpi=150)
    plt.close(fig)


def _plot_part_b(out_dir: Path, part_b_summary: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Type 1 active agents over time across seeds.
    ax = axes[0]
    palette = {
        "radiation_with_excretion": ("With excretion (0.80)", "#e6550d"),
        "radiation_no_excretion": ("No excretion control (0.0)", "#636363"),
    }
    for cond, (label, color) in palette.items():
        runs = part_b_summary[cond]["runs"]
        for i, rec in enumerate(runs):
            data = np.load(
                out_dir / "part_b" / cond / f"seed_{rec['seed']}" / "metrics.npz"
            )
            ax.plot(
                data["control_interval"],
                data["type1_agents"],
                color=color,
                alpha=0.8 if cond == "radiation_with_excretion" else 0.5,
                linewidth=1.7 if cond == "radiation_with_excretion" else 1.1,
                linestyle="-" if cond == "radiation_with_excretion" else "--",
                label=label if i == 0 else None,
            )
    n_seeds = len(part_b_summary["radiation_with_excretion"]["runs"])
    ax.set_title(
        f"Part B: Autonomous Type 1 Radiation ({n_seeds} "
        f"{'seed' if n_seeds == 1 else 'seeds'})"
    )
    ax.set_xlabel("Control interval")
    ax.set_ylabel("Active Type 1 agents")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 2: Per-seed cumulative intake_b & Type-1-parent births.
    ax = axes[1]
    runs_on = part_b_summary["radiation_with_excretion"]["runs"]
    runs_off = part_b_summary["radiation_no_excretion"]["runs"]
    seeds = [r["seed"] for r in runs_on]
    x = np.arange(len(seeds))
    width = 0.36
    in_b_on = [float(r["cumulative_intake_b"]) for r in runs_on]
    in_b_off = [float(r["cumulative_intake_b"]) for r in runs_off]
    bars_on = ax.bar(
        x - width / 2,
        in_b_on,
        width=width,
        color="#e6550d",
        label="With excretion (0.80)",
    )
    ax.bar(
        x + width / 2,
        in_b_off,
        width=width,
        color="#969696",
        label="No excretion (0.0)",
    )
    max_y = max(in_b_on + in_b_off + [1.0])
    ax.set_ylim(0.0, max_y * 1.24)
    for rect, rec in zip(bars_on, runs_on):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + max_y * 0.02,
            f"{h:.0f}\n(T1b:{rec['type1_parent_births']})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("Cumulative Resource B intake")
    ax.set_title("Resource B Harvest & Type 1 Self-Reproduction")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "part_b_radiation.png", dpi=150)
    plt.close(fig)


def _draw_spatial_panel(
    ax,
    snap: dict,
    *,
    title: str,
    bp_cap: float,
    show_cbar: bool = False,
) -> None:
    res = snap["resources"]
    w = int(res["width"])
    h = int(res["height"])
    cs = float(res["cell_size"])
    ox, oy = float(res["origin"][0]), float(res["origin"][1])
    extent = [ox, ox + w * cs, oy, oy + h * cs]
    bp_arr = np.asarray(res["byproduct_amounts"], dtype=float)
    im = ax.imshow(
        bp_arr,
        origin="lower",
        extent=extent,
        cmap="YlOrBr",
        vmin=0.0,
        vmax=max(1e-6, bp_cap),
        interpolation="nearest",
        alpha=0.88,
    )
    if show_cbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Resource B")

    pos_by_id = {c["id"]: c["position"] for c in snap["cells"]}
    segments = [
        [pos_by_id[a], pos_by_id[b]]
        for a, b in snap["bonds"]
        if a in pos_by_id and b in pos_by_id
    ]
    if segments:
        ax.add_collection(
            LineCollection(segments, colors="#222222", linewidths=1.3, alpha=0.75)
        )

    t0_pts = [c["position"] for c in snap["cells"] if int(c.get("metabolism_type", 0)) == 0]
    t1_pts = [c["position"] for c in snap["cells"] if int(c.get("metabolism_type", 0)) == 1]
    if t0_pts:
        arr0 = np.asarray(t0_pts, dtype=float)
        ax.scatter(
            arr0[:, 0],
            arr0[:, 1],
            s=46,
            color="#1f78b4",
            edgecolors="#08306b",
            linewidths=0.8,
            label="Type 0 (A->B)",
            zorder=4,
        )
    if t1_pts:
        arr1 = np.asarray(t1_pts, dtype=float)
        ax.scatter(
            arr1[:, 0],
            arr1[:, 1],
            s=52,
            marker="s",
            color="#e6550d",
            edgecolors="#662506",
            linewidths=0.8,
            label="Type 1 (B consumer)",
            zorder=5,
        )

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if t0_pts or t1_pts:
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85)


def _plot_spatial_snapshot(
    out_dir: Path, part_a_records: dict[str, dict], config: CrossFeedingConfig
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    titles = {
        "type1_alone": "Type 1 alone",
        "type0_alone": "Type 0 alone",
        "coculture_crossfeeding": "Coculture (T0 + T1)",
    }
    for idx, cond in enumerate(PART_A_CONDITIONS):
        snap = json.loads(
            (out_dir / "part_a" / cond / "final_snapshot.json").read_text(
                encoding="utf-8"
            )
        )
        rec = part_a_records[cond]
        ext_txt = (
            f"extinct@{rec['extinction_interval']}"
            if rec["extinct"]
            else f"T0:{rec['final_type0_agents']} T1:{rec['final_type1_agents']}"
        )
        _draw_spatial_panel(
            axes[idx],
            snap,
            title=f"{titles[cond]} ({ext_txt})\nB={rec['final_total_byproduct']:.1f}, inB={rec['cumulative_intake_b']:.0f}",
            bp_cap=config.byproduct_capacity,
            show_cbar=(idx == 2),
        )
    fig.suptitle(
        "Diagnostic 15 Part A Final Spatial Snapshots (Heatmap = Resource B)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "crossfeeding_spatial_snapshot.png", dpi=150)
    plt.close(fig)


def run_crossfeeding_suite(
    out_dir: str | Path,
    *,
    config: CrossFeedingConfig | None = None,
    verify_replay: bool = True,
) -> dict:
    """Run Diagnostic 15 Part A (3 conditions) and Part B (2 conditions x seeds)."""
    cfg = CrossFeedingConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite directory: {out_path}"
        )
    ensure_dir(out_path)

    founder = energy_gated_sensing_genome()
    cost_cfg = cfg.make_cost_config()
    death_cfg = cfg.make_death_config()
    res_on = cfg.make_resource_config(excretion_fraction=cfg.excretion_fraction)
    res_off = cfg.make_resource_config(excretion_fraction=0.0)

    # Part A: 3 unmutated conditions (seed 0)
    part_a_records: dict[str, dict] = {}
    for cond in PART_A_CONDITIONS:
        if cond == "type1_alone":
            extra = {
                "initial_metabolism_type": 1,
                "second_genome": None,
                "founder_positions": None,
                "second_metabolism_type": None,
            }
        elif cond == "type0_alone":
            extra = {
                "initial_metabolism_type": 0,
                "second_genome": None,
                "founder_positions": None,
                "second_metabolism_type": None,
            }
        else:
            extra = {
                "initial_metabolism_type": 0,
                "second_genome": founder,
                "founder_positions": cfg.part_a_founder_positions,
                "second_metabolism_type": 1,
            }
        part_a_records[cond] = run_single_ecology(
            condition=cond,
            seed=0,
            genome=founder,
            founder_kind="energy_gated_sensing_22",
            resource_config=res_on,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.part_a_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=out_path / "part_a" / cond,
            verify_replay=verify_replay,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            metabolism_mutation_prob=0.0,
            purpose=(
                "Diagnostic 15 Part A minimal 2-resource cross-feeding mechanism proof "
                "(hand-built unmutated founder, not evolutionary evidence)"
            ),
            **extra,
        )

    # Part B: Autonomous radiation from a single Type 0 founder across seeds
    part_b_summary: dict[str, dict] = {}
    for cond in PART_B_CONDITIONS:
        res_cfg = res_on if cond == "radiation_with_excretion" else res_off
        runs: list[dict] = []
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=seed,
                genome=founder,
                founder_kind="energy_gated_sensing_22",
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.part_b_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / "part_b" / cond / f"seed_{seed}",
                verify_replay=verify_replay,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                environment_sensing=True,
                initial_metabolism_type=0,
                metabolism_mutation_prob=cfg.metabolism_mutation_prob,
                purpose=(
                    "Diagnostic 15 Part B autonomous 2-trophic radiation from single Type 0 "
                    "founder vs zero-excretion control"
                ),
            )
            runs.append(rec)
        n_runs = len(runs)
        part_b_summary[cond] = {
            "runs": runs,
            "completed_count": sum(r["status"] == "completed" for r in runs),
            "survived_count": sum(
                r["status"] == "completed" and not r["extinct"] for r in runs
            ),
            "final_coexistence_count": sum(
                bool(r["final_coexistence"]) for r in runs
            ),
            "mean_coexistence_intervals": float(
                sum(r["coexistence_intervals"] for r in runs) / n_runs
            ),
            "mean_cumulative_intake_a": float(
                sum(r["cumulative_intake_a"] for r in runs) / n_runs
            ),
            "mean_cumulative_intake_b": float(
                sum(r["cumulative_intake_b"] for r in runs) / n_runs
            ),
            "mean_type1_parent_births": float(
                sum(r["type1_parent_births"] for r in runs) / n_runs
            ),
            "mean_final_type0_agents": float(
                sum(r["final_type0_agents"] for r in runs) / n_runs
            ),
            "mean_final_type1_agents": float(
                sum(r["final_type1_agents"] for r in runs) / n_runs
            ),
        }

    root = Path(__file__).resolve().parents[2]
    all_runs = list(part_a_records.values()) + [
        r for cond in PART_B_CONDITIONS for r in part_b_summary[cond]["runs"]
    ]
    summary = {
        "diagnostic": "Diagnostic 15: Minimal 2-Resource Cross-Feeding & Multi-Lineage Coexistence",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "total_runs": len(all_runs),
        "completed_runs": sum(r["status"] == "completed" for r in all_runs),
        "all_replays_matched": (
            len(all_runs) > 0
            and all(
                r["status"] == "completed" and r["replay_exact_match"] is True
                for r in all_runs
            )
            if verify_replay
            else None
        ),
        "max_resource_conservation_error": max(
            (r["max_resource_conservation_error"] for r in all_runs), default=0.0
        ),
        "max_cell_energy_conservation_error": max(
            (r["max_cell_energy_conservation_error"] for r in all_runs), default=0.0
        ),
        "part_a": part_a_records,
        "part_b": part_b_summary,
    }
    _write_json(out_path / "summary.json", summary)

    if all(part_a_records[c]["status"] == "completed" for c in PART_A_CONDITIONS):
        _plot_part_a(out_path, part_a_records)
        _plot_spatial_snapshot(out_path, part_a_records, cfg)
    if all(
        part_b_summary[c]["completed_count"] == len(cfg.seeds)
        for c in PART_B_CONDITIONS
    ):
        _plot_part_b(out_path, part_b_summary)

    return summary


def save_crossfeeding_gif(
    out_dir: str | Path,
    config: CrossFeedingConfig | None = None,
    *,
    frame_stride: int = 2,
    fps: int = 12,
    filename: str = "crossfeeding_animation.gif",
) -> Path | None:
    """Render a 3-panel Part A cross-feeding animation (Resource B heatmap + T0/T1 cells)."""
    cfg = CrossFeedingConfig() if config is None else config
    if (
        not isinstance(frame_stride, Integral)
        or isinstance(frame_stride, bool)
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer")
    out_path = Path(out_dir)
    ensure_dir(out_path)
    gif_path = out_path / filename
    if gif_path.exists():
        raise FileExistsError(f"refusing to overwrite existing GIF: {gif_path}")

    summary_path = out_path / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        part_a = saved.get("part_a", {})
        if any(
            part_a.get(c, {}).get("status") != "completed"
            for c in PART_A_CONDITIONS
        ):
            return None

    founder = energy_gated_sensing_genome()
    res_on = cfg.make_resource_config(excretion_fraction=cfg.excretion_fraction)
    cost_cfg = cfg.make_cost_config()
    death_cfg = cfg.make_death_config()

    frames_by_cond: dict[str, list[dict]] = {}
    extinct_at: dict[str, int | None] = {}
    deadline = time.monotonic() + float(cfg.timeout_seconds) * 3.0

    for cond in PART_A_CONDITIONS:
        if cond == "type1_alone":
            extra = {
                "initial_metabolism_type": 1,
                "second_genome": None,
                "founder_positions": None,
                "second_metabolism_type": None,
            }
        elif cond == "type0_alone":
            extra = {
                "initial_metabolism_type": 0,
                "second_genome": None,
                "founder_positions": None,
                "second_metabolism_type": None,
            }
        else:
            extra = {
                "initial_metabolism_type": 0,
                "second_genome": founder,
                "founder_positions": cfg.part_a_founder_positions,
                "second_metabolism_type": 1,
            }
        world = SharedLifecycleWorld(
            founder.copy() if extra["second_genome"] is None else founder,
            seed=0,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            resource_config=res_on,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            **extra,
        )
        frames: list[dict] = [world.snapshot()]
        ext_interval: int | None = None
        for step_idx in range(cfg.part_a_steps):
            world.step(deadline=deadline)
            if ext_interval is None and world.extinct:
                ext_interval = step_idx
            if (step_idx + 1) % frame_stride == 0 or step_idx == cfg.part_a_steps - 1:
                frames.append(world.snapshot())
        frames_by_cond[cond] = frames
        extinct_at[cond] = ext_interval

    n_frames = len(frames_by_cond[PART_A_CONDITIONS[0]])
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7))
    titles = {
        "type1_alone": "Type 1 alone (A only, B=0)",
        "type0_alone": "Type 0 alone (excretes B)",
        "coculture_crossfeeding": "Coculture (A -> T0 -> B -> T1)",
    }

    def _render(frame_idx: int) -> None:
        step_t = frames_by_cond[PART_A_CONDITIONS[0]][frame_idx]["time"]
        for ax, cond in zip(axes, PART_A_CONDITIONS):
            ax.clear()
            snap = frames_by_cond[cond][frame_idx]
            n_t0 = sum(
                1 for a in snap["agents"] if int(a.get("metabolism_type", 0)) == 0
            )
            n_t1 = sum(
                1 for a in snap["agents"] if int(a.get("metabolism_type", 0)) == 1
            )
            tot_b = float(snap["resources"]["total_byproduct"])
            ext_i = extinct_at[cond]
            if snap["extinct"] and ext_i is not None:
                stat = f"extinct@{ext_i} | B={tot_b:.1f}"
            else:
                stat = f"T0={n_t0} T1={n_t1} | B={tot_b:.1f}"
            _draw_spatial_panel(
                ax,
                snap,
                title=f"{titles[cond]}\n{stat}",
                bp_cap=cfg.byproduct_capacity,
                show_cbar=False,
            )
        fig.suptitle(
            f"Diagnostic 15 Part A Cross-Feeding (t={step_t}, heatmap=Resource B)",
            fontsize=11.5,
        )

    anim = animation.FuncAnimation(
        fig, _render, frames=n_frames, interval=max(1, int(1000 / fps))
    )
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=110)
    plt.close(fig)
    return gif_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostic 15 minimal 2-resource cross-feeding experiment"
    )
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--part-a-steps", type=int, default=300)
    parser.add_argument("--part-b-steps", type=int, default=300)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--save-gif", action="store_true")
    parser.add_argument("--gif-only", action="store_true")
    parser.add_argument("--gif-stride", type=int, default=2)
    args = parser.parse_args()

    cfg = CrossFeedingConfig(
        part_a_steps=args.part_a_steps,
        part_b_steps=args.part_b_steps,
        timeout_seconds=args.timeout_seconds,
        seeds=tuple(args.seeds),
    )
    if args.gif_only:
        gif_path = save_crossfeeding_gif(
            args.out, cfg, frame_stride=args.gif_stride
        )
        if gif_path is None:
            print("Skipped GIF generation because one or more Part A runs failed.")
            raise SystemExit(1)
        print(f"Saved GIF: {gif_path}")
        return

    summary = run_crossfeeding_suite(
        args.out, config=cfg, verify_replay=not args.no_replay
    )
    if args.save_gif:
        save_crossfeeding_gif(args.out, cfg, frame_stride=args.gif_stride)
    print(
        f"Completed {summary['completed_runs']}/{summary['total_runs']} runs "
        f"(all_replays_matched={summary['all_replays_matched']}, "
        f"max_res_err={summary['max_resource_conservation_error']:.3e}, "
        f"max_cell_err={summary['max_cell_energy_conservation_error']:.3e})"
    )
    if (
        summary["completed_runs"] != summary["total_runs"]
        or summary["all_replays_matched"] is False
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
