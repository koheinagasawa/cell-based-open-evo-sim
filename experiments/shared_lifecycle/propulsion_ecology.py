"""2D medium propulsion physics integrated into SharedLifecycleWorld (Diagnostic 11).

Separates:
- Part A (hand-built mechanism verification, not evolved): single seed cell develops
  into a 3-cell chain and swims from a poor zone into a rich patch purely via CPPN
  contraction under propulsion drag vs isotropic drag vs drive_off (+ half-step dt=0.005).
- Part B (descriptive autonomous evolution comparison, 5 seeds): flipping half-plane
  22-input sensing ecology comparing propulsion drag vs isotropic drag.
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
from simulation.physics.inertial import InertialPhysicsConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def make_foraging_patch_map(
    width: int,
    height: int,
    *,
    rich_from_col: int,
    rich: float,
    poor: float,
) -> tuple[tuple[float, ...], ...]:
    """Build a static 2D resource regeneration map with rich columns ix >= rich_from_col."""
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 2:
        raise ValueError("width must be an integer >= 2")
    if not isinstance(height, Integral) or isinstance(height, bool) or height < 1:
        raise ValueError("height must be a positive integer")
    if (
        not isinstance(rich_from_col, Integral)
        or isinstance(rich_from_col, bool)
        or not 1 <= rich_from_col < width
    ):
        raise ValueError("rich_from_col must be an integer in [1, width - 1]")
    for name, val in (("rich", rich), ("poor", poor)):
        if (
            not isinstance(val, Real)
            or isinstance(val, bool)
            or not math.isfinite(val)
            or val < 0.0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    row = tuple(
        float(rich) if ix >= int(rich_from_col) else float(poor)
        for ix in range(int(width))
    )
    return tuple(row for _ in range(int(height)))


def swimmer_forager_genome() -> CPPNGenome:
    """Hand-built 22->11 pure CPPN swimmer (mechanism verification, not evolved).

    From a single seed cell at (0, 0), develops an exact 3-cell chain A(0,0)-B(1,0)-C(2,0)
    along +x via hidden node 33 (h_b = gaussian(2*dev_x - 2)), then drives a time-asymmetric
    contraction wave exclusively on tip cell C (dev_x=2) while holding A and B at 0.0 so
    staggered birth phase offsets never cancel the stroke. Reproduction is disabled to
    isolate pure bodily swimming from growth/separation locomotion.
    """
    nodes = (
        NodeGene(22, "tanh", 0.08),      # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 1.0),   # bud_gate = 1 - mask[0] + h_b - mask[1]
        NodeGene(27, "identity", 1.0),   # bud_dx (+x)
        NodeGene(28, "identity", 0.0),   # bud_dy
        NodeGene(29, "identity", 1.0),   # contraction = h_c + 1.0 - g_c
        NodeGene(30, "identity", 0.0),   # reproduce_gate (disabled for pure swim isolation)
        NodeGene(31, "identity", 1.0),   # reproduce_dx
        NodeGene(32, "identity", 0.0),   # reproduce_dy
        NodeGene(33, "gaussian", -2.0),  # h_b: ~1 at B (dev_x=1), ~0 at A(0) & C(2)
        NodeGene(34, "gaussian", 0.0),   # h_2nd: 2nd harmonic from state[0] + state[1]
        NodeGene(35, "gaussian", -4.0),  # g_c: ~1 at C (dev_x=2), ~0 at A(0) & B(1)
        NodeGene(36, "tanh", -9.0),      # h_c: -1 at A & B; asymmetric wave at C
    )
    connections = (
        # Limit-cycle 2D state oscillator on (state[0], state[1])
        ConnectionGene(2, 22, 0.80),
        ConnectionGene(3, 22, -0.90),
        ConnectionGene(2, 23, 0.90),
        ConnectionGene(3, 23, 0.80),
        # Exact 3-cell chain budding along +x
        ConnectionGene(0, 33, 2.0),
        ConnectionGene(14, 26, -1.0),
        ConnectionGene(33, 26, 1.0),
        ConnectionGene(15, 26, -1.0),
        # Time-asymmetric 2nd harmonic + tip-only gating
        ConnectionGene(2, 34, 2.0),
        ConnectionGene(3, 34, 2.0),
        ConnectionGene(0, 35, 2.0),
        ConnectionGene(2, 36, 2.5),
        ConnectionGene(34, 36, 3.5),
        ConnectionGene(35, 36, 8.0),
        ConnectionGene(36, 29, 1.0),
        ConnectionGene(35, 29, -1.0),
    )
    return CPPNGenome(22, 11, nodes, connections, tuple(range(22, 33)))


@dataclass(frozen=True)
class PropulsionEcologyConfig:
    """Fixed budgets and verified safe swim-capable physics parameters for Diagnostic 11."""

    mechanism_steps: int = 300
    evolution_steps: int = 300
    timeout_seconds: float = 120.0
    max_cells: int = 64

    # Safe swim-capable medium regime (verified worst-case resonance safe for both prop & iso)
    drag: float = 0.8
    spring_stiffness: float = 15.0
    repulsion_stiffness: float = 150.0
    max_strain: float = 0.25
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    bond_normal_drag: float = 4.0
    quadratic_drag: float = 10.0

    # Part A: hand-built foraging swim mechanism parameters
    foraging_width: int = 9
    foraging_height: int = 9
    foraging_cell_size: float = 0.9
    foraging_rich_from_col: int = 7  # x >= 2.25 for width=9, cell_size=0.9
    foraging_rich_regen: float = 0.6
    foraging_capacity: float = 2.0
    foraging_max_intake: float = 1.5
    foraging_initial_energy: float = 16.0
    foraging_energy_max: float = 16.0
    foraging_maintenance_cost: float = 0.025
    foraging_contraction_cost_rate: float = 0.01

    # Part B: autonomous 22-input sensing evolution parameters (aligned with Diagnostic 10)
    evo_width: int = 9
    evo_height: int = 9
    evo_cell_size: float = 1.0
    evo_capacity: float = 2.0
    evo_rich_regen: float = 0.9
    evo_poor_regen: float = 0.0
    switch_interval: int = 40
    evo_max_intake: float = 1.5
    evo_initial_fill: float = 1.0
    evo_diffusion_rate: float = 0.10
    evo_initial_energy: float = 6.0
    evo_energy_max: float = 6.0
    evo_maintenance_cost: float = 0.4
    evo_contraction_cost_rate: float = 0.2
    evo_max_age: int = 40
    evo_corpse_return_fraction: float = 0.8

    bond_energy_transfer_rate: float = 0.2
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
        for name in ("mechanism_steps", "evolution_steps"):
            val = getattr(self, name)
            if (
                not isinstance(val, Integral)
                or isinstance(val, bool)
                or not 1 <= val <= 1000
            ):
                raise ValueError(f"{name} must be an integer in [1, 1000]")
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

    @property
    def foraging_rich_boundary_x(self) -> float:
        origin_x = -0.5 * self.foraging_width * self.foraging_cell_size
        return origin_x + self.foraging_rich_from_col * self.foraging_cell_size

    def make_propulsion_physics_config(
        self, *, dt: float = 0.01, max_cells: int | None = None
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=dt,
            drag=self.drag,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            bond_normal_drag=self.bond_normal_drag,
            quadratic_drag=self.quadratic_drag,
        )

    def make_isotropic_physics_config(
        self, *, dt: float = 0.01, max_cells: int | None = None
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=dt,
            drag=self.drag,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            bond_normal_drag=0.0,
            quadratic_drag=0.0,
        )

    def make_foraging_resource_config(self) -> ResourceGridConfig:
        pmap = make_foraging_patch_map(
            self.foraging_width,
            self.foraging_height,
            rich_from_col=self.foraging_rich_from_col,
            rich=self.foraging_rich_regen,
            poor=0.0,
        )
        return ResourceGridConfig(
            width=self.foraging_width,
            height=self.foraging_height,
            cell_size=self.foraging_cell_size,
            capacity=self.foraging_capacity,
            regen_per_interval=self.foraging_rich_regen,
            max_intake_per_cell=self.foraging_max_intake,
            initial_fill=0.0,
            regen_map=pmap,
            diffusion_rate=0.0,
        )

    def make_foraging_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.foraging_maintenance_cost,
            contraction_cost_rate=self.foraging_contraction_cost_rate,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        )

    def make_evolution_resource_config(self) -> ResourceGridConfig:
        p0, p1 = make_half_plane_regen_maps(
            self.evo_width,
            self.evo_height,
            rich=self.evo_rich_regen,
            poor=self.evo_poor_regen,
        )
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=0.5 * (self.evo_rich_regen + self.evo_poor_regen),
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=self.evo_initial_fill,
            regen_maps=(p0, p1),
            regen_switch_interval=self.switch_interval,
            diffusion_rate=self.evo_diffusion_rate,
        )

    def make_evolution_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.evo_maintenance_cost,
            contraction_cost_rate=self.evo_contraction_cost_rate,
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
        Path("experiments") / "shared_lifecycle" / "propulsion_ecology.py",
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
            "mean_cumulative_action_paid": (
                float(sum(r["cumulative_action_paid"] for r in completed) / n_comp)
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
            "mean_final_com_x": (
                float(sum(r["final_com_x"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_max_cell_x_observed": (
                float(sum(r["max_cell_x_observed"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_max_speed_observed": (
                float(sum(r["max_speed_observed"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_abs_contraction": (
                float(
                    sum(r["mean_abs_contraction_over_run"] for r in completed) / n_comp
                )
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


def _plot_foraging_mechanism(
    out_dir: Path, run_records: list[dict], *, rich_boundary_x: float
) -> Path:
    styles = {
        "swimmer_propulsion": ("propulsion (dt=0.01)", "#2ca02c", "-", 2.2),
        "swimmer_propulsion_half_dt": ("propulsion (dt=0.005)", "#17becf", "--", 1.8),
        "swimmer_isotropic": ("isotropic control (RFT=0, quad=0)", "#ff7f0e", "-", 2.0),
        "swimmer_drive_off": ("drive_off control (prop drag)", "#7f7f7f", ":", 2.0),
    }
    by_cond = {
        r["condition"]: r for r in run_records if r["condition"] in styles
    }

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 12.0), sharex=True)
    for cond, (label, color, style, lw) in styles.items():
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
            alive = data["cells"] > 0.0
            com_x = np.where(alive, data["mean_cell_x"], np.nan)
            max_x = np.where(alive, data["max_cell_x"], np.nan)
            energy = data["cell_energy"]
            intake = data["cumulative_intake"]
        status_lbl = (
            f"alive (intake={rec['cumulative_intake']:.1f})"
            if not rec["extinct"]
            else f"extinct t={rec['extinction_interval']}"
        )
        axes[0].plot(
            t, com_x, label=f"{label} — {status_lbl}", color=color, linestyle=style, linewidth=lw
        )
        axes[1].plot(t, max_x, color=color, linestyle=style, linewidth=lw)
        axes[2].plot(t, energy, color=color, linestyle=style, linewidth=lw)
        axes[3].plot(t, intake, color=color, linestyle=style, linewidth=lw)

    axes[1].axhline(
        rich_boundary_x,
        color="crimson",
        linestyle="--",
        linewidth=1.1,
        label=f"rich patch boundary (x={rich_boundary_x:.2f})",
    )
    axes[1].legend(loc="best", fontsize=8.5)
    for ax in axes:
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Body COM x")
    axes[0].set_title(
        "Part A: Foraging Swim Causal Test (Hand-Built Mechanism Verification, Not Evolved)"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5)
    axes[1].set_ylabel("Tip Max Cell x")
    axes[2].set_ylabel("Total Cell Energy")
    axes[3].set_ylabel("Cumulative Intake")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "foraging_mechanism.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_evolution_comparison(
    out_dir: Path,
    run_records: list[dict],
    *,
    switch_interval: int,
    evolution_steps: int,
) -> Path:
    styles = {
        "evolve_propulsion": ("evolve propulsion (RFT=4, quad=10)", "#1f77b4", "-"),
        "evolve_isotropic": ("evolve isotropic (RFT=0, quad=0)", "#7f7f7f", "--"),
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
        s_agents, s_cells, s_intake, s_ctrl = [], [], [], []
        t_ref = None
        for rec in completed:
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
                ctrl = np.where(cells > 0.0, data["mean_abs_contraction"], np.nan)
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                s_agents.append(agents)
                s_cells.append(cells)
                s_intake.append(intake)
                s_ctrl.append(ctrl)
            axes[0].plot(t, agents, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[1].plot(t, cells, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[2].plot(t, intake, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
            axes[3].plot(t, ctrl, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and s_agents:
            surv = sum(1 for r in completed if not r["extinct"])
            failed = len(runs) - len(completed)
            suffix = (
                f"{surv}/{len(completed)} alive"
                if failed == 0
                else f"{surv}/{len(completed)} alive, {failed} failed"
            )
            axes[0].plot(
                t_ref,
                np.mean(s_agents, axis=0),
                label=f"{label} ({suffix})",
                color=color,
                linestyle=style,
                linewidth=2.0,
            )
            axes[1].plot(t_ref, np.mean(s_cells, axis=0), color=color, linestyle=style, linewidth=2.0)
            axes[2].plot(t_ref, np.mean(s_intake, axis=0), color=color, linestyle=style, linewidth=2.0)
            ctrl_arr = np.asarray(s_ctrl, dtype=float)
            valid_ctrl = np.any(np.isfinite(ctrl_arr), axis=0)
            ctrl_mean = np.full(len(t_ref), np.nan, dtype=float)
            if np.any(valid_ctrl):
                ctrl_mean[valid_ctrl] = np.nanmean(ctrl_arr[:, valid_ctrl], axis=0)
            axes[3].plot(t_ref, ctrl_mean, color=color, linestyle=style, linewidth=2.0)

    for ax in axes:
        for flip_t in range(switch_interval, evolution_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents\n(bold=mean, faint=seeds)")
    axes[0].set_title(
        f"Part B: Descriptive 22-Input Evolution Comparison (Propulsion vs Isotropic, T={switch_interval})"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Mean |contraction|\n(alive seeds)")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "evolution_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_spatial_snapshots(out_dir: Path, run_records: list[dict]) -> Path:
    panels = [
        ("swimmer_propulsion", "Part A: swimmer propulsion (hand-built)"),
        ("swimmer_isotropic", "Part A: swimmer isotropic (hand-built)"),
        ("evolve_propulsion", "Part B: evolve propulsion (22-in)"),
        ("evolve_isotropic", "Part B: evolve isotropic (22-in)"),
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
        cells = snap["cells"]
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot(
                    [p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.4, zorder=2
                )
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            energies = [float(c["energy"]) for c in cells]
            sc = ax.scatter(
                xs,
                ys,
                c=energies,
                cmap="plasma",
                vmin=0.0,
                vmax=max(max(energies), 1.0),
                s=52,
                edgecolors="black",
                linewidths=0.7,
                zorder=3,
            )
            for x_pos, y_pos in zip(xs, ys):
                xlim_lo = min(xlim_lo, x_pos - 0.6)
                xlim_hi = max(xlim_hi, x_pos + 0.6)
                ylim_lo = min(ylim_lo, y_pos - 0.6)
                ylim_hi = max(ylim_hi, y_pos + 0.6)
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Cell Energy")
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
            f"intake={rec['cumulative_intake']:.1f}, max_x={rec['max_cell_x_observed']:.2f}",
            fontsize=8.3,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Final Spatial Distributions: Part A (Hand-Built Mechanism) & Part B (Evolution)",
        fontsize=11.5,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_foraging_swim_gif(
    out_path: str | Path,
    *,
    config: PropulsionEcologyConfig | None = None,
    frame_stride: int = 2,
    fps: int = 12,
) -> Path:
    """Render a synchronized 3-panel GIF of Part A foraging swim (hand-built, not evolved)."""
    if (
        not isinstance(frame_stride, Integral)
        or isinstance(frame_stride, bool)
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer")
    if not isinstance(fps, Integral) or isinstance(fps, bool) or fps < 1:
        raise ValueError("fps must be a positive integer")

    cfg = PropulsionEcologyConfig() if config is None else config
    genome = swimmer_forager_genome()
    res_cfg = cfg.make_foraging_resource_config()
    cost_cfg = cfg.make_foraging_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True, max_age=None, corpse_return_fraction=0.0
    )
    prop_cfg = cfg.make_propulsion_physics_config(dt=0.01)
    iso_cfg = cfg.make_isotropic_physics_config(dt=0.01)

    panel_specs = [
        ("swimmer_propulsion", "Propulsion (RFT=4, quad=10)", prop_cfg, False),
        ("swimmer_isotropic", "Isotropic Control (RFT=0, quad=0)", iso_cfg, False),
        ("swimmer_drive_off", "Drive-Off Control (Prop Drag)", prop_cfg, True),
    ]

    panel_runs = []
    for cond, label, phys_cfg, drive_off in panel_specs:
        world = SharedLifecycleWorld(
            genome.copy(),
            seed=0,
            physics_dt=phys_cfg.dt,
            physics_config=phys_cfg,
            drive_off=drive_off,
            initial_energy=cfg.foraging_initial_energy,
            energy_max=cfg.foraging_energy_max,
            max_cells=cfg.max_cells,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            zero_environment_inputs=False,
        )
        assert world.resource_grid is not None
        ox = float(world.resource_grid.origin_x)
        oy = float(world.resource_grid.origin_y)
        x_max = ox + res_cfg.width * res_cfg.cell_size
        y_max = oy + res_cfg.height * res_cfg.cell_size

        def capture(step_idx: int) -> dict:
            assert world.resource_grid is not None
            pos_by_id = {
                c.id: (float(c.position[0]), float(c.position[1]))
                for c in world.cells
            }
            xy = np.asarray(
                [(float(c.position[0]), float(c.position[1])) for c in world.cells],
                dtype=float,
            ).reshape(-1, 2)
            energies = np.asarray(
                [float(c.energy) for c in world.cells], dtype=float
            )
            bonds = [
                (pos_by_id[b.first], pos_by_id[b.second])
                for b in world.physics_solver.bonds
                if b.first in pos_by_id and b.second in pos_by_id
            ]
            com_x = float(np.mean(xy[:, 0])) if len(xy) else float("nan")
            max_x = float(np.max(xy[:, 0])) if len(xy) else float("nan")
            return {
                "interval": int(step_idx),
                "amounts": world.resource_grid.amounts.copy(),
                "xy": xy,
                "energies": energies,
                "bonds": bonds,
                "com_x": com_x,
                "max_x": max_x,
                "intake": float(world.cumulative_balance["intake"]),
                "extinct": world.extinct,
            }

        frames = [capture(0)]
        ext_t: int | None = None
        for step_idx in range(1, cfg.mechanism_steps + 1):
            world.step()
            if world.extinct and ext_t is None:
                ext_t = int(world.balance_history[-1]["control_interval"])
            if step_idx % frame_stride == 0 or step_idx == cfg.mechanism_steps:
                frames.append(capture(step_idx))
        panel_runs.append((cond, label, frames, ext_t, (ox, x_max, oy, y_max)))

    gif_path = Path(out_path)
    if gif_path.exists():
        raise FileExistsError(f"refusing to overwrite existing GIF: {gif_path}")
    ensure_dir(gif_path.parent)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    suptitle = fig.suptitle("", fontsize=11.5, fontweight="bold")
    rich_x = cfg.foraging_rich_boundary_x

    artists = []
    for ax, (_cond, label, frames, ext_t, (ox, x_max, oy, y_max)) in zip(
        axes, panel_runs
    ):
        im = ax.imshow(
            frames[0]["amounts"],
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlGn",
            vmin=0.0,
            vmax=float(cfg.foraging_capacity),
            aspect="equal",
        )
        ax.axvline(rich_x, color="crimson", linestyle="--", linewidth=1.2, alpha=0.8)
        bond_lc = LineCollection([], colors="black", linewidths=2.0, zorder=2)
        ax.add_collection(bond_lc)
        cell_sc = ax.scatter(
            [],
            [],
            s=110,
            c=[],
            cmap="plasma",
            vmin=0.0,
            vmax=float(cfg.foraging_energy_max),
            edgecolors="black",
            linewidths=0.9,
            zorder=3,
        )
        ext_text = ax.text(
            0.5,
            0.5,
            "",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="crimson",
            zorder=5,
        )
        title_obj = ax.set_title("", fontsize=8.8)
        ax.set_xlim(-1.0, x_max)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal")
        artists.append((label, frames, ext_t, im, bond_lc, cell_sc, ext_text, title_obj))

    fig.subplots_adjust(left=0.04, right=0.98, top=0.82, bottom=0.08, wspace=0.14)
    n_frames = len(panel_runs[0][2])

    def update(f_idx: int):
        interval = panel_runs[0][2][f_idx]["interval"]
        suptitle.set_text(
            f"Part A: Foraging Swim (Hand-Built Mechanism Verification, Not Evolved)  |  interval = {interval:3d} / {cfg.mechanism_steps}"
        )
        for label, frames, ext_t, im, bond_lc, cell_sc, ext_text, title_obj in artists:
            fr = frames[f_idx]
            im.set_data(fr["amounts"])
            bond_lc.set_segments(fr["bonds"])
            cell_sc.set_offsets(fr["xy"])
            cell_sc.set_array(fr["energies"])
            if fr["extinct"]:
                ext_text.set_text(
                    f"STARVED (t={ext_t})" if ext_t is not None else "STARVED"
                )
                title_obj.set_text(f"{label}\nintake={fr['intake']:.1f} (extinct)")
            else:
                ext_text.set_text("")
                title_obj.set_text(
                    f"{label}\nCOM_x={fr['com_x']:.2f}, tip_x={fr['max_x']:.2f}, intake={fr['intake']:.1f}"
                )
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=int(1000 / fps), blit=False
    )
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return gif_path


def run_propulsion_ecology_suite(
    out_dir: str | Path,
    *,
    config: PropulsionEcologyConfig | None = None,
    save_gif: bool = False,
) -> dict:
    """Execute Part A foraging swim mechanism proof and Part B 5-seed evolution comparison."""
    cfg = PropulsionEcologyConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)
    suite_start = time.monotonic()

    swimmer = swimmer_forager_genome()
    forage_res = cfg.make_foraging_resource_config()
    forage_cost = cfg.make_foraging_cost_config()
    forage_death = DeathConfig(
        kill_at_zero_energy=True, max_age=None, corpse_return_fraction=0.0
    )

    prop_cfg = cfg.make_propulsion_physics_config(dt=0.01)
    iso_cfg = cfg.make_isotropic_physics_config(dt=0.01)
    half_cfg = cfg.make_propulsion_physics_config(dt=0.005)

    part_a_purpose = (
        "Long-term branch diagnostic 11 Part A: hand-built mechanism verification (not evolved) "
        "testing whether opt-in 2D medium propulsion drag (shared RFT=4 + quadratic_drag=10 "
        "config; thrust on this 1D linear 3-cell chain comes solely from quadratic_drag since "
        "v_perp=0) enables a pure-CPPN 3-cell chain to swim from a poor zone into a rich patch "
        "and survive, vs isotropic and drive_off controls and dt=0.005 half-step check"
    )

    records: list[dict] = []
    part_a_specs = [
        ("swimmer_propulsion", prop_cfg, False),
        ("swimmer_isotropic", iso_cfg, False),
        ("swimmer_drive_off", prop_cfg, True),
        ("swimmer_propulsion_half_dt", half_cfg, False),
    ]
    for cond, phys_cfg, drive_off in part_a_specs:
        rec = run_single_ecology(
            condition=cond,
            seed=0,
            genome=swimmer,
            founder_kind="swimmer_forager_22",
            resource_config=forage_res,
            cost_config=forage_cost,
            death_config=forage_death,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.foraging_initial_energy,
            energy_max=cfg.foraging_energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.mechanism_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=out_path / f"{cond}_seed0",
            verify_replay=True,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            zero_environment_inputs=False,
            physics_config=phys_cfg,
            drive_off=drive_off,
            purpose=part_a_purpose,
        )
        records.append(rec)

    evo_founder = minimal_multicellular_sensing_founder_genome()
    evo_res = cfg.make_evolution_resource_config()
    evo_cost = cfg.make_evolution_cost_config()
    evo_death = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.evo_max_age,
        corpse_return_fraction=cfg.evo_corpse_return_fraction,
    )
    part_b_purpose = (
        "Long-term branch diagnostic 11 Part B: descriptive autonomous evolution comparison "
        "(22-input sensing, flipping half-plane gradient, 2D diffusion, corpse recycling, "
        "parameter + structural mutation) comparing propulsion drag vs isotropic drag "
        "(not a claim of spontaneous swimming evolution or OEE)"
    )

    for cond, phys_cfg in (
        ("evolve_propulsion", prop_cfg),
        ("evolve_isotropic", iso_cfg),
    ):
        for seed in cfg.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=evo_founder,
                founder_kind="minimal_multicellular_sensing_22",
                resource_config=evo_res,
                cost_config=evo_cost,
                death_config=evo_death,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                structural_mutation_config=cfg.structural_mutation_config,
                initial_energy=cfg.evo_initial_energy,
                energy_max=cfg.evo_energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.evolution_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=out_path / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                environment_sensing=True,
                zero_environment_inputs=False,
                physics_config=phys_cfg,
                drive_off=False,
                purpose=part_b_purpose,
            )
            records.append(rec)

    aggregates = _aggregate_by_condition(records)
    by_cond = {r["condition"]: r for r in records if r["condition"].startswith("swimmer_")}
    half_step_check: dict[str, object] = {}
    if (
        "swimmer_propulsion" in by_cond
        and "swimmer_propulsion_half_dt" in by_cond
        and by_cond["swimmer_propulsion"]["status"] == "completed"
        and by_cond["swimmer_propulsion_half_dt"]["status"] == "completed"
    ):
        r_dt = by_cond["swimmer_propulsion"]
        r_half = by_cond["swimmer_propulsion_half_dt"]
        half_step_check = {
            "both_survived": (not r_dt["extinct"]) and (not r_half["extinct"]),
            "dt_final_com_x": float(r_dt["final_com_x"]),
            "half_dt_final_com_x": float(r_half["final_com_x"]),
            "abs_final_com_x_diff": abs(
                float(r_dt["final_com_x"]) - float(r_half["final_com_x"])
            ),
            "dt_cumulative_intake": float(r_dt["cumulative_intake"]),
            "half_dt_cumulative_intake": float(r_half["cumulative_intake"]),
        }

    forage_plot = _plot_foraging_mechanism(
        out_path, records, rich_boundary_x=cfg.foraging_rich_boundary_x
    )
    evo_plot = _plot_evolution_comparison(
        out_path,
        records,
        switch_interval=cfg.switch_interval,
        evolution_steps=cfg.evolution_steps,
    )
    spatial_plot = _plot_spatial_snapshots(out_path, records)
    gif_plot = (
        save_foraging_swim_gif(out_path / "foraging_swim_animation.gif", config=cfg)
        if save_gif
        else None
    )

    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    plots_payload: dict[str, str] = {
        "foraging_mechanism": str(forage_plot),
        "evolution_comparison": str(evo_plot),
        "final_spatial_snapshots": str(spatial_plot),
    }
    if gif_plot is not None:
        plots_payload["foraging_swim_animation"] = str(gif_plot)

    total_elapsed = time.monotonic() - suite_start
    summary = {
        "experiment": "propulsion_ecology",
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
        "foraging_half_step_check": half_step_check,
        "plots": plots_payload,
        "condition_aggregates": aggregates,
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run 2D medium propulsion integration diagnostic (Part A foraging swim + Part B evolution)."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for experiment artifacts (must be empty or absent).",
    )
    parser.add_argument(
        "--mechanism-steps",
        type=int,
        default=300,
        help="Control intervals for Part A foraging swim mechanism runs (default: 300).",
    )
    parser.add_argument(
        "--evolution-steps",
        type=int,
        default=300,
        help="Control intervals for Part B autonomous evolution runs (default: 300).",
    )
    parser.add_argument(
        "--switch-interval",
        type=int,
        default=40,
        help="Half-plane flip interval for Part B evolution runs (default: 40).",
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
        help="Operational wall-clock timeout per run in seconds (default: 120).",
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Also render Part A 3-panel foraging swim GIF (foraging_swim_animation.gif).",
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Render only Part A 3-panel foraging swim GIF into --out-dir.",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = PropulsionEcologyConfig(
        mechanism_steps=args.mechanism_steps,
        evolution_steps=args.evolution_steps,
        switch_interval=args.switch_interval,
        seeds=seeds,
        timeout_seconds=args.timeout_seconds,
    )
    if args.gif_only:
        save_foraging_swim_gif(
            args.out_dir / "foraging_swim_animation.gif", config=cfg
        )
        return 0
    summary = run_propulsion_ecology_suite(
        args.out_dir, config=cfg, save_gif=args.save_gif
    )
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
