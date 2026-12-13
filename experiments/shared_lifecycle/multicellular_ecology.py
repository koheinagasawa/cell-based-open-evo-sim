"""Shared-environment comparison of bonded multicellular vs unicellular founders."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    minimal_reproducer_genome,
    run_single_ecology,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


def make_checkerboard_regen_map(
    width: int, height: int, *, rich: float, poor: float
) -> tuple[tuple[float, ...], ...]:
    """Build a deterministic checkerboard regeneration map (center (4,4) on 9x9 is rich)."""
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 1:
        raise ValueError("width must be a positive integer")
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
    return tuple(
        tuple(float(rich if (ix + iy) % 2 == 0 else poor) for ix in range(int(width)))
        for iy in range(int(height))
    )


def minimal_multicellular_reproducer_genome() -> CPPNGenome:
    """Hand-built 18->11 diagnostic multicellular founder (mechanism/ecology test, not evolved).

    Extends minimal_reproducer_genome() with a minimal bonded-dimer growth rule using
    the existing 18 inputs:
    - bud_gate (node 22) = 1.0 - 1.0 * mask[0] (input 14): a lone cell (0 bonds) buds
      one bonded partner, and both cells stop budding once bonded (mask[0] == 1).
    - bud direction (nodes 23, 24) rotates 90 degrees offset from reproduce direction so
      bud and reproduce do not collide along the same ray.
    - reproduce_gate and rotating direction match minimal_reproducer_genome().
    """
    nodes = (
        NodeGene(18, "tanh", 0.5),       # state[0]
        NodeGene(19, "tanh", 0.0),       # state[1]
        NodeGene(20, "identity", 0.0),   # state[2]
        NodeGene(21, "identity", 0.0),   # state[3]
        NodeGene(22, "identity", 1.0),   # bud_gate (1 - mask[0] -> stops at degree >= 1)
        NodeGene(23, "identity", -0.05), # bud_dx
        NodeGene(24, "identity", 0.05),  # bud_dy
        NodeGene(25, "tanh", 0.0),       # contraction
        NodeGene(26, "identity", 1.0),   # reproduce_gate (on)
        NodeGene(27, "identity", 0.05),  # reproduce_dx
        NodeGene(28, "identity", 0.05),  # reproduce_dy
    )
    connections = (
        # 2D state rotation on (state[0], state[1]) -> inputs 2 and 3
        ConnectionGene(2, 18, 0.6),
        ConnectionGene(3, 18, -0.9),
        ConnectionGene(2, 19, 0.9),
        ConnectionGene(3, 19, 0.6),
        # Stop budding once the cell has at least one physical bond (input 14 = mask[0])
        ConnectionGene(14, 22, -1.0),
        # Bud direction rotated 90 degrees from reproduce direction
        ConnectionGene(3, 23, -1.0),
        ConnectionGene(2, 24, 1.0),
        # Contraction wired to state for parity with minimal_reproducer_genome
        ConnectionGene(2, 25, 0.2),
        # Reproduce direction driven by rotating state[0..1]
        ConnectionGene(2, 27, 1.0),
        ConnectionGene(3, 28, 1.0),
    )
    return CPPNGenome(18, 11, nodes, connections, tuple(range(18, 29)))


@dataclass(frozen=True)
class MulticellularEcologyConfig:
    """Fixed budget and environment specification for bonded multicellular ecology comparison."""

    control_steps: int = 200
    timeout_seconds: float = 120.0
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 8.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 4.0
    uniform_regen: float = 0.5
    rich_regen: float = 0.9
    poor_regen: float = 0.1
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    bond_energy_transfer_rate: float = 0.2
    seed: int = 0
    cost_config: EnergyCostConfig = field(
        default_factory=lambda: EnergyCostConfig(
            maintenance_cost=0.4,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        )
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
            not isinstance(self.timeout_seconds, Real)
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if (
            not isinstance(self.seed, Integral)
            or isinstance(self.seed, bool)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        if (
            not isinstance(self.bond_energy_transfer_rate, Real)
            or isinstance(self.bond_energy_transfer_rate, bool)
            or not math.isfinite(self.bond_energy_transfer_rate)
            or not 0.0 <= self.bond_energy_transfer_rate <= 0.25
        ):
            raise ValueError("bond_energy_transfer_rate must be within [0, 0.25]")
        for name in ("uniform_regen", "rich_regen", "poor_regen"):
            val = getattr(self, name)
            if (
                not isinstance(val, Real)
                or isinstance(val, bool)
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")

    def make_uniform_resource_config(self, regen: float | None = None) -> ResourceGridConfig:
        rate = self.uniform_regen if regen is None else float(regen)
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=rate,
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
        )

    def make_patchy_resource_config(self) -> ResourceGridConfig:
        rmap = make_checkerboard_regen_map(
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
            regen_per_interval=self.uniform_regen,
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            regen_map=rmap,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
        Path("experiments") / "shared_lifecycle" / "multicellular_ecology.py",
    )
    return {str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in paths}


def _plot_comparison(out_dir: Path, run_records: list[dict]) -> Path:
    styles = {
        "patchy_multicell_transfer": ("patchy + multicell + transfer", "#1f77b4", "-"),
        "patchy_multicell_no_transfer": ("patchy + multicell + no_transfer", "#ff7f0e", "--"),
        "patchy_unicell_transfer": ("patchy + unicell + transfer", "#2ca02c", ":"),
        "uniform_multicell_transfer": ("uniform + multicell + transfer", "#9467bd", "-"),
        "uniform_unicell_no_transfer": ("uniform + unicell + no_transfer", "#d62728", "--"),
        "no_regen_multicell_transfer": ("no_regen + multicell + transfer", "#7f7f7f", "-."),
    }
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 13.0), sharex=True)
    for rec in run_records:
        cond = rec["condition"]
        if cond not in styles:
            continue
        npz_path = Path(rec["out_dir"]) / "metrics.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        t = data["control_interval"]
        if len(t) == 0:
            continue
        label, color, style = styles[cond]
        if rec["extinct"]:
            label += f" [ext t={rec['extinction_interval']}]"
        axes[0].plot(t, data["active_agents"], label=label, color=color, linestyle=style)
        axes[1].plot(t, data["cells"], label=label, color=color, linestyle=style)
        axes[2].plot(t, data["mean_cells_per_agent"], label=label, color=color, linestyle=style)
        axes[3].plot(t, data["cumulative_agent_births"], label=label, color=color, linestyle=style)

    axes[0].set_ylabel("Active Agents")
    axes[0].set_title("Bonded Multicellular vs Unicellular Ecology (No External Selection)")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Total Cells")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel("Mean Cells / Agent")
    axes[2].grid(True, alpha=0.3)

    axes[3].set_ylabel("Cumulative Agent Births")
    axes[3].set_xlabel("Control Interval")
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "multicellular_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_final_spatial(out_dir: Path, run_records: list[dict]) -> Path:
    by_cond = {rec["condition"]: rec for rec in run_records}
    panel_specs = [
        ("patchy_multicell_transfer", "patchy + multicell + transfer"),
        ("patchy_multicell_no_transfer", "patchy + multicell + no_transfer"),
        ("patchy_unicell_transfer", "patchy + unicell + transfer"),
        ("uniform_multicell_transfer", "uniform + multicell + transfer"),
        ("uniform_unicell_no_transfer", "uniform + unicell + no_transfer"),
        ("no_regen_multicell_transfer", "no_regen + multicell + transfer"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0))
    for ax, (cond, title) in zip(axes.ravel(), panel_specs):
        rec = by_cond.get(cond)
        if rec is None:
            ax.set_visible(False)
            continue
        snap = json.loads(
            (Path(rec["out_dir"]) / "final_snapshot.json").read_text(encoding="utf-8")
        )
        res = snap["resources"]
        amounts = np.asarray(res["amounts"], dtype=float)
        ox, oy = float(res["origin"][0]), float(res["origin"][1])
        cs = float(res["cell_size"])
        x_max = ox + res["width"] * cs
        y_max = oy + res["height"] * cs
        extent = [ox, x_max, oy, y_max]
        ax.imshow(
            amounts,
            origin="lower",
            extent=extent,
            vmin=0.0,
            vmax=max(float(res["capacity"]), 1e-6),
            cmap="YlGn",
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
        off_grid = 0
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            for x, y in zip(xs, ys):
                if not (ox <= x < x_max and oy <= y < y_max):
                    off_grid += 1
            xlim_lo = min(xlim_lo, min(xs) - 0.5)
            xlim_hi = max(xlim_hi, max(xs) + 0.5)
            ylim_lo = min(ylim_lo, min(ys) - 0.5)
            ylim_hi = max(ylim_hi, max(ys) + 0.5)
            gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2)
            sc = ax.scatter(
                xs,
                ys,
                c=gens,
                cmap="viridis",
                s=40,
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Gen")
        else:
            ax.text(
                0.5,
                0.5,
                "EXTINCT",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="crimson",
            )
        off_note = f", off={off_grid}" if off_grid else ""
        ax.set_title(
            f"{title}\n"
            f"cells={rec['final_cells']}{off_note}, agents={rec['final_active_agents']}, "
            f"bonds={len(snap['bonds'])}, gen={rec['max_generation']}",
            fontsize=8,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle("Final Spatial Resource, Agents, and Physical Bonds", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_multicellular_ecology_suite(
    out_dir: str | Path,
    *,
    config: MulticellularEcologyConfig | None = None,
) -> dict:
    """Run all 6 bonded-multicellular vs unicellular conditions with replay checks."""
    cfg = MulticellularEcologyConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    unicell = minimal_reproducer_genome()
    multicell = minimal_multicellular_reproducer_genome()
    patchy_res = cfg.make_patchy_resource_config()
    uniform_res = cfg.make_uniform_resource_config()
    no_regen_res = cfg.make_uniform_resource_config(regen=0.0)

    purpose = (
        "Long-term branch diagnostic: compare bonded multicellular vs unicellular founders "
        "under conservative PhysicalBond energy transfer and patchy vs uniform finite resources "
        "(mechanism/ecology comparison, not proof of de-novo multicellular evolution or OEE)"
    )

    specs = [
        (
            "patchy_multicell_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            patchy_res,
            cfg.bond_energy_transfer_rate,
        ),
        (
            "patchy_multicell_no_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            patchy_res,
            0.0,
        ),
        (
            "patchy_unicell_transfer",
            unicell,
            "minimal_reproducer",
            patchy_res,
            cfg.bond_energy_transfer_rate,
        ),
        (
            "uniform_multicell_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            uniform_res,
            cfg.bond_energy_transfer_rate,
        ),
        (
            "uniform_unicell_no_transfer",
            unicell,
            "minimal_reproducer",
            uniform_res,
            0.0,
        ),
        (
            "no_regen_multicell_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            no_regen_res,
            cfg.bond_energy_transfer_rate,
        ),
    ]

    records: list[dict] = []
    for cond, founder, founder_kind, res_cfg, transfer_rate in specs:
        rec = run_single_ecology(
            condition=cond,
            seed=cfg.seed,
            genome=founder,
            founder_kind=founder_kind,
            resource_config=res_cfg,
            cost_config=cfg.cost_config,
            death_config=cfg.death_config,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.control_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=out_path / f"{cond}_seed{cfg.seed}",
            verify_replay=True,
            bond_energy_transfer_rate=transfer_rate,
            purpose=purpose,
        )
        records.append(rec)

    comparison_plot = _plot_comparison(out_path, records)
    spatial_plot = _plot_final_spatial(out_path, records)
    root = Path(__file__).resolve().parents[2]
    failed_runs = [r for r in records if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    replayed = [r for r in records if r["replay_exact_match"] is not None]
    summary = {
        "experiment": "multicellular_bond_transfer_ecology",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": bool(replayed) and all(r["replay_exact_match"] for r in replayed),
        "plots": {
            "multicellular_comparison": str(comparison_plot),
            "final_spatial_snapshots": str(spatial_plot),
        },
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run bonded multicellular vs unicellular finite ecology comparison."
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
        default=200,
        help="Number of control intervals per run (default: 200).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Operational wall-clock timeout per run in seconds (default: 120).",
    )
    parser.add_argument(
        "--transfer-rate",
        type=float,
        default=0.2,
        help="Bond energy transfer rate k in [0, 0.25] (default: 0.2).",
    )
    args = parser.parse_args(argv)
    cfg = MulticellularEcologyConfig(
        control_steps=args.control_steps,
        timeout_seconds=args.timeout_seconds,
        bond_energy_transfer_rate=args.transfer_rate,
    )
    summary = run_multicellular_ecology_suite(args.out_dir, config=cfg)
    for rec in summary["runs"]:
        print(
            f"{rec['condition']:30s} status={rec['status']} "
            f"extinct={str(rec['extinct']):5s} births={rec['agent_births']:3d} "
            f"deaths={rec['agent_deaths']:3d} buds={rec['buds']:3d} "
            f"gen={rec['max_generation']:2d} final_cells={rec['final_cells']:2d} "
            f"final_agents={rec['final_active_agents']:2d} "
            f"mean_c/a={rec['mean_cells_per_agent_final']:.2f} "
            f"intake={rec['cumulative_intake']:.1f} "
            f"xfer={rec['cumulative_bond_energy_transferred']:.1f}"
        )
    return 0 if summary["all_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
