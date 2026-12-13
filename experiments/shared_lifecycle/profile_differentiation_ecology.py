"""Shared-environment comparison of Profile 0 (germline) vs Profile 1 (soma) role differentiation."""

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
from experiments.shared_lifecycle.multicellular_ecology import (
    make_checkerboard_regen_map,
    minimal_multicellular_reproducer_genome,
)
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
)


@dataclass(frozen=True)
class ProfileDifferentiationConfig:
    """Fixed budget and parameters for germline (Profile 0) vs soma (Profile 1) comparison."""

    control_steps: int = 200
    timeout_seconds: float = 120.0
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 8.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 4.0
    rich_regen: float = 0.9
    poor_regen: float = 0.1
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    bond_energy_transfer_rate: float = 0.2
    germline_maintenance_cost: float = 0.4
    soma_maintenance_cost: float = 0.25
    seed: int = 0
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
        for name in (
            "rich_regen",
            "poor_regen",
            "germline_maintenance_cost",
            "soma_maintenance_cost",
        ):
            val = getattr(self, name)
            if (
                not isinstance(val, Real)
                or isinstance(val, bool)
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")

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
            regen_per_interval=0.5 * (self.rich_regen + self.poor_regen),
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
            regen_map=rmap,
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
        Path("experiments") / "shared_lifecycle" / "profile_differentiation_ecology.py",
    )
    return {str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in paths}


def _plot_comparison(out_dir: Path, run_records: list[dict]) -> Path:
    styles = {
        "omnipotent_multicell_transfer": ("omnipotent multicell (k=0.2)", "#1f77b4", "-"),
        "soma_interp_only_transfer": ("soma interp-only (m=0.4, k=0.2)", "#ff7f0e", "-"),
        "soma_lower_maint_transfer": ("soma lower-maint (m=0.25, k=0.2)", "#2ca02c", "-"),
        "soma_interp_no_transfer": ("soma interp-only (m=0.4, k=0.0)", "#ff7f0e", "--"),
        "soma_lower_maint_no_transfer": ("soma lower-maint (m=0.25, k=0.0)", "#2ca02c", "--"),
        "unicell_baseline_transfer": ("unicell baseline (k=0.2)", "#d62728", ":"),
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
        axes[2].plot(t, data["cumulative_agent_births"], label=label, color=color, linestyle=style)
        axes[3].plot(t, data["agents_without_profile0"], label=label, color=color, linestyle=style)

    axes[0].set_ylabel("Active Agents")
    axes[0].set_title(
        "Profile Role Differentiation (Germline P0 vs Soma P1) on Patchy Finite Grid"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Total Cells")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel("Cumulative Agent Births")
    axes[2].grid(True, alpha=0.3)

    axes[3].set_ylabel("Agents Without P0 (Sterile if P1-only)")
    axes[3].set_xlabel("Control Interval")
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "profile_differentiation_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_final_spatial(out_dir: Path, run_records: list[dict]) -> Path:
    by_cond = {rec["condition"]: rec for rec in run_records}
    panel_specs = [
        ("omnipotent_multicell_transfer", "omnipotent multicell (k=0.2)"),
        ("soma_interp_only_transfer", "soma interp-only (m=0.4, k=0.2)"),
        ("soma_lower_maint_transfer", "soma lower-maint (m=0.25, k=0.2)"),
        ("soma_interp_no_transfer", "soma interp-only (m=0.4, k=0.0)"),
        ("soma_lower_maint_no_transfer", "soma lower-maint (m=0.25, k=0.0)"),
        ("unicell_baseline_transfer", "unicell baseline (k=0.2)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2))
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
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.3, zorder=2)

            p0_cells = [c for c in cells if c["profile"] == 0]
            p1_cells = [c for c in cells if c["profile"] == 1]
            all_gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            vmin_g, vmax_g = min(all_gens), max(max(all_gens), 1)
            sc = None
            for subset, marker in ((p0_cells, "o"), (p1_cells, "s")):
                if not subset:
                    continue
                xs = [float(c["position"][0]) for c in subset]
                ys = [float(c["position"][1]) for c in subset]
                gens = [gen_by_agent.get(c["agent_id"], 0) for c in subset]
                sc = ax.scatter(
                    xs,
                    ys,
                    c=gens,
                    cmap="viridis",
                    vmin=vmin_g,
                    vmax=vmax_g,
                    marker=marker,
                    s=44,
                    edgecolors="black",
                    linewidths=0.6,
                    zorder=3,
                )
            for c in cells:
                x, y = float(c["position"][0]), float(c["position"][1])
                if not (ox <= x < x_max and oy <= y < y_max):
                    off_grid += 1
                xlim_lo = min(xlim_lo, x - 0.5)
                xlim_hi = max(xlim_hi, x + 0.5)
                ylim_lo = min(ylim_lo, y - 0.5)
                ylim_hi = max(ylim_hi, y + 0.5)
            if sc is not None:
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
            f"P0={rec['final_profile0_cells']}, P1={rec['final_profile1_cells']}{off_note}, "
            f"agents={rec['final_active_agents']} (noP0={rec['final_agents_without_profile0']}), "
            f"gen={rec['max_generation']}",
            fontsize=7.8,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle(
        "Final Spatial Distribution (Circle = Profile 0 Germline, Square = Profile 1 Soma)",
        fontsize=11.5,
    )
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_profile_differentiation_suite(
    out_dir: str | Path,
    *,
    config: ProfileDifferentiationConfig | None = None,
) -> dict:
    """Run all 6 germline-vs-soma role differentiation conditions with replay checks."""
    cfg = ProfileDifferentiationConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    unicell = minimal_reproducer_genome()
    multicell = minimal_multicellular_reproducer_genome()
    patchy_res = cfg.make_patchy_resource_config()
    uniform_maint_cost = cfg.make_cost_config(lower_soma_maintenance=False)
    lower_soma_cost = cfg.make_cost_config(lower_soma_maintenance=True)

    purpose = (
        "Long-term branch diagnostic: compare omnipotent multicellular vs Profile 0 germline / "
        "Profile 1 non-reproductive soma differentiation (separating pure Interpreter restriction "
        "from Profile maintenance cost trade-off) on a patchy finite grid "
        "(mechanism/ecology comparison, not proof of evolved differentiation or OEE)"
    )

    specs = [
        (
            "omnipotent_multicell_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            uniform_maint_cost,
            cfg.bond_energy_transfer_rate,
            0,
            True,
        ),
        (
            "soma_interp_only_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            uniform_maint_cost,
            cfg.bond_energy_transfer_rate,
            1,
            False,
        ),
        (
            "soma_lower_maint_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            lower_soma_cost,
            cfg.bond_energy_transfer_rate,
            1,
            False,
        ),
        (
            "soma_interp_no_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            uniform_maint_cost,
            0.0,
            1,
            False,
        ),
        (
            "soma_lower_maint_no_transfer",
            multicell,
            "minimal_multicellular_reproducer",
            lower_soma_cost,
            0.0,
            1,
            False,
        ),
        (
            "unicell_baseline_transfer",
            unicell,
            "minimal_reproducer",
            uniform_maint_cost,
            cfg.bond_energy_transfer_rate,
            0,
            True,
        ),
    ]

    records: list[dict] = []
    for (
        cond,
        founder,
        founder_kind,
        cost_cfg,
        transfer_rate,
        birth_profile,
        p1_repro,
    ) in specs:
        rec = run_single_ecology(
            condition=cond,
            seed=cfg.seed,
            genome=founder,
            founder_kind=founder_kind,
            resource_config=patchy_res,
            cost_config=cost_cfg,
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
            birth_profile=birth_profile,
            profile_one_reproduce_enabled=p1_repro,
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
        "experiment": "profile_differentiation_ecology",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "replayed_run_count": len(replayed),
        "all_replays_matched": bool(replayed) and all(r["replay_exact_match"] for r in replayed),
        "plots": {
            "profile_differentiation_comparison": str(comparison_plot),
            "final_spatial_snapshots": str(spatial_plot),
        },
        "runs": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Profile 0 germline vs Profile 1 soma differentiation ecology comparison."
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
    parser.add_argument(
        "--soma-maintenance",
        type=float,
        default=0.25,
        help="Profile 1 somatic maintenance cost in the specialized-cost condition (default: 0.25).",
    )
    args = parser.parse_args(argv)
    cfg = ProfileDifferentiationConfig(
        control_steps=args.control_steps,
        timeout_seconds=args.timeout_seconds,
        bond_energy_transfer_rate=args.transfer_rate,
        soma_maintenance_cost=args.soma_maintenance,
    )
    summary = run_profile_differentiation_suite(args.out_dir, config=cfg)
    for rec in summary["runs"]:
        print(
            f"{rec['condition']:30s} status={rec['status']} "
            f"births={rec['agent_births']:3d} deaths={rec['agent_deaths']:3d} "
            f"buds={rec['buds']:3d} c_deaths={rec['cell_deaths']:3d} "
            f"gen={rec['max_generation']:2d} P0/P1={rec['final_profile0_cells']:2d}/{rec['final_profile1_cells']:2d} "
            f"agents={rec['final_active_agents']:2d}(noP0={rec['final_agents_without_profile0']}) "
            f"intake={rec['cumulative_intake']:.1f} xfer={rec['cumulative_bond_energy_transferred']:.1f}"
        )
    return 0 if summary["all_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
