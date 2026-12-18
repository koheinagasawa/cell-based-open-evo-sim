"""Fixed-body 2D medium propulsion & numerical convergence diagnostic (RFT + quadratic drag)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir, write_metrics_csv_npz
from simulation.cell import Cell
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)


@dataclass(frozen=True)
class PropulsionDiagnosticConfig:
    """Fixed numerical budget and medium drag parameters for propulsion diagnostics."""

    control_steps: int = 200
    control_interval: float = 0.1
    dt: float = 0.01
    half_dt: float = 0.005
    drag: float = 1.0
    bond_normal_drag: float = 4.0
    quadratic_drag: float = 2.0
    period: float = 1.0
    pos_tol: float = 0.01
    vel_tol: float = 0.05

    def __post_init__(self) -> None:
        if (
            not isinstance(self.control_steps, Integral)
            or isinstance(self.control_steps, bool)
            or not 1 <= self.control_steps <= 2000
        ):
            raise ValueError("control_steps must be an integer in [1, 2000]")
        for name in (
            "control_interval",
            "dt",
            "half_dt",
            "drag",
            "period",
            "pos_tol",
            "vel_tol",
        ):
            val = getattr(self, name)
            if (
                not isinstance(val, Real)
                or isinstance(val, bool)
                or not math.isfinite(val)
                or val <= 0.0
            ):
                raise ValueError(f"{name} must be positive and finite")
        for name in ("bond_normal_drag", "quadratic_drag"):
            val = getattr(self, name)
            if (
                not isinstance(val, Real)
                or isinstance(val, bool)
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"{name} must be nonnegative and finite")


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _git_provenance(root: Path) -> dict[str, object]:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"revision": rev, "dirty": bool(status), "status": status}


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "physics" / "inertial.py",
        Path("simulation") / "physics" / "repulsion.py",
        Path("experiments") / "physics_diagnostic" / "propulsion.py",
    )
    return {
        str(rel): hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in paths
    }


def _run_analytical_checks(cfg: PropulsionDiagnosticConfig) -> dict[str, dict]:
    t_end = 1.0
    v0 = 2.0
    c1 = cfg.drag
    cq = cfg.quadratic_drag
    c_perp = cfg.bond_normal_drag

    results: dict[str, dict] = {}

    # 1) Single-particle linear + quadratic drag free decay (mass=1.0).
    v_exact_quad = (c1 * v0 * math.exp(-c1 * t_end)) / (
        c1 + cq * v0 * (1.0 - math.exp(-c1 * t_end))
    )
    errs_quad = {}
    for label, dt in (("dt", cfg.dt), ("half_dt", cfg.half_dt)):
        cell = Cell((0.0, 0.0), genome=None, id="a", velocity=(v0, 0.0))
        solver = InertialPhysicsSolver(
            config=replace(
                InertialPhysicsConfig(), dt=dt, drag=c1, quadratic_drag=cq
            )
        )
        for _ in range(round(t_end / dt)):
            solver.step([cell])
        errs_quad[label] = abs(float(cell.velocity[0]) - v_exact_quad)
    ratio_q: float | None = (
        errs_quad["dt"] / errs_quad["half_dt"] if errs_quad["half_dt"] > 0 else None
    )
    results["analytical_quadratic_decay"] = {
        "exact_velocity": float(v_exact_quad),
        "error_dt": float(errs_quad["dt"]),
        "error_half_dt": float(errs_quad["half_dt"]),
        "error_ratio": None if ratio_q is None else float(ratio_q),
        "passed": (
            ratio_q is not None
            and errs_quad["dt"] < cfg.vel_tol
            and 1.8 <= ratio_q <= 2.2
        ),
    }

    # 2) Two-cell bonded body parallel vs perpendicular translation (mass=1.0).
    for key, vel_vec, exact_rate in (
        ("analytical_rft_parallel", (v0, 0.0), c1),
        ("analytical_rft_perpendicular", (0.0, v0), c1 + 0.5 * c_perp),
    ):
        v_exact = v0 * math.exp(-exact_rate * t_end)
        comp = 0 if vel_vec[0] != 0.0 else 1
        errs = {}
        for label, dt in (("dt", cfg.dt), ("half_dt", cfg.half_dt)):
            cells = [
                Cell((-0.5, 0.0), genome=None, id="a", velocity=vel_vec),
                Cell((0.5, 0.0), genome=None, id="b", velocity=vel_vec),
            ]
            solver = InertialPhysicsSolver(
                [PhysicalBond("a", "b")],
                config=replace(
                    InertialPhysicsConfig(),
                    dt=dt,
                    drag=c1,
                    bond_normal_drag=c_perp,
                ),
            )
            for _ in range(round(t_end / dt)):
                solver.step(cells)
            errs[label] = abs(float(cells[0].velocity[comp]) - v_exact)
        ratio: float | None = (
            errs["dt"] / errs["half_dt"] if errs["half_dt"] > 0 else None
        )
        results[key] = {
            "exact_velocity": float(v_exact),
            "error_dt": float(errs["dt"]),
            "error_half_dt": float(errs["half_dt"]),
            "error_ratio": None if ratio is None else float(ratio),
            "passed": (
                ratio is not None
                and errs["dt"] < cfg.vel_tol
                and 1.8 <= ratio <= 2.2
            ),
        }

    return results


def _execute_propulsion_case(
    *,
    positions: list[tuple[str, tuple[float, float]]],
    bonds: list[PhysicalBond],
    drive_fn: Callable[[int], dict[str, float]],
    phys_cfg: InertialPhysicsConfig,
    control_steps: int,
    control_interval: float,
) -> dict:
    cells = [
        Cell(pos, genome=None, id=cid, velocity=(0.0, 0.0)) for cid, pos in positions
    ]
    solver = InertialPhysicsSolver(bonds, config=phys_cfg)
    substeps = round(control_interval / phys_cfg.dt)
    if not math.isclose(substeps * phys_cfg.dt, control_interval, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("control_interval must be an exact multiple of dt")

    com0 = np.mean([c.position for c in cells], axis=0)
    times = [0.0]
    com_x = [float(com0[0])]
    com_y = [float(com0[1])]
    com_disp = [0.0]
    max_speed_series = [0.0]
    max_overlap_series = [0.0]
    max_bond_series = [1.0 if bonds else 0.0]
    pos_history = [np.array([c.position for c in cells], dtype=float)]
    vel_history = [np.array([c.velocity for c in cells], dtype=float)]

    status = "completed"
    failure_reason: str | None = None
    try:
        for interval in range(control_steps):
            cmds = drive_fn(interval)
            iv_speed = 0.0
            iv_overlap = 0.0
            iv_bond = 0.0
            for _ in range(substeps):
                diag = solver.step(cells, cmds)
                iv_speed = max(iv_speed, diag.max_speed)
                iv_overlap = max(iv_overlap, diag.max_overlap)
                iv_bond = max(iv_bond, diag.max_bond_length)
            com = np.mean([c.position for c in cells], axis=0)
            times.append(float((interval + 1) * control_interval))
            com_x.append(float(com[0]))
            com_y.append(float(com[1]))
            com_disp.append(float(np.linalg.norm(com - com0)))
            max_speed_series.append(float(iv_speed))
            max_overlap_series.append(float(iv_overlap))
            max_bond_series.append(float(iv_bond))
            pos_history.append(np.array([c.position for c in cells], dtype=float))
            vel_history.append(np.array([c.velocity for c in cells], dtype=float))
    except PhysicsFailure as exc:
        status = "failed"
        failure_reason = exc.reason

    return {
        "status": status,
        "failure_reason": failure_reason,
        "cell_ids": [c.id for c in cells],
        "bonds": [(b.first, b.second) for b in bonds],
        "times": np.asarray(times, dtype=float),
        "com_x": np.asarray(com_x, dtype=float),
        "com_y": np.asarray(com_y, dtype=float),
        "com_disp": np.asarray(com_disp, dtype=float),
        "max_speed": np.asarray(max_speed_series, dtype=float),
        "max_overlap": np.asarray(max_overlap_series, dtype=float),
        "max_bond_length": np.asarray(max_bond_series, dtype=float),
        "pos_history": np.stack(pos_history, axis=0),
        "vel_history": np.stack(vel_history, axis=0),
    }


def _plot_comparison(out_dir: Path, case_traces: dict[str, dict], records: list[dict]) -> Path:
    styles = {
        "rft_l_swimmer": ("RFT L-swimmer", "#1f77b4", "-"),
        "rft_l_swimmer_reversed": ("RFT L-swimmer (rev)", "#1f77b4", "--"),
        "rft_l_swimmer_isotropic": ("RFT L isotropic ctrl", "#7f7f7f", ":"),
        "quad_asym_chain": ("Quad 3-cell chain", "#d62728", "-"),
        "quad_asym_chain_reversed": ("Quad 3-cell (opp end)", "#d62728", "--"),
        "quad_asym_chain_isotropic": ("Quad isotropic ctrl", "#bcbd22", ":"),
        "combined_l_swimmer": ("Combined L-swimmer", "#2ca02c", "-"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 8.8))
    for name, (label, color, style) in styles.items():
        if name not in case_traces:
            continue
        tr = case_traces[name]
        axes[0].plot(tr["times"], tr["com_disp"], label=label, color=color, linestyle=style, linewidth=1.8)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("COM Displacement ||Δx_COM||")
    axes[0].set_title("2D Medium Propulsion Mechanism: COM Displacement Over Time (dt=0.01)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8.5, ncol=2)

    names = [r["case"] for r in records]
    short_labels = [
        n.replace("rft_l_swimmer", "rft_L")
        .replace("quad_asym_chain", "quad_3")
        .replace("combined_l_swimmer", "comb_L")
        .replace("_isotropic", "\niso")
        .replace("_drive_off", "\noff")
        .replace("_reversed", "\nrev")
        for n in names
    ]
    vals = [r["final_com_disp"] for r in records]
    x = np.arange(len(names))
    colors = [
        "#1f77b4" if n.startswith("rft") else ("#d62728" if n.startswith("quad") else "#2ca02c")
        for n in names
    ]
    bars = axes[1].bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylabel("Final ||Δx_COM||")
    axes[1].set_title("Final COM Displacement Across Active Swimmers and Zero-Propulsion Controls")
    axes[1].grid(True, axis="y", alpha=0.3)
    top = max(vals) if vals else 1.0
    for bar, val in zip(bars, vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + top * 0.02,
            f"{val:.4f}" if val >= 1e-4 else f"{val:.1e}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    plot_path = out_dir / "propulsion_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_trajectories(out_dir: Path, case_traces: dict[str, dict]) -> Path:
    panels = [
        ("rft_l_swimmer", "RFT L-swimmer (c_perp=4.0)"),
        ("rft_l_swimmer_reversed", "RFT L-swimmer reversed phase"),
        ("quad_asym_chain", "Quadratic-drag 3-cell chain (c_q=2.0)"),
        ("combined_l_swimmer", "Combined RFT + Quadratic L-swimmer"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    for ax, (case_name, title) in zip(axes.flat, panels):
        tr = case_traces[case_name]
        pos_hist = tr["pos_history"]
        ids = tr["cell_ids"]
        idx_map = {cid: k for k, cid in enumerate(ids)}
        n_steps = len(pos_hist)
        snap_indices = [0, n_steps // 2, n_steps - 1]
        snap_styles = [
            ("t=0 (start)", "#999999", "--", 0.55, 36),
            ("t=mid", "#ff7f0e", "-.", 0.75, 42),
            ("t=end", "#1f77b4", "-", 1.0, 56),
        ]
        for s_idx, (lbl, col, ls, alpha, sz) in zip(snap_indices, snap_styles):
            pts = pos_hist[s_idx]
            for u, v in tr["bonds"]:
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                ax.plot([pu[0], pv[0]], [pu[1], pv[1]], color=col, linestyle=ls, alpha=alpha, linewidth=1.6)
            ax.scatter(
                pts[:, 0], pts[:, 1], color=col, alpha=alpha, s=sz,
                edgecolors="black", linewidths=0.6, label=lbl, zorder=3
            )
        ax.plot(tr["com_x"], tr["com_y"], color="crimson", linewidth=2.0, label="COM trajectory", zorder=4)
        ax.scatter([tr["com_x"][0]], [tr["com_y"][0]], color="black", marker="x", s=50, zorder=5)
        ax.scatter([tr["com_x"][-1]], [tr["com_y"][-1]], color="crimson", marker="o", s=45, zorder=5)
        dx = tr["com_x"][-1] - tr["com_x"][0]
        dy = tr["com_y"][-1] - tr["com_y"][0]
        ax.set_title(
            f"{title}\nΔCOM = ({dx:+.4f}, {dy:+.4f}), ||ΔCOM|| = {tr['com_disp'][-1]:.4f}",
            fontsize=9.2,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7.5)

    fig.suptitle(
        "2D Body Postures and Center-of-Mass Propulsion Trajectories (dt=0.01)",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = out_dir / "propulsion_trajectories.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _save_propulsion_gif(
    out_dir: Path,
    case_traces: dict[str, dict],
    *,
    frame_stride: int = 2,
    fps: int = 15,
) -> Path:
    panels = [
        ("rft_l_swimmer", "RFT L-swimmer (c_perp=4.0)", "#1f77b4"),
        ("rft_l_swimmer_isotropic", "Isotropic Control (c_perp=0.0)", "#7f7f7f"),
        ("quad_asym_chain", "Quadratic 3-cell Chain (c_q=2.0)", "#d62728"),
        ("combined_l_swimmer", "Combined RFT + Quadratic", "#2ca02c"),
    ]
    n_total = min(len(case_traces[k]["pos_history"]) for k, _, _ in panels)
    frame_indices = list(range(0, n_total, max(1, int(frame_stride))))
    if frame_indices[-1] != n_total - 1:
        frame_indices.append(n_total - 1)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    artists = []
    for ax, (case_name, title, color) in zip(axes.flat, panels):
        tr = case_traces[case_name]
        pos_hist = tr["pos_history"]
        ids = tr["cell_ids"]
        idx_map = {cid: k for k, cid in enumerate(ids)}
        xs = pos_hist[:, :, 0]
        ys = pos_hist[:, :, 1]
        pad = 0.75
        x_lo, x_hi = float(np.min(xs)) - pad, float(np.max(xs)) + pad
        y_lo, y_hi = float(np.min(ys)) - pad, float(np.max(ys)) + pad
        span = max(x_hi - x_lo, y_hi - y_lo)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.scatter([tr["com_x"][0]], [tr["com_y"][0]], color="black", marker="x", s=45, zorder=2)

        bond_lines = [
            ax.plot([], [], color="#222222", linewidth=2.4, zorder=3)[0]
            for _ in tr["bonds"]
        ]
        circles = []
        for _ in ids:
            circ = patches.Circle(
                (0.0, 0.0),
                radius=0.5,
                facecolor=color,
                edgecolor="black",
                linewidth=1.1,
                alpha=0.55,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="crimson", linewidth=1.8, zorder=5)[0]
        com_dot = ax.plot([], [], color="crimson", marker="o", markersize=5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=9.5)
        artists.append((tr, idx_map, title, bond_lines, circles, com_line, com_dot, title_obj))

    suptitle = fig.suptitle("2D Medium Propulsion Animation (t = 0.0s)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(frame_pos: int):
        f_idx = frame_indices[frame_pos]
        t_now = float(artists[0][0]["times"][f_idx])
        suptitle.set_text(f"2D Medium Propulsion Animation (t = {t_now:4.1f}s)")
        for tr, idx_map, title, bond_lines, circles, com_line, com_dot, title_obj in artists:
            pts = tr["pos_history"][f_idx]
            for line, (u, v) in zip(bond_lines, tr["bonds"]):
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                line.set_data([pu[0], pv[0]], [pu[1], pv[1]])
            for circ, pt in zip(circles, pts):
                circ.center = (float(pt[0]), float(pt[1]))
            com_line.set_data(tr["com_x"][: f_idx + 1], tr["com_y"][: f_idx + 1])
            com_dot.set_data([tr["com_x"][f_idx]], [tr["com_y"][f_idx]])
            title_obj.set_text(f"{title}\n||ΔCOM|| = {tr['com_disp'][f_idx]:.4f}")
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=len(frame_indices), interval=int(1000 / fps), blit=False
    )
    gif_path = out_dir / "propulsion_animation.gif"
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return gif_path


def run_propulsion_diagnostic_suite(
    out_dir: str | Path,
    *,
    config: PropulsionDiagnosticConfig | None = None,
    save_gif: bool = False,
) -> dict:
    """Run analytical checks and all 9 fixed-body propulsion & control cases with half-step verification."""
    cfg = PropulsionDiagnosticConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty diagnostic output directory: {out_path}"
        )
    ensure_dir(out_path)

    analytical = _run_analytical_checks(cfg)
    omega = 2.0 * math.pi / cfg.period

    l_pos = [("A", (-1.0, 0.0)), ("B", (0.0, 0.0)), ("C", (0.0, 1.0))]
    l_bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]
    c_pos = [("A", (-1.0, 0.0)), ("B", (0.0, 0.0)), ("C", (1.0, 0.0))]
    c_bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]

    def rft_drive(k: int) -> dict[str, float]:
        t = k * cfg.control_interval
        return {"A": math.sin(omega * t), "B": 0.0, "C": math.cos(omega * t)}

    def rft_rev(k: int) -> dict[str, float]:
        t = k * cfg.control_interval
        return {"A": math.cos(omega * t), "B": 0.0, "C": math.sin(omega * t)}

    def asym_wave(k: int) -> float:
        t = k * cfg.control_interval
        return 0.65 * math.sin(omega * t) + 0.35 * math.sin(2.0 * omega * t)

    def quad_drive(k: int) -> dict[str, float]:
        w = asym_wave(k)
        return {"A": w, "B": w, "C": -w}

    def quad_rev(k: int) -> dict[str, float]:
        w = asym_wave(k)
        return {"A": -w, "B": w, "C": w}

    def zero_drive(_k: int) -> dict[str, float]:
        return {}

    case_specs = [
        ("rft_l_swimmer", l_pos, l_bonds, rft_drive, cfg.bond_normal_drag, 0.0),
        ("rft_l_swimmer_reversed", l_pos, l_bonds, rft_rev, cfg.bond_normal_drag, 0.0),
        ("rft_l_swimmer_isotropic", l_pos, l_bonds, rft_drive, 0.0, 0.0),
        ("rft_l_swimmer_drive_off", l_pos, l_bonds, zero_drive, cfg.bond_normal_drag, 0.0),
        ("quad_asym_chain", c_pos, c_bonds, quad_drive, 0.0, cfg.quadratic_drag),
        ("quad_asym_chain_reversed", c_pos, c_bonds, quad_rev, 0.0, cfg.quadratic_drag),
        ("quad_asym_chain_isotropic", c_pos, c_bonds, quad_drive, 0.0, 0.0),
        ("quad_asym_chain_drive_off", c_pos, c_bonds, zero_drive, 0.0, cfg.quadratic_drag),
        ("combined_l_swimmer", l_pos, l_bonds, rft_drive, cfg.bond_normal_drag, cfg.quadratic_drag),
    ]

    root = Path(__file__).resolve().parents[2]
    git_info = _git_provenance(root)
    src_hashes = _source_hashes(root)

    records: list[dict] = []
    case_traces: dict[str, dict] = {}
    for case_name, pos, bonds, drive_fn, c_perp, c_q in case_specs:
        case_dir = out_path / case_name
        ensure_dir(case_dir)
        phys_dt = replace(
            InertialPhysicsConfig(),
            dt=cfg.dt,
            drag=cfg.drag,
            bond_normal_drag=c_perp,
            quadratic_drag=c_q,
        )
        phys_half = replace(phys_dt, dt=cfg.half_dt)
        res = _execute_propulsion_case(
            positions=pos,
            bonds=bonds,
            drive_fn=drive_fn,
            phys_cfg=phys_dt,
            control_steps=cfg.control_steps,
            control_interval=cfg.control_interval,
        )
        res_half = _execute_propulsion_case(
            positions=pos,
            bonds=bonds,
            drive_fn=drive_fn,
            phys_cfg=phys_half,
            control_steps=cfg.control_steps,
            control_interval=cfg.control_interval,
        )
        res_replay = _execute_propulsion_case(
            positions=pos,
            bonds=bonds,
            drive_fn=drive_fn,
            phys_cfg=phys_dt,
            control_steps=cfg.control_steps,
            control_interval=cfg.control_interval,
        )
        replay_match = (
            res["status"] == res_replay["status"]
            and res["failure_reason"] == res_replay["failure_reason"]
            and np.array_equal(res["pos_history"], res_replay["pos_history"])
            and np.array_equal(res["vel_history"], res_replay["vel_history"])
        )
        if not replay_match:
            raise RuntimeError(f"independent replay mismatch for case={case_name}")

        pos_diff: float | None
        vel_diff: float | None
        if res["status"] == "completed" and res_half["status"] == "completed":
            pos_diff = float(np.max(np.abs(res["pos_history"] - res_half["pos_history"])))
            vel_diff = float(np.max(np.abs(res["vel_history"] - res_half["vel_history"])))
        else:
            pos_diff = None
            vel_diff = None

        metric_cols = (
            "time",
            "com_x",
            "com_y",
            "com_disp",
            "max_speed",
            "max_overlap",
            "max_bond_length",
        )
        write_metrics_csv_npz(
            case_dir,
            {
                "time": res["times"],
                "com_x": res["com_x"],
                "com_y": res["com_y"],
                "com_disp": res["com_disp"],
                "max_speed": res["max_speed"],
                "max_overlap": res["max_overlap"],
                "max_bond_length": res["max_bond_length"],
            },
            header=metric_cols,
        )
        _write_json(
            case_dir / "metadata.json",
            {
                "case": case_name,
                "physics_config_dt": asdict(phys_dt),
                "physics_config_half_dt": asdict(phys_half),
                "control_steps": cfg.control_steps,
                "control_interval": cfg.control_interval,
                "period": cfg.period,
                "git": git_info,
                "source_hashes": src_hashes,
                "command": sys.argv,
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__,
                },
                "purpose": (
                    "Fixed-body 2D medium propulsion & numerical convergence diagnostic "
                    "(mechanism verification, not spontaneous development or evolution)"
                ),
            },
        )
        com_vec = [
            float(res["com_x"][-1] - res["com_x"][0]),
            float(res["com_y"][-1] - res["com_y"][0]),
        ]
        half_com_vec = [
            float(res_half["com_x"][-1] - res_half["com_x"][0]),
            float(res_half["com_y"][-1] - res_half["com_y"][0]),
        ]
        records.append(
            {
                "case": case_name,
                "status": res["status"],
                "half_step_status": res_half["status"],
                "failure_reason": res["failure_reason"],
                "half_step_failure_reason": res_half["failure_reason"],
                "bond_normal_drag": float(c_perp),
                "quadratic_drag": float(c_q),
                "final_com_vector": com_vec,
                "final_com_disp": float(res["com_disp"][-1]),
                "half_step_final_com_vector": half_com_vec,
                "half_step_final_com_disp": float(res_half["com_disp"][-1]),
                "half_step_max_pos_diff": pos_diff,
                "half_step_max_vel_diff": vel_diff,
                "max_speed_observed": float(np.max(res["max_speed"])),
                "max_overlap_observed": float(np.max(res["max_overlap"])),
                "max_bond_length_observed": float(np.max(res["max_bond_length"])),
                "replay_exact_match": replay_match,
                "out_dir": str(case_dir),
            }
        )
        case_traces[case_name] = res

    comp_plot = _plot_comparison(out_path, case_traces, records)
    traj_plot = _plot_trajectories(out_path, case_traces)
    gif_plot = _save_propulsion_gif(out_path, case_traces) if save_gif else None

    all_analytical_passed = all(a["passed"] for a in analytical.values())
    all_cases_passed = all(
        r["status"] == "completed"
        and r["half_step_status"] == "completed"
        and r["half_step_max_pos_diff"] <= cfg.pos_tol
        and r["half_step_max_vel_diff"] <= cfg.vel_tol
        for r in records
    )
    all_replays = all(r["replay_exact_match"] for r in records)

    plots_payload: dict[str, str] = {
        "propulsion_comparison": str(comp_plot),
        "propulsion_trajectories": str(traj_plot),
    }
    if gif_plot is not None:
        plots_payload["propulsion_animation"] = str(gif_plot)

    summary = {
        "experiment": "propulsion_diagnostic",
        "config": asdict(cfg),
        "git": git_info,
        "source_hashes": src_hashes,
        "all_analytical_passed": all_analytical_passed,
        "all_cases_passed": all_cases_passed,
        "all_replays_matched": all_replays,
        "all_passed": all_analytical_passed and all_cases_passed and all_replays,
        "plots": plots_payload,
        "analytical": analytical,
        "cases": records,
    }
    _write_json(out_path / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 2D medium propulsion mechanism & numerical convergence diagnostic."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Destination directory for diagnostic artifacts (must be empty or absent).",
    )
    parser.add_argument(
        "--control-steps",
        type=int,
        default=200,
        help="Number of control intervals per case (default: 200).",
    )
    parser.add_argument(
        "--bond-normal-drag",
        type=float,
        default=4.0,
        help="RFT normal drag per bond (default: 4.0).",
    )
    parser.add_argument(
        "--quadratic-drag",
        type=float,
        default=2.0,
        help="Quadratic velocity drag coefficient (default: 2.0).",
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Also render a 4-panel animation GIF (propulsion_animation.gif).",
    )
    args = parser.parse_args(argv)
    cfg = PropulsionDiagnosticConfig(
        control_steps=args.control_steps,
        bond_normal_drag=args.bond_normal_drag,
        quadratic_drag=args.quadratic_drag,
    )
    summary = run_propulsion_diagnostic_suite(
        args.out_dir, config=cfg, save_gif=args.save_gif
    )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
