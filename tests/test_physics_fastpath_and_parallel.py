"""Differential bit-exactness and bounded parallel-supervisor tests."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from numbers import Real
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NoReturn

import numpy as np
import pytest

from experiments.body_observation.neat_bending_locomotion import (
    BendingArenaConfig,
    compare_bending_suite,
    execute_bending_suite,
)
from experiments.body_observation.neat_interpreter_evolution import (
    InterpreterArenaConfig,
    compare_interpreter_suite,
    evaluate_interpreter_candidate,
    execute_interpreter_suite,
)
import experiments.body_observation.parallel_trials as parallel_trials
from simulation.cppn import NEATGenome
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    Particle,
    PhysicalBond,
    PhysicsDiagnostics,
    PhysicsFailure,
    validate_external_forces,
)
import simulation.physics.repulsion as repulsion_mod
from simulation.physics.repulsion import compute_repulsion_forces


@dataclass
class _Particle:
    id: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.5
    mass: float = 1.0


def _frozen_reference_repulsion(
    particles: Sequence[_Particle], *, stiffness: float = 1.0
) -> np.ndarray:
    """Exact pre-optimization loop from commit 31f6c05 as differential oracle."""
    n = len(particles)
    if n == 0:
        return np.empty((0, 0), dtype=float)
    dim = len(particles[0].position)
    forces = np.zeros((n, dim), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            diff = particles[i].position - particles[j].position
            dist = float(np.linalg.norm(diff))
            sum_r = particles[i].radius + particles[j].radius
            overlap = sum_r - dist
            if overlap <= 0.0:
                continue
            if dist < 1e-15:
                direction = np.zeros(dim, dtype=float)
                direction[0] = 1.0
            else:
                direction = diff / dist
            force_mag = stiffness * overlap
            f = force_mag * direction
            forces[i] += f
            forces[j] -= f
    return forces


class _FrozenReferenceInertialSolver:
    """Exact pre-optimization InertialPhysicsSolver step/inspect from commit 31f6c05."""

    def __init__(
        self,
        bonds: Sequence[PhysicalBond],
        config: InertialPhysicsConfig,
        hinges: Sequence[AngularHinge] = (),
    ) -> None:
        self.bonds = tuple(sorted(bonds, key=lambda b: (b.first, b.second)))
        self.config = config
        self.hinges = tuple(
            sorted(hinges, key=lambda h: (h.pivot, h.first, h.second))
        )

    def _read(
        self, particles: Sequence[Particle]
    ) -> tuple[list[Particle], tuple[str, ...], np.ndarray, np.ndarray, dict[str, int]]:
        ordered = sorted(particles, key=lambda p: p.id)
        ids = tuple(p.id for p in ordered)
        positions = np.array([p.position for p in ordered], dtype=float).reshape(-1, 2)
        velocities = np.array([p.velocity for p in ordered], dtype=float).reshape(-1, 2)
        index = {cell_id: i for i, cell_id in enumerate(ids)}
        return ordered, ids, positions, velocities, index

    def _inspect(
        self,
        ordered: Sequence[Particle],
        ids: tuple[str, ...],
        positions: np.ndarray,
        velocities: np.ndarray,
        index: Mapping[str, int],
        stage: str,
    ) -> PhysicsDiagnostics:
        config = self.config

        def fail(reason: str, affected: Iterable[str]) -> NoReturn:
            raise PhysicsFailure(reason, stage, tuple(affected), positions, velocities)

        if len(ids) > config.max_cells:
            fail("cell_limit", ids)
        if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
            fail("nonfinite_state", ids)
        speeds = np.hypot(velocities[:, 0], velocities[:, 1])
        distances = np.hypot(positions[:, 0], positions[:, 1])
        if np.any(speeds > config.max_speed):
            fail(
                "speed_limit",
                [ids[i] for i in np.flatnonzero(speeds > config.max_speed)],
            )
        if np.any(distances > config.max_distance):
            fail(
                "distance_limit",
                [ids[i] for i in np.flatnonzero(distances > config.max_distance)],
            )
        max_overlap = 0.0
        for i, first in enumerate(ordered):
            for j in range(i + 1, len(ordered)):
                length = float(np.linalg.norm(positions[j] - positions[i]))
                radii = first.radius + ordered[j].radius
                if length < radii * (1 - config.max_overlap):
                    fail("overlap_limit", (ids[i], ids[j]))
                max_overlap = max(max_overlap, (radii - length) / radii)
        max_length = 0.0
        for bond in self.bonds:
            i, j = index[bond.first], index[bond.second]
            length = float(np.linalg.norm(positions[j] - positions[i]))
            if length > (ordered[i].radius + ordered[j].radius) * config.max_bond_ratio:
                fail("bond_limit", (bond.first, bond.second))
            max_length = max(max_length, length)
        return PhysicsDiagnostics(
            max_speed=float(np.max(speeds)) if len(ids) else 0.0,
            max_overlap=max_overlap,
            max_bond_length=max_length,
        )

    def step(
        self,
        particles: Sequence[Particle],
        commands: Mapping[str, float] | None = None,
        *,
        external_forces: Mapping[str, Sequence[float]] | None = None,
        cell_stiffness: Mapping[str, float] | None = None,
        cell_max_strain: Mapping[str, float] | None = None,
        bend_commands: Mapping[str, float] | None = None,
        cell_bend_stiffness: Mapping[str, float] | None = None,
        cell_max_bend_angle: Mapping[str, float] | None = None,
    ) -> PhysicsDiagnostics:
        ordered, ids, positions, velocities, index = self._read(particles)
        before = self._inspect(ordered, ids, positions, velocities, index, "before")
        external = validate_external_forces(external_forces, ids)
        commands = {} if commands is None else commands
        resolved_stiffness = (
            None
            if cell_stiffness is None
            else {k: float(v) for k, v in cell_stiffness.items()}
        )
        resolved_strain = (
            None
            if cell_max_strain is None
            else {k: float(v) for k, v in cell_max_strain.items()}
        )
        resolved_bend_k = (
            None
            if cell_bend_stiffness is None
            else {k: float(v) for k, v in cell_bend_stiffness.items()}
        )
        resolved_bend_ang = (
            None
            if cell_max_bend_angle is None
            else {k: float(v) for k, v in cell_max_bend_angle.items()}
        )
        if not ordered:
            return before
        config = self.config
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            masses = np.array([p.mass for p in ordered], dtype=float)
            forces = _frozen_reference_repulsion(
                ordered, stiffness=config.repulsion_stiffness  # type: ignore[arg-type]
            )
            forces -= config.drag * velocities
            if config.quadratic_drag > 0.0 or config.bond_normal_drag > 0.0:
                speeds = np.hypot(velocities[:, 0], velocities[:, 1])
                bond_degrees = np.zeros(len(ordered), dtype=float)
                if config.bond_normal_drag > 0.0:
                    for bond in self.bonds:
                        bond_degrees[index[bond.first]] += 1.0
                        bond_degrees[index[bond.second]] += 1.0
                eff_factor = (
                    (
                        config.drag
                        + config.quadratic_drag * speeds
                        + 0.5 * config.bond_normal_drag * bond_degrees
                    )
                    * config.dt
                    / masses
                )
                if np.any(eff_factor >= 1.0):
                    affected = tuple(
                        ids[k] for k in np.flatnonzero(eff_factor >= 1.0)
                    )
                    raise PhysicsFailure(
                        "drag_stability_limit",
                        "integration",
                        affected,
                        positions,
                        velocities,
                    )
                if config.quadratic_drag > 0.0:
                    forces -= (config.quadratic_drag * speeds)[:, None] * velocities
            half_normal = 0.5 * config.bond_normal_drag
            for bond in self.bonds:
                i, j = index[bond.first], index[bond.second]
                relative = positions[j] - positions[i]
                length = float(np.linalg.norm(relative))
                if resolved_stiffness is None and resolved_strain is None:
                    command = 0.5 * (
                        commands.get(bond.first, 0) + commands.get(bond.second, 0)
                    )
                    target = (ordered[i].radius + ordered[j].radius) * (
                        1 + config.max_strain * command
                    )
                    force = (
                        config.spring_stiffness
                        * (length - target)
                        * relative
                        / length
                    )
                else:
                    s_i = (
                        config.max_strain
                        if resolved_strain is None
                        else resolved_strain.get(bond.first, config.max_strain)
                    )
                    s_j = (
                        config.max_strain
                        if resolved_strain is None
                        else resolved_strain.get(bond.second, config.max_strain)
                    )
                    k_i = (
                        config.spring_stiffness
                        if resolved_stiffness is None
                        else resolved_stiffness.get(bond.first, config.spring_stiffness)
                    )
                    k_j = (
                        config.spring_stiffness
                        if resolved_stiffness is None
                        else resolved_stiffness.get(
                            bond.second, config.spring_stiffness
                        )
                    )
                    eps = 0.5 * (
                        s_i * commands.get(bond.first, 0.0)
                        + s_j * commands.get(bond.second, 0.0)
                    )
                    target = (ordered[i].radius + ordered[j].radius) * (1.0 + eps)
                    k_ij = 0.5 * (k_i + k_j)
                    force = k_ij * (length - target) * relative / length
                forces[i] += force
                forces[j] -= force
                if config.bond_normal_drag > 0.0:
                    unit = relative / length
                    vi = velocities[i]
                    vj = velocities[j]
                    forces[i] -= half_normal * (vi - float(np.dot(vi, unit)) * unit)
                    forces[j] -= half_normal * (vj - float(np.dot(vj, unit)) * unit)
            if self.hinges:
                b_cmds = {} if bend_commands is None else bend_commands
                for hinge in self.hinges:
                    ia, ip, ib = (
                        index[hinge.first],
                        index[hinge.pivot],
                        index[hinge.second],
                    )
                    d1 = positions[ip] - positions[ia]
                    d2 = positions[ib] - positions[ip]
                    r1_sq = float(d1[0] * d1[0] + d1[1] * d1[1])
                    r2_sq = float(d2[0] * d2[0] + d2[1] * d2[1])
                    if resolved_bend_k is None:
                        continue
                    k_h = (
                        0.25 * resolved_bend_k.get(hinge.first, 0.0)
                        + 0.50 * resolved_bend_k.get(hinge.pivot, 0.0)
                        + 0.25 * resolved_bend_k.get(hinge.second, 0.0)
                    )
                    if k_h == 0.0:
                        continue
                    ang_a = (
                        0.0
                        if resolved_bend_ang is None
                        else resolved_bend_ang.get(hinge.first, 0.0)
                    )
                    ang_p = (
                        0.0
                        if resolved_bend_ang is None
                        else resolved_bend_ang.get(hinge.pivot, 0.0)
                    )
                    ang_b = (
                        0.0
                        if resolved_bend_ang is None
                        else resolved_bend_ang.get(hinge.second, 0.0)
                    )
                    delta = (
                        0.25 * ang_a * float(b_cmds.get(hinge.first, 0.0))
                        + 0.50 * ang_p * float(b_cmds.get(hinge.pivot, 0.0))
                        + 0.25 * ang_b * float(b_cmds.get(hinge.second, 0.0))
                    )
                    phi = math.atan2(
                        float(d1[0] * d2[1] - d1[1] * d2[0]),
                        float(d1[0] * d2[0] + d1[1] * d2[1]),
                    )
                    err = math.atan2(
                        math.sin(phi - (hinge.rest_angle + delta)),
                        math.cos(phi - (hinge.rest_angle + delta)),
                    )
                    tau = -k_h * err
                    fa_x = tau * (-float(d1[1])) / r1_sq
                    fa_y = tau * float(d1[0]) / r1_sq
                    fb_x = tau * (-float(d2[1])) / r2_sq
                    fb_y = tau * float(d2[0]) / r2_sq
                    forces[ia, 0] += fa_x
                    forces[ia, 1] += fa_y
                    forces[ib, 0] += fb_x
                    forces[ib, 1] += fb_y
                    forces[ip, 0] -= fa_x + fb_x
                    forces[ip, 1] -= fa_y + fb_y
            for cell_id, force in external.items():
                forces[index[cell_id]] += force
            new_velocity = velocities + forces / masses[:, None] * config.dt
            new_position = positions + new_velocity * config.dt
        after = self._inspect(ordered, ids, new_position, new_velocity, index, "after")
        for i, particle in enumerate(ordered):
            particle.velocity = new_velocity[i].copy()
            particle.position = new_position[i].copy()
        return PhysicsDiagnostics(
            max(before.max_speed, after.max_speed),
            max(before.max_overlap, after.max_overlap),
            max(before.max_bond_length, after.max_bond_length),
        )


def _float_bits(value: float) -> int:
    return int(np.float64(value).view(np.uint64))


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# Top-level worker helpers for spawn-safe tests
def _rendezvous_worker_task(payload: dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(str(payload["sync_dir"]))
    my_marker = sync_dir / f"started_{payload['slot_tag']}_{os.getpid()}.txt"
    my_marker.write_text(str(os.getpid()), encoding="utf-8")
    if bool(payload.get("require_peer", False)):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            pids = {p.read_text(encoding="utf-8") for p in sync_dir.glob("started_*.txt")}
            if len(pids) >= 2:
                break
            time.sleep(0.02)
    (out_dir / "worker_pid.txt").write_text(str(os.getpid()), encoding="utf-8")


def _stalled_grandchild_worker_task(payload: dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (Path(str(payload["pid_dir"])) / f"pids_{payload['idx']}.json").write_text(
        json.dumps({"worker_pid": os.getpid(), "grandchild_pid": gc.pid}),
        encoding="utf-8",
    )
    time.sleep(60.0)


def _value_error_worker_task(payload: dict[str, object], out_dir: Path) -> None:
    raise ValueError("synthetic invalid trial input")


def _timeout_expired_worker_task(payload: dict[str, object], out_dir: Path) -> None:
    raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=0.1)


def _abrupt_exit_worker_task(payload: dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "partial.txt").write_text("x" * 100_000, encoding="utf-8")
    os._exit(2)


def test_distance_formulas_match_numpy_norm_bitwise_1m_pairs() -> None:
    rng = np.random.default_rng(20260417)
    n_main = 900_000
    scales = 10.0 ** rng.uniform(-150.0, 150.0, size=(n_main, 1))
    pa = rng.standard_normal((n_main, 2)) * scales
    pb = rng.standard_normal((n_main, 2)) * scales

    edge_a = np.zeros((100_000, 2), dtype=np.float64)
    edge_b = np.zeros((100_000, 2), dtype=np.float64)
    edge_a[:25_000] = rng.uniform(-1.0, 1.0, (25_000, 2)) * 1e-310
    edge_b[:25_000] = rng.uniform(-1.0, 1.0, (25_000, 2)) * 1e-310
    base = rng.standard_normal((25_000, 2))
    edge_a[25_000:50_000] = base
    edge_b[25_000:50_000] = np.nextafter(base, np.inf)
    edge_a[50_000:75_000] = np.array([-0.0, 0.0])
    edge_b[50_000:75_000] = np.array([0.0, -0.0])
    edge_a[75_000:] = rng.uniform(-20.0, 20.0, (25_000, 2))
    edge_b[75_000:] = rng.uniform(-20.0, 20.0, (25_000, 2))

    diffs = np.vstack([pb - pa, edge_b - edge_a])
    vec_sqrt = np.sqrt(diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1])
    axis_norm = np.linalg.norm(diffs, axis=1)
    assert np.array_equal(vec_sqrt.view(np.uint64), axis_norm.view(np.uint64))

    sub = diffs[850_000:]  # 50k multiscale + all 100k adversarial edges
    ref_scalar = np.array([float(np.linalg.norm(d)) for d in sub], dtype=np.float64)
    math_scalar = np.array(
        [math.sqrt(d[0] * d[0] + d[1] * d[1]) for d in sub], dtype=np.float64
    )
    assert np.array_equal(vec_sqrt[850_000:].view(np.uint64), ref_scalar.view(np.uint64))
    assert np.array_equal(math_scalar.view(np.uint64), ref_scalar.view(np.uint64))

    diffs_3d = rng.standard_normal((50_000, 3))
    ref_3d = np.array([float(np.linalg.norm(d)) for d in diffs_3d], dtype=np.float64)
    vec_3d = np.sqrt((diffs_3d * diffs_3d).sum(axis=1))
    assert np.array_equal(vec_3d.view(np.uint64), ref_3d.view(np.uint64))


def test_repulsion_fastpath_matches_frozen_reference_bitwise() -> None:
    rng = np.random.default_rng(77)
    assert compute_repulsion_forces([]).shape == (0, 0)

    # Coincident 2D particles (r=1, stiffness=1) -> exact [[2, 0], [-2, 0]]
    coincident = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=1.0),
        _Particle("b", np.array([-0.0, 0.0]), np.zeros(2), radius=1.0),
    ]
    f_coinc = compute_repulsion_forces(coincident, stiffness=1.0)
    assert np.array_equal(f_coinc, np.array([[2.0, 0.0], [-2.0, 0.0]]))
    assert f_coinc.tobytes() == _frozen_reference_repulsion(coincident, stiffness=1.0).tobytes()

    # NaN propagation must match original loop even under errstate(invalid="raise")
    nan_particles = [
        _Particle("a", np.array([float("nan"), 0.0]), np.zeros(2), radius=0.5),
        _Particle("b", np.array([0.2, 0.0]), np.zeros(2), radius=0.5),
        _Particle("c", np.array([0.5, 0.0]), np.zeros(2), radius=0.5),
    ]
    with np.errstate(invalid="raise"):
        f_nan = compute_repulsion_forces(nan_particles, stiffness=12.0)
    f_nan_ref = _frozen_reference_repulsion(nan_particles, stiffness=12.0)
    assert np.array_equal(np.isnan(f_nan), np.isnan(f_nan_ref))
    assert np.array_equal(
        f_nan[~np.isnan(f_nan)].view(np.uint64),
        f_nan_ref[~np.isnan(f_nan_ref)].view(np.uint64),
    )

    # Random 2D and 3D configurations across sizes including Step 3 N=64, 128 and uncached N=260
    for dim in (2, 3):
        for n in (1, 2, 12, 64, 128, 260):
            pts = rng.uniform(-1.8, 1.8, size=(n, dim))
            rads = rng.uniform(0.35, 0.75, size=n)
            parts = [
                _Particle(f"p-{i:04d}", pts[i].copy(), np.zeros(dim), radius=float(rads[i]))
                for i in range(n)
            ]
            got = compute_repulsion_forces(parts, stiffness=24.0)
            expected = _frozen_reference_repulsion(parts, stiffness=24.0)
            assert got.tobytes() == expected.tobytes(), f"mismatch at dim={dim}, n={n}"
            got_arr = repulsion_mod.compute_repulsion_forces_arrays(
                pts, rads, stiffness=24.0
            )
            assert got_arr.tobytes() == expected.tobytes()


def test_inertial_solver_fastpath_matches_frozen_reference_per_step_bitwise() -> None:
    rng = np.random.default_rng(12345)
    n = 12
    ids = [f"cell-{i:06d}" for i in range(n)]
    bonds = [PhysicalBond(ids[i], ids[i + 1]) for i in range(n - 2)]
    bonds.append(PhysicalBond(ids[4], ids[11]))
    hinges = [AngularHinge(ids[i], ids[i + 1], ids[i + 2], 0.05 * (i - 4)) for i in range(n - 3)]
    hinges.append(AngularHinge(ids[3], ids[4], ids[11], math.pi / 2))
    cfg = InertialPhysicsConfig(
        dt=0.0125,
        drag=0.20,
        bond_normal_drag=6.0,
        quadratic_drag=0.15,
        max_cells=64,
    )

    def make_particles(shuffle: bool) -> list[_Particle]:
        order = list(range(n))
        if shuffle:
            rng.shuffle(order)
        out = []
        for idx in order:
            if idx == 11:
                pos = np.array([1.05 * 4, 1.05], dtype=float)
            else:
                pos = np.array([1.05 * idx, 0.05 * math.sin(idx)], dtype=float)
            vel = np.array([0.05 * math.cos(idx), -0.04 * math.sin(idx)], dtype=float)
            out.append(
                _Particle(
                    ids[idx],
                    pos,
                    vel,
                    radius=0.5 + 0.01 * (idx % 3),
                    mass=1.0 + 0.1 * (idx % 2),
                )
            )
        return out

    for shuffle in (False, True):
        parts_fast = make_particles(shuffle)
        parts_ref = [
            _Particle(p.id, p.position.copy(), p.velocity.copy(), p.radius, p.mass)
            for p in parts_fast
        ]
        fast_solver = InertialPhysicsSolver(bonds, config=cfg, hinges=hinges)
        ref_solver = _FrozenReferenceInertialSolver(bonds, cfg, hinges=hinges)

        stiff = {cid: 20.0 + i for i, cid in enumerate(ids)}
        strain = {cid: 0.20 + 0.01 * (i % 4) for i, cid in enumerate(ids)}
        bend_k = {cid: 2.5 + 0.2 * (i % 3) for i, cid in enumerate(ids)}
        bend_ang = {cid: 0.45 + 0.05 * (i % 3) for i, cid in enumerate(ids)}

        for step_idx in range(40):
            cmds = {cid: math.sin(0.3 * step_idx + i) for i, cid in enumerate(ids)}
            bcmds = {cid: math.cos(0.25 * step_idx - 0.5 * i) for i, cid in enumerate(ids)}
            ext = {ids[0]: (0.1, -0.05), ids[-1]: (-0.08, 0.12)}

            d_fast = fast_solver.step(
                parts_fast,
                cmds,
                external_forces=ext,
                cell_stiffness=stiff,
                cell_max_strain=strain,
                bend_commands=bcmds,
                cell_bend_stiffness=bend_k,
                cell_max_bend_angle=bend_ang,
            )
            d_ref = ref_solver.step(
                parts_ref,
                cmds,
                external_forces=ext,
                cell_stiffness=stiff,
                cell_max_strain=strain,
                bend_commands=bcmds,
                cell_bend_stiffness=bend_k,
                cell_max_bend_angle=bend_ang,
            )
            assert _float_bits(d_fast.max_speed) == _float_bits(d_ref.max_speed)
            assert _float_bits(d_fast.max_overlap) == _float_bits(d_ref.max_overlap)
            assert _float_bits(d_fast.max_bond_length) == _float_bits(d_ref.max_bond_length)
            for pf, pr in zip(parts_fast, parts_ref):
                assert pf.position.tobytes() == pr.position.tobytes()
                assert pf.velocity.tobytes() == pr.velocity.tobytes()


def test_inertial_solver_boundary_first_violation_topology_cache_and_validation() -> None:
    cfg = InertialPhysicsConfig(max_overlap=0.20, max_bond_ratio=1.50, max_distance=1e205)

    # Exact inclusive overlap boundary passes: r_a + r_b = 2.0, limit = 2.0 * 0.80 = 1.60
    exact_ok = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=1.0),
        _Particle("b", np.array([1.6, 0.0]), np.zeros(2), radius=1.0),
    ]
    InertialPhysicsSolver((), config=cfg).inspect(exact_ok)

    # First-violation order: (a, b) dist=1.5 violates, (b, c) dist=0.1 violates worse -> must report (a, b)!
    three = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=1.0),
        _Particle("b", np.array([1.5, 0.0]), np.zeros(2), radius=1.0),
        _Particle("c", np.array([1.6, 0.0]), np.zeros(2), radius=1.0),
    ]
    with pytest.raises(PhysicsFailure) as exc_info:
        InertialPhysicsSolver((), config=cfg).inspect(three)
    assert exc_info.value.reason == "overlap_limit"
    assert exc_info.value.cell_ids == ("a", "b")

    # First-violation bond order: first violating bond reported, exact inclusive bond boundary passes
    b_ab = PhysicalBond("a", "b")
    b_bc = PhysicalBond("b", "c")
    bond_pts = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=1.0),
        _Particle("b", np.array([3.0, 0.0]), np.zeros(2), radius=1.0),  # exact 2.0 * 1.5 = 3.0 ok
        _Particle("c", np.array([6.2, 0.0]), np.zeros(2), radius=1.0),  # dist=3.2 > 3.0 fails
    ]
    with pytest.raises(PhysicsFailure) as bond_exc:
        InertialPhysicsSolver((b_ab, b_bc), config=cfg).inspect(bond_pts)
    assert bond_exc.value.reason == "bond_limit"
    assert bond_exc.value.cell_ids == ("b", "c")

    # Topology cache invalidation on solver.bonds and solver.hinges reassignment or list mutation
    p2 = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=0.5),
        _Particle("b", np.array([1.0, 0.0]), np.zeros(2), radius=0.5),
    ]
    solver = InertialPhysicsSolver((b_ab,), config=cfg)
    solver.step(p2)
    mutable_bonds = [b_ab]
    solver.bonds = mutable_bonds  # type: ignore[assignment]
    solver.step(p2)
    mutable_bonds.append(PhysicalBond("a", "missing"))
    with pytest.raises(ValueError, match="dangling physical bond"):
        solver.step(p2)

    p3 = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=0.5),
        _Particle("b", np.array([1.0, 0.0]), np.zeros(2), radius=0.5),
        _Particle("c", np.array([2.0, 0.0]), np.zeros(2), radius=0.5),
    ]
    h_abc = AngularHinge("a", "b", "c", 0.0)
    solver_h = InertialPhysicsSolver((b_ab, b_bc), config=cfg, hinges=(h_abc,))
    solver_h.step(p3)
    mutable_hinges = [h_abc]
    solver_h.hinges = mutable_hinges  # type: ignore[assignment]
    solver_h.step(p3)
    mutable_hinges.append(AngularHinge("a", "b", "missing", 0.0))
    with pytest.raises(ValueError, match="dangling angular hinge"):
        solver_h.step(p3)

    # Scalar type validation: bool and complex must raise ValueError, np.float64 succeeds
    solver_clean = InertialPhysicsSolver((b_ab,), config=cfg)
    solver_clean.step(
        p2,
        {"a": np.float64(0.25)},  # type: ignore[dict-item]
        cell_stiffness={"a": np.float64(18.0)},  # type: ignore[dict-item]
    )
    with pytest.raises(ValueError, match="invalid interpreted command"):
        solver_clean.step(p2, {"a": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="invalid cell_stiffness"):
        solver_clean.step(p2, cell_stiffness={"a": 1 + 0j})  # type: ignore[dict-item]

    # Overflow inside bond loop raises PhysicsFailure("nonfinite_calculation", "integration")
    huge_cfg = InertialPhysicsConfig(spring_stiffness=1e308, max_bond_ratio=2.5)
    huge_pts = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=0.5),
        _Particle("b", np.array([2.0, 0.0]), np.zeros(2), radius=0.5),
    ]
    with pytest.raises(PhysicsFailure) as over_exc:
        InertialPhysicsSolver((b_ab,), config=huge_cfg).step(huge_pts)
    assert over_exc.value.reason == "nonfinite_calculation"
    assert over_exc.value.stage == "integration"


def test_step2b_champion_oracle_exact_ieee754_when_present() -> None:
    cand_path = Path(
        r"outputs\neat_interpreter_step2b_v1\runs\first\interp_homo_full\seed_2\candidates.jsonl"
    )
    if not cand_path.exists():
        pytest.skip("local Step 2-B run artifact not present")
    rows = [
        json.loads(line)
        for line in cand_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    champ = next(r for r in rows if r["candidate_id"] == "g15:i13")
    cfg = InterpreterArenaConfig(seed=2, condition="interp_homo_full")
    res = evaluate_interpreter_candidate(
        NEATGenome.from_dict(champ["genotype"]),
        InterpreterGenome.from_dict(champ["interpreter_genotype"]),
        cfg,
    )
    assert _float_bits(float(res["displacement"])) == _float_bits(
        7.2393776826559153e-01
    )


def test_parallel_supervisor_reuses_two_concurrent_workers(tmp_path: Path) -> None:
    sync_dir = tmp_path / "sync"
    sync_dir.mkdir()
    tasks = [
        parallel_trials.SuiteTrialTask(
            label=f"trial_{i}",
            out_dir=tmp_path / f"out_{i}",
            config={"slot_tag": i, "sync_dir": str(sync_dir), "require_peer": i < 2},
            template_trial_timeout=10.0,
        )
        for i in range(4)
    ]
    manifest: dict[str, object] = {
        "status": "running",
        "completed_trials": 0,
        "total_trials": 4,
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
    }
    parallel_trials.run_suite_trials(
        tasks=tasks,
        worker_module=__name__,
        worker_func="_rendezvous_worker_task",
        manifest=manifest,
        manifest_path=tmp_path / "suite.json",
        suite_started_perf=time.perf_counter(),
        suite_timeout_seconds=30.0,
        max_workers=2,
    )
    pids = [
        int((tmp_path / f"out_{i}" / "worker_pid.txt").read_text(encoding="utf-8"))
        for i in range(4)
    ]
    assert pids[0] != pids[1], "first two tasks must execute concurrently on distinct PIDs"
    assert set(pids) == {pids[0], pids[1]}, "persistent workers should be reused across trials"
    assert os.getpid() not in set(pids)


def test_parallel_suite_outputs_match_serial_for_interpreter_and_bending(
    tmp_path: Path,
) -> None:
    tpl_i = InterpreterArenaConfig(
        population_size=4,
        generations=1,
        selected_parents=2,
        control_steps=16,
        growth_until_interval=4,
        measure_start_interval=8,
        trial_timeout_seconds=60.0,
    )
    serial_root = tmp_path / "interp_w1"
    parallel_root = tmp_path / "interp_w2"
    execute_interpreter_suite(
        serial_root, seeds=[0], template=tpl_i, suite_timeout_seconds=120.0, max_workers=1
    )
    execute_interpreter_suite(
        parallel_root, seeds=[0], template=tpl_i, suite_timeout_seconds=120.0, max_workers=2
    )
    sum_w1 = compare_interpreter_suite(serial_root, tmp_path / "interp_cmp_w1")
    sum_w2 = compare_interpreter_suite(parallel_root, tmp_path / "interp_cmp_w2")

    for drop_key in ("suite_elapsed_seconds", "compare_elapsed_seconds"):
        sum_w1.pop(drop_key, None)
        sum_w2.pop(drop_key, None)
    for trial_list_key in ("per_trial",):
        for row in sum_w1[trial_list_key]:  # type: ignore[index]
            row.pop("elapsed_seconds", None)
            row.pop("ablation_elapsed_seconds", None)
        for row in sum_w2[trial_list_key]:  # type: ignore[index]
            row.pop("elapsed_seconds", None)
            row.pop("ablation_elapsed_seconds", None)
    assert sum_w1 == sum_w2

    # Check raw trial files for exact match on scientific artifacts
    for rel in (
        "candidates.jsonl",
        "tracker.json",
        "parent_pools.json",
        "species_summary.csv",
        "champion_ablation.json",
    ):
        for rep in ("first", "repeat"):
            for cond in (
                "interp_diff_full",
                "fixed_diff_full",
                "interp_homo_full",
                "interp_diff_asexual",
            ):
                p1 = serial_root / rep / cond / "seed_0" / rel
                p2 = parallel_root / rep / cond / "seed_0" / rel
                assert p1.read_bytes() == p2.read_bytes(), f"mismatch on {rep}/{cond}/{rel}"

    # Verify neat_bending_locomotion max_workers=2 also completes and passes compare_bending_suite
    tpl_b = BendingArenaConfig(
        population_size=4,
        generations=1,
        selected_parents=2,
        control_steps=16,
        growth_until_interval=4,
        measure_start_interval=8,
        trial_timeout_seconds=60.0,
    )
    bend_root = tmp_path / "bend_w2"
    execute_bending_suite(
        bend_root, seeds=[0], template=tpl_b, suite_timeout_seconds=120.0, max_workers=2
    )
    sum_b = compare_bending_suite(bend_root, tmp_path / "bend_cmp_w2")
    assert sum_b["repeat_matches"] is True


@pytest.mark.parametrize(
    ("trial_timeout", "suite_timeout"),
    [(2.5, 25.0), (25.0, 2.5)],
)
def test_parallel_supervisor_kills_stalled_worker_and_grandchild(
    tmp_path: Path, trial_timeout: float, suite_timeout: float
) -> None:
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    tasks = [
        parallel_trials.SuiteTrialTask(
            label=f"stall_{i}",
            out_dir=tmp_path / f"stall_{i}",
            config={"idx": i, "pid_dir": str(pid_dir)},
            template_trial_timeout=trial_timeout,
        )
        for i in range(2)
    ]
    manifest: dict[str, object] = {
        "status": "running",
        "completed_trials": 0,
        "total_trials": 2,
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
    }
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        parallel_trials.run_suite_trials(
            tasks=tasks,
            worker_module=__name__,
            worker_func="_stalled_grandchild_worker_task",
            manifest=manifest,
            manifest_path=tmp_path / "suite.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=suite_timeout,
            max_workers=2,
            hard_kill_grace_seconds=0.3,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"supervisor took too long to terminate stalled workers: {elapsed:.2f}s"

    saved_manifest = json.loads((tmp_path / "suite.json").read_text(encoding="utf-8"))
    assert saved_manifest["status"] == "failed"
    assert saved_manifest["active_trial"] is None
    assert saved_manifest["active_trials"] == []

    pid_files = list(pid_dir.glob("pids_*.json"))
    assert pid_files, "expected stalled worker to record worker + grandchild PIDs before timeout"
    deadline = time.monotonic() + 2.0
    for pf in pid_files:
        rec = json.loads(pf.read_text(encoding="utf-8"))
        while time.monotonic() < deadline and (
            _pid_is_alive(int(rec["worker_pid"]))
            or _pid_is_alive(int(rec["grandchild_pid"]))
        ):
            time.sleep(0.05)
        assert not _pid_is_alive(int(rec["worker_pid"])), "worker survived timeout cleanup"
        assert not _pid_is_alive(int(rec["grandchild_pid"])), "grandchild survived Job Object cleanup"


def test_parallel_supervisor_fail_closed_containment_and_abrupt_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Abrupt worker crash (os._exit) never deadlocks IPC and fails cleanly
    crash_manifest: dict[str, object] = {
        "status": "running",
        "completed_trials": 0,
        "total_trials": 1,
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
    }
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        parallel_trials.run_suite_trials(
            tasks=[
                parallel_trials.SuiteTrialTask(
                    label="crash_0",
                    out_dir=tmp_path / "crash_0",
                    config={},
                    template_trial_timeout=10.0,
                )
            ],
            worker_module=__name__,
            worker_func="_abrupt_exit_worker_task",
            manifest=crash_manifest,
            manifest_path=tmp_path / "crash_suite.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=15.0,
            max_workers=2,
        )

    # 2. Forced containment failure fails closed BEFORE worker runs trial function
    def _broken_containment(pid: int):
        raise RuntimeError("simulated containment failure")

    monkeypatch.setattr(parallel_trials, "_contain_worker_process", _broken_containment)
    ran_dir = tmp_path / "never_ran"
    with pytest.raises(RuntimeError, match="simulated containment failure"):
        parallel_trials.run_suite_trials(
            tasks=[
                parallel_trials.SuiteTrialTask(
                    label="never_0",
                    out_dir=ran_dir,
                    config={"idx": 0, "pid_dir": str(tmp_path)},
                    template_trial_timeout=10.0,
                )
            ],
            worker_module=__name__,
            worker_func="_stalled_grandchild_worker_task",
            manifest=dict(crash_manifest),
            manifest_path=tmp_path / "fail_closed_suite.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=15.0,
            max_workers=2,
        )
    assert not ran_dir.exists(), "worker must never execute trial code before containment succeeds"

    # 3. Delayed containment proves trial execution starts strictly AFTER containment completes
    orig_contain = parallel_trials._WindowsJobContainment if os.name == "nt" else None
    events: list[tuple[str, float]] = []

    def _delayed_containment(pid: int, slot_dir: Path | None = None):
        time.sleep(0.15)
        events.append(("contained", time.time()))
        if orig_contain is not None:
            # Delegate to real Win32 containment via original module logic
            monkeypatch.undo()
            return parallel_trials._contain_worker_process(pid, slot_dir)
        raise RuntimeError("unexpected platform")

    if os.name == "nt":
        monkeypatch.setattr(parallel_trials, "_contain_worker_process", _delayed_containment)
        delay_out = tmp_path / "delayed_0"
        parallel_trials.run_suite_trials(
            tasks=[
                parallel_trials.SuiteTrialTask(
                    label="delayed_0",
                    out_dir=delay_out,
                    config={"slot_tag": 99, "sync_dir": str(tmp_path), "require_peer": False},
                    template_trial_timeout=15.0,
                )
            ],
            worker_module=__name__,
            worker_func="_rendezvous_worker_task",
            manifest=dict(crash_manifest),
            manifest_path=tmp_path / "delayed_suite.json",
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=15.0,
            max_workers=2,
        )
        assert events and events[0][0] == "contained"
        worker_mtime = (delay_out / "worker_pid.txt").stat().st_mtime
        assert worker_mtime >= events[0][1] - 0.01


def test_parallel_supervisor_main_module_unpickling_and_exception_preservation(
    tmp_path: Path,
) -> None:
    # 1. Subprocess script where __name__ == "__main__" defines a dataclass config and runs --workers 2
    script = tmp_path / "cli_main_driver.py"
    script.write_text(
        """from dataclasses import dataclass
from pathlib import Path
import time
from experiments.body_observation.parallel_trials import SuiteTrialTask, run_suite_trials

@dataclass(frozen=True)
class MainDefinedConfig:
    tag: str
    trial_timeout_seconds: float = 10.0

def run_main_trial(cfg: MainDefinedConfig, out_dir: Path) -> None:
    if not isinstance(cfg, MainDefinedConfig):
        raise TypeError(f"expected MainDefinedConfig, got {type(cfg)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ok.txt").write_text(cfg.tag, encoding="utf-8")

if __name__ == "__main__":
    import sys
    base = Path(sys.argv[1])
    manifest = {"status": "running", "completed_trials": 0, "total_trials": 2}
    tasks = [
        SuiteTrialTask(f"t_{i}", base / f"t_{i}", MainDefinedConfig(tag=f"v{i}"), 10.0)
        for i in range(2)
    ]
    run_suite_trials(
        tasks=tasks,
        worker_module="__main__",
        worker_func="run_main_trial",
        manifest=manifest,
        manifest_path=base / "suite.json",
        suite_started_perf=time.perf_counter(),
        suite_timeout_seconds=30.0,
        max_workers=2,
    )
""",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    out_main = tmp_path / "main_run"
    out_main.mkdir()
    completed = subprocess.run(
        [sys.executable, str(script), str(out_main)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (out_main / "t_0" / "ok.txt").read_text(encoding="utf-8") == "v0"
    assert (out_main / "t_1" / "ok.txt").read_text(encoding="utf-8") == "v1"

    # 2. Original worker exception class names (ValueError, TimeoutExpired) preserved in suite.json
    ve_manifest: dict[str, object] = {"status": "running", "completed_trials": 0, "total_trials": 1}
    ve_path = tmp_path / "ve_suite.json"
    with pytest.raises(RuntimeError, match="ValueError"):
        parallel_trials.run_suite_trials(
            tasks=[parallel_trials.SuiteTrialTask("ve_0", tmp_path / "ve_0", {}, 10.0)],
            worker_module=__name__,
            worker_func="_value_error_worker_task",
            manifest=ve_manifest,
            manifest_path=ve_path,
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=15.0,
            max_workers=2,
        )
    assert json.loads(ve_path.read_text(encoding="utf-8"))["failure"]["exception"] == "ValueError"

    te_manifest: dict[str, object] = {"status": "running", "completed_trials": 0, "total_trials": 1}
    te_path = tmp_path / "te_suite.json"
    with pytest.raises(TimeoutError, match="TimeoutExpired"):
        parallel_trials.run_suite_trials(
            tasks=[parallel_trials.SuiteTrialTask("te_0", tmp_path / "te_0", {}, 10.0)],
            worker_module=__name__,
            worker_func="_timeout_expired_worker_task",
            manifest=te_manifest,
            manifest_path=te_path,
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=15.0,
            max_workers=2,
        )
    assert json.loads(te_path.read_text(encoding="utf-8"))["failure"]["exception"] == "TimeoutExpired"


