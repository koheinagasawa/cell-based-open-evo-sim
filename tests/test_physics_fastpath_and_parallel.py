"""Differential bit-exactness and bounded parallel-supervisor tests."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import NoReturn

import numpy as np
import pytest

from experiments.body_observation import disturbance as disturbance_mod
from experiments.body_observation import runner as body_runner
from experiments.body_observation.neat_adhesion_evolution import (
    AdhesionArenaConfig,
    _build_handbuilt_warren_truss,
    _part_a_oscillator_drive_cppn,
    build_adhesion_physics_config,
)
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
from experiments.shared_lifecycle.chemical_plume_evolution import (
    ChemicalPlumeEvolutionConfig,
    minimal_hinged_bending_founder_25in,
)
from simulation.bending_organism import (
    AdhesionConfig,
    BendingOrganismWorld,
    hinges_for_new_birth,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NEATGenome, NodeGene
from simulation.interpreter_genome import InterpreterGenome
import simulation.minimal_organism as minimal_mod
from simulation.minimal_organism import MinimalOrganismWorld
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
import simulation.shared_lifecycle as shared_mod
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    SharedLifecycleWorld,
)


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


# ---------------------------------------------------------------------------
# Hot-path batching, CPPN compiled plan, and parallel pytest runner tests
# (Pre-edit HEAD 137481f golden digests and failure literals)
# ---------------------------------------------------------------------------

_HEAD_137481F_W1_GOLDEN = {
    "time": 200,
    "physics_steps": 2000,
    "n_cells": 16,
    "n_bonds": 15,
    "n_hinges": 14,
    "snapshot_sha256": "3e9812c25ebbdd20bb60674eddba3f94f200429820c04e589a8965906ee5e222",
    "events_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    "bytes_sha256": "9f8cd6b3d4e849881576b1e3606a9c732d005c42ff1f133059cee2dc3ea1eaa5",
}

_HEAD_137481F_W2_GOLDEN = {
    "time": 100,
    "physics_steps": 2000,
    "n_cells": 32,
    "n_bonds": 61,
    "n_hinges": 0,
    "snapshot_sha256": "8d3ca0ea4ab0e64f2d923b94effd919f512d09db247053cb09b9cc1387d7a1c5",
    "events_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    "bytes_sha256": "04465b68caa360f9e3e34e03067a0d921faf91a2b33fd3816854166777d8eeb6",
}

_HEAD_137481F_W3_GOLDEN = {
    "time": 150,
    "physics_steps": 3000,
    "n_cells": 21,
    "n_bonds": 6,
    "n_hinges": 2,
    "snapshot_sha256": "4c758c89cf9b53899c82fbf80785f0096c4bb2b5cac70f8fe0fdccbf9d66ebeb",
    "events_sha256": "ea3a86db837acd4d39743a9dfe7ba7df43dbf06d0df889f6871f0df8870deabf",
    "bytes_sha256": "adbd132efe2b87584d2bd3568fb80c55694dcf7a5145f3530f70c313f6858b75",
    "balance_sha256": "987c8ad5363fcdd197dfdbd6228f3d7d3fd6deee627e524c307ad3fbbe51e3eb",
}

_HEAD_137481F_EXTINCT_GOLDENS = {
    False: {
        "time": 2,
        "physics_steps": 20,
        "snapshot_sha256": "8f3e38e6487c27bc7aed9cbbdad1dceed4e11dfbe278c086ceb112e08c061940",
        "events_sha256": "80c965356dbe92f44d51fb1d9691da1dedd5ae4ee809c4a985a1211669a7ff25",
    },
    True: {
        "time": 2,
        "physics_steps": 20,
        "snapshot_sha256": "876fed343dc90c892bd80134c9cbe13ff19202ad19ae31ea397c6f493a661233",
        "events_sha256": "80c965356dbe92f44d51fb1d9691da1dedd5ae4ee809c4a985a1211669a7ff25",
    },
}

_HEAD_137481F_FAILURE_GOLDENS = {
    "bending__bond_limit__k0": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "d7711d1d80aadc0588981b0c7815f765eb03d6fbba91c31c752d29d42f9f5bb7", 0, "bond_limit", "physics", 0.01, (0.0, 0.0, 0.0), "4eae02ff84c111efb0e976392de4b0b940991d2233a3d21c809b7e8e7e4ffa88", "866c147c61dab780f8467b719e99a0c34f5b70ceeefd17a9b9c2cdafb9c4fd7e", "ab14af6965c05706c7404526762d37d433b6e6c897564728fbbf28cb1a9d47e7"),
    "bending__bond_limit__k3": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "f3e732bce31bdbab14e5115eb6130f18da018a058a83d39d9e92a5eb3efcd2d4", 3, "bond_limit", "physics", 0.04, (1.5, 0.0, 1.18854423630477), "40e1767b93fb24ac2c6f8c9a1b3ce11503fee7d8da41344da4a1af9f79fd114f", "aa4c8f58126097c58d5e10113209b18ba22c7a26b6e3baa7f1521e79aa633a98", "7af18a13c52f95818e5f0e8e7269bc8ecfd86da22681283d981e069376e2c485"),
    "bending__degenerate_hinge__k0": ("PhysicsFailure", "degenerate_hinge", "integration", ("cell-000000", "cell-000001", "cell-000002"), "097ba07f64060c72183521682aaa3e2d63e27674272f75e44d07522b15467759", 0, "degenerate_hinge", "physics", 0.0, (0.0, 0.0, 0.0), "04cec3ca3a82a62a78c7d879d4efbaac42564d7cb64d982752a9a8ec5478cc89", "b3599e176bd8222cf603e2dfd2b114f3b6235c190beaa3fccbf8e66617af5e0d", "997806a3ea3b197ab7e6077e8ef872869e85e4da407f1ad9f2adf8258a533f67"),
    "bending__degenerate_hinge__k3": ("PhysicsFailure", "degenerate_hinge", "integration", ("cell-000000", "cell-000001", "cell-000002"), "434458bede20672284f03c69dd019c5f404592cec33d31fc9fa1c02bedd7365e", 3, "degenerate_hinge", "physics", 0.03, (2.0, 0.9999995, 1.0540693893437822), "da600087a92ad800c1eba966eaa24771578fdcb9ac99ed41aac022378c7a35e9", "d459e0be8218215a9217fd8e0f20bee1cbb48c2d6f74a1532e6ced08c37e2bd7", "eb16c6e52b15b617a6e946e1394d0e38ca968ff827467436bf7ed45bd519f5c3"),
    "bending__distance_limit__k0": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "baa4f2c7815007139485010765e128bc5ed265203967d004c8df2e59c0f0ccde", 0, "distance_limit", "physics", 0.01, (0.0, 0.0, 0.0), "ff513a7ea6daad4200eef8d85886ec8704d3c143cd0cda29aa05fd849829c5c6", "3f00c17a36683dcd3122cdb1508f1ad85e6094135a7c913ee9d23bed249f90e0", "a7cbb0228dc5f62b53ff40b3536639ea418a52b9622394e95fd6017b3eaf2b03"),
    "bending__distance_limit__k3": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "6cbc907f78b83aca80ce9849b188969f46312703904a043704054df07c342038", 3, "distance_limit", "physics", 0.04, (5.0, 0.0, 0.0), "663cba9bf7a2d29b82e0af5aa5192911ef728c5597224c8c76c05ace50ee4901", "8d710cd139400e44ce7045de58cb0bd6667c781fd8452320b645e33df499858d", "fe0c5a61cd87929a9fddd2c768b9e5ed031cda03d17caf926f4b31e66097de2d"),
    "bending__drag_stability_limit__k0": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000",), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", 0, "drag_stability_limit", "physics", 0.0, (0.0, 0.0, 0.0), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", "23bb320b3785cd649635f38e0dbe2653da963799f08fab88b10cda3d8f800835", "b5d368bb65145267f4de042098b3634cbdd1c7bc42ef6481f7f27ef9104ba1a5"),
    "bending__drag_stability_limit__k3": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000", "cell-000001"), "58d6df025d005238fa241eef414e2d00fdb43ccf8a67fe844d9ecb301636f2f5", 3, "drag_stability_limit", "physics", 0.03, (2.228012344481738, 0.015454389238999555, 0.0), "2affcd55fd9c9558c422f42aff71eb5d084fb878a51182ee3b96ab1d48fc08c1", "5739057a7b3f505f0e6fb9e9ad4c505af3579808d3715a30468a8a91f4da36ca", "d1dbaf202fdd45d16fba6346a8ea700dcedf605826316406ab426f52273abe38"),
    "bending__nonfinite_calculation__k0": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", 0, "nonfinite_calculation", "physics", 0.0, (0.0, 0.0, 0.0), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", "39f5324c721eb563f3faa6aea9c556113c773e52a6fe006d0201d54feb323d79", "2a1337a6330b710b86322dcd298597385120ee6bb8420e616be010a35d91796f"),
    "bending__nonfinite_calculation__k3": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", 3, "nonfinite_calculation", "physics", 0.03, (1.797499999946105e+308, 0.0, 0.0), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", "8269bccecf184fae7c74b6603caa8b8fca0f15471eb882a7793536aab12043c0", "eed2dfbeb56dc767893db8143b4d935fae4663015d64eac61ea9d0b2c33d0230"),
    "bending__overlap_limit__k0": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "198b0fedebdb44f370411c6a5a804d852d9df31a546b023f2620293ff8d103e3", 0, "overlap_limit", "physics", 0.01, (0.0, 0.0, 0.0), "bc726a0d3ce4c948a48ab77de116db5b7e93bfe23aa29b62425d6652bbb594b8", "12b8531155fe1c11458b8806bcdd5a7ca29640c370ed4d776d1da089f2fc2824", "54690d5546f7a39d83d9cea6fa482b100ad40128ac837638490caffcd78128a8"),
    "bending__overlap_limit__k3": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "28fcad5525b436e4417a0c169462086d4cdf4b60f791f6ea83f2071a69c88372", 3, "overlap_limit", "physics", 0.04, (1.7, 0.18062661625097387, 0.92), "2d92786f8f2ebacb4b20f353b78078cf1981a0ba42255e63c7ec95486760d6b2", "d25679d70563484c4d8436b870f156263094b0c5d8a3e4234ddd221220ecf3f6", "67464d6abd7bee9574ce0313c10a2c1d2b82b0d51efdbf0b4673a4a5a473bce5"),
    "bending__speed_limit__k0": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "c0d59217d0e2d2abcefffa0001afa0a01536ad6d8ec5cf3df1406de2dc6d55aa", 0, "speed_limit", "physics", 0.01, (0.0, 0.0, 0.0), "f111061441ba15d51a746da5e5ff49810e253bf6b7fa94eaf144f3539b7794c5", "e45f367548fd13380a76fec164b6e03d634f1fe117b08a7f5ca53c159466a979", "b7da8c578de1735c58a227158eeda8dc6db72682904ea4450c0c309feffff272"),
    "bending__speed_limit__k3": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "2de2fc1f0139081e62cb24fda8c276e879d809083815cf0dfe5709858e385120", 3, "speed_limit", "physics", 0.04, (0.94977502049935, 0.0, 0.0), "47a8b60910cc01640bca52c832e6dbfb21a365b4570cbca57262377b0d175d31", "d7f4a503a386d2567c5bcf1b784c2d8430e6f039505d744c4e0810cb3c9c01ad", "c437a64a1c31c09a67f2ad990e16f193b297cca90f7eb83968aeb2a24e2e341d"),
    "bending__timeout__k0": ("TimeoutError", None, None, None, None, 0, "timeout", "physics", 0.0, (0.0, 0.0, 0.0), "9b10d88d14fd73d0afcac60a0f7bea6d99958b036e1aee9bbe15e27326c40ae1", "99ff8448d55f05197cfa8adfb5c5c045746156aa0707d2850fffe2ec07a2d39b", "91fc8bae4cdd99b698f955e113908443082566711e95ab333dbb61185af86462"),
    "bending__timeout__k3": ("TimeoutError", None, None, None, None, 3, "timeout", "physics", 0.03, (0.5, 0.029007628480000047, 1.0), "42ae51154d4e910b24b6801a7f37fbe00750ae519e5e904fdb9ad67dd7f9b50c", "c5e921b91afa4c00d638e7855d445831ff28e0437b1b196045bb1b843705b289", "ca87e24b603726a5720ad2425eb2142b79ea089e22aa8215c7522e69833c1a59"),
    "minimal__bond_limit__k0": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "c28d6b9b06e709464b4635c1921db3236586b8d05416c9831de169d77a9acd8e", 0, "bond_limit", "physics", 0.01, (0.0, 0.0, 0.0), "4eae02ff84c111efb0e976392de4b0b940991d2233a3d21c809b7e8e7e4ffa88", "ae75ebe5256efc46d3e12ba1ed7ca93fd30fbde7d16fb91b83f03ff1bb08751e", "ab14af6965c05706c7404526762d37d433b6e6c897564728fbbf28cb1a9d47e7"),
    "minimal__bond_limit__k3": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "caf596d158a86ce632ad11bac9d582890f12e38b48ac0a546c5cf74500a908b1", 3, "bond_limit", "physics", 0.04, (1.5, 0.0, 1.1899676025719281), "fe771fea6618d8b2df61c940ef53b6e2bb54e857c13c11bc6be9cb694d6586b5", "d7f40ba3215adc7932c9ebde0b13cb27c07df1a14c716ebdc3a63c5225b1e911", "7af18a13c52f95818e5f0e8e7269bc8ecfd86da22681283d981e069376e2c485"),
    "minimal__distance_limit__k0": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "baa4f2c7815007139485010765e128bc5ed265203967d004c8df2e59c0f0ccde", 0, "distance_limit", "physics", 0.01, (0.0, 0.0, 0.0), "ff513a7ea6daad4200eef8d85886ec8704d3c143cd0cda29aa05fd849829c5c6", "9d51e4476c3f0a500703cc3e46d995899a88820e88ef22eb7e2b90d749333ae9", "a7cbb0228dc5f62b53ff40b3536639ea418a52b9622394e95fd6017b3eaf2b03"),
    "minimal__distance_limit__k3": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "6cbc907f78b83aca80ce9849b188969f46312703904a043704054df07c342038", 3, "distance_limit", "physics", 0.04, (5.0, 0.0, 0.0), "663cba9bf7a2d29b82e0af5aa5192911ef728c5597224c8c76c05ace50ee4901", "eedee8b535a23ebc5c61803060407d2af1db23fe2128e65e2a960b02f7bcfcd2", "fe0c5a61cd87929a9fddd2c768b9e5ed031cda03d17caf926f4b31e66097de2d"),
    "minimal__drag_stability_limit__k0": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000",), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", 0, "drag_stability_limit", "physics", 0.0, (0.0, 0.0, 0.0), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", "5bb4748c71c6585184215e643fbf0d3f1db39f2024c8bc7dc0ad50f729f60ceb", "b5d368bb65145267f4de042098b3634cbdd1c7bc42ef6481f7f27ef9104ba1a5"),
    "minimal__drag_stability_limit__k3": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000", "cell-000001"), "58d6df025d005238fa241eef414e2d00fdb43ccf8a67fe844d9ecb301636f2f5", 3, "drag_stability_limit", "physics", 0.03, (2.228012344481738, 0.015454389238999555, 0.0), "2affcd55fd9c9558c422f42aff71eb5d084fb878a51182ee3b96ab1d48fc08c1", "0bad6ba708dfa6349237f6ba18f69e454ceec769ae08d53c27656fbf6729a5ca", "d1dbaf202fdd45d16fba6346a8ea700dcedf605826316406ab426f52273abe38"),
    "minimal__nonfinite_calculation__k0": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", 0, "nonfinite_calculation", "physics", 0.0, (0.0, 0.0, 0.0), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", "9eaaf6e58a6c051ad63abad929345c1c3b46527493e6c799893c69424e2c091c", "2a1337a6330b710b86322dcd298597385120ee6bb8420e616be010a35d91796f"),
    "minimal__nonfinite_calculation__k3": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", 3, "nonfinite_calculation", "physics", 0.03, (1.797499999946105e+308, 0.0, 0.0), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", "1acb918e56d4788d8958368495d1b1c64d23df293af7d5b0bbc3af22b5b62fd8", "eed2dfbeb56dc767893db8143b4d935fae4663015d64eac61ea9d0b2c33d0230"),
    "minimal__overlap_limit__k0": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "a7f5f0edca9aabe9e8db8040784d93c9c98ef2947c9ccf4420ad8ad130f71498", 0, "overlap_limit", "physics", 0.01, (0.0, 0.0, 0.0), "bc726a0d3ce4c948a48ab77de116db5b7e93bfe23aa29b62425d6652bbb594b8", "1cffeda5c147deb081021d83d5c2eb887940a43629f51875443dda9af65f9de3", "54690d5546f7a39d83d9cea6fa482b100ad40128ac837638490caffcd78128a8"),
    "minimal__overlap_limit__k3": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "50eda3f56505436431ff8e7d261cbc3702a6cd8e95fd8ee9338c3372857e405e", 3, "overlap_limit", "physics", 0.04, (1.7, 0.1818441138914495, 0.92), "2bcca66732182dfb7cd8796a44319e7cd45cf705f4e8f0d534ac39748094f8da", "08efcfa89caded0bb9776909db23c890c3f2e2e4a30192c52bd87c6f22a631e4", "67464d6abd7bee9574ce0313c10a2c1d2b82b0d51efdbf0b4673a4a5a473bce5"),
    "minimal__speed_limit__k0": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "c0d59217d0e2d2abcefffa0001afa0a01536ad6d8ec5cf3df1406de2dc6d55aa", 0, "speed_limit", "physics", 0.01, (0.0, 0.0, 0.0), "f111061441ba15d51a746da5e5ff49810e253bf6b7fa94eaf144f3539b7794c5", "514c614fc87deef31b82b162b7c4014113d97cd71c3f9519075b48000b105dc6", "b7da8c578de1735c58a227158eeda8dc6db72682904ea4450c0c309feffff272"),
    "minimal__speed_limit__k3": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "2de2fc1f0139081e62cb24fda8c276e879d809083815cf0dfe5709858e385120", 3, "speed_limit", "physics", 0.04, (0.94977502049935, 0.0, 0.0), "47a8b60910cc01640bca52c832e6dbfb21a365b4570cbca57262377b0d175d31", "1a232c3d8c19909499f4b18ea554d7a0a2794803f7cf39864bc6c4550bb85b47", "c437a64a1c31c09a67f2ad990e16f193b297cca90f7eb83968aeb2a24e2e341d"),
    "minimal__timeout__k0": ("TimeoutError", None, None, None, None, 0, "timeout", "physics", 0.0, (0.0, 0.0, 0.0), "9b10d88d14fd73d0afcac60a0f7bea6d99958b036e1aee9bbe15e27326c40ae1", "3b80ac1ff8529bc8c1ba87a268b9e480dfe041ed797e79f8f9c5fd09cf1541a5", "91fc8bae4cdd99b698f955e113908443082566711e95ab333dbb61185af86462"),
    "minimal__timeout__k3": ("TimeoutError", None, None, None, None, 3, "timeout", "physics", 0.03, (0.5, 0.029007628480000047, 1.0), "42ae51154d4e910b24b6801a7f37fbe00750ae519e5e904fdb9ad67dd7f9b50c", "88e942cdffc340e7b33134ec28c038fc9fa3fa6b2dccee945521f629e9dcdd90", "ca87e24b603726a5720ad2425eb2142b79ea089e22aa8215c7522e69833c1a59"),
    "shared_bending__bond_limit__k0": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "d7711d1d80aadc0588981b0c7815f765eb03d6fbba91c31c752d29d42f9f5bb7", 0, "bond_limit", "physics", 0.01, (0.0, 0.0, 0.0), "4eae02ff84c111efb0e976392de4b0b940991d2233a3d21c809b7e8e7e4ffa88", "089bae9ad9c58b1900c17bd3615c4998626bd372895fbdc7387e43fb68afef80", "ab14af6965c05706c7404526762d37d433b6e6c897564728fbbf28cb1a9d47e7"),
    "shared_bending__bond_limit__k3": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "f3e732bce31bdbab14e5115eb6130f18da018a058a83d39d9e92a5eb3efcd2d4", 3, "bond_limit", "physics", 0.04, (1.5, 0.0, 1.18854423630477), "40e1767b93fb24ac2c6f8c9a1b3ce11503fee7d8da41344da4a1af9f79fd114f", "98e9bfb2c6dc300cdbdcbdbcd219cafedde6046825d996dc7354fb9548570284", "7af18a13c52f95818e5f0e8e7269bc8ecfd86da22681283d981e069376e2c485"),
    "shared_bending__degenerate_hinge__k0": ("PhysicsFailure", "degenerate_hinge", "integration", ("cell-000000", "cell-000001", "cell-000002"), "097ba07f64060c72183521682aaa3e2d63e27674272f75e44d07522b15467759", 0, "degenerate_hinge", "physics", 0.0, (0.0, 0.0, 0.0), "04cec3ca3a82a62a78c7d879d4efbaac42564d7cb64d982752a9a8ec5478cc89", "f7726d2bacbe1275a3219148e80fe0826e61122c25a649b73cd54060d86e9dfc", "997806a3ea3b197ab7e6077e8ef872869e85e4da407f1ad9f2adf8258a533f67"),
    "shared_bending__degenerate_hinge__k3": ("PhysicsFailure", "degenerate_hinge", "integration", ("cell-000000", "cell-000001", "cell-000002"), "434458bede20672284f03c69dd019c5f404592cec33d31fc9fa1c02bedd7365e", 3, "degenerate_hinge", "physics", 0.03, (2.0, 0.9999995, 1.0540693893437822), "da600087a92ad800c1eba966eaa24771578fdcb9ac99ed41aac022378c7a35e9", "13ca91d263fa7f2812281639827c6157c231785f21ee04693f2caf731a32f672", "eb16c6e52b15b617a6e946e1394d0e38ca968ff827467436bf7ed45bd519f5c3"),
    "shared_bending__distance_limit__k0": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "baa4f2c7815007139485010765e128bc5ed265203967d004c8df2e59c0f0ccde", 0, "distance_limit", "physics", 0.01, (0.0, 0.0, 0.0), "ff513a7ea6daad4200eef8d85886ec8704d3c143cd0cda29aa05fd849829c5c6", "48e47490c34490bbbed6bdd5a3b621e1a40937fbb43cb73d1f74fb01dd309b6f", "a7cbb0228dc5f62b53ff40b3536639ea418a52b9622394e95fd6017b3eaf2b03"),
    "shared_bending__distance_limit__k3": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "6cbc907f78b83aca80ce9849b188969f46312703904a043704054df07c342038", 3, "distance_limit", "physics", 0.04, (5.0, 0.0, 0.0), "663cba9bf7a2d29b82e0af5aa5192911ef728c5597224c8c76c05ace50ee4901", "e8969d2593a1229a8947937e22654172493c252654bab24803845e658612c3ee", "fe0c5a61cd87929a9fddd2c768b9e5ed031cda03d17caf926f4b31e66097de2d"),
    "shared_bending__drag_stability_limit__k0": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000",), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", 0, "drag_stability_limit", "physics", 0.0, (0.0, 0.0, 0.0), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", "2b32b1cc6f48f08e1f722dcffa2b02352a60b6d8e5c08d7b9670db3a074609ee", "b5d368bb65145267f4de042098b3634cbdd1c7bc42ef6481f7f27ef9104ba1a5"),
    "shared_bending__drag_stability_limit__k3": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000", "cell-000001"), "58d6df025d005238fa241eef414e2d00fdb43ccf8a67fe844d9ecb301636f2f5", 3, "drag_stability_limit", "physics", 0.03, (2.228012344481738, 0.015454389238999555, 0.0), "2affcd55fd9c9558c422f42aff71eb5d084fb878a51182ee3b96ab1d48fc08c1", "a887ba66600f8a66e769d993d56fa830f63ab8d997cacaf3440415e8bb336b0c", "d1dbaf202fdd45d16fba6346a8ea700dcedf605826316406ab426f52273abe38"),
    "shared_bending__nonfinite_calculation__k0": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", 0, "nonfinite_calculation", "physics", 0.0, (0.0, 0.0, 0.0), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", "3b20df25e49bd675121be2b1c8bf08a04f18a562ee8f1796b6fd9f5afc9177b9", "2a1337a6330b710b86322dcd298597385120ee6bb8420e616be010a35d91796f"),
    "shared_bending__nonfinite_calculation__k3": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", 3, "nonfinite_calculation", "physics", 0.03, (1.797499999946105e+308, 0.0, 0.0), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", "633b3766e37509b5f652f8df6a1e1feb1d0716b712e86673fe52807b3e939418", "eed2dfbeb56dc767893db8143b4d935fae4663015d64eac61ea9d0b2c33d0230"),
    "shared_bending__overlap_limit__k0": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "198b0fedebdb44f370411c6a5a804d852d9df31a546b023f2620293ff8d103e3", 0, "overlap_limit", "physics", 0.01, (0.0, 0.0, 0.0), "bc726a0d3ce4c948a48ab77de116db5b7e93bfe23aa29b62425d6652bbb594b8", "a9b067e1e0c101069979955b5362c4e2126a47102af1094e07425975d2c55dcf", "54690d5546f7a39d83d9cea6fa482b100ad40128ac837638490caffcd78128a8"),
    "shared_bending__overlap_limit__k3": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "28fcad5525b436e4417a0c169462086d4cdf4b60f791f6ea83f2071a69c88372", 3, "overlap_limit", "physics", 0.04, (1.7, 0.18062661625097387, 0.92), "2d92786f8f2ebacb4b20f353b78078cf1981a0ba42255e63c7ec95486760d6b2", "019725cb5ec1552b3f75b766791e37ba8336429ef4003da3e0cbd6aa9b4f8f38", "67464d6abd7bee9574ce0313c10a2c1d2b82b0d51efdbf0b4673a4a5a473bce5"),
    "shared_bending__speed_limit__k0": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "c0d59217d0e2d2abcefffa0001afa0a01536ad6d8ec5cf3df1406de2dc6d55aa", 0, "speed_limit", "physics", 0.01, (0.0, 0.0, 0.0), "f111061441ba15d51a746da5e5ff49810e253bf6b7fa94eaf144f3539b7794c5", "839267a64be8be63d2c36eb71f2b109445d7afc607521cfccefe505d69a99677", "b7da8c578de1735c58a227158eeda8dc6db72682904ea4450c0c309feffff272"),
    "shared_bending__speed_limit__k3": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "2de2fc1f0139081e62cb24fda8c276e879d809083815cf0dfe5709858e385120", 3, "speed_limit", "physics", 0.04, (0.94977502049935, 0.0, 0.0), "47a8b60910cc01640bca52c832e6dbfb21a365b4570cbca57262377b0d175d31", "5b794273cd14bf6d50759c2ffc9bafe3712057795d7c9ce20e7bf56c596ddfb3", "c437a64a1c31c09a67f2ad990e16f193b297cca90f7eb83968aeb2a24e2e341d"),
    "shared_bending__timeout__k0": ("TimeoutError", None, None, None, None, 0, "timeout", "physics", 0.0, (0.0, 0.0, 0.0), "9b10d88d14fd73d0afcac60a0f7bea6d99958b036e1aee9bbe15e27326c40ae1", "249cf5e611caef4c70c0757955be211f85b4e35d9a49445b7af9fef4c7559497", "91fc8bae4cdd99b698f955e113908443082566711e95ab333dbb61185af86462"),
    "shared_bending__timeout__k3": ("TimeoutError", None, None, None, None, 3, "timeout", "physics", 0.03, (0.5, 0.029007628480000047, 1.0), "42ae51154d4e910b24b6801a7f37fbe00750ae519e5e904fdb9ad67dd7f9b50c", "adbe945afd3a3418739256e4f3b7e10d3ceae18cb5d6ab48e2aa5bc984cdde5c", "ca87e24b603726a5720ad2425eb2142b79ea089e22aa8215c7522e69833c1a59"),
    "shared_plain__bond_limit__k0": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "c28d6b9b06e709464b4635c1921db3236586b8d05416c9831de169d77a9acd8e", 0, "bond_limit", "physics", 0.01, (0.0, 0.0, 0.0), "4eae02ff84c111efb0e976392de4b0b940991d2233a3d21c809b7e8e7e4ffa88", "b31e8e480b9100a8742faaaa00ce953927b6c62724f02c8bf8272992a86bc123", "ab14af6965c05706c7404526762d37d433b6e6c897564728fbbf28cb1a9d47e7"),
    "shared_plain__bond_limit__k3": ("PhysicsFailure", "bond_limit", "after", ("cell-000000", "cell-000001"), "caf596d158a86ce632ad11bac9d582890f12e38b48ac0a546c5cf74500a908b1", 3, "bond_limit", "physics", 0.04, (1.5, 0.0, 1.1899676025719281), "fe771fea6618d8b2df61c940ef53b6e2bb54e857c13c11bc6be9cb694d6586b5", "29bce0cf9af2385a5607e133e386dc1c070f462a19247e60b601ecd0978291c6", "7af18a13c52f95818e5f0e8e7269bc8ecfd86da22681283d981e069376e2c485"),
    "shared_plain__distance_limit__k0": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "baa4f2c7815007139485010765e128bc5ed265203967d004c8df2e59c0f0ccde", 0, "distance_limit", "physics", 0.01, (0.0, 0.0, 0.0), "ff513a7ea6daad4200eef8d85886ec8704d3c143cd0cda29aa05fd849829c5c6", "eb112ddc6cb71e7339e9b1928814e8d8846bdcb5ca7be5475b2b4c90763b44de", "a7cbb0228dc5f62b53ff40b3536639ea418a52b9622394e95fd6017b3eaf2b03"),
    "shared_plain__distance_limit__k3": ("PhysicsFailure", "distance_limit", "after", ("cell-000000",), "6cbc907f78b83aca80ce9849b188969f46312703904a043704054df07c342038", 3, "distance_limit", "physics", 0.04, (5.0, 0.0, 0.0), "663cba9bf7a2d29b82e0af5aa5192911ef728c5597224c8c76c05ace50ee4901", "93e0e0a8a45fa7d4c405fafb00e2fa9de1929647f90bd1481c405a1573b55446", "fe0c5a61cd87929a9fddd2c768b9e5ed031cda03d17caf926f4b31e66097de2d"),
    "shared_plain__drag_stability_limit__k0": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000",), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", 0, "drag_stability_limit", "physics", 0.0, (0.0, 0.0, 0.0), "d725272cff952586b150c89dec8297fcb3fad10b356b5a1fa2b1c23f08e8c014", "7f21ecb6efbf1daa793f87c485ed1751da5c1d726f317d1eb02df2c2bf0771c1", "b5d368bb65145267f4de042098b3634cbdd1c7bc42ef6481f7f27ef9104ba1a5"),
    "shared_plain__drag_stability_limit__k3": ("PhysicsFailure", "drag_stability_limit", "integration", ("cell-000000", "cell-000001"), "58d6df025d005238fa241eef414e2d00fdb43ccf8a67fe844d9ecb301636f2f5", 3, "drag_stability_limit", "physics", 0.03, (2.228012344481738, 0.015454389238999555, 0.0), "2affcd55fd9c9558c422f42aff71eb5d084fb878a51182ee3b96ab1d48fc08c1", "ec91d7270112ce4572ebab185ca24f974e08b420b5e76eef669755e028eef33f", "d1dbaf202fdd45d16fba6346a8ea700dcedf605826316406ab426f52273abe38"),
    "shared_plain__nonfinite_calculation__k0": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", 0, "nonfinite_calculation", "physics", 0.0, (0.0, 0.0, 0.0), "525f5971315a5f9380cedc6e0308cd6457a3f4a067d60269e60fc3e583352bf0", "fd5dfda61ca51be21d935de155fd1537c6d8d9410dfc52a50e3b6a18700bad8e", "2a1337a6330b710b86322dcd298597385120ee6bb8420e616be010a35d91796f"),
    "shared_plain__nonfinite_calculation__k3": ("PhysicsFailure", "nonfinite_calculation", "integration", ("cell-000000",), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", 3, "nonfinite_calculation", "physics", 0.03, (1.797499999946105e+308, 0.0, 0.0), "f71e0550bc22555675bb8881d56fbc1764dd39e06c57ac675a4eaa8be5114cf4", "2e85e78cb0dffaea791aa8e3541db80fb47ee7c52d8ac5bb94ee7d17c2c66d8e", "eed2dfbeb56dc767893db8143b4d935fae4663015d64eac61ea9d0b2c33d0230"),
    "shared_plain__overlap_limit__k0": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "a7f5f0edca9aabe9e8db8040784d93c9c98ef2947c9ccf4420ad8ad130f71498", 0, "overlap_limit", "physics", 0.01, (0.0, 0.0, 0.0), "bc726a0d3ce4c948a48ab77de116db5b7e93bfe23aa29b62425d6652bbb594b8", "71c3ab1327b89b9f0252df0b62b0544c502e08af77f393999890ed419e65431c", "54690d5546f7a39d83d9cea6fa482b100ad40128ac837638490caffcd78128a8"),
    "shared_plain__overlap_limit__k3": ("PhysicsFailure", "overlap_limit", "after", ("cell-000000", "cell-000001"), "50eda3f56505436431ff8e7d261cbc3702a6cd8e95fd8ee9338c3372857e405e", 3, "overlap_limit", "physics", 0.04, (1.7, 0.1818441138914495, 0.92), "2bcca66732182dfb7cd8796a44319e7cd45cf705f4e8f0d534ac39748094f8da", "053be308e60c1718e0929fd10f1e76d3445ecfbb9c8ba8ad6cc0c6f995e44b68", "67464d6abd7bee9574ce0313c10a2c1d2b82b0d51efdbf0b4673a4a5a473bce5"),
    "shared_plain__speed_limit__k0": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "c0d59217d0e2d2abcefffa0001afa0a01536ad6d8ec5cf3df1406de2dc6d55aa", 0, "speed_limit", "physics", 0.01, (0.0, 0.0, 0.0), "f111061441ba15d51a746da5e5ff49810e253bf6b7fa94eaf144f3539b7794c5", "788d8d677812ee27b7d37e0d3f738e8471657937632ff8cdc07629252e42b8b8", "b7da8c578de1735c58a227158eeda8dc6db72682904ea4450c0c309feffff272"),
    "shared_plain__speed_limit__k3": ("PhysicsFailure", "speed_limit", "after", ("cell-000000",), "2de2fc1f0139081e62cb24fda8c276e879d809083815cf0dfe5709858e385120", 3, "speed_limit", "physics", 0.04, (0.94977502049935, 0.0, 0.0), "47a8b60910cc01640bca52c832e6dbfb21a365b4570cbca57262377b0d175d31", "d5218dbd671f755e4c1a4a263cc9317b84b63cc5f71b455eb133d8957a54d059", "c437a64a1c31c09a67f2ad990e16f193b297cca90f7eb83968aeb2a24e2e341d"),
    "shared_plain__timeout__k0": ("TimeoutError", None, None, None, None, 0, "timeout", "physics", 0.0, (0.0, 0.0, 0.0), "9b10d88d14fd73d0afcac60a0f7bea6d99958b036e1aee9bbe15e27326c40ae1", "0adbc0b957f1eba8cff5fb59b2e41c2acabe39f3479cdb891fec61e555bd6c92", "91fc8bae4cdd99b698f955e113908443082566711e95ab333dbb61185af86462"),
    "shared_plain__timeout__k3": ("TimeoutError", None, None, None, None, 3, "timeout", "physics", 0.03, (0.5, 0.029007628480000047, 1.0), "42ae51154d4e910b24b6801a7f37fbe00750ae519e5e904fdb9ad67dd7f9b50c", "adbf40e7e387f9f6b51b87c82e02a520c210ebb734e9a362d5ca188a45dfed0e", "ca87e24b603726a5720ad2425eb2142b79ea089e22aa8215c7522e69833c1a59"),
}


def _sha256_json(obj: object) -> str:
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_bytes(chunks: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _neutral_genome(n_in: int, n_out: int) -> CPPNGenome:
    out_ids = tuple(range(n_in, n_in + n_out))
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in out_ids)
    return CPPNGenome(n_in, n_out, nodes, (), out_ids)


def _build_w1_cppn() -> CPPNGenome:
    nodes = (
        NodeGene(25, "tanh", 0.05),
        NodeGene(26, "sin", -0.04),
        NodeGene(27, "tanh", 0.02),
        NodeGene(28, "identity", 0.0),
        NodeGene(29, "identity", 0.0),
        NodeGene(30, "identity", 0.0),
        NodeGene(31, "identity", 0.0),
        NodeGene(32, "tanh", 0.0),
        NodeGene(33, "identity", 0.0),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "identity", 0.0),
        NodeGene(36, "tanh", 0.0),
        NodeGene(37, "sin", 0.15),
        NodeGene(38, "tanh", -0.10),
        NodeGene(39, "gaussian", 0.05),
        NodeGene(40, "sin", -0.20),
    )
    conns = (
        ConnectionGene(0, 37, 0.45),
        ConnectionGene(2, 37, 0.85),
        ConnectionGene(3, 37, -0.70),
        ConnectionGene(37, 25, 0.75),
        ConnectionGene(2, 26, 0.60),
        ConnectionGene(3, 26, 0.65),
        ConnectionGene(18, 38, 0.80),
        ConnectionGene(19, 38, 1.20),
        ConnectionGene(20, 38, -0.90),
        ConnectionGene(21, 38, 0.35),
        ConnectionGene(22, 38, -0.35),
        ConnectionGene(6, 39, 0.50),
        ConnectionGene(7, 39, -0.40),
        ConnectionGene(23, 39, 0.25),
        ConnectionGene(24, 39, -0.25),
        ConnectionGene(0, 40, 0.35),
        ConnectionGene(37, 40, 0.65),
        ConnectionGene(38, 40, 0.55),
        ConnectionGene(38, 27, 0.70),
        ConnectionGene(39, 27, 0.40),
        ConnectionGene(40, 28, 0.30),
        ConnectionGene(37, 32, 0.28),
        ConnectionGene(39, 32, 0.15),
        ConnectionGene(40, 36, 0.65),
        ConnectionGene(38, 36, 0.25),
    )
    return CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37)))


def _build_w1_world() -> BendingOrganismWorld:
    phys = InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        bond_normal_drag=6.0,
        quadratic_drag=0.0,
        max_cells=16,
    )
    world = BendingOrganismWorld(
        _build_w1_cppn(),
        seed=0,
        physics_dt=0.01,
        max_cells=16,
        physics_config=phys,
        homogeneous_mode=False,
        field_sensing=True,
        field_sigma=8.0,
        field_source=(8.0, 2.0),
        bond_signaling=True,
    )
    world._recorded_cell_profiles.clear()
    cells = []
    bonds: list[PhysicalBond] = []
    hinges: list[AngularHinge] = []
    for k in range(16):
        prof = 0 if k == 0 else (k % 3)
        c = world._new_cell(
            k, (float(k), 0.0), (float(k), 0.0), 0.0, (0.0, 0.0), profile=prof
        )
        if k > 0:
            parent_id = cells[-1].id
            cell_map = {cell.id: cell for cell in cells}
            cell_map[c.id] = c
            added_h = hinges_for_new_birth(bonds, cell_map, parent_id, c)
            bonds.append(PhysicalBond(parent_id, c.id))
            hinges.extend(added_h)
        cells.append(c)
    world.cells = list(cells)
    world.agent.cells = list(cells)
    world._next_birth_order = 16
    world.physics_solver = InertialPhysicsSolver(bonds, config=phys, hinges=hinges)
    world.last_completed_snapshot = world.snapshot()
    world._validate_body()
    return world


def _build_w2_world():
    cfg = AdhesionArenaConfig()
    eco_phys_32 = build_adhesion_physics_config(
        cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=32
    )
    adh_cfg = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
    drive_32 = _part_a_oscillator_drive_cppn(
        0.75, gain=1.5, amp_scale=1.08, opposite_by_y=True
    )
    return _build_handbuilt_warren_truss(16, drive_32, eco_phys_32, adh_cfg)


def _build_w3_world() -> SharedLifecycleWorld:
    cfg = ChemicalPlumeEvolutionConfig()
    phys_cfg = cfg.make_rft_physics_config()
    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    return SharedLifecycleWorld(
        minimal_hinged_bending_founder_25in(),
        seed=0,
        physics_dt=phys_cfg.dt,
        physics_config=phys_cfg,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=cfg.mutation_config,
        structural_mutation_config=cfg.structural_mutation_config,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        max_control_intervals=200,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        byproduct_sensing=True,
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=False,
        profile_one_reproduce_enabled=False,
        interpreter_genome=interp,
        interpreter_slot_mutation_prob=0.01,
    )


def _digest_world_final(
    world, *, include_shared_extras: bool = False
) -> dict[str, object]:
    snap = world.snapshot()
    ordered = sorted(world.cells, key=lambda c: c.id)
    byte_chunks: list[bytes] = []
    for c in ordered:
        byte_chunks.append(c.id.encode("utf-8"))
        byte_chunks.append(np.asarray(c.position, dtype=np.float64).tobytes())
        byte_chunks.append(np.asarray(c.velocity, dtype=np.float64).tobytes())
        byte_chunks.append(np.asarray(c.state, dtype=np.float64).tobytes())
    if include_shared_extras and world.resource_grid is not None:
        byte_chunks.append(world.resource_grid.amounts.tobytes())
        if world.resource_grid.byproduct_amounts is not None:
            byte_chunks.append(world.resource_grid.byproduct_amounts.tobytes())
    out: dict[str, object] = {
        "time": world.time,
        "physics_steps": world.physics_steps,
        "n_cells": len(world.cells),
        "n_bonds": len(world.physics_solver.bonds),
        "n_hinges": len(world.physics_solver.hinges),
        "snapshot_sha256": _sha256_json(snap),
        "events_sha256": _sha256_json(world.events),
        "bytes_sha256": _sha256_bytes(byte_chunks),
    }
    if include_shared_extras:
        out["balance_sha256"] = _sha256_json(world.balance_history)
    return out


def _make_failure_world(
    world_kind: str,
    phys_cfg: InertialPhysicsConfig,
    cell_specs: list[tuple[tuple[float, float], tuple[float, float]]],
    bonds_idx: list[tuple[int, int]],
    hinges_idx: Sequence[tuple[int, int, int]] = (),
):
    if world_kind == "minimal":
        w = MinimalOrganismWorld(
            _neutral_genome(18, 8),
            seed=0,
            physics_dt=phys_cfg.dt,
            max_cells=max(4, phys_cfg.max_cells),
            physics_config=phys_cfg,
        )
        cells = [
            w._new_cell(i, pos, (float(i), 0.0), 10.0, vel)
            for i, (pos, vel) in enumerate(cell_specs)
        ]
        w.cells = list(cells)
        w.agent.cells = list(cells)
        w._next_birth_order = len(cells)
        bonds = [PhysicalBond(cells[i].id, cells[j].id) for i, j in bonds_idx]
        w.physics_solver = InertialPhysicsSolver(bonds, config=phys_cfg)
        w.last_completed_snapshot = w.snapshot()
        return w
    if world_kind == "bending":
        w = BendingOrganismWorld(
            _neutral_genome(18, 12),
            seed=0,
            physics_dt=phys_cfg.dt,
            max_cells=max(4, phys_cfg.max_cells),
            physics_config=phys_cfg,
            homogeneous_mode=False,
        )
        w._recorded_cell_profiles.clear()
        cells = [
            w._new_cell(i, pos, (float(i), 0.0), 10.0, vel, profile=0)
            for i, (pos, vel) in enumerate(cell_specs)
        ]
        w.cells = list(cells)
        w.agent.cells = list(cells)
        w._next_birth_order = len(cells)
        bonds = [PhysicalBond(cells[i].id, cells[j].id) for i, j in bonds_idx]
        hinges = [
            AngularHinge(cells[a].id, cells[p].id, cells[b].id, 0.0)
            for a, p, b in hinges_idx
        ]
        w.physics_solver = InertialPhysicsSolver(bonds, config=phys_cfg, hinges=hinges)
        w.last_completed_snapshot = w.snapshot()
        return w
    if world_kind in ("shared_plain", "shared_bending"):
        tb = world_kind == "shared_bending"
        n_out = 15 if tb else 11
        w = SharedLifecycleWorld(
            _neutral_genome(18, n_out),
            seed=0,
            physics_dt=phys_cfg.dt,
            physics_config=phys_cfg,
            max_cells=max(4, phys_cfg.max_cells),
            tissue_bending=tb,
            environment_sensing=False,
            bond_signaling=False,
        )
        agent = next(iter(w.agents.values()))
        cells = [
            w._new_cell(
                agent,
                i,
                pos,
                (float(i), 0.0),
                10.0,
                vel,
                profile=0,
                is_seed=(i == 0),
            )
            for i, (pos, vel) in enumerate(cell_specs)
        ]
        w.cells = list(cells)
        agent.cells = list(cells)
        w._next_birth_order = len(cells)
        bonds = [PhysicalBond(cells[i].id, cells[j].id) for i, j in bonds_idx]
        hinges = [
            AngularHinge(cells[a].id, cells[p].id, cells[b].id, 0.0)
            for a, p, b in hinges_idx
        ]
        w.physics_solver = InertialPhysicsSolver(bonds, config=phys_cfg, hinges=hinges)
        w.last_completed_snapshot = w.snapshot()
        return w
    raise ValueError(world_kind)


def test_step_many_matches_frozen_reference_bitwise_with_and_without_maps() -> None:
    # Verify InertialPhysicsConfig fields remain untouched.
    assert tuple(asdict(InertialPhysicsConfig()).keys()) == (
        "dt",
        "drag",
        "spring_stiffness",
        "repulsion_stiffness",
        "max_strain",
        "max_cells",
        "max_speed",
        "max_distance",
        "max_overlap",
        "max_bond_ratio",
        "bond_normal_drag",
        "quadratic_drag",
    )

    n = 12
    ids = [f"cell-{i:06d}" for i in range(n)]
    bonds = [PhysicalBond(ids[i], ids[i + 1]) for i in range(n - 2)]
    bonds.append(PhysicalBond(ids[4], ids[11]))
    hinges = [
        AngularHinge(ids[i], ids[i + 1], ids[i + 2], 0.05 * (i - 4))
        for i in range(n - 3)
    ]
    hinges.append(AngularHinge(ids[3], ids[4], ids[11], math.pi / 2))
    cfg = InertialPhysicsConfig(
        dt=0.005,
        drag=0.20,
        bond_normal_drag=6.0,
        quadratic_drag=0.15,
        max_cells=64,
    )

    for use_maps in (False, True):
        parts_fast = []
        for idx in range(n):
            pos = (
                np.array([1.05 * 4, 1.05], dtype=float)
                if idx == 11
                else np.array([1.05 * idx, 0.05 * math.sin(idx)], dtype=float)
            )
            vel = np.array(
                [0.08 * math.cos(idx), -0.06 * math.sin(idx)], dtype=float
            )
            parts_fast.append(
                _Particle(
                    ids[idx],
                    pos,
                    vel,
                    radius=0.5 + 0.01 * (idx % 3),
                    mass=1.0 + 0.1 * (idx % 2),
                )
            )
        parts_ref = [
            _Particle(p.id, p.position.copy(), p.velocity.copy(), p.radius, p.mass)
            for p in parts_fast
        ]
        fast_solver = InertialPhysicsSolver(bonds, config=cfg, hinges=hinges)
        ref_solver = _FrozenReferenceInertialSolver(bonds, cfg, hinges=hinges)
        assert fast_solver.can_batch() is True

        stiff = {cid: 20.0 + i for i, cid in enumerate(ids)} if use_maps else None
        strain = (
            {cid: 0.20 + 0.01 * (i % 4) for i, cid in enumerate(ids)}
            if use_maps
            else None
        )
        bend_k = (
            {cid: 2.5 + 0.2 * (i % 3) for i, cid in enumerate(ids)}
            if use_maps
            else None
        )
        bend_ang = (
            {cid: 0.45 + 0.05 * (i % 3) for i, cid in enumerate(ids)}
            if use_maps
            else None
        )

        for interval in range(3):
            cmds = {cid: math.sin(0.4 * interval + i) for i, cid in enumerate(ids)}
            bcmds = (
                {cid: math.cos(0.3 * interval - 0.5 * i) for i, cid in enumerate(ids)}
                if use_maps
                else None
            )
            ext = {ids[0]: (0.12, -0.06), ids[-1]: (-0.09, 0.11)}

            seen_checks = []
            seen_diags: list[PhysicsDiagnostics] = []
            d_many = fast_solver.step_many(
                parts_fast,
                cmds,
                substeps=20,
                external_forces=ext,
                cell_stiffness=stiff,
                cell_max_strain=strain,
                bend_commands=bcmds,
                cell_bend_stiffness=bend_k,
                cell_max_bend_angle=bend_ang,
                on_substep_check=lambda: seen_checks.append(len(seen_diags)),
                on_substep_done=seen_diags.append,
            )
            assert seen_checks == list(range(1, 20))
            assert len(seen_diags) == 20

            ref_max_speed = 0.0
            ref_max_overlap = 0.0
            ref_max_bond = 0.0
            for k in range(20):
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
                assert _float_bits(seen_diags[k].max_speed) == _float_bits(
                    d_ref.max_speed
                )
                assert _float_bits(seen_diags[k].max_overlap) == _float_bits(
                    d_ref.max_overlap
                )
                assert _float_bits(seen_diags[k].max_bond_length) == _float_bits(
                    d_ref.max_bond_length
                )
                ref_max_speed = max(ref_max_speed, d_ref.max_speed)
                ref_max_overlap = max(ref_max_overlap, d_ref.max_overlap)
                ref_max_bond = max(ref_max_bond, d_ref.max_bond_length)

            assert _float_bits(d_many.max_speed) == _float_bits(ref_max_speed)
            assert _float_bits(d_many.max_overlap) == _float_bits(ref_max_overlap)
            assert _float_bits(d_many.max_bond_length) == _float_bits(ref_max_bond)
            for pf, pr in zip(parts_fast, parts_ref):
                assert pf.position.tobytes() == pr.position.tobytes()
                assert pf.velocity.tobytes() == pr.velocity.tobytes()

    # Substeps validation
    s_empty = InertialPhysicsSolver((), config=cfg)
    for bad in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError, match="substeps"):
            s_empty.step_many([], substeps=bad)  # type: ignore[arg-type]

    # Empty-body callback parity
    checks_empty: list[int] = []
    done_empty: list[PhysicsDiagnostics] = []
    d_empty = s_empty.step_many(
        [],
        substeps=5,
        on_substep_check=lambda: checks_empty.append(len(done_empty)),
        on_substep_done=done_empty.append,
    )
    assert checks_empty == [1, 2, 3, 4]
    assert len(done_empty) == 5
    assert d_empty == PhysicsDiagnostics(0.0, 0.0, 0.0)

    # Exact HEAD exception precedence: _inspect_fast("before") runs BEFORE dict validation
    bad_p = [_Particle("a", np.array([1e3, 0.0]), np.zeros(2))]
    with pytest.raises(PhysicsFailure) as exc_prec:
        s_empty.step_many(bad_p, {"unknown": 99.0}, substeps=3)
    assert exc_prec.value.reason == "distance_limit"
    assert exc_prec.value.stage == "before"

    # Degenerate hinge check MUST run even when cell_bend_stiffness is None or 0.0
    p_deg = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2)),
        _Particle("b", np.array([5e-7, 0.0]), np.zeros(2)),
        _Particle("c", np.array([1.0, 0.0]), np.zeros(2)),
    ]
    s_deg = InertialPhysicsSolver(
        (PhysicalBond("a", "b"), PhysicalBond("b", "c")),
        config=InertialPhysicsConfig(max_overlap=0.9999999),
        hinges=(AngularHinge("a", "b", "c", 0.0),),
    )
    with pytest.raises(PhysicsFailure) as exc_deg:
        s_deg.step_many(p_deg, substeps=2, cell_bend_stiffness=None)
    assert exc_deg.value.reason == "degenerate_hinge"
    assert exc_deg.value.stage == "integration"

    # Python float hinge loop must NOT silently zero force when r1_sq overflows to inf
    cfg_huge = InertialPhysicsConfig(
        dt=0.01, max_distance=2.5e200, max_speed=1e205, max_bond_ratio=1e308
    )
    p_inf_h = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2), radius=1.0),
        _Particle("b", np.array([1e200, 0.0]), np.zeros(2), radius=1.0),
        _Particle("c", np.array([2e200, 0.0]), np.zeros(2), radius=1.0),
    ]
    s_inf_h = InertialPhysicsSolver(
        (PhysicalBond("a", "b"), PhysicalBond("b", "c")),
        config=cfg_huge,
        hinges=(AngularHinge("a", "b", "c", 0.0),),
    )
    with pytest.raises(PhysicsFailure) as exc_inf_h:
        s_inf_h.step_many(
            p_inf_h,
            substeps=2,
            cell_bend_stiffness={"a": 5.0, "b": 5.0, "c": 5.0},
            cell_max_bend_angle={"a": 0.5, "b": 0.5, "c": 0.5},
        )
    assert exc_inf_h.value.reason == "nonfinite_calculation"
    assert exc_inf_h.value.stage == "integration"

    # Direct hinge-loop fa_x/fb_x overflow with finite r1_sq/r2_sq raises nonfinite_calculation
    p_h_over = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2)),
        _Particle("b", np.array([1.0, 0.0]), np.zeros(2)),
        _Particle("c", np.array([1.0, 1.0]), np.zeros(2)),
    ]
    s_h_over = InertialPhysicsSolver(
        (PhysicalBond("a", "b"), PhysicalBond("b", "c")),
        config=InertialPhysicsConfig(dt=0.01, max_bond_ratio=2.5),
        hinges=(AngularHinge("a", "b", "c", 0.0),),
    )
    with pytest.raises(PhysicsFailure) as exc_h_over:
        s_h_over.step_many(
            p_h_over,
            substeps=2,
            cell_bend_stiffness={"a": 1.5e308, "b": 1.5e308, "c": 1.5e308},
            cell_max_bend_angle={"a": 0.5, "b": 0.5, "c": 0.5},
        )
    assert exc_h_over.value.reason == "nonfinite_calculation"
    assert exc_h_over.value.stage == "integration"

    # Python float bond loop overflow raises nonfinite_calculation ("integration")
    p_b_over = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2)),
        _Particle("b", np.array([2.0, 0.0]), np.zeros(2)),
    ]
    s_b_over = InertialPhysicsSolver(
        (PhysicalBond("a", "b"),),
        config=InertialPhysicsConfig(spring_stiffness=1e308, max_bond_ratio=2.5),
    )
    with pytest.raises(PhysicsFailure) as exc_b_over:
        s_b_over.step_many(p_b_over, substeps=3)
    assert exc_b_over.value.reason == "nonfinite_calculation"
    assert exc_b_over.value.stage == "integration"


@pytest.mark.parametrize(
    "case_key", sorted(_HEAD_137481F_FAILURE_GOLDENS.keys())
)
def test_world_mid_interval_failure_parity_against_head_137481f_goldens(
    case_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    world_kind, reason_case, k_str = case_key.split("__")
    target_k = int(k_str[1:])
    expected = _HEAD_137481F_FAILURE_GOLDENS[case_key]

    ext = None
    deadline = None
    if reason_case == "overlap_limit":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=0.01,
            spring_stiffness=0.1,
            repulsion_stiffness=1.0,
            max_overlap=0.20,
            max_cells=8,
        )
        specs = (
            [((-0.42, 0.0), (5.0, 0.0)), ((0.42, 0.0), (-5.0, 0.0))]
            if target_k == 0
            else [((-0.46, 0.0), (1.7, 0.0)), ((0.46, 0.0), (-1.7, 0.0))]
        )
        w = _make_failure_world(world_kind, cfg, specs, [(0, 1)])
    elif reason_case == "bond_limit":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=0.01,
            spring_stiffness=0.1,
            repulsion_stiffness=1.0,
            max_bond_ratio=1.20,
            max_cells=8,
        )
        specs = (
            [((-0.59, 0.0), (-5.0, 0.0)), ((0.59, 0.0), (5.0, 0.0))]
            if target_k == 0
            else [((-0.55, 0.0), (-1.5, 0.0)), ((0.55, 0.0), (1.5, 0.0))]
        )
        w = _make_failure_world(world_kind, cfg, specs, [(0, 1)])
    elif reason_case == "speed_limit":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=0.01,
            spring_stiffness=0.1,
            repulsion_stiffness=1.0,
            max_speed=1.0,
            max_cells=8,
        )
        specs = (
            [((0.0, 0.0), (0.95, 0.0))]
            if target_k == 0
            else [((0.0, 0.0), (0.65, 0.0))]
        )
        w = _make_failure_world(world_kind, cfg, specs, [])
        ext = {w.cells[0].id: (10.0, 0.0)}
    elif reason_case == "distance_limit":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=0.01,
            spring_stiffness=0.1,
            repulsion_stiffness=1.0,
            max_speed=10.0,
            max_distance=2.0,
            max_cells=8,
        )
        specs = (
            [((1.98, 0.0), (5.0, 0.0))]
            if target_k == 0
            else [((1.82, 0.0), (5.0, 0.0))]
        )
        w = _make_failure_world(world_kind, cfg, specs, [])
    elif reason_case == "drag_stability_limit":
        if target_k == 0:
            cfg = InertialPhysicsConfig(
                dt=0.01,
                drag=0.2,
                quadratic_drag=50.0,
                spring_stiffness=0.1,
                repulsion_stiffness=1.0,
                max_speed=10.0,
                max_cells=8,
            )
            specs = [((0.0, 0.0), (2.1, 0.0))]
            w = _make_failure_world(world_kind, cfg, specs, [])
        else:
            cfg = InertialPhysicsConfig(
                dt=0.01,
                drag=0.2,
                quadratic_drag=50.0,
                spring_stiffness=0.1,
                repulsion_stiffness=20000.0,
                max_speed=10.0,
                max_cells=8,
            )
            specs = [((-0.5085, 0.0), (0.87, 0.0)), ((0.5085, 0.0), (-0.87, 0.0))]
            w = _make_failure_world(world_kind, cfg, specs, [])
            ext = {w.cells[0].id: (40.0, 0.0), w.cells[1].id: (-40.0, 0.0)}
    elif reason_case == "degenerate_hinge":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=1e-9,
            spring_stiffness=10.0,
            repulsion_stiffness=1e-9,
            max_overlap=0.9999999,
            max_cells=8,
        )
        if target_k == 0:
            specs = [
                ((0.0, 0.0), (0.0, 0.0)),
                ((5e-7, 0.0), (0.0, 0.0)),
                ((1.0, 0.0), (0.0, 0.0)),
            ]
        else:
            x1_0 = 0.04836483558091514
            specs = [
                ((0.0, 0.0), (0.0, 0.0)),
                ((x1_0, 0.0), (-2.0, 0.0)),
                ((1.0 + x1_0, 0.0), (0.0, 0.0)),
            ]
        w = _make_failure_world(world_kind, cfg, specs, [(0, 1), (1, 2)], [(0, 1, 2)])
    elif reason_case == "nonfinite_calculation":
        cfg = InertialPhysicsConfig(
            dt=0.01,
            drag=1e-9,
            spring_stiffness=1.0,
            repulsion_stiffness=1.0,
            max_speed=1.7976e308,
            max_distance=1.7976e308,
            max_cells=8,
        )
        v_init = 1.7975e308 if target_k == 0 else 1.796e308
        specs = [((0.0, 0.0), (v_init, 0.0))]
        w = _make_failure_world(world_kind, cfg, specs, [])
        ext = {w.cells[0].id: (5e306, 0.0)}
    elif reason_case == "timeout":
        cfg = InertialPhysicsConfig(dt=0.01, drag=0.2, max_cells=8)
        specs = [((0.0, 0.0), (0.5, 0.0)), ((1.0, 0.0), (-0.5, 0.0))]
        w = _make_failure_world(world_kind, cfg, specs, [(0, 1)])
        deadline = 1.0
        fail_at_call = 2 + target_k
        counter = {"n": 0}

        def fake_monotonic():
            counter["n"] += 1
            return 10.0 if counter["n"] >= fail_at_call else 0.0

        monkeypatch.setattr(minimal_mod.time, "monotonic", fake_monotonic)
        monkeypatch.setattr(shared_mod.time, "monotonic", fake_monotonic)
    else:
        raise ValueError(reason_case)

    with pytest.raises((PhysicsFailure, TimeoutError)) as exc_info:
        w.step(deadline=deadline, external_forces=ext)
    exc = exc_info.value

    # Fast path MUST have executed for all 60 failure cases.
    assert w._fast_physics_intervals == 1
    assert "_fast_physics_intervals" not in w.snapshot()

    (
        exp_exc_type,
        exp_reason,
        exp_stage,
        exp_cell_ids,
        exp_exc_pv,
        exp_phys_steps,
        exp_fail_reason,
        exp_fail_phase,
        exp_fail_time,
        exp_diag,
        exp_pbytes,
        exp_snap,
        exp_events,
    ) = expected

    assert type(exc).__name__ == exp_exc_type
    if isinstance(exc, PhysicsFailure):
        assert exc.reason == exp_reason
        assert exc.stage == exp_stage
        assert exc.cell_ids == exp_cell_ids
        got_pv = _sha256_bytes(
            [
                exc.positions.astype(np.float64).tobytes(),
                exc.velocities.astype(np.float64).tobytes(),
            ]
        )
        assert got_pv == exp_exc_pv
    else:
        assert exp_reason is None

    assert w.physics_steps == exp_phys_steps
    assert w.failure is not None
    assert w.failure["reason"] == exp_fail_reason
    assert w.failure["phase"] == exp_fail_phase
    assert _float_bits(float(w.failure["time"])) == _float_bits(float(exp_fail_time))
    got_diag = w.failure["state"]["physics_diagnostics"]
    assert _float_bits(float(got_diag["max_speed"])) == _float_bits(exp_diag[0])
    assert _float_bits(float(got_diag["max_overlap"])) == _float_bits(exp_diag[1])
    assert _float_bits(float(got_diag["max_bond_length"])) == _float_bits(exp_diag[2])

    ordered = sorted(w.cells, key=lambda c: c.id)
    got_pbytes = _sha256_bytes(
        [
            c.position.astype(np.float64).tobytes()
            + c.velocity.astype(np.float64).tobytes()
            for c in ordered
        ]
    )
    assert got_pbytes == exp_pbytes
    assert _sha256_json(w.snapshot()) == exp_snap
    assert _sha256_json(w.events) == exp_events


@pytest.mark.parametrize("tissue_bending", [False, True])
def test_extinct_zero_cell_shared_lifecycle_interval_parity(
    tissue_bending: bool,
) -> None:
    n_out = 15 if tissue_bending else 11
    cfg = InertialPhysicsConfig(dt=0.01, max_cells=8)
    w = SharedLifecycleWorld(
        _neutral_genome(18, n_out),
        seed=0,
        physics_dt=0.01,
        physics_config=cfg,
        max_cells=8,
        initial_energy=1.0,
        energy_max=10.0,
        cost_config=EnergyCostConfig(maintenance_cost=5.0),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=10),
        tissue_bending=tissue_bending,
        environment_sensing=False,
        bond_signaling=False,
    )
    w.step()
    assert w.extinct and len(w.cells) == 0
    assert w.physics_steps == 10
    w.step()
    exp = _HEAD_137481F_EXTINCT_GOLDENS[tissue_bending]
    assert w._fast_physics_intervals == 2
    assert w.time == exp["time"]
    assert w.physics_steps == exp["physics_steps"]
    assert _sha256_json(w.snapshot()) == exp["snapshot_sha256"]
    assert _sha256_json(w.events) == exp["events_sha256"]


def test_inspect_fast_outside_errstate_1e200_regression() -> None:
    cfg = InertialPhysicsConfig(
        dt=0.01, drag=1e-12, max_distance=1e205, max_speed=1e205
    )
    ps1 = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2)),
        _Particle("b", np.array([1e100, 0.0]), np.array([1e202, 0.0])),
    ]
    d1 = InertialPhysicsSolver((), config=cfg).step_many(ps1, substeps=1)
    assert d1.max_overlap == 0.0
    assert math.isfinite(float(ps1[1].position[0]))
    assert ps1[1].position[0] > 9.9e199

    # With substeps=2: k=0 commits pos_b ~ 1e200 cleanly (after-inspect outside errstate),
    # then k=1 fails inside compute_repulsion_forces_arrays (integration overflow), leaving k=0 committed.
    ps2 = [
        _Particle("a", np.array([0.0, 0.0]), np.zeros(2)),
        _Particle("b", np.array([1e100, 0.0]), np.array([1e202, 0.0])),
    ]
    with pytest.raises(PhysicsFailure) as exc_info:
        InertialPhysicsSolver((), config=cfg).step_many(ps2, substeps=2)
    assert exc_info.value.reason == "nonfinite_calculation"
    assert exc_info.value.stage == "integration"
    assert ps2[1].position.tobytes() == ps1[1].position.tobytes()
    assert ps2[1].velocity.tobytes() == ps1[1].velocity.tobytes()


def test_fastpath_guards_monkeypatch_and_disturbance_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Class-level InertialPhysicsSolver.step monkeypatch disables batching
    w_cls = MinimalOrganismWorld(_neutral_genome(18, 8))
    cls_calls = 0

    def fake_cls_step(self, cells, commands=None):
        nonlocal cls_calls
        cls_calls += 1
        return PhysicsDiagnostics()

    monkeypatch.setattr(InertialPhysicsSolver, "step", fake_cls_step)
    assert w_cls.physics_solver.can_batch() is False
    w_cls.step()
    assert w_cls._fast_physics_intervals == 0
    assert cls_calls == w_cls.physics_substeps
    monkeypatch.undo()

    # 2. Instance-level solver.step monkeypatch disables batching
    w_inst = BendingOrganismWorld(_neutral_genome(18, 12))
    inst_calls = 0
    orig_step = w_inst.physics_solver.step

    def fake_inst_step(*args, **kwargs):
        nonlocal inst_calls
        inst_calls += 1
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(w_inst.physics_solver, "step", fake_inst_step)
    assert w_inst.physics_solver.can_batch() is False
    w_inst.step()
    assert w_inst._fast_physics_intervals == 0
    assert inst_calls == w_inst.physics_substeps
    monkeypatch.undo()

    # 3. Instance-level _step_physics monkeypatch on SharedLifecycleWorld disables batching
    w_sh = SharedLifecycleWorld(
        _neutral_genome(18, 15), tissue_bending=True, environment_sensing=False
    )
    sh_calls = 0
    orig_sh_step_phys = w_sh._step_physics

    def wrapped_sh_step_phys():
        nonlocal sh_calls
        sh_calls += 1
        orig_sh_step_phys()

    monkeypatch.setattr(w_sh, "_step_physics", wrapped_sh_step_phys)
    w_sh.step()
    assert w_sh._fast_physics_intervals == 0
    assert sh_calls == w_sh.physics_substeps
    monkeypatch.undo()

    # 4. Class-level MinimalOrganismWorld._step_physics monkeypatch disables batching on BendingOrganismWorld too
    w_bend_base = BendingOrganismWorld(_neutral_genome(18, 12))
    base_calls = 0
    orig_min_step_phys = MinimalOrganismWorld._step_physics

    def wrapped_min_step_phys(self):
        nonlocal base_calls
        base_calls += 1
        orig_min_step_phys(self)

    monkeypatch.setattr(MinimalOrganismWorld, "_step_physics", wrapped_min_step_phys)
    w_bend_base.step()
    assert w_bend_base._fast_physics_intervals == 0
    assert base_calls == w_bend_base.physics_substeps
    monkeypatch.undo()

    # 5. DisturbanceWorld overrides _step_physics -> MUST always fall back cleanly
    proto = disturbance_mod.DisturbanceConfig(
        start_interval=2,
        pulse_intervals=2,
        force=0.5,
        observation=body_runner.ObservationConfig(control_steps=6),
    )
    w_dist = disturbance_mod.DisturbanceWorld(
        body_runner.initial_genome(0),
        protocol=proto,
        force_on=True,
        stop_drive=False,
    )
    for _ in range(4):
        w_dist.step()
    assert w_dist._fast_physics_intervals == 0
    assert "_fast_physics_intervals" not in w_dist.snapshot()
    force_events = [e for e in w_dist.events if e["event"] == "external_force"]
    assert len(force_events) == 20
    assert all(e["status"] == "applied" for e in force_events)


def test_head_137481f_w1_w2_w3_golden_sha256_parity() -> None:
    # W1: 16c 25-in BendingOrganismWorld hinged chain, dt=0.01, 200 int x 10 substeps
    w1 = _build_w1_world()
    for _ in range(200):
        w1.step()
    assert w1._fast_physics_intervals == 200
    assert _digest_world_final(w1) == _HEAD_137481F_W1_GOLDEN

    # W2: 32c 2D Warren truss, dt=0.005, 100 int x 20 substeps
    w2 = _build_w2_world()
    for _ in range(100):
        w2.step()
    assert w2._fast_physics_intervals == 100
    assert _digest_world_final(w2) == _HEAD_137481F_W2_GOLDEN

    # W3: SharedLifecycleWorld 25-in tissue_bending + byproduct, dt=0.005, 150 int x 20 substeps
    w3 = _build_w3_world()
    for _ in range(150):
        w3.step()
    assert w3._fast_physics_intervals == 150
    assert (
        _digest_world_final(w3, include_shared_extras=True)
        == _HEAD_137481F_W3_GOLDEN
    )


def _reference_cppn_activate(genome: CPPNGenome, inputs: np.ndarray) -> np.ndarray:
    acts = {
        "identity": lambda v: v,
        "tanh": math.tanh,
        "sin": math.sin,
        "gaussian": lambda v: math.exp(-(v * v)),
    }
    values = {i: float(v) for i, v in enumerate(np.array(inputs, dtype=np.float64))}
    for node, incoming in zip(genome._order, genome._incoming):
        total = node.bias
        for edge in incoming:
            total += edge.weight * values[edge.source]
        values[node.id] = acts[node.activation](total)
    return np.array([values[nid] for nid in genome.output_ids], dtype=np.float64)


def test_cppn_compiled_plan_bitwise_parity_edge_cases_and_pickle() -> None:
    # 1. -0.0 identity preservation
    g_neg0 = CPPNGenome(
        1, 1, (NodeGene(1, "identity", -0.0),), (ConnectionGene(0, 1, 1.0),), (1,)
    )
    out_neg0 = g_neg0.activate(np.array([-0.0], dtype=np.float64))
    assert out_neg0.tobytes() == np.array([-0.0], dtype=np.float64).tobytes()
    assert math.copysign(1.0, float(out_neg0[0])) == -1.0

    # 2. Exact edge.source summation order even when topological slot order differs from node ID order:
    # Node 6 precedes node 5 topologically (6 -> 5), so slot(6) < slot(5), while ID 5 < 6.
    # Output 7 sums sources in ID order: 0 (1e16) + 5 (-1e16) + 6 (1.0) == 1.0 (slot order gives 0.0!).
    g_order = CPPNGenome(
        3,
        1,
        (
            NodeGene(5, "identity", 0.0),
            NodeGene(6, "identity", 0.0),
            NodeGene(7, "identity", 0.0),
        ),
        (
            ConnectionGene(1, 6, 1.0),
            ConnectionGene(6, 5, 0.0),
            ConnectionGene(2, 5, 1.0),
            ConnectionGene(0, 7, 1.0),
            ConnectionGene(5, 7, 1.0),
            ConnectionGene(6, 7, 1.0),
        ),
        (7,),
    )
    x_order = np.array([1e16, 1.0, -1e16], dtype=np.float64)
    got_order = g_order.activate(x_order)
    ref_order = _reference_cppn_activate(g_order, x_order)
    assert got_order.tobytes() == ref_order.tobytes()
    assert float(got_order[0]) == 1.0

    # 3. Random multi-layer DAGs bitwise parity + pickle round-trip + to_dict schema untouched
    rng = np.random.default_rng(20261229)
    w1_cppn = _build_w1_cppn()
    assert hasattr(w1_cppn, "_compiled_plan")
    assert hasattr(w1_cppn, "_output_indices")
    roundtripped = pickle.loads(pickle.dumps(w1_cppn))
    assert roundtripped == w1_cppn
    assert roundtripped.to_dict() == w1_cppn.to_dict()
    assert set(w1_cppn.to_dict().keys()) == {
        "schema_version",
        "input_size",
        "output_size",
        "nodes",
        "connections",
        "output_ids",
    }
    for _ in range(30):
        vec = rng.standard_normal(25)
        got = w1_cppn.activate(vec)
        got_pkl = roundtripped.activate(vec.tolist())
        ref = _reference_cppn_activate(w1_cppn, vec)
        assert got.tobytes() == ref.tobytes()
        assert got_pkl.tobytes() == ref.tobytes()

    # 4. Exact FloatingPointError message parity
    g_fpe = CPPNGenome(
        1, 1, (NodeGene(1, "identity", 0.0),), (ConnectionGene(0, 1, 1e308),), (1,)
    )
    with pytest.raises(
        FloatingPointError, match=r"^non-finite weighted sum at node 1$"
    ):
        g_fpe.activate(np.array([10.0], dtype=np.float64))


def test_run_pytest_parallel_runner_parity_failure_crash_and_timeout(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runner_script = repo_root / "scripts" / "run_pytest_parallel.py"
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    # 1. Exact executed node-ID parity vs serial --collect-only (excluding 0-test helper file)
    suite_ok = tmp_path / "suite_ok"
    suite_ok.mkdir()
    (suite_ok / "test_alpha.py").write_text(
        "def test_a1(): assert 1 + 1 == 2\ndef test_a2(): assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    (suite_ok / "test_beta.py").write_text(
        "import pytest\n@pytest.mark.parametrize('x', [1, 2, 3])\ndef test_b(x): assert x > 0\n",
        encoding="utf-8",
    )
    (suite_ok / "test_empty_helper.py").write_text(
        "VALUE = 42\n", encoding="utf-8"
    )
    summary_ok = tmp_path / "summary_ok.json"
    res_ok = subprocess.run(
        [
            sys.executable,
            str(runner_script),
            "--workers",
            "2",
            "--summary-json",
            str(summary_ok),
            str(suite_ok),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stdout + "\n" + res_ok.stderr
    rec_ok = json.loads(summary_ok.read_text(encoding="utf-8"))
    assert rec_ok["collected_count"] == 5
    assert rec_ok["executed_count"] == 5
    assert rec_ok["passed_count"] == 5
    assert rec_ok["failed_count"] == 0
    assert rec_ok["skipped_count"] == 0
    assert len(rec_ok["collected_node_ids"]) == 5
    assert set(rec_ok["executed_node_ids"]) == set(rec_ok["collected_node_ids"])

    # 2. Early-failing bucket + late-passing bucket MUST exit non-zero
    suite_fail = tmp_path / "suite_fail"
    suite_fail.mkdir()
    (suite_fail / "test_01_fast_fail.py").write_text(
        "def test_boom(): assert False, 'intentional failure'\n", encoding="utf-8"
    )
    (suite_fail / "test_02_slow_pass.py").write_text(
        "import time\ndef test_slow_ok(): time.sleep(0.4); assert True\n",
        encoding="utf-8",
    )
    res_fail = subprocess.run(
        [sys.executable, str(runner_script), "--workers", "2", str(suite_fail)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert res_fail.returncode != 0

    # 3. Zero collected tests MUST exit non-zero
    suite_zero = tmp_path / "suite_zero"
    suite_zero.mkdir()
    (suite_zero / "test_nothing.py").write_text("X = 1\n", encoding="utf-8")
    res_zero = subprocess.run(
        [sys.executable, str(runner_script), "--workers", "2", str(suite_zero)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert res_zero.returncode != 0

    # 4. Abrupt worker crash (os._exit) MUST exit non-zero
    suite_crash = tmp_path / "suite_crash"
    suite_crash.mkdir()
    (suite_crash / "test_crash.py").write_text(
        "import os\ndef test_die(): os._exit(3)\n", encoding="utf-8"
    )
    res_crash = subprocess.run(
        [sys.executable, str(runner_script), "--workers", "2", str(suite_crash)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert res_crash.returncode != 0

    # 5. Timeout kills worker AND spawned grandchild PID
    suite_hang = tmp_path / "suite_hang"
    suite_hang.mkdir()
    pid_file = tmp_path / "hang_pids.json"
    (suite_hang / "test_hang.py").write_text(
        f"""import json, os, subprocess, sys, time
from pathlib import Path
def test_hang_with_grandchild():
    gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    Path({str(pid_file)!r}).write_text(json.dumps({{'worker': os.getpid(), 'grandchild': gc.pid}}), encoding='utf-8')
    time.sleep(60)
""",
        encoding="utf-8",
    )
    res_hang = subprocess.run(
        [
            sys.executable,
            str(runner_script),
            "--workers",
            "1",
            "--worker-timeout",
            "2.5",
            "--outer-timeout",
            "15.0",
            str(suite_hang),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert res_hang.returncode != 0
    assert pid_file.exists(), "expected hanging test to record worker and grandchild PIDs"
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (
        _pid_is_alive(int(pids["worker"]))
        or _pid_is_alive(int(pids["grandchild"]))
    ):
        time.sleep(0.05)
    assert not _pid_is_alive(int(pids["worker"]))
    assert not _pid_is_alive(int(pids["grandchild"]))



