"""Opt-in 2D inertial physics; independent of legacy message-edge springs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import NoReturn, Protocol

import numpy as np

from simulation.physics.repulsion import compute_repulsion_forces


class Particle(Protocol):
    id: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float
    mass: float


@dataclass(frozen=True)
class PhysicalBond:
    first: str
    second: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.first, str)
            or not isinstance(self.second, str)
            or not self.first
            or not self.second
            or self.first == self.second
        ):
            raise ValueError("physical bond requires two distinct nonempty cell ids")
        first, second = sorted((self.first, self.second))
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)


def _wrap_angle_pi(angle: float) -> float:
    wrapped = math.atan2(math.sin(angle), math.cos(angle))
    return math.pi if wrapped == -math.pi else wrapped


@dataclass(frozen=True)
class AngularHinge:
    """Conservative 3-cell joint angle element normalized to first < second."""

    first: str
    pivot: str
    second: str
    rest_angle: float = 0.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.first, str)
            or not isinstance(self.pivot, str)
            or not isinstance(self.second, str)
            or not self.first
            or not self.pivot
            or not self.second
            or len({self.first, self.pivot, self.second}) != 3
        ):
            raise ValueError("angular hinge requires three distinct nonempty cell ids")
        if (
            not isinstance(self.rest_angle, Real)
            or isinstance(self.rest_angle, bool)
            or not math.isfinite(float(self.rest_angle))
        ):
            raise ValueError("rest_angle must be a finite real number")
        angle = float(self.rest_angle)
        first, second = self.first, self.second
        if first > second:
            first, second = second, first
            angle = -angle
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "rest_angle", _wrap_angle_pi(angle))


@dataclass(frozen=True)
class InertialPhysicsConfig:
    dt: float = 0.01
    drag: float = 1.0
    spring_stiffness: float = 10.0
    repulsion_stiffness: float = 100.0
    max_strain: float = 0.2
    max_cells: int = 64
    max_speed: float = 10.0
    max_distance: float = 100.0
    max_overlap: float = 0.2
    max_bond_ratio: float = 2.0
    bond_normal_drag: float = 0.0
    quadratic_drag: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "dt",
            "drag",
            "spring_stiffness",
            "repulsion_stiffness",
            "max_strain",
            "max_speed",
            "max_distance",
            "max_overlap",
            "max_bond_ratio",
        ):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError(f"{name} must be a finite real number")
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            if name in ("max_strain", "max_overlap") and value >= 1:
                raise ValueError(f"{name} must be less than 1")
            if name == "max_bond_ratio" and value <= 1:
                raise ValueError("max_bond_ratio must be greater than 1")
            object.__setattr__(self, name, value)
        for name in ("bond_normal_drag", "quadratic_drag"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError(f"{name} must be a finite real number")
            value = float(value)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
            object.__setattr__(self, name, value)
        if (
            not isinstance(self.max_cells, Integral)
            or isinstance(self.max_cells, bool)
            or self.max_cells < 1
        ):
            raise ValueError("max_cells must be a positive integer")
        object.__setattr__(self, "max_cells", int(self.max_cells))


class PhysicsFailure(FloatingPointError):
    """A rejected physical state, including uncommitted candidate states."""

    def __init__(
        self,
        reason: str,
        stage: str,
        cell_ids: tuple[str, ...],
        positions: np.ndarray,
        velocities: np.ndarray,
    ) -> None:
        super().__init__(f"{reason} ({stage}): {', '.join(cell_ids)}")
        self.reason = reason
        self.stage = stage
        self.cell_ids = cell_ids
        self.positions = positions.copy()
        self.velocities = velocities.copy()


@dataclass(frozen=True)
class PhysicsDiagnostics:
    max_speed: float = 0.0
    max_overlap: float = 0.0
    max_bond_length: float = 0.0


def validate_external_forces(
    external_forces: Mapping[str, Sequence[float]] | None,
    cell_ids: Iterable[str],
) -> dict[str, np.ndarray]:
    if external_forces is None:
        return {}
    if not isinstance(external_forces, Mapping):
        raise ValueError("external forces must be a cell-ID mapping")
    ids = set(cell_ids)
    result = {}
    for cell_id, value in external_forces.items():
        if cell_id not in ids:
            raise ValueError(f"external force references unknown cell: {cell_id}")
        vector = np.asarray(value)
        if (
            vector.shape != (2,)
            or vector.dtype.kind not in "iuf"
            or any(isinstance(component, (bool, np.bool_)) for component in value)
            or not np.isfinite(vector).all()
        ):
            raise ValueError(f"invalid external force for {cell_id}")
        try:
            with np.errstate(over="raise", invalid="raise"):
                result[cell_id] = vector.astype(float, copy=True)
        except FloatingPointError as exc:
            raise ValueError(f"external force exceeds float range for {cell_id}") from exc
    return result


class InertialPhysicsSolver:
    """Update all velocities, then positions, from one common force snapshot.

    Commands are already interpreted, finite values in [-1, 1]. Missing commands
    are neutral. Raw-output clipping belongs to the Interpreter, not this solver.
    """

    def __init__(
        self,
        bonds: Sequence[PhysicalBond] = (),
        *,
        config: InertialPhysicsConfig | None = None,
        hinges: Sequence[AngularHinge] = (),
    ) -> None:
        self.config = config if config is not None else InertialPhysicsConfig()
        if not isinstance(self.config, InertialPhysicsConfig):
            raise ValueError("config must be an InertialPhysicsConfig")
        if any(not isinstance(b, PhysicalBond) for b in bonds):
            raise ValueError("bonds must contain PhysicalBond values")
        self.bonds = tuple(sorted(bonds, key=lambda b: (b.first, b.second)))
        if len(set(self.bonds)) != len(self.bonds):
            raise ValueError("duplicate physical bond")
        if any(not isinstance(h, AngularHinge) for h in hinges):
            raise ValueError("hinges must contain AngularHinge values")
        self.hinges = tuple(
            sorted(hinges, key=lambda h: (h.pivot, h.first, h.second))
        )
        hinge_triples = [(h.pivot, h.first, h.second) for h in self.hinges]
        if len(set(hinge_triples)) != len(hinge_triples):
            raise ValueError("duplicate angular hinge")
        if self.hinges:
            bond_set = set(self.bonds)
            for h in self.hinges:
                if (
                    PhysicalBond(h.first, h.pivot) not in bond_set
                    or PhysicalBond(h.pivot, h.second) not in bond_set
                ):
                    raise ValueError(
                        f"angular hinge ({h.first}, {h.pivot}, {h.second}) requires existing physical bonds"
                    )

    def _read(
        self, particles: Sequence[Particle]
    ) -> tuple[list[Particle], tuple[str, ...], np.ndarray, np.ndarray, dict[str, int]]:
        if any(not isinstance(p.id, str) or not p.id for p in particles):
            raise ValueError("particle id must be a nonempty string")
        ordered = sorted(particles, key=lambda p: p.id)
        ids = tuple(p.id for p in ordered)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate particle id")
        for particle in ordered:
            for name in ("radius", "mass"):
                value = getattr(particle, name)
                if (
                    not isinstance(value, Real)
                    or isinstance(value, bool)
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"particle {particle.id}: invalid {name}")
            if np.shape(particle.position) != (2,) or np.shape(particle.velocity) != (
                2,
            ):
                raise ValueError(
                    f"particle {particle.id}: expected 2D position and velocity"
                )
        positions = np.array([p.position for p in ordered], dtype=float).reshape(-1, 2)
        velocities = np.array([p.velocity for p in ordered], dtype=float).reshape(-1, 2)
        index = {cell_id: i for i, cell_id in enumerate(ids)}
        degree = dict.fromkeys(ids, 0)
        for bond in self.bonds:
            if bond.first not in index or bond.second not in index:
                raise ValueError(f"dangling physical bond: {bond}")
            degree[bond.first] += 1
            degree[bond.second] += 1
        if any(value > 4 for value in degree.values()):
            raise ValueError("physical degree exceeds four")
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
                # Compare distances to avoid cancelling at the inclusive boundary.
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

    def inspect(self, particles: Sequence[Particle]) -> PhysicsDiagnostics:
        ordered, ids, positions, velocities, index = self._read(particles)
        return self._inspect(ordered, ids, positions, velocities, index, "before")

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
        for cell_id, value in commands.items():
            if cell_id not in index:
                raise ValueError(f"command references unknown cell: {cell_id}")
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not np.isfinite(value)
                or not -1 <= value <= 1
            ):
                raise ValueError(f"invalid interpreted command for {cell_id}")
        resolved_stiffness: dict[str, float] | None = None
        if cell_stiffness is not None:
            if not isinstance(cell_stiffness, Mapping):
                raise ValueError("cell_stiffness must be a cell-ID mapping")
            resolved_stiffness = {}
            for cell_id, val in cell_stiffness.items():
                if cell_id not in index:
                    raise ValueError(f"cell_stiffness references unknown cell: {cell_id}")
                if (
                    not isinstance(val, Real)
                    or isinstance(val, bool)
                    or not np.isfinite(float(val))
                    or float(val) <= 0.0
                ):
                    raise ValueError(f"invalid cell_stiffness for {cell_id}")
                resolved_stiffness[cell_id] = float(val)
        resolved_strain: dict[str, float] | None = None
        if cell_max_strain is not None:
            if not isinstance(cell_max_strain, Mapping):
                raise ValueError("cell_max_strain must be a cell-ID mapping")
            resolved_strain = {}
            for cell_id, val in cell_max_strain.items():
                if cell_id not in index:
                    raise ValueError(f"cell_max_strain references unknown cell: {cell_id}")
                if (
                    not isinstance(val, Real)
                    or isinstance(val, bool)
                    or not np.isfinite(float(val))
                    or not 0.0 <= float(val) < 1.0
                ):
                    raise ValueError(f"invalid cell_max_strain for {cell_id}")
                resolved_strain[cell_id] = float(val)
        resolved_bend_cmds: Mapping[str, float] | None = None
        resolved_bend_k: dict[str, float] | None = None
        resolved_bend_ang: dict[str, float] | None = None
        if (
            self.hinges
            or bend_commands is not None
            or cell_bend_stiffness is not None
            or cell_max_bend_angle is not None
        ):
            if bend_commands is not None:
                if not isinstance(bend_commands, Mapping):
                    raise ValueError("bend_commands must be a cell-ID mapping")
                for cell_id, val in bend_commands.items():
                    if cell_id not in index:
                        raise ValueError(
                            f"bend_commands references unknown cell: {cell_id}"
                        )
                    if (
                        not isinstance(val, Real)
                        or isinstance(val, bool)
                        or not np.isfinite(float(val))
                        or not -1.0 <= float(val) <= 1.0
                    ):
                        raise ValueError(f"invalid bend command for {cell_id}")
                resolved_bend_cmds = bend_commands
            if cell_bend_stiffness is not None:
                if not isinstance(cell_bend_stiffness, Mapping):
                    raise ValueError("cell_bend_stiffness must be a cell-ID mapping")
                resolved_bend_k = {}
                for cell_id, val in cell_bend_stiffness.items():
                    if cell_id not in index:
                        raise ValueError(
                            f"cell_bend_stiffness references unknown cell: {cell_id}"
                        )
                    if (
                        not isinstance(val, Real)
                        or isinstance(val, bool)
                        or not np.isfinite(float(val))
                        or float(val) < 0.0
                    ):
                        raise ValueError(f"invalid cell_bend_stiffness for {cell_id}")
                    resolved_bend_k[cell_id] = float(val)
            if cell_max_bend_angle is not None:
                if not isinstance(cell_max_bend_angle, Mapping):
                    raise ValueError("cell_max_bend_angle must be a cell-ID mapping")
                resolved_bend_ang = {}
                for cell_id, val in cell_max_bend_angle.items():
                    if cell_id not in index:
                        raise ValueError(
                            f"cell_max_bend_angle references unknown cell: {cell_id}"
                        )
                    if (
                        not isinstance(val, Real)
                        or isinstance(val, bool)
                        or not np.isfinite(float(val))
                        or not 0.0 <= float(val) < math.pi
                    ):
                        raise ValueError(f"invalid cell_max_bend_angle for {cell_id}")
                    resolved_bend_ang[cell_id] = float(val)
        if not ordered:
            return before
        config = self.config
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                masses = np.array([p.mass for p in ordered], dtype=float)
                forces = compute_repulsion_forces(
                    ordered, stiffness=config.repulsion_stiffness
                )
                forces -= config.drag * velocities
                has_opt_in_drag = (
                    config.quadratic_drag > 0.0 or config.bond_normal_drag > 0.0
                )
                if has_opt_in_drag:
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
                            else resolved_stiffness.get(
                                bond.first, config.spring_stiffness
                            )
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
                    b_cmds = {} if resolved_bend_cmds is None else resolved_bend_cmds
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
                        if r1_sq <= 1e-12 or r2_sq <= 1e-12:
                            raise PhysicsFailure(
                                "degenerate_hinge",
                                "integration",
                                (hinge.first, hinge.pivot, hinge.second),
                                positions,
                                velocities,
                            )
                        if resolved_bend_k is None:
                            continue
                        k_a = resolved_bend_k.get(hinge.first, 0.0)
                        k_p = resolved_bend_k.get(hinge.pivot, 0.0)
                        k_b = resolved_bend_k.get(hinge.second, 0.0)
                        k_h = 0.25 * k_a + 0.50 * k_p + 0.25 * k_b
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
        except PhysicsFailure:
            raise
        except FloatingPointError as exc:
            raise PhysicsFailure(
                "nonfinite_calculation", "integration", ids, positions, velocities
            ) from exc
        after = self._inspect(ordered, ids, new_position, new_velocity, index, "after")
        for i, particle in enumerate(ordered):
            particle.velocity = new_velocity[i].copy()
            particle.position = new_position[i].copy()
        return PhysicsDiagnostics(
            max(before.max_speed, after.max_speed),
            max(before.max_overlap, after.max_overlap),
            max(before.max_bond_length, after.max_bond_length),
        )
