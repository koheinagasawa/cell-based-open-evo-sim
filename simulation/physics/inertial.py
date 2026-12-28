"""Opt-in 2D inertial physics; independent of legacy message-edge springs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import NoReturn, Protocol

import numpy as np

from simulation.physics.repulsion import (
    _triu_pairs,
    compute_repulsion_forces,
    compute_repulsion_forces_arrays,
)


def _finite_float(value: object) -> float | None:
    """Fast scalar real check avoiding ABC dispatch on standard float/int."""
    t = type(value)
    if t is float:
        return value if math.isfinite(value) else None  # type: ignore[return-value]
    if t is int:
        try:
            fval = float(value)  # type: ignore[arg-type]
        except OverflowError:
            return None
        return fval if math.isfinite(fval) else None
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            fval = float(value)
        except OverflowError:
            return None
        return fval if math.isfinite(fval) else None
    return None


@dataclass(frozen=True)
class _TopoCache:
    ids: tuple[str, ...]
    bonds_snapshot: tuple[PhysicalBond, ...]
    hinges_snapshot: tuple[AngularHinge, ...]
    index: dict[str, int]
    bond_i: np.ndarray
    bond_j: np.ndarray
    bond_pairs: tuple[tuple[int, int, PhysicalBond], ...]
    bond_degrees: np.ndarray
    hinge_triples: tuple[tuple[int, int, int, AngularHinge], ...]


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
        max_bond_degree: int = 4,
    ) -> None:
        self.config = config if config is not None else InertialPhysicsConfig()
        if not isinstance(self.config, InertialPhysicsConfig):
            raise ValueError("config must be an InertialPhysicsConfig")
        if (
            not isinstance(max_bond_degree, Integral)
            or isinstance(max_bond_degree, bool)
            or int(max_bond_degree) < 1
        ):
            raise ValueError("max_bond_degree must be an integer >= 1")
        self.max_bond_degree = int(max_bond_degree)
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
        self._topo_cache: _TopoCache | None = None

    def _resolve_topology(self, ids: tuple[str, ...]) -> _TopoCache:
        cache = self._topo_cache
        if cache is not None and cache.ids == ids:
            bonds_same = self.bonds is cache.bonds_snapshot or (
                tuple(self.bonds) == cache.bonds_snapshot
            )
            hinges_same = self.hinges is cache.hinges_snapshot or (
                tuple(self.hinges) == cache.hinges_snapshot
            )
            if bonds_same and hinges_same:
                return cache

        bonds_snap = (
            self.bonds if isinstance(self.bonds, tuple) else tuple(self.bonds)
        )
        hinges_snap = (
            self.hinges if isinstance(self.hinges, tuple) else tuple(self.hinges)
        )
        index = {cell_id: i for i, cell_id in enumerate(ids)}
        n = len(ids)
        bond_degrees = np.zeros(n, dtype=float)
        b_i_list: list[int] = []
        b_j_list: list[int] = []
        b_pairs: list[tuple[int, int, PhysicalBond]] = []
        for bond in bonds_snap:
            if bond.first not in index or bond.second not in index:
                raise ValueError(f"dangling physical bond: {bond}")
            ia = index[bond.first]
            ib = index[bond.second]
            bond_degrees[ia] += 1.0
            bond_degrees[ib] += 1.0
            b_i_list.append(ia)
            b_j_list.append(ib)
            b_pairs.append((ia, ib, bond))
        if n and float(np.max(bond_degrees)) > float(self.max_bond_degree):
            if self.max_bond_degree == 4:
                raise ValueError("physical degree exceeds four")
            raise ValueError(f"physical degree exceeds {self.max_bond_degree}")

        h_triples: list[tuple[int, int, int, AngularHinge]] = []
        for hinge in hinges_snap:
            if (
                hinge.first not in index
                or hinge.pivot not in index
                or hinge.second not in index
            ):
                raise ValueError(
                    f"dangling angular hinge: ({hinge.first}, {hinge.pivot}, {hinge.second})"
                )
            h_triples.append(
                (index[hinge.first], index[hinge.pivot], index[hinge.second], hinge)
            )

        topo = _TopoCache(
            ids=ids,
            bonds_snapshot=bonds_snap,
            hinges_snapshot=hinges_snap,
            index=index,
            bond_i=np.asarray(b_i_list, dtype=np.intp),
            bond_j=np.asarray(b_j_list, dtype=np.intp),
            bond_pairs=tuple(b_pairs),
            bond_degrees=bond_degrees,
            hinge_triples=tuple(h_triples),
        )
        self._topo_cache = topo
        return topo

    def _read_state(
        self, particles: Sequence[Particle]
    ) -> tuple[
        list[Particle],
        tuple[str, ...],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        _TopoCache,
    ]:
        n = len(particles)
        ordered: list[Particle] = []
        strictly_ascending = True
        prev_id = ""
        for idx_p, particle in enumerate(particles):
            pid = particle.id
            if not isinstance(pid, str) or not pid:
                raise ValueError("particle id must be a nonempty string")
            if idx_p > 0 and not (prev_id < pid):
                strictly_ascending = False
            prev_id = pid
            ordered.append(particle)

        if not strictly_ascending:
            ordered.sort(key=lambda p: p.id)
            for k in range(1, n):
                if ordered[k - 1].id == ordered[k].id:
                    raise ValueError("duplicate particle id")

        cache = self._topo_cache
        if (
            strictly_ascending
            and cache is not None
            and len(cache.ids) == n
            and all(ordered[k].id == cache.ids[k] for k in range(n))
        ):
            ids = cache.ids
        else:
            ids = tuple(p.id for p in ordered)

        positions = np.empty((n, 2), dtype=float)
        velocities = np.empty((n, 2), dtype=float)
        radii = np.empty(n, dtype=float)
        masses = np.empty(n, dtype=float)
        for i, particle in enumerate(ordered):
            r_val = _finite_float(particle.radius)
            if r_val is None or r_val <= 0.0:
                raise ValueError(f"particle {particle.id}: invalid radius")
            m_val = _finite_float(particle.mass)
            if m_val is None or m_val <= 0.0:
                raise ValueError(f"particle {particle.id}: invalid mass")
            pos = particle.position
            vel = particle.velocity
            if np.shape(pos) != (2,) or np.shape(vel) != (2,):
                raise ValueError(
                    f"particle {particle.id}: expected 2D position and velocity"
                )
            positions[i] = pos
            velocities[i] = vel
            radii[i] = r_val
            masses[i] = m_val

        topo = self._resolve_topology(ids)
        return ordered, ids, positions, velocities, radii, masses, topo

    def _read(
        self, particles: Sequence[Particle]
    ) -> tuple[list[Particle], tuple[str, ...], np.ndarray, np.ndarray, dict[str, int]]:
        ordered, ids, positions, velocities, _, _, topo = self._read_state(particles)
        return ordered, ids, positions, velocities, topo.index

    def _inspect_fast(
        self,
        ids: tuple[str, ...],
        radii: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        topo: _TopoCache,
        stage: str,
    ) -> PhysicsDiagnostics:
        config = self.config

        def fail(reason: str, affected: Iterable[str]) -> NoReturn:
            raise PhysicsFailure(reason, stage, tuple(affected), positions, velocities)

        n = len(ids)
        if n > config.max_cells:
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
        if n >= 2:
            idx_i, idx_j = _triu_pairs(n)
            dx = positions[idx_j, 0] - positions[idx_i, 0]
            dy = positions[idx_j, 1] - positions[idx_i, 1]
            lengths = np.sqrt(dx * dx + dy * dy)
            pair_radii = radii[idx_i] + radii[idx_j]
            # Compare distances to avoid cancelling at the inclusive boundary.
            bad_overlap = np.flatnonzero(
                lengths < pair_radii * (1 - config.max_overlap)
            )
            if bad_overlap.size:
                k0 = int(bad_overlap[0])
                fail("overlap_limit", (ids[int(idx_i[k0])], ids[int(idx_j[k0])]))
            max_overlap = float(
                np.fmax.reduce((pair_radii - lengths) / pair_radii, initial=0.0)
            )
        max_length = 0.0
        if topo.bond_i.size:
            bdx = positions[topo.bond_j, 0] - positions[topo.bond_i, 0]
            bdy = positions[topo.bond_j, 1] - positions[topo.bond_i, 1]
            blengths = np.sqrt(bdx * bdx + bdy * bdy)
            bradii = radii[topo.bond_i] + radii[topo.bond_j]
            bad_bond = np.flatnonzero(blengths > bradii * config.max_bond_ratio)
            if bad_bond.size:
                b0 = topo.bonds_snapshot[int(bad_bond[0])]
                fail("bond_limit", (b0.first, b0.second))
            max_length = float(np.fmax.reduce(blengths, initial=0.0))
        return PhysicsDiagnostics(
            max_speed=float(np.max(speeds)) if n else 0.0,
            max_overlap=max_overlap,
            max_bond_length=max_length,
        )

    def _inspect(
        self,
        ordered: Sequence[Particle],
        ids: tuple[str, ...],
        positions: np.ndarray,
        velocities: np.ndarray,
        index: Mapping[str, int],
        stage: str,
    ) -> PhysicsDiagnostics:
        radii = np.fromiter((p.radius for p in ordered), dtype=float, count=len(ordered))
        topo = self._resolve_topology(ids)
        return self._inspect_fast(ids, radii, positions, velocities, topo, stage)

    def inspect(self, particles: Sequence[Particle]) -> PhysicsDiagnostics:
        _, ids, positions, velocities, radii, _, topo = self._read_state(particles)
        return self._inspect_fast(ids, radii, positions, velocities, topo, "before")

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
        ordered, ids, positions, velocities, radii, masses, topo = self._read_state(
            particles
        )
        index = topo.index
        before = self._inspect_fast(ids, radii, positions, velocities, topo, "before")
        external = validate_external_forces(external_forces, ids)
        commands = {} if commands is None else commands
        for cell_id, value in commands.items():
            if cell_id not in index:
                raise ValueError(f"command references unknown cell: {cell_id}")
            fval = _finite_float(value)
            if fval is None or not -1.0 <= fval <= 1.0:
                raise ValueError(f"invalid interpreted command for {cell_id}")
        resolved_stiffness: dict[str, float] | None = None
        if cell_stiffness is not None:
            if not isinstance(cell_stiffness, Mapping):
                raise ValueError("cell_stiffness must be a cell-ID mapping")
            resolved_stiffness = {}
            for cell_id, val in cell_stiffness.items():
                if cell_id not in index:
                    raise ValueError(f"cell_stiffness references unknown cell: {cell_id}")
                fval = _finite_float(val)
                if fval is None or fval <= 0.0:
                    raise ValueError(f"invalid cell_stiffness for {cell_id}")
                resolved_stiffness[cell_id] = fval
        resolved_strain: dict[str, float] | None = None
        if cell_max_strain is not None:
            if not isinstance(cell_max_strain, Mapping):
                raise ValueError("cell_max_strain must be a cell-ID mapping")
            resolved_strain = {}
            for cell_id, val in cell_max_strain.items():
                if cell_id not in index:
                    raise ValueError(f"cell_max_strain references unknown cell: {cell_id}")
                fval = _finite_float(val)
                if fval is None or not 0.0 <= fval < 1.0:
                    raise ValueError(f"invalid cell_max_strain for {cell_id}")
                resolved_strain[cell_id] = fval
        resolved_bend_cmds: Mapping[str, float] | None = None
        resolved_bend_k: dict[str, float] | None = None
        resolved_bend_ang: dict[str, float] | None = None
        if (
            topo.hinges_snapshot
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
                    fval = _finite_float(val)
                    if fval is None or not -1.0 <= fval <= 1.0:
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
                    fval = _finite_float(val)
                    if fval is None or fval < 0.0:
                        raise ValueError(f"invalid cell_bend_stiffness for {cell_id}")
                    resolved_bend_k[cell_id] = fval
            if cell_max_bend_angle is not None:
                if not isinstance(cell_max_bend_angle, Mapping):
                    raise ValueError("cell_max_bend_angle must be a cell-ID mapping")
                resolved_bend_ang = {}
                for cell_id, val in cell_max_bend_angle.items():
                    if cell_id not in index:
                        raise ValueError(
                            f"cell_max_bend_angle references unknown cell: {cell_id}"
                        )
                    fval = _finite_float(val)
                    if fval is None or not 0.0 <= fval < math.pi:
                        raise ValueError(f"invalid cell_max_bend_angle for {cell_id}")
                    resolved_bend_ang[cell_id] = fval
        if not ordered:
            return before
        config = self.config
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                forces = compute_repulsion_forces_arrays(
                    positions, radii, stiffness=config.repulsion_stiffness
                )
                forces -= config.drag * velocities
                has_opt_in_drag = (
                    config.quadratic_drag > 0.0 or config.bond_normal_drag > 0.0
                )
                if has_opt_in_drag:
                    speeds = np.hypot(velocities[:, 0], velocities[:, 1])
                    bond_degrees = (
                        topo.bond_degrees
                        if config.bond_normal_drag > 0.0
                        else 0.0
                    )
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
                for i, j, bond in topo.bond_pairs:
                    relative = positions[j] - positions[i]
                    length = math.sqrt(
                        relative[0] * relative[0] + relative[1] * relative[1]
                    )
                    if resolved_stiffness is None and resolved_strain is None:
                        command = 0.5 * (
                            commands.get(bond.first, 0) + commands.get(bond.second, 0)
                        )
                        target = (radii[i] + radii[j]) * (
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
                        target = (radii[i] + radii[j]) * (1.0 + eps)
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
                if topo.hinge_triples:
                    b_cmds = {} if resolved_bend_cmds is None else resolved_bend_cmds
                    for ia, ip, ib, hinge in topo.hinge_triples:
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
        after = self._inspect_fast(ids, radii, new_position, new_velocity, topo, "after")
        for i, particle in enumerate(ordered):
            particle.velocity = new_velocity[i].copy()
            particle.position = new_position[i].copy()
        return PhysicsDiagnostics(
            max(before.max_speed, after.max_speed),
            max(before.max_overlap, after.max_overlap),
            max(before.max_bond_length, after.max_bond_length),
        )
