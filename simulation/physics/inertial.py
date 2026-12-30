"""Opt-in 2D inertial physics; independent of legacy message-edge springs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import NoReturn, Protocol

import numpy as np

from simulation.physics._numba_kernels import (
    DUMMY_MASK_U8,
    DUMMY_UNBONDED_F64,
    EMPTY_F64,
    EMPTY_I64,
    get_physics_kernels,
)
from simulation.physics.repulsion import (
    _triu_pairs,
    compute_repulsion_forces,
    compute_repulsion_forces_arrays,
)

_TOTAL_NUMBA_SUBSTEPS: int = 0
_TOTAL_PYTHON_SUBSTEPS: int = 0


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
    hinge_a: np.ndarray
    hinge_p: np.ndarray
    hinge_b: np.ndarray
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
        self._topo_bonded_mask: tuple[_TopoCache, np.ndarray] | None = None
        self._numba_substeps_executed: int = 0
        self._python_substeps_executed: int = 0

    def _get_bonded_mask(self, topo: _TopoCache) -> np.ndarray:
        cached = self._topo_bonded_mask
        if cached is not None and cached[0] is topo:
            return cached[1]
        n = len(topo.ids)
        mask = np.zeros((n, n), dtype=np.uint8)
        for ia, ib, _ in topo.bond_pairs:
            mask[ia, ib] = 1
            mask[ib, ia] = 1
        self._topo_bonded_mask = (topo, mask)
        return mask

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

        h_a_list: list[int] = []
        h_p_list: list[int] = []
        h_b_list: list[int] = []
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
            ia = index[hinge.first]
            ip = index[hinge.pivot]
            ib = index[hinge.second]
            h_a_list.append(ia)
            h_p_list.append(ip)
            h_b_list.append(ib)
            h_triples.append((ia, ip, ib, hinge))

        topo = _TopoCache(
            ids=ids,
            bonds_snapshot=bonds_snap,
            hinges_snapshot=hinges_snap,
            index=index,
            bond_i=np.ascontiguousarray(b_i_list, dtype=np.int64)
            if b_i_list
            else EMPTY_I64,
            bond_j=np.ascontiguousarray(b_j_list, dtype=np.int64)
            if b_j_list
            else EMPTY_I64,
            bond_pairs=tuple(b_pairs),
            bond_degrees=np.ascontiguousarray(bond_degrees, dtype=np.float64),
            hinge_a=np.ascontiguousarray(h_a_list, dtype=np.int64)
            if h_a_list
            else EMPTY_I64,
            hinge_p=np.ascontiguousarray(h_p_list, dtype=np.int64)
            if h_p_list
            else EMPTY_I64,
            hinge_b=np.ascontiguousarray(h_b_list, dtype=np.int64)
            if h_b_list
            else EMPTY_I64,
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
        *,
        pair_radii: np.ndarray | None = None,
        overlap_thresh: np.ndarray | None = None,
        bradii: np.ndarray | None = None,
        bond_thresh: np.ndarray | None = None,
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
            if pair_radii is None:
                pair_radii = radii[idx_i] + radii[idx_j]
            if overlap_thresh is None:
                overlap_thresh = pair_radii * (1 - config.max_overlap)
            # Compare distances to avoid cancelling at the inclusive boundary.
            overlap_bad = lengths < overlap_thresh
            if np.any(overlap_bad):
                k0 = int(np.flatnonzero(overlap_bad)[0])
                fail("overlap_limit", (ids[int(idx_i[k0])], ids[int(idx_j[k0])]))
            max_overlap = float(
                np.fmax.reduce((pair_radii - lengths) / pair_radii, initial=0.0)
            )
        max_length = 0.0
        if topo.bond_i.size:
            bdx = positions[topo.bond_j, 0] - positions[topo.bond_i, 0]
            bdy = positions[topo.bond_j, 1] - positions[topo.bond_i, 1]
            blengths = np.sqrt(bdx * bdx + bdy * bdy)
            if bond_thresh is None:
                if bradii is None:
                    bradii = radii[topo.bond_i] + radii[topo.bond_j]
                bond_thresh = bradii * config.max_bond_ratio
            bond_bad = blengths > bond_thresh
            if np.any(bond_bad):
                b0 = topo.bonds_snapshot[int(np.flatnonzero(bond_bad)[0])]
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
        numba_kernels = get_physics_kernels()
        if numba_kernels is not None:
            inspect_jit, _ = numba_kernels
            config = self.config
            ok, sp, ov, bl = inspect_jit(
                positions,
                velocities,
                radii,
                topo.bond_i,
                topo.bond_j,
                config.max_speed,
                config.max_distance,
                config.max_overlap,
                config.max_bond_ratio,
                config.max_cells,
            )
            if ok == 1:
                return PhysicsDiagnostics(sp, ov, bl)
        return self._inspect_fast(ids, radii, positions, velocities, topo, "before")

    def can_batch(self) -> bool:
        """Return True only when step() has not been monkeypatched on class or instance."""
        return (
            type(self).step is _ORIGINAL_INERTIAL_STEP
            and "step" not in self.__dict__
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
        unbonded_force_sum: dict[str, np.ndarray] | None = None,
    ) -> PhysicsDiagnostics:
        return self.step_many(
            particles,
            commands,
            substeps=1,
            external_forces=external_forces,
            cell_stiffness=cell_stiffness,
            cell_max_strain=cell_max_strain,
            bend_commands=bend_commands,
            cell_bend_stiffness=cell_bend_stiffness,
            cell_max_bend_angle=cell_max_bend_angle,
            unbonded_force_sum=unbonded_force_sum,
        )

    def _execute_python_substep(
        self,
        ids: tuple[str, ...],
        radii: np.ndarray,
        masses: np.ndarray,
        masses_col: np.ndarray,
        topo: _TopoCache,
        cur_positions: np.ndarray,
        cur_velocities: np.ndarray,
        *,
        bond_specs: list[tuple[int, int, float, float]],
        hinge_specs: list[tuple[int, int, int, float, float]],
        ext_specs: list[tuple[int, float, float]],
        bonded_index_pairs: frozenset[tuple[int, int]] | None,
        record_unbonded: bool,
        check_const_drag: bool,
        pair_radii: np.ndarray | None,
        overlap_thresh: np.ndarray | None,
        bradii: np.ndarray | None,
        bond_thresh: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, PhysicsDiagnostics, np.ndarray | None]:
        global _TOTAL_PYTHON_SUBSTEPS
        self._python_substeps_executed += 1
        _TOTAL_PYTHON_SUBSTEPS += 1

        config = self.config
        n = len(ids)
        drag = config.drag
        dt = config.dt
        rep_stiff = config.repulsion_stiffness
        quad_drag = config.quadratic_drag
        normal_drag = config.bond_normal_drag
        half_normal = 0.5 * normal_drag
        has_opt_in_drag = quad_drag > 0.0 or normal_drag > 0.0
        has_python_loops = bool(bond_specs or hinge_specs)

        sqrt = math.sqrt
        atan2 = math.atan2
        sin = math.sin
        cos = math.cos
        isfinite = math.isfinite

        sub_unbonded_local: np.ndarray | None = None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if not record_unbonded:
                    forces = compute_repulsion_forces_arrays(
                        cur_positions, radii, stiffness=rep_stiff
                    )
                else:
                    # Fresh per-substep buffer preserves exact accumulation order vs step().
                    sub_unbonded_local = np.zeros((n, 2), dtype=float)
                    forces = compute_repulsion_forces_arrays(
                        cur_positions,
                        radii,
                        stiffness=rep_stiff,
                        bonded_pairs=bonded_index_pairs,
                        unbonded_out=sub_unbonded_local,
                    )
                forces -= drag * cur_velocities
                if has_opt_in_drag:
                    if quad_drag > 0.0:
                        speeds = np.hypot(
                            cur_velocities[:, 0], cur_velocities[:, 1]
                        )
                        bond_degrees = (
                            topo.bond_degrees if normal_drag > 0.0 else 0.0
                        )
                        eff_factor = (
                            (
                                drag
                                + quad_drag * speeds
                                + half_normal * bond_degrees
                            )
                            * dt
                            / masses
                        )
                        if np.any(eff_factor >= 1.0):
                            affected = tuple(
                                ids[idx_k]
                                for idx_k in np.flatnonzero(eff_factor >= 1.0)
                            )
                            raise PhysicsFailure(
                                "drag_stability_limit",
                                "integration",
                                affected,
                                cur_positions,
                                cur_velocities,
                            )
                        forces -= (quad_drag * speeds)[:, None] * cur_velocities
                    elif check_const_drag:
                        eff_factor = (
                            (drag + half_normal * topo.bond_degrees)
                            * dt
                            / masses
                        )
                        if np.any(eff_factor >= 1.0):
                            affected = tuple(
                                ids[idx_k]
                                for idx_k in np.flatnonzero(eff_factor >= 1.0)
                            )
                            raise PhysicsFailure(
                                "drag_stability_limit",
                                "integration",
                                affected,
                                cur_positions,
                                cur_velocities,
                            )
                if has_python_loops:
                    px = cur_positions[:, 0].tolist()
                    py = cur_positions[:, 1].tolist()
                    fx = forces[:, 0].tolist()
                    fy = forces[:, 1].tolist()
                    if bond_specs:
                        if normal_drag > 0.0:
                            vx = cur_velocities[:, 0].tolist()
                            vy = cur_velocities[:, 1].tolist()
                            for i, j, bk, bt in bond_specs:
                                dx = px[j] - px[i]
                                dy = py[j] - py[i]
                                dist_sq = dx * dx + dy * dy
                                if dist_sq == 0.0 or not isfinite(dist_sq):
                                    raise PhysicsFailure(
                                        "nonfinite_calculation",
                                        "integration",
                                        ids,
                                        cur_positions,
                                        cur_velocities,
                                    )
                                length = sqrt(dist_sq)
                                scalar = bk * (length - bt)
                                ffx = (scalar * dx) / length
                                ffy = (scalar * dy) / length
                                if not (isfinite(ffx) and isfinite(ffy)):
                                    raise PhysicsFailure(
                                        "nonfinite_calculation",
                                        "integration",
                                        ids,
                                        cur_positions,
                                        cur_velocities,
                                    )
                                fx[i] += ffx
                                fy[i] += ffy
                                fx[j] -= ffx
                                fy[j] -= ffy
                                ux = dx / length
                                uy = dy / length
                                vix = vx[i]
                                viy = vy[i]
                                vjx = vx[j]
                                vjy = vy[j]
                                di = vix * ux + viy * uy
                                dj = vjx * ux + vjy * uy
                                ndx_i = half_normal * (vix - di * ux)
                                ndy_i = half_normal * (viy - di * uy)
                                ndx_j = half_normal * (vjx - dj * ux)
                                ndy_j = half_normal * (vjy - dj * uy)
                                if not (
                                    isfinite(ndx_i)
                                    and isfinite(ndy_i)
                                    and isfinite(ndx_j)
                                    and isfinite(ndy_j)
                                ):
                                    raise PhysicsFailure(
                                        "nonfinite_calculation",
                                        "integration",
                                        ids,
                                        cur_positions,
                                        cur_velocities,
                                    )
                                fx[i] -= ndx_i
                                fy[i] -= ndy_i
                                fx[j] -= ndx_j
                                fy[j] -= ndy_j
                        else:
                            for i, j, bk, bt in bond_specs:
                                dx = px[j] - px[i]
                                dy = py[j] - py[i]
                                dist_sq = dx * dx + dy * dy
                                if dist_sq == 0.0 or not isfinite(dist_sq):
                                    raise PhysicsFailure(
                                        "nonfinite_calculation",
                                        "integration",
                                        ids,
                                        cur_positions,
                                        cur_velocities,
                                    )
                                length = sqrt(dist_sq)
                                scalar = bk * (length - bt)
                                ffx = (scalar * dx) / length
                                ffy = (scalar * dy) / length
                                if not (isfinite(ffx) and isfinite(ffy)):
                                    raise PhysicsFailure(
                                        "nonfinite_calculation",
                                        "integration",
                                        ids,
                                        cur_positions,
                                        cur_velocities,
                                    )
                                fx[i] += ffx
                                fy[i] += ffy
                                fx[j] -= ffx
                                fy[j] -= ffy
                    if hinge_specs:
                        for ia, ip, ib, kh, ht in hinge_specs:
                            d1x = px[ip] - px[ia]
                            d1y = py[ip] - py[ia]
                            d2x = px[ib] - px[ip]
                            d2y = py[ib] - py[ip]
                            r1_sq = d1x * d1x + d1y * d1y
                            r2_sq = d2x * d2x + d2y * d2y
                            if not (isfinite(r1_sq) and isfinite(r2_sq)):
                                raise PhysicsFailure(
                                    "nonfinite_calculation",
                                    "integration",
                                    ids,
                                    cur_positions,
                                    cur_velocities,
                                )
                            if r1_sq <= 1e-12 or r2_sq <= 1e-12:
                                raise PhysicsFailure(
                                    "degenerate_hinge",
                                    "integration",
                                    (ids[ia], ids[ip], ids[ib]),
                                    cur_positions,
                                    cur_velocities,
                                )
                            if kh == 0.0:
                                continue
                            cross = d1x * d2y - d1y * d2x
                            dot = d1x * d2x + d1y * d2y
                            if not (isfinite(cross) and isfinite(dot)):
                                raise PhysicsFailure(
                                    "nonfinite_calculation",
                                    "integration",
                                    ids,
                                    cur_positions,
                                    cur_velocities,
                                )
                            phi = atan2(cross, dot)
                            diff_ang = phi - ht
                            err = atan2(sin(diff_ang), cos(diff_ang))
                            tau = -kh * err
                            fa_x = (tau * (-d1y)) / r1_sq
                            fa_y = (tau * d1x) / r1_sq
                            fb_x = (tau * (-d2y)) / r2_sq
                            fb_y = (tau * d2x) / r2_sq
                            if not (
                                isfinite(fa_x)
                                and isfinite(fa_y)
                                and isfinite(fb_x)
                                and isfinite(fb_y)
                            ):
                                raise PhysicsFailure(
                                    "nonfinite_calculation",
                                    "integration",
                                    ids,
                                    cur_positions,
                                    cur_velocities,
                                )
                            fx[ia] += fa_x
                            fy[ia] += fa_y
                            fx[ib] += fb_x
                            fy[ib] += fb_y
                            fx[ip] -= fa_x + fb_x
                            fy[ip] -= fa_y + fb_y
                    forces[:, 0] = fx
                    forces[:, 1] = fy
                    if not np.isfinite(forces).all():
                        raise PhysicsFailure(
                            "nonfinite_calculation",
                            "integration",
                            ids,
                            cur_positions,
                            cur_velocities,
                        )
                if ext_specs:
                    for e_idx, e_fx, e_fy in ext_specs:
                        forces[e_idx, 0] += e_fx
                        forces[e_idx, 1] += e_fy
                new_vel = cur_velocities + forces / masses_col * dt
                new_pos = cur_positions + new_vel * dt
        except PhysicsFailure:
            raise
        except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
            raise PhysicsFailure(
                "nonfinite_calculation",
                "integration",
                ids,
                cur_positions,
                cur_velocities,
            ) from exc

        after_local = self._inspect_fast(
            ids,
            radii,
            new_pos,
            new_vel,
            topo,
            "after",
            pair_radii=pair_radii,
            overlap_thresh=overlap_thresh,
            bradii=bradii,
            bond_thresh=bond_thresh,
        )
        return new_pos, new_vel, after_local, sub_unbonded_local

    def step_many(
        self,
        particles: Sequence[Particle],
        commands: Mapping[str, float] | None = None,
        *,
        substeps: int = 1,
        external_forces: Mapping[str, Sequence[float]] | None = None,
        cell_stiffness: Mapping[str, float] | None = None,
        cell_max_strain: Mapping[str, float] | None = None,
        bend_commands: Mapping[str, float] | None = None,
        cell_bend_stiffness: Mapping[str, float] | None = None,
        cell_max_bend_angle: Mapping[str, float] | None = None,
        on_substep_check: Callable[[], None] | None = None,
        on_substep_done: Callable[[PhysicsDiagnostics], None] | None = None,
        unbonded_force_sum: dict[str, np.ndarray] | None = None,
    ) -> PhysicsDiagnostics:
        if (
            not isinstance(substeps, Integral)
            or isinstance(substeps, bool)
            or int(substeps) < 1
        ):
            raise ValueError("substeps must be a positive integer")
        if unbonded_force_sum is not None and not isinstance(unbonded_force_sum, dict):
            raise ValueError("unbonded_force_sum must be a dict or None")
        n_substeps = int(substeps)

        ordered, ids, positions, velocities, radii, masses, topo = self._read_state(
            particles
        )
        index = topo.index
        config = self.config
        n = len(ids)

        pair_radii: np.ndarray | None = None
        overlap_thresh: np.ndarray | None = None
        bradii: np.ndarray | None = None
        bond_thresh: np.ndarray | None = None

        numba_kernels = get_physics_kernels()
        if numba_kernels is not None:
            inspect_jit, step_jit = numba_kernels
            ok_b, b_sp, b_ov, b_bl = inspect_jit(
                positions,
                velocities,
                radii,
                topo.bond_i,
                topo.bond_j,
                config.max_speed,
                config.max_distance,
                config.max_overlap,
                config.max_bond_ratio,
                config.max_cells,
            )
            if ok_b == 1:
                before = PhysicsDiagnostics(b_sp, b_ov, b_bl)
            else:
                if n <= config.max_cells:
                    if n >= 2:
                        idx_i, idx_j = _triu_pairs(n)
                        pair_radii = radii[idx_i] + radii[idx_j]
                        overlap_thresh = pair_radii * (1 - config.max_overlap)
                    if topo.bond_i.size:
                        bradii = radii[topo.bond_i] + radii[topo.bond_j]
                        bond_thresh = bradii * config.max_bond_ratio
                before = self._inspect_fast(
                    ids,
                    radii,
                    positions,
                    velocities,
                    topo,
                    "before",
                    pair_radii=pair_radii,
                    overlap_thresh=overlap_thresh,
                    bradii=bradii,
                    bond_thresh=bond_thresh,
                )
        else:
            inspect_jit = None
            step_jit = None
            if n <= config.max_cells:
                if n >= 2:
                    idx_i, idx_j = _triu_pairs(n)
                    pair_radii = radii[idx_i] + radii[idx_j]
                    overlap_thresh = pair_radii * (1 - config.max_overlap)
                if topo.bond_i.size:
                    bradii = radii[topo.bond_i] + radii[topo.bond_j]
                    bond_thresh = bradii * config.max_bond_ratio
            before = self._inspect_fast(
                ids,
                radii,
                positions,
                velocities,
                topo,
                "before",
                pair_radii=pair_radii,
                overlap_thresh=overlap_thresh,
                bradii=bradii,
                bond_thresh=bond_thresh,
            )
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
            for k in range(n_substeps):
                if k > 0 and on_substep_check is not None:
                    on_substep_check()
                if on_substep_done is not None:
                    on_substep_done(before)
            return before

        # Precompute per-bond, per-hinge, and external-force constants once per interval.
        m_bonds = len(topo.bond_pairs)
        m_hinges = len(topo.hinge_triples)
        m_ext = len(external)

        bond_specs: list[tuple[int, int, float, float]] = []
        bond_k_arr = EMPTY_F64
        bond_target_arr = EMPTY_F64
        if m_bonds:
            if step_jit is not None:
                bond_k_arr = np.empty(m_bonds, dtype=np.float64)
                bond_target_arr = np.empty(m_bonds, dtype=np.float64)
            if resolved_stiffness is None and resolved_strain is None:
                k_uniform = config.spring_stiffness
                s_uniform = config.max_strain
                if step_jit is not None:
                    for b_idx, (i, j, bond) in enumerate(topo.bond_pairs):
                        command = 0.5 * (
                            commands.get(bond.first, 0) + commands.get(bond.second, 0)
                        )
                        bond_k_arr[b_idx] = k_uniform
                        bond_target_arr[b_idx] = (
                            float(radii[i]) + float(radii[j])
                        ) * (1 + s_uniform * command)
                else:
                    for i, j, bond in topo.bond_pairs:
                        command = 0.5 * (
                            commands.get(bond.first, 0) + commands.get(bond.second, 0)
                        )
                        target = (float(radii[i]) + float(radii[j])) * (
                            1 + s_uniform * command
                        )
                        bond_specs.append((i, j, k_uniform, target))
            else:
                k_default = config.spring_stiffness
                s_default = config.max_strain
                if step_jit is not None:
                    for b_idx, (i, j, bond) in enumerate(topo.bond_pairs):
                        s_i = (
                            s_default
                            if resolved_strain is None
                            else resolved_strain.get(bond.first, s_default)
                        )
                        s_j = (
                            s_default
                            if resolved_strain is None
                            else resolved_strain.get(bond.second, s_default)
                        )
                        k_i = (
                            k_default
                            if resolved_stiffness is None
                            else resolved_stiffness.get(bond.first, k_default)
                        )
                        k_j = (
                            k_default
                            if resolved_stiffness is None
                            else resolved_stiffness.get(bond.second, k_default)
                        )
                        eps = 0.5 * (
                            s_i * commands.get(bond.first, 0.0)
                            + s_j * commands.get(bond.second, 0.0)
                        )
                        bond_k_arr[b_idx] = 0.5 * (k_i + k_j)
                        bond_target_arr[b_idx] = (
                            float(radii[i]) + float(radii[j])
                        ) * (1.0 + eps)
                else:
                    for i, j, bond in topo.bond_pairs:
                        s_i = (
                            s_default
                            if resolved_strain is None
                            else resolved_strain.get(bond.first, s_default)
                        )
                        s_j = (
                            s_default
                            if resolved_strain is None
                            else resolved_strain.get(bond.second, s_default)
                        )
                        k_i = (
                            k_default
                            if resolved_stiffness is None
                            else resolved_stiffness.get(bond.first, k_default)
                        )
                        k_j = (
                            k_default
                            if resolved_stiffness is None
                            else resolved_stiffness.get(bond.second, k_default)
                        )
                        eps = 0.5 * (
                            s_i * commands.get(bond.first, 0.0)
                            + s_j * commands.get(bond.second, 0.0)
                        )
                        target = (float(radii[i]) + float(radii[j])) * (1.0 + eps)
                        k_ij = 0.5 * (k_i + k_j)
                        bond_specs.append((i, j, k_ij, target))

        hinge_specs: list[tuple[int, int, int, float, float]] = []
        hinge_k_arr = EMPTY_F64
        hinge_target_arr = EMPTY_F64
        if m_hinges:
            b_cmds = {} if resolved_bend_cmds is None else resolved_bend_cmds
            if step_jit is not None:
                hinge_k_arr = np.empty(m_hinges, dtype=np.float64)
                hinge_target_arr = np.empty(m_hinges, dtype=np.float64)
                for h_idx, (ia, ip, ib, hinge) in enumerate(topo.hinge_triples):
                    if resolved_bend_k is None:
                        hinge_k_arr[h_idx] = 0.0
                        hinge_target_arr[h_idx] = 0.0
                        continue
                    k_a = resolved_bend_k.get(hinge.first, 0.0)
                    k_p = resolved_bend_k.get(hinge.pivot, 0.0)
                    k_b = resolved_bend_k.get(hinge.second, 0.0)
                    k_h = 0.25 * k_a + 0.50 * k_p + 0.25 * k_b
                    if k_h == 0.0:
                        hinge_k_arr[h_idx] = 0.0
                        hinge_target_arr[h_idx] = 0.0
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
                    hinge_k_arr[h_idx] = k_h
                    hinge_target_arr[h_idx] = hinge.rest_angle + delta
            else:
                for ia, ip, ib, hinge in topo.hinge_triples:
                    if resolved_bend_k is None:
                        hinge_specs.append((ia, ip, ib, 0.0, 0.0))
                        continue
                    k_a = resolved_bend_k.get(hinge.first, 0.0)
                    k_p = resolved_bend_k.get(hinge.pivot, 0.0)
                    k_b = resolved_bend_k.get(hinge.second, 0.0)
                    k_h = 0.25 * k_a + 0.50 * k_p + 0.25 * k_b
                    if k_h == 0.0:
                        hinge_specs.append((ia, ip, ib, 0.0, 0.0))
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
                    hinge_specs.append((ia, ip, ib, k_h, hinge.rest_angle + delta))

        ext_specs: list[tuple[int, float, float]] = []
        ext_idx_arr = EMPTY_I64
        ext_fx_arr = EMPTY_F64
        ext_fy_arr = EMPTY_F64
        if m_ext:
            if step_jit is not None:
                ext_idx_arr = np.empty(m_ext, dtype=np.int64)
                ext_fx_arr = np.empty(m_ext, dtype=np.float64)
                ext_fy_arr = np.empty(m_ext, dtype=np.float64)
                for e_i, (cell_id, vec) in enumerate(external.items()):
                    ext_idx_arr[e_i] = index[cell_id]
                    ext_fx_arr[e_i] = float(vec[0])
                    ext_fy_arr[e_i] = float(vec[1])
            else:
                ext_specs = [
                    (index[cell_id], float(vec[0]), float(vec[1]))
                    for cell_id, vec in external.items()
                ]

        completed = 0
        max_speed = before.max_speed
        max_overlap = before.max_overlap
        max_bond_length = before.max_bond_length
        prev_diag = before

        drag = config.drag
        dt = config.dt
        rep_stiff = config.repulsion_stiffness
        quad_drag = config.quadratic_drag
        normal_drag = config.bond_normal_drag
        has_opt_in_drag = quad_drag > 0.0 or normal_drag > 0.0
        masses_col = masses[:, None]
        const_drag_checked = False

        bonded_index_pairs: frozenset[tuple[int, int]] | None = None
        unbonded_acc: np.ndarray | None = None
        if unbonded_force_sum is not None:
            unbonded_acc = np.zeros((n, 2), dtype=float)
            if step_jit is None:
                bonded_index_pairs = frozenset(
                    (ia, ib) if ia < ib else (ib, ia)
                    for ia, ib, _ in topo.bond_pairs
                )

        try:
            if step_jit is not None:
                # Double-buffered scratch arrays prevent aliasing/corruption on ok==0 fallback.
                cur_pos = positions
                nxt_pos = np.empty((n, 2), dtype=np.float64)
                cur_vel = velocities
                nxt_vel = np.empty((n, 2), dtype=np.float64)
                forces_scratch = np.empty((n, 2), dtype=np.float64)
                if unbonded_acc is not None:
                    record_unbonded = True
                    bonded_mask = self._get_bonded_mask(topo)
                    sub_unbonded_buf = np.empty((n, 2), dtype=np.float64)
                else:
                    record_unbonded = False
                    bonded_mask = DUMMY_MASK_U8
                    sub_unbonded_buf = DUMMY_UNBONDED_F64

                for k in range(n_substeps):
                    if k > 0 and on_substep_check is not None:
                        on_substep_check()
                    ok, a_sp, a_ov, a_bl = step_jit(
                        cur_pos,
                        cur_vel,
                        radii,
                        masses,
                        topo.bond_i,
                        topo.bond_j,
                        bond_k_arr,
                        bond_target_arr,
                        topo.bond_degrees,
                        bonded_mask,
                        topo.hinge_a,
                        topo.hinge_p,
                        topo.hinge_b,
                        hinge_k_arr,
                        hinge_target_arr,
                        ext_idx_arr,
                        ext_fx_arr,
                        ext_fy_arr,
                        dt,
                        drag,
                        rep_stiff,
                        quad_drag,
                        normal_drag,
                        config.max_speed,
                        config.max_distance,
                        config.max_overlap,
                        config.max_bond_ratio,
                        config.max_cells,
                        record_unbonded,
                        forces_scratch,
                        nxt_pos,
                        nxt_vel,
                        sub_unbonded_buf,
                    )
                    if ok == 1:
                        cur_pos, nxt_pos = nxt_pos, cur_pos
                        cur_vel, nxt_vel = nxt_vel, cur_vel
                        positions = cur_pos
                        velocities = cur_vel
                        if unbonded_acc is not None:
                            unbonded_acc += sub_unbonded_buf
                        global _TOTAL_NUMBA_SUBSTEPS
                        self._numba_substeps_executed += 1
                        _TOTAL_NUMBA_SUBSTEPS += 1
                        after = PhysicsDiagnostics(a_sp, a_ov, a_bl)
                    else:
                        if m_bonds and not bond_specs:
                            bond_specs = [
                                (
                                    int(topo.bond_i[b_idx]),
                                    int(topo.bond_j[b_idx]),
                                    float(bond_k_arr[b_idx]),
                                    float(bond_target_arr[b_idx]),
                                )
                                for b_idx in range(m_bonds)
                            ]
                        if m_hinges and not hinge_specs:
                            hinge_specs = [
                                (
                                    int(topo.hinge_a[h_idx]),
                                    int(topo.hinge_p[h_idx]),
                                    int(topo.hinge_b[h_idx]),
                                    float(hinge_k_arr[h_idx]),
                                    float(hinge_target_arr[h_idx]),
                                )
                                for h_idx in range(m_hinges)
                            ]
                        if m_ext and not ext_specs:
                            ext_specs = [
                                (
                                    int(ext_idx_arr[e_idx]),
                                    float(ext_fx_arr[e_idx]),
                                    float(ext_fy_arr[e_idx]),
                                )
                                for e_idx in range(m_ext)
                            ]
                        if unbonded_acc is not None and bonded_index_pairs is None:
                            bonded_index_pairs = frozenset(
                                (ia, ib) if ia < ib else (ib, ia)
                                for ia, ib, _ in topo.bond_pairs
                            )
                        if pair_radii is None and n >= 2 and n <= config.max_cells:
                            idx_i, idx_j = _triu_pairs(n)
                            pair_radii = radii[idx_i] + radii[idx_j]
                            overlap_thresh = pair_radii * (1 - config.max_overlap)
                        if bond_thresh is None and topo.bond_i.size and n <= config.max_cells:
                            bradii = radii[topo.bond_i] + radii[topo.bond_j]
                            bond_thresh = bradii * config.max_bond_ratio
                        new_position, new_velocity, after, sub_unbonded = (
                            self._execute_python_substep(
                                ids,
                                radii,
                                masses,
                                masses_col,
                                topo,
                                cur_pos,
                                cur_vel,
                                bond_specs=bond_specs,
                                hinge_specs=hinge_specs,
                                ext_specs=ext_specs,
                                bonded_index_pairs=bonded_index_pairs,
                                record_unbonded=unbonded_acc is not None,
                                check_const_drag=True,
                                pair_radii=pair_radii,
                                overlap_thresh=overlap_thresh,
                                bradii=bradii,
                                bond_thresh=bond_thresh,
                            )
                        )
                        cur_pos = new_position
                        cur_vel = new_velocity
                        positions = cur_pos
                        velocities = cur_vel
                        if unbonded_acc is not None and sub_unbonded is not None:
                            unbonded_acc += sub_unbonded
                    completed = k + 1
                    step_diag = PhysicsDiagnostics(
                        max(prev_diag.max_speed, after.max_speed),
                        max(prev_diag.max_overlap, after.max_overlap),
                        max(prev_diag.max_bond_length, after.max_bond_length),
                    )
                    if step_diag.max_speed > max_speed:
                        max_speed = step_diag.max_speed
                    if step_diag.max_overlap > max_overlap:
                        max_overlap = step_diag.max_overlap
                    if step_diag.max_bond_length > max_bond_length:
                        max_bond_length = step_diag.max_bond_length
                    prev_diag = after
                    if on_substep_done is not None:
                        on_substep_done(step_diag)
            else:
                record_unb_py = unbonded_acc is not None
                for k in range(n_substeps):
                    if k > 0 and on_substep_check is not None:
                        on_substep_check()
                    new_position, new_velocity, after, sub_unbonded = (
                        self._execute_python_substep(
                            ids,
                            radii,
                            masses,
                            masses_col,
                            topo,
                            positions,
                            velocities,
                            bond_specs=bond_specs,
                            hinge_specs=hinge_specs,
                            ext_specs=ext_specs,
                            bonded_index_pairs=bonded_index_pairs,
                            record_unbonded=record_unb_py,
                            check_const_drag=not const_drag_checked,
                            pair_radii=pair_radii,
                            overlap_thresh=overlap_thresh,
                            bradii=bradii,
                            bond_thresh=bond_thresh,
                        )
                    )
                    if has_opt_in_drag and quad_drag == 0.0:
                        const_drag_checked = True
                    positions = new_position
                    velocities = new_velocity
                    if unbonded_acc is not None and sub_unbonded is not None:
                        unbonded_acc += sub_unbonded
                    completed = k + 1
                    step_diag = PhysicsDiagnostics(
                        max(prev_diag.max_speed, after.max_speed),
                        max(prev_diag.max_overlap, after.max_overlap),
                        max(prev_diag.max_bond_length, after.max_bond_length),
                    )
                    if step_diag.max_speed > max_speed:
                        max_speed = step_diag.max_speed
                    if step_diag.max_overlap > max_overlap:
                        max_overlap = step_diag.max_overlap
                    if step_diag.max_bond_length > max_bond_length:
                        max_bond_length = step_diag.max_bond_length
                    prev_diag = after
                    if on_substep_done is not None:
                        on_substep_done(step_diag)
        finally:
            if completed > 0:
                for i, particle in enumerate(ordered):
                    particle.velocity = velocities[i].copy()
                    particle.position = positions[i].copy()
                if unbonded_force_sum is not None and unbonded_acc is not None:
                    for i, cid in enumerate(ids):
                        existing = unbonded_force_sum.get(cid)
                        if existing is None:
                            unbonded_force_sum[cid] = unbonded_acc[i].copy()
                        else:
                            existing += unbonded_acc[i]
        return PhysicsDiagnostics(max_speed, max_overlap, max_bond_length)


_ORIGINAL_INERTIAL_STEP = InertialPhysicsSolver.step
