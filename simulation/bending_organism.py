"""Coarse-grained 3-tissue joint-bending organism world (opt-in AngularHinge)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import asdict, dataclass, replace
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from simulation.agent import Agent
from simulation.cell import Cell
from simulation.cppn import CPPNGenome
from simulation.differentiated_organism import (
    HOMOGENEOUS_PRESET,
    TISSUE_PRESETS,
    DifferentiatedOrganismWorld,
    TissuePreset,
)
from simulation.fields import FieldChannel
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.interpreter_genome import InterpreterGenome
from simulation.minimal_organism import _MAX_NEIGHBOR_INPUT_SLOTS
import simulation.minimal_organism as _minimal_organism_mod
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    Particle,
    PhysicalBond,
)


@dataclass
class PassiveParticle:
    """Non-living physical particle simulated alongside cells by InertialPhysicsSolver."""

    id: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.45
    mass: float = 1.0
    stiffness: float = 30.0
    max_strain: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("PassiveParticle id must be a nonempty string")
        for vec_name in ("position", "velocity"):
            raw = getattr(self, vec_name)
            if isinstance(raw, (str, bytes)):
                raise ValueError(
                    f"PassiveParticle {vec_name} must be a finite 2D real vector"
                )
            arr = np.asarray(raw)
            if arr.shape != (2,) or arr.dtype.kind not in "iuf":
                raise ValueError(
                    f"PassiveParticle {vec_name} must be a finite 2D real vector"
                )
            if (
                not isinstance(raw, np.ndarray)
                and isinstance(raw, Sequence)
                and any(isinstance(x, (bool, np.bool_)) for x in raw)
            ):
                raise ValueError(
                    f"PassiveParticle {vec_name} must not contain boolean entries"
                )
            vec = np.array(arr, dtype=float, copy=True)
            if not np.isfinite(vec).all():
                raise ValueError(f"PassiveParticle {vec_name} must be finite")
            setattr(self, vec_name, vec)
        for scalar_name in ("radius", "mass", "stiffness"):
            val = getattr(self, scalar_name)
            if not isinstance(val, Real) or isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"PassiveParticle {scalar_name} must be a finite positive real"
                )
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(
                    f"PassiveParticle {scalar_name} must be a finite positive real"
                )
            setattr(self, scalar_name, fval)
        ms = self.max_strain
        if not isinstance(ms, Real) or isinstance(ms, (bool, np.bool_)):
            raise ValueError(
                "PassiveParticle max_strain must be a finite real in [0, 1)"
            )
        fms = float(ms)
        if not math.isfinite(fms) or not (0.0 <= fms < 1.0):
            raise ValueError("PassiveParticle max_strain must be in [0, 1)")
        self.max_strain = fms


@dataclass(frozen=True)
class AdhesionConfig:
    """Opt-in birth-time same-Agent local physical adhesion configuration."""

    adhesion_radius: float = 1.25
    max_bond_degree: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.adhesion_radius, Real) or isinstance(
            self.adhesion_radius, bool
        ):
            raise ValueError("adhesion_radius must be a finite positive real number")
        rad = float(self.adhesion_radius)
        if not math.isfinite(rad) or rad <= 0.0:
            raise ValueError("adhesion_radius must be a finite positive real number")
        if (
            not isinstance(self.max_bond_degree, Integral)
            or isinstance(self.max_bond_degree, bool)
            or int(self.max_bond_degree) < 2
        ):
            raise ValueError("max_bond_degree must be an integer >= 2")
        object.__setattr__(self, "adhesion_radius", rad)
        object.__setattr__(self, "max_bond_degree", int(self.max_bond_degree))


def lineage_bonds_for_hinges(
    bonds: Sequence[PhysicalBond],
    adhesion_bonds: AbstractSet[PhysicalBond],
    added_adhesion: Sequence[PhysicalBond],
    child_id: str,
) -> tuple[PhysicalBond, ...]:
    """Return the existing bonds that may form a hinge with a new child.

    Adhesion bonds never create AngularHinges, and closed triangles never get
    internal hinges.
    """
    targets = {b.first if b.second == child_id else b.second for b in added_adhesion}
    return tuple(
        b
        for b in bonds
        if b not in adhesion_bonds
        and b.first not in targets
        and b.second not in targets
    )


def adhesion_bonds_for_new_birth(
    existing_bonds: Sequence[PhysicalBond],
    cells: Sequence[Cell],
    parent_id: str,
    child: Cell,
    adhesion_config: AdhesionConfig,
) -> tuple[PhysicalBond, ...]:
    """Select deterministic birth-time same-Agent adhesion bonds by physical distance."""
    if not isinstance(adhesion_config, AdhesionConfig):
        raise ValueError("adhesion_config must be an AdhesionConfig")
    lineage_bond = PhysicalBond(parent_id, child.id)
    existing_set = set(existing_bonds)
    degrees: dict[str, int] = {}
    for bond in (*existing_bonds, lineage_bond):
        degrees[bond.first] = degrees.get(bond.first, 0) + 1
        degrees[bond.second] = degrees.get(bond.second, 0) + 1

    child_pos = np.asarray(child.position, dtype=float)
    candidates: list[tuple[float, int, str]] = []
    for other in cells:
        if other.id == parent_id or other.id == child.id:
            continue
        if other.agent_id != child.agent_id:
            continue
        cand_bond = PhysicalBond(child.id, other.id)
        if cand_bond in existing_set:
            continue
        other_pos = np.asarray(other.position, dtype=float)
        dist = math.hypot(
            float(child_pos[0] - other_pos[0]), float(child_pos[1] - other_pos[1])
        )
        if dist <= adhesion_config.adhesion_radius:
            b_order = int(getattr(other, "birth_order", 0))
            candidates.append((dist, b_order, other.id))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    added: list[PhysicalBond] = []
    max_deg = adhesion_config.max_bond_degree
    for _, _, other_id in candidates:
        if degrees.get(child.id, 0) >= max_deg:
            break
        if degrees.get(other_id, 0) >= max_deg:
            continue
        added.append(PhysicalBond(child.id, other_id))
        degrees[child.id] = degrees.get(child.id, 0) + 1
        degrees[other_id] = degrees.get(other_id, 0) + 1
    return tuple(added)


@dataclass(frozen=True)
class BendingTissuePreset(TissuePreset):
    bend_stiffness: float = 0.0
    max_bend_angle: float = 0.0


BENDING_TISSUE_PRESETS: dict[int, BendingTissuePreset] = {
    0: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[0]),
        bend_stiffness=5.0,
        max_bend_angle=0.50,
    ),
    1: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[1]),
        bend_stiffness=12.0,
        max_bend_angle=0.95,
    ),
    2: BendingTissuePreset(
        **asdict(TISSUE_PRESETS[2]),
        bend_stiffness=20.0,
        max_bend_angle=0.0,
    ),
}

BENDING_HOMOGENEOUS_PRESET = BendingTissuePreset(
    **asdict(HOMOGENEOUS_PRESET),
    bend_stiffness=7.0,
    max_bend_angle=0.65,
)


class BendingOrganismInterpreter(SlotBasedInterpreter):
    """Raw Vector interpreter supporting coarse-grained joint bending and tissue differentiation."""

    def __init__(
        self,
        slot_defs: Mapping[str, slice | int | np.ndarray] | None = None,
        *,
        raw_size: int = 12,
    ) -> None:
        if not isinstance(raw_size, Integral) or isinstance(raw_size, bool) or int(raw_size) <= 0:
            raise ValueError("raw_size must be a positive integer")
        resolved_raw_size = int(raw_size)
        if slot_defs is None and resolved_raw_size != 12:
            raise ValueError("slot_defs must be explicitly provided when raw_size != 12")
        resolved_defs = (
            {
                "state": slice(0, 4),
                "bud": slice(4, 7),
                "contraction": 7,
                "child_profile_logits": slice(8, 11),
                "bend": 11,
            }
            if slot_defs is None
            else dict(slot_defs)
        )
        self.raw_size = resolved_raw_size
        super().__init__(resolved_defs)

    def interpret(self, output, profile=0) -> dict:
        if profile not in BENDING_TISSUE_PRESETS:
            raise ValueError(f"unsupported bending profile: {profile!r}")
        if isinstance(output, dict):
            raise ValueError(
                f"expected a {self.raw_size}-element Raw Vector, not keyed outputs"
            )
        vector = np.asarray(output, dtype=float)
        if vector.shape != (self.raw_size,) or not np.isfinite(vector).all():
            raise ValueError(
                f"expected a finite {self.raw_size}-element Raw Vector"
            )
        slots = super().interpret(vector, profile)
        c = float(slots["contraction"])
        slots["contraction"] = -1.0 if c < -1.0 else (1.0 if c > 1.0 else c)
        b = float(slots["bend"])
        slots["bend"] = -1.0 if b < -1.0 else (1.0 if b > 1.0 else b)
        slots["child_profile_logits"] = slots["child_profile_logits"].copy()
        return slots


def hinges_for_new_birth(
    existing_bonds: Sequence[PhysicalBond],
    cells_by_id: Mapping[str, Cell],
    parent_id: str,
    child: Cell,
) -> tuple[AngularHinge, ...]:
    """Create canonical hinges between child and every existing bonded neighbor of parent_id."""
    parent = cells_by_id[parent_id]
    parent_dev = np.asarray(parent.development_position, dtype=float)
    child_dev = np.asarray(child.development_position, dtype=float)
    d2 = child_dev - parent_dev

    neighbor_ids: list[str] = []
    for bond in existing_bonds:
        if bond.first == parent_id and bond.second != child.id:
            neighbor_ids.append(bond.second)
        elif bond.second == parent_id and bond.first != child.id:
            neighbor_ids.append(bond.first)
    neighbor_ids.sort()

    added: list[AngularHinge] = []
    for other_id in neighbor_ids:
        other_dev = np.asarray(cells_by_id[other_id].development_position, dtype=float)
        d1 = parent_dev - other_dev
        phi0 = math.atan2(
            float(d1[0] * d2[1] - d1[1] * d2[0]),
            float(d1[0] * d2[0] + d1[1] * d2[1]),
        )
        added.append(AngularHinge(other_id, parent_id, child.id, rest_angle=phi0))
    return tuple(added)


def _validate_2d_field_source(
    position: Sequence[float] | None, name: str
) -> tuple[float, float] | None:
    if position is None:
        return None
    if isinstance(position, (str, bytes)):
        raise ValueError(f"{name} must be a 2D sequence of finite real coordinates")
    if isinstance(position, np.ndarray):
        if position.shape != (2,) or position.dtype == np.bool_:
            raise ValueError(f"{name} must be a 2D sequence of finite real coordinates")
        raw_coords = position.tolist()
    elif isinstance(position, Sequence):
        if len(position) != 2:
            raise ValueError(f"{name} must be a 2D sequence of finite real coordinates")
        raw_coords = list(position)
    else:
        raise ValueError(f"{name} must be a 2D sequence of finite real coordinates")
    coords: list[float] = []
    for coord in raw_coords:
        if not isinstance(coord, Real) or isinstance(coord, (bool, np.bool_)):
            raise ValueError(f"{name} coordinates must be finite real numbers")
        val = float(coord)
        if not math.isfinite(val):
            raise ValueError(f"{name} coordinates must be finite real numbers")
        coords.append(val)
    return (coords[0], coords[1])


class BendingOrganismWorld(DifferentiatedOrganismWorld):
    """18..31-input, 12-output organism world with conservative 3-cell AngularHinge actuation."""

    _expected_io_shape = (18, 12)

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        max_cells: int = 64,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = False,
        axial_only: bool = False,
        slot_genome: InterpreterGenome | None = None,
        physics_substeps_override: int | None = None,
        adhesion_config: AdhesionConfig | None = None,
        field_sensing: bool = False,
        field_sigma: float = 8.0,
        field_source: Sequence[float] | None = None,
        zero_field_inputs: bool = False,
        invert_field_gradient: bool = False,
        field_frame: Literal["world", "body_local"] = "world",
        bond_signaling: bool = False,
        zero_bond_signals: bool = False,
        secondary_field_sensing: bool = False,
        secondary_field_sigma: float = 4.0,
        secondary_field_source: Sequence[float] | None = None,
        zero_secondary_field_inputs: bool = False,
        invert_secondary_field_gradient: bool = False,
        tactile_sensing: bool = False,
        tactile_force_scale: float = 2.0,
        tactile_frame: Literal["world", "body_local"] = "world",
        zero_tactile_inputs: bool = False,
        invert_tactile_force: bool = False,
    ) -> None:
        if not isinstance(axial_only, bool):
            raise ValueError("axial_only must be a boolean")
        for flag_name, flag_val in (
            ("field_sensing", field_sensing),
            ("zero_field_inputs", zero_field_inputs),
            ("invert_field_gradient", invert_field_gradient),
            ("bond_signaling", bond_signaling),
            ("zero_bond_signals", zero_bond_signals),
            ("secondary_field_sensing", secondary_field_sensing),
            ("zero_secondary_field_inputs", zero_secondary_field_inputs),
            ("invert_secondary_field_gradient", invert_secondary_field_gradient),
            ("tactile_sensing", tactile_sensing),
            ("zero_tactile_inputs", zero_tactile_inputs),
            ("invert_tactile_force", invert_tactile_force),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a boolean")
        if not isinstance(field_frame, str) or field_frame not in (
            "world",
            "body_local",
        ):
            raise ValueError("field_frame must be 'world' or 'body_local'")
        if field_frame != "world" and not field_sensing:
            raise ValueError("field_frame='body_local' requires field_sensing=True")
        if not isinstance(tactile_frame, str) or tactile_frame not in (
            "world",
            "body_local",
        ):
            raise ValueError("tactile_frame must be 'world' or 'body_local'")
        if tactile_frame != "world" and not tactile_sensing:
            raise ValueError("tactile_frame='body_local' requires tactile_sensing=True")
        if not isinstance(tactile_force_scale, Real) or isinstance(
            tactile_force_scale, (bool, np.bool_)
        ):
            raise ValueError(
                "tactile_force_scale must be a finite positive real number"
            )
        resolved_tactile_scale = float(tactile_force_scale)
        if not math.isfinite(resolved_tactile_scale) or resolved_tactile_scale <= 0.0:
            raise ValueError(
                "tactile_force_scale must be a finite positive real number"
            )
        if zero_tactile_inputs and not tactile_sensing:
            raise ValueError("zero_tactile_inputs requires tactile_sensing=True")
        if invert_tactile_force and not tactile_sensing:
            raise ValueError("invert_tactile_force requires tactile_sensing=True")
        if not isinstance(field_sigma, Real) or isinstance(field_sigma, bool):
            raise ValueError("field_sigma must be a finite positive real number")
        resolved_field_sigma = float(field_sigma)
        if not math.isfinite(resolved_field_sigma) or resolved_field_sigma <= 0.0:
            raise ValueError("field_sigma must be a finite positive real number")
        if not isinstance(secondary_field_sigma, Real) or isinstance(
            secondary_field_sigma, bool
        ):
            raise ValueError(
                "secondary_field_sigma must be a finite positive real number"
            )
        resolved_secondary_sigma = float(secondary_field_sigma)
        if (
            not math.isfinite(resolved_secondary_sigma)
            or resolved_secondary_sigma <= 0.0
        ):
            raise ValueError(
                "secondary_field_sigma must be a finite positive real number"
            )
        if zero_field_inputs and not field_sensing:
            raise ValueError("zero_field_inputs requires field_sensing=True")
        if invert_field_gradient and not field_sensing:
            raise ValueError("invert_field_gradient requires field_sensing=True")
        if zero_bond_signals and not bond_signaling:
            raise ValueError("zero_bond_signals requires bond_signaling=True")
        if secondary_field_sensing and not field_sensing:
            raise ValueError("secondary_field_sensing requires field_sensing=True")
        if zero_secondary_field_inputs and not secondary_field_sensing:
            raise ValueError(
                "zero_secondary_field_inputs requires secondary_field_sensing=True"
            )
        if invert_secondary_field_gradient and not secondary_field_sensing:
            raise ValueError(
                "invert_secondary_field_gradient requires secondary_field_sensing=True"
            )
        if slot_genome is not None and (
            not isinstance(slot_genome, InterpreterGenome) or slot_genome.raw_size != 12
        ):
            raise ValueError("slot_genome must be an InterpreterGenome with raw_size=12")
        if adhesion_config is not None and not isinstance(
            adhesion_config, AdhesionConfig
        ):
            raise ValueError("adhesion_config must be an AdhesionConfig or None")
        if (
            adhesion_config is not None
            and adhesion_config.max_bond_degree > _MAX_NEIGHBOR_INPUT_SLOTS
        ):
            raise ValueError(
                f"max_bond_degree={adhesion_config.max_bond_degree} exceeds the "
                f"{_MAX_NEIGHBOR_INPUT_SLOTS}-slot physical neighbor input layout; "
                f"expanding above {_MAX_NEIGHBOR_INPUT_SLOTS} requires expanding the input layout"
            )
        self.axial_only = axial_only
        self.slot_genome = slot_genome
        self.adhesion_config = adhesion_config
        self._adhesion_config_key = adhesion_config
        self._adhesion_config_dict: dict[str, object] | None = (
            None if adhesion_config is None else asdict(adhesion_config)
        )
        self.field_sensing = field_sensing
        self.field_sigma = resolved_field_sigma
        self.zero_field_inputs = zero_field_inputs
        self.invert_field_gradient = invert_field_gradient
        self.field_frame = field_frame
        self.bond_signaling = bond_signaling
        self.zero_bond_signals = zero_bond_signals
        self.secondary_field_sensing = secondary_field_sensing
        self.secondary_field_sigma = resolved_secondary_sigma
        self.zero_secondary_field_inputs = zero_secondary_field_inputs
        self.invert_secondary_field_gradient = invert_secondary_field_gradient
        self.tactile_sensing = tactile_sensing
        self.tactile_force_scale = resolved_tactile_scale
        self.tactile_frame = tactile_frame
        self.zero_tactile_inputs = zero_tactile_inputs
        self.invert_tactile_force = invert_tactile_force
        self._field_source: tuple[float, float] | None = None
        self._field_channel: FieldChannel | None = None
        self._secondary_field_source: tuple[float, float] | None = None
        self._secondary_field_channel: FieldChannel | None = None
        self._passive_particles: list[PassiveParticle] = []
        self._passive_bonds: frozenset[PhysicalBond] = frozenset()
        self._last_unbonded_repulsion: dict[str, np.ndarray] = {}
        self._interval_unbonded_sum: dict[str, np.ndarray] = {}
        if field_sensing or field_source is not None:
            self.set_field_source(field_source)
        if secondary_field_sensing or secondary_field_source is not None:
            self.set_secondary_field_source(secondary_field_source)
        self._expected_io_shape = (
            18
            + (3 if field_sensing else 0)
            + (4 if bond_signaling else 0)
            + (3 if secondary_field_sensing else 0)
            + (3 if tactile_sensing else 0),
            12,
        )
        self._adhesion_bonds: frozenset[PhysicalBond] = frozenset()
        self._max_bond_degree = (
            _MAX_NEIGHBOR_INPUT_SLOTS
            if adhesion_config is None
            else adhesion_config.max_bond_degree
        )
        self._applied_bend_commands: dict[str, float] = {}
        self._cached_stiff_map: dict[str, float] | None = None
        self._cached_strain_map: dict[str, float] | None = None
        self._cached_bend_k_map: dict[str, float] | None = None
        self._cached_bend_ang_map: dict[str, float] | None = None
        super().__init__(
            genome,
            seed=seed,
            physics_dt=physics_dt,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
            physics_substeps_override=physics_substeps_override,
        )

    def _physics_particles(self) -> Sequence[Particle]:
        if not self._passive_particles:
            return self.cells
        return [*self.cells, *self._passive_particles]

    def set_passive_objects(
        self,
        particles: Sequence[PassiveParticle],
        bonds: Sequence[PhysicalBond] = (),
    ) -> None:
        """Atomically replace passive non-living particles and their internal bonds."""
        if isinstance(particles, (str, bytes)) or not isinstance(particles, Sequence):
            raise ValueError("particles must be a sequence of PassiveParticle")
        if isinstance(bonds, (str, bytes)) or not isinstance(bonds, Sequence):
            raise ValueError("bonds must be a sequence of PhysicalBond")
        copied: list[PassiveParticle] = []
        passive_ids: set[str] = set()
        cell_ids = {c.id for c in self.cells}
        for p in particles:
            if not isinstance(p, PassiveParticle):
                raise ValueError("particles must contain only PassiveParticle values")
            if p.id in passive_ids:
                raise ValueError(f"duplicate passive particle id: {p.id}")
            if p.id in cell_ids:
                raise ValueError(
                    f"passive particle id collides with living cell id: {p.id}"
                )
            passive_ids.add(p.id)
            copied.append(
                replace(
                    p,
                    position=np.array(p.position, dtype=float, copy=True),
                    velocity=np.array(p.velocity, dtype=float, copy=True),
                )
            )
        if len(self.cells) + len(copied) > self.physics_solver.config.max_cells:
            raise ValueError(
                f"total particles ({len(self.cells) + len(copied)}) exceeds "
                f"physics_solver.config.max_cells ({self.physics_solver.config.max_cells})"
            )
        passive_bonds_list: list[PhysicalBond] = []
        seen_bonds: set[PhysicalBond] = set()
        for b in bonds:
            if not isinstance(b, PhysicalBond):
                raise ValueError("bonds must contain only PhysicalBond values")
            if b in seen_bonds:
                raise ValueError(f"duplicate passive bond: {b}")
            if b.first not in passive_ids or b.second not in passive_ids:
                raise ValueError(
                    f"passive bond must connect two passive particles: {b}"
                )
            seen_bonds.add(b)
            passive_bonds_list.append(b)

        cell_bonds = tuple(
            b for b in self.physics_solver.bonds if b not in self._passive_bonds
        )
        new_solver = self._build_physics_solver(
            (*cell_bonds, *passive_bonds_list),
            hinges=self.physics_solver.hinges,
        )
        # Validate full particle/bond state atomically before mutating world attributes.
        new_solver.inspect([*self.cells, *copied])
        self._passive_particles = copied
        self._passive_bonds = frozenset(passive_bonds_list)
        self.physics_solver = new_solver
        self._last_unbonded_repulsion = {}
        self._interval_unbonded_sum = {}

    def physics_property_maps(
        self,
    ) -> tuple[dict[str, float] | None, dict[str, float] | None]:
        stiff_map, strain_map = super().physics_property_maps()
        if not self._passive_particles:
            return stiff_map, strain_map
        out_stiff = {} if stiff_map is None else dict(stiff_map)
        out_strain = {} if strain_map is None else dict(strain_map)
        for p in self._passive_particles:
            out_stiff[p.id] = p.stiffness
            out_strain[p.id] = p.max_strain
        return out_stiff, out_strain

    def set_field_source(self, position: Sequence[float] | None) -> None:
        if not self.field_sensing:
            raise ValueError("cannot set field source when field_sensing is False")
        coords = _validate_2d_field_source(position, "field_source")
        if coords is None:
            self._field_source = None
            self._field_channel = None
            return
        channel = FieldChannel(
            name="beacon", dim_space=2, sigma=self.field_sigma, decay=1.0
        )
        channel.deposit(np.array(coords, dtype=float), 1.0)
        self._field_source = coords
        self._field_channel = channel

    def set_secondary_field_source(self, position: Sequence[float] | None) -> None:
        if not self.secondary_field_sensing:
            raise ValueError(
                "cannot set secondary field source when secondary_field_sensing is False"
            )
        coords = _validate_2d_field_source(position, "secondary_field_source")
        if coords is None:
            self._secondary_field_source = None
            self._secondary_field_channel = None
            return
        channel = FieldChannel(
            name="secondary_beacon",
            dim_space=2,
            sigma=self.secondary_field_sigma,
            decay=1.0,
        )
        channel.deposit(np.array(coords, dtype=float), 1.0)
        self._secondary_field_source = coords
        self._secondary_field_channel = channel

    @staticmethod
    def _project_body_local(
        cell: Cell,
        ordered_neighbors: Sequence[Cell],
        vx: float,
        vy: float,
    ) -> tuple[float, float]:
        if not ordered_neighbors:
            return 0.0, 0.0
        other0 = ordered_neighbors[0]
        dx = float(other0.position[0] - cell.position[0])
        dy = float(other0.position[1] - cell.position[1])
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            return 0.0, 0.0
        ex = dx / length
        ey = dy / length
        return vx * ex + vy * ey, -vx * ey + vy * ex

    def _sample_field_vector(
        self,
        cell: Cell,
        ordered_neighbors: Sequence[Cell],
        channel: FieldChannel | None,
        sigma: float,
        *,
        zero_inputs: bool,
        invert_gradient: bool,
    ) -> np.ndarray:
        if zero_inputs or channel is None:
            return np.zeros(3, dtype=float)
        pos = cell.position
        val, raw_gx, raw_gy = channel.sample_2d_scalars(float(pos[0]), float(pos[1]))
        gx = sigma * raw_gx
        gy = sigma * raw_gy
        if invert_gradient:
            gx, gy = -gx, -gy
        if self.field_frame == "body_local":
            gx, gy = self._project_body_local(cell, ordered_neighbors, gx, gy)
        return np.array([val, gx, gy], dtype=float)

    def _sample_tactile_vector(
        self,
        cell: Cell,
        ordered_neighbors: Sequence[Cell],
    ) -> np.ndarray:
        if self.zero_tactile_inputs:
            return np.zeros(3, dtype=float)
        vec = self._last_unbonded_repulsion.get(cell.id)
        if vec is None:
            return np.zeros(3, dtype=float)
        fx = float(vec[0])
        fy = float(vec[1])
        mag = math.hypot(fx, fy)
        if self.tactile_frame == "body_local":
            f0, f1 = self._project_body_local(cell, ordered_neighbors, fx, fy)
        else:
            f0, f1 = fx, fy
        if self.invert_tactile_force:
            f0, f1 = -f0, -f1
        scale = self.tactile_force_scale
        return np.array(
            [math.tanh(mag / scale), math.tanh(f0 / scale), math.tanh(f1 / scale)],
            dtype=float,
        )

    def inputs_for(self, cell_id: str) -> np.ndarray:
        if (
            not self.field_sensing
            and not self.bond_signaling
            and not self.tactile_sensing
        ):
            return super().inputs_for(cell_id)
        base, ordered_neighbors = self._base_inputs_and_neighbors(cell_id)
        parts: list[np.ndarray] = [base]
        cell = (
            self._neighbor_cache[3][cell_id]
            if (
                self._neighbor_cache is not None
                and cell_id in self._neighbor_cache[3]
            )
            else next(c for c in self.cells if c.id == cell_id)
        ) if (
            self.field_sensing
            or self.secondary_field_sensing
            or self.tactile_sensing
        ) else None
        if self.field_sensing:
            assert cell is not None
            parts.append(
                self._sample_field_vector(
                    cell,
                    ordered_neighbors,
                    self._field_channel,
                    self.field_sigma,
                    zero_inputs=self.zero_field_inputs,
                    invert_gradient=self.invert_field_gradient,
                )
            )
        if self.bond_signaling:
            signals = np.zeros(_MAX_NEIGHBOR_INPUT_SLOTS, dtype=float)
            if not self.zero_bond_signals:
                for slot, other in enumerate(ordered_neighbors):
                    # Synchronous two-phase World.step commits next_state after all cells sense.
                    signals[slot] = math.tanh(float(other.state[2]))
            parts.append(signals)
        if self.secondary_field_sensing:
            assert cell is not None
            parts.append(
                self._sample_field_vector(
                    cell,
                    ordered_neighbors,
                    self._secondary_field_channel,
                    self.secondary_field_sigma,
                    zero_inputs=self.zero_secondary_field_inputs,
                    invert_gradient=self.invert_secondary_field_gradient,
                )
            )
        if self.tactile_sensing:
            assert cell is not None
            parts.append(self._sample_tactile_vector(cell, ordered_neighbors))
        return np.concatenate(parts)

    def _is_adhesion_bond(self, bond: PhysicalBond) -> bool:
        return bond in self._adhesion_bonds

    def _build_agent(
        self,
        genome: CPPNGenome,
        birth_profile: int | None,
        profile_one_contraction_slot: int,
    ) -> Agent:
        profiles = {
            pid: BendingOrganismInterpreter(
                None
                if self.slot_genome is None
                else self.slot_genome.to_slot_defs(pid)
            )
            for pid in BENDING_TISSUE_PRESETS
        }
        return Agent(
            genome,
            ProfiledInterpreter(profiles, default_profile=0),
            id="agent-000000",
        )

    def preset_for(self, cell) -> BendingTissuePreset:
        if self.homogeneous_mode:
            return BENDING_HOMOGENEOUS_PRESET
        return BENDING_TISSUE_PRESETS[int(cell.profile)]

    def _solver_for_birth(self, parent, child) -> InertialPhysicsSolver:
        added_adhesion = (
            ()
            if self.adhesion_config is None
            else adhesion_bonds_for_new_birth(
                self.physics_solver.bonds,
                self.cells,
                parent.id,
                child,
                self.adhesion_config,
            )
        )
        new_bonds = (
            *self.physics_solver.bonds,
            PhysicalBond(parent.id, child.id),
            *added_adhesion,
        )
        if self.axial_only:
            return self._build_physics_solver(new_bonds, hinges=())
        cell_map = {c.id: c for c in self.cells}
        cell_map[child.id] = child
        if self.adhesion_config is None:
            lineage_for_hinges = self.physics_solver.bonds
        else:
            lineage_for_hinges = lineage_bonds_for_hinges(
                self.physics_solver.bonds,
                self._adhesion_bonds,
                added_adhesion,
                child.id,
            )
        added_hinges = hinges_for_new_birth(
            lineage_for_hinges, cell_map, parent.id, child
        )
        return self._build_physics_solver(
            new_bonds,
            hinges=(*self.physics_solver.hinges, *added_hinges),
        )

    def _commit_birth_topology(self, parent, child) -> dict[str, object]:
        if self.adhesion_config is None:
            return {}
        lineage_bond = PhysicalBond(parent.id, child.id)
        new_adhesion = [
            b
            for b in self.physics_solver.bonds
            if child.id in (b.first, b.second) and b != lineage_bond
        ]
        if new_adhesion:
            self._adhesion_bonds = self._adhesion_bonds | frozenset(new_adhesion)
        targets = sorted(
            b.first if b.second == child.id else b.second for b in new_adhesion
        )
        return {"adhesion_bond_targets": targets}

    def _bend_commands(self) -> dict[str, float]:
        if self.drive_off or self.axial_only or not self.physics_solver.hinges:
            return {c.id: 0.0 for c in self.cells}
        return {
            c.id: (
                0.0
                if not self.preset_for(c).can_contract
                else float(c.output_slots["bend"])
            )
            for c in self.cells
        }

    def _prepare_bend_interval(self) -> None:
        if not self._commands_ready:
            self._applied_bend_commands = self._bend_commands()
            self._cached_stiff_map, self._cached_strain_map = (
                self.physics_property_maps()
            )
            if self.physics_solver.hinges:
                self._cached_bend_k_map = {
                    c.id: self.preset_for(c).bend_stiffness for c in self.cells
                }
                self._cached_bend_ang_map = {
                    c.id: self.preset_for(c).max_bend_angle for c in self.cells
                }
            else:
                self._cached_bend_k_map = None
                self._cached_bend_ang_map = None

    def _prepare_physics_interval(self) -> None:
        if not self._commands_ready:
            self._interval_unbonded_sum = {}
        super()._prepare_physics_interval()

    def _physics_step_kwargs(self) -> dict[str, object]:
        has_hinges = bool(self.physics_solver.hinges)
        kwargs: dict[str, object] = {
            "external_forces": self._external_forces or None,
            "cell_stiffness": self._cached_stiff_map,
            "cell_max_strain": self._cached_strain_map,
            "bend_commands": self._applied_bend_commands if has_hinges else None,
            "cell_bend_stiffness": self._cached_bend_k_map if has_hinges else None,
            "cell_max_bend_angle": self._cached_bend_ang_map if has_hinges else None,
        }
        if self.tactile_sensing:
            kwargs["unbonded_force_sum"] = self._interval_unbonded_sum
        return kwargs

    def _commit_interval_tactile(self) -> None:
        if self.tactile_sensing:
            inv_sub = float(self.physics_substeps)
            self._last_unbonded_repulsion = {
                cid: (vec / inv_sub).copy()
                for cid, vec in self._interval_unbonded_sum.items()
            }
        else:
            self._last_unbonded_repulsion = {}

    def _step_physics(self):
        self._prepare_bend_interval()
        super()._step_physics()

    def _step_solver(self):
        solver = self.physics_solver
        b_nb = int(getattr(solver, "_numba_substeps_executed", 0))
        b_py = int(getattr(solver, "_python_substeps_executed", 0))
        try:
            return solver.step(
                self._physics_particles(),
                self._applied_commands,
                **self._physics_step_kwargs(),
            )
        finally:
            self._sync_physics_backend_counters(solver, b_nb, b_py)

    def _step_physics_interval(self) -> None:
        if not self._can_batch_physics():
            for _ in range(self.physics_substeps):
                self._step_physics()
            self._commit_interval_tactile()
            return
        self._fast_physics_intervals += 1
        _minimal_organism_mod._TOTAL_FAST_PHYSICS_INTERVALS += 1
        # Preserve HEAD substep-0 order: bend preparation runs before deadline check.
        self._prepare_bend_interval()
        self._phase = "physics"
        self._check_deadline()
        self._prepare_physics_interval()
        solver = self.physics_solver
        b_nb = int(getattr(solver, "_numba_substeps_executed", 0))
        b_py = int(getattr(solver, "_python_substeps_executed", 0))
        try:
            solver.step_many(
                self._physics_particles(),
                self._applied_commands,
                substeps=self.physics_substeps,
                on_substep_check=self._check_deadline,
                on_substep_done=self._record_physics_substep,
                **self._physics_step_kwargs(),
            )
        finally:
            self._sync_physics_backend_counters(solver, b_nb, b_py)
        self._commit_interval_tactile()

    def snapshot(self) -> dict:
        snap = super().snapshot()
        if self._passive_bonds:
            snap["bonds"] = [
                [b.first, b.second]
                for b in sorted(
                    self.physics_solver.bonds, key=lambda b: (b.first, b.second)
                )
                if b not in self._passive_bonds
            ]
        by_id = {c.id: c for c in self.cells}
        for cell_rec in snap["cells"]:
            cid = str(cell_rec["id"])
            c_obj = by_id[cid]
            cell_rec["requested_bend"] = float(c_obj.output_slots.get("bend", 0.0))
            cell_rec["applied_bend"] = float(self._applied_bend_commands.get(cid, 0.0))
            if self.tactile_sensing:
                f_vec = self._last_unbonded_repulsion.get(cid)
                cell_rec["unbonded_repulsion_force"] = (
                    [0.0, 0.0] if f_vec is None else f_vec.tolist()
                )
        snap["hinges"] = [
            [h.first, h.pivot, h.second, float(h.rest_angle)]
            for h in self.physics_solver.hinges
        ]
        if self.slot_genome is not None:
            snap["interpreter_slots"] = self.slot_genome.to_dict()
        if self.adhesion_config is not None:
            snap["adhesion_bonds"] = [
                [b.first, b.second]
                for b in sorted(
                    self.physics_solver.bonds, key=lambda b: (b.first, b.second)
                )
                if b in self._adhesion_bonds
            ]
            snap["adhesion_config"] = (
                dict(self._adhesion_config_dict)
                if (
                    self.adhesion_config is self._adhesion_config_key
                    and self._adhesion_config_dict is not None
                )
                else asdict(self.adhesion_config)
            )
        if self.field_sensing or self.bond_signaling:
            snap["field_sensing"] = self.field_sensing
            snap["field_sigma"] = self.field_sigma
            snap["field_source"] = (
                None if self._field_source is None else list(self._field_source)
            )
            snap["zero_field_inputs"] = self.zero_field_inputs
            snap["invert_field_gradient"] = self.invert_field_gradient
            if self.field_frame != "world":
                snap["field_frame"] = self.field_frame
            snap["bond_signaling"] = self.bond_signaling
            snap["zero_bond_signals"] = self.zero_bond_signals
            if self.secondary_field_sensing:
                snap["secondary_field_sensing"] = self.secondary_field_sensing
                snap["secondary_field_sigma"] = self.secondary_field_sigma
                snap["secondary_field_source"] = (
                    None
                    if self._secondary_field_source is None
                    else list(self._secondary_field_source)
                )
                snap["zero_secondary_field_inputs"] = self.zero_secondary_field_inputs
                snap["invert_secondary_field_gradient"] = (
                    self.invert_secondary_field_gradient
                )
        if self.tactile_sensing:
            snap["tactile_sensing"] = True
            snap["tactile_force_scale"] = self.tactile_force_scale
            snap["tactile_frame"] = self.tactile_frame
            snap["zero_tactile_inputs"] = self.zero_tactile_inputs
            snap["invert_tactile_force"] = self.invert_tactile_force
        if self._passive_particles:
            snap["passive_particles"] = [
                {
                    "id": p.id,
                    "position": p.position.tolist(),
                    "velocity": p.velocity.tolist(),
                    "radius": float(p.radius),
                    "mass": float(p.mass),
                    "stiffness": float(p.stiffness),
                    "max_strain": float(p.max_strain),
                }
                for p in sorted(self._passive_particles, key=lambda p: p.id)
            ]
            snap["passive_bonds"] = [
                [b.first, b.second]
                for b in sorted(self._passive_bonds, key=lambda b: (b.first, b.second))
            ]
        return snap


BendingOrganismWorld._batchable_step_physics = BendingOrganismWorld._step_physics
BendingOrganismWorld._batchable_step_solver = BendingOrganismWorld._step_solver
