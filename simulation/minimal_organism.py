"""Shared CPPN development and physical actuation for the minimal organism."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from simulation.agent import Agent
from simulation.cell import Cell
from simulation.cppn import CPPNGenome
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    Particle,
    PhysicalBond,
    PhysicsFailure,
    validate_external_forces,
)
from simulation.policies import ConstantMaintenance
from simulation.world import World

_MAX_NEIGHBOR_INPUT_SLOTS = 4
_TOTAL_FAST_PHYSICS_INTERVALS: int = 0


class MinimalOrganismInterpreter(SlotBasedInterpreter):
    def __init__(self, *, allow_profile_one: bool = False) -> None:
        super().__init__({"state": slice(0, 4), "bud": slice(4, 7), "contraction": 7})
        self._allowed_profiles = (0, 1) if allow_profile_one else (0,)

    def interpret(self, output, profile=0) -> dict:
        if profile not in self._allowed_profiles:
            raise ValueError(f"unsupported minimal-organism profile: {profile}")
        if isinstance(output, dict):
            raise ValueError("expected an 8-element Raw Vector, not keyed outputs")
        vector = np.asarray(output, dtype=float)
        if vector.shape != (8,) or not np.isfinite(vector).all():
            raise ValueError("expected a finite 8-element Raw Vector")
        slots = super().interpret(vector, profile)
        slots["contraction"] = float(np.clip(slots["contraction"], -1, 1))
        return slots


class _BodyAgent(Agent):
    def __init__(
        self,
        genome: CPPNGenome,
        birth_profile: int | None,
        profile_one_contraction_slot: int,
    ) -> None:
        if birth_profile is not None and (
            not isinstance(birth_profile, Integral)
            or isinstance(birth_profile, bool)
            or birth_profile not in (0, 1)
        ):
            raise ValueError("birth_profile must be 0 or 1")
        self._birth_profile = 0 if birth_profile is None else int(birth_profile)
        mapping = MinimalOrganismInterpreter(
            allow_profile_one=birth_profile is not None
        )
        profiles = {0: mapping} if birth_profile is None else {0: mapping, 1: mapping}
        if (
            not isinstance(profile_one_contraction_slot, Integral)
            or isinstance(profile_one_contraction_slot, bool)
            or profile_one_contraction_slot not in (0, 7)
        ):
            raise ValueError("profile_one_contraction_slot must be 0 or 7")
        if profile_one_contraction_slot == 0:
            if birth_profile is None:
                raise ValueError(
                    "remapping Profile 1 requires an explicit birth_profile"
                )
            alternate = MinimalOrganismInterpreter(allow_profile_one=True)
            alternate.slot_defs["contraction"] = 0
            profiles[1] = alternate
        super().__init__(
            genome, ProfiledInterpreter(profiles, default_profile=0), id="agent-000000"
        )

    @property
    def birth_profile(self) -> int:
        return self._birth_profile


class _BodyCell(Cell):
    def __init__(
        self,
        world: MinimalOrganismWorld,
        birth_order: int,
        position,
        development_position,
        energy: float,
        velocity,
        *,
        profile: int | None = None,
    ) -> None:
        self._world = world
        self._birth_order = birth_order
        self._development_position = tuple(float(x) for x in development_position)
        resolved_profile = (
            (0 if birth_order == 0 else world.agent.birth_profile)
            if profile is None
            else int(profile)
        )
        super().__init__(
            position,
            world.agent.genome,
            id=f"cell-{birth_order:06d}",
            agent_id=world.agent.id,
            interpreter=world.agent.interpreter,
            profile=resolved_profile,
            state_size=4,
            max_neighbors=0,
            include_num_neighbors=False,
            energy_init=energy,
            energy_max=63,
            radius=0.5,
            mass=1,
            velocity=velocity,
        )

    @property
    def birth_order(self) -> int:
        return self._birth_order

    @property
    def development_position(self) -> tuple[float, ...]:
        return self._development_position

    @property
    def profile(self) -> int:
        return self._fixed_profile

    @profile.setter
    def profile(self, value) -> None:
        if hasattr(self, "_fixed_profile"):
            raise AttributeError("Profile is fixed at Cell birth")
        if value not in self._world.agent.interpreter.profiles:
            raise ValueError(f"unsupported minimal-organism profile: {value}")
        self._fixed_profile = value

    def sense(self, neighbors):
        return self._world.inputs_for(self.id)

    def act(self, inputs):
        raw = self.genome.activate(inputs, rng=self.rng)
        slots = self.interpreter.interpret(raw, profile=self.profile)
        if self._world.block_profile_one_state0 and self.profile == 1:
            # The State slice aliases raw; do not change the generated vector.
            slots["state"] = slots["state"].copy()
            slots["state"][0] = 0.0
        self.raw_output = raw.copy()
        self.output_slots = slots
        self.next_state = slots["state"].copy()


@dataclass(frozen=True)
class _BirthReservation:
    parent_id: str
    offset: tuple[float, float]
    energy_before: float
    reserved_cost: float = 1.0
    child_profile: int | None = None


class _ReservedBudding:
    def apply(self, world, parent, value, spawn_fn) -> None:
        # Birth is finalized after physics, not through the legacy spawn buffer.
        world.reserve_birth(parent, value)


class MinimalOrganismWorld(World):
    """One Agent, fixed Profile, direct CPPN evaluation and interval-end births.

    Existing World policies and Cell sensing remain unchanged. This specialized
    path uses the same World control/physics scheduling, without fields or messages.
    """

    _expected_io_shape: tuple[int, int] = (18, 8)

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        birth_profile: int | None = None,
        profile_one_contraction_slot: int = 7,
        block_profile_one_state0: bool = False,
        max_cells: int = 64,
        physics_config: InertialPhysicsConfig | None = None,
    ):
        exp_in, exp_out = self._expected_io_shape
        if not isinstance(genome, CPPNGenome) or (
            genome.input_size,
            genome.output_size,
        ) != (exp_in, exp_out):
            raise ValueError(
                f"the minimal organism requires a CPPN with {exp_in} inputs and {exp_out} outputs"
            )
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(drive_off, bool):
            raise ValueError("drive_off must be a boolean")
        if not isinstance(block_profile_one_state0, bool):
            raise ValueError("block_profile_one_state0 must be a boolean")
        self.block_profile_one_state0 = block_profile_one_state0
        if (
            not isinstance(physics_dt, Real)
            or isinstance(physics_dt, bool)
            or physics_dt not in (0.01, 0.005)
        ):
            raise ValueError("physics_dt must be 0.01 or 0.005")
        if (
            not isinstance(max_cells, Integral)
            or isinstance(max_cells, bool)
            or not 2 <= int(max_cells) <= 64
        ):
            raise ValueError("max_cells must be an integer in [2, 64]")
        self.max_cells = int(max_cells)
        if physics_config is None:
            resolved_physics = replace(
                InertialPhysicsConfig(), dt=float(physics_dt), max_cells=self.max_cells
            )
        else:
            if not isinstance(physics_config, InertialPhysicsConfig):
                raise ValueError("physics_config must be an InertialPhysicsConfig")
            if physics_config.dt != float(physics_dt):
                raise ValueError("physics_config.dt must equal physics_dt")
            if physics_config.max_cells < self.max_cells:
                raise ValueError(
                    "physics_config.max_cells must be at least world max_cells"
                )
            resolved_physics = physics_config
        self.agent = self._build_agent(
            genome, birth_profile, profile_one_contraction_slot
        )
        self._record_birth_profile = birth_profile is not None
        self.events: list[dict] = []
        self.pending_births: list[_BirthReservation] = []
        self.physics_steps = 0
        self._fast_physics_intervals = 0
        self._numba_physics_substeps = 0
        self._python_physics_substeps = 0
        self._neighbor_cache: (
            tuple[
                tuple[PhysicalBond, ...],
                tuple[Cell, ...],
                frozenset[PhysicalBond] | None,
                dict[str, Cell],
                dict[str, tuple[Cell, ...]],
                dict[str, str],
            ]
            | None
        ) = None
        self.failed = False
        self.failure: dict | None = None
        self._next_birth_order = 1
        self._phase = "initialization"
        self.drive_off = drive_off
        self._applied_commands: dict[str, float] = {}
        self._commands_ready = False
        self._external_forces: dict[str, np.ndarray] = {}
        self._deadline: float | None = None
        self._interval_diagnostics = {
            "max_speed": 0.0,
            "max_overlap": 0.0,
            "max_bond_length": 0.0,
        }
        self._candidate_ids: tuple[str, ...] | None = None
        self._resolved_physics_config = resolved_physics
        first = self._new_cell(0, (0, 0), (0, 0), 63, (0, 0))
        self.agent.cells.append(first)
        super().__init__(
            [first],
            agents=[self.agent],
            seed=int(seed),
            energy_policy=ConstantMaintenance(0),
            reproduction_policy=_ReservedBudding(),
            use_neighbors=False,
            use_fields=False,
            physics_solver=self._build_physics_solver(),
            physics_substeps=10 if physics_dt == 0.01 else 20,
        )
        self.last_completed_snapshot = self.snapshot()

    def _build_physics_solver(
        self,
        bonds: Sequence[PhysicalBond] = (),
        *,
        hinges: Sequence = (),
    ) -> InertialPhysicsSolver:
        existing = getattr(self, "physics_solver", None)
        max_deg = (
            existing.max_bond_degree
            if existing is not None
            else int(getattr(self, "_max_bond_degree", _MAX_NEIGHBOR_INPUT_SLOTS))
        )
        config = (
            existing.config
            if existing is not None
            else self._resolved_physics_config
        )
        return InertialPhysicsSolver(
            bonds, config=config, hinges=hinges, max_bond_degree=max_deg
        )

    def _physics_particles(self) -> Sequence[Particle]:
        return self.cells

    def _is_adhesion_bond(self, bond: PhysicalBond) -> bool:
        return False

    def _build_agent(
        self,
        genome: CPPNGenome,
        birth_profile: int | None,
        profile_one_contraction_slot: int,
    ) -> Agent:
        return _BodyAgent(genome, birth_profile, profile_one_contraction_slot)

    def _new_cell(
        self,
        birth_order,
        position,
        development_position,
        energy,
        velocity,
        *,
        profile: int | None = None,
    ):
        return _BodyCell(
            self,
            birth_order,
            position,
            development_position,
            energy,
            velocity,
            profile=profile,
        )

    def _pre_birth_rejection(self, parent: _BodyCell) -> str | None:
        return None

    def _child_profile_for_birth(self, parent: _BodyCell) -> int | None:
        return None

    def _expected_profile(self, cell: _BodyCell) -> int:
        return 0 if cell.birth_order == 0 else self.agent.birth_profile

    def _base_inputs_and_neighbors(
        self, cell_id: str
    ) -> tuple[np.ndarray, list[_BodyCell]]:
        solver_bonds = self.physics_solver.bonds
        raw_adh = getattr(self, "_adhesion_bonds", None)
        cache = getattr(self, "_neighbor_cache", None)
        cells_by_id: dict[str, Cell] | None = None
        neighbor_map: dict[str, tuple[Cell, ...]] | None = None
        missing_map: dict[str, str] | None = None

        if cache is not None:
            (
                cached_bonds,
                cached_cells,
                cached_adh,
                c_by_id,
                c_nmap,
                c_mmap,
            ) = cache
            bonds_match = (
                solver_bonds is cached_bonds
                if type(solver_bonds) is tuple
                else tuple(solver_bonds) == cached_bonds
            )
            if (
                bonds_match
                and len(self.cells) == len(cached_cells)
                and all(a is b for a, b in zip(self.cells, cached_cells))
                and (
                    raw_adh is cached_adh
                    if (raw_adh is None or type(raw_adh) is frozenset)
                    else raw_adh == cached_adh
                )
            ):
                cells_by_id = c_by_id
                neighbor_map = c_nmap
                missing_map = c_mmap

        if cells_by_id is None or neighbor_map is None or missing_map is None:
            bonds_tuple = (
                solver_bonds if type(solver_bonds) is tuple else tuple(solver_bonds)
            )
            cells_tuple = tuple(self.cells)
            adh_snap = (
                raw_adh
                if (raw_adh is None or type(raw_adh) is frozenset)
                else frozenset(raw_adh)
            )
            cells_by_id = {c.id: c for c in cells_tuple}
            raw_neighbors: dict[str, list[tuple[tuple[int, bool, int], Cell]]] = {
                c.id: [] for c in cells_tuple
            }
            missing_map = {}
            for bond in bonds_tuple:
                c1 = cells_by_id.get(bond.first)
                c2 = cells_by_id.get(bond.second)
                if c1 is None and c2 is None:
                    continue
                if c1 is None:
                    missing_map.setdefault(bond.second, bond.first)
                    continue
                if c2 is None:
                    missing_map.setdefault(bond.first, bond.second)
                    continue
                is_adh = self._is_adhesion_bond(bond)
                bo1 = c1.birth_order
                bo2 = c2.birth_order
                max_bo = bo1 if bo1 >= bo2 else bo2
                raw_neighbors[bond.first].append(((max_bo, is_adh, bo2), c2))
                raw_neighbors[bond.second].append(((max_bo, is_adh, bo1), c1))
            neighbor_map = {}
            for cid, pairs in raw_neighbors.items():
                pairs.sort(key=lambda pair: pair[0])
                neighbor_map[cid] = tuple(other for _, other in pairs)
            self._neighbor_cache = (
                bonds_tuple,
                cells_tuple,
                adh_snap,
                cells_by_id,
                neighbor_map,
                missing_map,
            )

        cell = cells_by_id[cell_id]
        if cell_id in missing_map:
            raise KeyError(missing_map[cell_id])
        ordered_tuple = neighbor_map[cell_id]
        if len(ordered_tuple) > _MAX_NEIGHBOR_INPUT_SLOTS:
            raise ValueError("physical input slots exceed four")

        base = np.zeros(18, dtype=float)
        dev_pos = cell.development_position
        base[0] = dev_pos[0]
        base[1] = dev_pos[1]
        st = cell.state
        base[2] = st[0]
        base[3] = st[1]
        base[4] = st[2]
        base[5] = st[3]
        cpos = cell.position
        cx = float(cpos[0])
        cy = float(cpos[1])
        for slot, other in enumerate(ordered_tuple):
            opos = other.position
            idx = 6 + 2 * slot
            base[idx] = float(opos[0]) - cx
            base[idx + 1] = float(opos[1]) - cy
            base[14 + slot] = 1.0
        return base, list(ordered_tuple)

    def inputs_for(self, cell_id: str) -> np.ndarray:
        base, _ = self._base_inputs_and_neighbors(cell_id)
        return base

    def _birth_event(self, status: str, parent: Cell, *, at_end=False, **details):
        self.events.append(
            {
                "event": "birth",
                "status": status,
                "parent_id": parent.id,
                "control_interval": self.time,
                "time": (self.time + int(at_end)) * 0.1,
                **details,
            }
        )

    def reserve_birth(self, parent: _BodyCell, value) -> None:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("bud requires finite gate and two direction elements")
        if vector[0] <= 0.5:
            return
        degree = sum(
            parent.id in (b.first, b.second) for b in self.physics_solver.bonds
        )
        reason = self._pre_birth_rejection(parent)
        if reason is None:
            if degree >= self.physics_solver.max_bond_degree:
                reason = "degree_limit"
            elif parent.energy < 1:
                reason = "energy_limit"
            elif len(self.cells) + len(self.pending_births) >= self.max_cells:
                reason = "cell_limit"
            elif (
                len(self._physics_particles()) + len(self.pending_births)
                >= self.physics_solver.config.max_cells
            ):
                reason = "cell_limit"
        scale = float(np.max(np.abs(vector[1:])))
        if reason is None and scale == 0:
            reason = "zero_direction"
        if reason is not None:
            self._birth_event("rejected", parent, reason=reason, spent_cost=0)
            return
        direction = vector[1:] / scale
        direction /= np.hypot(*direction)
        reservation = _BirthReservation(
            parent.id,
            (float(direction[0]), float(direction[1])),
            float(parent.energy),
            child_profile=self._child_profile_for_birth(parent),
        )
        self.pending_births.append(reservation)
        self._birth_event(
            "reserved",
            parent,
            offset=list(reservation.offset),
            reserved_cost=1,
            energy_before=reservation.energy_before,
        )

    def _solver_for_birth(self, parent, child) -> InertialPhysicsSolver:
        return self._build_physics_solver(
            (*self.physics_solver.bonds, PhysicalBond(parent.id, child.id))
        )

    def _commit_birth_topology(
        self, parent: _BodyCell, child: _BodyCell
    ) -> dict[str, object]:
        return {}

    def _finish_birth(self, reservation: _BirthReservation) -> None:
        parent = next(c for c in self.cells if c.id == reservation.parent_id)
        # Re-check parent degree in case an earlier same-interval birth formed an adhesion bond to parent.
        degree = sum(
            parent.id in (b.first, b.second) for b in self.physics_solver.bonds
        )
        if degree >= self.physics_solver.max_bond_degree:
            self._birth_event(
                "rejected",
                parent,
                at_end=True,
                reason="degree_limit",
                offset=list(reservation.offset),
                reserved_cost=1,
                spent_cost=0,
            )
            return
        offset = np.asarray(reservation.offset)
        position = parent.position + offset
        for other in self._physics_particles():
            if other is parent:
                continue
            radii = parent.radius + other.radius
            overlap = (radii - float(np.linalg.norm(position - other.position))) / radii
            if overlap > 0.05 + 1e-9:
                self._birth_event(
                    "rejected",
                    parent,
                    at_end=True,
                    reason="birth_overlap",
                    other_id=other.id,
                    overlap=overlap,
                    offset=list(reservation.offset),
                    reserved_cost=1,
                    spent_cost=0,
                )
                return
        energy = (float(parent.energy) - 1) / 2
        development_position = np.asarray(parent.development_position) + offset
        child = self._new_cell(
            self._next_birth_order,
            position,
            development_position,
            energy,
            parent.velocity,
            profile=reservation.child_profile,
        )
        solver = self._solver_for_birth(parent, child)
        candidates = [*self._physics_particles(), child]
        self._candidate_ids = tuple(sorted(p.id for p in candidates))
        solver.inspect(candidates)
        self._candidate_ids = None
        parent.energy = energy
        self.agent.cells.append(child)
        self.add_cell(child)
        self.physics_solver = solver
        self._next_birth_order += 1
        topology_details = self._commit_birth_topology(parent, child)
        self._birth_event(
            "born",
            parent,
            at_end=True,
            child_id=child.id,
            offset=list(reservation.offset),
            position=child.position.tolist(),
            velocity=child.velocity.tolist(),
            development_position=list(child.development_position),
            energy_before=reservation.energy_before,
            spent_cost=1,
            parent_energy=energy,
            child_energy=energy,
            **({"child_profile": child.profile} if self._record_birth_profile else {}),
            **topology_details,
        )

    def _validate_body(self) -> None:
        if self.pending_births:
            raise ValueError("pending births remained from an earlier interval")
        if len(self.cells) != len(self.agent.cells) or {id(c) for c in self.cells} != {
            id(c) for c in self.agent.cells
        }:
            raise ValueError("Agent and World cell membership differ")
        orders = [c.birth_order for c in self.cells]
        if len(set(orders)) != len(orders):
            raise ValueError("duplicate birth order")
        for cell in self.cells:
            if (
                cell.genome is not self.agent.genome
                or cell.interpreter is not self.agent.interpreter
                or cell.agent_id != self.agent.id
                or cell.profile != self._expected_profile(cell)
                or cell.state.shape != (4,)
                or not np.isfinite(cell.state).all()
                or not np.isfinite(cell.energy)
                or not 0 <= cell.energy <= 63
                or cell.mass != 1
                or cell.radius != 0.5
            ):
                raise ValueError(f"invalid minimal-organism cell: {cell.id}")
        self.physics_solver.inspect(self._physics_particles())

    def _control_commands(self) -> dict[str, float]:
        return {
            c.id: 0.0 if self.drive_off else float(c.output_slots["contraction"])
            for c in self.cells
        }

    def _prepare_physics_interval(self) -> None:
        if not self._commands_ready:
            self._applied_commands = self._control_commands()
            self._commands_ready = True
            self._interval_diagnostics = dict.fromkeys(self._interval_diagnostics, 0.0)

    def _physics_step_kwargs(self) -> dict[str, object]:
        if self._external_forces:
            return {"external_forces": self._external_forces}
        return {}

    def _record_physics_substep(self, diagnostic) -> None:
        for name in self._interval_diagnostics:
            self._interval_diagnostics[name] = max(
                self._interval_diagnostics[name], getattr(diagnostic, name)
            )
        self.physics_steps += 1

    def _sync_physics_backend_counters(
        self,
        solver: InertialPhysicsSolver,
        before_numba: int,
        before_python: int,
    ) -> None:
        self._numba_physics_substeps += (
            int(getattr(solver, "_numba_substeps_executed", 0)) - before_numba
        )
        self._python_physics_substeps += (
            int(getattr(solver, "_python_substeps_executed", 0)) - before_python
        )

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

    def _step_physics(self):
        self._phase = "physics"
        self._check_deadline()
        self._prepare_physics_interval()
        self._record_physics_substep(self._step_solver())

    def _can_batch_physics(self) -> bool:
        cls = type(self)
        return (
            cls._step_physics is cls._batchable_step_physics
            and cls._step_solver is cls._batchable_step_solver
            and MinimalOrganismWorld._step_physics is _ORIGINAL_MINIMAL_STEP_PHYSICS
            and "_step_physics" not in self.__dict__
            and "_step_solver" not in self.__dict__
            and callable(getattr(self.physics_solver, "can_batch", None))
            and self.physics_solver.can_batch()
        )

    def _step_physics_interval(self) -> None:
        if not self._can_batch_physics():
            for _ in range(self.physics_substeps):
                self._step_physics()
            return
        global _TOTAL_FAST_PHYSICS_INTERVALS
        self._fast_physics_intervals += 1
        _TOTAL_FAST_PHYSICS_INTERVALS += 1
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

    def _check_deadline(self):
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError("minimal-organism rollout deadline exceeded")

    def step(
        self,
        *,
        deadline: float | None = None,
        external_forces: Mapping[str, Sequence[float]] | None = None,
    ):
        if deadline is not None and (
            not isinstance(deadline, Real)
            or isinstance(deadline, bool)
            or not np.isfinite(deadline)
        ):
            raise ValueError("deadline must be a finite monotonic-clock time")
        if self.failed:
            raise RuntimeError("cannot continue a failed minimal-organism rollout")
        if self.time >= 1000:
            raise RuntimeError(
                "the 1000-control-interval observation limit was reached"
            )
        self._external_forces = validate_external_forces(
            external_forces, (cell.id for cell in self.cells)
        )
        start = self.time
        self._deadline = deadline
        self._phase = "control"
        self._commands_ready = False
        try:
            self._check_deadline()
            self._validate_body()
            self.cells.sort(key=lambda c: c.birth_order)
            super().step()
            # A control interval is complete only after births are finalized.
            self.time = start
            self._phase = "birth"
            while self.pending_births:
                self._check_deadline()
                self._finish_birth(self.pending_births[0])
                self.pending_births.pop(0)
            self._check_deadline()
            self.time = start + 1
            self.last_completed_snapshot = self.snapshot()
        except (ValueError, FloatingPointError, TypeError, TimeoutError) as exc:
            self.time = start
            self.failed = True
            failure_time = self.physics_steps * self.physics_solver.config.dt
            if isinstance(exc, PhysicsFailure) and exc.stage == "after":
                failure_time += self.physics_solver.config.dt
            for reservation in self.pending_births:
                parent = next(c for c in self.cells if c.id == reservation.parent_id)
                self._birth_event(
                    "unexecuted",
                    parent,
                    reason="rollout_failure",
                    offset=list(reservation.offset),
                    reserved_cost=1,
                    spent_cost=0,
                    time=failure_time,
                )
            self.pending_births.clear()
            self.failure = {
                "reason": (
                    exc.reason
                    if isinstance(exc, PhysicsFailure)
                    else (
                        "timeout"
                        if isinstance(exc, TimeoutError)
                        else type(exc).__name__
                    )
                ),
                "phase": self._phase,
                "state": self.snapshot(),
                "message": str(exc),
                "time": failure_time,
            }
            if isinstance(exc, PhysicsFailure):
                self.failure["physics_state_ids"] = list(
                    self._candidate_ids
                    if self._candidate_ids is not None
                    else sorted(p.id for p in self._physics_particles())
                )
                self.failure["physics_position"] = exc.positions.tolist()
                self.failure["physics_velocity"] = exc.velocities.tolist()
                self.failure["physics_stage"] = exc.stage
            self.events.append(
                {
                    "event": "failure",
                    "time": failure_time,
                    "control_interval": start,
                    "reason": self.failure["reason"],
                    "phase": self._phase,
                }
            )
            raise

    def snapshot(self) -> dict:
        return {
            "time": self.time,
            "simulation_time": self.time * 0.1,
            "physical_time": self.physics_steps * self.physics_solver.config.dt,
            "physics_steps": self.physics_steps,
            "seed": self.seed,
            "drive_off": self.drive_off,
            "physics_diagnostics": dict(self._interval_diagnostics),
            "cells": [
                {
                    "id": c.id,
                    "agent_id": c.agent_id,
                    "birth_order": c.birth_order,
                    "position": c.position.tolist(),
                    "velocity": c.velocity.tolist(),
                    "development_position": list(c.development_position),
                    "state": c.state.tolist(),
                    "profile": c.profile,
                    "energy": float(c.energy),
                    "age": c.age,
                    "raw_output": (
                        None if c.raw_output is None else c.raw_output.tolist()
                    ),
                    "requested_contraction": float(
                        c.output_slots.get("contraction", 0)
                    ),
                    "applied_contraction": self._applied_commands.get(c.id, 0.0),
                }
                for c in sorted(self.cells, key=lambda c: c.birth_order)
            ],
            "bonds": [
                [b.first, b.second]
                for b in sorted(
                    self.physics_solver.bonds, key=lambda b: (b.first, b.second)
                )
            ],
        }


_ORIGINAL_MINIMAL_STEP_PHYSICS = MinimalOrganismWorld._step_physics
_ORIGINAL_MINIMAL_STEP_SOLVER = MinimalOrganismWorld._step_solver
MinimalOrganismWorld._batchable_step_physics = _ORIGINAL_MINIMAL_STEP_PHYSICS
MinimalOrganismWorld._batchable_step_solver = _ORIGINAL_MINIMAL_STEP_SOLVER
