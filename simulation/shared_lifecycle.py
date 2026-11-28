"""Multi-agent shared-environment lifecycle separating within-agent bud and offspring birth."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Literal

import numpy as np

from simulation.agent import Agent
from simulation.cell import Cell
from simulation.cppn import CPPNGenome
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
    validate_external_forces,
)
from simulation.policies import ConstantMaintenance
from simulation.world import World


class SharedLifecycleInterpreter(SlotBasedInterpreter):
    """Map an 11-element Raw Vector to State, bud, contraction, and reproduce."""

    def __init__(self, *, allow_profile_one: bool = False) -> None:
        super().__init__(
            {
                "state": slice(0, 4),
                "bud": slice(4, 7),
                "contraction": 7,
                "reproduce": slice(8, 11),
            }
        )
        self._allowed_profiles = (0, 1) if allow_profile_one else (0,)

    def interpret(self, output, profile=0) -> dict:
        if profile not in self._allowed_profiles:
            raise ValueError(f"unsupported shared-lifecycle profile: {profile}")
        if isinstance(output, dict):
            raise ValueError("expected an 11-element Raw Vector, not keyed outputs")
        vector = np.asarray(output, dtype=float)
        if vector.shape != (11,) or not np.isfinite(vector).all():
            raise ValueError("expected a finite 11-element Raw Vector")
        slots = super().interpret(vector, profile)
        slots["contraction"] = float(np.clip(slots["contraction"], -1, 1))
        return slots


def _build_lifecycle_interpreter(
    birth_profile: int | None,
    profile_one_contraction_slot: int,
) -> tuple[int, ProfiledInterpreter]:
    if birth_profile is not None and (
        not isinstance(birth_profile, Integral)
        or isinstance(birth_profile, bool)
        or birth_profile not in (0, 1)
    ):
        raise ValueError("birth_profile must be 0 or 1")
    if (
        not isinstance(profile_one_contraction_slot, Integral)
        or isinstance(profile_one_contraction_slot, bool)
        or profile_one_contraction_slot not in (0, 7)
    ):
        raise ValueError("profile_one_contraction_slot must be 0 or 7")

    resolved_birth_profile = 0 if birth_profile is None else int(birth_profile)
    mapping = SharedLifecycleInterpreter(allow_profile_one=birth_profile is not None)
    profiles = {0: mapping} if birth_profile is None else {0: mapping, 1: mapping}
    if int(profile_one_contraction_slot) == 0:
        if birth_profile is None:
            raise ValueError("remapping Profile 1 requires an explicit birth_profile")
        alternate = SharedLifecycleInterpreter(allow_profile_one=True)
        alternate.slot_defs["contraction"] = 0
        profiles[1] = alternate
    return resolved_birth_profile, ProfiledInterpreter(profiles, default_profile=0)


class LifecycleAgent(Agent):
    """Evolutionary unit with explicit lineage metadata and inheritable rules."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        agent_order: int = 0,
        parent_agent_id: str | None = None,
        generation: int = 0,
        birth_profile: int | None = None,
        profile_one_contraction_slot: int = 7,
    ) -> None:
        if not isinstance(genome, CPPNGenome) or (
            genome.input_size,
            genome.output_size,
        ) != (18, 11):
            raise ValueError(
                "shared lifecycle requires a CPPN with 18 inputs and 11 outputs"
            )
        if (
            not isinstance(agent_order, Integral)
            or isinstance(agent_order, bool)
            or agent_order < 0
        ):
            raise ValueError("agent_order must be a nonnegative integer")
        if (
            not isinstance(generation, Integral)
            or isinstance(generation, bool)
            or generation < 0
        ):
            raise ValueError("generation must be a nonnegative integer")
        if int(generation) == 0:
            if parent_agent_id is not None:
                raise ValueError("generation 0 agent must not have a parent_agent_id")
        else:
            if not isinstance(parent_agent_id, str) or not parent_agent_id:
                raise ValueError(
                    "generation > 0 agent requires a nonempty string parent_agent_id"
                )
        resolved_birth_profile, interpreter = _build_lifecycle_interpreter(
            birth_profile, profile_one_contraction_slot
        )
        self._agent_order = int(agent_order)
        self._parent_agent_id = parent_agent_id
        self._generation = int(generation)
        self._raw_birth_profile = (
            None if birth_profile is None else int(birth_profile)
        )
        self._birth_profile = resolved_birth_profile
        self._profile_one_contraction_slot = int(profile_one_contraction_slot)
        super().__init__(genome, interpreter, id=f"agent-{self._agent_order:06d}")

    @property
    def agent_order(self) -> int:
        return self._agent_order

    @property
    def parent_agent_id(self) -> str | None:
        return self._parent_agent_id

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def birth_profile(self) -> int:
        return self._birth_profile

    @property
    def profile_one_contraction_slot(self) -> int:
        return self._profile_one_contraction_slot

    def inherit_offspring(self, agent_order: int) -> LifecycleAgent:
        """Create an independent offspring Agent inheriting genotype and rules."""
        return LifecycleAgent(
            self.genome.copy(),
            agent_order=agent_order,
            parent_agent_id=self.id,
            generation=self.generation + 1,
            birth_profile=self._raw_birth_profile,
            profile_one_contraction_slot=self._profile_one_contraction_slot,
        )


class _LifecycleCell(Cell):
    def __init__(
        self,
        world: SharedLifecycleWorld,
        agent: LifecycleAgent,
        birth_order: int,
        position,
        development_position,
        energy: float,
        energy_max: float,
        velocity,
        *,
        is_seed: bool,
    ) -> None:
        self._world = world
        self._agent = agent
        self._birth_order = int(birth_order)
        self._is_seed = bool(is_seed)
        self._development_position = tuple(float(x) for x in development_position)
        super().__init__(
            position,
            agent.genome,
            id=f"cell-{self._birth_order:06d}",
            agent_id=agent.id,
            interpreter=agent.interpreter,
            profile=0 if self._is_seed else agent.birth_profile,
            state_size=4,
            max_neighbors=0,
            include_num_neighbors=False,
            energy_init=energy,
            energy_max=energy_max,
            radius=0.5,
            mass=1,
            velocity=velocity,
        )

    @property
    def birth_order(self) -> int:
        return self._birth_order

    @property
    def is_seed(self) -> bool:
        return self._is_seed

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
        if value not in self._agent.interpreter.profiles:
            raise ValueError(f"unsupported shared-lifecycle profile: {value}")
        self._fixed_profile = value

    def sense(self, neighbors):
        return self._world.inputs_for(self.id)

    def act(self, inputs):
        raw = self.genome.activate(inputs, rng=self.rng)
        slots = self.interpreter.interpret(raw, profile=self.profile)
        self.raw_output = raw.copy()
        self.output_slots = slots
        self.next_state = slots["state"].copy()


@dataclass(frozen=True)
class _SpawnReservation:
    kind: Literal["bud", "reproduce"]
    parent_id: str
    offset: tuple[float, float]
    energy_before: float
    reserved_cost: float = 1.0


class _ReservedBudding:
    def apply(self, world, parent, value, spawn_fn) -> None:
        # Within-agent bud is finalized after physics, not through the legacy spawn buffer.
        world._reserve_spawn("bud", parent, value)


class SharedLifecycleWorld(World):
    """Multi-agent shared environment separating within-agent bud and offspring birth."""

    supported_actions = ["bud", "reproduce"]

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        birth_profile: int | None = None,
        profile_one_contraction_slot: int = 7,
        initial_energy: float = 63.0,
        max_cells: int = 64,
    ):
        if not isinstance(genome, CPPNGenome) or (
            genome.input_size,
            genome.output_size,
        ) != (18, 11):
            raise ValueError(
                "shared lifecycle requires a CPPN with 18 inputs and 11 outputs"
            )
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(drive_off, bool):
            raise ValueError("drive_off must be a boolean")
        if (
            not isinstance(physics_dt, Real)
            or isinstance(physics_dt, bool)
            or physics_dt not in (0.01, 0.005)
        ):
            raise ValueError("physics_dt must be 0.01 or 0.005")
        if (
            not isinstance(initial_energy, Real)
            or isinstance(initial_energy, bool)
            or not np.isfinite(initial_energy)
            or float(initial_energy) <= 0
        ):
            raise ValueError("initial_energy must be a positive finite number")
        if (
            not isinstance(max_cells, Integral)
            or isinstance(max_cells, bool)
            or max_cells < 1
        ):
            raise ValueError("max_cells must be a positive integer")

        self.max_cells = int(max_cells)
        self._energy_max = float(initial_energy)
        self.root_agent = LifecycleAgent(
            genome,
            agent_order=0,
            parent_agent_id=None,
            generation=0,
            birth_profile=birth_profile,
            profile_one_contraction_slot=profile_one_contraction_slot,
        )
        self.events: list[dict] = []
        self.pending_spawns: list[_SpawnReservation] = []
        self.physics_steps = 0
        self.failed = False
        self.failure: dict | None = None
        self._next_birth_order = 1
        self._next_agent_order = 1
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

        first = self._new_cell(
            self.root_agent,
            0,
            (0.0, 0.0),
            (0.0, 0.0),
            self._energy_max,
            (0.0, 0.0),
            is_seed=True,
        )
        self.root_agent.cells.append(first)
        super().__init__(
            [first],
            agents=[self.root_agent],
            seed=int(seed),
            energy_policy=ConstantMaintenance(0),
            reproduction_policy=_ReservedBudding(),
            use_neighbors=False,
            use_fields=False,
            physics_solver=InertialPhysicsSolver(
                config=replace(
                    InertialPhysicsConfig(),
                    dt=float(physics_dt),
                    max_cells=self.max_cells,
                )
            ),
            physics_substeps=10 if physics_dt == 0.01 else 20,
        )
        self.last_completed_snapshot = self.snapshot()

    def _new_cell(
        self,
        agent: LifecycleAgent,
        birth_order: int,
        position,
        development_position,
        energy: float,
        velocity,
        *,
        is_seed: bool,
    ) -> _LifecycleCell:
        return _LifecycleCell(
            self,
            agent,
            birth_order,
            position,
            development_position,
            energy,
            self._energy_max,
            velocity,
            is_seed=is_seed,
        )

    def inputs_for(self, cell_id: str) -> np.ndarray:
        cells = {c.id: c for c in self.cells}
        cell = cells[cell_id]
        neighbors = []
        for bond in self.physics_solver.bonds:
            if bond.first == cell_id:
                other = cells[bond.second]
            elif bond.second == cell_id:
                other = cells[bond.first]
            else:
                continue
            neighbors.append((max(cell.birth_order, other.birth_order), other))
        neighbors.sort(key=lambda pair: pair[0])
        if len(neighbors) > 4:
            raise ValueError("physical input slots exceed four")
        relative = np.zeros((4, 2))
        mask = np.zeros(4)
        for slot, (_, other) in enumerate(neighbors):
            relative[slot] = other.position - cell.position
            mask[slot] = 1
        return np.concatenate(
            (
                cell.development_position,
                cell.state,
                relative.ravel(),
                mask,
            )
        )

    def _spawn_event(
        self,
        kind: Literal["bud", "reproduce"],
        status: str,
        parent: _LifecycleCell,
        *,
        at_end: bool = False,
        **details,
    ) -> None:
        if kind == "bud":
            payload = {
                "event": "bud",
                "status": status,
                "agent_id": parent.agent_id,
                "parent_cell_id": parent.id,
            }
        else:
            payload = {
                "event": "agent_birth",
                "status": status,
                "parent_agent_id": parent.agent_id,
                "parent_cell_id": parent.id,
            }
        payload.update(
            {
                "control_interval": self.time,
                "time": (self.time + int(at_end)) * 0.1,
                **details,
            }
        )
        self.events.append(payload)

    def apply_reproduce(self, parent: _LifecycleCell, value) -> None:
        self._reserve_spawn("reproduce", parent, value)

    def _reserve_spawn(
        self,
        kind: Literal["bud", "reproduce"],
        parent: _LifecycleCell,
        value,
    ) -> None:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(
                f"{kind} requires finite gate and two direction elements"
            )
        if vector[0] <= 0.5:
            return
        reason = None
        if kind == "bud":
            degree = sum(
                parent.id in (b.first, b.second) for b in self.physics_solver.bonds
            )
            if degree >= 4:
                reason = "degree_limit"
        if reason is None and parent.energy < 1:
            reason = "energy_limit"
        if reason is None and len(self.cells) + len(self.pending_spawns) >= self.max_cells:
            reason = "cell_limit"
        scale = float(np.max(np.abs(vector[1:])))
        if reason is None and scale == 0:
            reason = "zero_direction"
        if reason is not None:
            self._spawn_event(kind, "rejected", parent, reason=reason, spent_cost=0)
            return
        direction = vector[1:] / scale
        direction /= np.hypot(*direction)
        reservation = _SpawnReservation(
            kind,
            parent.id,
            (float(direction[0]), float(direction[1])),
            float(parent.energy),
        )
        self.pending_spawns.append(reservation)
        self._spawn_event(
            kind,
            "reserved",
            parent,
            offset=list(reservation.offset),
            reserved_cost=1,
            energy_before=reservation.energy_before,
        )

    def _finish_spawn(self, reservation: _SpawnReservation) -> None:
        parent = next(c for c in self.cells if c.id == reservation.parent_id)
        parent_agent: LifecycleAgent = self.agents[parent.agent_id]
        if float(parent.energy) < reservation.reserved_cost:
            self._spawn_event(
                reservation.kind,
                "rejected",
                parent,
                at_end=True,
                reason="energy_limit",
                offset=list(reservation.offset),
                reserved_cost=1,
                spent_cost=0,
            )
            return

        offset = np.asarray(reservation.offset)
        position = parent.position + offset
        for other in self.cells:
            if other is parent:
                continue
            radii = parent.radius + other.radius
            overlap = (
                radii - float(np.linalg.norm(position - other.position))
            ) / radii
            if overlap > 0.05 + 1e-9:
                self._spawn_event(
                    reservation.kind,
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

        energy_before = float(parent.energy)
        energy = (energy_before - reservation.reserved_cost) / 2.0

        if reservation.kind == "bud":
            development_position = np.asarray(parent.development_position) + offset
            child = self._new_cell(
                parent_agent,
                self._next_birth_order,
                position,
                development_position,
                energy,
                parent.velocity,
                is_seed=False,
            )
            solver = InertialPhysicsSolver(
                (*self.physics_solver.bonds, PhysicalBond(parent.id, child.id)),
                config=self.physics_solver.config,
            )
            candidates = [*self.cells, child]
            self._candidate_ids = tuple(sorted(c.id for c in candidates))
            solver.inspect(candidates)
            self._candidate_ids = None
            parent.energy = energy
            parent_agent.cells.append(child)
            self.add_cell(child)
            self.physics_solver = solver
            self._next_birth_order += 1
            self._spawn_event(
                "bud",
                "born",
                parent,
                at_end=True,
                child_cell_id=child.id,
                child_profile=child.profile,
                offset=list(reservation.offset),
                position=child.position.tolist(),
                velocity=child.velocity.tolist(),
                development_position=list(child.development_position),
                energy_before=energy_before,
                spent_cost=1,
                parent_energy=energy,
                child_energy=energy,
            )
            return

        child_agent = parent_agent.inherit_offspring(self._next_agent_order)
        child = self._new_cell(
            child_agent,
            self._next_birth_order,
            position,
            (0.0, 0.0),
            energy,
            parent.velocity,
            is_seed=True,
        )
        candidates = [*self.cells, child]
        self._candidate_ids = tuple(sorted(c.id for c in candidates))
        self.physics_solver.inspect(candidates)
        self._candidate_ids = None
        parent.energy = energy
        child_agent.cells.append(child)
        self.agents[child_agent.id] = child_agent
        self.add_cell(child)
        self._next_birth_order += 1
        self._next_agent_order += 1
        self._spawn_event(
            "reproduce",
            "born",
            parent,
            at_end=True,
            child_agent_id=child_agent.id,
            generation=child_agent.generation,
            child_cell_id=child.id,
            child_profile=child.profile,
            child_birth_profile=child_agent.birth_profile,
            offset=list(reservation.offset),
            position=child.position.tolist(),
            velocity=child.velocity.tolist(),
            development_position=list(child.development_position),
            energy_before=energy_before,
            spent_cost=1,
            parent_energy=energy,
            child_energy=energy,
        )

    def _validate_state(self) -> None:
        if self.pending_spawns:
            raise ValueError("pending spawns remained from an earlier interval")
        member_ids = []
        agent_orders = []
        for agent_id, agent in self.agents.items():
            if agent.id != agent_id:
                raise ValueError("Agent registry key and Agent id differ")
            agent_orders.append(agent.agent_order)
            for cell in agent.cells:
                if cell.agent_id != agent_id:
                    raise ValueError("Agent and World cell membership differ")
                member_ids.append(id(cell))
        if len(set(agent_orders)) != len(agent_orders):
            raise ValueError("duplicate agent order")
        if len(member_ids) != len(set(member_ids)) or len(member_ids) != len(
            self.cells
        ) or set(member_ids) != {id(c) for c in self.cells}:
            raise ValueError("Agent and World cell membership differ")
        orders = [c.birth_order for c in self.cells]
        if len(set(orders)) != len(orders):
            raise ValueError("duplicate birth order")
        cell_agents = {}
        for cell in self.cells:
            agent = self.agents.get(cell.agent_id)
            if agent is None:
                raise ValueError(f"cell references unknown agent: {cell.agent_id}")
            expected_profile = 0 if cell.is_seed else agent.birth_profile
            if (
                cell.genome is not agent.genome
                or cell.interpreter is not agent.interpreter
                or cell.profile != expected_profile
                or cell.state.shape != (4,)
                or not np.isfinite(cell.state).all()
                or not np.isfinite(cell.energy)
                or not 0 <= cell.energy <= self._energy_max
                or cell.mass != 1
                or cell.radius != 0.5
            ):
                raise ValueError(f"invalid shared-lifecycle cell: {cell.id}")
            cell_agents[cell.id] = cell.agent_id
        for bond in self.physics_solver.bonds:
            if (
                bond.first not in cell_agents
                or bond.second not in cell_agents
                or cell_agents[bond.first] != cell_agents[bond.second]
            ):
                raise ValueError(
                    f"bond crosses or escapes agent boundary: {bond.first}-{bond.second}"
                )
        self.physics_solver.inspect(self.cells)

    def _control_commands(self) -> dict[str, float]:
        return {
            c.id: 0.0 if self.drive_off else float(c.output_slots["contraction"])
            for c in self.cells
        }

    def _step_physics(self):
        self._phase = "physics"
        self._check_deadline()
        if not self._commands_ready:
            self._applied_commands = self._control_commands()
            self._commands_ready = True
            self._interval_diagnostics = dict.fromkeys(
                self._interval_diagnostics, 0.0
            )
        if self._external_forces:
            diagnostic = self.physics_solver.step(
                self.cells,
                self._applied_commands,
                external_forces=self._external_forces,
            )
        else:
            diagnostic = self.physics_solver.step(self.cells, self._applied_commands)
        for name in self._interval_diagnostics:
            self._interval_diagnostics[name] = max(
                self._interval_diagnostics[name], getattr(diagnostic, name)
            )
        self.physics_steps += 1

    def _check_deadline(self):
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError("shared-lifecycle rollout deadline exceeded")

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
            raise RuntimeError("cannot continue a failed shared-lifecycle rollout")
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
            self._validate_state()
            self.cells.sort(key=lambda c: c.birth_order)
            super().step()
            # A control interval is complete only after spawns are finalized.
            self.time = start
            self._phase = "spawn"
            while self.pending_spawns:
                self._check_deadline()
                self._finish_spawn(self.pending_spawns[0])
                self.pending_spawns.pop(0)
            self._check_deadline()
            self.time = start + 1
            self.last_completed_snapshot = self.snapshot()
        except (ValueError, FloatingPointError, TypeError, TimeoutError) as exc:
            self.time = start
            self.failed = True
            failure_time = self.physics_steps * self.physics_solver.config.dt
            if isinstance(exc, PhysicsFailure) and exc.stage == "after":
                failure_time += self.physics_solver.config.dt
            for reservation in self.pending_spawns:
                parent = next(c for c in self.cells if c.id == reservation.parent_id)
                self._spawn_event(
                    reservation.kind,
                    "unexecuted",
                    parent,
                    reason="rollout_failure",
                    offset=list(reservation.offset),
                    reserved_cost=1,
                    spent_cost=0,
                    time=failure_time,
                )
            self.pending_spawns.clear()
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
                    else sorted(c.id for c in self.cells)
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
        ordered_agents = sorted(
            self.agents.values(), key=lambda a: a.agent_order
        )
        return {
            "time": self.time,
            "simulation_time": self.time * 0.1,
            "physical_time": self.physics_steps * self.physics_solver.config.dt,
            "physics_steps": self.physics_steps,
            "seed": self.seed,
            "drive_off": self.drive_off,
            "physics_diagnostics": dict(self._interval_diagnostics),
            "agents": [
                {
                    "id": agent.id,
                    "agent_order": agent.agent_order,
                    "parent_agent_id": agent.parent_agent_id,
                    "generation": agent.generation,
                    "birth_profile": agent.birth_profile,
                    "profile_one_contraction_slot": agent.profile_one_contraction_slot,
                    "cell_ids": [
                        c.id for c in sorted(agent.cells, key=lambda c: c.birth_order)
                    ],
                }
                for agent in ordered_agents
            ],
            "cells": [
                {
                    "id": c.id,
                    "agent_id": c.agent_id,
                    "birth_order": c.birth_order,
                    "is_seed": c.is_seed,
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
