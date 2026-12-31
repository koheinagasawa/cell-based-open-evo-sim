"""Deterministic tests for opt-in birth-time 2D adhesion in SharedLifecycleWorld."""

from __future__ import annotations

import math

import numpy as np
import pytest

from simulation.bending_organism import AdhesionConfig, BendingOrganismWorld
from simulation.cppn import CPPNGenome, NodeGene
from simulation.physics.inertial import (
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SharedLifecycleWorld,
)

ADHESION = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
UP_RIGHT = (0.5, math.sqrt(3.0) / 2.0)
UP_LEFT = (-0.5, math.sqrt(3.0) / 2.0)

Schedule = dict[tuple[int, int], tuple[float, float]]

# c0 -> c1 -> c2 closes a triangle through the c0-c2 adhesion bond.
TRIANGLE: Schedule = {(0, 0): (1.0, 0.0), (1, 1): UP_LEFT}
# The triangle plus c2 -> c3, which also adheres to c1.
TWO_TRIANGLES: Schedule = {**TRIANGLE, (2, 2): (1.0, 0.0)}


def _cid(order: int) -> str:
    return f"cell-{order:06d}"


def _bond(a: int, b: int) -> PhysicalBond:
    return PhysicalBond(_cid(a), _cid(b))


def _silent_cppn(outputs: int) -> CPPNGenome:
    ids = tuple(range(18, 18 + outputs))
    return CPPNGenome(18, outputs, tuple(NodeGene(i, "identity", 0.0) for i in ids), (), ids)


class _ScriptedSharedWorld(SharedLifecycleWorld):
    """Test-only World that issues buds by (interval, parent birth order)."""

    def __init__(self, schedule: Schedule, **kwargs) -> None:
        self._schedule = dict(schedule)
        kwargs.setdefault("adhesion_config", ADHESION)
        super().__init__(
            _silent_cppn(15),
            drive_off=True,
            tissue_bending=True,
            homogeneous_tissue=True,
            **kwargs,
        )

    def _reserve_spawn(self, kind, parent, value) -> None:
        direction = self._schedule.get((self.time, parent.birth_order))
        if kind == "bud" and direction is not None:
            super()._reserve_spawn(kind, parent, (1.0, *direction))


class _ScriptedBendingWorld(BendingOrganismWorld):
    def __init__(self, schedule: Schedule) -> None:
        self._schedule = dict(schedule)
        super().__init__(_silent_cppn(12), drive_off=True, adhesion_config=ADHESION)

    def reserve_birth(self, parent, value) -> None:
        direction = self._schedule.get((self.time, parent.birth_order))
        if direction is not None:
            super().reserve_birth(parent, (1.0, *direction))


def _run(world, steps: int):
    for _ in range(steps):
        world.step()
    return world


def _cells(world) -> dict[int, object]:
    return {c.birth_order: c for c in world.cells}


def test_omitted_and_none_are_identical_and_add_no_snapshot_fields():
    omitted = SharedLifecycleWorld(_silent_cppn(15), tissue_bending=True)
    explicit = SharedLifecycleWorld(
        _silent_cppn(15), tissue_bending=True, adhesion_config=None
    )
    _run(omitted, 3)
    _run(explicit, 3)
    assert omitted.snapshot() == explicit.snapshot()
    assert omitted.events == explicit.events
    assert not [key for key in omitted.snapshot() if "adhesion" in key]

    tree = _run(_ScriptedSharedWorld(TRIANGLE, adhesion_config=None), 2)
    assert set(tree.physics_solver.bonds) == {_bond(0, 1), _bond(1, 2)}
    assert not [key for event in tree.events for key in event if "adhesion" in key]


def test_configuration_rejects_unsupported_combinations():
    with pytest.raises(ValueError, match="adhesion_config must be"):
        SharedLifecycleWorld(
            _silent_cppn(15), tissue_bending=True, adhesion_config={"radius": 1}
        )
    with pytest.raises(ValueError, match="requires tissue_bending"):
        SharedLifecycleWorld(_silent_cppn(11), adhesion_config=ADHESION)
    with pytest.raises(ValueError, match="max_bond_degree must be 4"):
        SharedLifecycleWorld(
            _silent_cppn(15),
            tissue_bending=True,
            adhesion_config=AdhesionConfig(max_bond_degree=3),
        )


def test_triangle_adheres_without_internal_hinge_and_keeps_parent_in_slot_zero():
    world = _run(_ScriptedSharedWorld(TRIANGLE), 2)
    cells = _cells(world)
    assert world._adhesion_bonds == {_bond(0, 2)}
    assert set(world.physics_solver.bonds) == {_bond(0, 1), _bond(1, 2), _bond(0, 2)}
    assert world.physics_solver.hinges == ()

    inputs = world.inputs_for(_cid(2))
    np.testing.assert_allclose(inputs[6:8], cells[1].position - cells[2].position)
    np.testing.assert_allclose(inputs[8:10], cells[0].position - cells[2].position)
    assert inputs[14:18].tolist() == [1.0, 1.0, 0.0, 0.0]

    snap = world.snapshot()
    assert snap["adhesion_bonds"] == [[_cid(0), _cid(2)]]
    assert snap["adhesion_config"] == {"adhesion_radius": 1.25, "max_bond_degree": 4}
    born = [e for e in world.events if e["event"] == "bud" and e["status"] == "born"]
    assert [e["adhesion_bond_targets"] for e in born] == [[], [_cid(0)]]


@pytest.mark.parametrize(
    ("schedule", "steps"),
    [
        (TWO_TRIANGLES, 3),
        # A square closed by adhesion c0-c3, then an outward bud from its endpoint.
        # Failing to exclude the adhesion bond would create a fourth hinge.
        (
            {
                (0, 0): (1.0, 0.0),
                (1, 1): (0.0, 1.0),
                (2, 2): (-1.0, 0.0),
                (3, 0): (-1.0, 0.0),
            },
            4,
        ),
    ],
)
def test_topology_and_hinges_match_bending_organism_world(schedule, steps):
    shared = _run(_ScriptedSharedWorld(schedule), steps)
    single = _run(_ScriptedBendingWorld(schedule), steps)
    assert len(shared.cells) == len(single.cells) == steps + 1
    assert set(shared.physics_solver.bonds) == set(single.physics_solver.bonds)
    assert shared._adhesion_bonds == single._adhesion_bonds

    def hinge_keys(world):
        return sorted((h.first, h.pivot, h.second) for h in world.physics_solver.hinges)

    assert hinge_keys(shared) == hinge_keys(single)
    if steps == 4:
        assert len(shared.physics_solver.hinges) == 3
    for order in range(steps + 1):
        np.testing.assert_allclose(
            shared.inputs_for(_cid(order))[6:18],
            single.inputs_for(_cid(order))[6:18],
            atol=1e-12,
        )


def test_same_interval_adhesion_saturates_a_later_reserved_parent():
    # c1 holds three bonds. In interval 3 the c0 bud adheres to c1 first, so the
    # already reserved and unobstructed c1 bud must be rejected without cost.
    schedule = {
        (0, 0): (1.0, 0.0),
        (1, 1): (1.0, 0.0),
        (2, 1): UP_RIGHT,
        (3, 0): UP_RIGHT,
        (3, 1): (0.0, -1.0),
    }
    world = _run(_ScriptedSharedWorld(schedule), 3)
    energy_before = float(_cells(world)[1].energy)
    world.step()

    assert _bond(1, 4) in world._adhesion_bonds
    assert len(world.cells) == 5
    assert sum(_cid(1) in (b.first, b.second) for b in world.physics_solver.bonds) == 4
    rejected = [e for e in world.events if e["event"] == "bud" and e["status"] == "rejected"]
    assert [(e["parent_cell_id"], e["reason"], e["spent_cost"]) for e in rejected] == [
        (_cid(1), "degree_limit", 0.0)
    ]
    assert float(_cells(world)[1].energy) == energy_before


def test_cells_never_adhere_to_another_agent():
    world = _run(
        _ScriptedSharedWorld(
            {(0, 0): (1.0, 0.0)},
            second_genome=_silent_cppn(15),
            founder_positions=((0.0, 0.0), (2.0, 0.0)),
        ),
        1,
    )
    assert len(world.cells) == 3
    assert set(world.physics_solver.bonds) == {_bond(0, 2)}
    assert world._adhesion_bonds == frozenset()


def test_energy_flows_through_adhesion_bonds():
    world = _run(_ScriptedSharedWorld(TRIANGLE, bond_energy_transfer_rate=0.25), 2)
    for order, energy in enumerate((4.0, 0.0, 0.0)):
        _cells(world)[order].energy = energy
    world._apply_bond_energy_transfer()
    # Without the c0-c2 adhesion bond this would be [3, 1, 0].
    assert [float(_cells(world)[k].energy) for k in range(3)] == [2.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("dead", "kept_adhesion", "slots_of_c2"),
    [(0, {_bond(1, 3)}, (1, 3)), (1, {_bond(0, 2)}, (0, 3))],
)
def test_death_removes_only_its_adhesion_and_compacts_neighbor_slots(
    dead, kept_adhesion, slots_of_c2
):
    world = _run(
        _ScriptedSharedWorld(
            TWO_TRIANGLES, death_config=DeathConfig(kill_at_zero_energy=True)
        ),
        3,
    )
    assert world._adhesion_bonds == {_bond(0, 2), _bond(1, 3)}
    hinges_before = set(world.physics_solver.hinges)
    _cells(world)[dead].energy = 0.0
    world.step()

    cells = _cells(world)
    assert dead not in cells and len(cells) == 3
    assert world._adhesion_bonds == kept_adhesion
    assert world._adhesion_bonds <= set(world.physics_solver.bonds)
    assert set(world.physics_solver.hinges) <= hinges_before
    inputs = world.inputs_for(_cid(2))
    for slot, order in enumerate(slots_of_c2):
        np.testing.assert_allclose(
            inputs[6 + 2 * slot : 8 + 2 * slot],
            cells[order].position - cells[2].position,
        )
    assert inputs[14:18].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_failed_birth_inspection_leaves_adhesion_unchanged(monkeypatch):
    world = _run(_ScriptedSharedWorld(TRIANGLE), 1)
    bonds_before = tuple(world.physics_solver.bonds)
    original = InertialPhysicsSolver.inspect

    def failing(self, particles):
        if len(particles) == 3:
            raise PhysicsFailure(
                "bond_limit", "before", (_cid(2),), np.zeros((3, 2)), np.zeros((3, 2))
            )
        return original(self, particles)

    monkeypatch.setattr(InertialPhysicsSolver, "inspect", failing)
    with pytest.raises(PhysicsFailure):
        world.step()
    assert world._adhesion_bonds == frozenset()
    assert tuple(world.physics_solver.bonds) == bonds_before
    assert len(world.cells) == 2


def test_validation_detects_adhesion_outside_the_bond_set():
    world = _run(_ScriptedSharedWorld(TRIANGLE), 2)
    world._adhesion_bonds = frozenset({_bond(0, 1), PhysicalBond("x", "y")})
    with pytest.raises(ValueError, match="adhesion bond"):
        world.step()


def test_fed_adhesive_growth_is_deterministic_and_conserves_energy():
    def build():
        return _ScriptedSharedWorld(
            {**TWO_TRIANGLES, (3, 3): UP_LEFT, (4, 0): (0.0, -1.0)},
            initial_energy=6.0,
            energy_max=8.0,
            resource_config=ResourceGridConfig(
                width=5,
                height=5,
                cell_size=1.0,
                capacity=2.0,
                regen_per_interval=0.1,
                max_intake_per_cell=1.0,
                initial_fill=1.0,
            ),
            cost_config=EnergyCostConfig(maintenance_cost=0.1, bud_cost=1.0),
            death_config=DeathConfig(kill_at_zero_energy=True),
            bond_energy_transfer_rate=0.25,
        )

    first, second = _run(build(), 12), _run(build(), 12)
    assert first.snapshot() == second.snapshot()
    assert first.events == second.events
    assert len(first._adhesion_bonds) >= 2

    total = first._cumulative_totals
    stored = first.resource_grid.total_resource + sum(float(c.energy) for c in first.cells)
    spent = total["maintenance_paid"] + total["action_paid"] + total["bud_cost_paid"]
    supplied = first._initial_resource + first._initial_energy + total["regenerated"]
    assert stored + spent + total["death_energy_lost"] == pytest.approx(supplied, abs=1e-9)
