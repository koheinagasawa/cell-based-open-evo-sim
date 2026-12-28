"""Deterministic tests for Slice 6 2D birth-time local adhesion topology."""

from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pytest

from simulation.bending_organism import (
    AdhesionConfig,
    BendingOrganismWorld,
    adhesion_bonds_for_new_birth,
)
from simulation.cell import Cell
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)


def _neutral_cppn12() -> CPPNGenome:
    """18->12 CPPN outputting all zeros (silent; births driven via scripted helper)."""
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in range(18, 30))
    return CPPNGenome(18, 12, nodes, (), tuple(range(18, 30)))


def _budding_chain_cppn12() -> CPPNGenome:
    """18->12 CPPN that grows a +x chain from seed via pure CPPN activation."""
    nodes = (
        NodeGene(18, "tanh", 0.12),
        NodeGene(19, "tanh", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.0),  # bud_gate
        NodeGene(23, "identity", 1.0),  # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", 1.0),  # Profile 0 (stem)
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 0.0),
        NodeGene(29, "tanh", 0.0),
        NodeGene(30, "gaussian", 0.0),
        NodeGene(31, "tanh", -3.0),
    )
    conns = (
        ConnectionGene(2, 18, 0.85),
        ConnectionGene(3, 18, -0.95),
        ConnectionGene(2, 19, 0.95),
        ConnectionGene(3, 19, 0.85),
        ConnectionGene(0, 30, 3.0),
        ConnectionGene(30, 31, 2.0),
        ConnectionGene(14, 31, 2.0),
        ConnectionGene(31, 22, -2.0),
        ConnectionGene(15, 22, -2.0),
        ConnectionGene(2, 29, 2.0),
    )
    return CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))


class _ScriptedBudWorld(BendingOrganismWorld):
    """Test-only subclass issuing deterministic birth commands by (interval, cell_id)."""

    def __init__(
        self,
        schedule: dict[tuple[int, str], tuple[float, float]],
        *,
        adhesion_config: AdhesionConfig | None = None,
        axial_only: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
    ) -> None:
        self._schedule = dict(schedule)
        super().__init__(
            _neutral_cppn12(),
            seed=0,
            drive_off=True,
            max_cells=max_cells,
            physics_config=physics_config,
            axial_only=axial_only,
            adhesion_config=adhesion_config,
        )

    def reserve_birth(self, parent, value) -> None:
        direction = self._schedule.get((self.time, parent.id))
        if direction is None:
            return
        super().reserve_birth(parent, (1.0, float(direction[0]), float(direction[1])))


def test_inertial_solver_max_bond_degree_opt_in_and_config_unchanged():
    # InertialPhysicsConfig schema must remain 100% untouched.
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

    for bad in (0, -1, True, False, 4.5, "4"):
        with pytest.raises(ValueError, match="max_bond_degree"):
            InertialPhysicsSolver(max_bond_degree=bad)  # type: ignore[arg-type]

    # Build a 7-cell star around c0 (degree 6) and a 6-cell star (degree 5).
    angles6 = [2.0 * math.pi * k / 6.0 for k in range(6)]
    cells6 = [Cell((0.0, 0.0), genome=None, id="c0")] + [
        Cell((math.cos(a), math.sin(a)), genome=None, id=f"c{k + 1}")
        for k, a in enumerate(angles6)
    ]
    bonds5 = [PhysicalBond("c0", f"c{k + 1}") for k in range(5)]
    bonds6 = [PhysicalBond("c0", f"c{k + 1}") for k in range(6)]

    # Default solver keeps max_bond_degree == 4 and exact legacy message.
    default_solver = InertialPhysicsSolver(bonds5)
    assert default_solver.max_bond_degree == 4
    with pytest.raises(ValueError, match="^physical degree exceeds four$"):
        default_solver.inspect(cells6[:6])

    # Opt-in max_bond_degree=6 cleanly accepts degree-5 and degree-6 stars.
    solver6 = InertialPhysicsSolver(bonds5, max_bond_degree=6)
    assert solver6.max_bond_degree == 6
    solver6.step(cells6[:6])

    solver6_full = InertialPhysicsSolver(bonds6, max_bond_degree=6)
    solver6_full.step(cells6)

    # Exceeding custom max_bond_degree=5 raises a parameterized message.
    solver5 = InertialPhysicsSolver(bonds6, max_bond_degree=5)
    with pytest.raises(ValueError, match="^physical degree exceeds 5$"):
        solver5.inspect(cells6)


def test_adhesion_config_validation_and_world_degree_persistence():
    cfg = AdhesionConfig(adhesion_radius=1, max_bond_degree=4)
    assert cfg.adhesion_radius == 1.0 and isinstance(cfg.adhesion_radius, float)
    assert cfg.max_bond_degree == 4 and isinstance(cfg.max_bond_degree, int)

    for bad_rad in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, True, False):
        with pytest.raises(ValueError, match="adhesion_radius"):
            AdhesionConfig(adhesion_radius=bad_rad)  # type: ignore[arg-type]

    for bad_deg in (1, 0, -2, True, False, 3.5):
        with pytest.raises(ValueError, match="max_bond_degree"):
            AdhesionConfig(max_bond_degree=bad_deg)  # type: ignore[arg-type]

    # BendingOrganismWorld rejects max_bond_degree > 4 at construction with explicit 4-slot I/O message.
    with pytest.raises(ValueError, match="4-slot.*input"):
        BendingOrganismWorld(
            _neutral_cppn12(),
            adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=5),
        )

    # max_bond_degree=3 persists across births in both axial_only=False and axial_only=True.
    for axial in (False, True):
        schedule = {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000000"): (-1.0, 0.0),
            (2, "cell-000000"): (0.0, 1.0),
            (3, "cell-000000"): (0.0, -1.0),  # 4th bond must be rejected by degree_limit=3
        }
        world = _ScriptedBudWorld(
            schedule,
            adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=3),
            axial_only=axial,
        )
        assert world.physics_solver.max_bond_degree == 3
        for _ in range(4):
            world.step()
            assert world.physics_solver.max_bond_degree == 3
        assert len(world.cells) == 4
        rejected = [
            ev
            for ev in world.events
            if ev.get("event") == "birth"
            and ev.get("status") == "rejected"
            and ev.get("reason") == "degree_limit"
        ]
        assert len(rejected) == 1
        assert rejected[0]["parent_id"] == "cell-000000"


def test_neighbor_input_slot0_is_lineage_parent_and_tree_bit_parity():
    # Seat 1's 3-cell slot-0=parent test:
    # c0(0,0) -> c1(1,0) -> c2(0.5, sqrt(3)/2) with adhesion c0-c2.
    schedule = {
        (0, "cell-000000"): (1.0, 0.0),
        (1, "cell-000001"): (-0.5, math.sqrt(3.0) / 2.0),
    }
    world = _ScriptedBudWorld(
        schedule,
        adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4),
    )
    world.step()
    world.step()

    assert len(world.cells) == 3
    c0, c1, c2 = sorted(world.cells, key=lambda c: c.birth_order)
    adh_bond = PhysicalBond(c0.id, c2.id)
    assert adh_bond in world._adhesion_bonds

    inp_c2 = world.inputs_for(c2.id)
    # Slot 0 (indices 6..8) MUST be lineage parent c1, NOT older adhesion neighbor c0!
    assert np.allclose(inp_c2[6:8], c1.position - c2.position, atol=1e-15)
    # Slot 1 (indices 8..10) MUST be adhesion neighbor c0!
    assert np.allclose(inp_c2[8:10], c0.position - c2.position, atol=1e-15)
    assert np.array_equal(inp_c2[10:14], np.zeros(4))
    assert np.array_equal(inp_c2[14:18], np.array([1.0, 1.0, 0.0, 0.0]))

    # Tree parity: branching tree with adhesion_config=None matches exact birth-order slot assignment.
    tree_schedule = {
        (0, "cell-000000"): (1.0, 0.0),
        (1, "cell-000000"): (0.0, 1.0),
        (2, "cell-000001"): (1.0, 0.0),
        (3, "cell-000001"): (0.0, -1.0),
    }
    tree_world = _ScriptedBudWorld(tree_schedule, adhesion_config=None)
    for _ in range(4):
        tree_world.step()
    by_id = {c.id: c for c in tree_world.cells}
    for cell in tree_world.cells:
        expected_neighbors = []
        for bond in tree_world.physics_solver.bonds:
            if bond.first == cell.id:
                other = by_id[bond.second]
            elif bond.second == cell.id:
                other = by_id[bond.first]
            else:
                continue
            expected_neighbors.append((max(cell.birth_order, other.birth_order), other))
        expected_neighbors.sort(key=lambda pair: pair[0])
        rel = np.zeros((4, 2))
        mask = np.zeros(4)
        for slot, (_, other) in enumerate(expected_neighbors):
            rel[slot] = other.position - cell.position
            mask[slot] = 1.0
        expected = np.concatenate((cell.development_position, cell.state, rel.ravel(), mask))
        assert np.array_equal(tree_world.inputs_for(cell.id), expected)


def test_seat3_fixed_topologies_square_triangle_axial_and_same_interval_saturation():
    adh_cfg = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)

    # 1. 2x2 square c0->c1(+x)->c2(+y)->c3(-x), then c0->c4(-x):
    # adhesion_bonds == {c0-c3} (1), hinges == 3 (NOT 4!), every hinge's 2 arms are lineage bonds.
    sq_world = _ScriptedBudWorld(
        {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000001"): (0.0, 1.0),
            (2, "cell-000002"): (-1.0, 0.0),
            (3, "cell-000000"): (-1.0, 0.0),
        },
        adhesion_config=adh_cfg,
    )
    for _ in range(4):
        sq_world.step()
    assert sq_world._adhesion_bonds == frozenset(
        {PhysicalBond("cell-000000", "cell-000003")}
    )
    assert len(sq_world.physics_solver.bonds) == 5
    assert len(sq_world.physics_solver.hinges) == 3
    for h in sq_world.physics_solver.hinges:
        assert PhysicalBond(h.first, h.pivot) not in sq_world._adhesion_bonds
        assert PhysicalBond(h.pivot, h.second) not in sq_world._adhesion_bonds

    # 2. 60-degree triangle c0->c1(0 deg), c0->c2(60 deg):
    # c1-c2 adheres, hinges == 0 (NOT 1!).
    tri_world = _ScriptedBudWorld(
        {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000000"): (0.5, math.sqrt(3.0) / 2.0),
        },
        adhesion_config=adh_cfg,
    )
    tri_world.step()
    tri_world.step()
    assert tri_world._adhesion_bonds == frozenset(
        {PhysicalBond("cell-000001", "cell-000002")}
    )
    assert len(tri_world.physics_solver.bonds) == 3
    assert len(tri_world.physics_solver.hinges) == 0

    # 3. 2x2 square with axial_only=True:
    # bonds == 4 (including adhesion c0-c3!), hinges == 0.
    axial_sq = _ScriptedBudWorld(
        {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000001"): (0.0, 1.0),
            (2, "cell-000002"): (-1.0, 0.0),
        },
        adhesion_config=adh_cfg,
        axial_only=True,
    )
    for _ in range(3):
        axial_sq.step()
    assert len(axial_sq.physics_solver.bonds) == 4
    assert axial_sq._adhesion_bonds == frozenset(
        {PhysicalBond("cell-000000", "cell-000003")}
    )
    assert len(axial_sq.physics_solver.hinges) == 0

    # 4. max_bond_degree=2 same-interval saturation:
    # c0->c1(+x)->c2(+y), then in interval 2 reserve c0->c3(+y) AND c2->c4(+y).
    # c3 adheres to c2, saturating c2 to degree 2; c4 rejects with degree_limit and c2.energy unchanged!
    sat_world = _ScriptedBudWorld(
        {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000001"): (0.0, 1.0),
            (2, "cell-000000"): (0.0, 1.0),
            (2, "cell-000002"): (0.0, 1.0),
        },
        adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=2),
    )
    sat_world.step()
    sat_world.step()
    c2_before = next(c for c in sat_world.cells if c.id == "cell-000002")
    c2_energy_before = float(c2_before.energy)
    sat_world.step()

    assert len(sat_world.cells) == 4
    assert sat_world._adhesion_bonds == frozenset(
        {PhysicalBond("cell-000002", "cell-000003")}
    )
    c2_after = next(c for c in sat_world.cells if c.id == "cell-000002")
    assert float(c2_after.energy) == c2_energy_before
    rej = [
        ev
        for ev in sat_world.events
        if ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("parent_id") == "cell-000002"
    ]
    assert len(rej) == 1
    assert rej[0]["reason"] == "degree_limit"
    assert rej[0]["spent_cost"] == 0


def test_adhesion_tiebreak_physical_position_and_failed_inspect_no_leak():
    # 1. Tie-break (dist, birth_order, id) under degree saturation (child max_bond_degree=3 -> +2 adhesion bonds).
    class _TaggedCell(Cell):
        def __init__(self, pos, cid: str, birth_order: int, dev_pos=(0.0, 0.0)) -> None:
            super().__init__(pos, genome=None, id=cid, agent_id="agent-000000")
            self.birth_order = birth_order
            self.development_position = tuple(float(x) for x in dev_pos)

    parent = _TaggedCell((0.0, -1.0), "c_parent", 0)
    # Three equidistant candidates at dist == 1.0 from child (0, 0):
    # - c_late has higher birth_order (5)
    # - c_b and c_a share birth_order (2), broken by id ("c_a" < "c_b")
    # Plus a closer candidate c_near at dist == 0.96 -> picked 1st; then c_a picked 2nd; c_b & c_late excluded by degree 3.
    c_late = _TaggedCell((1.0, 0.0), "c_late", 5)
    c_b = _TaggedCell((-1.0, 0.0), "c_b", 2)
    c_a = _TaggedCell((0.0, 1.0), "c_a", 2)
    c_near = _TaggedCell((0.96, 0.0), "c_near", 9)
    # Cross-agent cell at dist == 0.5 must be ignored!
    c_foreign = Cell((0.5, 0.0), genome=None, id="c_foreign", agent_id="agent-999999")
    child = _TaggedCell((0.0, 0.0), "c_child", 10)

    cfg3 = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=3)
    added = adhesion_bonds_for_new_birth(
        existing_bonds=(),
        cells=[c_late, c_b, c_a, c_near, c_foreign, parent],
        parent_id=parent.id,
        child=child,
        adhesion_config=cfg3,
    )
    assert set(added) == {
        PhysicalBond("c_child", "c_near"),
        PhysicalBond("c_child", "c_a"),
    }

    # Pure birth_order + id tie-break when all distances equal 1.0:
    added_tie = adhesion_bonds_for_new_birth(
        existing_bonds=(),
        cells=[c_late, c_b, c_a, parent],
        parent_id=parent.id,
        child=child,
        adhesion_config=cfg3,
    )
    assert set(added_tie) == {
        PhysicalBond("c_child", "c_a"),
        PhysicalBond("c_child", "c_b"),
    }

    # 2. Adhesion distance MUST use physical cell.position, NOT development_position.
    c_phys_close_dev_far = _TaggedCell(
        (0.0, 1.0), "c_phys_close", 1, dev_pos=(50.0, 50.0)
    )
    c_phys_far_dev_close = _TaggedCell(
        (5.0, 5.0), "c_phys_far", 2, dev_pos=(0.0, 0.5)
    )
    added_pos = adhesion_bonds_for_new_birth(
        existing_bonds=(),
        cells=[parent, c_phys_close_dev_far, c_phys_far_dev_close],
        parent_id=parent.id,
        child=child,
        adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4),
    )
    assert added_pos == (PhysicalBond("c_child", "c_phys_close"),)

    # 3. Failed solver.inspect(candidates) leaks ZERO state into _adhesion_bonds.
    # Build c0(0,0)->c1(1,0) and move c1 far enough that max_distance is violated on c2 birth while
    # c2 would otherwise form an adhesion bond to c0.
    tight_phys = InertialPhysicsConfig(max_distance=1.5, max_cells=4)
    fail_world = _ScriptedBudWorld(
        {
            (0, "cell-000000"): (1.0, 0.0),
            (1, "cell-000001"): (0.6, 0.8),  # puts c2 at (1.6, 0.8) -> dist from origin 1.789 > 1.5!
        },
        adhesion_config=AdhesionConfig(adhesion_radius=2.0, max_bond_degree=4),
        physics_config=tight_phys,
        max_cells=4,
    )
    fail_world.step()
    assert fail_world._adhesion_bonds == frozenset()
    with pytest.raises(PhysicsFailure) as exc_info:
        fail_world.step()
    assert exc_info.value.reason == "distance_limit"
    assert fail_world._adhesion_bonds == frozenset()
    assert len(fail_world.cells) == 2


def test_backward_compatibility_adhesion_none_exact_keys_and_trajectory():
    cppn = _budding_chain_cppn12()
    phys = InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        bond_normal_drag=6.0,
        max_cells=8,
        max_overlap=0.35,
        max_bond_ratio=2.2,
    )
    w_default = BendingOrganismWorld(cppn, seed=0, max_cells=8, physics_config=phys)
    w_none = BendingOrganismWorld(
        cppn, seed=0, max_cells=8, physics_config=phys, adhesion_config=None
    )
    w_adh = BendingOrganismWorld(
        cppn,
        seed=0,
        max_cells=8,
        physics_config=phys,
        adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4),
    )

    for _ in range(25):
        w_default.step()
        w_none.step()
        w_adh.step()

    snap_def = w_default.snapshot()
    snap_none = w_none.snapshot()
    assert snap_def == snap_none
    assert w_default.events == w_none.events
    assert "adhesion_bonds" not in snap_none
    assert "adhesion_config" not in snap_none
    for ev in w_none.events:
        assert "adhesion_bond_targets" not in ev

    snap_adh = w_adh.snapshot()
    assert "adhesion_bonds" in snap_adh
    assert snap_adh["adhesion_config"] == {
        "adhesion_radius": 1.25,
        "max_bond_degree": 4,
    }
    born_events = [
        ev
        for ev in w_adh.events
        if ev.get("event") == "birth" and ev.get("status") == "born"
    ]
    assert born_events and all("adhesion_bond_targets" in ev for ev in born_events)
