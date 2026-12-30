"""Deterministic unit tests for Slice 12 opt-in tactile F_rep sensing and passive objects."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from experiments.body_observation.neat_adhesion_evolution import (
    _part_a_check2_hybrid_cppn,
)
from experiments.body_observation.neat_dual_field_detour import (
    _part_a_dual_field_local_cppn,
)
from experiments.body_observation.neat_taxis_evolution import (
    _part_a_steering_cppn,
)
from simulation.bending_organism import (
    AdhesionConfig,
    BendingOrganismWorld,
    PassiveParticle,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)
from simulation.physics.repulsion import compute_repulsion_forces_arrays

# Captured on unmodified HEAD 18df643b826ec3085529f82e5cf90ac216807d8a BEFORE any Slice 12 edits.
_PRE_EDIT_18DF643_BODY_LOCAL_25_SHA256 = (
    "e58d1ae19e7bf1f56ded15afb67b5917854f41c0abb8828a68eaa7e372d177ec"
)
_PRE_EDIT_18DF643_SECONDARY_28_SHA256 = (
    "e5db61c9a6287566a6c11574a74c5a2b6e0b867bc589a90689c95c6b18941bdd"
)
_PRE_EDIT_18DF643_ADHESION_2D_SHA256 = (
    "cc4642fe05ae1f72da2227f1931778c4c3c07d6901bba1bd89dd8c5c95bda9ac"
)

_TACTILE_OPT_IN_KEYS = (
    "tactile_sensing",
    "tactile_force_scale",
    "tactile_frame",
    "zero_tactile_inputs",
    "invert_tactile_force",
    "passive_particles",
    "passive_bonds",
)


def _neutral_cppn(input_size: int, output_size: int = 12) -> CPPNGenome:
    out_ids = tuple(range(input_size, input_size + output_size))
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in out_ids)
    return CPPNGenome(input_size, output_size, nodes, (), out_ids)


def _constant_bud_cppn(
    input_size: int,
    *,
    dx: float = 1.0,
    dy: float = 0.0,
    contraction: float = 0.0,
) -> CPPNGenome:
    """CPPN that constantly buds in (dx, dy) whenever allowed."""
    out_ids = tuple(range(input_size, input_size + 12))
    biases = {
        out_ids[4]: 1.0,  # bud_gate > 0.5
        out_ids[5]: dx,
        out_ids[6]: dy,
        out_ids[7]: contraction,
    }
    nodes = tuple(
        NodeGene(nid, "identity", biases.get(nid, 0.0)) for nid in out_ids
    )
    return CPPNGenome(input_size, 12, nodes, (), out_ids)


def _branching_bud_cppn(input_size: int) -> CPPNGenome:
    """CPPN whose rotating state[0..1] drives multi-direction budding to easily reach >=16 cells."""
    out_ids = tuple(range(input_size, input_size + 12))
    theta = 1.15
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(out_ids[0], "tanh", 0.25),   # state[0]
        NodeGene(out_ids[1], "tanh", 0.0),    # state[1]
        NodeGene(out_ids[2], "identity", 0.0),
        NodeGene(out_ids[3], "identity", 0.0),
        NodeGene(out_ids[4], "identity", 1.0),  # bud_gate > 0.5
        NodeGene(out_ids[5], "identity", 0.1),  # bud_dx
        NodeGene(out_ids[6], "identity", 0.0),  # bud_dy
        NodeGene(out_ids[7], "identity", 0.0),
        NodeGene(out_ids[8], "identity", 1.0),
        NodeGene(out_ids[9], "identity", 0.0),
        NodeGene(out_ids[10], "identity", 0.0),
        NodeGene(out_ids[11], "identity", 0.0),
    )
    conns = (
        ConnectionGene(2, out_ids[0], r * ct),
        ConnectionGene(3, out_ids[0], -r * st),
        ConnectionGene(2, out_ids[1], r * st),
        ConnectionGene(3, out_ids[1], r * ct),
        ConnectionGene(2, out_ids[5], 1.0),
        ConnectionGene(3, out_ids[6], 1.0),
    )
    return CPPNGenome(input_size, 12, nodes, conns, out_ids)


def _world_digest(world: BendingOrganismWorld, steps: int = 40) -> tuple[str, dict]:
    for _ in range(steps):
        world.step()
    snap = world.snapshot()
    inps = {
        c.id: world.inputs_for(c.id).tolist()
        for c in sorted(world.cells, key=lambda c: c.birth_order)
    }
    payload = {"snapshot": snap, "events": world.events, "inputs": inps}
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), snap


# ---------------------------------------------------------------------------
# 1. Pre-edit 18df643 bit-exact golden parity
# ---------------------------------------------------------------------------


def test_pre_edit_18df643_golden_parity_body_local_secondary_and_adhesion():
    w_bl25 = BendingOrganismWorld(
        _part_a_steering_cppn(),
        seed=0,
        max_cells=16,
        field_sensing=True,
        field_sigma=8.0,
        field_source=(8.0, 2.0),
        field_frame="body_local",
        bond_signaling=True,
    )
    h_bl25, s_bl25 = _world_digest(w_bl25, 40)
    assert h_bl25 == _PRE_EDIT_18DF643_BODY_LOCAL_25_SHA256
    for k in _TACTILE_OPT_IN_KEYS:
        assert k not in s_bl25
    assert all("unbonded_repulsion_force" not in c for c in s_bl25["cells"])
    assert w_bl25._fast_physics_intervals == 40

    w_sec28 = BendingOrganismWorld(
        _part_a_dual_field_local_cppn(),
        seed=0,
        max_cells=16,
        field_sensing=True,
        field_sigma=7.0,
        field_source=(7.0, 0.0),
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=4.0,
        secondary_field_source=(4.0, 1.5),
    )
    h_sec28, s_sec28 = _world_digest(w_sec28, 40)
    assert h_sec28 == _PRE_EDIT_18DF643_SECONDARY_28_SHA256
    for k in _TACTILE_OPT_IN_KEYS:
        assert k not in s_sec28
    assert all("unbonded_repulsion_force" not in c for c in s_sec28["cells"])

    w_adh = BendingOrganismWorld(
        _part_a_check2_hybrid_cppn(),
        seed=0,
        max_cells=16,
        adhesion_config=AdhesionConfig(1.25, 4),
    )
    h_adh, s_adh = _world_digest(w_adh, 40)
    assert h_adh == _PRE_EDIT_18DF643_ADHESION_2D_SHA256
    for k in _TACTILE_OPT_IN_KEYS:
        assert k not in s_adh
    assert all("unbonded_repulsion_force" not in c for c in s_adh["cells"])


# ---------------------------------------------------------------------------
# 2. compute_repulsion_forces_arrays bit-identity & bonded exclusion
# ---------------------------------------------------------------------------


def test_repulsion_unbonded_out_bit_identical_and_bonded_zero():
    positions = np.array(
        [
            [0.0, 0.0],
            [0.92, 0.0],   # overlaps 0 (bonded)
            [0.65, 0.55],  # overlaps 0 (dist 0.851 < 0.95) & 1 (dist 0.613 < 0.95) (unbonded)
            [5.0, 5.0],    # isolated
        ],
        dtype=float,
    )
    radii = np.array([0.5, 0.5, 0.45, 0.45], dtype=float)
    f_ref = compute_repulsion_forces_arrays(positions, radii, stiffness=100.0)

    unbonded = np.zeros_like(positions)
    f_ext = compute_repulsion_forces_arrays(
        positions,
        radii,
        stiffness=100.0,
        bonded_pairs=frozenset({(0, 1)}),
        unbonded_out=unbonded,
    )
    assert f_ext.tobytes() == f_ref.tobytes()
    assert np.all(unbonded[3] == 0.0)
    assert float(np.linalg.norm(unbonded[0])) > 0.0
    assert float(np.linalg.norm(unbonded[2])) > 0.0
    # Newton 3rd law: sum of unbonded forces is 0.
    assert np.allclose(unbonded.sum(axis=0), np.zeros(2), atol=1e-13)

    # Bonded-only overlap yields strictly 0.0 in unbonded_out (no subtraction rounding noise).
    pos_bonded = np.array([[0.0, 0.0], [0.91, 0.0]], dtype=float)
    rad_bonded = np.array([0.5, 0.5], dtype=float)
    unbonded_only = np.zeros_like(pos_bonded)
    f_bonded = compute_repulsion_forces_arrays(
        pos_bonded,
        rad_bonded,
        stiffness=100.0,
        bonded_pairs=frozenset({(0, 1)}),
        unbonded_out=unbonded_only,
    )
    assert float(np.linalg.norm(f_bonded[0])) > 0.0
    assert np.array_equal(unbonded_only, np.zeros((2, 2), dtype=float))

    with pytest.raises(ValueError, match="unbonded_out"):
        compute_repulsion_forces_arrays(
            pos_bonded,
            rad_bonded,
            unbonded_out=np.zeros((3, 2), dtype=float),
        )


# ---------------------------------------------------------------------------
# 3. Analytic 2-particle passive bond stiffness & cell spring isolation
# ---------------------------------------------------------------------------


def test_passive_bond_stiffness_analytic_and_cell_spring_isolation():
    # Two stretched passive particles at rest_len = 0.90, current dist = 1.00 -> dx = 0.10.
    # Semi-implicit Euler (drag=0.20, v0=0, dt=0.01, m=1.0): F_spring = k * 0.10 -> dv = k * 0.10 * 0.01.
    for k_val in (30.0, 10.0):
        phys = InertialPhysicsConfig(
            dt=0.01, drag=0.20, spring_stiffness=17.5, max_cells=16
        )
        world = BendingOrganismWorld(
            _neutral_cppn(18),
            seed=0,
            max_cells=8,
            physics_config=phys,
            homogeneous_mode=True,
            physics_substeps_override=1,
        )
        p0 = PassiveParticle("obj-0", np.array([10.0, 0.0]), np.array([0.0, 0.0]), radius=0.45, mass=1.0, stiffness=k_val, max_strain=0.0)
        p1 = PassiveParticle("obj-1", np.array([11.0, 0.0]), np.array([0.0, 0.0]), radius=0.45, mass=1.0, stiffness=k_val, max_strain=0.0)
        world.set_passive_objects([p0, p1], [PhysicalBond("obj-0", "obj-1")])
        world.step()
        expected_vx = k_val * (1.0 - 0.90) * 0.01
        assert world._passive_particles[0].velocity[0] == pytest.approx(expected_vx, abs=1e-12)
        assert world._passive_particles[1].velocity[0] == pytest.approx(-expected_vx, abs=1e-12)

    # Verify a remote passive object does NOT alter cell bond stiffness when config.spring_stiffness != preset.stiffness (10.0).
    custom_k = 23.0
    phys_a = InertialPhysicsConfig(dt=0.01, drag=0.20, spring_stiffness=custom_k, max_cells=16)
    phys_b = InertialPhysicsConfig(dt=0.01, drag=0.20, spring_stiffness=custom_k, max_cells=16)

    def _two_cell_stretched(phys: InertialPhysicsConfig) -> BendingOrganismWorld:
        w = BendingOrganismWorld(
            _neutral_cppn(18),
            seed=0,
            max_cells=8,
            physics_config=phys,
            homogeneous_mode=True,
            physics_substeps_override=1,
        )
        c1 = w._new_cell(1, (1.15, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
        w.cells.append(c1)
        w.agent.cells.append(c1)
        w._next_birth_order = 2
        w.physics_solver = InertialPhysicsSolver(
            [PhysicalBond("cell-000000", "cell-000001")], config=phys
        )
        return w

    w_no_obj = _two_cell_stretched(phys_a)
    w_with_obj = _two_cell_stretched(phys_b)
    w_with_obj.set_passive_objects(
        [PassiveParticle("obj-far", np.array([25.0, 0.0]), np.array([0.0, 0.0]), stiffness=50.0)]
    )
    w_no_obj.step()
    w_with_obj.step()

    expected_cell_vx = custom_k * (1.15 - 1.0) * 0.01
    assert w_no_obj.cells[0].velocity[0] == pytest.approx(expected_cell_vx, abs=1e-12)
    assert w_with_obj.cells[0].velocity[0] == pytest.approx(expected_cell_vx, abs=1e-12)
    assert w_with_obj.cells[0].velocity.tobytes() == w_no_obj.cells[0].velocity.tobytes()


# ---------------------------------------------------------------------------
# 4. set_passive_objects preservation, re-invocation, atomicity, deep-copy, snapshot
# ---------------------------------------------------------------------------


def test_set_passive_objects_preserves_topology_is_atomic_and_deep_copies():
    phys = InertialPhysicsConfig(dt=0.01, max_cells=16)
    world = BendingOrganismWorld(
        _part_a_check2_hybrid_cppn(),
        seed=0,
        max_cells=12,
        physics_config=phys,
        adhesion_config=AdhesionConfig(1.25, 3),
    )
    for _ in range(25):
        world.step()
    orig_bonds = world.physics_solver.bonds
    orig_hinges = world.physics_solver.hinges
    orig_adhesion = world._adhesion_bonds
    orig_max_deg = world.physics_solver.max_bond_degree
    assert len(orig_hinges) > 0
    assert orig_max_deg == 3

    ext_pos = np.array([15.0, 0.0], dtype=float)
    ext_vel = np.array([0.0, 0.0], dtype=float)
    p0 = PassiveParticle("obj-0", ext_pos, ext_vel)
    p1 = PassiveParticle("obj-1", np.array([15.9, 0.0]), np.array([0.0, 0.0]))
    world.set_passive_objects([p0, p1], [PhysicalBond("obj-0", "obj-1")])

    # Deep copy prevents external mutation leakage.
    ext_pos[:] = np.array([-99.0, -99.0])
    p0.position[:] = np.array([42.0, 42.0])
    assert np.allclose(world._passive_particles[0].position, [15.0, 0.0])

    # Hinges, adhesion bonds, and max_bond_degree preserved.
    assert world.physics_solver.hinges == orig_hinges
    assert world._adhesion_bonds == orig_adhesion
    assert world.physics_solver.max_bond_degree == orig_max_deg
    assert PhysicalBond("obj-0", "obj-1") in world.physics_solver.bonds

    # snapshot()["bonds"] excludes passive bonds; passive keys present.
    snap = world.snapshot()
    assert snap["bonds"] == [[b.first, b.second] for b in orig_bonds]
    assert snap["passive_bonds"] == [["obj-0", "obj-1"]]
    assert [p["id"] for p in snap["passive_particles"]] == ["obj-0", "obj-1"]

    # Atomic rejection on invalid / overlapping placement leaves world untouched.
    saved_solver = world.physics_solver
    saved_passives = list(world._passive_particles)
    saved_pbonds = world._passive_bonds
    cell0_pos = world.cells[0].position.copy()
    with pytest.raises(PhysicsFailure):
        world.set_passive_objects(
            [PassiveParticle("bad-overlap", cell0_pos, np.array([0.0, 0.0]))]
        )
    assert world.physics_solver is saved_solver
    assert world._passive_particles == saved_passives
    assert world._passive_bonds == saved_pbonds

    # Invalid passive bond connecting a living cell is rejected atomically.
    with pytest.raises(ValueError, match="two passive particles"):
        world.set_passive_objects(
            [PassiveParticle("obj-x", np.array([20.0, 0.0]), np.array([0.0, 0.0]))],
            [PhysicalBond("obj-x", "cell-000000")],
        )
    assert world.physics_solver is saved_solver

    # Re-invocation cleanly replaces old passive particles & bonds.
    p2 = PassiveParticle("obj-new", np.array([20.0, 0.0]), np.array([0.0, 0.0]))
    world.set_passive_objects([p2], ())
    assert [p.id for p in world._passive_particles] == ["obj-new"]
    assert PhysicalBond("obj-0", "obj-1") not in world.physics_solver.bonds
    assert world.physics_solver.bonds == orig_bonds
    assert world.physics_solver.hinges == orig_hinges


# ---------------------------------------------------------------------------
# 5. Analytic 1-substep tactile test, single-cell body_local, 21-in & 28-in layouts
# ---------------------------------------------------------------------------


def test_analytic_tactile_vector_and_io_layouts():
    # World frame, 1 substep: cell at (0,0) r=0.5, passive at (0.93,0) r=0.45, k_rep=100, scale=2.0
    # Overlap = 0.95 - 0.93 = 0.02 -> F_on_cell = 100 * 0.02 * (-1, 0) = (-2.0, 0.0)
    # -> [tanh(1), -tanh(1), 0]
    phys = InertialPhysicsConfig(dt=0.01, repulsion_stiffness=100.0, max_cells=8)
    w_pure = BendingOrganismWorld(
        _neutral_cppn(21),
        seed=0,
        max_cells=4,
        physics_config=phys,
        physics_substeps_override=1,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="world",
    )
    assert w_pure._expected_io_shape == (21, 12)
    w_pure.set_passive_objects(
        [PassiveParticle("obj-0", np.array([0.93, 0.0]), np.array([0.0, 0.0]), radius=0.45)]
    )
    # Interval 0 (before any physics): tactile input is [0, 0, 0].
    assert np.array_equal(w_pure.inputs_for("cell-000000")[18:21], np.zeros(3))
    w_pure.step()
    t1 = w_pure.inputs_for("cell-000000")[18:21]
    assert np.allclose(t1, [math.tanh(1.0), -math.tanh(1.0), 0.0], atol=1e-12)

    # Single-cell body_local preserves magnitude while zeroing direction components.
    w_bl_single = BendingOrganismWorld(
        _neutral_cppn(21),
        seed=0,
        max_cells=4,
        physics_config=phys,
        physics_substeps_override=1,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    w_bl_single.set_passive_objects(
        [PassiveParticle("obj-0", np.array([0.93, 0.0]), np.array([0.0, 0.0]), radius=0.45)]
    )
    w_bl_single.step()
    t1_bl = w_bl_single.inputs_for("cell-000000")[18:21]
    assert np.allclose(t1_bl, [math.tanh(1.0), 0.0, 0.0], atol=1e-12)

    # Slice 12 config: field=True, signaling=True, secondary=False, tactile=True -> 28 inputs, tactile at [25:28].
    w_s12 = BendingOrganismWorld(
        _neutral_cppn(28),
        seed=0,
        max_cells=4,
        physics_config=phys,
        physics_substeps_override=1,
        field_sensing=True,
        field_source=(10.0, 0.0),
        field_frame="body_local",
        bond_signaling=True,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="world",
    )
    assert w_s12._expected_io_shape == (28, 12)
    w_s12.set_passive_objects(
        [PassiveParticle("obj-0", np.array([0.93, 0.0]), np.array([0.0, 0.0]), radius=0.45)]
    )
    w_s12.step()
    inp28 = w_s12.inputs_for("cell-000000")
    assert inp28.shape == (28,)
    assert np.allclose(inp28[25:28], [math.tanh(1.0), -math.tanh(1.0), 0.0], atol=1e-12)

    # Invalid opt-in kwargs & PassiveParticle validation.
    with pytest.raises(ValueError, match="tactile_frame"):
        BendingOrganismWorld(_neutral_cppn(18), tactile_frame="body_local")
    with pytest.raises(ValueError, match="zero_tactile_inputs"):
        BendingOrganismWorld(_neutral_cppn(18), zero_tactile_inputs=True)
    with pytest.raises(ValueError, match="invert_tactile_force"):
        BendingOrganismWorld(_neutral_cppn(18), invert_tactile_force=True)
    with pytest.raises(ValueError, match="tactile_force_scale"):
        BendingOrganismWorld(_neutral_cppn(21), tactile_sensing=True, tactile_force_scale=0.0)
    with pytest.raises(ValueError):
        PassiveParticle("", np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        PassiveParticle("p", [True, 0.0], [0.0, 0.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PassiveParticle("p", [0.0, 0.0], [0.0, 0.0], max_strain=1.0)


# ---------------------------------------------------------------------------
# 6. Bonded-only overlapping cells yield strictly 0.0 tactile input
# ---------------------------------------------------------------------------


def test_bonded_only_overlapping_cells_produce_strict_zero_tactile():
    phys = InertialPhysicsConfig(dt=0.01, repulsion_stiffness=100.0, max_cells=8)
    w = BendingOrganismWorld(
        _neutral_cppn(21),
        seed=0,
        max_cells=4,
        physics_config=phys,
        tactile_sensing=True,
        tactile_frame="world",
    )
    c1 = w._new_cell(1, (0.90, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w.cells.append(c1)
    w.agent.cells.append(c1)
    w._next_birth_order = 2
    w.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")], config=phys
    )
    w.step()
    assert np.array_equal(w.inputs_for("cell-000000")[18:21], np.zeros(3))
    assert np.array_equal(w.inputs_for("cell-000001")[18:21], np.zeros(3))
    snap = w.snapshot()
    for c_rec in snap["cells"]:
        assert c_rec["unbonded_repulsion_force"] == [0.0, 0.0]


# ---------------------------------------------------------------------------
# 7. Simultaneous contact + cell birth preserves tactile force on next interval
# ---------------------------------------------------------------------------


def test_simultaneous_contact_and_birth_preserves_tactile_force():
    phys = InertialPhysicsConfig(dt=0.01, repulsion_stiffness=100.0, max_cells=8)
    # Bud in +y direction while overlapping passive particle sits at (+0.92, 0).
    cppn = _constant_bud_cppn(21, dx=0.0, dy=1.0)
    w = BendingOrganismWorld(
        cppn,
        seed=0,
        max_cells=4,
        physics_config=phys,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="world",
    )
    w.set_passive_objects(
        [PassiveParticle("obj-0", np.array([0.92, 0.0]), np.array([0.0, 0.0]), radius=0.45)]
    )
    w.step()
    # Birth succeeded in the same interval as contact!
    assert len(w.cells) == 2
    # Parent retains exact non-zero tactile force despite solver replacement during _finish_birth.
    parent_tac = w.inputs_for("cell-000000")[18:21]
    assert parent_tac[0] > 0.1
    assert parent_tac[1] < -0.1
    # Newly born child defaults to strictly [0, 0, 0] until it experiences physics next interval.
    child_tac = w.inputs_for("cell-000001")[18:21]
    assert np.array_equal(child_tac, np.zeros(3))
    snap = w.snapshot()
    by_id = {c["id"]: c for c in snap["cells"]}
    assert by_id["cell-000001"]["unbonded_repulsion_force"] == [0.0, 0.0]
    assert by_id["cell-000000"]["unbonded_repulsion_force"][0] < -0.1


# ---------------------------------------------------------------------------
# 8. Batch vs non-batch IEEE-754 bit-exact equality (>=2 simultaneous contacts)
#    AND unbonded_force_sum ON vs OFF state bit-exactness
# ---------------------------------------------------------------------------


def test_batch_vs_nonbatch_bit_exact_with_multiple_contacts_and_tactile_noninterference():
    def _make_world(tactile: bool, force_nonbatch: bool) -> BendingOrganismWorld:
        phys = InertialPhysicsConfig(
            dt=0.01,
            drag=0.20,
            bond_normal_drag=6.0,
            repulsion_stiffness=100.0,
            max_overlap=0.35,
            max_cells=16,
        )
        in_sz = 21 if tactile else 18
        w = BendingOrganismWorld(
            _neutral_cppn(in_sz),
            seed=0,
            max_cells=8,
            physics_config=phys,
            homogeneous_mode=True,
            tactile_sensing=tactile,
            tactile_force_scale=2.0,
            tactile_frame="body_local" if tactile else "world",
        )
        c1 = w._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
        w.cells.append(c1)
        w.agent.cells.append(c1)
        w._next_birth_order = 2
        w.physics_solver = InertialPhysicsSolver(
            [PhysicalBond("cell-000000", "cell-000001")], config=phys
        )
        # Place TWO passive particles simultaneously overlapping cell-000000 from different angles!
        p0 = PassiveParticle("obj-0", np.array([-0.89, 0.15]), np.array([0.4, -0.1]), radius=0.45)
        p1 = PassiveParticle("obj-1", np.array([-0.15, -0.89]), np.array([0.1, 0.4]), radius=0.45)
        w.set_passive_objects([p0, p1], [PhysicalBond("obj-0", "obj-1")])
        if force_nonbatch:
            orig_step = w.physics_solver.step
            w.physics_solver.step = lambda *a, **kw: orig_step(*a, **kw)  # type: ignore[method-assign]
            assert not w._can_batch_physics()
        else:
            assert w._can_batch_physics()
        return w

    w_batch = _make_world(tactile=True, force_nonbatch=False)
    w_nonbatch = _make_world(tactile=True, force_nonbatch=True)
    w_off = _make_world(tactile=False, force_nonbatch=False)

    saw_multi_contact = False
    for step_idx in range(5):
        w_batch.step()
        w_nonbatch.step()
        w_off.step()
        # Verify exact IEEE-754 bit equality on EVERY interval (including step 0 with 2 simultaneous contacts).
        for cb, cnb in zip(w_batch.cells, w_nonbatch.cells):
            assert cb.position.tobytes() == cnb.position.tobytes()
            assert cb.velocity.tobytes() == cnb.velocity.tobytes()
            assert w_batch._last_unbonded_repulsion[cb.id].tobytes() == (
                w_nonbatch._last_unbonded_repulsion[cnb.id].tobytes()
            )
            assert w_batch.inputs_for(cb.id).tobytes() == w_nonbatch.inputs_for(cnb.id).tobytes()
        for pb, pnb in zip(w_batch._passive_particles, w_nonbatch._passive_particles):
            assert pb.position.tobytes() == pnb.position.tobytes()
            assert pb.velocity.tobytes() == pnb.velocity.tobytes()
        if step_idx == 0:
            # Both obj-0 and obj-1 initially overlap cell-000000 -> non-zero x AND y tactile force!
            f0 = w_batch._last_unbonded_repulsion["cell-000000"]
            assert abs(float(f0[0])) > 0.1 and abs(float(f0[1])) > 0.1
            saw_multi_contact = True

    assert saw_multi_contact
    assert w_batch._fast_physics_intervals == 5
    assert w_nonbatch._fast_physics_intervals == 0

    # Tactile ON vs OFF (neutral CPPN): bit-identical physics positions & velocities.
    for cb, coff in zip(w_batch.cells, w_off.cells):
        assert cb.position.tobytes() == coff.position.tobytes()
        assert cb.velocity.tobytes() == coff.velocity.tobytes()
    for pb, poff in zip(w_batch._passive_particles, w_off._passive_particles):
        assert pb.position.tobytes() == poff.position.tobytes()
        assert pb.velocity.tobytes() == poff.velocity.tobytes()


# ---------------------------------------------------------------------------
# 9. tactile_frame="body_local" 90-deg rotation invariance, zero & invert
# ---------------------------------------------------------------------------


def test_tactile_body_local_90deg_rotation_invariance_zero_and_invert():
    def _rot90(v: tuple[float, float]) -> tuple[float, float]:
        return (-v[1], v[0])

    def _build(rot: bool, *, zero: bool = False, inv: bool = False) -> BendingOrganismWorld:
        phys = InertialPhysicsConfig(dt=0.01, repulsion_stiffness=100.0, max_cells=8)
        w = BendingOrganismWorld(
            _neutral_cppn(21),
            seed=0,
            max_cells=4,
            physics_config=phys,
            physics_substeps_override=1,
            tactile_sensing=True,
            tactile_force_scale=2.0,
            tactile_frame="body_local",
            zero_tactile_inputs=zero,
            invert_tactile_force=inv,
        )
        p_c1 = _rot90((1.0, 0.0)) if rot else (1.0, 0.0)
        c1 = w._new_cell(1, p_c1, (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
        w.cells.append(c1)
        w.agent.cells.append(c1)
        w._next_birth_order = 2
        w.physics_solver = InertialPhysicsSolver(
            [PhysicalBond("cell-000000", "cell-000001")], config=phys
        )
        p_obj = _rot90((0.50, 0.78)) if rot else (0.50, 0.78)
        w.set_passive_objects(
            [PassiveParticle("obj-0", np.array(p_obj), np.array([0.0, 0.0]), radius=0.45)]
        )
        w.step()
        return w

    w0 = _build(rot=False)
    w90 = _build(rot=True)
    t0_c0 = w0.inputs_for("cell-000000")[18:21]
    t90_c0 = w90.inputs_for("cell-000000")[18:21]
    assert t0_c0[0] > 0.1
    assert abs(t0_c0[1]) > 0.05 and abs(t0_c0[2]) > 0.05
    assert np.allclose(t0_c0, t90_c0, atol=1e-12)

    w_zero = _build(rot=False, zero=True)
    assert np.array_equal(w_zero.inputs_for("cell-000000")[18:21], np.zeros(3))

    w_inv = _build(rot=False, inv=True)
    t_inv = w_inv.inputs_for("cell-000000")[18:21]
    assert t_inv[0] == pytest.approx(t0_c0[0], abs=1e-15)
    assert t_inv[1] == pytest.approx(-t0_c0[1], abs=1e-15)
    assert t_inv[2] == pytest.approx(-t0_c0[2], abs=1e-15)


# ---------------------------------------------------------------------------
# 10. Forced-contact isotropic total-system COM conservation
# ---------------------------------------------------------------------------


def test_forced_contact_isotropic_total_system_com_conservation():
    phys = InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        bond_normal_drag=0.0,
        quadratic_drag=0.0,
        repulsion_stiffness=100.0,
        max_overlap=0.35,
        max_cells=16,
    )
    # Two-cell contracting body colliding immediately with a passive particle (equal mass=1.0).
    cppn = _constant_bud_cppn(21, dx=0.0, dy=0.0, contraction=0.8)
    out_ids = cppn.output_ids
    # Replace bud_gate bias to 0 so no births occur; keep contraction active.
    nodes = tuple(
        NodeGene(n.id, n.activation, 0.0 if n.id == out_ids[4] else n.bias)
        for n in cppn.nodes
    )
    act_cppn = CPPNGenome(21, 12, nodes, (), out_ids)

    w = BendingOrganismWorld(
        act_cppn,
        seed=0,
        max_cells=8,
        physics_config=phys,
        homogeneous_mode=True,
        tactile_sensing=True,
        tactile_frame="world",
    )
    c1 = w._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w.cells.append(c1)
    w.agent.cells.append(c1)
    w._next_birth_order = 2
    w.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")], config=phys
    )
    # Initial overlap with cell-000001 at (1.0, 0) -> passive at (1.90, 0.05) (dist ~ 0.901 < 0.95)
    p0 = PassiveParticle("obj-0", np.array([1.90, 0.05]), np.array([0.0, 0.0]), radius=0.45, mass=1.0)
    w.set_passive_objects([p0], ())

    def _sys_com() -> np.ndarray:
        parts = w._physics_particles()
        m_tot = sum(p.mass for p in parts)
        return sum(p.mass * np.asarray(p.position, dtype=float) for p in parts) / m_tot

    com0 = _sys_com()
    saw_contact = False
    for _ in range(30):
        w.step()
        if any(float(np.linalg.norm(v)) > 0.0 for v in w._last_unbonded_repulsion.values()):
            saw_contact = True
        com_now = _sys_com()
        assert float(np.linalg.norm(com_now - com0)) <= 1e-12
    assert saw_contact
    # Passive object actually moved while total COM stayed invariant!
    assert float(np.linalg.norm(w._passive_particles[0].position - np.array([1.90, 0.05]))) > 1e-3


# ---------------------------------------------------------------------------
# 11. reserve_birth capacity guards (world max_cells AND solver config.max_cells)
# ---------------------------------------------------------------------------


def test_reserve_birth_world_and_solver_capacity_guards():
    # (a) World max_cells=16 cap with solver max_cells=32 under constant branching budding.
    phys32 = InertialPhysicsConfig(dt=0.01, max_cells=32)
    w16 = BendingOrganismWorld(
        _branching_bud_cppn(18),
        seed=0,
        max_cells=16,
        physics_config=phys32,
        homogeneous_mode=True,
    )
    for _ in range(25):
        w16.step()
    assert len(w16.cells) == 16
    assert any(
        ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "cell_limit"
        for ev in w16.events
    )

    # (b) Solver config.max_cells=6 with world max_cells=6 and 3 passive particles:
    # starts with 1 cell + 3 passive = 4; exact boundary allows up to 3 cells (+ 3 passive = 6),
    # and rejects the 4th cell cleanly via reserve_birth (cell_limit), never crashing solver.inspect!
    phys6 = InertialPhysicsConfig(dt=0.01, max_cells=6)
    w_cap = BendingOrganismWorld(
        _branching_bud_cppn(18),
        seed=0,
        max_cells=6,
        physics_config=phys6,
        homogeneous_mode=True,
    )
    passives = [
        PassiveParticle(f"obj-{k}", np.array([20.0 + k * 2.0, 0.0]), np.array([0.0, 0.0]))
        for k in range(3)
    ]
    w_cap.set_passive_objects(passives, ())
    for _ in range(15):
        w_cap.step()
    assert len(w_cap.cells) == 3
    assert len(w_cap._physics_particles()) == 6
    assert any(
        ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "cell_limit"
        for ev in w_cap.events
    )
