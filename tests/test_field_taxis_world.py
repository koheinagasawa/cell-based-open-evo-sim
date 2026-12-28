"""Deterministic tests for Slice 7 opt-in FieldChannel sensing and bonded-neighbor State signaling."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from experiments.body_observation.neat_adhesion_evolution import (
    _part_a_check2_hybrid_cppn,
)
from simulation.bending_organism import AdhesionConfig, BendingOrganismWorld
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.physics.inertial import InertialPhysicsSolver, PhysicalBond

# Captured on unmodified HEAD a6f310022cccd4e7469c40b65e6786c4c93daef4 BEFORE any Slice 7 edits.
_PRE_EDIT_GOLDEN_TREE_SHA256 = (
    "208fa3dd6f2b234c9fab473e17a6a3463131e4ca84c1ed468517d7e94e3c6ac1"
)
_PRE_EDIT_GOLDEN_ADHESION_SHA256 = (
    "cc4642fe05ae1f72da2227f1931778c4c3c07d6901bba1bd89dd8c5c95bda9ac"
)


def _neutral_cppn(input_size: int, output_size: int = 12) -> CPPNGenome:
    out_ids = tuple(range(input_size, input_size + output_size))
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in out_ids)
    return CPPNGenome(input_size, output_size, nodes, (), out_ids)


def _world_golden_digest(adhesion_config: AdhesionConfig | None) -> tuple[str, dict]:
    cppn = _part_a_check2_hybrid_cppn()
    world = BendingOrganismWorld(
        cppn, seed=0, max_cells=16, adhesion_config=adhesion_config
    )
    for _ in range(40):
        world.step()
    snap = world.snapshot()
    inps = {
        c.id: world.inputs_for(c.id).tolist()
        for c in sorted(world.cells, key=lambda c: c.birth_order)
    }
    payload = {"snapshot": snap, "events": world.events, "inputs": inps}
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), snap


def test_pre_edit_head_golden_sha256_tree_and_adhesion():
    tree_hash, tree_snap = _world_golden_digest(None)
    assert tree_hash == _PRE_EDIT_GOLDEN_TREE_SHA256
    for opt_in_key in (
        "field_sensing",
        "field_sigma",
        "field_source",
        "zero_field_inputs",
        "invert_field_gradient",
        "bond_signaling",
        "zero_bond_signals",
    ):
        assert opt_in_key not in tree_snap

    adh_hash, adh_snap = _world_golden_digest(AdhesionConfig(1.25))
    assert adh_hash == _PRE_EDIT_GOLDEN_ADHESION_SHA256
    for opt_in_key in (
        "field_sensing",
        "field_sigma",
        "field_source",
        "zero_field_inputs",
        "invert_field_gradient",
        "bond_signaling",
        "zero_bond_signals",
    ):
        assert opt_in_key not in adh_snap


@pytest.mark.parametrize(
    ("field_sensing", "bond_signaling", "expected_in"),
    [
        (False, False, 18),
        (True, False, 21),
        (False, True, 22),
        (True, True, 25),
    ],
)
def test_all_four_io_configs_and_input_ordering(
    field_sensing: bool, bond_signaling: bool, expected_in: int
):
    world = BendingOrganismWorld(
        _neutral_cppn(expected_in),
        seed=0,
        field_sensing=field_sensing,
        field_source=(8.0, 0.0) if field_sensing else None,
        bond_signaling=bond_signaling,
    )
    assert world._expected_io_shape == (expected_in, 12)
    # Add a second bonded cell with known state[2] to verify exact slice positions.
    c1 = world._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    c1.state[2] = 0.5
    world.cells.append(c1)
    world.agent.cells.append(c1)
    world._next_birth_order = 2
    world.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=world.physics_solver.config,
    )

    inp = world.inputs_for("cell-000000")
    assert inp.shape == (expected_in,)
    # Base 18 always first: dev_pos(2) + state(4) + rel(8) + mask(4)
    assert np.allclose(inp[:6], np.zeros(6))
    assert np.allclose(inp[6:8], np.array([1.0, 0.0]))
    assert np.allclose(inp[14:18], np.array([1.0, 0.0, 0.0, 0.0]))

    offset = 18
    if field_sensing:
        expected_k = math.exp(-0.5)
        assert np.allclose(
            inp[offset : offset + 3],
            np.array([expected_k, expected_k, 0.0]),
            atol=1e-12,
        )
        offset += 3
    if bond_signaling:
        assert np.allclose(
            inp[offset : offset + 4],
            np.array([math.tanh(0.5), 0.0, 0.0, 0.0]),
            atol=1e-12,
        )
        offset += 4
    assert offset == expected_in

    snap = world.snapshot()
    if field_sensing or bond_signaling:
        assert snap["field_sensing"] is field_sensing
        assert snap["field_sigma"] == 8.0
        assert snap["field_source"] == ([8.0, 0.0] if field_sensing else None)
        assert snap["zero_field_inputs"] is False
        assert snap["invert_field_gradient"] is False
        assert snap["bond_signaling"] is bond_signaling
        assert snap["zero_bond_signals"] is False
    else:
        assert "field_sensing" not in snap
        assert "bond_signaling" not in snap

    # Mismatched CPPN input size is rejected explicitly.
    wrong_in = 18 if expected_in != 18 else 25
    with pytest.raises(ValueError, match="inputs"):
        BendingOrganismWorld(
            _neutral_cppn(wrong_in),
            field_sensing=field_sensing,
            bond_signaling=bond_signaling,
        )


def test_field_channel_numeric_table_and_gradient_inversion():
    world = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=(8.0, 0.0),
    )
    # Seed cell at (0, 0): source (8, 0), sigma=8, amp=1.0 -> (0.606531, +0.606531, 0.0)
    f0 = world.inputs_for("cell-000000")[18:21]
    e_half = math.exp(-0.5)
    assert np.allclose(f0, [e_half, e_half, 0.0], atol=1e-12)
    assert np.allclose(f0, [0.606531, 0.606531, 0.0], atol=1e-6)

    # Move cell to (0, 8): -> (0.367879, +0.367879, -0.367879)
    world.cells[0].position = np.array([0.0, 8.0], dtype=float)
    f1 = world.inputs_for("cell-000000")[18:21]
    e_one = math.exp(-1.0)
    assert np.allclose(f1, [e_one, e_one, -e_one], atol=1e-12)
    assert np.allclose(f1, [0.367879, 0.367879, -0.367879], atol=1e-6)

    # invert_field_gradient=True flips ONLY (gx, gy), preserving val.
    inv_world = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=(8.0, 0.0),
        invert_field_gradient=True,
    )
    inv_world.cells[0].position = np.array([0.0, 8.0], dtype=float)
    f_inv = inv_world.inputs_for("cell-000000")[18:21]
    assert np.allclose(f_inv, [e_one, -e_one, e_one], atol=1e-12)

    # zero_field_inputs=True zeroes all 3 field inputs even with an active source.
    zero_world = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=(8.0, 0.0),
        zero_field_inputs=True,
    )
    assert np.array_equal(zero_world.inputs_for("cell-000000")[18:21], np.zeros(3))

    # field_source=None emits zeros until set_field_source activates a beacon.
    off_world = BendingOrganismWorld(
        _neutral_cppn(21), field_sensing=True, field_sigma=8.0, field_source=None
    )
    assert np.array_equal(off_world.inputs_for("cell-000000")[18:21], np.zeros(3))
    off_world.set_field_source((8.0, 0.0))
    assert np.allclose(
        off_world.inputs_for("cell-000000")[18:21], [e_half, e_half, 0.0], atol=1e-12
    )
    off_world.set_field_source(None)
    assert np.array_equal(off_world.inputs_for("cell-000000")[18:21], np.zeros(3))


def test_field_and_signaling_validation_and_branch_isolation():
    # Non-boolean flags rejected strictly.
    for kw in (
        "field_sensing",
        "zero_field_inputs",
        "invert_field_gradient",
        "bond_signaling",
        "zero_bond_signals",
    ):
        with pytest.raises(ValueError, match=kw):
            BendingOrganismWorld(_neutral_cppn(18), **{kw: 1})  # type: ignore[arg-type]

    # Invalid field_sigma rejected (<= 0, NaN, inf, bool).
    for bad_sigma in (0.0, -1.5, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="field_sigma"):
            BendingOrganismWorld(
                _neutral_cppn(21), field_sensing=True, field_sigma=bad_sigma  # type: ignore[arg-type]
            )

    # Coupling constraints enforced before super().__init__.
    with pytest.raises(ValueError, match="field_sensing"):
        BendingOrganismWorld(_neutral_cppn(18), zero_field_inputs=True)
    with pytest.raises(ValueError, match="field_sensing"):
        BendingOrganismWorld(_neutral_cppn(18), invert_field_gradient=True)
    with pytest.raises(ValueError, match="field_sensing"):
        BendingOrganismWorld(_neutral_cppn(18), field_source=(8.0, 0.0))
    with pytest.raises(ValueError, match="bond_signaling"):
        BendingOrganismWorld(_neutral_cppn(18), zero_bond_signals=True)

    # set_field_source rejected when field_sensing is False.
    w_off = BendingOrganismWorld(_neutral_cppn(18))
    with pytest.raises(ValueError, match="field_sensing"):
        w_off.set_field_source((8.0, 0.0))
    with pytest.raises(ValueError, match="field_sensing"):
        w_off.set_field_source(None)

    # set_field_source rejects malformed coordinates and preserves previous valid source.
    w_on = BendingOrganismWorld(
        _neutral_cppn(21), field_sensing=True, field_source=(8.0, 0.0)
    )
    for bad_pos in (
        (1.0,),
        (1.0, 2.0, 3.0),
        np.array([[1.0, 2.0]]),
        "80",
        (float("nan"), 0.0),
        (0.0, float("inf")),
        (0.0, float("-inf")),
        (True, 0.0),
        (0.0, False),
        np.array([True, False]),
        42,
    ):
        with pytest.raises(ValueError, match="field_source"):
            w_on.set_field_source(bad_pos)  # type: ignore[arg-type]
    assert w_on.snapshot()["field_source"] == [8.0, 0.0]

    # Branch isolation: mutating one world's field source does not affect another.
    w_a = BendingOrganismWorld(
        _neutral_cppn(21), field_sensing=True, field_source=(8.0, 0.0)
    )
    w_b = BendingOrganismWorld(
        _neutral_cppn(21), field_sensing=True, field_source=(8.0, 0.0)
    )
    before_b = w_b.inputs_for("cell-000000").copy()
    w_a.set_field_source((-8.0, 0.0))
    assert not np.allclose(w_a.inputs_for("cell-000000"), w_b.inputs_for("cell-000000"))
    assert np.array_equal(w_b.inputs_for("cell-000000"), before_b)


def test_bond_signaling_one_step_lag_and_three_cell_chain_ordering():
    # Constant state[2] = 0.75 CPPN (22 inputs: base 18 + bond_signals 4), copying slot-0 signal to state[3].
    out_ids = tuple(range(22, 34))
    nodes = [NodeGene(nid, "identity", 0.0) for nid in out_ids]
    nodes[2] = NodeGene(24, "identity", 0.75)  # state[2] output = 0.75
    conns = (ConnectionGene(18, 25, 1.0),)  # slot-0 bond signal -> state[3]
    cppn = CPPNGenome(22, 12, tuple(nodes), conns, out_ids)

    world = BendingOrganismWorld(cppn, seed=0, drive_off=True, bond_signaling=True)
    c1 = world._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    world.cells.append(c1)
    world.agent.cells.append(c1)
    world._next_birth_order = 2
    world.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=world.physics_solver.config,
    )

    # Interval 0: both cells start with state[2] == 0.0, so both read 0.0 during step 0.
    world.step()
    for cell in world.cells:
        assert math.isclose(float(cell.state[2]), 0.75, abs_tol=1e-12)
        assert math.isclose(float(cell.state[3]), 0.0, abs_tol=1e-12)

    # Interval 1: both cells now read tanh(0.75) synchronously from previous interval.
    world.step()
    for cell in world.cells:
        assert math.isclose(float(cell.state[3]), math.tanh(0.75), abs_tol=1e-12)

    # 3-cell chain c0 - c1 - c2 with state[2] = 0.1, 0.2, 0.3 -> c1 reads [tanh(0.1), tanh(0.3), 0, 0].
    w3 = BendingOrganismWorld(_neutral_cppn(22), seed=0, drive_off=True, bond_signaling=True)
    c1_3 = w3._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    c2_3 = w3._new_cell(2, (2.0, 0.0), (2.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w3.cells[0].state[2] = 0.1
    c1_3.state[2] = 0.2
    c2_3.state[2] = 0.3
    w3.cells.extend([c1_3, c2_3])
    w3.agent.cells.extend([c1_3, c2_3])
    w3._next_birth_order = 3
    w3.physics_solver = InertialPhysicsSolver(
        [
            PhysicalBond("cell-000000", "cell-000001"),
            PhysicalBond("cell-000001", "cell-000002"),
        ],
        config=w3.physics_solver.config,
    )
    mid_sigs = w3.inputs_for("cell-000001")[18:22]
    assert np.allclose(
        mid_sigs, [math.tanh(0.1), math.tanh(0.3), 0.0, 0.0], atol=1e-12
    )

    # zero_bond_signals=True zeroes all 4 slots while keeping the 22-input layout.
    w3_zero = BendingOrganismWorld(
        _neutral_cppn(22),
        seed=0,
        drive_off=True,
        bond_signaling=True,
        zero_bond_signals=True,
    )
    c1_z = w3_zero._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    c1_z.state[2] = 0.9
    w3_zero.cells.append(c1_z)
    w3_zero.agent.cells.append(c1_z)
    w3_zero._next_birth_order = 2
    w3_zero.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w3_zero.physics_solver.config,
    )
    assert np.array_equal(w3_zero.inputs_for("cell-000000")[18:22], np.zeros(4))
