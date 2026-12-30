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
from experiments.body_observation.neat_taxis_evolution import (
    _part_a_steering_cppn,
)
from simulation.bending_organism import AdhesionConfig, BendingOrganismWorld
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.fields import FieldChannel
from simulation.physics.inertial import InertialPhysicsSolver, PhysicalBond

# Captured on unmodified HEAD a6f310022cccd4e7469c40b65e6786c4c93daef4 BEFORE any Slice 7 edits.
_PRE_EDIT_GOLDEN_TREE_SHA256 = (
    "208fa3dd6f2b234c9fab473e17a6a3463131e4ca84c1ed468517d7e94e3c6ac1"
)
_PRE_EDIT_GOLDEN_ADHESION_SHA256 = (
    "cc4642fe05ae1f72da2227f1931778c4c3c07d6901bba1bd89dd8c5c95bda9ac"
)
# Captured on unmodified HEAD df76a88 BEFORE any Slice 10 field_frame edits.
_PRE_EDIT_GOLDEN_ACTIVE_FIELD_25_SHA256 = (
    "932822fff003542e2cd79461df3b06b034438b7bb69ae2957a5dc5c6c4468a73"
)
_PRE_EDIT_GOLDEN_ACTIVE_FIELD_25_INV_SHA256 = (
    "3c4e2380f0944d6fae180aa7a67805d04d1ba5a0044538a25d4143753d85c5de"
)
# Captured on unmodified HEAD 5a7fc5d BEFORE any Slice 11 secondary_field_sensing edits.
_PRE_EDIT_GOLDEN_BODY_LOCAL_25_SHA256 = (
    "66bc6040faa77d4c31871bdf7ef195a97c4498b0cd4dfe7921da511424d52040"
)
_PRE_EDIT_GOLDEN_BODY_LOCAL_25_INV_SHA256 = (
    "97ccf4bf174a8169ccddbb7b1b41eb9d57072e7a061c858673ed3f64a7b141f8"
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


def _active_field_25_golden_digest(
    *, invert_field_gradient: bool, field_frame: str = "world"
) -> tuple[str, dict]:
    cppn = _part_a_steering_cppn()
    world = BendingOrganismWorld(
        cppn,
        seed=0,
        max_cells=16,
        field_sensing=True,
        bond_signaling=True,
        field_frame=field_frame,  # type: ignore[arg-type]
        field_source=(8.0, 0.0),
        invert_field_gradient=invert_field_gradient,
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


def test_pre_edit_head_active_field_25_golden_sha256():
    norm_hash, norm_snap = _active_field_25_golden_digest(invert_field_gradient=False)
    assert len(norm_snap["cells"]) == 5
    assert "field_frame" not in norm_snap
    assert "secondary_field_sensing" not in norm_snap
    assert norm_hash == _PRE_EDIT_GOLDEN_ACTIVE_FIELD_25_SHA256

    inv_hash, inv_snap = _active_field_25_golden_digest(invert_field_gradient=True)
    assert len(inv_snap["cells"]) == 5
    assert "field_frame" not in inv_snap
    assert "secondary_field_sensing" not in inv_snap
    assert inv_hash == _PRE_EDIT_GOLDEN_ACTIVE_FIELD_25_INV_SHA256


def test_pre_edit_head_body_local_25_golden_sha256():
    norm_hash, norm_snap = _active_field_25_golden_digest(
        invert_field_gradient=False, field_frame="body_local"
    )
    assert len(norm_snap["cells"]) == 5
    assert norm_snap["field_frame"] == "body_local"
    for sec_key in (
        "secondary_field_sensing",
        "secondary_field_sigma",
        "secondary_field_source",
        "zero_secondary_field_inputs",
        "invert_secondary_field_gradient",
    ):
        assert sec_key not in norm_snap
    assert norm_hash == _PRE_EDIT_GOLDEN_BODY_LOCAL_25_SHA256

    inv_hash, inv_snap = _active_field_25_golden_digest(
        invert_field_gradient=True, field_frame="body_local"
    )
    assert len(inv_snap["cells"]) == 5
    assert inv_snap["field_frame"] == "body_local"
    assert "secondary_field_sensing" not in inv_snap
    assert inv_hash == _PRE_EDIT_GOLDEN_BODY_LOCAL_25_INV_SHA256


def test_field_frame_validation_and_snapshot_contract():
    # Invalid field_frame values are rejected explicitly.
    for bad_frame in ("local", "BODY_LOCAL", "", None, 0, True):
        with pytest.raises(ValueError, match="field_frame"):
            BendingOrganismWorld(
                _neutral_cppn(21),
                field_sensing=True,
                field_frame=bad_frame,  # type: ignore[arg-type]
            )

    # body_local requires field_sensing=True.
    with pytest.raises(ValueError, match="field_frame"):
        BendingOrganismWorld(
            _neutral_cppn(18),
            field_sensing=False,
            field_frame="body_local",
        )

    # Default and explicit world mode MUST omit "field_frame" from snapshot().
    w_default = BendingOrganismWorld(
        _neutral_cppn(25),
        field_sensing=True,
        bond_signaling=True,
        field_source=(8.0, 0.0),
    )
    assert w_default.field_frame == "world"
    assert "field_frame" not in w_default.snapshot()

    w_world = BendingOrganismWorld(
        _neutral_cppn(25),
        field_sensing=True,
        bond_signaling=True,
        field_source=(8.0, 0.0),
        field_frame="world",
    )
    assert w_world.field_frame == "world"
    assert "field_frame" not in w_world.snapshot()

    # body_local records "field_frame": "body_local" in snapshot().
    w_local = BendingOrganismWorld(
        _neutral_cppn(25),
        field_sensing=True,
        bond_signaling=True,
        field_source=(8.0, 0.0),
        field_frame="body_local",
    )
    assert w_local.field_frame == "body_local"
    assert w_local.snapshot()["field_frame"] == "body_local"


def test_body_local_single_cell_and_degenerate_bond():
    # Single cell (0 neighbors) has no bond polarity -> (val, 0.0, 0.0), zero IndexError.
    w_single = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=(0.0, 8.0),
        field_frame="body_local",
    )
    inp_single = w_single.inputs_for("cell-000000")[18:21]
    assert np.allclose(inp_single, [math.exp(-0.5), 0.0, 0.0], atol=1e-12)

    # Degenerate overlapping bond (length <= 1e-12) -> (val, 0.0, 0.0), zero ZeroDivisionError.
    w_deg = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=(0.0, 8.0),
        field_frame="body_local",
    )
    c1 = w_deg._new_cell(1, (0.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w_deg.cells.append(c1)
    w_deg.agent.cells.append(c1)
    w_deg._next_birth_order = 2
    w_deg.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_deg.physics_solver.config,
    )
    assert np.allclose(
        w_deg.inputs_for("cell-000000")[18:21], [math.exp(-0.5), 0.0, 0.0], atol=1e-12
    )
    assert np.allclose(
        w_deg.inputs_for("cell-000001")[18:21], [math.exp(-0.5), 0.0, 0.0], atol=1e-12
    )


def _build_manual_multicell_world(
    positions: list[tuple[float, float]],
    bonds: list[tuple[int, int]],
    *,
    field_source: tuple[float, float],
    field_frame: str,
    invert_field_gradient: bool = False,
) -> BendingOrganismWorld:
    w = BendingOrganismWorld(
        _neutral_cppn(21),
        field_sensing=True,
        field_sigma=8.0,
        field_source=field_source,
        field_frame=field_frame,  # type: ignore[arg-type]
        invert_field_gradient=invert_field_gradient,
    )
    w.cells[0].position = np.array(positions[0], dtype=float)
    for idx in range(1, len(positions)):
        c = w._new_cell(
            idx, positions[idx], (float(idx), 0.0), 30.0, (0.0, 0.0), profile=0
        )
        w.cells.append(c)
        w.agent.cells.append(c)
    w._next_birth_order = len(positions)
    w.physics_solver = InertialPhysicsSolver(
        [PhysicalBond(f"cell-{u:06d}", f"cell-{v:06d}") for u, v in bonds],
        config=w.physics_solver.config,
    )
    return w


def test_body_local_exact_numeric_table_rotation_lshape_chain_and_inversion():
    # Closed-form expected values for sigma=8.0, amp=1.0, source (0, 8):
    k0 = math.exp(-0.5)
    k1 = math.exp(-65.0 / 128.0)
    exp_c0_grad = np.array([0.0, k0], dtype=float)
    exp_c1_grad = np.array([k1 / 8.0, -k1], dtype=float)

    # 1. 2-cell (0,0),(1,0), source (0,8): root c0 faces +x (tail-ward), c1 faces -x (head-ward).
    w2 = _build_manual_multicell_world(
        [(0.0, 0.0), (1.0, 0.0)],
        [(0, 1)],
        field_source=(0.0, 8.0),
        field_frame="body_local",
    )
    c0_f = w2.inputs_for("cell-000000")[18:21]
    c1_f = w2.inputs_for("cell-000001")[18:21]
    assert np.allclose(c0_f, [k0, 0.0, k0], atol=1e-12)
    assert np.allclose(c0_f[1:], [0.0, +0.606531], atol=1e-6)
    assert np.allclose(c1_f, [k1, k1 / 8.0, -k1], atol=1e-12)
    assert np.allclose(c1_f[1:], [+0.075226, -0.601811], atol=1e-6)

    # 2. Rotate BOTH cells AND source +90 deg: (0,0),(0,1), source (-8,0).
    # body_local MUST match exact values above; world MUST differ!
    w2_rot_local = _build_manual_multicell_world(
        [(0.0, 0.0), (0.0, 1.0)],
        [(0, 1)],
        field_source=(-8.0, 0.0),
        field_frame="body_local",
    )
    assert np.allclose(
        w2_rot_local.inputs_for("cell-000000")[19:21], exp_c0_grad, atol=1e-12
    )
    assert np.allclose(
        w2_rot_local.inputs_for("cell-000001")[19:21], exp_c1_grad, atol=1e-12
    )

    w2_orig_world = _build_manual_multicell_world(
        [(0.0, 0.0), (1.0, 0.0)],
        [(0, 1)],
        field_source=(0.0, 8.0),
        field_frame="world",
    )
    w2_rot_world = _build_manual_multicell_world(
        [(0.0, 0.0), (0.0, 1.0)],
        [(0, 1)],
        field_source=(-8.0, 0.0),
        field_frame="world",
    )
    assert not np.allclose(
        w2_orig_world.inputs_for("cell-000000")[19:21],
        w2_rot_world.inputs_for("cell-000000")[19:21],
        atol=1e-2,
    )
    assert not np.allclose(
        w2_orig_world.inputs_for("cell-000001")[19:21],
        w2_rot_world.inputs_for("cell-000001")[19:21],
        atol=1e-2,
    )

    # 3. 3-cell L-shape (0,0),(1,0),(1,1), source (0,8):
    # cell1's slot-0 is parent cell0 (NOT child cell2!), so cell1 gets (+0.075226, -0.601811).
    w3_l = _build_manual_multicell_world(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
        [(0, 1), (1, 2)],
        field_source=(0.0, 8.0),
        field_frame="body_local",
    )
    c1_l_grad = w3_l.inputs_for("cell-000001")[19:21]
    assert np.allclose(c1_l_grad, exp_c1_grad, atol=1e-12)
    assert np.allclose(c1_l_grad, [+0.075226, -0.601811], atol=1e-6)
    assert not np.allclose(c1_l_grad, [+0.601811, +0.075226], atol=1e-2)

    # 4. 3-cell straight chain (0,0),(1,0),(2,0), source (0,8):
    # root c0 faces +x (g_perp > 0), while c1 and c2 both face -x (g_perp < 0, g_par > 0).
    w3_chain = _build_manual_multicell_world(
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        [(0, 1), (1, 2)],
        field_source=(0.0, 8.0),
        field_frame="body_local",
    )
    g0 = w3_chain.inputs_for("cell-000000")[19:21]
    g1 = w3_chain.inputs_for("cell-000001")[19:21]
    g2 = w3_chain.inputs_for("cell-000002")[19:21]
    assert g0[1] > 0.0
    assert g1[0] > 0.0 and g1[1] < 0.0
    assert g2[0] > 0.0 and g2[1] < 0.0
    k2 = math.exp(-68.0 / 128.0)
    assert np.allclose(g2, [2.0 * k2 / 8.0, -k2], atol=1e-12)

    # 5. invert_field_gradient=True flips BOTH (g_par, g_perp) while preserving val.
    w3_inv = _build_manual_multicell_world(
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        [(0, 1), (1, 2)],
        field_source=(0.0, 8.0),
        field_frame="body_local",
        invert_field_gradient=True,
    )
    for cid in ("cell-000000", "cell-000001", "cell-000002"):
        orig = w3_chain.inputs_for(cid)[18:21]
        inv = w3_inv.inputs_for(cid)[18:21]
        assert inv[0] == pytest.approx(orig[0], abs=1e-12)
        assert np.allclose(inv[1:3], -orig[1:3], atol=1e-12)


def test_secondary_field_validation_and_snapshot_contract():
    # Non-boolean secondary flags rejected strictly.
    for kw in (
        "secondary_field_sensing",
        "zero_secondary_field_inputs",
        "invert_secondary_field_gradient",
    ):
        with pytest.raises(ValueError, match=kw):
            BendingOrganismWorld(
                _neutral_cppn(21), field_sensing=True, **{kw: 1}  # type: ignore[arg-type]
            )

    # Invalid secondary_field_sigma rejected (<= 0, NaN, inf, bool).
    for bad_sigma in (0.0, -2.0, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="secondary_field_sigma"):
            BendingOrganismWorld(
                _neutral_cppn(24),
                field_sensing=True,
                secondary_field_sensing=True,
                secondary_field_sigma=bad_sigma,  # type: ignore[arg-type]
            )

    # secondary_field_sensing strictly requires field_sensing=True (eliminates 21/25 ambiguity).
    with pytest.raises(ValueError, match="field_sensing"):
        BendingOrganismWorld(
            _neutral_cppn(21),
            field_sensing=False,
            secondary_field_sensing=True,
        )
    with pytest.raises(ValueError, match="field_sensing"):
        BendingOrganismWorld(
            _neutral_cppn(25),
            field_sensing=False,
            bond_signaling=True,
            secondary_field_sensing=True,
        )

    # Secondary sub-options require secondary_field_sensing=True.
    with pytest.raises(ValueError, match="secondary_field_sensing"):
        BendingOrganismWorld(
            _neutral_cppn(21), field_sensing=True, zero_secondary_field_inputs=True
        )
    with pytest.raises(ValueError, match="secondary_field_sensing"):
        BendingOrganismWorld(
            _neutral_cppn(21),
            field_sensing=True,
            invert_secondary_field_gradient=True,
        )
    with pytest.raises(ValueError, match="secondary_field_sensing"):
        BendingOrganismWorld(
            _neutral_cppn(21),
            field_sensing=True,
            secondary_field_source=(1.0, 0.0),
        )

    # set_secondary_field_source rejected when secondary_field_sensing is False.
    w_no_sec = BendingOrganismWorld(_neutral_cppn(25), field_sensing=True, bond_signaling=True)
    with pytest.raises(ValueError, match="secondary_field_sensing"):
        w_no_sec.set_secondary_field_source((1.0, 0.0))
    with pytest.raises(ValueError, match="secondary_field_sensing"):
        w_no_sec.set_secondary_field_source(None)

    # Malformed secondary_field_source rejected & previous valid source preserved.
    w_sec = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=4.0,
        secondary_field_source=(4.0, 0.0),
    )
    for bad_pos in (
        (1.0,),
        (1.0, 2.0, 3.0),
        np.array([[1.0, 2.0]]),
        "40",
        (float("nan"), 0.0),
        (0.0, float("inf")),
        (True, 0.0),
        np.array([True, False]),
        99,
    ):
        with pytest.raises(ValueError, match="secondary_field_source"):
            w_sec.set_secondary_field_source(bad_pos)  # type: ignore[arg-type]
    assert w_sec.snapshot()["secondary_field_source"] == [4.0, 0.0]

    # snapshot() omits ALL secondary keys when False, includes ALL when True.
    sec_keys = (
        "secondary_field_sensing",
        "secondary_field_sigma",
        "secondary_field_source",
        "zero_secondary_field_inputs",
        "invert_secondary_field_gradient",
    )
    snap_off = w_no_sec.snapshot()
    for k in sec_keys:
        assert k not in snap_off

    snap_on = w_sec.snapshot()
    assert snap_on["secondary_field_sensing"] is True
    assert snap_on["secondary_field_sigma"] == 4.0
    assert snap_on["secondary_field_source"] == [4.0, 0.0]
    assert snap_on["zero_secondary_field_inputs"] is False
    assert snap_on["invert_secondary_field_gradient"] is False

    # Branch isolation: mutating secondary source on world A does not affect world B.
    w_b = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=4.0,
        secondary_field_source=(4.0, 0.0),
    )
    before_b = w_b.inputs_for("cell-000000").copy()
    w_sec.set_secondary_field_source((-4.0, 0.0))
    assert not np.allclose(
        w_sec.inputs_for("cell-000000")[25:28], w_b.inputs_for("cell-000000")[25:28]
    )
    assert np.array_equal(w_b.inputs_for("cell-000000"), before_b)


def test_secondary_field_numeric_sigma_local_frame_independent_flags_and_order():
    e_half = math.exp(-0.5)

    # (a) Distinct sigma (field_sigma=5.5, secondary_field_sigma=1.4), cell (0,0), B (1.4,0), world:
    # inputs[25:28] == [exp(-0.5), +exp(-0.5), 0.0] == [0.606531, +0.606531, 0.0] (no sigma mixup!).
    w_num = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        field_sigma=5.5,
        field_source=(5.5, 0.0),
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        field_frame="world",
    )
    c1 = w_num._new_cell(1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    c1.state[2] = 0.5
    w_num.cells.append(c1)
    w_num.agent.cells.append(c1)
    w_num._next_birth_order = 2
    w_num.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_num.physics_solver.config,
    )
    inp = w_num.inputs_for("cell-000000")
    assert inp.shape == (28,)
    # Exact input ordering: [0..17 base, 18..20 field_A, 21..24 bond, 25..27 field_B].
    assert np.allclose(inp[6:8], [0.0, 1.0], atol=1e-12)
    assert np.allclose(inp[14:18], [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(inp[18:21], [e_half, e_half, 0.0], atol=1e-12)
    assert np.allclose(inp[21:25], [math.tanh(0.5), 0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(inp[25:28], [e_half, e_half, 0.0], atol=1e-12)
    assert np.allclose(inp[25:28], [0.606531, 0.606531, 0.0], atol=1e-6)

    # Confirm sigma independence: moving B to (5.5, 0) uses sigma_B=1.4, NOT sigma_A=5.5.
    w_num.set_secondary_field_source((5.5, 0.0))
    inp_far = w_num.inputs_for("cell-000000")
    expected_val_far = math.exp(-0.5 * (5.5 / 1.4) ** 2)
    assert inp_far[25] == pytest.approx(expected_val_far, abs=1e-12)
    assert inp_far[25] < 1e-3

    # Harness-side independent FieldChannel val_B matches inputs_for()[25] when B sensing is ON.
    w_num.set_secondary_field_source((1.4, 0.0))
    harness_ch = FieldChannel(name="score_tox", dim_space=2, sigma=1.4, decay=1.0)
    harness_ch.deposit(np.array([1.4, 0.0], dtype=float), 1.0)
    for cell in w_num.cells:
        val_h, _ = harness_ch.sample(cell.position)
        assert float(val_h) == pytest.approx(float(w_num.inputs_for(cell.id)[25]), abs=1e-12)

    # (b) body_local with slot-0 neighbor at +y and B at (1.4, 0) (+x):
    # ex=(0,1) -> g_par = gx*0 + gy*1 = 0.0; g_perp = -gx*1 + gy*0 = -exp(-0.5) = -0.606531.
    w_loc = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        field_sigma=5.5,
        field_source=(5.5, 0.0),
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        field_frame="body_local",
    )
    c1_loc = w_loc._new_cell(1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w_loc.cells.append(c1_loc)
    w_loc.agent.cells.append(c1_loc)
    w_loc._next_birth_order = 2
    w_loc.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_loc.physics_solver.config,
    )
    b_loc = w_loc.inputs_for("cell-000000")[25:28]
    assert np.allclose(b_loc, [e_half, 0.0, -e_half], atol=1e-12)
    assert np.allclose(b_loc[1:3], [0.0, -0.606531], atol=1e-6)

    # (c) Independent A/B zero and invert flags.
    # Zero B only: A stays active, B is zero.
    w_zero_b = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        field_sigma=5.5,
        field_source=(5.5, 0.0),
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        zero_secondary_field_inputs=True,
        field_frame="body_local",
    )
    c1_zb = w_zero_b._new_cell(1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w_zero_b.cells.append(c1_zb)
    w_zero_b.agent.cells.append(c1_zb)
    w_zero_b._next_birth_order = 2
    w_zero_b.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_zero_b.physics_solver.config,
    )
    inp_zb = w_zero_b.inputs_for("cell-000000")
    assert np.allclose(inp_zb[18:21], [e_half, 0.0, -e_half], atol=1e-12)
    assert np.array_equal(inp_zb[25:28], np.zeros(3))

    # Zero A only (and also A=None) with active B under body_local: zero NameError!
    for zero_a, src_a in ((True, (5.5, 0.0)), (False, None)):
        w_active_b = BendingOrganismWorld(
            _neutral_cppn(28),
            field_sensing=True,
            field_sigma=5.5,
            field_source=src_a,
            zero_field_inputs=zero_a,
            bond_signaling=True,
            secondary_field_sensing=True,
            secondary_field_sigma=1.4,
            secondary_field_source=(1.4, 0.0),
            field_frame="body_local",
        )
        c1_ab = w_active_b._new_cell(
            1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0
        )
        w_active_b.cells.append(c1_ab)
        w_active_b.agent.cells.append(c1_ab)
        w_active_b._next_birth_order = 2
        w_active_b.physics_solver = InertialPhysicsSolver(
            [PhysicalBond("cell-000000", "cell-000001")],
            config=w_active_b.physics_solver.config,
        )
        inp_ab = w_active_b.inputs_for("cell-000000")
        assert np.array_equal(inp_ab[18:21], np.zeros(3))
        assert np.allclose(inp_ab[25:28], [e_half, 0.0, -e_half], atol=1e-12)

    # Invert A only vs invert B only.
    w_inv_a = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        field_sigma=5.5,
        field_source=(5.5, 0.0),
        invert_field_gradient=True,
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        field_frame="body_local",
    )
    c1_ia = w_inv_a._new_cell(1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w_inv_a.cells.append(c1_ia)
    w_inv_a.agent.cells.append(c1_ia)
    w_inv_a._next_birth_order = 2
    w_inv_a.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_inv_a.physics_solver.config,
    )
    inp_ia = w_inv_a.inputs_for("cell-000000")
    assert np.allclose(inp_ia[18:21], [e_half, 0.0, +e_half], atol=1e-12)
    assert np.allclose(inp_ia[25:28], [e_half, 0.0, -e_half], atol=1e-12)

    w_inv_b = BendingOrganismWorld(
        _neutral_cppn(28),
        field_sensing=True,
        field_sigma=5.5,
        field_source=(5.5, 0.0),
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        invert_secondary_field_gradient=True,
        field_frame="body_local",
    )
    c1_ib = w_inv_b._new_cell(1, (0.0, 1.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=0)
    w_inv_b.cells.append(c1_ib)
    w_inv_b.agent.cells.append(c1_ib)
    w_inv_b._next_birth_order = 2
    w_inv_b.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")],
        config=w_inv_b.physics_solver.config,
    )
    inp_ib = w_inv_b.inputs_for("cell-000000")
    assert np.allclose(inp_ib[18:21], [e_half, 0.0, -e_half], atol=1e-12)
    assert np.allclose(inp_ib[25:28], [e_half, 0.0, +e_half], atol=1e-12)

    # Single-cell 0-bond under body_local -> (val_B, 0.0, 0.0) and 24-input layout (no bond_signaling).
    w_single24 = BendingOrganismWorld(
        _neutral_cppn(24),
        field_sensing=True,
        field_sigma=5.5,
        field_source=None,
        bond_signaling=False,
        secondary_field_sensing=True,
        secondary_field_sigma=1.4,
        secondary_field_source=(1.4, 0.0),
        field_frame="body_local",
    )
    inp_s24 = w_single24.inputs_for("cell-000000")
    assert inp_s24.shape == (24,)
    assert np.array_equal(inp_s24[18:21], np.zeros(3))
    assert np.allclose(inp_s24[21:24], [e_half, 0.0, 0.0], atol=1e-12)

