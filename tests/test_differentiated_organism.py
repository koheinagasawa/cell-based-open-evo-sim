from dataclasses import replace

import numpy as np
import pytest

from simulation.cell import Cell
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.differentiated_organism import (
    HOMOGENEOUS_PRESET,
    TISSUE_PRESETS,
    DifferentiatedOrganismWorld,
)
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
)


def test_inertial_cell_stiffness_and_strain_none_identity_symmetry_and_validation():
    cfg = InertialPhysicsConfig(dt=0.01, drag=1.0, spring_stiffness=10.0, max_strain=0.20)
    bonds = (PhysicalBond("a", "b"),)

    # 1) None mappings match omitting arguments bit-for-bit.
    p1 = [Cell((0.0, 0.0), None, id="a"), Cell((1.05, 0.0), None, id="b")]
    p2 = [Cell((0.0, 0.0), None, id="a"), Cell((1.05, 0.0), None, id="b")]
    s1 = InertialPhysicsSolver(bonds, config=cfg)
    s2 = InertialPhysicsSolver(bonds, config=cfg)
    d1 = s1.step(p1, {"a": 0.4, "b": -0.7})
    d2 = s2.step(
        p2, {"a": 0.4, "b": -0.7}, cell_stiffness=None, cell_max_strain=None
    )
    assert d1 == d2
    for c1, c2 in zip(p1, p2):
        np.testing.assert_array_equal(c1.position, c2.position)
        np.testing.assert_array_equal(c1.velocity, c2.velocity)

    # 2) Swapping muscle (+1, k=10, s=0.35) and skeleton (0, k=30, s=0.0) across fixed IDs "a" and "b":
    # d=1.0, r=0.5, m=1.0, v=0 -> eps=0.175, k_uv=20.0 -> F = 3.5 outward -> speed = 0.035 in both cases!
    pa = Cell((0.0, 0.0), None, id="a")
    pb = Cell((1.0, 0.0), None, id="b")
    solver = InertialPhysicsSolver(bonds, config=cfg)
    solver.step(
        [pa, pb],
        {"a": 1.0, "b": 0.0},
        cell_stiffness={"a": 10.0, "b": 30.0},
        cell_max_strain={"a": 0.35, "b": 0.0},
    )
    np.testing.assert_allclose(pa.velocity, [-0.035, 0.0], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(pb.velocity, [+0.035, 0.0], rtol=1e-14, atol=1e-15)

    pa_swap = Cell((0.0, 0.0), None, id="a")
    pb_swap = Cell((1.0, 0.0), None, id="b")
    solver.step(
        [pa_swap, pb_swap],
        {"a": 0.0, "b": 1.0},
        cell_stiffness={"a": 30.0, "b": 10.0},
        cell_max_strain={"a": 0.0, "b": 0.35},
    )
    np.testing.assert_allclose(pa_swap.velocity, [-0.035, 0.0], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(pb_swap.velocity, [+0.035, 0.0], rtol=1e-14, atol=1e-15)

    # 3) Omitted ID falls back to config defaults (k=10.0, s=0.20):
    # "a": s=0.30, k=20.0, cmd=1.0; "b" omitted (s=0.20, k=10.0, cmd=1.0) -> eps=0.25, k_uv=15.0 -> F=3.75 -> v=0.0375
    pa_fb = Cell((0.0, 0.0), None, id="a")
    pb_fb = Cell((1.0, 0.0), None, id="b")
    solver.step(
        [pa_fb, pb_fb],
        {"a": 1.0, "b": 1.0},
        cell_stiffness={"a": 20.0},
        cell_max_strain={"a": 0.30},
    )
    np.testing.assert_allclose(pa_fb.velocity, [-0.0375, 0.0], rtol=1e-14, atol=1e-15)

    # 4) Invalid mapping keys and values raise ValueError.
    p_err = [Cell((0.0, 0.0), None, id="a"), Cell((1.0, 0.0), None, id="b")]
    for bad_stiff in ({"unknown": 10.0}, {"a": 0.0}, {"a": -5.0}, {"a": True}, {"a": float("nan")}):
        with pytest.raises(ValueError):
            solver.step(p_err, {}, cell_stiffness=bad_stiff)  # type: ignore[arg-type]
    for bad_strain in ({"unknown": 0.2}, {"a": -0.1}, {"a": 1.0}, {"a": False}, {"a": float("inf")}):
        with pytest.raises(ValueError):
            solver.step(p_err, {}, cell_max_strain=bad_strain)  # type: ignore[arg-type]


def _make_two_cell_cppn(child_logits: tuple[float, float, float], contraction_bias: float = 1.0) -> CPPNGenome:
    """18->11 CPPN: buds once along +x (stopped when mask[0]==1 on both parent & child? Only seed buds when dev_x==0 & mask[0]==0)."""
    # Outputs 18..21: state[0..3], 22..24: bud, 25: contraction, 26..28: child_profile_logits[0..2]
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),  # bud_gate = 1 - mask[0] (buds exactly once from seed -> 2 cells)
        NodeGene(23, "identity", 1.0),  # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", contraction_bias),
        NodeGene(26, "identity", child_logits[0]),
        NodeGene(27, "identity", child_logits[1]),
        NodeGene(28, "identity", child_logits[2]),
    )
    conns = (ConnectionGene(14, 22, -1.0),)
    return CPPNGenome(18, 11, nodes, conns, tuple(range(18, 29)))


def test_differentiated_vs_homogeneous_two_cell_stem_skeleton_physics():
    assert TISSUE_PRESETS[0].max_strain == 0.15 and TISSUE_PRESETS[0].stiffness == 10.0
    assert TISSUE_PRESETS[1].max_strain == 0.35 and TISSUE_PRESETS[1].can_bud is False
    assert TISSUE_PRESETS[2].max_strain == 0.0 and TISSUE_PRESETS[2].stiffness == 30.0
    assert HOMOGENEOUS_PRESET.max_strain == 0.20 and HOMOGENEOUS_PRESET.stiffness == 10.0

    # Child gets Profile 2 (skeleton: logits (0.1, 0.2, 0.9)), raw contraction = +1.0 on all cells.
    genome = _make_two_cell_cppn((0.1, 0.2, 0.9), contraction_bias=1.0)

    # Interval 0 buds child (Profile 2 in diff, Profile 0 in homo) at (1, 0), both at rest at end of interval 0!
    w_diff = DifferentiatedOrganismWorld(
        genome, physics_substeps_override=1, homogeneous_mode=False
    )
    w_homo = DifferentiatedOrganismWorld(
        genome, physics_substeps_override=1, homogeneous_mode=True
    )
    w_diff.step()
    w_homo.step()
    assert [c.profile for c in w_diff.cells] == [0, 2]
    assert [c.profile for c in w_homo.cells] == [0, 0]

    # Single physics substep on interval 1 from exact unit spacing (0,0)-(1,0) at zero velocity:
    # Diff: stem(s=0.15, cmd=+1, k=10) + skeleton(s=0.0, cmd=0, k=30) -> eps=0.075, k_uv=20 -> F=1.5 -> speed=0.015
    # Homo: both (s=0.20, cmd=+1, k=10) -> eps=0.20, k_uv=10 -> F=2.0 -> speed=0.020
    w_diff.step()
    w_homo.step()
    np.testing.assert_allclose(w_diff.cells[0].velocity, [-0.015, 0.0], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(w_diff.cells[1].velocity, [+0.015, 0.0], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(w_homo.cells[0].velocity, [-0.020, 0.0], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(w_homo.cells[1].velocity, [+0.020, 0.0], rtol=1e-13, atol=1e-15)


def test_muscle_profile_blocks_budding_and_profile_stays_immutable_for_lifetime():
    # Always request budding (+x): seed (Profile 0) buds child as Profile 1 (muscle).
    # On interval 1, seed is blocked by birth_overlap along +x while muscle child at (1, 0)
    # has free +x space at (2, 0) YET must be rejected with reason="profile_bud_disabled"!
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),  # always request bud
        NodeGene(23, "identity", 1.0),  # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", -1.0),
        NodeGene(27, "identity", +2.0),  # argmax -> Profile 1 (muscle)
        NodeGene(28, "identity", -0.5),
    )
    genome = CPPNGenome(18, 11, nodes, (), tuple(range(18, 29)))
    world = DifferentiatedOrganismWorld(genome)
    world.step()
    assert len(world.cells) == 2
    assert [c.profile for c in world.cells] == [0, 1]
    born_events = [e for e in world.events if e["event"] == "birth" and e["status"] == "born"]
    assert born_events[0]["child_profile"] == 1

    with pytest.raises(AttributeError, match="Profile is fixed"):
        world.cells[1].profile = 0

    world.step()
    assert len(world.cells) == 2
    disabled_events = [
        e
        for e in world.events
        if e["event"] == "birth"
        and e["status"] == "rejected"
        and e["parent_id"] == "cell-000001"
        and e["reason"] == "profile_bud_disabled"
    ]
    assert len(disabled_events) == 1
    assert disabled_events[0]["spent_cost"] == 0
