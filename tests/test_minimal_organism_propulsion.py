from dataclasses import replace

import numpy as np
import pytest

from experiments.body_observation.runner import initial_genome
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.minimal_organism import MinimalOrganismWorld
from simulation.physics.inertial import InertialPhysicsConfig


def _three_cell_swimmer_cppn() -> CPPNGenome:
    """18-in -> 8-out pure CPPN developing a 3-cell +x chain at rest, then oscillating tip C."""
    # Inputs: 0=dev_x, 1=dev_y, 2..5=state[0..3], 6..13=rel_pos, 14..17=mask[0..3]
    # Outputs: 18..21=state[0..3], 22=bud_gate, 23=bud_dx, 24=bud_dy, 25=contraction
    nodes = (
        NodeGene(18, "tanh", 0.08),      # state[0] oscillator
        NodeGene(19, "tanh", 0.0),       # state[1] oscillator
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),   # bud_gate = 1 - mask[0] + h_b - mask[1]
        NodeGene(23, "identity", 1.0),   # bud_dx = +1
        NodeGene(24, "identity", 0.0),   # bud_dy = 0
        NodeGene(25, "identity", 1.0),   # contraction = h_c + 1 - g_c (non-zero only at C when mask[0]==1)
        NodeGene(26, "gaussian", -2.0),  # h_b: ~1 at B(dev_x=1), ~0 at A(0) & C(2)
        NodeGene(27, "gaussian", 0.0),   # 2nd harmonic from state[0]+state[1]
        NodeGene(28, "gaussian", -4.0),  # g_c: ~1 at C(dev_x=2), ~0 at A(0) & B(1)
        NodeGene(29, "tanh", -9.0),      # asymmetric tip wave gated by g_c & mask[0]
    )
    connections = (
        ConnectionGene(2, 18, 0.80),
        ConnectionGene(3, 18, -0.90),
        ConnectionGene(2, 19, 0.90),
        ConnectionGene(3, 19, 0.80),
        ConnectionGene(0, 26, 2.0),
        ConnectionGene(14, 22, -1.0),
        ConnectionGene(26, 22, 1.0),
        ConnectionGene(15, 22, -1.0),
        ConnectionGene(2, 27, 2.0),
        ConnectionGene(3, 27, 2.0),
        ConnectionGene(0, 28, 2.0),
        ConnectionGene(2, 29, 2.5),
        ConnectionGene(27, 29, 3.5),
        ConnectionGene(28, 29, 8.0),
        ConnectionGene(29, 25, 1.0),
        ConnectionGene(28, 25, -1.0),
    )
    return CPPNGenome(18, 8, nodes, connections, tuple(range(18, 26)))


def _com(world: MinimalOrganismWorld) -> np.ndarray:
    return np.mean([c.position for c in world.cells], axis=0)


def test_default_minimal_organism_world_matches_explicit_defaults():
    genome = initial_genome(0)
    w_default = MinimalOrganismWorld(genome, seed=0)
    w_explicit = MinimalOrganismWorld(
        genome, seed=0, max_cells=64, physics_config=None
    )
    for _ in range(15):
        w_default.step()
        w_explicit.step()
    assert w_default.snapshot() == w_explicit.snapshot()
    assert w_default.events == w_explicit.events


def test_max_cells_and_physics_config_validation_and_cell_cap():
    genome = initial_genome(0)
    for bad_max in (True, False, 0, 1, 65, -3, 4.5, "8"):
        with pytest.raises(ValueError, match="max_cells"):
            MinimalOrganismWorld(genome, max_cells=bad_max)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="physics_config"):
        MinimalOrganismWorld(genome, physics_config="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dt"):
        MinimalOrganismWorld(
            genome,
            physics_dt=0.01,
            physics_config=replace(InertialPhysicsConfig(), dt=0.005),
        )
    with pytest.raises(ValueError, match="max_cells"):
        MinimalOrganismWorld(
            genome,
            max_cells=16,
            physics_config=replace(InertialPhysicsConfig(), max_cells=8),
        )

    # Cap at 2 cells on _three_cell_swimmer_cppn (which otherwise grows to 3 cells):
    swimmer = _three_cell_swimmer_cppn()
    capped = MinimalOrganismWorld(swimmer, max_cells=2)
    for _ in range(6):
        capped.step()
    assert len(capped.cells) == 2
    rejected = [
        ev
        for ev in capped.events
        if ev["event"] == "birth" and ev["status"] == "rejected"
    ]
    assert any(ev["reason"] == "cell_limit" and ev["spent_cost"] == 0 for ev in rejected)


def test_propulsion_physics_config_drives_3cell_swimmer_while_isotropic_and_drive_off_do_not():
    swimmer = _three_cell_swimmer_cppn()
    prop_cfg = InertialPhysicsConfig(
        dt=0.01,
        drag=1.0,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.2,
        max_cells=16,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=4.0,
        quadratic_drag=2.0,
    )
    iso_cfg = replace(prop_cfg, bond_normal_drag=0.0, quadratic_drag=0.0)

    w_prop = MinimalOrganismWorld(swimmer, max_cells=16, physics_config=prop_cfg)
    w_iso = MinimalOrganismWorld(swimmer, max_cells=16, physics_config=iso_cfg)
    w_off = MinimalOrganismWorld(
        swimmer, max_cells=16, drive_off=True, physics_config=prop_cfg
    )

    # All 3 cells exist by interval 2; verify analytical linear momentum decay from interval 5,
    # then verify resting-adult (v=0) propulsion vs isotropic (< 1e-13) vs drive_off.
    for _ in range(5):
        w_prop.step()
        w_iso.step()
        w_off.step()
    assert len(w_prop.cells) == len(w_iso.cells) == len(w_off.cells) == 3

    v_com_iso_5 = np.mean([c.velocity for c in w_iso.cells], axis=0)
    com_iso_5 = _com(w_iso)
    for _ in range(20):
        w_iso.step()
    decay_sum = sum((1.0 - prop_cfg.drag * prop_cfg.dt) ** k for k in range(1, 201))
    expected_iso_drift = v_com_iso_5 * prop_cfg.dt * decay_sum
    np.testing.assert_allclose(
        _com(w_iso) - com_iso_5, expected_iso_drift, rtol=1e-11, atol=1e-13
    )

    # Zero velocities on all 3 developed bodies to compare pure adult locomotion from rest:
    for world in (w_prop, w_iso, w_off):
        for cell in world.cells:
            cell.velocity[:] = 0.0
    com_prop_start = _com(w_prop)
    com_iso_start = _com(w_iso)
    com_off_start = _com(w_off)

    for _ in range(80):
        w_prop.step()
        w_iso.step()
        w_off.step()

    disp_prop = float(np.linalg.norm(_com(w_prop) - com_prop_start))
    disp_iso = float(np.linalg.norm(_com(w_iso) - com_iso_start))
    disp_off = float(np.linalg.norm(_com(w_off) - com_off_start))

    assert disp_prop > 0.02
    assert disp_iso < 1e-13
    assert disp_off < 1e-4
