import math
from dataclasses import asdict

import numpy as np
import pytest

from simulation.cell import Cell
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.differentiated_organism import HOMOGENEOUS_PRESET, TISSUE_PRESETS
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
    BendingOrganismWorld,
)


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _hinge_energy(
    pos_a: np.ndarray,
    pos_p: np.ndarray,
    pos_b: np.ndarray,
    target_angle: float,
    k_h: float,
) -> float:
    d1 = pos_p - pos_a
    d2 = pos_b - pos_p
    phi = math.atan2(
        float(d1[0] * d2[1] - d1[1] * d2[0]),
        float(d1[0] * d2[0] + d1[1] * d2[1]),
    )
    err = _wrap_pi(phi - target_angle)
    return 0.5 * k_h * err * err


def test_hinge_canonicalization_conservation_and_finite_difference_gradient():
    # 1. Legacy InertialPhysicsConfig and TISSUE_PRESETS schemas remain untouched:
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
    assert tuple(asdict(HOMOGENEOUS_PRESET).keys()) == (
        "profile_id",
        "name",
        "can_bud",
        "stiffness",
        "max_strain",
        "can_contract",
    )
    for pid, base_p in TISSUE_PRESETS.items():
        bend_p = BENDING_TISSUE_PRESETS[pid]
        for k, v in asdict(base_p).items():
            assert getattr(bend_p, k) == v
    for k, v in asdict(HOMOGENEOUS_PRESET).items():
        assert getattr(BENDING_HOMOGENEOUS_PRESET, k) == v

    # 2. Endpoint canonicalization (first < second) negates rest_angle and yields identical passive forces:
    h_fwd = AngularHinge("c0", "c1", "c2", rest_angle=-0.4)
    h_rev = AngularHinge("c2", "c1", "c0", rest_angle=0.4)
    assert h_fwd == h_rev
    assert h_fwd.first == "c0" and h_fwd.second == "c2"
    assert h_fwd.rest_angle == pytest.approx(-0.4, abs=1e-15)

    with pytest.raises(ValueError, match="existing physical bonds"):
        InertialPhysicsSolver(
            [PhysicalBond("c0", "c1")],
            hinges=[AngularHinge("c0", "c1", "c2", 0.0)],
        )

    # 3. Nonzero force, exact zero net force/torque, and 6-coordinate finite-difference gradient match
    # across both + and - bend commands on an asymmetric 3-cell configuration:
    base_pos = {
        "c0": np.array([-0.92, 0.18], dtype=float),
        "c1": np.array([0.07, -0.09], dtype=float),
        "c2": np.array([1.03, 0.36], dtype=float),
    }
    # Set spring rest lengths equal to current distances via radii=0.5 & neutral distances?
    # Isolate pure hinge force by subtracting the empty-hinge step velocity delta!
    cfg = InertialPhysicsConfig(
        dt=0.01,
        drag=1.0,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_overlap=0.45,
        max_bond_ratio=2.5,
    )
    bonds = [PhysicalBond("c0", "c1"), PhysicalBond("c1", "c2")]
    hinge = AngularHinge("c0", "c1", "c2", rest_angle=0.15)
    bend_k = {"c0": 5.0, "c1": 12.0, "c2": 19.0}
    bend_ang = {"c0": 0.4, "c1": 0.8, "c2": 0.6}
    k_h = 0.25 * 5.0 + 0.50 * 12.0 + 0.25 * 19.0

    for cmd_sign in (+1.0, -1.0):
        bend_cmds = {
            "c0": 0.5 * cmd_sign,
            "c1": 0.75 * cmd_sign,
            "c2": -0.25 * cmd_sign,
        }
        delta_phi = (
            0.25 * bend_ang["c0"] * bend_cmds["c0"]
            + 0.50 * bend_ang["c1"] * bend_cmds["c1"]
            + 0.25 * bend_ang["c2"] * bend_cmds["c2"]
        )
        target_phi = hinge.rest_angle + delta_phi

        cells_no_h = [Cell(base_pos[cid].copy(), genome=None, id=cid) for cid in ("c0", "c1", "c2")]
        cells_with_h = [Cell(base_pos[cid].copy(), genome=None, id=cid) for cid in ("c0", "c1", "c2")]
        InertialPhysicsSolver(bonds, config=cfg).step(cells_no_h)
        InertialPhysicsSolver(bonds, config=cfg, hinges=[hinge]).step(
            cells_with_h,
            bend_commands=bend_cmds,
            cell_bend_stiffness=bend_k,
            cell_max_bend_angle=bend_ang,
        )
        hinge_forces = {
            cid: (c_h.velocity - c_0.velocity) / cfg.dt
            for cid, c_h, c_0 in zip(("c0", "c1", "c2"), cells_with_h, cells_no_h)
        }
        fa, fp, fb = hinge_forces["c0"], hinge_forces["c1"], hinge_forces["c2"]
        assert float(np.linalg.norm(fp)) > 0.5
        # Exact linear momentum conservation:
        assert float(np.linalg.norm(fa + fp + fb)) <= 1e-13
        # Exact internal angular momentum conservation about pivot c1:
        ra = base_pos["c0"] - base_pos["c1"]
        rb = base_pos["c2"] - base_pos["c1"]
        torque = float(ra[0] * fa[1] - ra[1] * fa[0] + rb[0] * fb[1] - rb[1] * fb[0])
        assert abs(torque) <= 1e-13

        # Centered finite-difference check of -grad U(x) across all 6 coordinates:
        eps = 1e-7
        coords = np.concatenate([base_pos["c0"], base_pos["c1"], base_pos["c2"]])
        fd_grad = np.zeros(6, dtype=float)
        for idx in range(6):
            plus = coords.copy()
            minus = coords.copy()
            plus[idx] += eps
            minus[idx] -= eps
            u_plus = _hinge_energy(plus[0:2], plus[2:4], plus[4:6], target_phi, k_h)
            u_minus = _hinge_energy(minus[0:2], minus[2:4], minus[4:6], target_phi, k_h)
            fd_grad[idx] = -(u_plus - u_minus) / (2.0 * eps)
        analytical = np.concatenate([fa, fp, fb])
        assert np.allclose(analytical, fd_grad, rtol=1e-7, atol=1e-8)


def test_developmental_6cell_pure_cppn_swimmer_rft_vs_isotropic():
    """Single seed cell develops into a 6-cell chain via pure 18->12 CPPN and swims >2.0 cells under RFT vs ~0 in isotropic."""
    # Seed buds +x chain up to 6 cells (hidden node 30 = gaussian(dev_x - 5) inhibits bud at dev_x == 5!).
    # 2-node state oscillator (nodes 18, 19) started from state=(0,0) via bias=0.12 -> birth stagger creates travelling wave on bend (node 29)!
    nodes = (
        NodeGene(18, "tanh", 0.12),      # state[0]
        NodeGene(19, "tanh", 0.0),       # state[1]
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.0),   # bud_gate: >0.5 only on unbudded seed or degree-1 tip!
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),   # axial contraction = 0.0 (pure bending propulsion!)
        NodeGene(26, "identity", 1.0),   # Profile 0 (stem) or homogeneous
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 0.0),
        NodeGene(29, "tanh", 0.0),       # bend = tanh(2.2 * state[0])
        NodeGene(30, "gaussian", 0.0),   # 1.0 at dev_x == 0, ~0 at dev_x >= 1
        NodeGene(31, "tanh", -3.0),      # +0.76 only when dev_x == 0 AND mask[0] == 1; -0.76 otherwise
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
        ConnectionGene(2, 29, 3.0),
    )
    cppn = CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))

    rft_cfg = InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.20,
        max_cells=16,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=6.0,
        quadratic_drag=0.0,
    )
    iso_cfg = InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.20,
        max_cells=16,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=0.0,
        quadratic_drag=0.0,
    )

    w_rft = BendingOrganismWorld(cppn, max_cells=6, physics_config=rft_cfg, homogeneous_mode=True)
    w_iso = BendingOrganismWorld(cppn, max_cells=6, physics_config=iso_cfg, homogeneous_mode=True)
    for step in range(215):
        w_rft.step()
        w_iso.step()
        if step == 94:
            com95_rft = np.mean([c.position for c in w_rft.cells], axis=0)
            com95_iso = np.mean([c.position for c in w_iso.cells], axis=0)
            # Zero velocities at t=95 on iso_world to verify pure post-birth internal bending conservation:
            for c in w_iso.cells:
                c.velocity[:] = 0.0

    assert len(w_rft.cells) == 6 and len(w_rft.physics_solver.hinges) == 4
    disp_rft = float(np.linalg.norm(np.mean([c.position for c in w_rft.cells], axis=0) - com95_rft))
    disp_iso = float(np.linalg.norm(np.mean([c.position for c in w_iso.cells], axis=0) - com95_iso))
    assert disp_rft >= 2.0
    assert disp_iso <= 1e-12
