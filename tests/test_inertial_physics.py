from dataclasses import replace

import numpy as np
import pytest

from simulation.cell import Cell
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)


def particle(cell_id, position, velocity=(0.0, 0.0)):
    return Cell(position, genome=None, id=cell_id, velocity=velocity)


def test_velocity_is_owned_by_each_cell():
    velocity = np.array([1.0, 2.0])
    a = particle("a", (0, 0), velocity)
    b = particle("b", (2, 0), velocity)
    velocity[:] = 5
    a.velocity[0] = 9
    np.testing.assert_array_equal(b.velocity, [1, 2])
    assert a.mass == b.mass == 1
    np.testing.assert_array_equal(particle("c", (0, 0)).velocity, [0, 0])


def test_approved_physics_defaults():
    config = InertialPhysicsConfig()
    assert config.dt == 0.01
    assert config.drag == 1
    assert config.spring_stiffness == 10
    assert config.repulsion_stiffness == 100
    assert config.max_strain == 0.2
    assert config.max_cells == 64
    assert config.max_speed == 10
    assert config.max_distance == 100
    assert config.max_overlap == 0.2
    assert config.max_bond_ratio == 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("dt", 0),
        ("dt", np.nan),
        ("dt", True),
        ("drag", -1),
        ("spring_stiffness", np.inf),
        ("repulsion_stiffness", 0),
        ("max_strain", 1),
        ("max_strain", -0.1),
        ("max_cells", 0),
        ("max_cells", 1.5),
        ("max_cells", True),
        ("max_speed", 0),
        ("max_distance", np.inf),
        ("max_overlap", 1),
        ("max_overlap", -0.1),
        ("max_bond_ratio", 1),
    ],
)
def test_invalid_config_is_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        replace(InertialPhysicsConfig(), **{name: value})


def test_semi_implicit_euler_uses_new_velocity():
    a = particle("a", (0, 0), (1, 0))
    result = InertialPhysicsSolver().step([a])
    np.testing.assert_allclose(a.velocity, [0.99, 0], atol=0, rtol=0)
    np.testing.assert_allclose(a.position, [0.0099, 0], atol=1e-17)
    assert result.max_speed == 1


def test_external_force_is_integrated_with_mass_and_drag():
    cell = particle("a", (0, 0), (1, 0))
    cell.mass = 2
    InertialPhysicsSolver().step([cell], external_forces={"a": (3, 0)})
    np.testing.assert_array_equal(cell.velocity, [1.01, 0])
    np.testing.assert_array_equal(cell.position, [0.0101, 0])


def test_equal_opposite_external_forces_are_order_independent():
    def trial(reverse):
        cells = [particle("a", (-0.5, 0)), particle("b", (0.5, 0))]
        forces = {"a": (-1, 0), "b": (1, 0)}
        if reverse:
            cells.reverse()
            forces = dict(reversed(list(forces.items())))
        solver = InertialPhysicsSolver([PhysicalBond("a", "b")])
        for _ in range(100):
            solver.step(cells, external_forces=forces)
        return {cell.id: (cell.position, cell.velocity) for cell in cells}

    first, second = trial(False), trial(True)
    for cell_id in first:
        np.testing.assert_array_equal(first[cell_id], second[cell_id])
    np.testing.assert_allclose(first["a"][0] + first["b"][0], [0, 0], atol=0)
    np.testing.assert_allclose(first["a"][1] + first["b"][1], [0, 0], atol=0)
    assert first["b"][0][0] - first["a"][0][0] > 1


@pytest.mark.parametrize(
    "forces",
    [
        {"missing": (0, 0)}, {"a": (1,)}, {"a": (1, 2, 3)},
        {"a": (np.nan, 0)}, {"a": (np.inf, 0)},
        {"a": (True, False)}, {"a": (True, 0)}, {"a": ("1", "0")}, [("a", (0, 0))],
    ],
)
def test_invalid_external_forces_do_not_update_particles(forces):
    cell = particle("a", (0, 0))
    with pytest.raises(ValueError, match="external"):
        InertialPhysicsSolver().step([cell], external_forces=forces)
    np.testing.assert_array_equal(cell.position, [0, 0])
    np.testing.assert_array_equal(cell.velocity, [0, 0])


def test_external_force_does_not_bypass_safety_or_commit_rejected_state():
    cell = particle("a", (0, 0))
    with pytest.raises(PhysicsFailure, match="speed_limit"):
        InertialPhysicsSolver().step([cell], external_forces={"a": (2000, 0)})
    np.testing.assert_array_equal(cell.position, [0, 0])
    np.testing.assert_array_equal(cell.velocity, [0, 0])


@pytest.mark.parametrize("forces", [None, {}, {"a": (0, 0)}])
def test_absent_or_zero_external_force_preserves_existing_update(forces):
    first = particle("a", (0, 0), (1, 0))
    second = particle("a", (0, 0), (1, 0))
    solver = InertialPhysicsSolver()
    assert solver.step([first]) == solver.step([second], external_forces=forces)
    np.testing.assert_array_equal(first.position, second.position)
    np.testing.assert_array_equal(first.velocity, second.velocity)


def test_neutral_physical_bond_does_not_depend_on_message_edges():
    def trial(message_edges):
        a = particle("a", (-0.6, 0))
        b = particle("b", (0.6, 0))
        a.conn_out = message_edges
        b.conn_out = {"a": 20}
        InertialPhysicsSolver([PhysicalBond("a", "b")]).step([a, b])
        return np.array([a.position, b.position]), np.array([a.velocity, b.velocity])

    positions, velocities = trial({})
    np.testing.assert_allclose(velocities, [[0.02, 0], [-0.02, 0]])
    other_positions, other_velocities = trial({"b": 999, "missing": -1})
    np.testing.assert_array_equal(positions, other_positions)
    np.testing.assert_array_equal(velocities, other_velocities)
    a = particle("a", (0, 0))
    b = particle("b", (1.2, 0))
    a.conn_out["b"] = 1
    InertialPhysicsSolver().step([a, b])
    np.testing.assert_array_equal(a.velocity, [0, 0])


def test_commands_are_averaged_and_set_target_length_without_accumulation():
    a = particle("a", (0, 0))
    b = particle("b", (1, 0))
    solver = InertialPhysicsSolver([PhysicalBond("a", "b")])
    solver.step([a, b], {"a": 1, "b": -1})
    np.testing.assert_array_equal(a.velocity, [0, 0])
    solver.step([a, b], {"a": 1})
    np.testing.assert_allclose(a.velocity, [-0.01, 0])
    np.testing.assert_allclose(b.velocity, [0.01, 0])
    a.position[:] = [0, 0]
    b.position[:] = [1, 0]
    a.velocity[:] = b.velocity[:] = 0
    solver.step([a, b], {"a": 1})
    np.testing.assert_allclose(a.velocity, [-0.01, 0])


def test_soft_contact_has_no_tangential_friction():
    a = particle("a", (-0.475, 0), (0, 1))
    b = particle("b", (0.475, 0), (0, -1))
    result = InertialPhysicsSolver().step([a, b])
    np.testing.assert_allclose(a.velocity, [-0.05, 0.99])
    np.testing.assert_allclose(b.velocity, [0.05, -0.99])
    assert result.max_overlap == pytest.approx(0.05)


def test_forces_are_simultaneous_and_order_independent():
    def trial(reverse):
        cells = [
            particle("a", (-1, 0), (0.2, 0)),
            particle("b", (0, 0)),
            particle("c", (1, 0)),
        ]
        bonds = [PhysicalBond("a", "b"), PhysicalBond("b", "c")]
        if reverse:
            cells.reverse()
            bonds = [PhysicalBond(b.second, b.first) for b in reversed(bonds)]
        solver = InertialPhysicsSolver(bonds)
        for _ in range(10):
            solver.step(cells, {"b": 0.7})
        return {c.id: (c.position.copy(), c.velocity.copy()) for c in cells}

    first, second = trial(False), trial(True)
    for cell_id in first:
        np.testing.assert_array_equal(first[cell_id], second[cell_id])


@pytest.mark.parametrize(
    "bonds",
    [
        [PhysicalBond("a", "b"), PhysicalBond("b", "a")],
        [PhysicalBond("a", "missing")],
    ],
)
def test_duplicate_or_dangling_physical_bonds_are_rejected(bonds):
    with pytest.raises(ValueError):
        InertialPhysicsSolver(bonds).step(
            [particle("a", (0, 0)), particle("b", (1, 0))]
        )


def test_self_bond_and_duplicate_ids_are_rejected():
    with pytest.raises(ValueError):
        PhysicalBond("a", "a")
    with pytest.raises(ValueError, match="id"):
        InertialPhysicsSolver().step([particle("a", (0, 0)), particle("a", (1, 0))])


@pytest.mark.parametrize("commands", [{"a": np.nan}, {"a": np.inf}, {"a": 2}, {"x": 0}])
def test_solver_rejects_invalid_interpreted_commands(commands):
    with pytest.raises(ValueError):
        InertialPhysicsSolver().step([particle("a", (0, 0))], commands)


@pytest.mark.parametrize(
    ("positions", "velocity", "bonds", "reason"),
    [
        ([(0, 0), (0.79, 0)], (0, 0), (), "overlap_limit"),
        ([(0, 0), (0, 0)], (0, 0), (), "overlap_limit"),
        ([(0, 0), (2.01, 0)], (0, 0), (PhysicalBond("a", "b"),), "bond_limit"),
        ([(0, 0)], (10.01, 0), (), "speed_limit"),
        ([(100.01, 0)], (0, 0), (), "distance_limit"),
        ([(np.nan, 0)], (0, 0), (), "nonfinite_state"),
    ],
)
def test_initial_unsafe_states_fail_explicitly(positions, velocity, bonds, reason):
    cells = [
        particle(chr(ord("a") + i), position, velocity)
        for i, position in enumerate(positions)
    ]
    with pytest.raises(PhysicsFailure) as caught:
        InertialPhysicsSolver(bonds).step(cells)
    assert caught.value.reason == reason
    assert caught.value.stage == "before"
    assert caught.value.cell_ids


def test_safety_bounds_are_inclusive():
    solver = InertialPhysicsSolver()
    solver.inspect([particle("a", (100, 0), (10, 0))])
    solver.inspect([particle("a", (0, 0)), particle("b", (0.8, 0))])
    InertialPhysicsSolver([PhysicalBond("a", "b")]).inspect(
        [particle("a", (0, 0)), particle("b", (2, 0))]
    )


def test_candidate_failure_keeps_last_safe_state_and_exposes_candidate():
    a = particle("a", (99.99, 0), (2, 0))
    with pytest.raises(PhysicsFailure) as caught:
        InertialPhysicsSolver().step([a])
    failure = caught.value
    assert failure.reason == "distance_limit"
    assert failure.stage == "after"
    np.testing.assert_array_equal(a.position, [99.99, 0])
    assert failure.positions[0, 0] > 100
    assert failure.velocities[0, 0] == pytest.approx(1.98)


def test_cell_count_limit_and_empty_state():
    config = replace(InertialPhysicsConfig(), max_cells=1)
    solver = InertialPhysicsSolver(config=config)
    assert solver.step([]).max_speed == 0
    with pytest.raises(PhysicsFailure) as caught:
        solver.step([particle("a", (0, 0)), particle("b", (1, 0))])
    assert caught.value.reason == "cell_limit"


@pytest.mark.parametrize(
    "attribute,value", [("mass", 0), ("radius", -1), ("mass", np.inf)]
)
def test_invalid_particle_parameters(attribute, value):
    a = particle("a", (0, 0))
    setattr(a, attribute, value)
    with pytest.raises(ValueError, match=attribute):
        InertialPhysicsSolver().step([a])


def test_nonfinite_calculation_is_not_saturated_or_hidden():
    a = particle("a", (0, 0), (1, 0))
    a.mass = 1e-310
    with pytest.raises(PhysicsFailure) as caught:
        InertialPhysicsSolver().step([a])
    assert caught.value.reason == "nonfinite_calculation"
    np.testing.assert_array_equal(a.position, [0, 0])
    np.testing.assert_array_equal(a.velocity, [1, 0])


def test_four_physical_neighbor_limit_is_independent_of_messages():
    cells = [particle("center", (0, 0))] + [
        particle(f"leaf{i}", (1, 0)) for i in range(5)
    ]
    bonds = [PhysicalBond("center", c.id) for c in cells[1:]]
    with pytest.raises(ValueError, match="degree"):
        InertialPhysicsSolver(bonds).inspect(cells)


def test_failed_post_update_exposes_unclipped_speed():
    a = particle("a", (0, 0))
    b = particle("b", (2, 0))
    solver = InertialPhysicsSolver(
        [PhysicalBond("a", "b")],
        config=replace(InertialPhysicsConfig(), dt=1),
    )
    with pytest.raises(PhysicsFailure) as caught:
        solver.step([a, b], {"a": -1, "b": -1})
    assert caught.value.reason == "speed_limit"
    assert caught.value.stage == "after"
    assert np.max(np.abs(caught.value.velocities)) > 10
    np.testing.assert_array_equal(a.velocity, [0, 0])


def test_opt_in_medium_drag_defaults_and_validation():
    default = InertialPhysicsConfig()
    assert default.bond_normal_drag == 0.0
    assert default.quadratic_drag == 0.0
    valid = replace(default, bond_normal_drag=4.0, quadratic_drag=2.0)
    assert valid.bond_normal_drag == 4.0
    assert valid.quadratic_drag == 2.0

    for name in ("bond_normal_drag", "quadratic_drag"):
        for bad in (True, False, -0.1, float("nan"), float("inf"), "1.0"):
            with pytest.raises(ValueError, match=name):
                replace(default, **{name: bad})  # type: ignore[arg-type]


def test_analytical_quadratic_and_anisotropic_bond_drag_convergence():
    t_end = 1.0
    v0 = 2.0
    c1 = 1.0
    cq = 2.0
    c_perp = 4.0

    # 1) Single-particle linear + quadratic free decay analytical solution (mass=1.0).
    v_exact_quad = (c1 * v0 * np.exp(-c1 * t_end)) / (
        c1 + cq * v0 * (1.0 - np.exp(-c1 * t_end))
    )
    quad_errs = []
    for dt in (0.01, 0.005):
        cell = particle("a", (0.0, 0.0), (v0, 0.0))
        cfg = replace(InertialPhysicsConfig(), dt=dt, drag=c1, quadratic_drag=cq)
        solver = InertialPhysicsSolver(config=cfg)
        steps = round(t_end / dt)
        for _ in range(steps):
            solver.step([cell])
        quad_errs.append(abs(float(cell.velocity[0]) - v_exact_quad))
    assert quad_errs[0] < 0.02
    assert 1.8 <= quad_errs[0] / quad_errs[1] <= 2.2

    # 2) Two-cell bonded body: parallel translation has zero RFT normal drag (decay rate c1),
    # while perpendicular translation experiences decay rate (c1 + 0.5 * c_perp) / mass.
    v_exact_par = v0 * np.exp(-c1 * t_end)
    v_exact_perp = v0 * np.exp(-(c1 + 0.5 * c_perp) * t_end)
    par_errs = []
    perp_errs = []
    for dt in (0.01, 0.005):
        steps = round(t_end / dt)
        cfg_rft = replace(InertialPhysicsConfig(), dt=dt, drag=c1, bond_normal_drag=c_perp)
        cfg_iso = replace(InertialPhysicsConfig(), dt=dt, drag=c1, bond_normal_drag=0.0)
        bonds = [PhysicalBond("a", "b")]

        par_rft = [particle("a", (-0.5, 0.0), (v0, 0.0)), particle("b", (0.5, 0.0), (v0, 0.0))]
        par_iso = [particle("a", (-0.5, 0.0), (v0, 0.0)), particle("b", (0.5, 0.0), (v0, 0.0))]
        s_rft = InertialPhysicsSolver(bonds, config=cfg_rft)
        s_iso = InertialPhysicsSolver(bonds, config=cfg_iso)
        for _ in range(steps):
            s_rft.step(par_rft)
            s_iso.step(par_iso)
        # Parallel motion along bond axis has exactly zero RFT contribution.
        np.testing.assert_allclose(par_rft[0].velocity, par_iso[0].velocity, atol=1e-14)
        np.testing.assert_allclose(par_rft[0].position, par_iso[0].position, atol=1e-14)
        par_errs.append(abs(float(par_rft[0].velocity[0]) - v_exact_par))

        perp = [particle("a", (-0.5, 0.0), (0.0, v0)), particle("b", (0.5, 0.0), (0.0, v0))]
        for _ in range(steps):
            s_rft.step(perp)
        perp_errs.append(abs(float(perp[0].velocity[1]) - v_exact_perp))

    assert 1.8 <= par_errs[0] / par_errs[1] <= 2.2
    assert 1.8 <= perp_errs[0] / perp_errs[1] <= 2.2


def test_drag_stability_limit_and_passive_dissipation():
    # Extreme quadratic drag triggers drag_stability_limit without mutating state.
    a = particle("a", (0.0, 0.0), (5.0, 0.0))
    cfg_bad_q = replace(InertialPhysicsConfig(), dt=0.01, quadratic_drag=1e4)
    with pytest.raises(PhysicsFailure) as caught_q:
        InertialPhysicsSolver(config=cfg_bad_q).step([a])
    assert caught_q.value.reason == "drag_stability_limit"
    assert caught_q.value.stage == "integration"
    np.testing.assert_array_equal(a.position, [0.0, 0.0])
    np.testing.assert_array_equal(a.velocity, [5.0, 0.0])

    # Extreme bond_normal_drag also triggers drag_stability_limit.
    p1 = particle("a", (-0.5, 0.0), (0.0, 1.0))
    p2 = particle("b", (0.5, 0.0), (0.0, 1.0))
    cfg_bad_n = replace(InertialPhysicsConfig(), dt=0.01, bond_normal_drag=300.0)
    with pytest.raises(PhysicsFailure) as caught_n:
        InertialPhysicsSolver([PhysicalBond("a", "b")], config=cfg_bad_n).step([p1, p2])
    assert caught_n.value.reason == "drag_stability_limit"
    assert caught_n.value.stage == "integration"

    # Passive drive-off dissipation: mechanical energy decreases under RFT + quadratic drag.
    cells = [
        particle("A", (-1.05, 0.0), (0.3, -0.4)),
        particle("B", (0.0, 0.0), (-0.2, 0.5)),
        particle("C", (0.0, 1.05), (0.4, 0.2)),
    ]
    bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]
    cfg = replace(
        InertialPhysicsConfig(),
        dt=0.005,
        drag=1.0,
        bond_normal_drag=4.0,
        quadratic_drag=2.0,
    )
    solver = InertialPhysicsSolver(bonds, config=cfg)

    def mechanical_energy(cs):
        ke = 0.5 * sum(c.mass * float(np.dot(c.velocity, c.velocity)) for c in cs)
        by_id = {c.id: c for c in cs}
        pe = 0.0
        for b in bonds:
            u, v = by_id[b.first], by_id[b.second]
            dist = float(np.linalg.norm(v.position - u.position))
            pe += 0.5 * cfg.spring_stiffness * (dist - (u.radius + v.radius)) ** 2
        return ke + pe

    e_initial = mechanical_energy(cells)
    e_prev = e_initial
    for _ in range(100):
        solver.step(cells)
        e_now = mechanical_energy(cells)
        assert e_now <= e_prev + 1e-12
        e_prev = e_now
    assert e_prev < 0.2 * e_initial


def test_propulsion_mechanisms_controls_symmetries_and_permutations():
    def run_body(positions, bonds, drive_fn, *, c_perp=0.0, c_q=0.0, steps=100, dt=0.01):
        cells = [particle(cid, pos) for cid, pos in positions]
        com0 = np.mean([c.position for c in cells], axis=0)
        cfg = replace(
            InertialPhysicsConfig(),
            dt=dt,
            drag=1.0,
            bond_normal_drag=c_perp,
            quadratic_drag=c_q,
        )
        solver = InertialPhysicsSolver(bonds, config=cfg)
        substeps = round(0.1 / dt)
        for interval in range(steps):
            cmds = drive_fn(interval)
            for _ in range(substeps):
                solver.step(cells, cmds)
        com1 = np.mean([c.position for c in cells], axis=0)
        return com1 - com0, cells

    omega = 2.0 * np.pi / 1.0  # T = 1.0s (10 control intervals)

    # Single cell and symmetric 2-cell dimer never propel under either drag model.
    disp_single, _ = run_body(
        [("A", (0.0, 0.0))], [], lambda k: {"A": np.sin(omega * k * 0.1)}, c_perp=4.0, c_q=2.0
    )
    assert float(np.linalg.norm(disp_single)) <= 1e-12

    sym_dimer = [("A", (-0.5, 0.0)), ("B", (0.5, 0.0))]
    sym_bonds = [PhysicalBond("A", "B")]
    asym_wave = lambda k: 0.65 * np.sin(omega * k * 0.1) + 0.35 * np.sin(2.0 * omega * k * 0.1)
    disp_dimer_rft, _ = run_body(
        sym_dimer, sym_bonds, lambda k: {"A": asym_wave(k), "B": asym_wave(k)}, c_perp=4.0, c_q=0.0
    )
    disp_dimer_quad, _ = run_body(
        sym_dimer, sym_bonds, lambda k: {"A": asym_wave(k), "B": asym_wave(k)}, c_perp=0.0, c_q=2.0
    )
    assert float(np.linalg.norm(disp_dimer_rft)) <= 1e-10
    assert float(np.linalg.norm(disp_dimer_quad)) <= 1e-10

    # RFT 3-cell L-swimmer: propels vs isotropic/drive-off controls, obeys rot90 and reversal.
    l_pos = [("A", (-1.0, 0.0)), ("B", (0.0, 0.0)), ("C", (0.0, 1.0))]
    l_bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]
    rft_drive = lambda k: {
        "A": float(np.sin(omega * k * 0.1)),
        "B": 0.0,
        "C": float(np.cos(omega * k * 0.1)),
    }
    rft_rev = lambda k: {
        "A": float(np.cos(omega * k * 0.1)),
        "B": 0.0,
        "C": float(np.sin(omega * k * 0.1)),
    }
    disp_rft, cells_rft = run_body(l_pos, l_bonds, rft_drive, c_perp=4.0)
    disp_rft_iso, _ = run_body(l_pos, l_bonds, rft_drive, c_perp=0.0)
    disp_rft_off, _ = run_body(l_pos, l_bonds, lambda k: {}, c_perp=4.0)
    disp_rft_rev, _ = run_body(l_pos, l_bonds, rft_rev, c_perp=4.0)

    assert float(np.linalg.norm(disp_rft_iso)) <= 1e-10
    assert float(np.linalg.norm(disp_rft_off)) <= 1e-10
    assert float(np.linalg.norm(disp_rft)) > 1e-2
    # Swapping A/C phase reflects the swimmer across y = -x -> (-disp_y, -disp_x).
    np.testing.assert_allclose(disp_rft_rev, [-disp_rft[1], -disp_rft[0]], atol=1e-10)

    # 90-degree rotation symmetry: COM displacement rotates by exact 90 degrees.
    l_pos_rot90 = [(cid, (-y, x)) for cid, (x, y) in l_pos]
    disp_rft_rot90, _ = run_body(l_pos_rot90, l_bonds, rft_drive, c_perp=4.0)
    np.testing.assert_allclose(disp_rft_rot90, [-disp_rft[1], disp_rft[0]], atol=1e-10)

    # Particle-order and bond-order permutation invariance.
    disp_rft_perm, cells_rft_perm = run_body(
        list(reversed(l_pos)), list(reversed(l_bonds)), rft_drive, c_perp=4.0
    )
    np.testing.assert_array_equal(disp_rft_perm, disp_rft)
    for c1, c2 in zip(
        sorted(cells_rft, key=lambda c: c.id),
        sorted(cells_rft_perm, key=lambda c: c.id),
    ):
        np.testing.assert_array_equal(c1.position, c2.position)
        np.testing.assert_array_equal(c1.velocity, c2.velocity)

    # Quadratic-drag 3-cell asymmetric chain: propels vs isotropic/drive-off, obeys flip180 & wave reversal.
    # Setting cmd_A = +w, cmd_B = +w, cmd_C = -w gives bond(A,B) full amplitude w and bond(B,C) neutral 0.
    c_pos = [("A", (-1.0, 0.0)), ("B", (0.0, 0.0)), ("C", (1.0, 0.0))]
    c_bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]
    quad_drive = lambda k: {
        "A": float(asym_wave(k)),
        "B": float(asym_wave(k)),
        "C": float(-asym_wave(k)),
    }
    # Driving the opposite end bond(B,C) reverses COM_x identically by mirror symmetry.
    quad_opposite_end = lambda k: {
        "A": float(-asym_wave(k)),
        "B": float(asym_wave(k)),
        "C": float(asym_wave(k)),
    }
    disp_quad, _ = run_body(c_pos, c_bonds, quad_drive, c_q=2.0)
    disp_quad_iso, _ = run_body(c_pos, c_bonds, quad_drive, c_q=0.0)
    disp_quad_off, _ = run_body(c_pos, c_bonds, lambda k: {}, c_q=2.0)
    disp_quad_opp, _ = run_body(c_pos, c_bonds, quad_opposite_end, c_q=2.0)
    c_pos_flip = [(cid, (-x, y)) for cid, (x, y) in c_pos]
    disp_quad_flip, _ = run_body(c_pos_flip, c_bonds, quad_drive, c_q=2.0)

    assert float(np.linalg.norm(disp_quad_iso)) <= 1e-10
    assert float(np.linalg.norm(disp_quad_off)) <= 1e-10
    assert abs(float(disp_quad[0])) > 1e-2
    assert abs(float(disp_quad[1])) <= 1e-10
    # Both body flip180 and driving the opposite end reverse COM_x identically.
    np.testing.assert_allclose(disp_quad_flip, [-disp_quad[0], 0.0], atol=1e-10)
    np.testing.assert_allclose(disp_quad_opp, [-disp_quad[0], 0.0], atol=1e-10)

