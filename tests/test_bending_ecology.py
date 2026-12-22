"""Deterministic unit and integration tests for Step 3-A tissue_bending in SharedLifecycleWorld."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
    BendingOrganismInterpreter,
)
from simulation.cppn import (
    CPPNGenome,
    ConnectionGene,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.physics.inertial import InertialPhysicsConfig
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    LifecycleAgent,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def _const_genome(
    *,
    input_size: int = 18,
    bud_gate: float = 0.0,
    bud_dx: float = 1.0,
    bud_dy: float = 0.0,
    contraction: float = 0.0,
    reproduce_gate: float = 0.0,
    reproduce_dx: float = 0.0,
    reproduce_dy: float = 1.0,
    logits: tuple[float, float, float] = (1.0, 0.0, 0.0),
    bend: float = 0.0,
    bud_on_empty_mask0: bool = False,
) -> CPPNGenome:
    """Build a minimal 15-output CPPN with constant outputs (optionally gated on mask[0]==0)."""
    base = input_size
    nodes = (
        NodeGene(base + 0, "identity", 0.0),
        NodeGene(base + 1, "identity", 0.0),
        NodeGene(base + 2, "identity", 0.0),
        NodeGene(base + 3, "identity", 0.0),
        NodeGene(base + 4, "identity", float(bud_gate)),
        NodeGene(base + 5, "identity", float(bud_dx)),
        NodeGene(base + 6, "identity", float(bud_dy)),
        NodeGene(base + 7, "identity", float(contraction)),
        NodeGene(base + 8, "identity", float(reproduce_gate)),
        NodeGene(base + 9, "identity", float(reproduce_dx)),
        NodeGene(base + 10, "identity", float(reproduce_dy)),
        NodeGene(base + 11, "identity", float(logits[0])),
        NodeGene(base + 12, "identity", float(logits[1])),
        NodeGene(base + 13, "identity", float(logits[2])),
        NodeGene(base + 14, "identity", float(bend)),
    )
    conns = ()
    if bud_on_empty_mask0:
        # Input 14 is occupied_mask[0]; gate = bud_gate - mask[0]
        conns = (ConnectionGene(14, base + 4, -1.0),)
    return CPPNGenome(
        input_size,
        15,
        nodes,
        conns,
        tuple(range(base, base + 15)),
    )


def _rft_physics(
    *,
    dt: float = 0.01,
    bond_normal_drag: float = 6.0,
    max_cells: int = 64,
) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=dt,
        drag=0.20,
        bond_normal_drag=bond_normal_drag,
        quadratic_drag=0.0,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.20,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        max_speed=15.0,
        max_cells=max_cells,
    )


def _default_resource() -> ResourceGridConfig:
    return ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.0,
        capacity=2.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.5,
        initial_fill=1.0,
        diffusion_rate=0.0,
    )


def _hinge_angle(world: SharedLifecycleWorld, first_id: str, pivot_id: str, second_id: str) -> float:
    by_id = {c.id: c for c in world.cells}
    p_a = np.asarray(by_id[first_id].position, dtype=float)
    p_p = np.asarray(by_id[pivot_id].position, dtype=float)
    p_b = np.asarray(by_id[second_id].position, dtype=float)
    d1 = p_p - p_a
    d2 = p_b - p_p
    return math.atan2(
        float(d1[0] * d2[1] - d1[1] * d2[0]),
        float(d1[0] * d2[0] + d1[1] * d2[1]),
    )


def test_bending_interpreter_raw_size_15_slots_and_clipping():
    # Reject implicit 12-slot layout when raw_size != 12.
    with pytest.raises(ValueError, match="slot_defs"):
        BendingOrganismInterpreter(raw_size=15)

    slot_defs_stem = {
        "state": slice(0, 4),
        "bud": slice(4, 7),
        "contraction": 7,
        "reproduce": slice(8, 11),
        "child_profile_logits": slice(11, 14),
        "bend": 14,
    }
    slot_defs_soma = {k: v for k, v in slot_defs_stem.items() if k != "reproduce"}
    interp_stem = BendingOrganismInterpreter(slot_defs=slot_defs_stem, raw_size=15)
    interp_soma = BendingOrganismInterpreter(slot_defs=slot_defs_soma, raw_size=15)

    raw = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.9, 1.0, -0.5, 2.0, 0.8, -0.3, 0.7, 0.25, 0.75, -0.5, -2.0],
        dtype=float,
    )
    out_stem = interp_stem.interpret(raw, profile=0)
    assert np.allclose(out_stem["state"], [0.1, 0.2, 0.3, 0.4])
    assert np.allclose(out_stem["bud"], [0.9, 1.0, -0.5])
    assert out_stem["contraction"] == pytest.approx(1.0)
    assert np.allclose(out_stem["reproduce"], [0.8, -0.3, 0.7])
    assert np.allclose(out_stem["child_profile_logits"], [0.25, 0.75, -0.5])
    assert out_stem["bend"] == pytest.approx(-1.0)

    out_soma = interp_soma.interpret(raw, profile=1)
    assert "reproduce" not in out_soma
    assert out_soma["contraction"] == pytest.approx(1.0)
    assert out_soma["bend"] == pytest.approx(-1.0)
    assert np.allclose(out_soma["child_profile_logits"], [0.25, 0.75, -0.5])

    # Wrong length or non-finite values fail fast.
    with pytest.raises(ValueError):
        interp_stem.interpret(np.zeros(12), profile=0)
    bad = raw.copy()
    bad[14] = float("nan")
    with pytest.raises(ValueError):
        interp_stem.interpret(bad, profile=0)


def test_validation_guards_and_backward_config_contract():
    # EnergyCostConfig preserves existing {0, 1}-only key contract and rejects invalid bend_cost_rate.
    with pytest.raises(ValueError):
        EnergyCostConfig(maintenance_cost=0.4, profile_maintenance_costs={2: 0.2})
    with pytest.raises(ValueError):
        EnergyCostConfig(bend_cost_rate=-0.1)
    with pytest.raises(ValueError):
        EnergyCostConfig(bend_cost_rate=float("nan"))

    g15 = _const_genome(input_size=18)
    g11 = CPPNGenome(
        18,
        11,
        tuple(NodeGene(18 + i, "identity", 0.0) for i in range(11)),
        (),
        tuple(range(18, 29)),
    )

    # tissue_bending=False rejects opt-in flags and bend_cost_rate > 0.
    with pytest.raises(ValueError, match="homogeneous_tissue"):
        SharedLifecycleWorld(g11, homogeneous_tissue=True)
    with pytest.raises(ValueError, match="axial_only"):
        SharedLifecycleWorld(g11, axial_only=True)
    with pytest.raises(ValueError, match="bend_cost_rate"):
        SharedLifecycleWorld(g11, cost_config=EnergyCostConfig(bend_cost_rate=0.05))

    # tissue_bending=True rejects 11-output genomes and incompatible legacy options.
    with pytest.raises(ValueError):
        SharedLifecycleWorld(g11, tissue_bending=True)
    with pytest.raises(ValueError, match="profile_one_reproduce_enabled"):
        SharedLifecycleWorld(
            g15, tissue_bending=True, profile_one_reproduce_enabled=True
        )
    with pytest.raises(ValueError, match="birth_profile"):
        SharedLifecycleWorld(g15, tissue_bending=True, birth_profile=1)
    with pytest.raises(ValueError, match="profile_one_contraction_slot"):
        SharedLifecycleWorld(
            g15, tissue_bending=True, profile_one_contraction_slot=0
        )
    with pytest.raises(ValueError, match="profile_maintenance_costs"):
        SharedLifecycleWorld(
            g15,
            tissue_bending=True,
            cost_config=EnergyCostConfig(
                maintenance_cost=0.4, profile_maintenance_costs={0: 0.4, 1: 0.3}
            ),
        )

    # Default profile_one_reproduce_enabled resolves cleanly to False in tissue_bending mode.
    world = SharedLifecycleWorld(g15, tissue_bending=True)
    assert world.root_agent.profile_one_reproduce_enabled is False
    snap = world.snapshot()
    assert snap["tissue_bending"] is True
    assert snap["agents"][0]["profile_one_reproduce_enabled"] is False
    assert snap["agent_lineage"][0]["profile_one_reproduce_enabled"] is False


def test_tissue_differentiation_stem_only_reproduction_and_muscle_bud_rejection():
    # Bud a muscle (profile 1) child; both parent and child emit reproduce_gate=1.0 and bud_gate=1.0.
    g_muscle = _const_genome(
        bud_gate=1.0,
        bud_dx=1.0,
        bud_dy=0.0,
        reproduce_gate=1.0,
        reproduce_dx=0.0,
        reproduce_dy=1.0,
        logits=(0.0, 1.0, 0.0),
    )
    world = SharedLifecycleWorld(
        g_muscle,
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        resource_config=_default_resource(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.1,
            bud_cost=1.0,
            reproduce_cost=1.0,
            reproduce_min_energy=2.0,
        ),
        separation_config=SeparationConfig(distance=1.5, speed=0.0),
        initial_energy=12.0,
        energy_max=12.0,
    )
    world.step()  # cell-000000 (stem) buds cell-000001 (profile 1 = muscle)
    world.step()  # muscle tries to bud (rejected: profile_bud_disabled) and reproduce (disabled)

    by_id = {c.id: c for c in world.cells}
    assert by_id["cell-000000"].profile == 0
    assert by_id["cell-000001"].profile == 1

    muscle_bud_rejections = [
        e
        for e in world.events
        if e["event"] == "bud"
        and e["parent_cell_id"] == "cell-000001"
        and e["status"] == "rejected"
        and e["reason"] == "profile_bud_disabled"
    ]
    assert len(muscle_bud_rejections) >= 1
    non_stem_repro = [
        e
        for e in world.events
        if e["event"] == "agent_birth" and e["parent_cell_id"] == "cell-000001"
    ]
    assert non_stem_repro == []

    # Bud a skeleton (profile 2) child; skeleton can bud, cannot reproduce.
    g_skel = _const_genome(
        bud_gate=1.0,
        bud_dx=1.0,
        bud_dy=0.0,
        reproduce_gate=1.0,
        reproduce_dx=0.0,
        reproduce_dy=1.0,
        logits=(0.0, 0.0, 1.0),
        bud_on_empty_mask0=False,
    )
    world2 = SharedLifecycleWorld(
        g_skel,
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        resource_config=_default_resource(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.1,
            bud_cost=1.0,
            reproduce_cost=1.0,
            reproduce_min_energy=2.0,
        ),
        separation_config=SeparationConfig(distance=1.5, speed=0.0),
        initial_energy=12.0,
        energy_max=12.0,
    )
    world2.step()  # stem buds skeleton cell-000001
    world2.step()  # skeleton buds cell-000002, never reproduces
    skel_buds = [
        e
        for e in world2.events
        if e["event"] == "bud"
        and e["parent_cell_id"] == "cell-000001"
        and e["status"] == "born"
    ]
    assert len(skel_buds) == 1
    skel_repro = [
        e
        for e in world2.events
        if e["event"] == "agent_birth" and e["parent_cell_id"] == "cell-000001"
    ]
    assert skel_repro == []

    # homogeneous_tissue forces child profile to 0 even when logits pick muscle.
    world_hom = SharedLifecycleWorld(
        g_muscle,
        seed=0,
        tissue_bending=True,
        homogeneous_tissue=True,
        physics_config=_rft_physics(),
        resource_config=_default_resource(),
        cost_config=EnergyCostConfig(maintenance_cost=0.1, bud_cost=1.0),
        initial_energy=12.0,
        energy_max=12.0,
    )
    world_hom.step()
    assert all(c.profile == 0 for c in world_hom.cells)
    assert world_hom.preset_for(world_hom.cells[0]) == BENDING_HOMOGENEOUS_PRESET


def _four_cell_chain_genome(*, bend: float = 0.0, contraction: float = 0.0) -> CPPNGenome:
    """18->15 genome that buds a deterministic 4-cell stem chain along +x: (0,0)-(1,0)-(2,0)-(3,0)."""
    # Cell buds along +x only when dev_x < 2.5 and it currently has no +x child.
    # For a linear +x chain, tip cell has degree<=1 (or mask[1]==0) while interior cells have mask[1]==1.
    # Simplest: gate = 1.0 - mask[1] - step(dev_x > 2.5), using gaussian on dev_x:
    # At dev_x=0: mask[0]=0 -> buds (1,0); once (1,0) exists, dev_x=0 has mask[0]=1 -> stops.
    # At dev_x=1: initially mask[0]=1 (left neighbor), mask[1]=0 -> buds (2,0); then mask[1]=1 -> stops.
    # At dev_x=2: initially mask[0]=1 (left neighbor), mask[1]=0 -> buds (3,0); then mask[1]=1 -> stops.
    # At dev_x=3: suppress via -2.0 * gaussian(2*(dev_x - 3))!
    # Wait: at dev_x=0, mask[0]=0 and mask[1]=0. At dev_x=1, mask[0]=1 and mask[1]=0.
    # So bud_gate = 1.0 - mask[1] - g_stop(dev_x=3) - g_root_done(dev_x=0 & mask[0]=1):
    # Even simpler: dev_x=0 buds once when mask[0]==0; dev_x in {1,2} buds once when mask[1]==0!
    # Use hidden h0 = gaussian(3*dev_x) (~1 at 0, ~0 at >=1), h3 = gaussian(3*(dev_x-3)) (~1 at 3, ~0 at <=2).
    # Then gate = 1.0 - mask[1] - h0*mask[0] - h3... linear approximation:
    # gate = 1.0 - mask[1] - h3 - h0_blocked where h0_blocked = tanh(5*(h0 + mask[0] - 1.5)) -> +1 only when dev_x==0 & mask[0]==1, -1 otherwise!
    # Let's shift: 0.5*(1 + tanh(5*(h0 + mask[0] - 1.5))) = 0.5 + 0.5*tanh(...)
    # So gate = 1.0 - mask[1] - h3 - 0.5 - 0.5*tanh(5*(h0 + mask[0] - 1.5))
    #         = 0.5 - mask[1] - h3 - 0.5*tanh(5*(h0 + mask[0] - 1.5))
    # Check:
    # dev_x=0, mask=(0,0): h0=1, h3=0 -> tanh(-2.5)~=-0.987 -> gate ~= 0.5 + 0.493 = 0.993 > 0.5 (BUDS!)
    # dev_x=0, mask=(1,0): h0=1, h3=0 -> tanh(+2.5)~=+0.987 -> gate ~= 0.5 - 0.493 = 0.007 <= 0.5 (STOPS!)
    # dev_x=1, mask=(1,0): h0=0, h3=0 -> tanh(-2.5)~=-0.987 -> gate ~= 0.993 > 0.5 (BUDS!)
    # dev_x=1, mask=(1,1): h0=0, h3=0 -> gate ~= 0.993 - 1 = -0.007 <= 0.5 (STOPS!)
    # dev_x=2, mask=(1,0): h0=0, h3=0 -> gate ~= 0.993 > 0.5 (BUDS!)
    # dev_x=2, mask=(1,1): gate ~= -0.007 <= 0.5 (STOPS!)
    # dev_x=3, mask=(1,0): h0=0, h3=1 -> gate ~= 0.993 - 1 = -0.007 <= 0.5 (STOPS!)
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.5),  # bud_gate
        NodeGene(23, "identity", 1.0),  # bud_dx (+x)
        NodeGene(24, "identity", 0.0),  # bud_dy
        NodeGene(25, "identity", float(contraction)),
        NodeGene(26, "identity", 0.0),  # reproduce_gate
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 1.0),
        NodeGene(29, "identity", 1.0),  # logit stem
        NodeGene(30, "identity", 0.0),
        NodeGene(31, "identity", 0.0),
        NodeGene(32, "identity", float(bend)),
        NodeGene(33, "gaussian", 0.0),   # h0 = exp(-(3*dev_x)^2)
        NodeGene(34, "gaussian", -9.0),  # h3 = exp(-(3*dev_x - 9)^2)
        NodeGene(35, "tanh", -7.5),      # h_root_done = tanh(5*h0 + 5*mask[0] - 7.5)
    )
    connections = (
        ConnectionGene(0, 33, 3.0),
        ConnectionGene(0, 34, 3.0),
        ConnectionGene(33, 35, 5.0),
        ConnectionGene(14, 35, 5.0),
        ConnectionGene(15, 22, -1.0),
        ConnectionGene(34, 22, -1.0),
        ConnectionGene(35, 22, -0.5),
    )
    return CPPNGenome(18, 15, nodes, connections, tuple(range(18, 33)))


def test_hinge_creation_exact_set_death_pruning_and_re_bud():
    # Step 1: 4-cell chain produces exactly 2 hinges with exact cell IDs and rest_angle == 0.0.
    world = SharedLifecycleWorld(
        _four_cell_chain_genome(),
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        resource_config=_default_resource(),
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.0),
        death_config=DeathConfig(kill_at_zero_energy=True),
        initial_energy=10.0,
        energy_max=10.0,
    )
    for _ in range(4):
        world.step()
    assert len(world.cells) == 4
    hinges = sorted(
        (h.first, h.pivot, h.second, round(h.rest_angle, 9))
        for h in world.physics_solver.hinges
    )
    assert hinges == [
        ("cell-000000", "cell-000001", "cell-000002", 0.0),
        ("cell-000001", "cell-000002", "cell-000003", 0.0),
    ]

    # Step 2: Kill tip cell-000003 -> exactly 1 hinge remains, then cell-000002 re-buds a new tip -> 2 hinges restored.
    tip = next(c for c in world.cells if c.id == "cell-000003")
    tip.energy = 0.0
    world.resource_grid = None  # prevent intake from reviving tip before death check
    world.step()
    assert [c.id for c in world.cells] == ["cell-000000", "cell-000001", "cell-000002"]
    hinges_after_death = sorted(
        (h.first, h.pivot, h.second, round(h.rest_angle, 9))
        for h in world.physics_solver.hinges
    )
    assert hinges_after_death == [
        ("cell-000000", "cell-000001", "cell-000002", 0.0),
    ]

    # Next step: cell-000002 has mask[1]==0 again and buds cell-000004, restoring 2 valid hinges.
    world.step()
    assert len(world.cells) == 4
    hinges_after_rebud = sorted(
        (h.first, h.pivot, h.second, round(h.rest_angle, 9))
        for h in world.physics_solver.hinges
    )
    assert hinges_after_rebud == [
        ("cell-000000", "cell-000001", "cell-000002", 0.0),
        ("cell-000001", "cell-000002", "cell-000004", 0.0),
    ]

    # axial_only produces 0 hinges for the same 4-cell chain.
    world_axial = SharedLifecycleWorld(
        _four_cell_chain_genome(),
        seed=0,
        tissue_bending=True,
        axial_only=True,
        physics_config=_rft_physics(),
        resource_config=_default_resource(),
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.0),
        initial_energy=10.0,
        energy_max=10.0,
    )
    for _ in range(4):
        world_axial.step()
    assert len(world_axial.cells) == 4
    assert world_axial.physics_solver.hinges == ()


def test_stem_three_cell_hinge_bends_toward_positive_target_vs_axial_only():
    # Build stem chain with bend=+1.0, contraction=0.0.
    # For stem (max_bend_angle=0.5), uniform bend=+1.0 settles each joint angle at +0.5 rad.
    g = _four_cell_chain_genome(bend=1.0, contraction=0.0)
    damped_cfg = InertialPhysicsConfig(
        dt=0.01,
        drag=3.0,
        bond_normal_drag=0.0,
        quadratic_drag=0.0,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.20,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        max_speed=15.0,
        max_cells=64,
    )
    w_bend = SharedLifecycleWorld(
        g,
        seed=0,
        tissue_bending=True,
        physics_config=damped_cfg,
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.0),
        initial_energy=20.0,
        energy_max=20.0,
    )
    w_axial = SharedLifecycleWorld(
        g,
        seed=0,
        tissue_bending=True,
        axial_only=True,
        physics_config=damped_cfg,
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.0),
        initial_energy=20.0,
        energy_max=20.0,
    )
    for _ in range(40):
        w_bend.step()
        w_axial.step()

    phi_bend = _hinge_angle(w_bend, "cell-000000", "cell-000001", "cell-000002")
    phi_axial = _hinge_angle(w_axial, "cell-000000", "cell-000001", "cell-000002")
    assert phi_bend == pytest.approx(0.50, abs=0.02)
    assert abs(phi_axial) < 1e-9


def test_command_and_cost_gating_and_multi_agent_non_interference():
    # 1. drive_off: all applied commands and action costs are 0.
    g_full = _four_cell_chain_genome(bend=1.0, contraction=1.0)
    w_off = SharedLifecycleWorld(
        g_full,
        seed=0,
        tissue_bending=True,
        drive_off=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            contraction_cost_rate=0.2,
            bend_cost_rate=0.3,
            bud_cost=0.0,
        ),
        initial_energy=20.0,
        energy_max=20.0,
    )
    for _ in range(4):
        w_off.step()
    snap_off = w_off.snapshot()
    assert all(c["applied_contraction"] == 0.0 for c in snap_off["cells"])
    assert all(c["applied_bend"] == 0.0 for c in snap_off["cells"])
    assert w_off.balance_history[-1]["action_paid"] == 0.0
    assert w_off.balance_history[-1]["bend_cost_paid"] == 0.0

    # 2. axial_only: applied_bend == 0 and bend_cost_paid == 0; contraction still billed.
    w_ax = SharedLifecycleWorld(
        g_full,
        seed=0,
        tissue_bending=True,
        axial_only=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            contraction_cost_rate=0.2,
            bend_cost_rate=0.3,
            bud_cost=0.0,
        ),
        initial_energy=20.0,
        energy_max=20.0,
    )
    for _ in range(4):
        w_ax.step()
    snap_ax = w_ax.snapshot()
    assert all(c["applied_bend"] == 0.0 for c in snap_ax["cells"])
    assert w_ax.balance_history[-1]["bend_cost_paid"] == 0.0
    assert w_ax.balance_history[-1]["action_paid"] == pytest.approx(4 * 0.2)

    # 3. Multi-agent coexistence: Agent 0 builds a 3+ cell hinged chain while Agent 1 stays single-cell.
    # Agent 1 MUST have applied_bend == 0.0 and pay 0 bend cost even though Agent 0 has hinges.
    g_single = _const_genome(bud_gate=0.0, contraction=0.0, bend=1.0)
    w_multi = SharedLifecycleWorld(
        g_full,
        second_genome=g_single,
        founder_positions=((-3.0, 0.0), (3.0, 0.0)),
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            contraction_cost_rate=0.0,
            bend_cost_rate=0.5,
            bud_cost=0.0,
        ),
        initial_energy=20.0,
        energy_max=20.0,
    )
    for _ in range(4):
        w_multi.step()
    assert len(w_multi.physics_solver.hinges) >= 1
    single_cell = next(c for c in w_multi.cells if c.agent_id == "agent-000001")
    snap_multi = w_multi.snapshot()
    single_snap = next(c for c in snap_multi["cells"] if c["id"] == single_cell.id)
    assert single_snap["applied_bend"] == 0.0
    # Agent 1 started at 20.0, maintenance=0, contraction_cost=0, never budded -> energy stays exactly 20.0.
    assert float(single_cell.energy) == pytest.approx(20.0)

    # 4. Skeleton (profile 2) pays 0 contraction and 0 bend cost even when participating in a hinge.
    g_skel_chain = _const_genome(
        bud_gate=1.0,
        bud_dx=1.0,
        bud_dy=0.0,
        contraction=1.0,
        bend=1.0,
        logits=(0.0, 0.0, 1.0),
    )
    w_skel = SharedLifecycleWorld(
        g_skel_chain,
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            contraction_cost_rate=0.2,
            bend_cost_rate=0.3,
            bud_cost=0.0,
        ),
        initial_energy=20.0,
        energy_max=20.0,
    )
    w_skel.step()  # stem buds skeleton cell-000001
    w_skel.step()  # skeleton buds skeleton cell-000002 -> hinge (0,1,2) formed
    e_before = {c.id: float(c.energy) for c in w_skel.cells if c.profile == 2}
    w_skel.step()  # during physics/metabolism of this interval, skeletons have profile 2 (can_contract=False)
    snap_skel = w_skel.snapshot()
    for cid in e_before:
        c_snap = next(c for c in snap_skel["cells"] if c["id"] == cid)
        assert c_snap["applied_contraction"] == 0.0
        assert c_snap["applied_bend"] == 0.0
    # Total bend_cost_paid in last interval equals only stem cell-000000's 0.3 (not skeletons).
    assert w_skel.balance_history[-1]["bend_cost_paid"] == pytest.approx(0.3)

    # 5. Proportional split of bend_cost_paid under energy shortfall.
    w_short = SharedLifecycleWorld(
        _four_cell_chain_genome(bend=1.0, contraction=1.0),
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            contraction_cost_rate=0.2,
            bend_cost_rate=0.3,
            bud_cost=0.0,
        ),
        initial_energy=20.0,
        energy_max=20.0,
    )
    for _ in range(3):
        w_short.step()  # 4 cells, 2 hinges
    # Set every cell's energy to 0.25 (< action_due = 0.5) so pay_ratio = 0.5.
    for c in w_short.cells:
        c.energy = 0.25
    w_short.step()
    bal = w_short.balance_history[-1]
    assert bal["action_paid"] == pytest.approx(4 * 0.25)
    assert bal["bend_cost_paid"] == pytest.approx(4 * 0.25 * (0.3 / 0.5))


@pytest.mark.parametrize("angle_deg,bud_dir", [(90.0, (1.0, 0.0)), (180.0, (0.0, 1.0))])
def test_rotated_body_bud_into_free_direction_stays_stable(angle_deg: float, bud_dir: tuple[float, float]):
    """Seat 1 F6 / Seat 3 N6 check: bud on a 90°/180° rotated 2-cell body in a non-overlapping direction."""
    # First create a 2-cell stem body along +x: cell-000000 at (0,0), cell-000001 at (1,0).
    # Then rotate cell-000001 in physical space by angle_deg around cell-000000 and let cell-000000 bud along bud_dir.
    # Genome: bud once from cell-000000 along +x when mask[0]==0; then bud once along bud_dir when mask[0]==1 & mask[1]==0 & dev_x==0.
    # Simplest: use two worlds? No, directly construct 1-step 2-cell world with bud_dir = (+x) first, then replace genome?
    # Better: a single deterministic genome using state[0]:
    # interval 0: state[0]=0 -> buds along +x to create (1,0); next_state[0]=1.0
    # interval 1: state[0]=1 -> after we rotate physical coords by angle_deg, cell-000000 (dev_x=0, mask[1]==0) buds along bud_dir!
    # Stop after cell-000000 has 2 neighbors (mask[1]==1) and never let dev_x!=0 bud (h0 = gaussian(3*dev_x)).
    bx, by = bud_dir
    nodes = (
        NodeGene(18, "identity", 1.0),   # state[0] becomes 1.0 after interval 0
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.0),   # bud_gate = h0 - mask[1]
        NodeGene(23, "identity", 1.0),   # bud_dx = 1.0 + (bx - 1.0) * state[0]
        NodeGene(24, "identity", 0.0),   # bud_dy = by * state[0]
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", 0.0),
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 1.0),
        NodeGene(29, "identity", 1.0),   # stem
        NodeGene(30, "identity", 0.0),
        NodeGene(31, "identity", 0.0),
        NodeGene(32, "identity", 0.0),
        NodeGene(33, "gaussian", 0.0),   # h0 = exp(-(3*dev_x)^2)
    )
    conns = (
        ConnectionGene(0, 33, 3.0),
        ConnectionGene(33, 22, 1.0),
        ConnectionGene(15, 22, -1.0),
        ConnectionGene(2, 23, float(bx - 1.0)),
        ConnectionGene(2, 24, float(by)),
    )
    g = CPPNGenome(18, 15, nodes, conns, tuple(range(18, 33)))
    world = SharedLifecycleWorld(
        g,
        seed=0,
        tissue_bending=True,
        physics_config=_rft_physics(),
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.0),
        initial_energy=20.0,
        energy_max=20.0,
    )
    world.step()  # cell-000000 buds cell-000001 at (1, 0)
    assert len(world.cells) == 2

    # Rotate physical position of cell-000001 around cell-000000 by angle_deg (bond length stays 1.0).
    rad = math.radians(angle_deg)
    c0, c1 = world.cells[0], world.cells[1]
    c1.position = c0.position + np.array([math.cos(rad), math.sin(rad)], dtype=float)
    c0.velocity = np.zeros(2, dtype=float)
    c1.velocity = np.zeros(2, dtype=float)

    # Interval 1: cell-000000 buds cell-000002 along bud_dir (free direction, no birth_overlap).
    world.step()
    born_events = [
        e
        for e in world.events
        if e["event"] == "bud" and e["status"] == "born" and e["control_interval"] == 1
    ]
    assert len(born_events) == 1
    assert len(world.cells) == 3
    assert len(world.physics_solver.hinges) == 1

    # Run 10 subsequent control intervals: must not hit PhysicsFailure.
    for _ in range(10):
        world.step()
    assert not world.failed


def test_run_single_ecology_tissue_bending_smoke_and_strict_conservation(tmp_path: Path):
    from experiments.shared_lifecycle.bending_ecology import (
        minimal_multicellular_bending_founder_genome,
    )
    from experiments.shared_lifecycle.ecology import run_single_ecology

    out_dir = tmp_path / "tb_smoke"
    summary = run_single_ecology(
        condition="tissue_bending_smoke",
        seed=0,
        genome=minimal_multicellular_bending_founder_genome(),
        founder_kind="minimal_multicellular_bending_15",
        resource_config=ResourceGridConfig(
            width=7,
            height=7,
            cell_size=1.0,
            capacity=2.0,
            regen_per_interval=0.5,
            max_intake_per_cell=1.5,
            initial_fill=1.0,
            diffusion_rate=0.1,
        ),
        cost_config=EnergyCostConfig(
            maintenance_cost=0.4,
            contraction_cost_rate=0.1,
            bend_cost_rate=0.1,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        ),
        death_config=DeathConfig(max_age=40, corpse_return_fraction=0.8),
        separation_config=SeparationConfig(distance=1.5, speed=0.2),
        mutation_config=MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1),
        structural_mutation_config=StructuralMutationConfig(0.10, 0.10, 6, 36, 1.0),
        initial_energy=6.0,
        energy_max=6.0,
        max_cells=64,
        control_steps=20,
        timeout_seconds=60.0,
        out_dir=out_dir,
        verify_replay=True,
        bond_energy_transfer_rate=0.2,
        environment_sensing=True,
        physics_config=_rft_physics(),
        tissue_bending=True,
    )
    assert summary["status"] == "completed"
    assert summary["replay_exact_match"] is True
    assert summary["max_resource_conservation_error"] <= 1e-11
    assert summary["max_cell_energy_conservation_error"] <= 1e-11
    assert summary["tissue_bending"] is True
    assert summary["homogeneous_tissue"] is False
    assert summary["axial_only"] is False
    assert summary["profile_one_reproduce_enabled"] is False
    assert summary["non_stem_agent_births"] == 0
    for key in (
        "final_profile2_cells",
        "max_profile2_cells",
        "final_hinges",
        "max_hinges",
        "hinge_intervals",
        "mean_abs_applied_bend",
        "total_bend_cost_paid",
        "multicellular3_intervals",
        "non_stem_cell_intervals",
    ):
        assert key in summary

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["tissue_bending"] is True
    assert meta["homogeneous_tissue"] is False
    assert meta["axial_only"] is False
    assert meta["profile_one_reproduce_enabled"] is False
    assert meta["cost_config"]["bend_cost_rate"] == pytest.approx(0.1)
    assert any("bending_organism.py" in k for k in meta["source_hashes"])
    assert any("differentiated_organism.py" in k for k in meta["source_hashes"])
    assert any("interpreter.py" in k for k in meta["source_hashes"])

    with (out_dir / "metrics.csv").open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    for col in (
        "profile2_cells",
        "hinge_count",
        "hinge_agents",
        "mean_abs_applied_bend",
        "bend_cost_paid",
    ):
        assert col in header


def test_part_a_bending_swimmer_develops_exact_chain_and_matches_analytical_isotropic_drift():
    from experiments.shared_lifecycle.bending_ecology import (
        BendingEcologyConfig,
        analytical_isotropic_drift,
        run_part_a_single_condition,
    )

    cfg = BendingEcologyConfig(mechanism_steps=210, check_interval=200, evolution_steps=20)
    rft_res = run_part_a_single_condition(cfg, "bending_rft")
    iso_res = run_part_a_single_condition(cfg, "isotropic")
    ax_res = run_part_a_single_condition(cfg, "axial_only")
    off_res = run_part_a_single_condition(cfg, "drive_off")

    for res in (rft_res, iso_res, ax_res, off_res):
        assert res["status"] == "completed"
        assert res["max_resource_conservation_error"] <= 1e-11
        assert res["max_cell_energy_conservation_error"] <= 1e-11
        assert res["cells_at_check"] == 4

    assert rft_res["profile_counts_at_check"] == {0: 2, 1: 1, 2: 1}
    assert rft_res["hinge_count_at_check"] == 2
    assert ax_res["hinge_count_at_check"] == 0

    expected_iso = analytical_isotropic_drift(
        iso_res["v0_com_x_post_bud"],
        drag=cfg.drag,
        dt=cfg.dt,
        substeps=iso_res["check_substeps_after_bud"],
    )
    assert abs(iso_res["delta_com_x_at_check"] - expected_iso) <= 1e-9
    assert rft_res["delta_com_x_at_check"] >= 1.0
    assert rft_res["delta_com_x_at_check"] - off_res["delta_com_x_at_check"] >= 0.8
    assert rft_res["delta_com_x_at_check"] - ax_res["delta_com_x_at_check"] >= 0.8
    assert rft_res["delta_com_x_at_check"] - iso_res["delta_com_x_at_check"] >= 0.8
