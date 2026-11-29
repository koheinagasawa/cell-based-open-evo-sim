import numpy as np
import pytest

from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.physics.inertial import PhysicalBond
from simulation.shared_lifecycle import (
    EnergyCostConfig,
    LifecycleAgent,
    ResourceGrid,
    ResourceGridConfig,
    SharedLifecycleInterpreter,
    SharedLifecycleWorld,
)


def make_lifecycle_genome(
    *,
    state_biases=(1.0, 0.0, 0.0, 0.0),
    bud_gate=0.0,
    bud_direction=(1.0, 0.0),
    contraction=0.0,
    reproduce_gate=0.0,
    reproduce_direction=(0.0, 1.0),
    connections=(),
) -> CPPNGenome:
    biases = [
        *state_biases,
        bud_gate,
        *bud_direction,
        contraction,
        reproduce_gate,
        *reproduce_direction,
    ]
    nodes = tuple(NodeGene(18 + i, "identity", b) for i, b in enumerate(biases))
    return CPPNGenome(18, 11, nodes, tuple(connections), tuple(range(18, 29)))


def events_by(world: SharedLifecycleWorld, event_name: str, status: str | None = None):
    return [
        e
        for e in world.events
        if e["event"] == event_name and (status is None or e["status"] == status)
    ]


def test_interpreter_validates_11_element_raw_vector_and_profiles():
    interp = SharedLifecycleInterpreter()
    raw = np.array([1, 2, 3, 4, 0.8, 1.0, 0.0, 2.5, 0.9, 0.0, -1.0], dtype=float)
    slots = interp.interpret(raw, profile=0)
    np.testing.assert_array_equal(slots["state"], [1, 2, 3, 4])
    np.testing.assert_array_equal(slots["bud"], [0.8, 1.0, 0.0])
    assert slots["contraction"] == 1.0
    np.testing.assert_array_equal(slots["reproduce"], [0.9, 0.0, -1.0])

    with pytest.raises(ValueError, match="profile"):
        interp.interpret(raw, profile=1)
    with pytest.raises(ValueError, match="11-element"):
        interp.interpret(np.zeros(8))
    with pytest.raises(ValueError, match="Raw Vector"):
        interp.interpret({"state": np.zeros(4)})
    with pytest.raises(ValueError, match="11-element"):
        bad = raw.copy()
        bad[8] = np.nan
        interp.interpret(bad)


def test_world_rejects_wrong_genome_dimensions_and_invalid_options():
    eight_out = CPPNGenome(
        18,
        8,
        tuple(NodeGene(18 + i, "identity", 0.0) for i in range(8)),
        (),
        tuple(range(18, 26)),
    )
    with pytest.raises(ValueError, match="18 inputs and 11 outputs"):
        SharedLifecycleWorld(eight_out)

    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="birth_profile"):
        SharedLifecycleWorld(g, birth_profile=2)
    with pytest.raises(ValueError, match="contraction_slot"):
        SharedLifecycleWorld(g, birth_profile=1, profile_one_contraction_slot=3)
    with pytest.raises(ValueError, match="birth_profile"):
        SharedLifecycleWorld(g, profile_one_contraction_slot=0)


def test_bud_only_grows_within_same_agent_with_bond_and_bud_events():
    g = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(g, seed=3, birth_profile=1)
    seed = world.cells[0]
    assert seed.is_seed is True
    assert seed.profile == 0
    assert len(world.agents) == 1

    world.step()

    assert len(world.agents) == 1
    assert len(world.cells) == 2
    assert len(events_by(world, "bud", "born")) == 1
    assert events_by(world, "agent_birth") == []

    child = world.cells[1]
    assert child.agent_id == seed.agent_id == "agent-000000"
    assert child.genome is seed.genome is world.root_agent.genome
    assert child.interpreter is seed.interpreter is world.root_agent.interpreter
    assert child.is_seed is False
    assert child.profile == 1
    np.testing.assert_allclose(child.development_position, (1.0, 0.0))
    np.testing.assert_array_equal(child.state, np.zeros(4))
    assert world.physics_solver.bonds == (PhysicalBond(seed.id, child.id),)
    assert seed.energy == pytest.approx(31.0)
    assert child.energy == pytest.approx(31.0)

    (born_event,) = events_by(world, "bud", "born")
    assert born_event["agent_id"] == "agent-000000"
    assert born_event["parent_cell_id"] == seed.id
    assert born_event["child_cell_id"] == child.id
    assert born_event["spent_cost"] == 1


def test_reproduce_only_creates_independent_offspring_agent_seed_without_bond():
    g = make_lifecycle_genome(
        contraction=-0.4,
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    world = SharedLifecycleWorld(
        g,
        seed=5,
        birth_profile=1,
        profile_one_contraction_slot=0,
    )
    parent_agent = world.root_agent
    parent_seed = world.cells[0]

    world.step()

    assert events_by(world, "bud") == []
    born_events = events_by(world, "agent_birth", "born")
    assert len(born_events) == 1
    assert len(world.agents) == 2
    assert len(world.cells) == 2

    child_agent = world.get_agent("agent-000001")
    assert isinstance(child_agent, LifecycleAgent)
    assert child_agent.parent_agent_id == parent_agent.id
    assert child_agent.generation == 1
    assert child_agent.birth_profile == parent_agent.birth_profile == 1
    assert (
        child_agent.profile_one_contraction_slot
        == parent_agent.profile_one_contraction_slot
        == 0
    )

    # Offspring genome and interpreter are independent copies, not shared references.
    assert child_agent.genome is not parent_agent.genome
    assert child_agent.genome.to_dict() == parent_agent.genome.to_dict()
    assert child_agent.interpreter is not parent_agent.interpreter

    child_seed = child_agent.cells[0]
    assert child_seed.agent_id == child_agent.id
    assert child_seed.genome is child_agent.genome
    assert child_seed.interpreter is child_agent.interpreter
    assert child_seed.is_seed is True
    assert child_seed.profile == 0
    assert child_seed.age == 0
    np.testing.assert_array_equal(child_seed.development_position, (0.0, 0.0))
    np.testing.assert_array_equal(child_seed.state, np.zeros(4))
    assert world.physics_solver.bonds == ()
    assert parent_seed.energy == pytest.approx(31.0)
    assert child_seed.energy == pytest.approx(31.0)

    (event,) = born_events
    assert event["parent_agent_id"] == parent_agent.id
    assert event["child_agent_id"] == child_agent.id
    assert event["generation"] == 1
    assert event["parent_cell_id"] == parent_seed.id
    assert event["child_cell_id"] == child_seed.id
    assert event["child_profile"] == 0
    assert event["child_birth_profile"] == 1
    assert event["development_position"] == [0.0, 0.0]

    # Mutating parent's genome reference does not leak into the offspring agent.
    mutated_parent_genome = make_lifecycle_genome(bud_gate=0.0, reproduce_gate=0.0)
    parent_agent.genome = mutated_parent_genome
    for cell in parent_agent.cells:
        cell.genome = mutated_parent_genome
    assert child_agent.genome.to_dict() == g.to_dict()

    # Offspring seed can independently reproduce a generation-2 grandchild.
    world.step()
    grandchild_agent = world.get_agent("agent-000002")
    assert grandchild_agent is not None
    assert grandchild_agent.parent_agent_id == child_agent.id
    assert grandchild_agent.generation == 2
    assert world.physics_solver.bonds == ()


def test_bud_and_reproduce_from_one_cell_and_offspring_independent_bud():
    # Suppress reproduce when development_position.x > 0 via input 0 -> output node 26
    # so bud_child (dev_pos=(1,0)) does not collide with offspring_seed's (dev_pos=(0,0)) bud.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 26, -2.0),),
    )
    world = SharedLifecycleWorld(g, seed=11, birth_profile=1)
    world.step()

    assert len(events_by(world, "bud", "born")) == 1
    assert len(events_by(world, "agent_birth", "born")) == 1
    assert len(world.agents) == 2
    assert len(world.cells) == 3

    seed, bud_child, offspring_seed = world.cells
    # Deterministic order: bud runs before reproduce on the same cell.
    assert bud_child.agent_id == "agent-000000"
    assert offspring_seed.agent_id == "agent-000001"
    assert bud_child.profile == 1
    assert offspring_seed.profile == 0
    assert world.physics_solver.bonds == (PhysicalBond(seed.id, bud_child.id),)

    # Energy deducted sequentially: 63 -> (63-1)/2 = 31 -> (31-1)/2 = 15.
    assert bud_child.energy == pytest.approx(31.0)
    assert seed.energy == pytest.approx(15.0)
    assert offspring_seed.energy == pytest.approx(15.0)

    # Next step: offspring_seed also buds within agent-000001 and applies inherited birth_profile=1.
    world.step()
    offspring_agent = world.get_agent("agent-000001")
    assert len(offspring_agent.cells) == 2
    offspring_bud = offspring_agent.cells[1]
    assert offspring_bud.is_seed is False
    assert offspring_bud.profile == 1
    np.testing.assert_allclose(offspring_bud.development_position, (1.0, 0.0))
    assert PhysicalBond(offspring_seed.id, offspring_bud.id) in world.physics_solver.bonds


def test_bud_and_reproduce_same_direction_rejects_second_with_overlap():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(1.0, 0.0),
    )
    world = SharedLifecycleWorld(g, seed=1)
    world.step()

    assert len(events_by(world, "bud", "born")) == 1
    rejected = events_by(world, "agent_birth", "rejected")
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "birth_overlap"
    assert rejected[0]["spent_cost"] == 0
    assert len(world.agents) == 1
    assert world.cells[0].energy == pytest.approx(31.0)


def test_reproduce_rejects_at_interval_end_when_bud_exhausts_energy():
    # initial_energy=2.0 -> after bud: (2-1)/2 = 0.5 < 1.0 -> reproduce rejected at interval end.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    world = SharedLifecycleWorld(g, seed=2, initial_energy=2.0)
    world.step()

    assert len(events_by(world, "bud", "born")) == 1
    rejected = events_by(world, "agent_birth", "rejected")
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "energy_limit"
    assert rejected[0]["spent_cost"] == 0
    assert len(world.agents) == 1
    assert world.cells[0].energy == pytest.approx(0.5)


def test_degree_limit_blocks_bud_but_not_reproduce():
    # Build a 5-cell star within agent-000000 by stepping with changing bud directions,
    # then verify the center cell (degree 4) gets degree_limit on bud while reproduce succeeds.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(0.0, 0.0),
        reproduce_gate=0.0,
        reproduce_direction=(1.0, 1.0),
        # Use state[0..1] to steer bud direction via input indices 2 and 3.
        state_biases=(0.0, 0.0, 0.0, 0.0),
        connections=(ConnectionGene(2, 23, 1.0), ConnectionGene(3, 24, 1.0)),
    )
    world = SharedLifecycleWorld(g, seed=0)
    center = world.cells[0]
    for dx, dy in (
        (1.0, 0.0),
        (0.5, float(np.sqrt(3.0) / 2.0)),
        (-0.5, float(np.sqrt(3.0) / 2.0)),
        (-1.0, 0.0),
    ):
        center.state[0] = dx
        center.state[1] = dy
        world.step()
        # Keep non-center cells quiet on bud.
        for c in world.cells[1:]:
            c.state[0] = 0.0
            c.state[1] = 0.0

    assert sum(center.id in (b.first, b.second) for b in world.physics_solver.bonds) == 4

    # Replace agent genome so only center triggers both bud (blocked by degree) and reproduce.
    both = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(0.0, -1.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, -1.0),
    )
    world.root_agent.genome = both
    for c in world.root_agent.cells:
        c.genome = both
        if c is not center:
            c.energy = 0.0

    world.step()

    bud_rejected = [
        e
        for e in events_by(world, "bud", "rejected")
        if e["parent_cell_id"] == center.id and e["reason"] == "degree_limit"
    ]
    assert len(bud_rejected) == 1
    repro_born = [
        e
        for e in events_by(world, "agent_birth", "born")
        if e["parent_cell_id"] == center.id
    ]
    assert len(repro_born) == 1
    assert len(world.agents) == 2


def test_deterministic_replay_and_snapshot_lineage_across_independent_worlds():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    w1 = SharedLifecycleWorld(g.copy(), seed=17, birth_profile=1)
    w2 = SharedLifecycleWorld(g.copy(), seed=17, birth_profile=1)

    for _ in range(3):
        w1.step()
        w2.step()

    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    snap = w1.snapshot()
    assert len(snap["agents"]) >= 2
    assert snap["agents"][0]["parent_agent_id"] is None
    assert snap["agents"][0]["generation"] == 0
    assert snap["agents"][1]["parent_agent_id"] == "agent-000000"
    assert snap["agents"][1]["generation"] == 1


def test_zero_direction_and_cell_limit_rejections_for_reproduce():
    zero_dir = make_lifecycle_genome(
        reproduce_gate=1.0, reproduce_direction=(0.0, 0.0)
    )
    w_zero = SharedLifecycleWorld(zero_dir, seed=0)
    w_zero.step()
    rejected = events_by(w_zero, "agent_birth", "rejected")
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "zero_direction"
    assert rejected[0]["spent_cost"] == 0
    assert len(w_zero.agents) == 1

    repro = make_lifecycle_genome(
        reproduce_gate=1.0, reproduce_direction=(1.0, 0.0)
    )
    w_cap = SharedLifecycleWorld(repro, seed=0, max_cells=1)
    w_cap.step()
    cap_rejected = events_by(w_cap, "agent_birth", "rejected")
    assert len(cap_rejected) == 1
    assert cap_rejected[0]["reason"] == "cell_limit"
    assert cap_rejected[0]["spent_cost"] == 0
    assert len(w_cap.agents) == 1


def test_profile_is_fixed_at_birth_and_failure_marks_pending_spawns_unexecuted():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    world = SharedLifecycleWorld(g, seed=0, birth_profile=1)
    world.step()
    seed, bud_child, offspring_seed = world.cells
    with pytest.raises(AttributeError):
        seed.profile = 1
    with pytest.raises(AttributeError):
        bud_child.profile = 0
    with pytest.raises(AttributeError):
        offspring_seed.profile = 1

    # Excessive external force triggers PhysicsFailure before spawn finalization.
    failing = SharedLifecycleWorld(g.copy(), seed=0, birth_profile=1)
    with pytest.raises(FloatingPointError):
        failing.step(external_forces={"cell-000000": (1e4, 0.0)})

    assert failing.failed is True
    assert len(failing.agents) == 1
    assert len(failing.cells) == 1
    assert failing.pending_spawns == []
    assert len(events_by(failing, "bud", "unexecuted")) == 1
    assert len(events_by(failing, "agent_birth", "unexecuted")) == 1
    assert any(e["event"] == "failure" for e in failing.events)


def test_non_seed_cell_reproduce_resets_seed_and_inherits_interpreter_slot_independently():
    # Two-step developmental cycle via development_position.x (input 0):
    # - Seed cells (dev_pos.x == 0) bud once (node 22 suppressed when dev_pos.x > 0).
    # - Non-seed cells (dev_pos.x > 0) reproduce (node 26 activated by input 0).
    g = make_lifecycle_genome(
        state_biases=(0.75, 0.25, 0.0, 0.0),
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        contraction=-0.5,
        reproduce_gate=0.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 22, -2.0), ConnectionGene(0, 26, 1.0)),
    )
    world = SharedLifecycleWorld(
        g, seed=7, birth_profile=1, profile_one_contraction_slot=0
    )

    world.step()
    assert len(world.agents) == 1
    assert len(world.cells) == 2
    parent_seed, parent_bud = world.cells
    assert parent_bud.is_seed is False
    assert parent_bud.profile == 1
    np.testing.assert_allclose(parent_bud.development_position, (1.0, 0.0))

    # Step 2: parent_bud (dev_pos=(1,0), profile=1, nonzero state after sense/act) reproduces.
    world.step()
    assert not np.allclose(parent_bud.state, 0.0)
    born = events_by(world, "agent_birth", "born")
    assert len(born) == 1
    assert born[0]["parent_cell_id"] == parent_bud.id

    child_agent = world.get_agent("agent-000001")
    assert child_agent is not None
    child_seed = child_agent.cells[0]
    assert child_seed.is_seed is True
    assert child_seed.profile == 0
    np.testing.assert_array_equal(child_seed.development_position, (0.0, 0.0))
    np.testing.assert_array_equal(child_seed.state, np.zeros(4))

    # Cross-agent neighbors do not appear in bond-based 18-element inputs.
    child_inputs = world.inputs_for(child_seed.id)
    np.testing.assert_array_equal(child_inputs[6:14], np.zeros(8))
    np.testing.assert_array_equal(child_inputs[14:18], np.zeros(4))
    parent_bud_inputs = world.inputs_for(parent_bud.id)
    # parent_bud has only same-agent bonds (parent_seed and its own bud), never child_seed.
    bonded_ids = {
        b.second if b.first == parent_bud.id else b.first
        for b in world.physics_solver.bonds
        if parent_bud.id in (b.first, b.second)
    }
    assert child_seed.id not in bonded_ids
    assert int(np.sum(parent_bud_inputs[14:18])) == len(bonded_ids)

    # Mutate parent interpreter slot assignment; offspring must retain inherited slot 0.
    world.root_agent.interpreter.profiles[1].slot_defs["contraction"] = 7

    # Step 3: child_seed buds a profile=1 cell; Step 4: that bud evaluates with slot 0.
    world.step()
    assert len(child_agent.cells) == 2
    child_bud = child_agent.cells[1]
    assert child_bud.profile == 1
    world.step()
    assert child_seed.output_slots["contraction"] == pytest.approx(-0.5)
    assert child_bud.output_slots["contraction"] == pytest.approx(0.75)


def test_lifecycle_agent_validation_and_membership_swap_detection():
    eight_out = CPPNGenome(
        18,
        8,
        tuple(NodeGene(18 + i, "identity", 0.0) for i in range(8)),
        (),
        tuple(range(18, 26)),
    )
    with pytest.raises(ValueError, match="18 inputs and 11 outputs"):
        LifecycleAgent(eight_out)

    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(0.0, 1.0))
    with pytest.raises(ValueError, match="parent_agent_id"):
        LifecycleAgent(g, generation=0, parent_agent_id="agent-000000")
    with pytest.raises(ValueError, match="parent_agent_id"):
        LifecycleAgent(g, generation=1, parent_agent_id=None)

    world = SharedLifecycleWorld(g, seed=0)
    world.step()
    a0 = world.get_agent("agent-000000")
    a1 = world.get_agent("agent-000001")
    # Swapping cell membership lists across agents must be rejected on next step.
    a0.cells, a1.cells = a1.cells, a0.cells
    with pytest.raises(ValueError, match="membership"):
        world.step()


def assert_balance_conservation(world: SharedLifecycleWorld) -> None:
    """Verify exact per-interval and cumulative resource/energy conservation."""
    for entry in world.balance_history:
        res_delta = entry["resource_after"] - entry["resource_before"]
        assert res_delta == pytest.approx(
            entry["regenerated"] - entry["intake"], abs=1e-9
        )
        cell_delta = entry["cell_energy_after"] - entry["cell_energy_before"]
        expected_cell_delta = (
            entry["intake"]
            - entry["maintenance_paid"]
            - entry["action_paid"]
            - entry["bud_cost_paid"]
            - entry["reproduce_cost_paid"]
        )
        assert cell_delta == pytest.approx(expected_cell_delta, abs=1e-9)

    cum = world.cumulative_balance
    assert (cum["current_resource"] - cum["initial_resource"]) == pytest.approx(
        cum["regenerated"] - cum["intake"], abs=1e-9
    )
    assert (cum["current_cell_energy"] - cum["initial_energy"]) == pytest.approx(
        cum["intake"]
        - cum["maintenance_paid"]
        - cum["action_paid"]
        - cum["bud_cost_paid"]
        - cum["reproduce_cost_paid"],
        abs=1e-9,
    )


def test_resource_grid_and_cost_config_validation():
    with pytest.raises(ValueError, match="width"):
        ResourceGridConfig(
            width=0,
            height=3,
            cell_size=1.0,
            capacity=5.0,
            regen_per_interval=1.0,
            max_intake_per_cell=1.0,
        )
    with pytest.raises(ValueError, match="initial_fill"):
        ResourceGridConfig(
            width=3,
            height=3,
            cell_size=1.0,
            capacity=5.0,
            regen_per_interval=1.0,
            max_intake_per_cell=1.0,
            initial_fill=1.5,
        )
    with pytest.raises(ValueError, match="reproduce_min_energy"):
        EnergyCostConfig(reproduce_cost=4.0, reproduce_min_energy=3.0)
    with pytest.raises(ValueError, match="maintenance_cost"):
        EnergyCostConfig(maintenance_cost=-0.1)

    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="energy_max"):
        SharedLifecycleWorld(g, initial_energy=10.0, energy_max=5.0)


def test_intake_maintenance_action_cost_and_drive_off_comparison():
    g = make_lifecycle_genome(contraction=0.8)
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=10.0,
        regen_per_interval=0.5,
        max_intake_per_cell=2.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        contraction_cost_rate=0.5,
        bud_cost=1.0,
        reproduce_cost=3.0,
        reproduce_min_energy=5.0,
    )
    active = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=4.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        drive_off=False,
    )
    passive = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=4.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        drive_off=True,
    )

    for _ in range(3):
        active.step()
        passive.step()

    assert_balance_conservation(active)
    assert_balance_conservation(passive)

    # Active pays action cost 0.5 * |0.8| = 0.4 per step; drive_off pays 0.
    assert active.balance_history[0]["intake"] == pytest.approx(2.0)
    assert active.balance_history[0]["maintenance_paid"] == pytest.approx(0.4)
    assert active.balance_history[0]["action_paid"] == pytest.approx(0.4)
    assert active.balance_history[0]["regenerated"] == pytest.approx(0.5)
    assert passive.balance_history[0]["action_paid"] == pytest.approx(0.0)
    assert passive.cells[0].energy > active.cells[0].energy
    assert active.cumulative_balance["action_paid"] == pytest.approx(1.2)
    assert passive.cumulative_balance["action_paid"] == pytest.approx(0.0)


def test_intake_enables_reproduction_beyond_initial_energy_with_higher_reproduce_cost():
    # Start with initial_energy=2.0, below reproduce_min_energy=5.0.
    # Cell must accumulate resource intake before reproduction succeeds.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=10.0,
        regen_per_interval=2.0,
        max_intake_per_cell=2.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.5,
        contraction_cost_rate=0.0,
        bud_cost=1.0,
        reproduce_cost=3.0,
        reproduce_min_energy=5.0,
    )
    world = SharedLifecycleWorld(
        g,
        seed=4,
        initial_energy=2.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )

    # Step 1: 2.0 + 2.0 (intake) - 0.5 (maint) = 3.5 < 5.0 -> rejected.
    world.step()
    assert len(world.agents) == 1
    assert len(events_by(world, "agent_birth", "rejected")) == 1
    assert events_by(world, "agent_birth", "rejected")[0]["reason"] == "energy_limit"
    assert world.cells[0].energy == pytest.approx(3.5)

    # Step 2: 3.5 + 2.0 - 0.5 = 5.0 >= 5.0 -> reproduces!
    # Cost 3.0 deducted -> remaining 2.0 split evenly -> parent 1.0, child 1.0.
    world.step()
    assert len(world.agents) == 2
    born = events_by(world, "agent_birth", "born")
    assert len(born) == 1
    assert born[0]["spent_cost"] == pytest.approx(3.0)
    assert world.cells[0].energy == pytest.approx(1.0)
    assert world.cells[1].energy == pytest.approx(1.0)
    # Intake already exceeds initial_energy, proving post-initial-energy accounting.
    assert world.cumulative_balance["intake"] == pytest.approx(4.0)
    assert world.cumulative_balance["initial_energy"] == pytest.approx(2.0)
    assert world.cumulative_balance["reproduce_cost_paid"] == pytest.approx(3.0)
    assert_balance_conservation(world)


def test_shortfall_is_recorded_explicitly_when_energy_hits_zero():
    g = make_lifecycle_genome(contraction=1.0)
    res_cfg = ResourceGridConfig(
        width=3,
        height=3,
        cell_size=1.0,
        capacity=1.0,
        regen_per_interval=0.0,
        max_intake_per_cell=0.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.8,
        contraction_cost_rate=0.6,
    )
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=1.0,
        energy_max=5.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )

    world.step()
    # Maintenance takes 0.8 (leaving 0.2), then action pays 0.2 with 0.4 shortfall.
    assert world.cells[0].energy == pytest.approx(0.0)
    entry = world.balance_history[0]
    assert entry["maintenance_paid"] == pytest.approx(0.8)
    assert entry["maintenance_shortfall"] == pytest.approx(0.0)
    assert entry["action_paid"] == pytest.approx(0.2)
    assert entry["action_shortfall"] == pytest.approx(0.4)
    assert_balance_conservation(world)

    # Next step at 0 energy: full maintenance and action shortfalls.
    world.step()
    entry2 = world.balance_history[1]
    assert world.cells[0].energy == pytest.approx(0.0)
    assert entry2["maintenance_paid"] == pytest.approx(0.0)
    assert entry2["maintenance_shortfall"] == pytest.approx(0.8)
    assert entry2["action_paid"] == pytest.approx(0.0)
    assert entry2["action_shortfall"] == pytest.approx(0.6)
    assert_balance_conservation(world)


def test_same_tile_proportional_sharing_vs_adjacent_tile_spread_and_out_of_bounds():
    # Compare two cells sharing one scarce tile vs occupying distinct tiles.
    # Tile size 3.0 puts (0,0) and (1,0) in the same center tile [-1.5, 1.5).
    # Tile size 1.0 puts (0,0) in [-0.5, 0.5) and (1,0) in [0.5, 1.5).
    g = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    cost_cfg = EnergyCostConfig(maintenance_cost=0.0, bud_cost=1.0)
    shared_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=3.0,
        capacity=1.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.0,
    )
    spread_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=1.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.0,
    )

    # Suppress budding after step 1 so exactly two cells compete in step 2.
    quiet = make_lifecycle_genome(bud_gate=0.0)

    w_shared = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=5.0,
        energy_max=10.0,
        resource_config=shared_cfg,
        cost_config=cost_cfg,
    )
    w_spread = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=5.0,
        energy_max=10.0,
        resource_config=spread_cfg,
        cost_config=cost_cfg,
    )
    w_shared.step()
    w_spread.step()

    # Refill grids to exact 1.0 per tile so step 2 tests pure two-cell competition.
    w_shared.resource_grid.amounts.fill(1.0)
    w_spread.resource_grid.amounts.fill(1.0)
    for w in (w_shared, w_spread):
        w.root_agent.genome = quiet.copy()
        for c in w.cells:
            c.genome = w.root_agent.genome

    w_shared.step()
    w_spread.step()

    # Same tile: 1.0 split equally -> 0.5 each (total intake 1.0).
    assert w_shared.balance_history[-1]["intake"] == pytest.approx(1.0)
    assert w_shared.cells[0].energy == pytest.approx(w_shared.cells[1].energy)
    # Distinct tiles: each cell gets full 1.0 -> total intake 2.0.
    assert w_spread.balance_history[-1]["intake"] == pytest.approx(2.0)
    assert w_spread.cells[0].energy == pytest.approx(w_spread.cells[1].energy)
    assert w_spread.cells[0].energy > w_shared.cells[0].energy

    # Verify order-invariance of proportional sharing directly on ResourceGrid.
    grid_a = ResourceGrid(shared_cfg)
    grid_b = ResourceGrid(shared_cfg)
    grid_a.amounts.fill(1.0)
    grid_b.amounts.fill(1.0)

    class _DummyCell:
        def __init__(self, cid, pos, energy, emax):
            self.id = cid
            self.position = np.asarray(pos, dtype=float)
            self.energy = float(energy)
            self.energy_max = float(emax)

    c1_a = _DummyCell("c1", (0.0, 0.0), 1.0, 10.0)
    c2_a = _DummyCell("c2", (0.2, 0.0), 9.5, 10.0)  # demand 0.5 vs c1 demand 1.0
    oob_a = _DummyCell("oob", (100.0, 100.0), 0.0, 10.0)
    taken_a, per_a = grid_a.harvest([c1_a, c2_a, oob_a])

    c1_b = _DummyCell("c1", (0.0, 0.0), 1.0, 10.0)
    c2_b = _DummyCell("c2", (0.2, 0.0), 9.5, 10.0)
    oob_b = _DummyCell("oob", (100.0, 100.0), 0.0, 10.0)
    taken_b, per_b = grid_b.harvest([oob_b, c2_b, c1_b])

    assert taken_a == pytest.approx(1.0)
    assert taken_b == pytest.approx(taken_a)
    assert per_a["c1"] == pytest.approx(2.0 / 3.0)
    assert per_a["c2"] == pytest.approx(1.0 / 3.0)
    assert per_a["oob"] == 0.0
    assert per_a == pytest.approx(per_b)


def test_resource_world_deterministic_replay_and_snapshot_fields():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        contraction=-0.3,
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=6.0,
        regen_per_interval=1.0,
        max_intake_per_cell=1.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.2,
        contraction_cost_rate=0.5,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    w1 = SharedLifecycleWorld(
        g.copy(),
        seed=23,
        initial_energy=5.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )
    w2 = SharedLifecycleWorld(
        g.copy(),
        seed=23,
        initial_energy=5.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )

    for _ in range(4):
        w1.step()
        w2.step()

    assert w1.snapshot() == w2.snapshot()
    assert w1.balance_history == w2.balance_history
    assert_balance_conservation(w1)
    snap = w1.snapshot()
    assert snap["resources"] is not None
    assert snap["resources"]["width"] == 5
    assert snap["resources"]["height"] == 5
    assert len(snap["resources"]["amounts"]) == 5
    assert snap["last_interval_balance"] == w1.balance_history[-1]
    assert snap["cumulative_balance"] == w1.cumulative_balance


def test_starved_reservation_does_not_block_later_cell_slot_under_max_cells():
    # Purely natural setup (no manual energy/resource edits):
    # Step 1: seed (0,0) consumes its tile's full capacity (2.0), then buds c1 at (1,0).
    #   After Step 1: tile(0,0)=0.0 (depleted), tile(1,0)=2.0 (untouched),
    #   c0.energy == c1.energy == (2.0 + 2.0 - 1.0) / 2 == 1.5.
    # Step 2 (max_cells=3, 1 free slot left, reproduce_min_energy=2.0):
    #   Both c0 and c1 pass optimistic reservation (1.5 + max_intake(2.0) >= 2.0),
    #   then c0 gets 0 intake -> energy_limit rejection at interval end,
    #   while c1 gets 2.0 intake (3.5 >= 2.0) and claims the remaining cell slot.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=0.0,
        reproduce_direction=(0.0, 1.0),
        # Step 1 (state[0]==0): bud fires, reproduce off.
        # Step 2 (state[0]==1): bud suppressed, reproduce fires.
        state_biases=(1.0, 0.0, 0.0, 0.0),
        connections=(ConnectionGene(2, 22, -2.0), ConnectionGene(2, 26, 1.0)),
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=2.0,
        regen_per_interval=0.0,
        max_intake_per_cell=2.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.0,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=2.0,
    )
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=2.0,
        energy_max=10.0,
        max_cells=3,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )
    world.step()
    assert len(world.cells) == 2
    c0, c1 = world.cells
    assert c0.energy == pytest.approx(1.5)
    assert c1.energy == pytest.approx(1.5)

    # Step 2: c1 still has state[0]==0 -> bud fires on c1, while c0 has state[0]==1 -> reproduce.
    # Use a shared quiet-bud / active-reproduce genome for step 2 without touching energy or grid.
    repro = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(0.0, 1.0))
    world.root_agent.genome = repro
    for c in world.cells:
        c.genome = repro

    world.step()

    assert len(world.cells) == 3
    assert len(world.agents) == 2
    rejected = [
        e
        for e in events_by(world, "agent_birth", "rejected")
        if e["control_interval"] == 1 and e["parent_cell_id"] == c0.id
    ]
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "energy_limit"
    born = [
        e
        for e in events_by(world, "agent_birth", "born")
        if e["control_interval"] == 1 and e["parent_cell_id"] == c1.id
    ]
    assert len(born) == 1
    assert_balance_conservation(world)


def test_spawn_phase_failure_preserves_cumulative_balance_and_completed_history():
    # Trigger PhysicsFailure during _finish_spawn (after intake and metabolism have run)
    # by placing the parent near the InertialPhysicsConfig.max_distance (100.0) boundary.
    g = make_lifecycle_genome(
        contraction=0.5,
        reproduce_gate=1.0,
        reproduce_direction=(1.0, 0.0),
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.3,
        contraction_cost_rate=0.4,
        reproduce_cost=1.0,
        reproduce_min_energy=2.0,
    )
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=8.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
    )
    # Complete one normal interval first.
    world.step()
    assert len(world.balance_history) == 1
    assert_balance_conservation(world)

    # Move the seed (birth_order=0) just inside max_distance=100 so physics succeeds,
    # while spawning at x + 1.0 exceeds max_distance during _finish_spawn.
    seed = world.cells[0]
    seed.position = np.array([99.5, 0.0], dtype=float)
    seed.velocity = np.array([0.0, 0.0], dtype=float)

    with pytest.raises(FloatingPointError):
        world.step()

    assert world.failed is True
    assert world.failure["phase"] == "spawn"
    # Unfinished interval is not appended to balance_history.
    assert len(world.balance_history) == 1
    assert world.time == 1
    # Cumulative balance (both live and in failure snapshot) still satisfies conservation.
    assert_balance_conservation(world)
    fail_cum = world.failure["state"]["cumulative_balance"]
    assert fail_cum == world.cumulative_balance


def test_out_of_bounds_world_step_default_compatibility_and_rounding_conservation():
    # 1. Default P5-01 world (no resource_config / cost_config) satisfies conservation.
    g_bud = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    legacy_world = SharedLifecycleWorld(g_bud, seed=0)
    legacy_world.step()
    assert legacy_world.snapshot()["resources"] is None
    assert_balance_conservation(legacy_world)

    # 2. Out-of-bounds cell inside SharedLifecycleWorld.step() takes 0 intake.
    g_quiet = make_lifecycle_genome()
    small_grid = ResourceGridConfig(
        width=1,
        height=1,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.0,
        max_intake_per_cell=2.0,
    )
    cost_cfg = EnergyCostConfig(maintenance_cost=0.25)
    oob_world = SharedLifecycleWorld(
        g_quiet,
        seed=0,
        initial_energy=3.0,
        energy_max=10.0,
        resource_config=small_grid,
        cost_config=cost_cfg,
    )
    oob_world.cells[0].position = np.array([5.0, 5.0], dtype=float)
    oob_world.step()
    assert oob_world.balance_history[0]["intake"] == 0.0
    assert oob_world.cells[0].energy == pytest.approx(2.75)
    assert_balance_conservation(oob_world)

    # 3. Floating-point rounding upper-bound case on ResourceGrid.harvest.
    round_cfg = ResourceGridConfig(
        width=1,
        height=1,
        cell_size=1.0,
        capacity=0.7,
        regen_per_interval=0.0,
        max_intake_per_cell=0.7,
    )
    grid = ResourceGrid(round_cfg)

    class _Cell:
        def __init__(self):
            self.id = "cell-000000"
            self.position = np.array([0.0, 0.0], dtype=float)
            self.energy = 9.0
            self.energy_max = 10.0

    c = _Cell()
    before_res = grid.total_resource
    taken, _ = grid.harvest([c])
    assert taken <= before_res
    assert (before_res - grid.total_resource) == pytest.approx(taken, abs=1e-15)
    assert (c.energy - 9.0) == pytest.approx(taken, abs=1e-15)





