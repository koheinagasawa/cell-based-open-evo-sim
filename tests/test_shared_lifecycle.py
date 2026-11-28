import numpy as np
import pytest

from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.physics.inertial import PhysicalBond
from simulation.shared_lifecycle import (
    LifecycleAgent,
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



