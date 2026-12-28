from itertools import permutations

import numpy as np
import pytest

from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    PhysicalBond,
    PhysicsFailure,
)
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    LifecycleAgent,
    ResourceGrid,
    ResourceGridConfig,
    SeparationConfig,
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


def test_two_founders_have_independent_seeds_and_distinct_roots_after_death():
    g = make_lifecycle_genome(reproduce_gate=1.0)
    positions = ((-1.0, -1.0), (1.0, 1.0))
    world = SharedLifecycleWorld(
        g,
        second_genome=g,
        founder_positions=positions,
        initial_energy=6.0,
        death_config=DeathConfig(max_age=2),
    )
    first, second = world.agents.values()
    assert world.root_agent is first
    assert first.genome is not second.genome
    assert first.interpreter is not second.interpreter
    assert world.events == [] and not world.physics_solver.bonds
    assert world.last_completed_snapshot == world.snapshot()
    assert world.cumulative_balance["initial_energy"] == 12.0
    for i, (agent, cell) in enumerate(
        zip(world.agents.values(), world.cells, strict=True)
    ):
        assert agent.generation == 0 and agent.parent_agent_id is None
        assert agent.cells == [cell] and cell.is_seed
        assert cell.age == cell.profile == 0
        assert cell.energy == cell.energy_max == 6.0
        np.testing.assert_array_equal(cell.position, positions[i])
        np.testing.assert_array_equal(cell.development_position, (0, 0))
        np.testing.assert_array_equal(cell.velocity, (0, 0))
        np.testing.assert_array_equal(cell.state, np.zeros(4))

    world.step()
    assert [e["child_cell_id"] for e in events_by(world, "agent_birth", "born")] == [
        "cell-000002",
        "cell-000003",
    ]
    world.step()
    lineage = world.agent_lineage
    assert [e["generation"] for e in lineage] == [0, 0, 1, 1, 2, 2]
    assert [e["founder_agent_id"] for e in lineage] == [first.id, second.id] * 3
    assert [e["alive"] for e in lineage] == [False, False, True, True, True, True]
    assert_balance_conservation(world)


def test_founder_positions_are_paired_validated_and_seed_rng_by_location():
    g = make_lifecycle_genome()
    positions = ((0.0, 0.0), (1.0, 0.0))
    for kwargs in (
        {"second_genome": g},
        {"founder_positions": positions},
        {"second_genome": g, "founder_positions": positions, "max_cells": 1},
        {
            "second_genome": CPPNGenome(
                1, 1, (NodeGene(1, "identity", 0.0),), (), (1,)
            ),
            "founder_positions": positions,
        },
    ):
        with pytest.raises(ValueError):
            SharedLifecycleWorld(g, **kwargs)
    for invalid in (
        ((0, 0),),
        ((0, 0), (1, 2, 3)),
        ((0, 0), (np.nan, 0)),
        ((0, 0), (0.999, 0)),
        ((0, 0), (True, 0)),
    ):
        with pytest.raises(ValueError, match="founder_positions"):
            SharedLifecycleWorld(g, second_genome=g, founder_positions=invalid)
    solo = SharedLifecycleWorld(g, initial_energy=6.0)
    assert solo.cumulative_balance["initial_energy"] == 6.0
    assert "founder_agent_id" not in solo.agent_lineage[0]
    paired = SharedLifecycleWorld(g, second_genome=g, founder_positions=positions[::-1])
    np.testing.assert_array_equal(
        paired.cells[1].rng.random(3), solo.cells[0].rng.random(3)
    )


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
    with pytest.raises(ValueError, match="18, 22, or 26 inputs and 11 outputs"):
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
        corpse_ret = entry.get("corpse_energy_returned", 0.0)
        death_lost = entry.get("death_energy_lost", 0.0)
        assert -1e-12 <= corpse_ret <= death_lost + 1e-12
        res_delta = entry["resource_after"] - entry["resource_before"]
        assert res_delta == pytest.approx(
            entry["regenerated"] - entry["intake"] + corpse_ret, abs=1e-9
        )
        cell_delta = entry["cell_energy_after"] - entry["cell_energy_before"]
        expected_cell_delta = (
            entry["intake"]
            - entry["maintenance_paid"]
            - entry["action_paid"]
            - entry["bud_cost_paid"]
            - entry["reproduce_cost_paid"]
            - death_lost
        )
        assert cell_delta == pytest.approx(expected_cell_delta, abs=1e-9)

    cum = world.cumulative_balance
    cum_corpse = cum.get("corpse_energy_returned", 0.0)
    assert (cum["current_resource"] - cum["initial_resource"]) == pytest.approx(
        cum["regenerated"] - cum["intake"] + cum_corpse, abs=1e-9
    )
    assert (cum["current_cell_energy"] - cum["initial_energy"]) == pytest.approx(
        cum["intake"]
        - cum["maintenance_paid"]
        - cum["action_paid"]
        - cum["bud_cost_paid"]
        - cum["reproduce_cost_paid"]
        - cum.get("death_energy_lost", 0.0),
        abs=1e-9,
    )
    event_corpse_sum = sum(
        float(e.get("corpse_energy_returned", 0.0))
        for e in world.events
        if e["event"] == "cell_death"
    )
    assert event_corpse_sum == pytest.approx(cum_corpse, abs=1e-9)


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


@pytest.mark.parametrize("stock, expected", [(1.0, 1), (2.0, 0), (0.0, 0)])
def test_shared_scarce_tiles_require_two_actual_recipients_before_death(
    stock, expected
):
    g = make_lifecycle_genome()
    world = SharedLifecycleWorld(
        g,
        second_genome=g,
        founder_positions=((-0.5, 0), (0.5, 0)),
        initial_energy=1.0,
        energy_max=2.0,
        resource_config=ResourceGridConfig(1, 1, 3.0, 2.0, 0.0, 1.0, stock / 2.0),
        death_config=DeathConfig(max_age=1),
    )
    world.step()
    assert world.extinct
    assert world.balance_history[0]["intake"] == stock
    assert world.balance_history[0]["shared_scarce_tiles"] == expected
    world.step()
    assert world.balance_history[1]["shared_scarce_tiles"] == 0
    assert_balance_conservation(world)


def test_scarce_sharing_counts_tiles_not_agent_pairs_and_preserves_allocation():
    def setup(second_demand):
        world = SharedLifecycleWorld(
            make_lifecycle_genome(reproduce_gate=1.0),
            second_genome=make_lifecycle_genome(),
            founder_positions=((-1.0, 0), (1.0, 0)),
            initial_energy=6.0,
            max_cells=3,
            resource_config=ResourceGridConfig(1, 1, 5.0, 1.0, 0.0, 1.5),
        )
        world.step()
        for cell, demand in zip(world.cells, (1.5, second_demand, 0.5), strict=True):
            cell.energy = 6.0 - demand
        return world

    observed, plain = setup(1.0), setup(1.0)
    recipients = {}
    result = observed.resource_grid.harvest(
        observed.cells, scarce_recipients=recipients
    )
    assert result == plain.resource_grid.harvest(plain.cells)
    assert [c.energy for c in observed.cells] == [c.energy for c in plain.cells]
    np.testing.assert_array_equal(
        observed.resource_grid.amounts, plain.resource_grid.amounts
    )
    assert recipients == {(0, 0): [c.id for c in observed.cells]}
    assert [result[1][c.id] for c in observed.cells] == pytest.approx(
        [0.5, 1 / 3, 1 / 6]
    )

    for second_demand, expected in ((1.0, 1), (0.0, 0)):
        world = setup(second_demand)
        world.step()
        assert world.balance_history[-1]["shared_scarce_tiles"] == expected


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


def test_death_config_validation():
    with pytest.raises(ValueError, match="kill_at_zero_energy"):
        DeathConfig(kill_at_zero_energy="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_age"):
        DeathConfig(max_age=0)
    with pytest.raises(ValueError, match="max_age"):
        DeathConfig(max_age=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one death condition"):
        DeathConfig(kill_at_zero_energy=False, max_age=None)

    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="death_config"):
        SharedLifecycleWorld(g, death_config="invalid")  # type: ignore[arg-type]


def test_starvation_kills_cell_cancels_pending_spawn_and_continues_after_extinction():
    # Cell has energy=1.0, maintenance=0.6, contraction_cost=0.6 (contraction=1.0).
    # It reserves a bud (optimistic energy 1.0 - 0.6 = 0.4 < 1.0 -> use bud_cost=0.3
    # so reservation succeeds, then action cost drains energy to 0.0 -> dies before spawn).
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        contraction=1.0,
    )
    res_cfg = ResourceGridConfig(
        width=3,
        height=3,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.5,
        max_intake_per_cell=0.0,
        initial_fill=0.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.6,
        contraction_cost_rate=0.6,
        bud_cost=0.3,
    )
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=1.0,
        energy_max=5.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True),
    )

    world.step()

    assert world.failed is False
    assert world.extinct is True
    assert world.cells == []
    assert world.agents == {}
    assert world.physics_solver.bonds == ()

    # Pending bud reservation must be rejected as parent_dead with 0 spent cost.
    bud_rej = events_by(world, "bud", "rejected")
    assert len(bud_rej) == 1
    assert bud_rej[0]["reason"] == "parent_dead"
    assert bud_rej[0]["spent_cost"] == 0.0

    # cell_death and agent_death events recorded consistently.
    cell_deaths = [e for e in world.events if e["event"] == "cell_death"]
    agent_deaths = [e for e in world.events if e["event"] == "agent_death"]
    assert len(cell_deaths) == 1
    assert cell_deaths[0]["cell_id"] == "cell-000000"
    assert cell_deaths[0]["agent_id"] == "agent-000000"
    assert cell_deaths[0]["reason"] == "energy_depleted"
    assert cell_deaths[0]["reasons"] == ["energy_depleted"]
    assert cell_deaths[0]["energy_lost"] == pytest.approx(0.0)
    assert len(agent_deaths) == 1
    assert agent_deaths[0]["agent_id"] == "agent-000000"
    assert agent_deaths[0]["last_cell_id"] == "cell-000000"
    assert agent_deaths[0]["death_control_interval"] == 0

    snap = world.snapshot()
    assert snap["extinct"] is True
    assert snap["active_agent_count"] == 0
    assert snap["dead_agent_count"] == 1
    assert len(snap["agent_lineage"]) == 1
    assert snap["agent_lineage"][0]["alive"] is False
    assert snap["agent_lineage"][0]["death_control_interval"] == 0
    assert_balance_conservation(world)

    # Stepping after extinction must succeed cleanly and keep regenerating resources.
    res_before = world.resource_grid.total_resource
    world.step()
    assert world.failed is False
    assert world.extinct is True
    assert world.time == 2
    assert world.resource_grid.total_resource > res_before
    assert_balance_conservation(world)


def test_partial_multicell_death_cleans_bonds_and_preserves_agent_membership():
    # Build a 3-cell chain: c0 -- c1 -- c2 within agent-000000.
    # Then kill the middle cell c1 via max_age? Better: kill c0 (oldest) via max_age=3
    # where c0 is bonded to c1 and c2 (star/V shape: c1 -- c0 -- c2) so removing c0
    # splits the bond graph into two disconnected surviving cells c1 and c2!
    g_right = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(0.0, 0.0),
        state_biases=(0.0, 0.0, 0.0, 0.0),
        connections=(ConnectionGene(2, 23, 1.0), ConnectionGene(3, 24, 1.0)),
    )
    world = SharedLifecycleWorld(
        g_right,
        seed=0,
        initial_energy=20.0,
        energy_max=20.0,
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=1.0),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=3),
    )
    c0 = world.cells[0]
    # Step 1: c0 buds c1 to +x (c0 age becomes 1, c1 age 0).
    c0.state[0] = 1.0
    world.step()
    assert len(world.cells) == 2
    c1 = world.cells[1]

    # Step 2: c0 buds c2 to -x (c0 age becomes 2, c1 age 1, c2 age 0).
    c0.state[0] = -1.0
    c1.state[0] = 0.0
    world.step()
    assert len(world.cells) == 3
    c2 = world.cells[2]
    # Add a legacy message link to verify conn_out cleanup as well.
    c1.conn_out[c0.id] = 1.0
    c2.conn_out[c0.id] = 0.5
    c0.conn_out[c1.id] = 1.0
    assert len(world.physics_solver.bonds) == 2

    # Step 3: c0 reaches age 3 == max_age and dies; c1 (age 2) and c2 (age 1) survive.
    c0.state[0] = 0.0
    c1.state[0] = 0.0
    c2.state[0] = 0.0
    c0_energy_before_death = float(c0.energy)
    world.step()

    assert world.extinct is False
    assert [c.id for c in world.cells] == [c1.id, c2.id]
    assert list(world.agents.keys()) == ["agent-000000"]
    assert [c.id for c in world.agents["agent-000000"].cells] == [c1.id, c2.id]
    # Both incident bonds (c0-c1 and c0-c2) removed; no dangling bonds remain.
    assert world.physics_solver.bonds == ()
    assert c0.id not in c1.conn_out
    assert c0.id not in c2.conn_out
    assert c0.conn_out == {}

    # Remaining energy of c0 recorded explicitly as death_energy_lost; conservation holds.
    assert world.balance_history[-1]["death_energy_lost"] == pytest.approx(
        c0_energy_before_death
    )
    assert world.cumulative_balance["death_energy_lost"] == pytest.approx(
        c0_energy_before_death
    )
    assert_balance_conservation(world)

    # Surviving disconnected cells of the same agent can continue stepping cleanly.
    world.step()
    assert world.failed is False
    assert_balance_conservation(world)


def test_parent_agent_death_does_not_harm_independent_offspring_agent():
    # Step 1: root agent (age 0->1) reproduces offspring agent-000001 (age 0).
    # Step 2: root agent reaches max_age=2 and dies (agent_death), while offspring
    # (age 1) survives and independently reproduces generation-2 grandchild.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(0.0, 1.0))
    world = SharedLifecycleWorld(
        g,
        seed=9,
        initial_energy=20.0,
        energy_max=20.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=2),
    )

    world.step()
    assert sorted(world.agents.keys()) == ["agent-000000", "agent-000001"]

    world.step()
    # Root agent died at age 2 (its pending reproduce was cancelled with parent_dead),
    # while agent-000001 survived at age 1 and spawned agent-000002!
    assert "agent-000000" not in world.agents
    assert "agent-000001" in world.agents
    assert "agent-000002" in world.agents
    assert world.agents["agent-000002"].parent_agent_id == "agent-000001"
    assert world.agents["agent-000002"].generation == 2

    agent_deaths = [e for e in world.events if e["event"] == "agent_death"]
    assert len(agent_deaths) == 1
    assert agent_deaths[0]["agent_id"] == "agent-000000"
    assert agent_deaths[0]["generation"] == 0
    assert agent_deaths[0]["control_interval"] == 1
    assert agent_deaths[0]["death_control_interval"] == 1
    root_repro_rejected = [
        e
        for e in events_by(world, "agent_birth", "rejected")
        if e["parent_cell_id"] == "cell-000000" and e["reason"] == "parent_dead"
    ]
    assert len(root_repro_rejected) == 1
    assert root_repro_rejected[0]["spent_cost"] == 0.0

    snap = world.snapshot()
    assert snap["active_agent_count"] == 2
    assert snap["dead_agent_count"] == 1
    lineage_by_id = {entry["id"]: entry for entry in snap["agent_lineage"]}
    assert lineage_by_id["agent-000000"]["alive"] is False
    assert lineage_by_id["agent-000001"]["alive"] is True
    assert lineage_by_id["agent-000002"]["parent_agent_id"] == "agent-000001"
    assert_balance_conservation(world)


def test_death_cleanup_is_deterministic_across_independent_worlds_and_ghost_agent_detected():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.5,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=3.0,
    )
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=2)

    w1 = SharedLifecycleWorld(
        g.copy(),
        seed=31,
        initial_energy=8.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
    )
    w2 = SharedLifecycleWorld(
        g.copy(),
        seed=31,
        initial_energy=8.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
    )
    for _ in range(4):
        w1.step()
        w2.step()

    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    assert w1.balance_history == w2.balance_history
    assert_balance_conservation(w1)

    # Empty ghost agent left in world.agents must be caught by _validate_state().
    ghost = LifecycleAgent(g.copy(), agent_order=99, parent_agent_id=None, generation=0)
    w1.agents[ghost.id] = ghost
    with pytest.raises(ValueError, match="empty"):
        w1.step()


def test_simultaneous_starvation_and_max_age_and_max_age_only_mode():
    # 1. Simultaneous energy_depleted + max_age on interval 0 (max_age=1, maint=1.0).
    g = make_lifecycle_genome()
    both = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=1.0,
        energy_max=5.0,
        cost_config=EnergyCostConfig(maintenance_cost=1.0),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=1),
    )
    both.step()
    deaths = [e for e in both.events if e["event"] == "cell_death"]
    assert len(deaths) == 1
    assert deaths[0]["reason"] == "energy_depleted"
    assert deaths[0]["reasons"] == ["energy_depleted", "max_age"]
    assert both.extinct is True
    assert_balance_conservation(both)

    # 2. kill_at_zero_energy=False, max_age=2: survives step 1 at energy 0, dies at step 2.
    age_only = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        initial_energy=0.5,
        energy_max=5.0,
        cost_config=EnergyCostConfig(maintenance_cost=1.0),
        death_config=DeathConfig(kill_at_zero_energy=False, max_age=2),
    )
    age_only.step()
    assert age_only.extinct is False
    assert age_only.cells[0].energy == pytest.approx(0.0)
    assert age_only.balance_history[0]["maintenance_shortfall"] == pytest.approx(0.5)

    age_only.step()
    assert age_only.extinct is True
    age_deaths = [e for e in age_only.events if e["event"] == "cell_death"]
    assert len(age_deaths) == 1
    assert age_deaths[0]["reason"] == "max_age"
    assert age_deaths[0]["reasons"] == ["max_age"]
    assert_balance_conservation(age_only)


def test_chain_partial_death_preserves_surviving_bond_conn_out_and_validates_dangling():
    # Build 3-cell chain c0 -- c1 -- c2 along +x using development_position.x gating:
    # Step 1: c0 (dev_x=0) buds c1 at (1,0).
    # Step 2: c1 (dev_x=1) buds c2 at (2,0); c0 suppressed by setting bud via dev_x?
    # Simpler: swap genome cleanly between steps without touching energy.
    g_bud = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(
        g_bud,
        seed=0,
        initial_energy=20.0,
        energy_max=20.0,
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=1.0),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=3),
    )
    # Step 1: c0 (age 1) buds c1 (age 0) at (1, 0).
    world.step()
    c0, c1 = world.cells

    # Step 2: only c1 (dev_x=1) buds c2 (age 0) at (2, 0).
    g_nonseed_bud = make_lifecycle_genome(
        bud_gate=0.0,
        bud_direction=(1.0, 0.0),
        connections=(ConnectionGene(0, 22, 1.0),),
    )
    world.root_agent.genome = g_nonseed_bud
    for c in world.cells:
        c.genome = g_nonseed_bud
    world.step()
    assert len(world.cells) == 3
    c2 = world.cells[2]
    assert world.physics_solver.bonds == (
        PhysicalBond(c0.id, c1.id),
        PhysicalBond(c1.id, c2.id),
    )
    c1.conn_out[c0.id] = 1.0
    c1.conn_out[c2.id] = 0.75

    # Step 3: quiet genome; c0 hits age 3 and dies while c1 -- c2 survives intact.
    quiet = make_lifecycle_genome()
    world.root_agent.genome = quiet
    for c in world.cells:
        c.genome = quiet
    world.step()

    assert [c.id for c in world.cells] == [c1.id, c2.id]
    assert world.physics_solver.bonds == (PhysicalBond(c1.id, c2.id),)
    assert c0.id not in c1.conn_out
    assert c1.conn_out[c2.id] == pytest.approx(0.75)
    assert c0.id not in world._applied_commands
    # inputs_for(c1.id) sees exactly 1 bonded neighbor (c2).
    c1_inputs = world.inputs_for(c1.id)
    assert int(np.sum(c1_inputs[14:18])) == 1
    np.testing.assert_allclose(c1_inputs[6:8], c2.position - c1.position)
    assert_balance_conservation(world)

    # Dangling conn_out reference must be caught by _validate_state().
    c1.conn_out["cell-999999"] = 1.0
    with pytest.raises(ValueError, match="dangling conn_out"):
        world.step()

    # Lineage mismatch (marking an active agent dead in _agent_lineage) must be caught
    # on a fresh world.
    lineage_world = SharedLifecycleWorld(
        quiet.copy(),
        seed=0,
        death_config=DeathConfig(kill_at_zero_energy=True),
    )
    lineage_world._agent_lineage["agent-000000"]["alive"] = False
    with pytest.raises(ValueError, match="lineage"):
        lineage_world.step()


def test_death_then_spawn_failure_in_same_interval_and_multi_agent_death_order():
    # Part A: In one interval, root cell dies via max_age=2 (with positive energy lost)
    # and its pending spawn is rejected as parent_dead, while surviving offspring cell
    # triggers PhysicsFailure in spawn phase -> cumulative conservation must still hold.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=20.0,
        energy_max=20.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.5,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=2),
    )
    world.step()
    assert len(world.agents) == 2
    offspring_seed = world.cells[1]
    offspring_seed.position = np.array([99.5, 0.0], dtype=float)
    offspring_seed.velocity = np.array([0.0, 0.0], dtype=float)

    with pytest.raises(FloatingPointError):
        world.step()

    assert world.failed is True
    assert world.failure["phase"] == "spawn"
    assert len(world.balance_history) == 1
    assert world.cumulative_balance["death_energy_lost"] > 0.0
    assert_balance_conservation(world)
    assert world.failure["state"]["cumulative_balance"] == world.cumulative_balance
    assert any(
        e["event"] == "agent_birth"
        and e["status"] == "rejected"
        and e["reason"] == "parent_dead"
        and e["parent_cell_id"] == "cell-000000"
        for e in world.events
    )
    assert any(
        e["event"] == "agent_birth"
        and e["status"] == "unexecuted"
        and e["parent_cell_id"] == offspring_seed.id
        for e in world.events
    )

    # Part B: Multiple cells of one agent and multiple agents dying simultaneously
    # record deterministic birth_order / agent_order ordering and last_cell_id.
    g_both = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    w_multi = SharedLifecycleWorld(
        g_both,
        seed=0,
        initial_energy=4.0,
        energy_max=10.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.0,
            bud_cost=1.0,
            reproduce_cost=1.0,
            reproduce_min_energy=1.0,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True),
    )
    # Step 1: c0 (agent-0) buds c1 (agent-0, E=1.5) and reproduces c2 (agent-1, E=0.25), c0 E=0.25.
    w_multi.step()
    assert len(w_multi.cells) == 3
    assert len(w_multi.agents) == 2

    # Step 2: high maintenance kills all 3 cells across both agents in the same interval.
    w_multi.cost_config = EnergyCostConfig(maintenance_cost=2.0)
    w_multi.step()

    assert w_multi.extinct is True
    cell_deaths = [e for e in w_multi.events if e["event"] == "cell_death"]
    assert [e["cell_id"] for e in cell_deaths] == [
        "cell-000000",
        "cell-000001",
        "cell-000002",
    ]
    agent_deaths = [e for e in w_multi.events if e["event"] == "agent_death"]
    assert [e["agent_id"] for e in agent_deaths] == ["agent-000000", "agent-000001"]
    assert agent_deaths[0]["last_cell_id"] == "cell-000001"
    assert agent_deaths[1]["last_cell_id"] == "cell-000002"
    assert_balance_conservation(w_multi)


def test_separation_config_validation():
    with pytest.raises(ValueError, match="distance"):
        SeparationConfig(distance=0.99)
    with pytest.raises(ValueError, match="distance"):
        SeparationConfig(distance=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distance"):
        SeparationConfig(distance=float("nan"))
    with pytest.raises(ValueError, match="speed"):
        SeparationConfig(speed=-0.1)
    with pytest.raises(ValueError, match="speed"):
        SeparationConfig(speed=False)  # type: ignore[arg-type]

    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="separation_config"):
        SharedLifecycleWorld(g, separation_config="invalid")  # type: ignore[arg-type]


def test_ownership_agent_id_is_immutable_and_conn_out_stays_within_agent_boundary():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    world = SharedLifecycleWorld(g, seed=0)
    seed = world.cells[0]

    # agent_id is fixed at birth and cannot be mutated or reassigned.
    with pytest.raises(AttributeError):
        seed.agent_id = "agent-999999"

    # Build a same-agent bud first, install a same-agent conn_out link, then verify
    # neither subsequent bud nor reproduce copies parent.conn_out to newborns.
    world.step()
    seed, bud_child, offspring_seed = world.cells
    assert bud_child.conn_out == {}
    assert offspring_seed.conn_out == {}
    with pytest.raises(AttributeError):
        bud_child.agent_id = offspring_seed.agent_id
    with pytest.raises(AttributeError):
        offspring_seed.agent_id = seed.agent_id

    seed.conn_out[bud_child.id] = 1.0
    # Step 2: seed still buds/reproduces in distinct directions if allowed; use a clean
    # direction (-1, 0) for bud and (0, -1) for reproduce to avoid overlap.
    g2 = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(-1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, -1.0),
    )
    world.root_agent.genome = g2
    for c in world.root_agent.cells:
        c.genome = g2
    world.step()
    new_cells = [c for c in world.cells if c.birth_order >= 3]
    assert len(new_cells) >= 2
    for c in new_cells:
        assert c.conn_out == {}

    # Cross-agent conn_out must be rejected explicitly by _validate_state().
    seed.conn_out[offspring_seed.id] = 0.5
    with pytest.raises(ValueError, match="crosses agent boundary"):
        world.step()


def test_reproduce_separation_distance_and_momentum_conserving_impulse_vs_bud():
    # Compare default separation (distance=1.0, speed=0.0) vs explicit separation
    # (distance=1.5, speed=1.0), and verify bud is unaffected by SeparationConfig.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    baseline = SharedLifecycleWorld(g.copy(), seed=13)
    separated = SharedLifecycleWorld(
        g.copy(),
        seed=13,
        separation_config=SeparationConfig(distance=1.5, speed=1.0),
    )

    # Give both seeds an identical initial velocity to verify momentum conservation
    # around a nonzero parent velocity as well.
    baseline.cells[0].velocity = np.array([0.4, -0.2], dtype=float)
    separated.cells[0].velocity = np.array([0.4, -0.2], dtype=float)

    baseline.step()
    separated.step()

    b_seed, b_bud, b_child = baseline.cells
    s_seed, s_bud, s_child = separated.cells

    # Bud placement is always distance 1.0 and unaffected by SeparationConfig.
    assert np.linalg.norm(s_bud.position - s_seed.position) == pytest.approx(1.0)
    np.testing.assert_allclose(s_bud.position, b_bud.position)
    # Bud child inherited velocity before reproduce impulse; parent later recoiled on reproduce.
    np.testing.assert_allclose(s_bud.velocity, b_bud.velocity)

    # Reproduce placement uses separation_distance=1.5 and momentum-conserving velocities.
    assert np.linalg.norm(b_child.position - b_seed.position) == pytest.approx(1.0)
    assert np.linalg.norm(s_child.position - s_seed.position) == pytest.approx(1.5)
    np.testing.assert_allclose(s_child.position - s_seed.position, [0.0, 1.5])

    # Total momentum of (parent, child) before reproduce equals total momentum after:
    # v_parent_after + v_child == 2 * v_parent_before (equal mass = 1).
    v_parent_before = b_seed.velocity
    np.testing.assert_allclose(
        s_seed.velocity + s_child.velocity, 2.0 * v_parent_before, atol=1e-12
    )
    np.testing.assert_allclose(
        s_child.velocity - s_seed.velocity, [0.0, 1.0], atol=1e-12
    )

    (born_event,) = events_by(separated, "agent_birth", "born")
    assert born_event["offset"] == pytest.approx([0.0, 1.0])
    assert born_event["spawn_offset"] == pytest.approx([0.0, 1.5])
    assert born_event["separation_distance"] == pytest.approx(1.5)
    assert born_event["separation_speed"] == pytest.approx(1.0)
    assert born_event["parent_velocity"] == pytest.approx(s_seed.velocity.tolist())

    # After switching to quiet genome and stepping, separated offspring drifts farther apart.
    quiet = make_lifecycle_genome()
    for w in (baseline, separated):
        for agent in w.agents.values():
            agent.genome = quiet.copy()
            for c in agent.cells:
                c.genome = agent.genome
    baseline.step()
    separated.step()
    base_dist = float(np.linalg.norm(baseline.cells[2].position - baseline.cells[0].position))
    sep_dist = float(np.linalg.norm(separated.cells[2].position - separated.cells[0].position))
    assert sep_dist > 1.5 > base_dist
    assert separated.snapshot()["separation"] == {"distance": 1.5, "speed": 1.0}


def test_separation_speed_limit_failure_rolls_back_parent_velocity():
    # InertialPhysicsConfig.max_speed defaults to 10.0.
    # A separation speed of 22.0 gives half-kick = 11.0 > 10.0, triggering PhysicsFailure.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(
        g,
        seed=0,
        separation_config=SeparationConfig(distance=1.2, speed=22.0),
    )
    seed = world.cells[0]
    seed.velocity = np.array([0.0, 0.0], dtype=float)

    with pytest.raises(FloatingPointError):
        world.step()

    assert world.failed is True
    assert world.failure["reason"] == "speed_limit"
    assert world.failure["phase"] == "spawn"
    assert len(world.agents) == 1
    assert len(world.cells) == 1
    # Parent velocity must be rolled back to its pre-reproduce value (0, 0).
    np.testing.assert_allclose(seed.velocity, [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        world.failure["state"]["cells"][0]["velocity"], [0.0, 0.0], atol=1e-12
    )
    # Candidate child ID must be preserved in physics_state_ids matching velocities/positions.
    assert world.failure["physics_state_ids"] == ["cell-000000", "cell-000001"]
    assert len(world.failure["physics_velocity"]) == 2
    assert len(world.failure["physics_position"]) == 2
    assert_balance_conservation(world)

    # Asymmetric nonzero parent velocity case: child velocity stays below max_speed (10.0),
    # while parent's recoil alone exceeds max_speed -> must fail and roll back parent velocity.
    asym = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        separation_config=SeparationConfig(distance=1.2, speed=8.0),
    )
    asym_seed = asym.cells[0]
    # After 10 physics substeps with drag=1.0, dt=0.01: v_x decays by (1 - 0.01)^10 (~0.9044).
    # Starting at v_x = -8.0 gives v_parent_before ~= -7.235.
    # Half-kick along +x is 4.0 -> child v_x ~= -3.235 (valid), parent v_x ~= -11.235 (> 10.0!).
    asym_seed.velocity = np.array([-8.0, 0.0], dtype=float)
    expected_v_before = -8.0 * (0.99**10)

    with pytest.raises(FloatingPointError):
        asym.step()

    assert asym.failed is True
    assert asym.failure["reason"] == "speed_limit"
    assert asym.failure["phase"] == "spawn"
    assert asym.failure["physics_state_ids"] == ["cell-000000", "cell-000001"]
    assert len(asym.failure["physics_velocity"]) == 2
    # Candidate child velocity was legal, while parent recoil velocity exceeded max_speed.
    assert abs(asym.failure["physics_velocity"][1][0]) < 10.0
    assert abs(asym.failure["physics_velocity"][0][0]) > 10.0
    # Live parent velocity and failure snapshot are rolled back to pre-reproduce velocity.
    np.testing.assert_allclose(asym_seed.velocity, [expected_v_before, 0.0], atol=1e-9)
    np.testing.assert_allclose(
        asym.failure["state"]["cells"][0]["velocity"],
        [expected_v_before, 0.0],
        atol=1e-9,
    )
    assert_balance_conservation(asym)


def test_boundary_validation_rejects_message_router_cross_agent_and_dangling_bonds():
    from simulation.physics.inertial import InertialPhysicsSolver

    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))

    # 1. message_router is forbidden in SharedLifecycleWorld.
    w_msg = SharedLifecycleWorld(g.copy(), seed=0)
    w_msg.message_router = object()
    with pytest.raises(ValueError, match="message_router"):
        w_msg.step()

    # 2. Cross-agent PhysicalBond is rejected in _validate_state().
    w_bond = SharedLifecycleWorld(g.copy(), seed=0)
    w_bond.step()
    c0, c1 = w_bond.cells
    w_bond.physics_solver = InertialPhysicsSolver(
        (PhysicalBond(c0.id, c1.id),), config=w_bond.physics_solver.config
    )
    with pytest.raises(ValueError, match="agent boundary"):
        w_bond.step()

    # 3. Dangling PhysicalBond is rejected in _validate_state().
    w_dangle = SharedLifecycleWorld(g.copy(), seed=0)
    w_dangle.physics_solver = InertialPhysicsSolver(
        (PhysicalBond("cell-000000", "cell-999999"),),
        config=w_dangle.physics_solver.config,
    )
    with pytest.raises(ValueError, match="agent boundary"):
        w_dangle.step()


def test_separation_birth_overlap_against_other_agent_preserves_parent_velocity_and_logs_offset():
    # Step 1: root agent spawns agent-000001 at (2.0, 0.0) using distance=2.0, speed=0.0.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(
        g,
        seed=0,
        separation_config=SeparationConfig(distance=2.0, speed=0.0),
    )
    world.step()
    assert len(world.agents) == 2
    parent_seed, other_seed = world.cells
    np.testing.assert_allclose(other_seed.position, [2.0, 0.0])

    # Step 2: keep other_seed quiet, give root nonzero separation speed=1.0 with distance=2.0.
    # Candidate lands directly on other_seed at (2.0, 0.0) -> birth_overlap rejection;
    # parent must pay 0 cost and receive no separation recoil.
    quiet = make_lifecycle_genome()
    other_agent = world.get_agent("agent-000001")
    other_agent.genome = quiet
    other_seed.genome = quiet
    world.separation_config = SeparationConfig(distance=2.0, speed=1.0)
    parent_seed.velocity = np.array([0.0, 0.5], dtype=float)
    expected_v_after_drag = 0.5 * (0.99**10)

    world.step()

    assert len(world.agents) == 2
    rejected = [
        e
        for e in events_by(world, "agent_birth", "rejected")
        if e["control_interval"] == 1 and e["parent_cell_id"] == parent_seed.id
    ]
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "birth_overlap"
    assert rejected[0]["other_id"] == other_seed.id
    assert rejected[0]["spent_cost"] == 0.0
    assert rejected[0]["spawn_offset"] == pytest.approx([2.0, 0.0])
    assert rejected[0]["separation_distance"] == pytest.approx(2.0)
    # No x-recoil applied when birth is rejected.
    np.testing.assert_allclose(
        parent_seed.velocity, [0.0, expected_v_after_drag], atol=1e-9
    )
    assert_balance_conservation(world)


def test_cross_agent_contact_applies_repulsion_only_without_bond_or_input_leak():
    # Create parent and offspring, then bring them into mild overlap (distance=0.9,
    # overlap=0.1 < max_overlap=0.2) with quiet genomes and verify physical repulsion
    # pushes them apart without creating bonds, conn_out, ownership change, or input leak.
    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(1.0, 0.0))
    world = SharedLifecycleWorld(g, seed=0)
    world.step()
    assert len(world.agents) == 2
    c0, c1 = world.cells

    quiet = make_lifecycle_genome()
    for agent in world.agents.values():
        agent.genome = quiet.copy()
        for c in agent.cells:
            c.genome = agent.genome

    c0.position = np.array([0.0, 0.0], dtype=float)
    c1.position = np.array([0.9, 0.0], dtype=float)
    c0.velocity = np.array([0.0, 0.0], dtype=float)
    c1.velocity = np.array([0.0, 0.0], dtype=float)

    # Before step: no bond and 18-element inputs show zero neighbors despite contact.
    assert world.physics_solver.bonds == ()
    np.testing.assert_array_equal(world.inputs_for(c0.id)[6:18], np.zeros(12))
    np.testing.assert_array_equal(world.inputs_for(c1.id)[6:18], np.zeros(12))

    world.step()

    # Repulsion separates the two agents symmetrically along x.
    assert c0.position[0] < 0.0
    assert c1.position[0] > 0.9
    assert float(np.linalg.norm(c1.position - c0.position)) > 0.9
    assert c0.agent_id == "agent-000000"
    assert c1.agent_id == "agent-000001"
    assert world.physics_solver.bonds == ()
    assert c0.conn_out == {} and c1.conn_out == {}
    np.testing.assert_array_equal(world.inputs_for(c0.id)[6:18], np.zeros(12))
    np.testing.assert_array_equal(world.inputs_for(c1.id)[6:18], np.zeros(12))


def test_separation_deterministic_replay_across_independent_worlds():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    sep_cfg = SeparationConfig(distance=1.4, speed=0.8)
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=1.0,
        max_intake_per_cell=1.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.2,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    w1 = SharedLifecycleWorld(
        g.copy(),
        seed=41,
        initial_energy=10.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        separation_config=sep_cfg,
    )
    w2 = SharedLifecycleWorld(
        g.copy(),
        seed=41,
        initial_energy=10.0,
        energy_max=10.0,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        separation_config=sep_cfg,
    )
    for _ in range(3):
        w1.step()
        w2.step()

    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    assert_balance_conservation(w1)


def test_offspring_mutation_config_validation_and_deterministic_inheritance():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 18, 0.5),),
    )
    with pytest.raises(ValueError, match="mutation_config"):
        SharedLifecycleWorld(g, mutation_config="invalid")  # type: ignore[arg-type]

    mut_cfg = MutationConfig(
        weight_probability=1.0,
        bias_probability=1.0,
        activation_probability=0.0,
        weight_std=0.05,
        bias_std=0.05,
    )
    clone_world = SharedLifecycleWorld(g.copy(), seed=7)
    mut_world_a = SharedLifecycleWorld(g.copy(), seed=7, mutation_config=mut_cfg)
    mut_world_b = SharedLifecycleWorld(g.copy(), seed=7, mutation_config=mut_cfg)

    for w in (clone_world, mut_world_a, mut_world_b):
        w.step()

    # Exact deterministic replay across independent worlds.
    assert mut_world_a.snapshot() == mut_world_b.snapshot()
    assert mut_world_a.events == mut_world_b.events

    # Parent genome is untouched; within-agent bud shares untouched parent genome;
    # offspring agent receives a mutated independent genome with logged mutation records.
    parent_agent = mut_world_a.get_agent("agent-000000")
    child_agent = mut_world_a.get_agent("agent-000001")
    assert parent_agent.genome.to_dict() == g.to_dict()
    assert parent_agent.cells[1].genome is parent_agent.genome
    assert child_agent.genome.to_dict() != parent_agent.genome.to_dict()

    (mut_born,) = events_by(mut_world_a, "agent_birth", "born")
    assert mut_born["mutation_count"] > 0
    assert len(mut_born["mutations"]) == mut_born["mutation_count"]
    assert mut_born["genome_hash"] != mut_world_a.agent_lineage[0]["genome_hash"]
    assert mut_world_a.agent_lineage[1]["mutation_count"] == mut_born["mutation_count"]
    assert mut_world_a.agent_lineage[1]["genome_hash"] == mut_born["genome_hash"]

    # Clone world logs zero mutations and identical genome_hash.
    (clone_born,) = events_by(clone_world, "agent_birth", "born")
    assert clone_born["mutation_count"] == 0
    assert clone_born["mutations"] == []
    assert clone_born["genome_hash"] == clone_world.agent_lineage[0]["genome_hash"]

    # Mutating returned lineage mutation gene_id list must not leak into world state.
    weight_mut = next(m for m in mut_world_a.agent_lineage[1]["mutations"] if m["parameter"] == "weight")
    original_gene_id = list(weight_mut["gene_id"])
    weight_mut["gene_id"][0] = 999
    fresh_weight_mut = next(
        m for m in mut_world_a.agent_lineage[1]["mutations"] if m["parameter"] == "weight"
    )
    assert fresh_weight_mut["gene_id"] == original_gene_id


def test_offspring_mutation_streams_activation_serialization_and_failure_rollback():
    g = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 18, 0.5),),
    )
    act_mut = MutationConfig(
        weight_probability=0.0,
        bias_probability=0.0,
        activation_probability=1.0,
        weight_std=0.0,
        bias_std=0.0,
    )
    w_s0 = SharedLifecycleWorld(g.copy(), seed=0, mutation_config=act_mut)
    w_s1 = SharedLifecycleWorld(g.copy(), seed=1, mutation_config=act_mut)
    w_s0.step()
    w_s1.step()

    # Activation mutations serialize cleanly as strings and differ across world seeds.
    (b0,) = events_by(w_s0, "agent_birth", "born")
    (b1,) = events_by(w_s1, "agent_birth", "born")
    assert all(
        m["parameter"] == "activation"
        and isinstance(m["before"], str)
        and isinstance(m["after"], str)
        and m["before"] != m["after"]
        for m in b0["mutations"]
    )
    assert b0["genome_hash"] != b1["genome_hash"]

    # Second offspring in the same world uses a distinct child_agent_order stream.
    # Place parent and child far enough to avoid overlap on step 2.
    w_multi = SharedLifecycleWorld(
        g.copy(),
        seed=5,
        separation_config=SeparationConfig(distance=1.5, speed=1.0),
        mutation_config=MutationConfig(1.0, 1.0, 0.0, 0.05, 0.05),
    )
    w_multi.step()
    w_multi.step()
    assert len(w_multi.agents) >= 3
    hashes = [e["genome_hash"] for e in w_multi.agent_lineage]
    assert len(set(hashes)) == len(hashes)

    # PhysicsFailure during mutated reproduce must roll back parent velocity and lineage.
    w_fail = SharedLifecycleWorld(
        g.copy(),
        seed=0,
        separation_config=SeparationConfig(distance=1.2, speed=22.0),
        mutation_config=MutationConfig(1.0, 1.0, 0.0, 0.05, 0.05),
    )
    with pytest.raises(FloatingPointError):
        w_fail.step()
    assert w_fail.failed is True
    assert len(w_fail.agents) == 1
    assert len(w_fail.agent_lineage) == 1
    assert w_fail.root_agent.genome.to_dict() == g.to_dict()
    np.testing.assert_allclose(w_fail.cells[0].velocity, [0.0, 0.0], atol=1e-12)
    assert_balance_conservation(w_fail)


def test_bond_transfer_and_regen_map_config_validation():
    g = make_lifecycle_genome()
    for bad_rate in (-0.01, 0.251, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError, match="bond_energy_transfer_rate"):
            SharedLifecycleWorld(g, bond_energy_transfer_rate=bad_rate)  # type: ignore[arg-type]

    # Boundary values 0.0 and 0.25 are valid.
    w_zero = SharedLifecycleWorld(g.copy(), bond_energy_transfer_rate=0.0)
    w_max = SharedLifecycleWorld(g.copy(), bond_energy_transfer_rate=0.25)
    assert w_zero.bond_energy_transfer_rate == 0.0
    assert w_max.bond_energy_transfer_rate == 0.25
    assert w_max.snapshot()["bond_energy_transfer_rate"] == 0.25

    # Invalid regen_map shapes and values are rejected explicitly.
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=4.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map=((0.5, 0.5),),
        )
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=4.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map=((0.5,), (0.5, 0.5)),
        )
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=4.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map=((0.5, -0.1), (0.5, 0.5)),
        )
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=4.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map=((0.5, float("nan")), (0.5, 0.5)),
        )
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=4.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map="invalid",  # type: ignore[arg-type]
        )


def test_regen_map_heterogeneous_regeneration_and_conservation():
    # 3x3 grid: center tile (1, 1) regenerates at 0.9, neighbor (1, 2) at 0.1.
    regen_map = (
        (0.1, 0.9, 0.1),
        (0.9, 0.9, 0.1),
        (0.1, 0.9, 0.1),
    )
    res_cfg = ResourceGridConfig(
        width=3,
        height=3,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.5,
        initial_fill=0.0,
        regen_map=regen_map,
    )
    g = make_lifecycle_genome()
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=4.0,
        energy_max=8.0,
        resource_config=res_cfg,
        cost_config=EnergyCostConfig(maintenance_cost=0.0),
    )
    world.step()
    assert world.resource_grid is not None
    # Initial fill 0.0 -> intake 0.0, then each tile regenerates by its regen_map value.
    expected = np.asarray(regen_map, dtype=float)
    np.testing.assert_allclose(world.resource_grid.amounts, expected, atol=1e-12)
    assert world.balance_history[-1]["regenerated"] == pytest.approx(float(np.sum(expected)))
    assert world.snapshot()["resources"]["regen_map"] == [list(r) for r in regen_map]
    assert_balance_conservation(world)

    # Default regen_map=None keeps uniform regeneration and logs regen_map=None.
    uniform_cfg = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=4.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=0.0,
    )
    w_uniform = SharedLifecycleWorld(
        g.copy(), seed=0, initial_energy=4.0, energy_max=8.0,
        resource_config=uniform_cfg, cost_config=EnergyCostConfig(maintenance_cost=0.0),
    )
    w_uniform.step()
    assert w_uniform.balance_history[-1]["regenerated"] == pytest.approx(4.5)
    assert w_uniform.snapshot()["resources"]["regen_map"] is None
    assert_balance_conservation(w_uniform)


def test_bond_energy_transfer_conserves_energy_saves_poor_cell_and_stays_within_agent():
    # Step 1: seed buds c1 at (1, 0) and reproduces c2 (other agent) at (0, 1).
    g_setup = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.5,
        initial_fill=0.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.5,
        bud_cost=1.0,
        reproduce_cost=1.0,
        reproduce_min_energy=1.0,
    )
    death_cfg = DeathConfig(kill_at_zero_energy=True)

    def build_world(rate: float) -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g_setup.copy(),
            seed=0,
            initial_energy=10.0,
            energy_max=10.0,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            bond_energy_transfer_rate=rate,
        )
        w.step()
        quiet = make_lifecycle_genome()
        for agent in w.agents.values():
            agent.genome = quiet.copy()
            for c in agent.cells:
                c.genome = agent.genome
        # Redistribute the exact post-step-1 total energy (7.5) without injecting energy:
        # seed (rich) = 7.1, bud child (poor) = 0.2, other agent c2 = 0.2 (unbonded).
        c0, c1, c2 = w.cells
        c0.energy = 7.1
        c1.energy = 0.2
        c2.energy = 0.2
        return w

    w_off = build_world(0.0)
    w_on = build_world(0.2)
    w_off.step()
    w_on.step()

    # Without transfer: both poor bud child (c1) and poor other agent (c2) starve and die.
    assert [c.id for c in w_off.cells] == ["cell-000000"]
    assert w_off.balance_history[-1]["bond_energy_transferred"] == pytest.approx(0.0)
    assert w_off.cumulative_balance["bond_energy_transferred"] == pytest.approx(0.0)

    # With transfer k=0.2: c0 -> c1 flux is 0.2 * (7.1 - 0.2) = 1.38 BEFORE metabolism.
    # c1 rises from 0.2 to 1.58, pays 0.5 maintenance -> survives at 1.08!
    # c0 drops from 7.1 to 5.72, pays 0.5 maintenance -> 5.22!
    # c2 belongs to another agent (no bond) -> receives 0 transfer and dies of starvation.
    assert [c.id for c in w_on.cells] == ["cell-000000", "cell-000001"]
    assert w_on.cells[0].energy == pytest.approx(5.22, abs=1e-12)
    assert w_on.cells[1].energy == pytest.approx(1.08, abs=1e-12)
    assert w_on.balance_history[-1]["bond_energy_transferred"] == pytest.approx(
        1.38, abs=1e-12
    )
    assert w_on.cumulative_balance["bond_energy_transferred"] == pytest.approx(
        1.38, abs=1e-12
    )
    assert_balance_conservation(w_off)
    assert_balance_conservation(w_on)


def test_bond_energy_transfer_allows_spawn_reservation_and_stays_in_bounds():
    # Setup: 2 bonded cells in same agent; parent c1 starts at E=3.6, bonded c0 at E=8.0.
    # With no resource intake, maintenance=0.4, reproduce_min_energy=4.0, rate=0.2:
    # c1 receives 0.2 * (8.0 - 3.6) = 0.88 -> 4.48, minus 0.4 maintenance = 4.08 >= 4.0!
    # Early reservation in _reserve_spawn must NOT falsely reject c1 for energy_limit.
    g_bud = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    world = SharedLifecycleWorld(
        g_bud,
        seed=0,
        initial_energy=13.0,
        energy_max=13.0,
        cost_config=cost_cfg,
        bond_energy_transfer_rate=0.2,
    )
    world.step()
    c0, c1 = world.cells
    # Total energy after step 1 is 13.0 - 0.4 - 1.0 = 11.6 -> redistribute conservatively.
    c0.energy = 8.0
    c1.energy = 3.6

    # Only c1 (dev_x=1) fires reproduce downward; c0 (dev_x=0) stays quiet.
    g_c1_repro = make_lifecycle_genome(
        reproduce_gate=0.0,
        reproduce_direction=(0.0, -1.0),
        connections=(ConnectionGene(0, 26, 1.0),),
    )
    world.root_agent.genome = g_c1_repro
    c0.genome = g_c1_repro
    c1.genome = g_c1_repro

    world.step()
    assert len(world.agents) == 2
    (born,) = events_by(world, "agent_birth", "born")
    assert born["parent_cell_id"] == c1.id
    assert_balance_conservation(world)

    # Convexity boundary test at k=0.25 with a 3-cell chain (order-invariant simultaneous step).
    g_chain = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
    )
    w_chain = SharedLifecycleWorld(
        g_chain,
        seed=0,
        initial_energy=17.0,
        energy_max=17.0,
        cost_config=EnergyCostConfig(maintenance_cost=0.0, bud_cost=0.5),
        bond_energy_transfer_rate=0.25,
    )
    w_chain.step()  # 2 cells: c0 -- c1
    # Make only c1 bud to (2, 0).
    g_extend = make_lifecycle_genome(
        bud_gate=0.0,
        bud_direction=(1.0, 0.0),
        connections=(ConnectionGene(0, 22, 1.0),),
    )
    w_chain.root_agent.genome = g_extend
    for c in w_chain.cells:
        c.genome = g_extend
    w_chain.step()  # 3 cells: c0 -- c1 -- c2
    quiet = make_lifecycle_genome()
    w_chain.root_agent.genome = quiet
    for c in w_chain.cells:
        c.genome = quiet
    a, b, c_end = w_chain.cells
    a.energy = 8.0
    b.energy = 0.0
    c_end.energy = 8.0
    w_chain.step()
    # Simultaneous update: flux(a->b)=2.0, flux(c->b)=2.0 -> a=6.0, b=4.0, c=6.0.
    assert a.energy == pytest.approx(6.0, abs=1e-12)
    assert b.energy == pytest.approx(4.0, abs=1e-12)
    assert c_end.energy == pytest.approx(6.0, abs=1e-12)
    assert w_chain.balance_history[-1]["bond_energy_transferred"] == pytest.approx(
        4.0, abs=1e-12
    )
    assert_balance_conservation(w_chain)


def test_bond_transfer_and_regen_map_deterministic_replay():
    regen_map = tuple(
        tuple(0.9 if (ix + iy) % 2 == 0 else 0.1 for ix in range(5))
        for iy in range(5)
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.5,
        regen_map=regen_map,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )

    def run_world() -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g.copy(),
            seed=19,
            initial_energy=6.0,
            energy_max=8.0,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(6):
            w.step()
        return w

    w1 = run_world()
    w2 = run_world()
    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    assert w1.balance_history == w2.balance_history
    assert w1.cumulative_balance["bond_energy_transferred"] > 0.0
    assert_balance_conservation(w1)


def test_profile_one_reproduce_disabled_and_profile_maintenance_validation():
    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="profile_one_reproduce_enabled"):
        SharedLifecycleWorld(g, birth_profile=1, profile_one_reproduce_enabled=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="birth_profile"):
        SharedLifecycleWorld(g, profile_one_reproduce_enabled=False)

    # Invalid profile_maintenance_costs inputs are rejected explicitly.
    for bad in (
        {2: 0.2},
        {-1: 0.2},
        {True: 0.2},
        {1: -0.1},
        {1: float("nan")},
        {1: False},
        ((1, 0.2), (1, 0.3)),
        "invalid",
    ):
        with pytest.raises(ValueError, match="profile_maintenance_costs"):
            EnergyCostConfig(maintenance_cost=0.4, profile_maintenance_costs=bad)  # type: ignore[arg-type]

    cfg_both = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={1: 0.25, 0: 0.4},
    )
    assert cfg_both.profile_maintenance_costs == ((0, 0.4), (1, 0.25))
    assert cfg_both.maintenance_cost_for(0) == pytest.approx(0.4)
    assert cfg_both.maintenance_cost_for(1) == pytest.approx(0.25)

    cfg_partial = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={1: 0.25},
    )
    assert cfg_partial.maintenance_cost_for(0) == pytest.approx(0.4)
    assert cfg_partial.maintenance_cost_for(1) == pytest.approx(0.25)


def test_profile_one_soma_blocks_reproduce_inherits_rule_and_becomes_sterile_if_seed_dies():
    g_step1 = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    world = SharedLifecycleWorld(
        g_step1,
        seed=0,
        birth_profile=1,
        profile_one_reproduce_enabled=False,
        initial_energy=20.0,
        energy_max=20.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.4,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=2),
    )
    # Step 1: seed (profile 0) buds c1 (profile 1) and reproduces agent-000001 (seed c2, profile 0).
    world.step()
    assert len(world.agents) == 2
    c0, c1, c2 = world.cells
    assert (c0.profile, c1.profile, c2.profile) == (0, 1, 0)
    a0 = world.get_agent("agent-000000")
    a1 = world.get_agent("agent-000001")
    assert a0.profile_one_reproduce_enabled is False
    assert a1.birth_profile == 1
    assert a1.profile_one_reproduce_enabled is False
    snap = world.snapshot()
    assert all(a["profile_one_reproduce_enabled"] is False for a in snap["agents"])
    assert all(
        e["profile_one_reproduce_enabled"] is False for e in snap["agent_lineage"]
    )

    # Step 2: only cells with dev_x >= 1 (c1, profile=1) drive reproduce_gate > 0.5;
    # c0 hits max_age=2 and dies; c1 must emit NO agent_birth and omit "reproduce" slot.
    g_repro_all = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, -1.0),
    )
    a0.genome = g_repro_all
    c0.genome = g_repro_all
    c1.genome = g_repro_all
    quiet = make_lifecycle_genome()
    a1.genome = quiet
    c2.genome = quiet

    world.step()
    # c0 died at age 2 (also rejecting its reserved reproduce as parent_dead); c1 survives as agent-000000.
    assert "reproduce" not in c1.output_slots
    assert not any(
        e["event"] == "agent_birth" and e["parent_cell_id"] == c1.id
        for e in world.events
    )
    assert c0.id not in [c.id for c in world.cells]
    assert c1.id in [c.id for c in world.cells]
    assert c1.profile == 1  # Never rewritten after seed death.
    assert len(world.agents) == 2

    # Step 3: c1 alone in agent-000000 (sterile soma) still produces zero agent_birth.
    world.death_config = DeathConfig(kill_at_zero_energy=True, max_age=10)
    world.step()
    assert not any(
        e["event"] == "agent_birth" and e["parent_cell_id"] == c1.id
        for e in world.events
    )
    assert len(world.agents) == 2
    assert_balance_conservation(world)


def test_profile_maintenance_costs_apply_per_profile_and_conserve_energy():
    g_bud = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={0: 0.4, 1: 0.25},
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    world = SharedLifecycleWorld(
        g_bud,
        seed=0,
        birth_profile=1,
        profile_one_reproduce_enabled=False,
        initial_energy=10.0,
        energy_max=10.0,
        cost_config=cost_cfg,
    )
    # Step 1: seed (profile 0) pays 0.4 -> 9.6, buds c1 (profile 1, cost 1.0) -> 4.3 each.
    world.step()
    c0, c1 = world.cells
    assert (c0.profile, c1.profile) == (0, 1)
    assert c0.energy == pytest.approx(4.3, abs=1e-12)
    assert c1.energy == pytest.approx(4.3, abs=1e-12)

    # Step 2: quiet genome; c0 pays 0.4 (-> 3.9), c1 pays 0.25 (-> 4.05).
    quiet = make_lifecycle_genome()
    world.root_agent.genome = quiet
    c0.genome = quiet
    c1.genome = quiet
    world.step()
    assert c0.energy == pytest.approx(3.9, abs=1e-12)
    assert c1.energy == pytest.approx(4.05, abs=1e-12)
    assert world.balance_history[-1]["maintenance_paid"] == pytest.approx(0.65, abs=1e-12)
    assert_balance_conservation(world)

    # Step 3: verify _reserve_spawn uses Profile 1's maintenance (0.25), not 0.40:
    # Redistribute total energy 7.95 conservatively as c0=6.65, c1=1.30.
    # For c1 (profile=1), 1.30 - 0.25 = 1.05 >= bud_cost (1.0), whereas 1.30 - 0.40 = 0.90 < 1.0!
    c0.energy = 6.65
    c1.energy = 1.30
    g_c1_bud = make_lifecycle_genome(
        bud_gate=0.0,
        bud_direction=(1.0, 0.0),
        connections=(ConnectionGene(0, 22, 1.0),),
    )
    world.root_agent.genome = g_c1_bud
    c0.genome = g_c1_bud
    c1.genome = g_c1_bud
    world.step()
    assert len(world.cells) == 3
    assert world.cells[2].profile == 1
    assert_balance_conservation(world)


def test_profile_soma_with_bond_transfer_deterministic_replay():
    regen_map = tuple(
        tuple(0.9 if (ix + iy) % 2 == 0 else 0.1 for ix in range(5))
        for iy in range(5)
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.5,
        regen_map=regen_map,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={0: 0.4, 1: 0.25},
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )

    def run_world() -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g.copy(),
            seed=23,
            birth_profile=1,
            profile_one_reproduce_enabled=False,
            initial_energy=6.0,
            energy_max=8.0,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(8):
            w.step()
        return w

    w1 = run_world()
    w2 = run_world()
    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    assert w1.balance_history == w2.balance_history
    assert_balance_conservation(w1)

    # Every born agent_birth event must originate from a Profile 0 (seed) cell.
    born_profiles: dict[str, int] = {"cell-000000": 0}
    for ev in w1.events:
        if ev["event"] == "bud" and ev["status"] == "born":
            born_profiles[ev["child_cell_id"]] = ev["child_profile"]
        elif ev["event"] == "agent_birth" and ev["status"] == "born":
            assert born_profiles[ev["parent_cell_id"]] == 0
            born_profiles[ev["child_cell_id"]] = ev["child_profile"]


def test_regen_maps_schedule_validation():
    m0 = ((0.9, 0.0), (0.0, 0.9))
    m1 = ((0.0, 0.9), (0.9, 0.0))

    # Cannot supply both regen_map and regen_maps.
    with pytest.raises(ValueError, match="regen_map"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_map=m0, regen_maps=(m0, m1), regen_switch_interval=2,
        )
    # regen_maps and regen_switch_interval must be provided together.
    with pytest.raises(ValueError, match="regen_switch_interval"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_maps=(m0, m1),
        )
    with pytest.raises(ValueError, match="regen_maps"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_switch_interval=2,
        )
    # Invalid switch intervals and empty/malformed regen_maps are rejected.
    for bad_interval in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="regen_switch_interval"):
            ResourceGridConfig(
                width=2, height=2, cell_size=1.0, capacity=2.0,
                regen_per_interval=0.5, max_intake_per_cell=1.0,
                regen_maps=(m0, m1), regen_switch_interval=bad_interval,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="regen_maps"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_maps=(), regen_switch_interval=2,
        )
    with pytest.raises(ValueError, match="regen_maps"):
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            regen_maps=(m0, ((0.0, -0.1), (0.9, 0.0))), regen_switch_interval=2,
        )


def test_regen_maps_periodic_flip_updates_tiles_and_conserves_resources():
    m0 = ((0.9, 0.0), (0.0, 0.9))
    m1 = ((0.0, 0.9), (0.9, 0.0))
    res_cfg = ResourceGridConfig(
        width=2,
        height=2,
        cell_size=1.0,
        capacity=4.0,
        regen_per_interval=0.45,
        max_intake_per_cell=0.0,
        initial_fill=0.0,
        regen_maps=(m0, m1),
        regen_switch_interval=2,
    )
    g = make_lifecycle_genome()
    world = SharedLifecycleWorld(
        g,
        seed=0,
        initial_energy=4.0,
        energy_max=6.0,
        resource_config=res_cfg,
        cost_config=EnergyCostConfig(maintenance_cost=0.0),
    )

    arr0 = np.asarray(m0, dtype=float)
    arr1 = np.asarray(m1, dtype=float)
    expected_sequence = [
        (0, arr0),
        (0, 2.0 * arr0),
        (1, 2.0 * arr0 + arr1),
        (1, 2.0 * arr0 + 2.0 * arr1),
        (0, 3.0 * arr0 + 2.0 * arr1),
    ]
    for expected_phase, expected_amounts in expected_sequence:
        world.step()
        assert world.resource_grid is not None
        np.testing.assert_allclose(
            world.resource_grid.amounts, expected_amounts, atol=1e-12
        )
        res_snap = world.snapshot()["resources"]
        assert res_snap["active_regen_phase"] == expected_phase
        assert res_snap["regen_switch_interval"] == 2
        assert len(res_snap["regen_maps"]) == 2
    assert_balance_conservation(world)


def test_fluctuating_regen_maps_deterministic_replay():
    m0 = tuple(
        tuple(0.9 if (ix + iy) % 2 == 0 else 0.0 for ix in range(5))
        for iy in range(5)
    )
    m1 = tuple(
        tuple(0.0 if (ix + iy) % 2 == 0 else 0.9 for ix in range(5))
        for iy in range(5)
    )
    res_cfg = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=2.0,
        regen_per_interval=0.45,
        max_intake_per_cell=1.5,
        regen_maps=(m0, m1),
        regen_switch_interval=3,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={0: 0.4, 1: 0.25},
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )

    def run_world() -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g.copy(),
            seed=31,
            birth_profile=1,
            profile_one_reproduce_enabled=False,
            initial_energy=6.0,
            energy_max=6.0,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(8):
            w.step()
        return w

    w1 = run_world()
    w2 = run_world()
    assert w1.snapshot() == w2.snapshot()
    assert w1.events == w2.events
    assert w1.balance_history == w2.balance_history
    assert_balance_conservation(w1)


def test_birth_profile_mutation_validation():
    g = make_lifecycle_genome(reproduce_gate=1.0)
    for bad in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.1"):
        with pytest.raises(ValueError, match="birth_profile_mutation_prob"):
            SharedLifecycleWorld(
                g.copy(),
                birth_profile=0,
                birth_profile_mutation_prob=bad,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="birth_profile"):
        SharedLifecycleWorld(
            g.copy(),
            birth_profile=None,
            birth_profile_mutation_prob=0.1,
        )

    legacy_agent = LifecycleAgent(g.copy(), birth_profile=None)
    with pytest.raises(ValueError, match="flip_birth_profile"):
        legacy_agent.inherit_offspring(1, flip_birth_profile=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="birth_profile"):
        legacy_agent.inherit_offspring(1, flip_birth_profile=True)


def test_inherit_offspring_flip_birth_profile_cases():
    g = make_lifecycle_genome(reproduce_gate=1.0)

    # Unmutated bp=1 keeps 1; flipped bp=1 becomes explicit 0 (not legacy None).
    agent_bp1 = LifecycleAgent(
        g.copy(), birth_profile=1, profile_one_reproduce_enabled=False
    )
    kept_bp1 = agent_bp1.inherit_offspring(1, flip_birth_profile=False)
    flipped_to_0 = agent_bp1.inherit_offspring(2, flip_birth_profile=True)
    assert kept_bp1.birth_profile == 1
    assert kept_bp1.profile_one_reproduce_enabled is False
    assert flipped_to_0.birth_profile == 0
    assert flipped_to_0.profile_one_reproduce_enabled is False
    # Explicit 0 still supports flipping back to 1.
    flipped_back_to_1 = flipped_to_0.inherit_offspring(3, flip_birth_profile=True)
    assert flipped_back_to_1.birth_profile == 1

    # Legacy birth_profile=None preserves None (Profile 1 disallowed) when unflipped.
    legacy = LifecycleAgent(g.copy(), birth_profile=None)
    legacy_child = legacy.inherit_offspring(1, flip_birth_profile=False)
    assert legacy_child.birth_profile == 0
    with pytest.raises(ValueError, match="birth_profile"):
        legacy_child.inherit_offspring(2, flip_birth_profile=True)


def test_birth_profile_mutation_prob_one_alternates_generations_and_preserves_invariants():
    # Bud once when isolated (bud_gate = 1 - mask[0]), and reproduce every interval
    # when energy allows so gen 0 -> gen 1 (bp=1) -> gen 2 (bp=0) all occur.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.0,
        capacity=8.0,
        regen_per_interval=4.0,
        max_intake_per_cell=4.0,
        initial_fill=1.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={0: 0.4, 1: 0.25},
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    world = SharedLifecycleWorld(
        g.copy(),
        seed=5,
        birth_profile=0,
        profile_one_reproduce_enabled=False,
        birth_profile_mutation_prob=1.0,
        initial_energy=6.0,
        energy_max=8.0,
        max_cells=32,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True),
        separation_config=SeparationConfig(distance=1.5, speed=0.8),
        bond_energy_transfer_rate=0.2,
    )
    for _ in range(10):
        world.step()

    assert world.snapshot()["birth_profile_mutation_prob"] == 1.0
    assert_balance_conservation(world)

    lineage_by_id = {entry["id"]: entry for entry in world.agent_lineage}
    gen1_agents = [e for e in world.agent_lineage if e["generation"] == 1]
    gen2_agents = [e for e in world.agent_lineage if e["generation"] == 2]
    assert len(gen1_agents) >= 1
    assert len(gen2_agents) >= 1

    # With prob=1.0 from founder bp=0: gen 1 is bp=1 and gen 2 flips back to bp=0.
    for entry in gen1_agents:
        assert entry["birth_profile"] == 1
        assert entry["mutation_count"] == 0
        assert entry["mutations"] == []
    for entry in gen2_agents:
        assert entry["birth_profile"] == 0
        assert entry["mutation_count"] == 0
        assert entry["mutations"] == []

    born_agents = events_by(world, "agent_birth", "born")
    assert len(born_agents) >= 2
    cell_profile_by_id = {"cell-000000": 0}
    for ev in world.events:
        if ev["event"] == "bud" and ev.get("status") == "born":
            cell_profile_by_id[ev["child_cell_id"]] = int(ev["child_profile"])
        elif ev["event"] == "agent_birth" and ev.get("status") == "born":
            assert cell_profile_by_id[ev["parent_cell_id"]] == 0
            assert ev["child_profile"] == 0
            assert ev["birth_profile_mutated"] is True
            parent_bp = lineage_by_id[ev["parent_agent_id"]]["birth_profile"]
            assert ev["child_birth_profile"] == 1 - parent_bp
            assert ev["mutation_count"] == 0
            cell_profile_by_id[ev["child_cell_id"]] = 0

    # Verify gen-1 seed cells stayed Profile 0 while their bud children received Profile 1,
    # and founder (bp=0) cells stayed Profile 0 throughout.
    gen1_ids = {e["id"] for e in gen1_agents}
    gen1_cells = [c for c in world.cells if c.agent_id in gen1_ids]
    assert any(c.is_seed and c.profile == 0 for c in gen1_cells)
    assert any((not c.is_seed) and c.profile == 1 for c in gen1_cells)
    founder_cells = [c for c in world.cells if c.agent_id == "agent-000000"]
    assert all(c.profile == 0 for c in founder_cells)

    # Verify per-profile maintenance cost applied strictly per Cell profile on an active step:
    p0_before = sum(1 for c in world.cells if c.profile == 0)
    p1_before = sum(1 for c in world.cells if c.profile == 1)
    assert p0_before >= 1 and p1_before >= 1
    assert world.cost_config.maintenance_cost_for(0) == pytest.approx(0.4)
    assert world.cost_config.maintenance_cost_for(1) == pytest.approx(0.25)
    world.step()
    last_bal = world.balance_history[-1]
    assert last_bal["maintenance_due"] == pytest.approx(
        0.4 * p0_before + 0.25 * p1_before
    )
    assert_balance_conservation(world)


def test_birth_profile_mutation_rng_decoupled_from_cppn_and_deterministic():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=6.0,
        regen_per_interval=3.0,
        max_intake_per_cell=3.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        profile_maintenance_costs={0: 0.4, 1: 0.25},
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    mut_cfg = MutationConfig(0.5, 0.5, 0.1, 0.2, 0.2)

    def make_world(bp_prob: float) -> SharedLifecycleWorld:
        return SharedLifecycleWorld(
            g.copy(),
            seed=19,
            birth_profile=0,
            profile_one_reproduce_enabled=False,
            birth_profile_mutation_prob=bp_prob,
            initial_energy=6.0,
            energy_max=8.0,
            max_cells=32,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            mutation_config=mut_cfg,
            bond_energy_transfer_rate=0.2,
        )

    w_fixed = make_world(0.0)
    w_flip = make_world(1.0)
    for _ in range(3):
        w_fixed.step()
        w_flip.step()

    assert w_fixed.snapshot()["birth_profile_mutation_prob"] == 0.0
    fixed_births = events_by(w_fixed, "agent_birth", "born")
    flip_births = events_by(w_flip, "agent_birth", "born")
    assert len(fixed_births) >= 1 and len(flip_births) >= 1
    assert fixed_births[0]["birth_profile_mutated"] is False
    assert fixed_births[0]["child_birth_profile"] == 0
    assert flip_births[0]["birth_profile_mutated"] is True
    assert flip_births[0]["child_birth_profile"] == 1
    # Decoupled RNG stream: first offspring gets identical CPPN mutations and genome hash.
    assert flip_births[0]["mutations"] == fixed_births[0]["mutations"]
    assert flip_births[0]["genome_hash"] == fixed_births[0]["genome_hash"]

    # Independent worlds with probabilistic mutation replay identically.
    w_det_a = make_world(0.5)
    w_det_b = make_world(0.5)
    for _ in range(10):
        w_det_a.step()
        w_det_b.step()
    assert w_det_a.snapshot() == w_det_b.snapshot()
    assert w_det_a.events == w_det_b.events
    assert w_det_a.balance_history == w_det_b.balance_history
    assert w_det_a.agent_lineage == w_det_b.agent_lineage
    assert_balance_conservation(w_det_a)


def test_structural_mutation_world_validation():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        reproduce_gate=1.0,
        connections=(
            ConnectionGene(2, 18, 0.5),
            ConnectionGene(3, 19, 0.5),
            ConnectionGene(14, 22, -1.0),
        ),
    )
    with pytest.raises(ValueError, match="structural_mutation_config"):
        SharedLifecycleWorld(
            g.copy(),
            structural_mutation_config="bad",  # type: ignore[arg-type]
        )
    # Founder already has 3 connections, exceeding max_connections=2.
    with pytest.raises(ValueError, match="structural mutation limits"):
        SharedLifecycleWorld(
            g.copy(),
            structural_mutation_config=StructuralMutationConfig(0.1, 0.1, 6, 2, 1.0),
        )
    # Founder with 1 hidden node exceeds max_hidden=0.
    split_g, _ = g.split_connection(np.random.default_rng(0))
    with pytest.raises(ValueError, match="structural mutation limits"):
        SharedLifecycleWorld(
            split_g,
            structural_mutation_config=StructuralMutationConfig(0.1, 0.1, 0, 10, 1.0),
        )


def test_structural_mutation_split_add_and_combined_with_param_mutations():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(
            ConnectionGene(2, 18, 0.6),
            ConnectionGene(3, 19, -0.4),
            ConnectionGene(14, 22, -1.0),
        ),
    )
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=6.0,
        regen_per_interval=3.0,
        max_intake_per_cell=3.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )

    def run_three_steps(mut_cfg, struct_cfg):
        w = SharedLifecycleWorld(
            g.copy(),
            seed=23,
            birth_profile=0,
            initial_energy=6.0,
            energy_max=8.0,
            max_cells=32,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            mutation_config=mut_cfg,
            structural_mutation_config=struct_cfg,
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(3):
            w.step()
        return w

    # Split-only: +1 hidden, +1 connection, zero parameter mutations, parent intact.
    split_cfg = StructuralMutationConfig(1.0, 0.0, 6, 10, 1.0)
    w_split = run_three_steps(None, split_cfg)
    assert w_split.snapshot()["structural_mutation_config"] == {
        "split_prob": 1.0,
        "add_prob": 0.0,
        "max_hidden": 6,
        "max_connections": 10,
        "add_weight_range": 1.0,
    }
    assert w_split.root_agent.genome == g
    split_births = events_by(w_split, "agent_birth", "born")
    assert len(split_births) >= 1
    first_split_id = split_births[0]["child_agent_id"]
    lin_split = {e["id"]: e for e in w_split.agent_lineage}
    assert lin_split["agent-000000"]["hidden_nodes"] == 0
    assert lin_split["agent-000000"]["connection_count"] == 3
    assert lin_split[first_split_id]["hidden_nodes"] == 1
    assert lin_split[first_split_id]["connection_count"] == 4
    assert split_births[0]["structural_mutation"]["operation"] == "split"
    assert split_births[0]["structural_mutation"]["applied"] is True
    assert split_births[0]["mutations"] == []
    assert_balance_conservation(w_split)

    # Add-only: 0 hidden delta, +1 connection, zero parameter mutations.
    add_cfg = StructuralMutationConfig(0.0, 1.0, 6, 10, 0.8)
    w_add = run_three_steps(None, add_cfg)
    add_births = events_by(w_add, "agent_birth", "born")
    assert len(add_births) >= 1
    first_add_id = add_births[0]["child_agent_id"]
    lin_add = {e["id"]: e for e in w_add.agent_lineage}
    assert lin_add[first_add_id]["hidden_nodes"] == 0
    assert lin_add[first_add_id]["connection_count"] == 4
    assert add_births[0]["structural_mutation"]["operation"] == "add"
    assert add_births[0]["structural_mutation"]["applied"] is True
    assert add_births[0]["mutations"] == []
    assert_balance_conservation(w_add)

    # Combined param + split: child retains BOTH parameter-mutated weights AND split node/edges.
    param_cfg = MutationConfig(1.0, 0.0, 0.0, 0.25, 0.0)
    w_param = run_three_steps(param_cfg, None)
    w_both = run_three_steps(param_cfg, split_cfg)
    param_births = events_by(w_param, "agent_birth", "born")
    both_births = events_by(w_both, "agent_birth", "born")
    assert both_births[0]["mutations"] == param_births[0]["mutations"]
    assert len(both_births[0]["mutations"]) == 3

    child_param_genome = w_param.agents[param_births[0]["child_agent_id"]].genome
    child_both_genome = w_both.agents[both_births[0]["child_agent_id"]].genome
    assert len(child_both_genome.nodes) == len(child_param_genome.nodes) + 1
    assert len(child_both_genome.connections) == len(child_param_genome.connections) + 1
    # Every unsplit edge in child_both has the exact parameter-mutated weight from child_param,
    # and the split edge's outgoing weight also equals the parameter-mutated weight.
    change = both_births[0]["structural_mutation"]["change"]
    removed_key = (change["removed"]["source"], change["removed"]["target"])
    param_weights = {(e.source, e.target): e.weight for e in child_param_genome.connections}
    both_weights = {(e.source, e.target): e.weight for e in child_both_genome.connections}
    for key, expected_w in param_weights.items():
        if key == removed_key:
            out_key = (change["outgoing"]["source"], change["outgoing"]["target"])
            assert both_weights[out_key] == pytest.approx(expected_w)
            assert expected_w != dict(((e.source, e.target), e.weight) for e in g.connections)[key]
        else:
            assert both_weights[key] == pytest.approx(expected_w)


def test_structural_mutation_zero_probs_compatibility_and_determinism():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=6.0,
        regen_per_interval=3.0,
        max_intake_per_cell=3.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )

    def make_world(struct_cfg, mut_cfg=None, bp_prob=0.0):
        return SharedLifecycleWorld(
            g.copy(),
            seed=29,
            birth_profile=0,
            profile_one_reproduce_enabled=False,
            birth_profile_mutation_prob=bp_prob,
            initial_energy=6.0,
            energy_max=8.0,
            max_cells=32,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            mutation_config=mut_cfg,
            structural_mutation_config=struct_cfg,
            bond_energy_transfer_rate=0.2,
        )

    # Zero-prob structural config produces identical states, lineage, and hashes as None.
    w_none = make_world(None)
    w_zero = make_world(StructuralMutationConfig(0.0, 0.0, 6, 20, 1.0))
    for _ in range(8):
        w_none.step()
        w_zero.step()
    assert w_none.snapshot()["structural_mutation_config"] is None
    assert w_none.agent_lineage == w_zero.agent_lineage
    assert w_none.balance_history == w_zero.balance_history
    assert w_none.snapshot()["cells"] == w_zero.snapshot()["cells"]
    none_births = events_by(w_none, "agent_birth", "born")
    zero_births = events_by(w_zero, "agent_birth", "born")
    assert len(none_births) == len(zero_births) >= 1
    for e_none, e_zero in zip(none_births, zero_births):
        assert e_none["structural_mutation"] is None
        assert e_zero["structural_mutation"]["applied"] is False
        assert {k: v for k, v in e_none.items() if k != "structural_mutation"} == {
            k: v for k, v in e_zero.items() if k != "structural_mutation"
        }

    # All three mutation streams (param + struct + birth_profile) replay deterministically.
    mut_cfg = MutationConfig(0.3, 0.3, 0.1, 0.15, 0.15)
    struct_cfg = StructuralMutationConfig(0.3, 0.3, 6, 20, 1.0)
    w_a = make_world(struct_cfg, mut_cfg=mut_cfg, bp_prob=0.2)
    w_b = make_world(struct_cfg, mut_cfg=mut_cfg, bp_prob=0.2)
    for _ in range(10):
        w_a.step()
        w_b.step()
    assert w_a.snapshot() == w_b.snapshot()
    assert w_a.events == w_b.events
    assert w_a.balance_history == w_b.balance_history
    assert w_a.agent_lineage == w_b.agent_lineage
    assert_balance_conservation(w_a)


def test_corpse_return_validation():
    for bad in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.5"):
        with pytest.raises(ValueError, match="corpse_return_fraction"):
            DeathConfig(corpse_return_fraction=bad)  # type: ignore[arg-type]

    g = make_lifecycle_genome()
    with pytest.raises(ValueError, match="corpse_return_fraction"):
        SharedLifecycleWorld(
            g.copy(),
            resource_config=None,
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=5, corpse_return_fraction=0.5),
        )


def test_resource_grid_deposit_batch_order_invariance_overflow_and_off_grid():
    cfg = ResourceGridConfig(
        width=3,
        height=3,
        cell_size=1.0,
        capacity=1.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.0,
        initial_fill=0.7,
    )
    items = [
        ("cell-000000", (0.0, 0.0), 0.1),
        ("cell-000001", (0.0, 0.0), 0.2),
        ("cell-000002", (0.0, 0.0), 0.3),
    ]
    ref_amounts = None
    ref_total = None
    ref_per_cell = None
    for perm in permutations(items):
        grid = ResourceGrid(cfg)
        total, per_cell = grid.deposit_batch(perm)
        grid.validate()
        assert float(np.max(grid.amounts)) <= cfg.capacity
        assert total == pytest.approx(0.3, abs=1e-12)
        assert sum(per_cell.values()) == pytest.approx(total, abs=1e-12)
        if ref_amounts is None:
            ref_amounts = grid.amounts.copy()
            ref_total = total
            ref_per_cell = per_cell
        else:
            assert np.array_equal(grid.amounts, ref_amounts)
            assert total == ref_total
            assert per_cell == ref_per_cell

    # Full tile overflows completely (0 deposited), off-grid deposits 0, empty deposits 0.
    full_grid = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=1.0, regen_per_interval=0.0,
            max_intake_per_cell=1.0, initial_fill=1.0,
        )
    )
    total_full, per_full = full_grid.deposit_batch([("cell-0", (0.0, 0.0), 0.8)])
    assert total_full == 0.0
    assert per_full == {"cell-0": 0.0}

    empty_grid = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0, regen_per_interval=0.0,
            max_intake_per_cell=1.0, initial_fill=0.0,
        )
    )
    total_off, per_off = empty_grid.deposit_batch([("cell-off", (50.0, -50.0), 1.5)])
    assert total_off == 0.0
    assert per_off == {"cell-off": 0.0}
    assert empty_grid.total_resource == 0.0
    assert empty_grid.deposit_batch([]) == (0.0, {})

    # Duplicate cell_id is explicitly rejected.
    with pytest.raises(ValueError, match="duplicate cell_id"):
        empty_grid.deposit_batch([("cell-dup", (0.0, 0.0), 0.1), ("cell-dup", (0.0, 0.0), 0.2)])

    # Upward float-rounding guard: actual deposit never exceeds requested amount.
    large_grid = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=1e5, regen_per_interval=0.0,
            max_intake_per_cell=1.0, initial_fill=0.5,
        )
    )
    req_tiny = 5.0e-12
    dep_tiny, per_tiny = large_grid.deposit_batch([("cell-tiny", (0.0, 0.0), req_tiny)])
    assert 0.0 <= dep_tiny <= req_tiny
    assert sum(per_tiny.values()) == pytest.approx(dep_tiny, abs=1e-15)


def test_corpse_return_lifespan_starvation_intake_zero_skip_and_determinism(monkeypatch):
    # 1) Lifespan death returns exact 0.8 * lost on depleted tile (with no-death interval 0 first).
    g_idle = make_lifecycle_genome()
    depleted_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=4.0, regen_per_interval=0.0,
        max_intake_per_cell=1.5, initial_fill=0.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )
    w_life = SharedLifecycleWorld(
        g_idle.copy(),
        seed=0,
        initial_energy=3.0,
        energy_max=6.0,
        resource_config=depleted_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=2, corpse_return_fraction=0.8),
    )
    w_life.step()  # age becomes 1 -> no deaths (tests early return (0.0, 0.0))
    assert w_life.balance_history[-1]["death_energy_lost"] == 0.0
    assert w_life.balance_history[-1]["corpse_energy_returned"] == 0.0
    w_life.step()  # age becomes 2 -> lifespan death with remaining energy 3.0 - 0.8 = 2.2
    deaths = events_by(w_life, "cell_death")
    assert len(deaths) == 1
    expected_lost = 2.2
    expected_ret = 0.8 * expected_lost
    assert deaths[0]["energy_lost"] == pytest.approx(expected_lost)
    assert deaths[0]["corpse_energy_returned"] == pytest.approx(expected_ret)
    assert w_life.balance_history[-1]["corpse_energy_returned"] == pytest.approx(expected_ret)
    assert w_life.resource_grid.total_resource == pytest.approx(expected_ret)
    assert w_life.snapshot()["corpse_return_fraction"] == 0.8
    assert_balance_conservation(w_life)

    # 2) Corpse energy deposited by a dying parent feeds a surviving cell on the next interval.
    g_bud = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(0.2, 0.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    w_feed = SharedLifecycleWorld(
        g_bud.copy(),
        seed=1,
        initial_energy=6.0,
        energy_max=6.0,
        resource_config=ResourceGridConfig(
            width=5, height=5, cell_size=3.0, capacity=4.0, regen_per_interval=0.0,
            max_intake_per_cell=1.5, initial_fill=0.0,
        ),
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=2, corpse_return_fraction=0.8),
        bond_energy_transfer_rate=0.0,
    )
    w_feed.step()  # parent (age 1) buds child at distance 1.0 -> same center tile (cell_size=3.0)
    assert len(w_feed.cells) == 2
    w_feed.step()  # parent reaches age 2 and dies on center tile, depositing corpse energy
    assert w_feed.balance_history[-1]["corpse_energy_returned"] > 0.0
    assert len(w_feed.cells) == 1
    w_feed.step()  # next interval: surviving child harvests from corpse deposit (regen=0)
    assert w_feed.balance_history[-1]["intake"] > 0.0
    assert_balance_conservation(w_feed)

    # 3) Starvation death (energy == 0.0) returns 0.0 even when corpse_return_fraction == 0.8.
    w_starve = SharedLifecycleWorld(
        g_idle.copy(),
        seed=2,
        initial_energy=0.2,
        energy_max=6.0,
        resource_config=depleted_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=None, corpse_return_fraction=0.8),
    )
    w_starve.step()
    starve_deaths = events_by(w_starve, "cell_death")
    assert len(starve_deaths) == 1
    assert starve_deaths[0]["energy_lost"] == 0.0
    assert starve_deaths[0]["corpse_energy_returned"] == 0.0
    assert w_starve.resource_grid.total_resource == 0.0
    assert_balance_conservation(w_starve)

    # 4) corpse_return_fraction == 0.0 never invokes ResourceGrid.deposit_batch.
    def _fail_deposit(*args, **kwargs):
        raise AssertionError("deposit_batch must not be called when corpse_return_fraction == 0.0")

    monkeypatch.setattr(ResourceGrid, "deposit_batch", _fail_deposit)
    w_zero = SharedLifecycleWorld(
        g_idle.copy(),
        seed=3,
        initial_energy=3.0,
        energy_max=6.0,
        resource_config=depleted_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=1, corpse_return_fraction=0.0),
    )
    w_zero.step()
    zero_deaths = events_by(w_zero, "cell_death")
    assert len(zero_deaths) == 1
    assert zero_deaths[0]["corpse_energy_returned"] == 0.0
    assert_balance_conservation(w_zero)
    monkeypatch.undo()

    # 5) Independent worlds with corpse return replay deterministically.
    g_rep = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_rep = ResourceGridConfig(
        width=7, height=7, cell_size=1.0, capacity=2.0, regen_per_interval=0.45,
        max_intake_per_cell=1.5, initial_fill=1.0,
    )

    def run_det():
        w = SharedLifecycleWorld(
            g_rep.copy(),
            seed=17,
            initial_energy=6.0,
            energy_max=6.0,
            max_cells=32,
            resource_config=res_rep,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=4, corpse_return_fraction=0.8),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(10):
            w.step()
        return w

    w_a, w_b = run_det(), run_det()
    assert w_a.snapshot() == w_b.snapshot()
    assert w_a.events == w_b.events
    assert w_a.balance_history == w_b.balance_history
    assert w_a.cumulative_balance["corpse_energy_returned"] > 0.0
    assert_balance_conservation(w_a)


def test_resource_diffusion_rate_validation():
    for bad in (True, False, -0.01, 0.251, float("nan"), float("inf"), "0.1"):
        with pytest.raises(ValueError, match="diffusion_rate"):
            ResourceGridConfig(
                width=3,
                height=3,
                cell_size=1.0,
                capacity=2.0,
                regen_per_interval=0.0,
                max_intake_per_cell=1.0,
                diffusion_rate=bad,  # type: ignore[arg-type]
            )
    valid = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=1.0, diffusion_rate=0.25,
    )
    assert valid.diffusion_rate == 0.25


def test_resource_grid_diffuse_analytical_symmetry_bounds_and_inplace():
    # 1) d=0.0 leaves array identity and values untouched and returns 0.0.
    g_zero = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.0,
        )
    )
    g_zero.amounts[1, 1] = 2.0
    ref_zero = g_zero.amounts
    assert g_zero.diffuse() == 0.0
    assert g_zero.amounts is ref_zero
    assert g_zero.amounts[1, 1] == 2.0
    assert g_zero.snapshot()["diffusion_rate"] == 0.0

    # 2) 3x3 point source analytical check, in-place mutation, regenerate & total_resource visibility.
    g = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.1, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.10,
        )
    )
    g.amounts[1, 1] = 2.0
    before_ref = g.amounts
    before_sum = g.total_resource
    moved = g.diffuse()
    assert g.amounts is before_ref
    assert moved == pytest.approx(0.8, abs=1e-12)
    assert abs(g.total_resource - before_sum) < 1e-12
    expected = np.array(
        [[0.0, 0.2, 0.0], [0.2, 1.2, 0.2], [0.0, 0.2, 0.0]], dtype=float
    )
    np.testing.assert_allclose(g.amounts, expected, atol=1e-14)
    g.validate()
    regen_added = g.regenerate()
    assert regen_added == pytest.approx(0.9, abs=1e-12)
    assert g.total_resource == pytest.approx(2.9, abs=1e-12)

    # 3) d=0.25 extreme single-tile capacity bounds & conservation, plus out-of-bounds ValueError.
    g_max = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.25,
        )
    )
    g_max.amounts[1, 1] = 2.0
    moved_max = g_max.diffuse()
    assert moved_max == pytest.approx(2.0, abs=1e-12)
    assert abs(g_max.total_resource - 2.0) < 1e-12
    assert float(np.min(g_max.amounts)) >= 0.0
    assert float(np.max(g_max.amounts)) <= 2.0
    g_max.validate()

    # Corrupted out-of-bounds or non-finite state raises ValueError instead of silent clip.
    g_bad = ResourceGrid(
        ResourceGridConfig(
            width=2, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.10,
        )
    )
    g_bad.amounts[0, 0] = 5.0
    with pytest.raises(ValueError, match="out-of-bounds"):
        g_bad.diffuse()
    g_bad.amounts[0, 0] = float("nan")
    with pytest.raises(ValueError, match="out-of-bounds"):
        g_bad.diffuse()

    # 4) 1x1, 1x3, 3x1 boundary conservation and non-square 2x3 transpose & flip symmetry.
    for w_dim, h_dim in ((1, 1), (3, 1), (1, 3)):
        g_edge = ResourceGrid(
            ResourceGridConfig(
                width=w_dim, height=h_dim, cell_size=1.0, capacity=2.0,
                regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
                diffusion_rate=0.2,
            )
        )
        g_edge.amounts[0, 0] = 1.5
        g_edge.diffuse()
        assert abs(g_edge.total_resource - 1.5) < 1e-12
        g_edge.validate()

    raw_2x3 = np.array([[1.8, 0.2, 0.9], [0.1, 1.4, 0.0]], dtype=float)
    g_2x3 = ResourceGrid(
        ResourceGridConfig(
            width=3, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.15,
        )
    )
    g_2x3.amounts[...] = raw_2x3
    m_2x3 = g_2x3.diffuse()

    g_3x2 = ResourceGrid(
        ResourceGridConfig(
            width=2, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.15,
        )
    )
    g_3x2.amounts[...] = raw_2x3.T
    m_3x2 = g_3x2.diffuse()
    np.testing.assert_allclose(g_3x2.amounts, g_2x3.amounts.T, atol=1e-14)
    assert m_3x2 == pytest.approx(m_2x3, abs=1e-14)

    g_flip = ResourceGrid(
        ResourceGridConfig(
            width=3, height=2, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
            diffusion_rate=0.15,
        )
    )
    g_flip.amounts[...] = raw_2x3[::-1, ::-1]
    m_flip = g_flip.diffuse()
    np.testing.assert_allclose(g_flip.amounts, g_2x3.amounts[::-1, ::-1], atol=1e-14)
    assert m_flip == pytest.approx(m_2x3, abs=1e-14)


def test_corpse_return_plus_diffusion_feeds_adjacent_tile_and_replays():
    # Parent buds a neighbor onto adjacent tile (distance 1.0, cell_size=1.0), then dies
    # of max_age=2 on center tile (2, 2). With d=0.0 the neighbor harvests 0; with d=0.10
    # the diffused corpse deposit reaches tile (2, 3) with exact 0.10 * deposited and feeds it.
    g_bud = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )

    def run_pair(diff_rate: float) -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g_bud.copy(),
            seed=1,
            initial_energy=6.0,
            energy_max=6.0,
            resource_config=ResourceGridConfig(
                width=5, height=5, cell_size=1.0, capacity=4.0,
                regen_per_interval=0.0, max_intake_per_cell=1.5, initial_fill=0.0,
                diffusion_rate=diff_rate,
            ),
            cost_config=cost_cfg,
            death_config=DeathConfig(
                kill_at_zero_energy=True, max_age=2, corpse_return_fraction=0.8
            ),
            bond_energy_transfer_rate=0.0,
        )
        w.step()  # parent buds child onto adjacent tile (2, 3)
        assert len(w.cells) == 2
        w.step()  # parent dies on (2, 2) -> corpse deposit -> diffusion
        return w

    w_no_diff = run_pair(0.0)
    w_diff = run_pair(0.10)
    deposited = w_diff.balance_history[-1]["corpse_energy_returned"]
    assert deposited > 0.0
    assert w_no_diff.balance_history[-1]["resource_diffused"] == 0.0
    assert w_diff.balance_history[-1]["resource_diffused"] == pytest.approx(
        0.4 * deposited, abs=1e-12
    )
    # Adjacent tile (2, 3) received exact 0.10 * deposited after diffusion.
    assert w_diff.resource_grid.amounts[2, 3] == pytest.approx(0.10 * deposited, abs=1e-12)
    assert w_no_diff.resource_grid.amounts[2, 3] == 0.0

    # Next interval: surviving neighbor on (2, 3) harvests diffused corpse energy only when d > 0.
    w_no_diff.step()
    w_diff.step()
    assert w_no_diff.balance_history[-1]["intake"] == 0.0
    assert w_diff.balance_history[-1]["intake"] == pytest.approx(0.10 * deposited, abs=1e-12)
    assert_balance_conservation(w_no_diff)
    assert_balance_conservation(w_diff)

    # Independent 2-World determinism with diffusion + corpse return.
    g_rep = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_det = ResourceGridConfig(
        width=7, height=7, cell_size=1.0, capacity=2.0, regen_per_interval=0.45,
        max_intake_per_cell=1.5, initial_fill=1.0, diffusion_rate=0.10,
    )

    def run_det():
        w = SharedLifecycleWorld(
            g_rep.copy(),
            seed=21,
            initial_energy=6.0,
            energy_max=6.0,
            max_cells=32,
            resource_config=res_det,
            cost_config=cost_cfg,
            death_config=DeathConfig(
                kill_at_zero_energy=True, max_age=5, corpse_return_fraction=0.8
            ),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for _ in range(10):
            w.step()
        return w

    w_a, w_b = run_det(), run_det()
    assert w_a.snapshot() == w_b.snapshot()
    assert w_a.events == w_b.events
    assert w_a.balance_history == w_b.balance_history
    assert w_a.cumulative_balance["resource_diffused"] > 0.0
    assert_balance_conservation(w_a)


def _make_22_input_genome(
    *,
    bud_gate=0.0,
    bud_direction=(1.0, 0.0),
    reproduce_gate=0.0,
    reproduce_direction=(0.0, 1.0),
    connections=(),
) -> CPPNGenome:
    biases = [
        1.0,
        0.0,
        0.0,
        0.0,
        bud_gate,
        *bud_direction,
        0.0,
        reproduce_gate,
        *reproduce_direction,
    ]
    nodes = tuple(NodeGene(22 + i, "identity", b) for i, b in enumerate(biases))
    return CPPNGenome(22, 11, nodes, tuple(connections), tuple(range(22, 33)))


def test_environment_sensing_validation():
    g18 = make_lifecycle_genome(reproduce_gate=1.0)
    g22 = _make_22_input_genome(reproduce_gate=1.0)
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5,
    )

    with pytest.raises(ValueError, match="environment_sensing"):
        SharedLifecycleWorld(g18.copy(), environment_sensing=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero_environment_inputs"):
        SharedLifecycleWorld(
            g22.copy(), resource_config=res_cfg, environment_sensing=True, zero_environment_inputs=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="zero_environment_inputs"):
        SharedLifecycleWorld(g18.copy(), resource_config=res_cfg, zero_environment_inputs=True)
    with pytest.raises(ValueError, match="resource_config"):
        SharedLifecycleWorld(g22.copy(), resource_config=None, environment_sensing=True)
    # Mixed 18 / 22 genome mismatches are explicitly rejected.
    with pytest.raises(ValueError, match="22 inputs"):
        SharedLifecycleWorld(g18.copy(), resource_config=res_cfg, environment_sensing=True)
    with pytest.raises(ValueError, match="18 inputs"):
        SharedLifecycleWorld(g22.copy(), resource_config=res_cfg, environment_sensing=False)

    # Unsupported genome width (20) rejected on LifecycleAgent directly.
    g20 = CPPNGenome(
        20, 11, tuple(NodeGene(20 + i, "identity", 0.0) for i in range(11)), (), tuple(range(20, 31))
    )
    with pytest.raises(ValueError, match="18, 22, or 26"):
        LifecycleAgent(g20)


def test_resource_grid_sense_local_nonsquare_gradients_boundary_and_off_grid():
    # Non-square 4 (width/x) x 3 (height/y) grid to catch any x/y axis swap.
    cfg = ResourceGridConfig(
        width=4, height=3, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=1.0, initial_fill=0.0,
    )
    grid = ResourceGrid(cfg)
    # Horizontal gradient: x increases from left (ix=0) to right (ix=3).
    for ix in range(4):
        grid.amounts[:, ix] = 0.5 * ix  # normalized: 0.0, 0.25, 0.5, 0.75
    # Center-left tile (iy=1, ix=1): world center (-0.5, 0.0).
    assert grid.tile_index((-0.5, 0.0)) == (1, 1)
    loc, gx, gy = grid.sense_local((-0.5, 0.0))
    assert loc == pytest.approx(0.25)
    assert gx == pytest.approx(0.5 * (0.5 - 0.0))  # +0.25 (richer toward +x)
    assert gy == pytest.approx(0.0)

    # Vertical gradient: y increases from bottom (iy=0) to top (iy=2).
    grid.amounts[...] = 0.0
    for iy in range(3):
        grid.amounts[iy, :] = 0.8 * iy  # normalized: 0.0, 0.4, 0.8
    loc_y, gx_y, gy_y = grid.sense_local((-0.5, 0.0))
    assert loc_y == pytest.approx(0.4)
    assert gx_y == pytest.approx(0.0)
    assert gy_y == pytest.approx(0.5 * (0.8 - 0.0))  # +0.4 (richer toward +y)

    # Uniform grid boundary tile: off-grid neighbor treated as 0.0 -> inward gradient.
    grid.amounts[...] = 2.0  # normalized 1.0 everywhere on grid
    # Right edge tile (iy=1, ix=3): world center (1.5, 0.0) -> left=1.0, right=0.0 -> gx=-0.5.
    assert grid.tile_index((1.5, 0.0)) == (1, 3)
    loc_b, gx_b, gy_b = grid.sense_local((1.5, 0.0))
    assert loc_b == pytest.approx(1.0)
    assert gx_b == pytest.approx(-0.5)
    assert gy_b == pytest.approx(0.0)

    # Off-grid position and zero-capacity grid both return (0.0, 0.0, 0.0).
    assert grid.sense_local((50.0, 50.0)) == (0.0, 0.0, 0.0)
    zero_cap = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=0.0,
            regen_per_interval=0.0, max_intake_per_cell=1.0,
        )
    )
    assert zero_cap.sense_local((0.0, 0.0)) == (0.0, 0.0, 0.0)


def test_environment_sensing_inputs_mutated_offspring_and_replay():
    g18 = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    g22 = _make_22_input_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 26, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=0.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )

    w18 = SharedLifecycleWorld(
        g18.copy(), seed=7, initial_energy=6.0, energy_max=8.0,
        resource_config=res_cfg, cost_config=cost_cfg,
    )
    w22 = SharedLifecycleWorld(
        g22.copy(), seed=7, initial_energy=6.0, energy_max=8.0,
        resource_config=res_cfg, cost_config=cost_cfg,
        environment_sensing=True, zero_environment_inputs=False,
    )
    w22_zero = SharedLifecycleWorld(
        g22.copy(), seed=7, initial_energy=6.0, energy_max=8.0,
        resource_config=res_cfg, cost_config=cost_cfg,
        environment_sensing=True, zero_environment_inputs=True,
    )
    # Give w22 an asymmetric tile gradient before inspecting inputs_for.
    w22.resource_grid.amounts[2, 3] = 2.0  # right of center (2, 2) -> 1.0
    w22.resource_grid.amounts[2, 1] = 0.0  # left of center (2, 2) -> 0.0
    inp18 = w18.inputs_for("cell-000000")
    inp22 = w22.inputs_for("cell-000000")
    inp22_zero = w22_zero.inputs_for("cell-000000")
    assert inp18.shape == (18,)
    assert inp22.shape == (22,)
    np.testing.assert_array_equal(inp22[:18], inp18)
    np.testing.assert_array_equal(inp22_zero[:18], inp18)
    np.testing.assert_allclose(inp22[18:], [0.5, 0.5, 0.0, 6.0 / 8.0], atol=1e-12)
    np.testing.assert_array_equal(inp22_zero[18:], [0.0, 0.0, 0.0, 0.0])
    assert w18.snapshot()["environment_sensing"] is False
    assert w22.snapshot()["environment_sensing"] is True
    assert w22.snapshot()["zero_environment_inputs"] is False
    assert w22_zero.snapshot()["zero_environment_inputs"] is True

    # 22-input offspring with parameter + structural mutations preserve input_size=22 and replay identically.
    mut_cfg = MutationConfig(0.3, 0.3, 0.05, 0.15, 0.15)
    struct_cfg = StructuralMutationConfig(0.3, 0.3, 6, 20, 1.0)
    for zero_flag in (False, True):
        def make_mut_world():
            w = SharedLifecycleWorld(
                g22.copy(),
                seed=13,
                initial_energy=6.0,
                energy_max=8.0,
                max_cells=32,
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=DeathConfig(kill_at_zero_energy=True, max_age=20),
                separation_config=SeparationConfig(distance=1.5, speed=0.8),
                mutation_config=mut_cfg,
                structural_mutation_config=struct_cfg,
                environment_sensing=True,
                zero_environment_inputs=zero_flag,
            )
            for _ in range(8):
                w.step()
            return w

        wa, wb = make_mut_world(), make_mut_world()
        assert wa.snapshot() == wb.snapshot()
        assert wa.events == wb.events
        assert wa.balance_history == wb.balance_history
        assert len(wa.agent_lineage) >= 2
        assert all(a.genome.input_size == 22 for a in wa.agents.values())
        assert_balance_conservation(wa)


def test_shared_lifecycle_physics_config_validation():
    g = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))

    with pytest.raises(ValueError, match="physics_config"):
        SharedLifecycleWorld(g.copy(), physics_config="bad")  # type: ignore[arg-type]

    # dt mismatches rejected without silent override.
    with pytest.raises(ValueError, match="physics_config.dt"):
        SharedLifecycleWorld(
            g.copy(),
            physics_dt=0.01,
            max_cells=16,
            physics_config=InertialPhysicsConfig(dt=0.005, max_cells=16),
        )
    with pytest.raises(ValueError, match="physics_config.dt"):
        SharedLifecycleWorld(
            g.copy(),
            physics_dt=0.005,
            max_cells=16,
            physics_config=InertialPhysicsConfig(dt=0.01, max_cells=16),
        )
    # Unsupported dt (0.007) still rejected even when physics_dt and physics_config.dt match.
    with pytest.raises(ValueError, match="physics_dt"):
        SharedLifecycleWorld(
            g.copy(),
            physics_dt=0.007,
            max_cells=16,
            physics_config=InertialPhysicsConfig(dt=0.007, max_cells=16),
        )
    # max_cells mismatch rejected without silent override.
    with pytest.raises(ValueError, match="physics_config.max_cells"):
        SharedLifecycleWorld(
            g.copy(),
            physics_dt=0.01,
            max_cells=16,
            physics_config=InertialPhysicsConfig(dt=0.01, max_cells=32),
        )


def test_shared_lifecycle_physics_config_default_equivalence_and_lifecycle_preservation():
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        contraction=0.5,
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.4, max_intake_per_cell=1.5, initial_fill=0.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=4)

    # physics_config=None must be bit-identical to explicit default InertialPhysicsConfig.
    w_none = SharedLifecycleWorld(
        g.copy(), seed=5, physics_dt=0.01, max_cells=16,
        initial_energy=6.0, energy_max=8.0,
        resource_config=res_cfg, cost_config=cost_cfg, death_config=death_cfg,
        physics_config=None,
    )
    w_explicit = SharedLifecycleWorld(
        g.copy(), seed=5, physics_dt=0.01, max_cells=16,
        initial_energy=6.0, energy_max=8.0,
        resource_config=res_cfg, cost_config=cost_cfg, death_config=death_cfg,
        physics_config=InertialPhysicsConfig(dt=0.01, max_cells=16),
    )
    for _ in range(8):
        w_none.step()
        w_explicit.step()
    assert w_none.snapshot() == w_explicit.snapshot()
    assert w_none.events == w_explicit.events
    assert w_none.balance_history == w_explicit.balance_history
    assert w_none.snapshot()["physics"]["bond_normal_drag"] == 0.0
    assert w_none.snapshot()["physics"]["quadratic_drag"] == 0.0

    # Custom propulsion config survives both _finish_spawn (bud) and _apply_deaths and replays identically.
    prop_cfg = InertialPhysicsConfig(
        dt=0.005,
        max_cells=16,
        drag=0.8,
        spring_stiffness=15.0,
        repulsion_stiffness=150.0,
        max_strain=0.25,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=4.0,
        quadratic_drag=10.0,
    )

    def run_prop():
        w = SharedLifecycleWorld(
            g.copy(), seed=5, physics_dt=0.005, max_cells=16,
            initial_energy=6.0, energy_max=8.0,
            resource_config=res_cfg, cost_config=cost_cfg, death_config=death_cfg,
            physics_config=prop_cfg,
        )
        for _ in range(8):
            w.step()
        return w

    wp1, wp2 = run_prop(), run_prop()
    assert wp1.physics_solver.config == prop_cfg
    assert wp1.snapshot() == wp2.snapshot()
    assert wp1.events == wp2.events
    assert wp1.snapshot()["physics"]["bond_normal_drag"] == 4.0
    assert wp1.snapshot()["physics"]["quadratic_drag"] == 10.0
    assert wp1.snapshot()["physics"]["dt"] == 0.005
    assert any(e["event"] == "bud" and e["status"] == "born" for e in wp1.events)
    assert any(e["event"] == "cell_death" for e in wp1.events)
    assert_balance_conservation(wp1)


def test_shared_lifecycle_physics_config_explicit_drag_stability_failure():
    # Extreme bond_normal_drag=250.0 triggers (1 + 0.5*250*1)*0.01 = 1.26 >= 1.0 on a 2-cell body.
    g = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        contraction=0.5,
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    bad_drag_cfg = InertialPhysicsConfig(
        dt=0.01, max_cells=16, bond_normal_drag=250.0
    )
    w = SharedLifecycleWorld(
        g.copy(), seed=0, physics_dt=0.01, max_cells=16,
        initial_energy=10.0, energy_max=10.0,
        physics_config=bad_drag_cfg,
    )
    w.step()  # 1 cell -> buds 2nd cell at end of interval 0 (no bond yet during physics)
    assert len(w.physics_solver.bonds) == 1
    with pytest.raises(PhysicsFailure) as exc_info:
        w.step()  # interval 1 physics sees bond degree=1 -> drag_stability_limit
    assert exc_info.value.reason == "drag_stability_limit"
    assert w.failed is True
    assert w.failure is not None
    assert w.failure["reason"] == "drag_stability_limit"
    assert any(
        e["event"] == "failure" and e["reason"] == "drag_stability_limit"
        for e in w.events
    )


def _make_26_input_genome(
    *,
    state_biases=(0.0, 0.0, 0.0, 0.0),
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
    nodes = tuple(NodeGene(26 + i, "identity", b) for i, b in enumerate(biases))
    return CPPNGenome(26, 11, nodes, tuple(connections), tuple(range(26, 37)))


def test_bond_signaling_validation():
    g18 = make_lifecycle_genome(reproduce_gate=1.0)
    g22 = _make_22_input_genome(reproduce_gate=1.0)
    g26 = _make_26_input_genome(reproduce_gate=1.0)
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5,
    )

    with pytest.raises(ValueError, match="bond_signaling"):
        SharedLifecycleWorld(
            g26.copy(), resource_config=res_cfg, environment_sensing=True, bond_signaling=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="zero_bond_signals"):
        SharedLifecycleWorld(
            g26.copy(), resource_config=res_cfg, environment_sensing=True,
            bond_signaling=True, zero_bond_signals=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="zero_bond_signals"):
        SharedLifecycleWorld(
            g22.copy(), resource_config=res_cfg, environment_sensing=True, zero_bond_signals=True
        )
    with pytest.raises(ValueError, match="bond_signaling requires environment_sensing"):
        SharedLifecycleWorld(
            g26.copy(), resource_config=res_cfg, environment_sensing=False, bond_signaling=True
        )
    # Cross-reject mismatched widths on both primary founder and second_genome.
    with pytest.raises(ValueError, match="22 inputs"):
        SharedLifecycleWorld(
            g26.copy(), resource_config=res_cfg, environment_sensing=True, bond_signaling=False
        )
    with pytest.raises(ValueError, match="26 inputs"):
        SharedLifecycleWorld(
            g22.copy(), resource_config=res_cfg, environment_sensing=True, bond_signaling=True
        )
    with pytest.raises(ValueError, match="18 inputs"):
        SharedLifecycleWorld(g26.copy(), resource_config=res_cfg)
    with pytest.raises(ValueError, match="26 inputs"):
        SharedLifecycleWorld(
            g26.copy(),
            second_genome=g22.copy(),
            founder_positions=((-1.0, 0.0), (1.0, 0.0)),
            resource_config=res_cfg,
            environment_sensing=True,
            bond_signaling=True,
        )


def test_bond_signaling_two_phase_sync_order_invariance_tanh_and_intra_agent_boundary():
    import math

    res_cfg = ResourceGridConfig(
        width=7, height=7, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.2, max_intake_per_cell=1.5, initial_fill=0.5,
    )
    # 1) Build 3-cell star around c0 (c0 -- c1 at +x, c0 -- c2 at +y).
    # First bud c1 along (+1, 0), then bud c2 along (0, +1).
    g_bud_x = _make_26_input_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    w = SharedLifecycleWorld(
        g_bud_x.copy(), seed=0, initial_energy=20.0, energy_max=20.0,
        resource_config=res_cfg, environment_sensing=True, bond_signaling=True,
    )
    w.step()  # c0 -- c1
    g_bud_y = _make_26_input_genome(
        bud_gate=0.0, bud_direction=(0.0, 1.0),
        # Only c0 (dev_x=0) buds c2: bias +1 - 2*dev_x -> +1 at c0, -1 at c1
        connections=(ConnectionGene(0, 30, -2.0),),
    )
    # Adjust node 30 bias to 1.0 so c0 buds and c1 does not.
    nodes_y = list(g_bud_y.nodes)
    nodes_y[4] = NodeGene(30, "identity", 1.0)
    g_bud_y = CPPNGenome(26, 11, tuple(nodes_y), g_bud_y.connections, g_bud_y.output_ids)
    w.root_agent.genome = g_bud_y
    for c in w.cells:
        c.genome = g_bud_y
    w.step()  # 3-cell star: c0 -- c1, c0 -- c2
    assert len(w.cells) == 3

    # Assign distinct state[2] values: c0=0.0, c1=+3.0, c2=-1.5.
    c0, c1, c2 = w.cells
    c0.state[2] = 0.0
    c1.state[2] = 3.0
    c2.state[2] = -1.5

    inp_c0 = w.inputs_for(c0.id)
    assert inp_c0.shape == (26,)
    # Slots 0 and 1 occupied (c1 at slot 0, c2 at slot 1); slots 2 and 3 empty.
    np.testing.assert_array_equal(inp_c0[14:18], [1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        inp_c0[22:26], [math.tanh(3.0), math.tanh(-1.5), 0.0, 0.0], atol=1e-12
    )
    # Check signals[k] matches relative[k] neighbor and is 0 whenever mask[k] == 0.
    assert inp_c0[6] > 0.5 and inp_c0[22] == pytest.approx(math.tanh(3.0))
    assert inp_c0[9] > 0.5 and inp_c0[23] == pytest.approx(math.tanh(-1.5))
    assert inp_c0[24] == 0.0 and inp_c0[25] == 0.0

    # Reversing bonds and cells list order must not change inputs_for.
    w.physics_solver.bonds = tuple(reversed(w.physics_solver.bonds))
    w.cells.reverse()
    np.testing.assert_array_equal(w.inputs_for(c0.id), inp_c0)
    w.cells.sort(key=lambda c: c.birth_order)

    # 2) Strict two-phase timing: same-tick state[2] write is NOT visible until next tick.
    # Reset states to 0; wire genome so c1 (dev_x=1) writes state[2]=+3.0 and c0 copies
    # nbr_signal[0] (input 22) into state[3] (output 3, node 29).
    for c in w.cells:
        c.state[...] = 0.0
    g_sync = _make_26_input_genome(
        connections=(
            ConnectionGene(0, 28, 3.0),   # state[2] = 3.0 * dev_x -> c1 writes +3.0
            ConnectionGene(22, 29, 1.0),  # state[3] = nbr_signal[0]
        )
    )
    w.root_agent.genome = g_sync
    for c in w.cells:
        c.genome = g_sync
    w.step()
    # After tick 1: c1 now has state[2]=+3.0, but c0 saw c1's OLD state[2]=0.0 during tick 1!
    assert c1.state[2] == pytest.approx(3.0)
    assert c0.state[3] == pytest.approx(0.0)
    w.step()
    # After tick 2: c0 received math.tanh(3.0) from c1's committed tick-1 state[2]!
    assert c0.state[3] == pytest.approx(math.tanh(3.0), abs=1e-12)

    # 3) zero_bond_signals=True returns length 26, identical prefix [:22], exact zeros [22:].
    w.zero_bond_signals = True
    inp_zero = w.inputs_for(c0.id)
    w.zero_bond_signals = False
    inp_live = w.inputs_for(c0.id)
    assert inp_zero.shape == (26,)
    np.testing.assert_array_equal(inp_zero[:22], inp_live[:22])
    np.testing.assert_array_equal(inp_zero[22:], [0.0, 0.0, 0.0, 0.0])
    assert inp_live[22] == pytest.approx(math.tanh(3.0), abs=1e-12)

    # 4) Strict intra-agent boundary: two adjacent bonded 2-cell agents never leak signals.
    g_a0 = _make_26_input_genome(
        state_biases=(0.0, 0.0, 2.0, 0.0),
        bud_gate=1.0,
        bud_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 30, -1.0),),
    )
    g_a1 = _make_26_input_genome(
        state_biases=(0.0, 0.0, -2.0, 0.0),
        bud_gate=1.0,
        bud_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 30, -1.0),),
    )
    w_pair = SharedLifecycleWorld(
        g_a0,
        second_genome=g_a1,
        founder_positions=((-0.6, 0.0), (0.6, 0.0)),
        seed=0,
        initial_energy=20.0,
        energy_max=20.0,
        resource_config=res_cfg,
        environment_sensing=True,
        bond_signaling=True,
    )
    w_pair.step()  # Each agent buds 1 bonded partner -> 4 cells total, 2 distinct agents
    w_pair.step()  # All cells have committed their own agent's state[2] (+2 vs -2)
    assert len(w_pair.agents) == 2 and len(w_pair.cells) == 4
    a0_id, a1_id = sorted(w_pair.agents)
    for cell in w_pair.agents[a0_id].cells:
        inp = w_pair.inputs_for(cell.id)
        assert inp[14] == 1.0 and inp[15] == 0.0
        assert inp[22] == pytest.approx(math.tanh(2.0), abs=1e-12)
        np.testing.assert_array_equal(inp[23:26], [0.0, 0.0, 0.0])
    for cell in w_pair.agents[a1_id].cells:
        inp = w_pair.inputs_for(cell.id)
        assert inp[14] == 1.0 and inp[15] == 0.0
        assert inp[22] == pytest.approx(math.tanh(-2.0), abs=1e-12)
        np.testing.assert_array_equal(inp[23:26], [0.0, 0.0, 0.0])


def test_bond_signaling_26_input_mutation_inheritance_and_replay():
    from simulation.shared_lifecycle import _expected_input_size

    g26 = _make_26_input_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 30, -1.0),),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=0.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )
    mut_cfg = MutationConfig(0.3, 0.3, 0.05, 0.15, 0.15)
    struct_cfg = StructuralMutationConfig(0.3, 0.3, 6, 20, 1.0)
    expected = _expected_input_size(True, True)
    assert expected == 26

    for zero_flag in (False, True):
        def run_one():
            w = SharedLifecycleWorld(
                g26.copy(),
                seed=19,
                initial_energy=6.0,
                energy_max=8.0,
                max_cells=32,
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=DeathConfig(kill_at_zero_energy=True, max_age=20),
                separation_config=SeparationConfig(distance=1.5, speed=0.8),
                mutation_config=mut_cfg,
                structural_mutation_config=struct_cfg,
                environment_sensing=True,
                bond_signaling=True,
                zero_bond_signals=zero_flag,
            )
            for _ in range(8):
                w.step()
            return w

        wa, wb = run_one(), run_one()
        assert wa.snapshot() == wb.snapshot()
        assert wa.events == wb.events
        assert wa.balance_history == wb.balance_history
        assert wa.snapshot()["bond_signaling"] is True
        assert wa.snapshot()["zero_bond_signals"] is zero_flag
        assert len(wa.agent_lineage) >= 2
        assert all(a.genome.input_size == expected for a in wa.agents.values())
        assert_balance_conservation(wa)


def test_soil_fertility_config_validation():
    from simulation.shared_lifecycle import SoilFertilityConfig

    with pytest.raises(ValueError, match="min_fertility"):
        SoilFertilityConfig(min_fertility=-0.1)
    with pytest.raises(ValueError, match="max_fertility"):
        SoilFertilityConfig(max_fertility=0.0)
    with pytest.raises(ValueError, match="min_fertility"):
        SoilFertilityConfig(min_fertility=1.5, max_fertility=1.0)
    with pytest.raises(ValueError, match="initial_fertility"):
        SoilFertilityConfig(min_fertility=0.2, max_fertility=1.5, initial_fertility=0.1)
    with pytest.raises(ValueError, match="initial_fertility"):
        SoilFertilityConfig(min_fertility=0.2, max_fertility=1.5, initial_fertility=1.6)
    with pytest.raises(ValueError, match="baseline_fertility"):
        SoilFertilityConfig(min_fertility=0.2, max_fertility=1.5, baseline_fertility=0.1)
    with pytest.raises(ValueError, match="baseline_fertility"):
        SoilFertilityConfig(min_fertility=0.2, max_fertility=1.5, baseline_fertility=1.6)
    with pytest.raises(ValueError, match="corpse_fertility_gain"):
        SoilFertilityConfig(corpse_fertility_gain=-0.1)
    with pytest.raises(ValueError, match="harvest_depletion_rate"):
        SoilFertilityConfig(harvest_depletion_rate=float("nan"))
    with pytest.raises(ValueError, match="relaxation_rate"):
        SoilFertilityConfig(relaxation_rate=1.1)
    with pytest.raises(ValueError, match="relaxation_rate"):
        SoilFertilityConfig(relaxation_rate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="soil_fertility"):
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            soil_fertility="bad",  # type: ignore[arg-type]
        )


def test_resource_grid_soil_fertility_harvest_enrich_regen_relax_and_invariance():
    from simulation.shared_lifecycle import SoilFertilityConfig

    class _StubCell:
        def __init__(self, cid: str, pos: tuple[float, float], energy: float, emax: float) -> None:
            self.id = cid
            self.position = np.array(pos, dtype=float)
            self.energy = energy
            self.energy_max = emax

    # 1) Disabled path (soil_fertility=None)
    g_off = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.4, max_intake_per_cell=1.0, initial_fill=0.5,
        )
    )
    assert g_off.fertility is None
    assert g_off.fertility_stats() == (1.0, 1.0, 1.0)
    assert g_off.snapshot()["soil_fertility_config"] is None
    assert g_off.snapshot()["fertility"] is None
    assert g_off.enrich_soil_batch([("c0", (0.0, 0.0))]) == 0.0

    # 2) Order-invariant harvest depletion clamped to min_fertility
    sf = SoilFertilityConfig(
        initial_fertility=0.5,
        baseline_fertility=0.5,
        min_fertility=0.1,
        max_fertility=2.0,
        corpse_fertility_gain=0.4,
        harvest_depletion_rate=0.25,
        relaxation_rate=0.10,
    )
    rcfg = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.0, initial_fill=1.0,
        soil_fertility=sf,
    )
    ga, gb = ResourceGrid(rcfg), ResourceGrid(rcfg)
    c1a, c2a = _StubCell("c1", (0.0, 0.0), 0.2, 2.0), _StubCell("c2", (0.0, 0.0), 0.5, 2.0)
    c1b, c2b = _StubCell("c1", (0.0, 0.0), 0.2, 2.0), _StubCell("c2", (0.0, 0.0), 0.5, 2.0)
    taken_a, _ = ga.harvest([c1a, c2a])
    taken_b, _ = gb.harvest([c2b, c1b])
    assert taken_a == pytest.approx(taken_b, abs=1e-14)
    assert taken_a == pytest.approx(2.0, abs=1e-12)
    assert ga.fertility is not None and gb.fertility is not None
    np.testing.assert_array_equal(ga.fertility, gb.fertility)
    # 0.5 - 0.25 * 2.0 = 0.0 -> clamped to min_fertility=0.1
    assert ga.fertility[1, 1] == pytest.approx(0.1, abs=1e-14)

    # 3) Order-invariant enrich_soil_batch (4 deaths shuffled), duplicate ID rejection, off-grid ignored
    ge1, ge2 = ResourceGrid(rcfg), ResourceGrid(rcfg)
    deaths = [("d0", (0.0, 0.0)), ("d1", (0.0, 0.0)), ("d2", (0.0, 0.0)), ("d3", (0.0, 0.0)), ("off", (50.0, 50.0))]
    added1 = ge1.enrich_soil_batch(deaths)
    added2 = ge2.enrich_soil_batch(list(reversed(deaths)))
    assert ge1.fertility is not None and ge2.fertility is not None
    np.testing.assert_array_equal(ge1.fertility, ge2.fertility)
    # 0.5 + 4 * 0.4 = 2.1 -> clamped to max_fertility=2.0 -> actual gain = 1.5
    assert added1 == pytest.approx(1.5, abs=1e-14)
    assert added2 == pytest.approx(1.5, abs=1e-14)
    assert ge1.fertility[1, 1] == pytest.approx(2.0, abs=1e-14)
    with pytest.raises(ValueError, match="duplicate cell_id"):
        ge1.enrich_soil_batch([("d0", (0.0, 0.0)), ("d0", (0.0, 0.0))])

    # 4) Analytical regenerate (multiply BEFORE clamp, return exact added, THEN relax) + regen_maps immutability
    p0 = tuple(tuple(0.5 for _ in range(3)) for _ in range(3))
    p1 = tuple(tuple(1.0 for _ in range(3)) for _ in range(3))
    rcfg_mp = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.0, initial_fill=0.0,
        regen_maps=(p0, p1), regen_switch_interval=1,
        soil_fertility=sf,
    )
    gmp = ResourceGrid(rcfg_mp)
    assert gmp.fertility is not None
    gmp.fertility[1, 1] = 2.0
    p0_before = gmp._regen_arrays[0].copy()
    p1_before = gmp._regen_arrays[1].copy()
    regen_t0 = gmp.regenerate(control_interval=0)  # phase 0: base=0.5
    # Center gets 0.5 * 2.0 = 1.0; other 8 tiles get 0.5 * 0.5 = 0.25 -> total = 1.0 + 2.0 = 3.0
    assert regen_t0 == pytest.approx(3.0, abs=1e-12)
    assert gmp.amounts[1, 1] == pytest.approx(1.0, abs=1e-12)
    # After regeneration, center relaxes: 2.0 + 0.10 * (0.5 - 2.0) = 1.85
    assert gmp.fertility[1, 1] == pytest.approx(1.85, abs=1e-12)
    # Cached regen_maps must never be mutated
    np.testing.assert_array_equal(gmp._regen_arrays[0], p0_before)
    np.testing.assert_array_equal(gmp._regen_arrays[1], p1_before)
    f_mean, f_min, f_max = gmp.fertility_stats()
    assert f_min == pytest.approx(0.5, abs=1e-12)
    assert f_max == pytest.approx(1.85, abs=1e-12)
    assert f_mean == pytest.approx((8 * 0.5 + 1.85) / 9.0, abs=1e-12)

    # 5) validate() rejects out-of-bounds and NaN fertility
    gmp.validate()
    gmp.fertility[0, 0] = 5.0
    with pytest.raises(ValueError, match="fertility"):
        gmp.validate()
    gmp.fertility[0, 0] = float("nan")
    with pytest.raises(ValueError, match="fertility"):
        gmp.validate()


def test_shared_lifecycle_soil_fertility_starvation_max_age_conservation_and_replay():
    from simulation.shared_lifecycle import SoilFertilityConfig

    sf = SoilFertilityConfig(
        initial_fertility=0.4,
        baseline_fertility=0.4,
        min_fertility=0.1,
        max_fertility=2.0,
        corpse_fertility_gain=0.5,
        harvest_depletion_rate=0.05,
        relaxation_rate=0.02,
    )
    # 1) Starvation death enriches soil even when corpse_return_fraction == 0.0!
    g_quiet = make_lifecycle_genome()
    res_starve = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
        soil_fertility=sf,
    )
    w_starve = SharedLifecycleWorld(
        g_quiet.copy(),
        seed=0,
        initial_energy=0.5,
        energy_max=2.0,
        resource_config=res_starve,
        cost_config=EnergyCostConfig(maintenance_cost=1.0),
        death_config=DeathConfig(kill_at_zero_energy=True, corpse_return_fraction=0.0),
    )
    w_starve.step()
    assert w_starve.extinct is True
    assert w_starve.resource_grid is not None and w_starve.resource_grid.fertility is not None
    # Before relaxation: 0.4 + 0.5 = 0.9; after relaxation: 0.9 + 0.02*(0.4 - 0.9) = 0.89
    assert w_starve.resource_grid.fertility[2, 2] == pytest.approx(0.89, abs=1e-12)
    assert_balance_conservation(w_starve)

    # 2) Multi-step reproduction + max_age death + harvest depletion + conservation + deterministic replay.
    g_rep = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(14, 22, -1.0),),
    )
    res_eco = ResourceGridConfig(
        width=7, height=7, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=1.0,
        diffusion_rate=0.10, soil_fertility=sf,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )

    def run_det():
        w = SharedLifecycleWorld(
            g_rep.copy(),
            seed=11,
            initial_energy=6.0,
            energy_max=6.0,
            max_cells=32,
            resource_config=res_eco,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=4, corpse_return_fraction=0.8),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            bond_energy_transfer_rate=0.2,
        )
        for step_idx in range(12):
            w.step()
            if step_idx == 2:
                # Before max_age=4 deaths occur, harvested tiles must drop below 0.4.
                assert w.resource_grid is not None
                assert w.resource_grid.fertility_stats()[1] < 0.4
        return w

    wa, wb = run_det(), run_det()
    assert wa.snapshot() == wb.snapshot()
    assert wa.events == wb.events
    assert wa.balance_history == wb.balance_history
    assert wa.resource_grid is not None
    f_mean, f_min, f_max = wa.resource_grid.fertility_stats()
    assert f_max > 0.4  # corpses enriched occupied tiles
    assert_balance_conservation(wa)


def test_byproduct_config_and_metabolism_validation():
    from simulation.shared_lifecycle import ByproductConfig

    with pytest.raises(ValueError, match="capacity"):
        ByproductConfig(capacity=-0.1)
    with pytest.raises(ValueError, match="initial_fill"):
        ByproductConfig(initial_fill=1.1)
    with pytest.raises(ValueError, match="excretion_fraction"):
        ByproductConfig(excretion_fraction=1.01)
    with pytest.raises(ValueError, match="diffusion_rate"):
        ByproductConfig(diffusion_rate=0.26)
    with pytest.raises(ValueError, match="decay_rate"):
        ByproductConfig(decay_rate=1.1)
    with pytest.raises(ValueError, match="excretion_fraction"):
        ByproductConfig(excretion_fraction=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="byproduct"):
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
            byproduct="bad",  # type: ignore[arg-type]
        )

    g = make_lifecycle_genome(reproduce_gate=1.0)
    with pytest.raises(ValueError, match="metabolism_type"):
        LifecycleAgent(g.copy(), metabolism_type=2)
    with pytest.raises(ValueError, match="metabolism_type"):
        LifecycleAgent(g.copy(), metabolism_type=True)  # type: ignore[arg-type]

    res_no_b = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5,
    )
    with pytest.raises(ValueError, match="byproduct"):
        SharedLifecycleWorld(g.copy(), resource_config=res_no_b, initial_metabolism_type=1)
    with pytest.raises(ValueError, match="byproduct"):
        SharedLifecycleWorld(g.copy(), resource_config=res_no_b, metabolism_mutation_prob=0.1)
    with pytest.raises(ValueError, match="second_metabolism_type"):
        SharedLifecycleWorld(
            g.copy(),
            resource_config=ResourceGridConfig(
                width=5, height=5, cell_size=1.0, capacity=2.0,
                regen_per_interval=0.5, max_intake_per_cell=1.5,
                byproduct=ByproductConfig(excretion_fraction=0.5),
            ),
            second_metabolism_type=1,
        )


def test_resource_grid_byproduct_harvest_deposit_diffuse_decay_sense_and_order_invariance():
    from simulation.shared_lifecycle import ByproductConfig, SoilFertilityConfig

    class _StubCell:
        def __init__(self, cid: str, pos: tuple[float, float], energy: float, emax: float, mtype: int) -> None:
            self.id = cid
            self.position = np.array(pos, dtype=float)
            self.energy = energy
            self.energy_max = emax
            self.metabolism_type = mtype

    # 1) Disabled path (byproduct=None)
    g_off = ResourceGrid(
        ResourceGridConfig(
            width=3, height=3, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.0,
        )
    )
    assert g_off.byproduct_amounts is None
    assert g_off.total_byproduct == 0.0
    assert g_off.snapshot()["byproduct_config"] is None
    assert g_off.snapshot()["byproduct_amounts"] is None

    # 2) Disjoint Pool A / Pool B harvest, fertility depletion strictly on A, order-invariance, energy_max cap
    bp = ByproductConfig(
        capacity=4.0, initial_fill=0.5, excretion_fraction=0.8,
        diffusion_rate=0.10, decay_rate=0.10,
    )
    sf = SoilFertilityConfig(
        initial_fertility=0.5, baseline_fertility=0.5, min_fertility=0.1,
        max_fertility=2.0, harvest_depletion_rate=0.2,
    )
    rcfg = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=1.0,
        soil_fertility=sf, byproduct=bp,
    )
    ga, gb = ResourceGrid(rcfg), ResourceGrid(rcfg)
    # Center tile has A=2.0, B=2.0. Type 0 takes A; Type 1 takes B.
    ca0 = _StubCell("a0", (0.0, 0.0), 1.0, 2.0, 0)
    ca1 = _StubCell("a1", (0.0, 0.0), 0.5, 2.0, 1)
    cb0 = _StubCell("a0", (0.0, 0.0), 1.0, 2.0, 0)
    cb1 = _StubCell("a1", (0.0, 0.0), 0.5, 2.0, 1)
    ta, pa = ga.harvest([ca0, ca1])
    tb, pb = gb.harvest([cb1, cb0])
    assert ta == pytest.approx(tb, abs=1e-14)
    assert pa == pb
    assert ga.last_intake_a == pytest.approx(1.0, abs=1e-14)
    assert ga.last_intake_b == pytest.approx(1.5, abs=1e-14)
    assert ca0.energy <= ca0.energy_max and ca1.energy <= ca1.energy_max
    assert ga.amounts[1, 1] == pytest.approx(1.0, abs=1e-14)
    assert ga.byproduct_amounts is not None and gb.byproduct_amounts is not None
    assert ga.byproduct_amounts[1, 1] == pytest.approx(0.5, abs=1e-14)
    np.testing.assert_array_equal(ga.amounts, gb.amounts)
    np.testing.assert_array_equal(ga.byproduct_amounts, gb.byproduct_amounts)
    # Fertility depletion applied strictly to A intake (1.0), NOT B intake (1.5): 0.5 - 0.2 * 1.0 = 0.3
    assert ga.fertility is not None
    assert ga.fertility[1, 1] == pytest.approx(0.3, abs=1e-14)

    # 3) deposit_byproduct_batch order-invariance & duplicate ID rejection
    gd1, gd2 = ResourceGrid(rcfg), ResourceGrid(rcfg)
    gd1.byproduct_amounts[...] = 3.5  # room = 0.5 on center tile (capacity=4.0)
    gd2.byproduct_amounts[...] = 3.5
    deps = [("c0", (0.0, 0.0), 0.4), ("c1", (0.0, 0.0), 0.6), ("off", (50.0, 50.0), 1.0)]
    d1, m1 = gd1.deposit_byproduct_batch(deps)
    d2, m2 = gd2.deposit_byproduct_batch(list(reversed(deps)))
    assert d1 == pytest.approx(0.5, abs=1e-12) and d1 == pytest.approx(d2, abs=1e-14)
    assert m1["c0"] == pytest.approx(0.2, abs=1e-12) and m1["c1"] == pytest.approx(0.3, abs=1e-12)
    assert m1["off"] == 0.0 and m1 == m2
    with pytest.raises(ValueError, match="duplicate cell_id"):
        gd1.deposit_byproduct_batch([("c0", (0.0, 0.0), 0.1), ("c0", (0.0, 0.0), 0.1)])

    # 4) diffuse_byproduct mass conservation & decay_byproduct exact loss
    gd1.byproduct_amounts[...] = 0.0
    gd1.byproduct_amounts[1, 1] = 2.0
    moved_b = gd1.diffuse_byproduct()
    assert moved_b == pytest.approx(0.8, abs=1e-12)
    assert gd1.total_byproduct == pytest.approx(2.0, abs=1e-12)
    decayed_b = gd1.decay_byproduct()
    assert decayed_b == pytest.approx(0.2, abs=1e-12)
    assert gd1.total_byproduct == pytest.approx(1.8, abs=1e-12)

    # 5) sense_local switches between A (cap=2.0) and B (cap=4.0) cleanly
    gs = ResourceGrid(rcfg)
    gs.amounts[...] = 0.0
    gs.amounts[1, 2] = 2.0  # right of center -> norm A = 1.0, grad_x(A) = +0.5
    gs.byproduct_amounts[...] = 0.0
    gs.byproduct_amounts[1, 0] = 4.0  # left of center -> norm B = 1.0, grad_x(B) = -0.5
    loc_a, gx_a, gy_a = gs.sense_local((0.0, 0.0), metabolism_type=0)
    loc_b, gx_b, gy_b = gs.sense_local((0.0, 0.0), metabolism_type=1)
    assert (loc_a, gx_a, gy_a) == pytest.approx((0.0, 0.5, 0.0))
    assert (loc_b, gx_b, gy_b) == pytest.approx((0.0, -0.5, 0.0))

    # 6) validate() catches out-of-bounds and NaN byproduct_amounts
    gs.validate()
    gs.byproduct_amounts[0, 0] = 9.0
    with pytest.raises(ValueError, match="byproduct"):
        gs.validate()
    gs.byproduct_amounts[0, 0] = float("nan")
    with pytest.raises(ValueError, match="byproduct"):
        gs.validate()


def test_shared_lifecycle_crossfeeding_conservation_short_energy_no_perpetual_motion_and_rng_decoupling():
    from simulation.shared_lifecycle import ByproductConfig

    # 1) Energy-short Type 0 cell excretes strictly fraction * actual_paid (< fraction * due).
    bp_short = ByproductConfig(capacity=2.0, initial_fill=0.0, excretion_fraction=0.8)
    res_short = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
        byproduct=bp_short,
    )
    w_short = SharedLifecycleWorld(
        make_lifecycle_genome(),
        seed=0,
        initial_energy=0.1,
        energy_max=2.0,
        resource_config=res_short,
        cost_config=EnergyCostConfig(maintenance_cost=0.5),
        death_config=DeathConfig(kill_at_zero_energy=True, corpse_return_fraction=0.0),
    )
    w_short.step()
    bal = w_short.balance_history[-1]
    assert bal["maintenance_due"] == pytest.approx(0.5)
    assert bal["maintenance_paid"] == pytest.approx(0.1)
    assert bal["byproduct_excreted"] == pytest.approx(0.08, abs=1e-12)
    assert bal["byproduct_excreted"] < 0.8 * bal["maintenance_due"]

    # 2) Zero-regeneration thermodynamic non-increasing test (Type 0 + Type 1 active; no perpetual motion!).
    g_rep = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    bp_zero = ByproductConfig(
        capacity=2.0, initial_fill=0.25, excretion_fraction=0.8,
        diffusion_rate=0.10, decay_rate=0.0,
    )
    res_zero = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=1.5, initial_fill=0.5,
        diffusion_rate=0.10, byproduct=bp_zero,
    )
    w_thermo = SharedLifecycleWorld(
        g_rep.copy(),
        second_genome=g_rep.copy(),
        founder_positions=((-0.6, 0.0), (0.6, 0.0)),
        initial_metabolism_type=0,
        second_metabolism_type=1,
        seed=0,
        initial_energy=6.0,
        energy_max=6.0,
        max_cells=32,
        resource_config=res_zero,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=10, corpse_return_fraction=0.8),
        separation_config=SeparationConfig(1.5, 0.8),
    )
    assert w_thermo.resource_grid is not None
    u_prev = (
        w_thermo.resource_grid.total_resource
        + w_thermo.resource_grid.total_byproduct
        + sum(float(c.energy) for c in w_thermo.cells)
    )
    for _ in range(15):
        w_thermo.step()
        entry = w_thermo.balance_history[-1]
        # Exact Pool B conservation
        assert abs(
            (entry["byproduct_after"] - entry["byproduct_before"])
            - (entry["byproduct_excreted"] - entry["intake_b"] - entry["byproduct_decayed"])
        ) <= 1e-12
        # Exact Pool A conservation
        assert abs(
            (entry["resource_after"] - entry["resource_before"])
            - (entry["regenerated"] - entry["intake_a"] + entry["corpse_energy_returned"])
        ) <= 1e-12
        assert entry["intake"] == pytest.approx(entry["intake_a"] + entry["intake_b"], abs=1e-12)
        u_now = (
            entry["resource_after"]
            + entry["byproduct_after"]
            + entry["cell_energy_after"]
        )
        assert u_now <= u_prev + 1e-12
        u_prev = u_now
    assert w_thermo.cumulative_balance["intake_a"] > 0.0
    assert w_thermo.cumulative_balance["intake_b"] > 0.0

    # 3) Type 1 alone never excretes into B (even when paying maintenance!).
    w_t1 = SharedLifecycleWorld(
        make_lifecycle_genome(),
        initial_metabolism_type=1,
        seed=0,
        initial_energy=4.0,
        energy_max=6.0,
        resource_config=ResourceGridConfig(
            width=5, height=5, cell_size=1.0, capacity=2.0,
            regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=1.0,
            byproduct=ByproductConfig(capacity=2.0, initial_fill=0.0, excretion_fraction=0.8),
        ),
        cost_config=EnergyCostConfig(maintenance_cost=0.4),
        death_config=DeathConfig(kill_at_zero_energy=True),
    )
    w_t1.step()
    assert w_t1.balance_history[-1]["intake_a"] == 0.0
    assert w_t1.balance_history[-1]["intake_b"] == 0.0
    assert w_t1.balance_history[-1]["byproduct_excreted"] == 0.0

    # 4) Decoupled metabolism_mutation_prob RNG replays identically and flips 0 <-> 1.
    res_mut = ResourceGridConfig(
        width=7, height=7, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.6, max_intake_per_cell=1.5, initial_fill=1.0,
        diffusion_rate=0.10,
        byproduct=ByproductConfig(capacity=2.0, initial_fill=0.5, excretion_fraction=0.8, diffusion_rate=0.10),
    )

    def run_mut():
        w = SharedLifecycleWorld(
            g_rep.copy(),
            seed=7,
            initial_energy=6.0,
            energy_max=6.0,
            max_cells=32,
            resource_config=res_mut,
            cost_config=EnergyCostConfig(
                maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
            ),
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=20),
            separation_config=SeparationConfig(1.5, 0.8),
            metabolism_mutation_prob=0.5,
        )
        for _ in range(10):
            w.step()
        return w

    wa, wb = run_mut(), run_mut()
    assert wa.snapshot() == wb.snapshot()
    assert wa.snapshot()["metabolism_mutation_prob"] == 0.5
    assert wa.events == wb.events
    assert wa.balance_history == wb.balance_history
    assert any(e["metabolism_type"] == 1 for e in wa.agent_lineage)

    # 5) Decoupled 'META' RNG must not perturb CPPN 'MUTA' draws when MutationConfig is active.
    from simulation.cppn import MutationConfig

    mc = MutationConfig(0.5, 0.5, 0.1, 0.2, 0.2)

    def first_birth(meta_prob: float) -> dict:
        w = SharedLifecycleWorld(
            g_rep.copy(),
            seed=11,
            initial_energy=6.0,
            energy_max=6.0,
            max_cells=16,
            resource_config=res_mut,
            cost_config=EnergyCostConfig(
                maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
            ),
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=20),
            separation_config=SeparationConfig(1.5, 0.8),
            mutation_config=mc,
            metabolism_mutation_prob=meta_prob,
        )
        for _ in range(5):
            w.step()
            births = [
                e for e in w.events if e["event"] == "agent_birth" and e["status"] == "born"
            ]
            if births:
                return births[0]
        raise AssertionError("expected at least one agent_birth")

    b_zero = first_birth(0.0)
    b_one = first_birth(1.0)
    assert b_zero["mutations"] == b_one["mutations"]
    assert b_zero["genome_hash"] == b_one["genome_hash"]
    assert b_zero["child_metabolism_type"] == 0
    assert b_one["child_metabolism_type"] == 1
    assert b_one["metabolism_mutated"] is True

    # 6) ResourceGrid.sense_local rejects metabolism_type=1 when byproduct is None.
    grid_no_bp = ResourceGrid(
        ResourceGridConfig(3, 3, 1.0, 2.0, 0.5, 1.0, 1.0, byproduct=None)
    )
    with pytest.raises(ValueError, match="byproduct"):
        grid_no_bp.sense_local((0.0, 0.0), metabolism_type=1)


def test_max_control_intervals_validation_default_opt_in_and_snapshot_parity():
    # Invalid max_control_intervals values must be rejected explicitly.
    for bad in (0, -1, True, False, 1.5, "1000"):
        with pytest.raises(ValueError, match="max_control_intervals"):
            SharedLifecycleWorld(
                make_lifecycle_genome(),
                max_control_intervals=bad,  # type: ignore[arg-type]
            )

    # Live worlds with default (1000) vs opt-in (2500) produce identical snapshots
    # at any common t <= 1000 and omit max_control_intervals from snapshot().
    g_live = make_lifecycle_genome(bud_gate=1.0, bud_direction=(1.0, 0.0))
    res_live = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5, initial_fill=1.0,
    )
    w_def_live = SharedLifecycleWorld(
        g_live.copy(),
        seed=3,
        initial_energy=4.0,
        energy_max=6.0,
        resource_config=res_live,
        cost_config=EnergyCostConfig(maintenance_cost=0.2, bud_cost=1.0),
    )
    w_ext_live = SharedLifecycleWorld(
        g_live.copy(),
        seed=3,
        initial_energy=4.0,
        energy_max=6.0,
        resource_config=res_live,
        cost_config=EnergyCostConfig(maintenance_cost=0.2, bud_cost=1.0),
        max_control_intervals=2500,
    )
    assert w_def_live.max_control_intervals == 1000
    assert w_ext_live.max_control_intervals == 2500
    for _ in range(5):
        w_def_live.step()
        w_ext_live.step()
    snap_def_live = w_def_live.snapshot()
    snap_ext_live = w_ext_live.snapshot()
    assert "max_control_intervals" not in snap_def_live
    assert "max_control_intervals" not in snap_ext_live
    assert snap_def_live == snap_ext_live

    # Fast-extinct worlds verify the exact 1000 boundary, parity at t=1000,
    # and opt-in extension past 1000 up to 1005.
    res_empty = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=0.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
    )
    w_1000 = SharedLifecycleWorld(
        make_lifecycle_genome(),
        seed=0,
        initial_energy=0.1,
        energy_max=1.0,
        resource_config=res_empty,
        cost_config=EnergyCostConfig(maintenance_cost=0.5),
        death_config=DeathConfig(kill_at_zero_energy=True),
    )
    w_1005 = SharedLifecycleWorld(
        make_lifecycle_genome(),
        seed=0,
        initial_energy=0.1,
        energy_max=1.0,
        resource_config=res_empty,
        cost_config=EnergyCostConfig(maintenance_cost=0.5),
        death_config=DeathConfig(kill_at_zero_energy=True),
        max_control_intervals=1005,
    )
    for _ in range(1000):
        w_1000.step()
        w_1005.step()
    assert w_1000.time == 1000
    assert w_1005.time == 1000
    assert w_1000.snapshot() == w_1005.snapshot()
    with pytest.raises(
        RuntimeError,
        match=r"^the 1000-control-interval observation limit was reached$",
    ):
        w_1000.step()

    for _ in range(5):
        w_1005.step()
    assert w_1005.time == 1005
    with pytest.raises(
        RuntimeError,
        match=r"^the 1005-control-interval observation limit was reached$",
    ):
        w_1005.step()


def test_run_single_ecology_long_run_passthrough_validation_and_replay_timing(tmp_path):
    import json

    from experiments.shared_lifecycle.ecology import run_single_ecology

    res_empty = ResourceGridConfig(
        width=3, height=3, cell_size=1.0, capacity=0.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
    )
    common = dict(
        condition="long_run_test",
        seed=0,
        genome=make_lifecycle_genome(),
        founder_kind="test",
        resource_config=res_empty,
        cost_config=EnergyCostConfig(maintenance_cost=0.5),
        death_config=DeathConfig(kill_at_zero_energy=True),
        separation_config=SeparationConfig(1.5, 0.8),
        mutation_config=None,
        initial_energy=0.1,
        energy_max=1.0,
        max_cells=8,
        timeout_seconds=60.0,
    )

    # control_steps > default max_control_intervals (1000) raises ValueError cleanly.
    bad_dir = tmp_path / "exceeds_default"
    with pytest.raises(ValueError, match="max_control_intervals"):
        run_single_ecology(
            **common,
            control_steps=1001,
            out_dir=bad_dir,
            verify_replay=False,
        )
    assert not bad_dir.exists()

    # Invalid types/bounds for control_steps, max_control_intervals, compact_events.
    for bad_int in (0, -5, True, 1.5):
        with pytest.raises(ValueError, match="control_steps"):
            run_single_ecology(
                **common,
                control_steps=bad_int,  # type: ignore[arg-type]
                out_dir=tmp_path / f"bad_steps_{bad_int}",
            )
        with pytest.raises(ValueError, match="max_control_intervals"):
            run_single_ecology(
                **common,
                control_steps=1,
                max_control_intervals=bad_int,  # type: ignore[arg-type]
                out_dir=tmp_path / f"bad_max_{bad_int}",
            )
    with pytest.raises(ValueError, match="compact_events"):
        run_single_ecology(
            **common,
            control_steps=1,
            compact_events="yes",  # type: ignore[arg-type]
            out_dir=tmp_path / "bad_compact",
        )

    # Opt-in 1001-interval run passes both main rollout and independent replay.
    long_dir = tmp_path / "run_1001"
    rec_long = run_single_ecology(
        **common,
        control_steps=1001,
        max_control_intervals=1001,
        out_dir=long_dir,
        verify_replay=True,
    )
    assert rec_long["status"] == "completed"
    assert rec_long["completed_intervals"] == 1001
    assert rec_long["replay_exact_match"] is True
    assert isinstance(rec_long["replay_elapsed_seconds"], float)
    assert rec_long["replay_elapsed_seconds"] >= 0.0
    meta_long = json.loads((long_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta_long["max_control_intervals"] == 1001
    assert "compact_events" not in meta_long
    assert (long_dir / "events.json").is_file()
    assert not (long_dir / "events_lifecycle.json").exists()
    assert not (long_dir / "events_summary.json").exists()

    # Default run keeps metadata keys unchanged, omits compact artifacts, and sets
    # replay_elapsed_seconds=None when verify_replay=False.
    def_dir = tmp_path / "run_default"
    rec_def = run_single_ecology(
        **common,
        control_steps=5,
        out_dir=def_dir,
        verify_replay=False,
    )
    assert rec_def["replay_exact_match"] is None
    assert rec_def["replay_elapsed_seconds"] is None
    meta_def = json.loads((def_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "max_control_intervals" not in meta_def
    assert "compact_events" not in meta_def
    assert (def_dir / "events.json").is_file()
    assert not (def_dir / "events_lifecycle.json").exists()
    assert not (def_dir / "events_summary.json").exists()


def test_run_single_ecology_compact_events_parity_and_filtering(tmp_path):
    import json
    from collections import Counter

    from experiments.shared_lifecycle.ecology import run_single_ecology

    # Genome that constantly attempts both bud and reproduce so events include
    # reserved, rejected (energy_limit / birth_overlap / cell_limit), and born.
    g_active = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(1.0, 0.0),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=3.0,
        regen_per_interval=0.6, max_intake_per_cell=1.5, initial_fill=1.0,
    )
    kwargs = dict(
        condition="compact_parity",
        seed=4,
        genome=g_active,
        founder_kind="test_active",
        resource_config=res_cfg,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.3, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=3.0
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=25),
        separation_config=SeparationConfig(1.5, 0.8),
        mutation_config=MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1),
        initial_energy=5.0,
        energy_max=6.0,
        max_cells=6,
        control_steps=20,
        timeout_seconds=60.0,
        verify_replay=True,
        save_final_genomes=True,
    )

    full_dir = tmp_path / "full"
    compact_dir = tmp_path / "compact"
    rec_full = run_single_ecology(**kwargs, out_dir=full_dir, compact_events=False)
    rec_compact = run_single_ecology(**kwargs, out_dir=compact_dir, compact_events=True)

    assert rec_full["replay_exact_match"] is True
    assert rec_compact["replay_exact_match"] is True
    assert rec_compact["replay_elapsed_seconds"] is not None
    assert rec_compact["replay_elapsed_seconds"] >= 0.0

    # Verify full events actually exercised reserved, rejected, and born statuses.
    full_events = json.loads((full_dir / "events.json").read_text(encoding="utf-8"))
    statuses_present = {
        ev.get("status")
        for ev in full_events
        if ev.get("event") in ("bud", "agent_birth")
    }
    assert {"reserved", "rejected", "born"}.issubset(statuses_present)

    # Compact mode writes events_lifecycle.json and events_summary.json, NOT events.json.
    assert not (compact_dir / "events.json").exists()
    assert (compact_dir / "events_lifecycle.json").is_file()
    assert (compact_dir / "events_summary.json").is_file()

    expected_lifecycle = [
        ev
        for ev in full_events
        if not (
            ev.get("event") in ("bud", "agent_birth")
            and ev.get("status") in ("reserved", "rejected")
        )
    ]
    actual_lifecycle = json.loads(
        (compact_dir / "events_lifecycle.json").read_text(encoding="utf-8")
    )
    assert actual_lifecycle == expected_lifecycle

    ev_summary = json.loads(
        (compact_dir / "events_summary.json").read_text(encoding="utf-8")
    )
    assert ev_summary["compact_events"] is True
    assert ev_summary["events_file"] == "events_lifecycle.json"
    assert ev_summary["total_events"] == len(full_events)
    expected_counts = Counter(
        (
            str(ev.get("event", "")),
            None if ev.get("status") is None else str(ev.get("status")),
            None if ev.get("reason") is None else str(ev.get("reason")),
        )
        for ev in full_events
    )
    actual_counts = {
        (row["event"], row["status"], row["reason"]): row["count"]
        for row in ev_summary["counts"]
    }
    assert actual_counts == dict(expected_counts)
    assert sum(actual_counts.values()) == len(full_events)

    meta_full = json.loads((full_dir / "metadata.json").read_text(encoding="utf-8"))
    meta_compact = json.loads((compact_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "compact_events" not in meta_full
    assert meta_compact["compact_events"] is True
    assert "max_control_intervals" not in meta_compact

    # Summaries (modulo timing/path) and persisted artifacts match identically.
    volatile = {"elapsed_seconds", "replay_elapsed_seconds", "out_dir"}
    assert {k: v for k, v in rec_full.items() if k not in volatile} == {
        k: v for k, v in rec_compact.items() if k not in volatile
    }
    assert (full_dir / "metrics.csv").read_text(encoding="utf-8") == (
        compact_dir / "metrics.csv"
    ).read_text(encoding="utf-8")
    assert json.loads((full_dir / "lineage.json").read_text(encoding="utf-8")) == json.loads(
        (compact_dir / "lineage.json").read_text(encoding="utf-8")
    )
    assert json.loads(
        (full_dir / "final_snapshot.json").read_text(encoding="utf-8")
    ) == json.loads((compact_dir / "final_snapshot.json").read_text(encoding="utf-8"))
    assert json.loads(
        (full_dir / "final_genomes.json").read_text(encoding="utf-8")
    ) == json.loads((compact_dir / "final_genomes.json").read_text(encoding="utf-8"))


def _make_18_to_15_bending_genome(
    *,
    bud_gate: float = 0.0,
    bud_direction: tuple[float, float] = (1.0, 0.0),
    contraction: float = 0.0,
    reproduce_gate: float = 0.0,
    reproduce_direction: tuple[float, float] = (0.0, 1.0),
    logits: tuple[float, float, float] = (1.0, 0.0, 0.0),
    bend: float = 0.0,
) -> CPPNGenome:
    biases = [
        0.0,
        0.0,
        0.0,
        0.0,
        bud_gate,
        bud_direction[0],
        bud_direction[1],
        contraction,
        reproduce_gate,
        reproduce_direction[0],
        reproduce_direction[1],
        logits[0],
        logits[1],
        logits[2],
        bend,
    ]
    nodes = tuple(NodeGene(18 + i, "identity", b) for i, b in enumerate(biases))
    return CPPNGenome(18, 15, nodes, (), tuple(range(18, 33)))


def test_capability_cost_config_validation_and_preset_values():
    from simulation.bending_organism import (
        BENDING_HOMOGENEOUS_PRESET,
        BENDING_TISSUE_PRESETS,
    )
    from simulation.shared_lifecycle import CapabilityCostConfig

    cap = CapabilityCostConfig()
    assert cap.base_maintenance == pytest.approx(0.12)
    assert cap.reproduce_maintenance == pytest.approx(0.35)
    assert cap.bud_maintenance == pytest.approx(0.05)
    assert cap.actuation_maintenance_rate == pytest.approx(0.10)

    # Exact 4-preset x axial_only=(False, True) values.
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[0], can_reproduce=True, axial_only=False
    ) == pytest.approx(0.585, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[0], can_reproduce=True, axial_only=True
    ) == pytest.approx(0.535, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[1], can_reproduce=False, axial_only=False
    ) == pytest.approx(0.250, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[1], can_reproduce=False, axial_only=True
    ) == pytest.approx(0.155, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[2], can_reproduce=False, axial_only=False
    ) == pytest.approx(0.170, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_TISSUE_PRESETS[2], can_reproduce=False, axial_only=True
    ) == pytest.approx(0.170, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_HOMOGENEOUS_PRESET, can_reproduce=True, axial_only=False
    ) == pytest.approx(0.605, abs=1e-12)
    assert cap.maintenance_for(
        BENDING_HOMOGENEOUS_PRESET, can_reproduce=True, axial_only=True
    ) == pytest.approx(0.540, abs=1e-12)

    # Invalid constructor values.
    for field in (
        "base_maintenance",
        "reproduce_maintenance",
        "bud_maintenance",
        "actuation_maintenance_rate",
    ):
        for bad in (-0.01, float("nan"), float("inf"), True, False, "0.1"):
            with pytest.raises(ValueError, match=field):
                CapabilityCostConfig(**{field: bad})

    # Invalid maintenance_for inputs.
    with pytest.raises(ValueError, match="BendingTissuePreset"):
        cap.maintenance_for("not_a_preset", can_reproduce=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="can_reproduce"):
        cap.maintenance_for(
            BENDING_TISSUE_PRESETS[0], can_reproduce=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="axial_only"):
        cap.maintenance_for(
            BENDING_TISSUE_PRESETS[0],
            can_reproduce=True,
            axial_only=0,  # type: ignore[arg-type]
        )


def test_energy_cost_config_capability_cost_exclusions_and_world_guard():
    from simulation.shared_lifecycle import CapabilityCostConfig

    cap = CapabilityCostConfig()

    with pytest.raises(ValueError, match="capability_cost"):
        EnergyCostConfig(capability_cost="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="profile_maintenance_costs"):
        EnergyCostConfig(
            maintenance_cost=0.0,
            profile_maintenance_costs={0: 0.4},
            capability_cost=cap,
        )
    with pytest.raises(
        ValueError, match="maintenance_cost must be 0.0 when capability_cost is set"
    ):
        EnergyCostConfig(maintenance_cost=0.1, capability_cost=cap)

    cfg = EnergyCostConfig(maintenance_cost=0.0, capability_cost=cap)
    with pytest.raises(
        ValueError,
        match="use SharedLifecycleWorld.maintenance_cost_for_cell\\(\\) when capability_cost is set",
    ):
        cfg.maintenance_cost_for(0)

    g11 = make_lifecycle_genome()
    with pytest.raises(
        ValueError, match="cost_config.capability_cost requires tissue_bending=True"
    ):
        SharedLifecycleWorld(g11, tissue_bending=False, cost_config=cfg)


def test_capability_cost_per_cell_energy_drop_and_axial_homogeneous_modes():
    from simulation.shared_lifecycle import CapabilityCostConfig

    cap = CapabilityCostConfig()
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.0,
        capability_cost=cap,
        contraction_cost_rate=0.0,
        bend_cost_rate=0.0,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )

    def _run_mixed_agent(*, axial_only: bool) -> dict[int, float]:
        g_muscle = _make_18_to_15_bending_genome(
            bud_gate=1.0, bud_direction=(1.0, 0.0), logits=(0.0, 1.0, 0.0)
        )
        world = SharedLifecycleWorld(
            g_muscle,
            seed=3,
            initial_energy=20.0,
            energy_max=20.0,
            tissue_bending=True,
            axial_only=axial_only,
            resource_config=None,
            cost_config=cost_cfg,
            bond_energy_transfer_rate=0.0,
        )
        # Step 1: seed (P0) buds P1 (muscle).
        world.step()
        assert [c.profile for c in world.cells] == [0, 1]

        # Step 2: seed (P0) buds P2 (skeleton); P1 cannot bud.
        g_skel = _make_18_to_15_bending_genome(
            bud_gate=1.0, bud_direction=(-1.0, 0.0), logits=(0.0, 0.0, 1.0)
        )
        world.root_agent.genome = g_skel
        for cell in world.cells:
            cell.genome = g_skel
        world.step()
        assert [c.profile for c in world.cells] == [0, 1, 2]

        # Step 3: quiet genome -> measure exact per-cell maintenance drop.
        quiet = _make_18_to_15_bending_genome()
        world.root_agent.genome = quiet
        for cell in world.cells:
            cell.genome = quiet
        before = {cell.profile: float(cell.energy) for cell in world.cells}
        world.step()
        drops = {cell.profile: before[cell.profile] - float(cell.energy) for cell in world.cells}
        assert world.balance_history[-1]["maintenance_due"] == pytest.approx(
            sum(drops.values()), abs=1e-12
        )
        assert world.balance_history[-1]["maintenance_paid"] == pytest.approx(
            sum(drops.values()), abs=1e-12
        )
        assert_balance_conservation(world)
        return drops

    drops_3d = _run_mixed_agent(axial_only=False)
    assert drops_3d[0] == pytest.approx(0.585, abs=1e-12)
    assert drops_3d[1] == pytest.approx(0.250, abs=1e-12)
    assert drops_3d[2] == pytest.approx(0.170, abs=1e-12)

    drops_axial = _run_mixed_agent(axial_only=True)
    assert drops_axial[0] == pytest.approx(0.535, abs=1e-12)
    assert drops_axial[1] == pytest.approx(0.155, abs=1e-12)
    assert drops_axial[2] == pytest.approx(0.170, abs=1e-12)

    # Homogeneous tissue mode (axial_only=False -> 0.605; axial_only=True -> 0.540).
    for axial_flag, expected_drop in ((False, 0.605), (True, 0.540)):
        g_bud = _make_18_to_15_bending_genome(
            bud_gate=1.0, bud_direction=(1.0, 0.0), logits=(0.0, 1.0, 0.0)
        )
        world = SharedLifecycleWorld(
            g_bud,
            seed=5,
            initial_energy=20.0,
            energy_max=20.0,
            tissue_bending=True,
            homogeneous_tissue=True,
            axial_only=axial_flag,
            resource_config=None,
            cost_config=cost_cfg,
            bond_energy_transfer_rate=0.0,
        )
        world.step()
        assert [c.profile for c in world.cells] == [0, 0]
        quiet = _make_18_to_15_bending_genome()
        world.root_agent.genome = quiet
        for cell in world.cells:
            cell.genome = quiet
        before = [float(cell.energy) for cell in world.cells]
        world.step()
        for prev_e, cell in zip(before, world.cells):
            assert prev_e - float(cell.energy) == pytest.approx(expected_drop, abs=1e-12)
        assert_balance_conservation(world)


def test_capability_cost_reserve_spawn_boundary_uses_cell_maintenance():
    from simulation.shared_lifecycle import CapabilityCostConfig

    cap = CapabilityCostConfig()
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.0,
        capability_cost=cap,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    g_repro = _make_18_to_15_bending_genome(
        reproduce_gate=1.0, reproduce_direction=(0.0, 1.0)
    )

    # Just below threshold: 4.0 + 0.5 * 0.585 = 4.2925 -> after 0.585 maint, 3.7075 < 4.0.
    w_reject = SharedLifecycleWorld(
        g_repro.copy(),
        seed=0,
        initial_energy=4.0 + 0.5 * 0.585,
        energy_max=10.0,
        tissue_bending=True,
        resource_config=None,
        cost_config=cost_cfg,
        bond_energy_transfer_rate=0.0,
    )
    w_reject.step()
    rejected = events_by(w_reject, "agent_birth", "rejected")
    reserved = events_by(w_reject, "agent_birth", "reserved")
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "energy_limit"
    assert len(reserved) == 0
    assert len(w_reject.agents) == 1
    assert_balance_conservation(w_reject)

    # Just above threshold: 4.0 + 0.585 + 0.001 -> after 0.585 maint, 4.001 >= 4.0 -> born.
    w_allow = SharedLifecycleWorld(
        g_repro.copy(),
        seed=0,
        initial_energy=4.0 + 0.585 + 0.001,
        energy_max=10.0,
        tissue_bending=True,
        resource_config=None,
        cost_config=cost_cfg,
        bond_energy_transfer_rate=0.0,
    )
    w_allow.step()
    assert len(events_by(w_allow, "agent_birth", "reserved")) == 1
    assert len(events_by(w_allow, "agent_birth", "born")) == 1
    assert len(w_allow.agents) == 2
    assert_balance_conservation(w_allow)


def _make_25_input_genome(
    *,
    output_size: int = 15,
    state_biases=(1.0, 0.0, 0.0, 0.0),
    bud_gate=0.0,
    bud_direction=(1.0, 0.0),
    contraction=0.0,
    reproduce_gate=0.0,
    reproduce_direction=(0.0, 1.0),
    extra_biases=(0.0, 0.0, 0.0, 0.0),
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
    if output_size == 15:
        biases.extend(extra_biases)
    nodes = tuple(NodeGene(25 + i, "identity", b) for i, b in enumerate(biases))
    return CPPNGenome(
        25, output_size, nodes, tuple(connections), tuple(range(25, 25 + output_size))
    )


def test_resource_grid_sense_local_reflect_vs_zero_boundary_and_validation():
    from simulation.shared_lifecycle import ByproductConfig

    cfg = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.2,
        capacity=5.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.0,
        initial_fill=0.0,
        byproduct=ByproductConfig(
            capacity=3.0,
            initial_fill=0.5,
            excretion_fraction=0.5,
            diffusion_rate=0.15,
            decay_rate=0.10,
        ),
    )
    grid = ResourceGrid(cfg)
    assert grid.byproduct_amounts is not None
    grid.byproduct_amounts[...] = 1.5  # uniform 0.5 normalized everywhere

    # Right edge tile (iy=4, ix=8) at (4.8, 0.0).
    assert grid.tile_index((4.8, 0.0)) == (4, 8)
    assert grid.sense_local(
        (4.8, 0.0), metabolism_type=1, boundary="reflect"
    ) == pytest.approx((0.5, 0.0, 0.0))
    assert grid.sense_local(
        (4.8, 0.0), metabolism_type=1, boundary="zero"
    ) == pytest.approx((0.5, -0.25, 0.0))
    # Default boundary must remain "zero".
    assert grid.sense_local(
        (4.8, 0.0), metabolism_type=1
    ) == pytest.approx((0.5, -0.25, 0.0))

    # Corner tiles also yield (0.5, 0.0, 0.0) under reflective zero-flux boundary.
    for pos in ((4.8, 4.8), (-4.8, -4.8), (-4.8, 4.8), (4.8, -4.8)):
        assert grid.sense_local(
            pos, metabolism_type=1, boundary="reflect"
        ) == pytest.approx((0.5, 0.0, 0.0))

    # Off-grid and zero-capacity still return (0.0, 0.0, 0.0) under reflect.
    assert grid.sense_local((99.0, 99.0), metabolism_type=1, boundary="reflect") == (
        0.0,
        0.0,
        0.0,
    )
    zero_bp = ResourceGrid(
        ResourceGridConfig(
            width=3,
            height=3,
            cell_size=1.0,
            capacity=5.0,
            regen_per_interval=0.0,
            max_intake_per_cell=1.0,
            byproduct=ByproductConfig(capacity=0.0, initial_fill=0.0),
        )
    )
    assert zero_bp.sense_local((0.0, 0.0), metabolism_type=1, boundary="reflect") == (
        0.0,
        0.0,
        0.0,
    )

    with pytest.raises(ValueError, match="boundary"):
        grid.sense_local((0.0, 0.0), metabolism_type=1, boundary="periodic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boundary"):
        grid.sense_local((0.0, 0.0), metabolism_type=1, boundary=1)  # type: ignore[arg-type]


def test_byproduct_sensing_exact_inputs_and_orthogonal_ablations():
    from simulation.shared_lifecycle import (
        BYPRODUCT_INPUT_SIZE,
        BYPRODUCT_SENSING_INPUT_IDS,
        SUPPORTED_INPUT_SIZES,
        ByproductConfig,
    )

    assert BYPRODUCT_SENSING_INPUT_IDS == (22, 23, 24)
    assert BYPRODUCT_INPUT_SIZE == 25
    assert SUPPORTED_INPUT_SIZES == (18, 22, 25, 26)

    g25 = _make_25_input_genome(output_size=15)
    res_cfg = ResourceGridConfig(
        width=4,
        height=3,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.0,
        max_intake_per_cell=1.0,
        initial_fill=0.0,
        byproduct=ByproductConfig(
            capacity=3.0,
            initial_fill=0.0,
            excretion_fraction=0.5,
            diffusion_rate=0.15,
            decay_rate=0.10,
        ),
    )

    def make_world(zero_env: bool, zero_bp: bool) -> SharedLifecycleWorld:
        w = SharedLifecycleWorld(
            g25.copy(),
            seed=3,
            initial_energy=4.0,
            energy_max=8.0,
            tissue_bending=True,
            resource_config=res_cfg,
            environment_sensing=True,
            zero_environment_inputs=zero_env,
            byproduct_sensing=True,
            zero_byproduct_inputs=zero_bp,
        )
        assert w.resource_grid is not None
        assert w.resource_grid.byproduct_amounts is not None
        assert w.resource_grid.tile_index((0.0, 0.0)) == (1, 2)
        # Distinct Resource A values (cap_A=5.0)
        w.resource_grid.amounts[...] = 0.0
        w.resource_grid.amounts[1, 2] = 2.5  # 0.50
        w.resource_grid.amounts[1, 1] = 1.0  # 0.20
        w.resource_grid.amounts[1, 3] = 4.0  # 0.80 -> gx_A = 0.30
        w.resource_grid.amounts[0, 2] = 0.5  # 0.10
        w.resource_grid.amounts[2, 2] = 3.5  # 0.70 -> gy_A = 0.30
        # Distinct Byproduct B values (cap_B=3.0)
        w.resource_grid.byproduct_amounts[...] = 0.0
        w.resource_grid.byproduct_amounts[1, 2] = 0.6  # 0.20
        w.resource_grid.byproduct_amounts[1, 1] = 0.3  # 0.10
        w.resource_grid.byproduct_amounts[1, 3] = 1.5  # 0.50 -> gx_B = 0.20
        w.resource_grid.byproduct_amounts[0, 2] = 0.9  # 0.30
        w.resource_grid.byproduct_amounts[2, 2] = 2.4  # 0.80 -> gy_B = 0.25
        return w

    w_both = make_world(False, False)
    w_no_env = make_world(True, False)
    w_no_bp = make_world(False, True)
    w_neither = make_world(True, True)

    in_both = w_both.inputs_for("cell-000000")
    in_no_env = w_no_env.inputs_for("cell-000000")
    in_no_bp = w_no_bp.inputs_for("cell-000000")
    in_neither = w_neither.inputs_for("cell-000000")

    assert in_both.shape == (25,)
    expected_env = (0.5, 0.3, 0.3, 0.5)
    expected_bp = (0.2, 0.2, 0.25)

    assert in_both[18:22] == pytest.approx(expected_env)
    assert in_both[22:25] == pytest.approx(expected_bp)
    assert in_no_env[18:22] == pytest.approx((0.0, 0.0, 0.0, 0.0))
    assert in_no_env[22:25] == pytest.approx(expected_bp)
    assert in_no_bp[18:22] == pytest.approx(expected_env)
    assert in_no_bp[22:25] == pytest.approx((0.0, 0.0, 0.0))
    assert in_neither[18:25] == pytest.approx((0.0,) * 7)
    np.testing.assert_array_equal(in_both[:18], in_neither[:18])

    snap_on = w_both.snapshot()
    snap_off = w_no_bp.snapshot()
    assert snap_on["byproduct_sensing"] is True
    assert snap_on["zero_byproduct_inputs"] is False
    assert snap_off["byproduct_sensing"] is True
    assert snap_off["zero_byproduct_inputs"] is True

    # Edge tile uses reflect boundary inside SharedLifecycleWorld.inputs_for.
    w_edge = SharedLifecycleWorld(
        g25.copy(),
        seed=0,
        initial_energy=4.0,
        energy_max=8.0,
        tissue_bending=True,
        resource_config=ResourceGridConfig(
            width=9,
            height=9,
            cell_size=1.2,
            capacity=5.0,
            regen_per_interval=0.0,
            max_intake_per_cell=1.0,
            initial_fill=1.0,
            byproduct=ByproductConfig(capacity=3.0, initial_fill=0.5),
        ),
        environment_sensing=True,
        byproduct_sensing=True,
    )
    w_edge.cells[0].position = np.array([4.8, 0.0], dtype=float)
    edge_in = w_edge.inputs_for("cell-000000")
    # Resource A keeps default zero boundary (inward gradient -0.5);
    # Byproduct B uses reflective zero-flux boundary (zero gradient 0.0).
    assert edge_in[18:21] == pytest.approx((1.0, -0.5, 0.0))
    assert edge_in[22:25] == pytest.approx((0.5, 0.0, 0.0))


def test_byproduct_sensing_validation_and_backward_compatibility():
    from simulation.shared_lifecycle import ByproductConfig

    g18 = make_lifecycle_genome()
    g22 = _make_22_input_genome()
    g25_11 = _make_25_input_genome(output_size=11)
    g25_15 = _make_25_input_genome(output_size=15)
    res_bp = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.4,
        max_intake_per_cell=1.0,
        byproduct=ByproductConfig(
            capacity=3.0,
            initial_fill=0.0,
            excretion_fraction=0.5,
            diffusion_rate=0.15,
            decay_rate=0.10,
        ),
    )
    res_no_bp = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.4,
        max_intake_per_cell=1.0,
    )

    # LifecycleAgent accepts 25-input genomes and keeps backward-compatible error substring.
    agent25 = LifecycleAgent(g25_15.copy(), tissue_bending=True, profile_one_reproduce_enabled=False)
    assert agent25.genome.input_size == 25
    g20 = CPPNGenome(
        20,
        15,
        tuple(NodeGene(20 + i, "identity", 0.0) for i in range(15)),
        (),
        tuple(range(20, 35)),
    )
    with pytest.raises(ValueError, match="18, 22, or 26 inputs and 15 outputs"):
        LifecycleAgent(g20, tissue_bending=True, profile_one_reproduce_enabled=False)

    # Reject non-bool flags.
    with pytest.raises(ValueError, match="byproduct_sensing"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="zero_byproduct_inputs"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=True,
            zero_byproduct_inputs=1,  # type: ignore[arg-type]
        )

    # Reject zero_byproduct_inputs without byproduct_sensing.
    with pytest.raises(ValueError, match="zero_byproduct_inputs"):
        SharedLifecycleWorld(
            g22.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            zero_byproduct_inputs=True,
        )

    # Reject byproduct_sensing without environment_sensing.
    with pytest.raises(ValueError, match="environment_sensing"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=False,
            byproduct_sensing=True,
        )

    # Reject bond_signaling + byproduct_sensing combo.
    with pytest.raises(ValueError, match="bond_signaling"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            bond_signaling=True,
            byproduct_sensing=True,
        )

    # Reject byproduct_sensing without resource_config.byproduct.
    with pytest.raises(ValueError, match="byproduct"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_no_bp,
            environment_sensing=True,
            byproduct_sensing=True,
        )

    # Reject Type 1 metabolism and metabolism_mutation_prob > 0 with byproduct_sensing.
    with pytest.raises(ValueError, match="Type 1"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=True,
            initial_metabolism_type=1,
        )
    with pytest.raises(ValueError, match="Type 1"):
        SharedLifecycleWorld(
            g25_11.copy(),
            second_genome=g25_11.copy(),
            founder_positions=((-1.0, 0.0), (1.0, 0.0)),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=True,
            initial_metabolism_type=0,
            second_metabolism_type=1,
        )
    with pytest.raises(ValueError, match="metabolism_mutation_prob"):
        SharedLifecycleWorld(
            g25_11.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=True,
            metabolism_mutation_prob=0.1,
        )

    # Wrong input size rejected.
    with pytest.raises(ValueError, match="25 inputs"):
        SharedLifecycleWorld(
            g22.copy(),
            resource_config=res_bp,
            environment_sensing=True,
            byproduct_sensing=True,
        )

    # Default byproduct_sensing=False must omit new keys from snapshot().
    w_default = SharedLifecycleWorld(
        g18.copy(), resource_config=res_bp, environment_sensing=False
    )
    snap_default = w_default.snapshot()
    assert "byproduct_sensing" not in snap_default
    assert "zero_byproduct_inputs" not in snap_default

    # 25-input mutated offspring replay identically.
    mut_cfg = MutationConfig(0.3, 0.3, 0.05, 0.15, 0.15)
    struct_cfg = StructuralMutationConfig(0.3, 0.3, 6, 20, 1.0)
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0
    )
    g25_repro = _make_25_input_genome(
        output_size=15,
        bud_gate=1.0,
        reproduce_gate=1.0,
        connections=(ConnectionGene(23, 34, -2.0),),
    )

    def run_25() -> dict:
        w = SharedLifecycleWorld(
            g25_repro.copy(),
            seed=19,
            initial_energy=6.0,
            energy_max=8.0,
            max_cells=24,
            tissue_bending=True,
            resource_config=res_bp,
            cost_config=cost_cfg,
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=25),
            separation_config=SeparationConfig(distance=1.5, speed=0.8),
            mutation_config=mut_cfg,
            structural_mutation_config=struct_cfg,
            environment_sensing=True,
            byproduct_sensing=True,
        )
        for _ in range(10):
            w.step()
        assert all(a.genome.input_size == 25 for a in w.agents.values())
        assert_balance_conservation(w)
        return w.snapshot()

    assert run_25() == run_25()


def test_local_mating_config_and_lifecycle_agent_neat_validation():
    from simulation.cppn import CompatibilityConfig, InnovationTracker, NEATGenome
    from simulation.shared_lifecycle import LocalMatingConfig

    cfg_default = LocalMatingConfig()
    assert cfg_default.mating_radius == 2.0
    assert cfg_default.crossover_prob == 1.0
    assert cfg_default.compatibility_config is None
    assert not hasattr(cfg_default, "preference")
    assert LocalMatingConfig.from_dict(cfg_default.to_dict()) == cfg_default

    cfg_spec = LocalMatingConfig(
        mating_radius=1.5,
        crossover_prob=0.75,
        compatibility_config=CompatibilityConfig(distance_threshold=0.75),
    )
    assert LocalMatingConfig.from_dict(cfg_spec.to_dict()) == cfg_spec

    for bad_kwargs in (
        {"mating_radius": -0.1},
        {"mating_radius": float("nan")},
        {"mating_radius": True},
        {"crossover_prob": -0.01},
        {"crossover_prob": 1.01},
        {"crossover_prob": float("inf")},
        {"compatibility_config": {"distance_threshold": 0.75}},
    ):
        with pytest.raises(ValueError):
            LocalMatingConfig(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        LocalMatingConfig.from_dict({"mating_radius": 2.0})
    with pytest.raises(ValueError):
        LocalMatingConfig.from_dict(
            {
                "mating_radius": 2.0,
                "crossover_prob": 1.0,
                "compatibility_config": None,
                "preference": "equal",
            }
        )

    # LifecycleAgent single-source NEAT invariant.
    g = make_lifecycle_genome(reproduce_gate=1.0)
    tracker = InnovationTracker(18, 11, g.output_ids)
    neat_g = NEATGenome.from_cppn(g, tracker)
    agent = LifecycleAgent(neat_genome=neat_g, agent_order=0)
    assert agent.neat_genome == neat_g
    assert agent.genome == neat_g.to_cppn()
    assert not hasattr(agent, "second_parent_agent_id")

    with pytest.raises(ValueError, match="neat_genome"):
        LifecycleAgent(g, neat_genome=neat_g)
    with pytest.raises(ValueError, match="neat_genome"):
        LifecycleAgent(neat_genome="bad")  # type: ignore[arg-type]

    child_inherited = agent.inherit_offspring(1)
    assert child_inherited.neat_genome == neat_g
    assert child_inherited.generation == 1

    child_gen = agent.inherit_offspring(2, neat_genome=neat_g, generation=4)
    assert child_gen.generation == 4
    with pytest.raises(ValueError, match="genome"):
        agent.inherit_offspring(3, genome=g.copy())
    with pytest.raises(ValueError, match="generation"):
        agent.inherit_offspring(4, generation=0)

    # SharedLifecycleWorld mating_config validation and exclusions.
    with pytest.raises(ValueError, match="mating_config"):
        SharedLifecycleWorld(g.copy(), mating_config="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="birth_profile_mutation_prob"):
        SharedLifecycleWorld(
            g.copy(),
            birth_profile=0,
            birth_profile_mutation_prob=0.1,
            mating_config=cfg_default,
        )
    from simulation.shared_lifecycle import ByproductConfig

    res_bp = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.5,
        max_intake_per_cell=1.0,
        byproduct=ByproductConfig(capacity=2.0, excretion_fraction=0.5),
    )
    with pytest.raises(ValueError, match="metabolism_mutation_prob"):
        SharedLifecycleWorld(
            g.copy(),
            resource_config=res_bp,
            metabolism_mutation_prob=0.1,
            mating_config=cfg_default,
        )


def test_local_mating_deterministic_oracle_cppn_and_interpreter_recombination():
    from simulation.cppn import (
        CompatibilityConfig,
        InnovationTracker,
        NEATGenome,
        compatibility_distance,
        crossover,
    )
    from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
    from simulation.shared_lifecycle import ByproductConfig, LocalMatingConfig

    # Build two distinct 25->15 founders placed 1.8 apart (within mating_radius=2.5).
    # Deterministic 3-step compass sweep (using state[0..1]) emits offspring in three
    # non-overlapping directions: Step 0 spawns Gen-1 children at distance 1.5 (closer
    # than the other founder at 1.8!), so Step 1 mates each founder with its mutated-
    # interpreter Gen-1 child.
    def _make_25_15(sign: float, extra_conns):
        biases = [
            1.0, 0.0, 0.0, 0.0,          # state[0]=1 after step 0, state[1]=state[0]
            0.0, 1.0, 0.0,               # bud (off)
            0.0,                         # contraction
            1.0, 0.0, sign,              # reproduce: step0=(0,sign), step1=(-sign,0), step2=(-sign,-sign)
            0.0, 0.0, 0.0, 0.0,          # profile_logits + bend
        ]
        nodes = tuple(NodeGene(25 + i, "identity", b) for i, b in enumerate(biases))
        sweep_conns = (
            ConnectionGene(2, 26, 1.0),          # state[0] -> next state[1]
            ConnectionGene(2, 34, -sign),        # state[0] -> repro_dx
            ConnectionGene(2, 35, -sign),        # state[0] -> repro_dy
            ConnectionGene(3, 35, -sign),        # state[1] -> repro_dy
        )
        return CPPNGenome(
            25, 15, nodes, sweep_conns + tuple(extra_conns), tuple(range(25, 40))
        )

    founder_a = _make_25_15(1.0, (ConnectionGene(0, 34, 0.05), ConnectionGene(1, 35, -0.05)))
    founder_b = _make_25_15(-1.0, (ConnectionGene(4, 34, 0.05), ConnectionGene(5, 35, 0.05)))

    res_cfg = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.0,
        capacity=6.0,
        regen_per_interval=1.0,
        max_intake_per_cell=2.0,
        byproduct=ByproductConfig(capacity=3.0, excretion_fraction=0.5, diffusion_rate=0.1, decay_rate=0.1),
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.1,
        bud_cost=1.0,
        reproduce_cost=1.0,
        reproduce_min_energy=2.0,
    )
    mut_cfg = MutationConfig(
        weight_probability=1.0,
        bias_probability=0.0,
        activation_probability=0.0,
        weight_std=0.25,
        bias_std=0.0,
    )
    struct_cfg = StructuralMutationConfig(
        split_prob=0.0,
        add_prob=1.0,
        max_hidden=6,
        max_connections=30,
        add_weight_range=2.0,
    )
    mating_cfg = LocalMatingConfig(mating_radius=2.5, crossover_prob=1.0, compatibility_config=None)
    base_interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    seed = 42

    world = SharedLifecycleWorld(
        founder_a.copy(),
        second_genome=founder_b.copy(),
        founder_positions=((-0.9, 0.0), (0.9, 0.0)),
        seed=seed,
        initial_energy=10.0,
        energy_max=12.0,
        max_cells=24,
        tissue_bending=True,
        environment_sensing=True,
        byproduct_sensing=True,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=50),
        separation_config=SeparationConfig(distance=1.5, speed=0.1),
        mutation_config=mut_cfg,
        structural_mutation_config=struct_cfg,
        interpreter_genome=base_interp,
        interpreter_slot_mutation_prob=1.0,
        mating_config=mating_cfg,
    )

    # Independent oracle tracking NEAT genomes, InterpreterGenomes, and InnovationTracker.
    oracle_tracker = InnovationTracker(25, 15, founder_a.output_ids)
    oracle_neats: dict[str, NEATGenome] = {
        "agent-000000": NEATGenome.from_cppn(founder_a, oracle_tracker),
        "agent-000001": NEATGenome.from_cppn(founder_b, oracle_tracker),
    }
    oracle_interps: dict[str, InterpreterGenome] = {
        "agent-000000": base_interp,
        "agent-000001": base_interp,
    }
    oracle_gens: dict[str, int] = {"agent-000000": 0, "agent-000001": 0}

    for _ in range(8):
        world.step()

    birth_events = [
        e for e in world.events if e["event"] == "agent_birth" and e["status"] == "born"
    ]
    assert len(birth_events) >= 4
    saw_mixed_interp_crossover = False

    for ev in birth_events:
        child_id = ev["child_agent_id"]
        child_order = int(child_id.split("-")[1])
        parent_id = ev["parent_agent_id"]
        second_id = ev["second_parent_agent_id"]
        parent_neat = oracle_neats[parent_id]
        parent_interp = oracle_interps[parent_id]

        if ev["mated"]:
            assert second_id is not None and second_id != parent_id
            partner_neat = oracle_neats[second_id]
            partner_interp = oracle_interps[second_id]
            mate_rng = np.random.default_rng(
                np.random.SeedSequence([seed, 0x4D415445, child_order])
            )
            assert float(mate_rng.random()) < mating_cfg.crossover_prob
            crossed_neat, xover_rec = crossover(
                parent_neat,
                partner_neat,
                mate_rng,
                preference="equal",
                max_hidden=struct_cfg.max_hidden,
                max_enabled_connections=struct_cfg.max_connections,
            )
            crossed_interp, interp_xover_rec = crossover_interpreter(
                parent_interp, partner_interp, mate_rng
            )
            expected_gen = max(oracle_gens[parent_id], oracle_gens[second_id]) + 1
            assert ev["crossover"] == xover_rec
            assert ev["interpreter_crossover"] == interp_xover_rec
            assert ev["heterozygous_mating"] is (parent_neat != partner_neat)
            expected_delta = compatibility_distance(
                parent_neat, partner_neat, CompatibilityConfig()
            )
            assert ev["partner_compatibility_distance"] == pytest.approx(expected_delta)
            if parent_interp != partner_interp:
                sources = interp_xover_rec["sources"]
                assert int(interp_xover_rec["differing_slots"]) > 0
                if "first" in sources.values() and "second" in sources.values():
                    saw_mixed_interp_crossover = True
                    # Verify pre-mutation crossed_interp actually copied partner slots labeled "second".
                    for locus, src_tag in sources.items():
                        pid_str, slot_name = locus.split(".")
                        pid_int = int(pid_str[1:])
                        if src_tag == "second":
                            assert (
                                crossed_interp.profiles[pid_int][slot_name]
                                == partner_interp.profiles[pid_int][slot_name]
                            )
                        elif src_tag == "first":
                            assert (
                                crossed_interp.profiles[pid_int][slot_name]
                                == parent_interp.profiles[pid_int][slot_name]
                            )
        else:
            assert second_id is None
            crossed_neat = parent_neat
            crossed_interp = parent_interp
            expected_gen = oracle_gens[parent_id] + 1
            assert ev["crossover"] is None
            assert ev["interpreter_crossover"] is None

        assert ev["pre_mutation_hidden"] == len(crossed_neat.nodes) - crossed_neat.output_size
        assert ev["pre_mutation_enabled_connections"] == sum(
            1 for c in crossed_neat.connections if c.enabled
        )

        mut_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, 0x4D555441, child_order]))
        )
        struct_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, 0x53545255, child_order]))
        )
        interp_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, 0x494E5452, child_order]))
        )
        final_neat, _ = crossed_neat.mutate(mut_cfg, mut_rng)
        final_neat, _ = final_neat.mutate_structure(struct_cfg, struct_rng, oracle_tracker)
        final_interp, _ = crossed_interp.mutate(1.0, interp_rng)

        oracle_neats[child_id] = final_neat
        oracle_interps[child_id] = final_interp
        oracle_gens[child_id] = expected_gen

        assert ev["generation"] == expected_gen
        if child_id in world.agents:
            child_agent = world.agents[child_id]
            assert child_agent.neat_genome == final_neat
            assert child_agent.genome == final_neat.to_cppn()
            assert child_agent.interpreter_genome == final_interp
            assert child_agent.generation == expected_gen

    assert saw_mixed_interp_crossover, (
        "expected at least one mated birth combining 'first' and 'second' InterpreterGenome slots"
    )
    assert world.innovation_tracker is not None
    assert world.innovation_tracker.to_dict() == oracle_tracker.to_dict()


def test_local_mating_radius_boundary_same_agent_exclusion_and_equidistant_tiebreak():
    from simulation.cppn import InnovationTracker, NEATGenome
    from simulation.shared_lifecycle import (
        LocalMatingConfig,
        _select_mating_partner_from_candidates,
    )

    g_a = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 27, 0.2),),
    )
    g_b = make_lifecycle_genome(
        reproduce_gate=0.0,
        connections=(ConnectionGene(1, 28, -0.2),),
    )

    def _run_at_dist(dist: float) -> dict:
        w = SharedLifecycleWorld(
            g_a.copy(),
            second_genome=g_b.copy(),
            founder_positions=((0.0, 0.0), (dist, 0.0)),
            seed=3,
            initial_energy=6.0,
            energy_max=6.0,
            mating_config=LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0),
        )
        w.step()
        births = events_by(w, "agent_birth", "born")
        assert len(births) == 1
        return births[0]

    ev_inside = _run_at_dist(1.999)
    assert ev_inside["mated"] is True
    assert ev_inside["second_parent_agent_id"] == "agent-000001"
    assert ev_inside["mating_distance"] == pytest.approx(1.999)

    ev_exact = _run_at_dist(2.0)
    assert ev_exact["mated"] is True
    assert ev_exact["second_parent_agent_id"] == "agent-000001"
    assert ev_exact["mating_distance"] == pytest.approx(2.0)

    ev_outside = _run_at_dist(2.001)
    assert ev_outside["mated"] is False
    assert ev_outside["second_parent_agent_id"] is None
    assert ev_outside["mating_distance"] is None

    # Same-agent cells within radius must be excluded.
    g_bud_repro = make_lifecycle_genome(
        bud_gate=1.0,
        bud_direction=(1.0, 0.0),
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
    )
    w_single = SharedLifecycleWorld(
        g_bud_repro.copy(),
        seed=5,
        initial_energy=10.0,
        energy_max=10.0,
        mating_config=LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0),
    )
    w_single.step()
    births_single = events_by(w_single, "agent_birth", "born")
    assert len(births_single) == 1
    assert births_single[0]["mated"] is False
    assert births_single[0]["second_parent_agent_id"] is None

    # Pure helper 3-agent equidistant tie-break favors smallest agent_order regardless of cell order.
    tracker = InnovationTracker(18, 11, g_a.output_ids)
    neat_parent = NEATGenome.from_cppn(g_a, tracker)
    neat_other = NEATGenome.from_cppn(g_b, tracker)
    cells = [
        ("agent-000005", (0.0, 1.5)),
        ("agent-000002", (-1.5, 0.0)),
        ("agent-000009", (1.5, 0.0)),
        ("agent-000000", (0.1, 0.0)),  # same agent (must be ignored)
        ("agent-000002", (-2.5, 0.0)),  # farther cell of agent-000002
    ]
    agents_by_id = {
        "agent-000000": (0, neat_parent),
        "agent-000005": (5, neat_other),
        "agent-000002": (2, neat_other),
        "agent-000009": (9, neat_other),
    }
    partner_id, min_dist, compat_d, skips = _select_mating_partner_from_candidates(
        parent_agent_id="agent-000000",
        parent_position=(0.0, 0.0),
        parent_neat=neat_parent,
        cells=cells,
        agents_by_id=agents_by_id,
        mating_config=LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0),
    )
    assert partner_id == "agent-000002"
    assert min_dist == pytest.approx(1.5)
    assert compat_d is not None and compat_d > 0.0
    assert skips == 0


def test_local_mating_strict_compatibility_threshold_and_skips():
    from simulation.cppn import (
        CompatibilityConfig,
        InnovationTracker,
        NEATGenome,
        compatibility_distance,
    )
    from simulation.shared_lifecycle import (
        LocalMatingConfig,
        _select_mating_partner_from_candidates,
    )

    g_a = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 27, 1.0),),
    )
    g_b = make_lifecycle_genome(
        reproduce_gate=0.0,
        connections=(ConnectionGene(1, 28, -1.0),),
    )
    tracker = InnovationTracker(18, 11, g_a.output_ids)
    neat_a = NEATGenome.from_cppn(g_a, tracker)
    neat_b = NEATGenome.from_cppn(g_b, tracker)
    exact_delta = compatibility_distance(neat_a, neat_b, CompatibilityConfig())
    assert exact_delta > 0.0

    def _run_with_thresh(thresh: float | None) -> dict:
        cc = None if thresh is None else CompatibilityConfig(distance_threshold=thresh)
        w = SharedLifecycleWorld(
            g_a.copy(),
            second_genome=g_b.copy(),
            founder_positions=((0.0, 0.0), (1.2, 0.0)),
            seed=11,
            initial_energy=6.0,
            energy_max=6.0,
            mating_config=LocalMatingConfig(
                mating_radius=2.0, crossover_prob=1.0, compatibility_config=cc
            ),
        )
        w.step()
        return events_by(w, "agent_birth", "born")[0]

    # Strict '<': delta < threshold -> accepted.
    ev_accept = _run_with_thresh(exact_delta + 1e-6)
    assert ev_accept["mated"] is True
    assert ev_accept["incompatible_mating_skips"] == 0
    assert ev_accept["partner_compatibility_distance"] == pytest.approx(exact_delta)

    # Exact equality delta == threshold -> rejected (strict '<' matching cppn.py:1830).
    ev_equal = _run_with_thresh(exact_delta)
    assert ev_equal["mated"] is False
    assert ev_equal["second_parent_agent_id"] is None
    assert ev_equal["incompatible_mating_skips"] == 1
    assert ev_equal["partner_compatibility_distance"] is None

    # delta > threshold -> rejected.
    ev_reject = _run_with_thresh(exact_delta - 1e-6)
    assert ev_reject["mated"] is False
    assert ev_reject["incompatible_mating_skips"] == 1

    # compatibility_config=None still measures partner_compatibility_distance with 0 skips.
    ev_unfiltered = _run_with_thresh(None)
    assert ev_unfiltered["mated"] is True
    assert ev_unfiltered["incompatible_mating_skips"] == 0
    assert ev_unfiltered["partner_compatibility_distance"] == pytest.approx(exact_delta)

    # Closer candidate incompatible, farther candidate compatible -> skips closer, accepts farther.
    partner_id, dist, delta_sel, skips = _select_mating_partner_from_candidates(
        parent_agent_id="agent-000000",
        parent_position=(0.0, 0.0),
        parent_neat=neat_a,
        cells=[("agent-000001", (1.1, 0.0)), ("agent-000002", (1.8, 0.0))],
        agents_by_id={
            "agent-000000": (0, neat_a),
            "agent-000001": (1, neat_b),
            "agent-000002": (2, neat_a),
        },
        mating_config=LocalMatingConfig(
            mating_radius=2.0,
            crossover_prob=1.0,
            compatibility_config=CompatibilityConfig(distance_threshold=exact_delta),
        ),
    )
    assert partner_id == "agent-000002"
    assert dist == pytest.approx(1.8)
    assert delta_sel == pytest.approx(0.0)
    assert skips == 1


def test_local_mating_union_overflow_caps_and_post_crossover_mutate_structure():
    from simulation.shared_lifecycle import LocalMatingConfig

    # Founder A has 3 disjoint edges, Founder B has 3 different disjoint edges -> union=6 > max_connections=4.
    g_a = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(
            ConnectionGene(0, 27, 0.1),
            ConnectionGene(1, 27, 0.2),
            ConnectionGene(2, 27, 0.3),
        ),
    )
    g_b = make_lifecycle_genome(
        reproduce_gate=0.0,
        connections=(
            ConnectionGene(3, 28, -0.1),
            ConnectionGene(4, 28, -0.2),
            ConnectionGene(5, 28, -0.3),
        ),
    )
    struct_cfg = StructuralMutationConfig(
        split_prob=0.5,
        add_prob=0.5,
        max_hidden=1,
        max_connections=4,
        add_weight_range=1.0,
    )
    w = SharedLifecycleWorld(
        g_a.copy(),
        second_genome=g_b.copy(),
        founder_positions=((0.0, 0.0), (1.2, 0.0)),
        seed=9,
        initial_energy=6.0,
        energy_max=6.0,
        structural_mutation_config=struct_cfg,
        mating_config=LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0),
    )
    w.step()
    births = events_by(w, "agent_birth", "born")
    assert len(births) == 1
    ev = births[0]
    assert ev["mated"] is True
    assert len(ev["crossover"]["skipped_limit_innovations"]) == 2
    assert ev["pre_mutation_enabled_connections"] == 4
    child = w.agents[ev["child_agent_id"]]
    assert child.neat_genome is not None
    assert sum(1 for c in child.neat_genome.connections if c.enabled) <= 4
    assert len(child.neat_genome.nodes) - child.neat_genome.output_size <= 1


def test_run_single_ecology_neat_unmutated_sexual_asexual_3way_check_and_replay(tmp_path):
    import json

    from experiments.shared_lifecycle.ecology import run_single_ecology
    from simulation.shared_lifecycle import LocalMatingConfig

    g_a = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, 1.0),
        connections=(ConnectionGene(0, 27, 0.5),),
    )
    g_b = make_lifecycle_genome(
        reproduce_gate=1.0,
        reproduce_direction=(0.0, -1.0),
        connections=(ConnectionGene(1, 28, -0.5),),
    )
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.8,
        max_intake_per_cell=1.5,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.2,
        bud_cost=1.0,
        reproduce_cost=1.5,
        reproduce_min_energy=3.0,
    )
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=30)
    sep_cfg = SeparationConfig(distance=1.5, speed=0.4)

    # 1) Unmutated sexual run (structural_mutation_config=None) passes 3-way check & replay.
    out_sex = tmp_path / "sexual_unmutated"
    summary_sex = run_single_ecology(
        condition="sexual_unmutated",
        seed=0,
        genome=g_a.copy(),
        second_genome=g_b.copy(),
        founder_positions=((-0.6, 0.0), (0.6, 0.0)),
        founder_kind="pair_test",
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=sep_cfg,
        mutation_config=None,
        structural_mutation_config=None,
        mating_config=LocalMatingConfig(mating_radius=2.0, crossover_prob=1.0),
        initial_energy=6.0,
        energy_max=8.0,
        max_cells=24,
        control_steps=6,
        timeout_seconds=30.0,
        out_dir=out_sex,
        verify_replay=True,
        save_final_genomes=True,
    )
    assert summary_sex["status"] == "completed"
    assert summary_sex["replay_exact_match"] is True
    assert summary_sex["sexual_births"] >= 1
    assert summary_sex["heterozygous_sexual_births"] >= 1
    assert summary_sex["structural_mutations_total"] == 0
    assert summary_sex["mean_nonshared_edges_inherited"] is not None
    assert summary_sex["mean_nonshared_edges_inherited"] > 0.0
    assert summary_sex["mean_partner_compatibility_distance"] is not None
    assert summary_sex["total_innovations"] >= 2

    meta_sex = json.loads((out_sex / "metadata.json").read_text(encoding="utf-8"))
    assert meta_sex["mating_config"] == LocalMatingConfig(2.0, 1.0, None).to_dict()
    fg_sex = json.loads((out_sex / "final_genomes.json").read_text(encoding="utf-8"))
    assert fg_sex and all("neat_genome" in row for row in fg_sex)
    lin_sex = json.loads((out_sex / "lineage.json").read_text(encoding="utf-8"))
    assert all("neat_genome" not in row and "neat_genome_hash" in row for row in lin_sex)
    snap_sex = json.loads((out_sex / "final_snapshot.json").read_text(encoding="utf-8"))
    assert "mating_config" in snap_sex
    assert set(snap_sex["innovation_tracker_summary"].keys()) == {
        "next_node_id",
        "next_innovation",
    }
    assert "innovation_tracker" not in snap_sex
    assert all("second_parent_agent_id" in ag and "neat_genome" not in ag for ag in snap_sex["agents"])

    # 2) Asexual NEAT control (mating_radius=0.0) with structural mutations passes 3-way check & replay.
    out_asex = tmp_path / "asexual_neat"
    summary_asex = run_single_ecology(
        condition="asexual_neat",
        seed=1,
        genome=g_a.copy(),
        founder_kind="single_test",
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=sep_cfg,
        mutation_config=MutationConfig(0.5, 0.5, 0.05, 0.2, 0.1),
        structural_mutation_config=StructuralMutationConfig(0.4, 0.4, 6, 24, 1.0),
        mating_config=LocalMatingConfig(mating_radius=0.0, crossover_prob=1.0),
        initial_energy=6.0,
        energy_max=8.0,
        max_cells=24,
        control_steps=8,
        timeout_seconds=30.0,
        out_dir=out_asex,
        verify_replay=True,
        save_final_genomes=True,
    )
    assert summary_asex["status"] == "completed"
    assert summary_asex["replay_exact_match"] is True
    assert summary_asex["sexual_births"] == 0
    assert summary_asex["asexual_births"] >= 1
    assert summary_asex["mating_rate"] == 0.0
    assert summary_asex["mean_partner_compatibility_distance"] is None
    assert summary_asex["mean_nonshared_edges_inherited"] is None
    assert summary_asex["incompatible_mating_skips"] == 0


def test_mating_config_none_strict_backward_compatibility(tmp_path):
    import json

    from experiments.shared_lifecycle.ecology import run_single_ecology

    g = make_lifecycle_genome(reproduce_gate=1.0, reproduce_direction=(0.0, 1.0))
    res_cfg = ResourceGridConfig(
        width=7,
        height=7,
        cell_size=1.0,
        capacity=5.0,
        regen_per_interval=0.8,
        max_intake_per_cell=1.5,
    )
    out_dir = tmp_path / "legacy_none"
    summary = run_single_ecology(
        condition="legacy_none",
        seed=0,
        genome=g.copy(),
        founder_kind="legacy",
        resource_config=res_cfg,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.2, bud_cost=1.0, reproduce_cost=1.5, reproduce_min_energy=3.0
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=30),
        separation_config=SeparationConfig(distance=1.5, speed=0.4),
        mutation_config=MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1),
        structural_mutation_config=StructuralMutationConfig(0.1, 0.1, 4, 20, 1.0),
        initial_energy=6.0,
        energy_max=8.0,
        max_cells=16,
        control_steps=5,
        timeout_seconds=30.0,
        out_dir=out_dir,
        verify_replay=True,
        save_final_genomes=True,
    )
    mating_summary_keys = (
        "mating_radius",
        "sexual_births",
        "asexual_births",
        "mating_rate",
        "heterozygous_sexual_births",
        "mean_partner_compatibility_distance",
        "mean_nonshared_edges_inherited",
        "incompatible_mating_skips",
        "total_innovations",
        "max_total_connections_observed",
        "skipped_cycle_innovations_total",
        "skipped_limit_innovations_total",
    )
    for k in mating_summary_keys:
        assert k not in summary

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "mating_config" not in meta

    fg = json.loads((out_dir / "final_genomes.json").read_text(encoding="utf-8"))
    assert fg and all("neat_genome" not in row for row in fg)

    snap = json.loads((out_dir / "final_snapshot.json").read_text(encoding="utf-8"))
    assert "mating_config" not in snap
    assert "innovation_tracker_summary" not in snap
    assert all("second_parent_agent_id" not in ag for ag in snap["agents"])

    lineage = json.loads((out_dir / "lineage.json").read_text(encoding="utf-8"))
    forbidden_lin = (
        "second_parent_agent_id",
        "mated",
        "heterozygous_mating",
        "mating_distance",
        "partner_compatibility_distance",
        "nonshared_edges_inherited",
        "enabled_connection_count",
        "total_connection_count",
        "neat_genome_hash",
        "neat_genome",
    )
    for row in lineage:
        for k in forbidden_lin:
            assert k not in row

    events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    forbidden_ev = (
        "second_parent_agent_id",
        "mated",
        "heterozygous_mating",
        "mating_distance",
        "partner_compatibility_distance",
        "incompatible_mating_skips",
        "nonshared_edges_inherited",
        "pre_mutation_hidden",
        "pre_mutation_enabled_connections",
        "crossover",
        "interpreter_crossover",
    )
    for ev in events:
        if ev.get("event") == "agent_birth" and ev.get("status") == "born":
            for k in forbidden_ev:
                assert k not in ev





















