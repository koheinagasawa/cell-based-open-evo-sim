import json
from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

from experiments.body_observation.runner import initial_genome as body_initial_genome
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATConnectionGene,
    NEATGenome,
    NoEnabledConnectionError,
    NodeGene,
    StructuralMutationConfig,
    compatibility_distance,
    crossover,
    speciate,
)


def make_base_cppn(seed: int = 0) -> CPPNGenome:
    rng = np.random.default_rng(seed)
    nodes = (
        NodeGene(2, "tanh", float(rng.uniform(-0.5, 0.5))),
        NodeGene(3, "sin", float(rng.uniform(-0.5, 0.5))),
        NodeGene(4, "identity", float(rng.uniform(-0.5, 0.5))),
        NodeGene(5, "identity", float(rng.uniform(-0.5, 0.5))),
    )
    connections = (
        ConnectionGene(0, 2, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(1, 2, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(0, 3, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(1, 3, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(2, 4, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(3, 4, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(2, 5, float(rng.uniform(-1.0, 1.0))),
        ConnectionGene(3, 5, float(rng.uniform(-1.0, 1.0))),
    )
    return CPPNGenome(2, 2, nodes, connections, (4, 5))


def make_tracker_for(genome: CPPNGenome) -> InnovationTracker:
    return InnovationTracker(genome.input_size, genome.output_size, genome.output_ids)


def test_split_connection_disables_original_without_double_counting_output():
    cppn = CPPNGenome(
        input_size=1,
        output_size=1,
        nodes=(NodeGene(1, "identity", 0.0),),
        connections=(ConnectionGene(0, 1, 2.0),),
        output_ids=(1,),
    )
    tracker = make_tracker_for(cppn)
    neat = NEATGenome.from_cppn(cppn, tracker)
    np.testing.assert_array_equal(neat.activate([3.0]), [6.0])

    child, record = neat.split_connection(np.random.default_rng(0), tracker)
    # Disabled original 0->1 (weight 2.0) must NOT be summed alongside 0->2->1.
    np.testing.assert_array_equal(child.activate([3.0]), [6.0])
    np.testing.assert_array_equal(child.to_cppn().activate([3.0]), [6.0])
    assert record.disabled.enabled is False
    assert record.disabled.innovation == 0
    assert record.node == NodeGene(2, "identity", 0.0)
    assert record.incoming == NEATConnectionGene(0, 2, 1.0, 1, True)
    assert record.outgoing == NEATConnectionGene(2, 1, 2.0, 2, True)
    assert sum(1 for e in child.connections if e.enabled) == 2
    assert len(child.connections) == 3


def test_tracker_assigns_same_node_id_for_homologous_split_and_distinct_for_different_edges():
    cppn = CPPNGenome(
        input_size=2,
        output_size=1,
        nodes=(NodeGene(2, "identity", 0.0),),
        connections=(ConnectionGene(0, 2, 1.5), ConnectionGene(1, 2, -0.5)),
        output_ids=(2,),
    )
    tracker = make_tracker_for(cppn)
    founder = NEATGenome.from_cppn(cppn, tracker)

    # Find seeds that select index 0 vs index 0 vs index 1 deterministically.
    sibling_a, rec_a = founder.split_connection(np.random.default_rng(1), tracker)
    # Force same edge split on a second independent lineage by disabling the other edge first
    only_first = NEATGenome(
        2,
        1,
        founder.nodes,
        (
            founder.connections[0],
            NEATConnectionGene(1, 2, -0.5, founder.connections[1].innovation, False),
        ),
        (2,),
    )
    only_second = NEATGenome(
        2,
        1,
        founder.nodes,
        (
            NEATConnectionGene(0, 2, 1.5, founder.connections[0].innovation, False),
            founder.connections[1],
        ),
        (2,),
    )
    tracker2 = make_tracker_for(cppn)
    NEATGenome.from_cppn(cppn, tracker2)
    hom_a, hrec_a = only_first.split_connection(np.random.default_rng(0), tracker2)
    hom_b, hrec_b = only_first.split_connection(np.random.default_rng(9), tracker2)
    diff_c, drec_c = only_second.split_connection(np.random.default_rng(0), tracker2)

    assert hrec_a.node.id == hrec_b.node.id == 3
    assert hrec_a.incoming.innovation == hrec_b.incoming.innovation
    assert hrec_a.outgoing.innovation == hrec_b.outgoing.innovation
    assert drec_c.node.id == 4
    assert drec_c.incoming.innovation != hrec_a.incoming.innovation

    # Tracker JSON round-trip preserves state and subsequent allocations.
    restored_tracker = InnovationTracker.from_dict(
        json.loads(json.dumps(tracker2.to_dict()))
    )
    assert restored_tracker.to_dict() == tracker2.to_dict()
    assert sibling_a != founder and rec_a.node.id >= 3


def test_from_cppn_rejects_foreign_node_sets_and_io_mismatch():
    base = make_base_cppn(0)
    tracker = make_tracker_for(base)
    first = NEATGenome.from_cppn(base, tracker)
    # Same node ID set with different weights/biases is accepted as a fellow Gen-0 founder.
    second = NEATGenome.from_cppn(make_base_cppn(1), tracker)
    assert [e.innovation for e in first.connections] == [
        e.innovation for e in second.connections
    ]

    # Legacy post-split CPPNGenome has extra local node 6 -> must be rejected!
    legacy_split, _ = base.split_connection(np.random.default_rng(0))
    with pytest.raises(ValueError, match="initial_node_ids|node"):
        NEATGenome.from_cppn(legacy_split, tracker)

    wrong_io = CPPNGenome(1, 1, (NodeGene(1, "identity"),), (), (1,))
    with pytest.raises(ValueError, match="input_size|I/O"):
        NEATGenome.from_cppn(wrong_io, tracker)


def test_disabled_edges_still_enforce_finite_weights_endpoints_and_full_graph_dag():
    nodes = (
        NodeGene(2, "identity"),
        NodeGene(3, "identity"),
        NodeGene(4, "identity"),
    )
    # NaN weight on a disabled edge must fail.
    with pytest.raises(ValueError, match="weight"):
        NEATGenome(
            2,
            1,
            nodes,
            (NEATConnectionGene(0, 4, float("nan"), 0, False),),
            (4,),
        )
    # Missing endpoint on a disabled edge must fail.
    with pytest.raises(ValueError, match="target"):
        NEATGenome(
            2,
            1,
            nodes,
            (NEATConnectionGene(0, 99, 1.0, 0, False),),
            (4,),
        )
    # Cycle formed exclusively by disabled edges must still fail DAG check.
    with pytest.raises(ValueError, match="cycle"):
        NEATGenome(
            2,
            1,
            nodes,
            (
                NEATConnectionGene(2, 3, 1.0, 0, False),
                NEATConnectionGene(3, 2, 1.0, 1, False),
            ),
            (4,),
        )
    # Duplicate innovation must fail.
    with pytest.raises(ValueError, match="innovation"):
        NEATGenome(
            2,
            1,
            nodes,
            (
                NEATConnectionGene(0, 2, 1.0, 0, True),
                NEATConnectionGene(1, 2, 1.0, 0, True),
            ),
            (4,),
        )


def test_neat_serialization_round_trip_and_immutability():
    base = make_base_cppn(3)
    tracker = make_tracker_for(base)
    genome = NEATGenome.from_cppn(base, tracker)
    genome, _ = genome.split_connection(np.random.default_rng(4), tracker)
    genome, _ = genome.add_connection(np.random.default_rng(5), tracker, weight=0.25)

    payload = json.loads(json.dumps(genome.to_dict(), allow_nan=False))
    assert payload["schema_version"] == 1
    assert payload["format"] == "neat_cppn"
    restored = NEATGenome.from_dict(payload)
    assert restored == genome
    assert restored is not genome
    for x in ((-1.0, 0.5), (0.25, -0.75)):
        np.testing.assert_array_equal(restored.activate(x), genome.activate(x))

    with pytest.raises(FrozenInstanceError):
        genome.connections[0].weight = 9.0
    # Legacy CPPNGenome dict must not be silently accepted by NEATGenome.from_dict.
    with pytest.raises(ValueError, match="fields|format"):
        NEATGenome.from_dict(base.to_dict())


def test_split_rejects_when_all_connections_are_disabled():
    genome = NEATGenome(
        1,
        1,
        (NodeGene(1, "identity"),),
        (NEATConnectionGene(0, 1, 1.0, 0, False),),
        (1,),
    )
    tracker = InnovationTracker(1, 1, (1,), initial_node_ids=(1,))
    with pytest.raises(NoEnabledConnectionError):
        genome.split_connection(np.random.default_rng(0), tracker)


def test_mutate_and_mutate_structure_respect_enabled_connection_cap():
    base = CPPNGenome(
        1,
        1,
        (NodeGene(1, "identity", 0.0),),
        (ConnectionGene(0, 1, 1.0),),
        (1,),
    )
    tracker = make_tracker_for(base)
    genome = NEATGenome.from_cppn(base, tracker)

    # Cap enabled_connections at 2: 1 split takes enabled 1 -> 2 (total 3), next split blocked.
    struct_cfg = StructuralMutationConfig(
        split_prob=1.0, add_prob=0.0, max_hidden=4, max_connections=2, add_weight_range=1.0
    )
    after_one, rec1 = genome.mutate_structure(
        struct_cfg, np.random.default_rng(0), tracker
    )
    assert rec1["applied"] is True
    assert rec1["before"] == {
        "hidden": 0,
        "enabled_connections": 1,
        "total_connections": 1,
    }
    assert rec1["after"] == {
        "hidden": 1,
        "enabled_connections": 2,
        "total_connections": 3,
    }
    blocked, rec2 = after_one.mutate_structure(
        struct_cfg, np.random.default_rng(1), tracker
    )
    assert blocked is after_one
    assert rec2["applied"] is False
    assert rec2["reason"] == "connection_limit"

    # Parameter mutation also mutates disabled connection weights while keeping enabled=False.
    mut_cfg = MutationConfig(1.0, 1.0, 0.0, 0.2, 0.2)
    mutated, mrecords = after_one.mutate(mut_cfg, np.random.default_rng(9))
    assert len(mrecords) == len(after_one.nodes) + len(after_one.connections)
    disabled_before = next(e for e in after_one.connections if not e.enabled)
    disabled_after = next(
        e for e in mutated.connections if e.innovation == disabled_before.innovation
    )
    assert disabled_after.enabled is False
    assert disabled_after.weight != disabled_before.weight


def test_crossover_preserves_connectivity_in_dominant_and_subordinate_split_cases():
    cppn = CPPNGenome(
        1,
        1,
        (NodeGene(1, "identity", 0.0),),
        (ConnectionGene(0, 1, 2.0),),
        (1,),
    )
    tracker = make_tracker_for(cppn)
    unsplit = NEATGenome.from_cppn(cppn, tracker)
    split_parent, _ = unsplit.split_connection(np.random.default_rng(0), tracker)

    # Case 1: unsplit is dominant ("first") -> 0->1 stays enabled=True (no path loss!).
    child_unsplit, rec1 = crossover(
        unsplit, split_parent, np.random.default_rng(10), preference="first"
    )
    assert rec1["preference"] == "first"
    np.testing.assert_array_equal(child_unsplit.activate([3.0]), [6.0])
    assert len(child_unsplit.connections) == 1
    assert child_unsplit.connections[0].enabled is True

    # Case 2: split_parent is dominant ("second") -> 0->1 disabled, 0->2->1 enabled (no doubling!).
    child_split, rec2 = crossover(
        unsplit, split_parent, np.random.default_rng(10), preference="second"
    )
    assert rec2["preference"] == "second"
    np.testing.assert_array_equal(child_split.activate([3.0]), [6.0])
    assert sum(1 for e in child_split.connections if e.enabled) == 2

    # Case 3: equal fitness -> inherits split path from B and disables 0->1 cleanly (output 6.0, not 12.0!).
    child_equal, rec3 = crossover(
        unsplit, split_parent, np.random.default_rng(10), preference="equal"
    )
    assert rec3["preference"] == "equal"
    np.testing.assert_array_equal(child_equal.activate([3.0]), [6.0])
    assert sum(1 for e in child_equal.connections if e.enabled) == 2


def test_equal_crossover_skips_cycle_edges_and_respects_r1_enabled_connection_caps():
    # Cycle avoidance in preference="equal": parent_a has 2->3, parent_b has 3->2.
    nodes = (
        NodeGene(2, "identity"),
        NodeGene(3, "identity"),
        NodeGene(4, "identity"),
    )
    parent_a = NEATGenome(
        2,
        1,
        nodes,
        (
            NEATConnectionGene(0, 2, 1.0, 0, True),
            NEATConnectionGene(2, 3, 1.0, 1, True),
            NEATConnectionGene(3, 4, 1.0, 2, True),
        ),
        (4,),
    )
    parent_b = NEATGenome(
        2,
        1,
        nodes,
        (
            NEATConnectionGene(0, 3, 1.0, 3, True),
            NEATConnectionGene(3, 2, 1.0, 4, True),
            NEATConnectionGene(2, 4, 1.0, 5, True),
        ),
        (4,),
    )
    merged, rec = crossover(parent_a, parent_b, np.random.default_rng(0), preference="equal")
    assert rec["skipped_cycle_innovations"] == [4]
    assert all(e.innovation != 4 for e in merged.connections)

    # R1 Counterexample 1 (Performance seat): cap=1, A has 0->1 disabled & 0->2 enabled; B has 0->1 enabled only.
    r1_nodes = (NodeGene(1, "identity"), NodeGene(2, "identity"))
    r1_a = NEATGenome(
        1,
        2,
        r1_nodes,
        (
            NEATConnectionGene(0, 1, 1.0, 0, False),
            NEATConnectionGene(0, 2, 1.0, 1, True),
        ),
        (1, 2),
    )
    r1_b = NEATGenome(
        1,
        2,
        r1_nodes,
        (NEATConnectionGene(0, 1, 1.0, 0, True),),
        (1, 2),
    )
    r1_child, _ = crossover(
        r1_a,
        r1_b,
        np.random.default_rng(1),
        preference="equal",
        max_hidden=0,
        max_enabled_connections=1,
    )
    assert sum(1 for e in r1_child.connections if e.enabled) <= 1
    tracker_r1 = InnovationTracker(1, 2, (1, 2), initial_node_ids=(1, 2))
    r1_after, r1_struct = r1_child.mutate_structure(
        StructuralMutationConfig(0.5, 0.5, 2, 1, 1.0),
        np.random.default_rng(2),
        tracker_r1,
    )
    assert r1_after is r1_child
    assert r1_struct["applied"] is False

    # R1 Counterexample 2 (Feasibility & Design seats): cap=4, cross-disabled shared edges + extra B split.
    c2_nodes_a = (NodeGene(2, "identity"), NodeGene(3, "identity"))
    c2_nodes_b = (
        NodeGene(2, "identity"),
        NodeGene(3, "identity"),
        NodeGene(4, "identity"),
    )
    c2_a = NEATGenome(
        2,
        2,
        c2_nodes_a,
        (
            NEATConnectionGene(0, 2, 1.0, 0, False),
            NEATConnectionGene(0, 3, 1.0, 1, True),
            NEATConnectionGene(3, 2, 1.0, 2, True),
            NEATConnectionGene(1, 2, 1.0, 3, True),
            NEATConnectionGene(1, 3, 1.0, 4, True),
        ),
        (2, 3),
    )
    c2_b = NEATGenome(
        2,
        2,
        c2_nodes_b,
        (
            NEATConnectionGene(0, 2, 1.0, 0, True),
            NEATConnectionGene(0, 3, 1.0, 1, False),
            NEATConnectionGene(3, 2, 1.0, 2, True),
            NEATConnectionGene(0, 4, 1.0, 5, True),
            NEATConnectionGene(4, 3, 1.0, 6, True),
        ),
        (2, 3),
    )
    c2_child, c2_rec = crossover(
        c2_a,
        c2_b,
        np.random.default_rng(3),
        preference="equal",
        max_hidden=1,
        max_enabled_connections=4,
    )
    assert sum(1 for e in c2_child.connections if e.enabled) <= 4
    assert len(c2_child.nodes) - c2_child.output_size <= 1
    assert c2_rec["skipped_limit_innovations"] == [5, 6]


def test_crossover_and_distance_reject_incompatible_innovation_histories():
    nodes = (NodeGene(2, "identity"), NodeGene(3, "identity"))
    g1 = NEATGenome(
        2, 2, nodes, (NEATConnectionGene(0, 2, 1.0, 0, True),), (2, 3)
    )
    g2 = NEATGenome(
        2, 2, nodes, (NEATConnectionGene(1, 3, 1.0, 0, True),), (2, 3)
    )
    with pytest.raises(ValueError, match="innovation"):
        crossover(g1, g2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="innovation"):
        compatibility_distance(g1, g2, CompatibilityConfig())


def test_body_scale_18x8x208_genome_supports_neat_mutation_crossover_and_speciation():
    cppn_0 = body_initial_genome(0)
    cppn_1 = body_initial_genome(1)
    assert (cppn_0.input_size, cppn_0.output_size, len(cppn_0.connections)) == (18, 8, 208)

    tracker = make_tracker_for(cppn_0)
    g0 = NEATGenome.from_cppn(cppn_0, tracker)
    g1 = NEATGenome.from_cppn(cppn_1, tracker)

    probe = np.linspace(-0.5, 0.5, 18)
    np.testing.assert_array_equal(g0.activate(probe), cppn_0.activate(probe))

    struct_cfg = StructuralMutationConfig(0.5, 0.5, max_hidden=16, max_connections=220)
    mut_cfg = MutationConfig(0.2, 0.2, 0.1, 0.1, 0.1)
    g0_mut, _ = g0.mutate(mut_cfg, np.random.default_rng(11))
    g0_mut, _ = g0_mut.mutate_structure(struct_cfg, np.random.default_rng(12), tracker)
    g1_mut, _ = g1.mutate_structure(struct_cfg, np.random.default_rng(13), tracker)

    for pref in ("first", "second", "equal"):
        child, _ = crossover(
            g0_mut,
            g1_mut,
            np.random.default_rng(20),
            preference=pref,
            max_hidden=16,
            max_enabled_connections=220,
        )
        out = child.activate(probe)
        assert out.shape == (8,)
        assert np.isfinite(out).all()

    cfg = CompatibilityConfig(distance_threshold=0.35)
    assert compatibility_distance(g0, g0, cfg) == 0.0
    assert compatibility_distance(g0, g1, cfg) == pytest.approx(
        compatibility_distance(g1, g0, cfg)
    )
    res = speciate((g0, g0_mut, g1, g1_mut), cfg)
    assert len(res.assignments) == 4
    assert sum(len(sp.member_indices) for sp in res.species) == 4


def test_equal_crossover_does_not_disable_parent_a_direct_edge_without_b_bypass():
    # Finding 1 regression: parent_a has indirect 0->2->3 AND direct 0->3 (enabled=True) plus hidden 5 (hidden=2).
    # parent_b split 0->3 (enabled=False) into 0->4->3 (hidden=2); max_hidden=2 blocks adding node 4!
    # Direct 0->3 MUST remain enabled=True because parent_b's split bypass was rejected!
    nodes_a = (NodeGene(2, "identity"), NodeGene(3, "identity"), NodeGene(5, "identity"))
    nodes_b = (NodeGene(2, "identity"), NodeGene(3, "identity"), NodeGene(4, "identity"))
    parent_a = NEATGenome(
        1,
        1,
        nodes_a,
        (
            NEATConnectionGene(0, 2, 1.0, 0, True),
            NEATConnectionGene(2, 3, 1.0, 1, True),
            NEATConnectionGene(0, 3, 2.0, 2, True),
            NEATConnectionGene(0, 5, 0.0, 5, True),
        ),
        (3,),
    )
    parent_b = NEATGenome(
        1,
        1,
        nodes_b,
        (
            NEATConnectionGene(0, 2, 1.0, 0, True),
            NEATConnectionGene(2, 3, 1.0, 1, True),
            NEATConnectionGene(0, 3, 2.0, 2, False),
            NEATConnectionGene(0, 4, 1.0, 3, True),
            NEATConnectionGene(4, 3, 2.0, 4, True),
        ),
        (3,),
    )
    child, rec = crossover(
        parent_a,
        parent_b,
        np.random.default_rng(0),
        preference="equal",
        max_hidden=2,
        max_enabled_connections=4,
    )
    assert rec["skipped_limit_innovations"] == [3, 4]
    direct_edge = next(e for e in child.connections if e.innovation == 2)
    assert direct_edge.enabled is True
    # Input 1.0 -> indirect (1.0) + direct (2.0) == 3.0!
    np.testing.assert_array_equal(child.activate([1.0]), [3.0])


def test_reverse_and_nontransitive_innovation_collisions_are_rejected():
    # Finding 2 regression: same directed edge (0, 2) given different innovations across trackers,
    # and non-transitive innovation conflict between g1 and g2 in speciate([g0, g1, g2]).
    nodes = (NodeGene(2, "identity"), NodeGene(3, "identity"))
    g_inn0 = NEATGenome(2, 2, nodes, (NEATConnectionGene(0, 2, 1.0, 0, True),), (2, 3))
    g_inn1 = NEATGenome(2, 2, nodes, (NEATConnectionGene(0, 2, 1.0, 1, True),), (2, 3))
    with pytest.raises(ValueError, match="innovation"):
        compatibility_distance(g_inn0, g_inn1, CompatibilityConfig())
    with pytest.raises(ValueError, match="innovation"):
        crossover(g_inn0, g_inn1, np.random.default_rng(0), preference="equal")

    g0 = NEATGenome(2, 2, nodes, (), (2, 3))
    g1 = NEATGenome(2, 2, nodes, (NEATConnectionGene(0, 2, 0.1, 5, True),), (2, 3))
    g2 = NEATGenome(2, 2, nodes, (NEATConnectionGene(1, 3, 0.1, 5, True),), (2, 3))
    with pytest.raises(ValueError, match="innovation"):
        speciate((g0, g1, g2), CompatibilityConfig(distance_threshold=5.0))


def test_tracker_enforces_next_node_id_bounds_on_edge_innovations_and_restore():
    # Finding 3 regression: unbound connection_innovation advances next_node_id,
    # and from_dict rejects edge endpoints >= next_node_id.
    tracker = InnovationTracker(1, 1, (1,))
    tracker.connection_innovation(0, 5)
    assert tracker.next_node_id > 5
    with pytest.raises(ValueError, match="initial_node_ids"):
        tracker.bind_initial_nodes((1,))

    valid = InnovationTracker(1, 1, (1,), initial_node_ids=(1, 2))
    valid.connection_innovation(0, 2)
    bad_payload = valid.to_dict()
    bad_payload["edge_innovations"] = [{"source": 0, "target": 9, "innovation": 0}]
    with pytest.raises(ValueError, match="next_node_id|bound|node"):
        InnovationTracker.from_dict(bad_payload)

