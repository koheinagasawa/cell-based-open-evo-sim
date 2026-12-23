import numpy as np
import pytest

from simulation.bending_organism import BendingOrganismInterpreter, BendingOrganismWorld
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter


def _static_raw_genome(raw_biases: tuple[float, ...]) -> CPPNGenome:
    assert len(raw_biases) == 12
    nodes = tuple(
        NodeGene(18 + idx, "identity", float(b))
        for idx, b in enumerate(raw_biases)
    )
    return CPPNGenome(18, 12, nodes, (), tuple(range(18, 30)))


def test_default_slice_parity_numpy_int_coercion_mutation_and_scripted_crossover():
    # 1. Default InterpreterGenome matches BendingOrganismWorld(slot_genome=None) in metadata and trajectory,
    # while snapshot() omits 'interpreter_slots' when slot_genome is None:
    g_move = _static_raw_genome((0.2, -0.1, 0.0, 0.0, 1.0, 1.0, 0.0, 0.4, 0.0, 0.0, 2.0, -0.5))
    w_none = BendingOrganismWorld(g_move, max_cells=6)
    w_def = BendingOrganismWorld(g_move, max_cells=6, slot_genome=InterpreterGenome.default())
    assert "interpreter_slots" not in w_none.snapshot()
    assert "interpreter_slots" in w_def.snapshot()
    assert w_none.agent.interpreter.to_metadata() == w_def.agent.interpreter.to_metadata()
    for _ in range(5):
        w_none.step()
        w_def.step()
    snap_none = w_none.snapshot()
    snap_def = dict(w_def.snapshot())
    snap_def.pop("interpreter_slots")
    assert snap_none == snap_def

    # 2. Strict Python int coercion (including np.int64 from default_rng) and round-trip serialization:
    rng = np.random.default_rng(42)
    cur = InterpreterGenome.default()
    seen_loci: set[tuple[int, str, int | None]] = set()
    for _ in range(60):
        cur, changes = cur.mutate(0.25, rng)
        for ch in changes:
            assert ch["before"] != ch["after"]
            assert 0 <= int(ch["after"]) < 12
            seen_loci.add((int(ch["profile"]), str(ch["slot"]), ch["index"]))
        # Must execute BendingOrganismInterpreter.interpret without np.int64 TypeError!
        for pid in (0, 1, 2):
            interp = BendingOrganismInterpreter(cur.to_slot_defs(pid))
            out = interp.interpret(np.linspace(-0.8, 0.8, 12), profile=pid)
            assert isinstance(out["contraction"], float) and isinstance(out["bend"], float)
        restored = InterpreterGenome.from_dict(cur.to_dict())
        assert restored == cur
    # All 24 loci (3 profiles x 8 slots/elements) are uniformly reachable:
    assert len(seen_loci) == 24

    # 3. Homologous crossover with distinguishable parents and scripted alternating RNG draws (0.49, 0.50):
    parent_a = InterpreterGenome(
        {
            0: {"bud": (0, 1, 2), "contraction": 3, "child_profile_logits": (4, 5, 6), "bend": 7},
            1: {"bud": (1, 2, 3), "contraction": 4, "child_profile_logits": (5, 6, 7), "bend": 8},
            2: {"bud": (2, 3, 4), "contraction": 5, "child_profile_logits": (6, 7, 8), "bend": 9},
        }
    )
    parent_b = InterpreterGenome(
        {
            0: {"bud": (11, 10, 9), "contraction": 8, "child_profile_logits": (7, 6, 5), "bend": 4},
            1: {"bud": (10, 9, 8), "contraction": 7, "child_profile_logits": (6, 5, 4), "bend": 3},
            2: {"bud": (9, 8, 7), "contraction": 6, "child_profile_logits": (5, 4, 3), "bend": 2},
        }
    )

    class _AlternatingRNG:
        def __init__(self):
            self.k = 0
        def random(self) -> float:
            val = 0.49 if self.k % 2 == 0 else 0.50
            self.k += 1
            return val

    child, rec = crossover_interpreter(parent_a, parent_b, _AlternatingRNG())  # type: ignore[arg-type]
    assert rec["differing_slots"] == 12
    # Slot order per profile: bud (0.49->A), contraction (0.50->B), child_profile_logits (0.49->A), bend (0.50->B)
    for pid in (0, 1, 2):
        assert child.profiles[pid]["bud"] == parent_a.profiles[pid]["bud"]
        assert child.profiles[pid]["contraction"] == parent_b.profiles[pid]["contraction"]
        assert child.profiles[pid]["child_profile_logits"] == parent_a.profiles[pid]["child_profile_logits"]
        assert child.profiles[pid]["bend"] == parent_b.profiles[pid]["bend"]


def test_developmental_cascade_and_behavioral_exaptation_profile_isolation():
    # 1. Developmental P0 -> P2 -> P1 cascade purely by remapping P2's child_profile_logits:
    # Raw logits [8, 9, 10] = [0.0, 0.2, 2.0], so default argmax is ALWAYS 2 (Skeleton), zero Muscle!
    # Remapping ONLY Profile 2's child_profile_logits to (8, 10, 9) makes Skeleton read [0.0, 2.0, 0.2] -> argmax 1 (Muscle),
    # while leaving Profile 0 and Profile 1 slot maps completely at default!
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.0),   # bud_gate: >0.5 only on unbudded seed or degree-1 tip
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", 0.0),   # raw[8]
        NodeGene(27, "identity", 0.2),   # raw[9]
        NodeGene(28, "identity", 2.0),   # raw[10]
        NodeGene(29, "identity", 0.0),   # raw[11] = 0.0
        NodeGene(30, "gaussian", 0.0),   # 1 at dev_x==0
        NodeGene(31, "tanh", -3.0),
    )
    conns = (
        ConnectionGene(0, 30, 3.0),
        ConnectionGene(30, 31, 2.0),
        ConnectionGene(14, 31, 2.0),
        ConnectionGene(31, 22, -2.0),
        ConnectionGene(15, 22, -2.0),
    )
    cppn = CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))

    w_default = BendingOrganismWorld(cppn, max_cells=5, slot_genome=InterpreterGenome.default())
    remapped_p2 = InterpreterGenome.default().with_profile_slots(
        2, child_profile_logits=(8, 10, 9)
    )
    assert remapped_p2.profiles[0] == InterpreterGenome.default().profiles[0]
    assert remapped_p2.profiles[1] == InterpreterGenome.default().profiles[1]
    w_remap = BendingOrganismWorld(cppn, max_cells=5, slot_genome=remapped_p2)

    for _ in range(5):
        w_default.step()
        w_remap.step()

    # Default grows [0, 2, 2, 2, 2] (zero Muscle!); remapped grows exact [0 (Stem) -> 2 (Skeleton) -> 1 (Muscle)] and stops at 3 cells!
    assert [c.profile for c in w_default.cells] == [0, 2, 2, 2, 2]
    assert [c.profile for c in w_remap.cells] == [0, 2, 1]
    born_events = [
        (e["parent_id"], e["child_id"], e["child_profile"])
        for e in w_remap.events
        if e.get("event") == "birth" and e.get("status") == "born"
    ]
    assert born_events == [
        ("cell-000000", "cell-000001", 2),  # P0 -> P2
        ("cell-000001", "cell-000002", 1),  # P2 -> P1
    ]

    # 2. Behavioral exaptation: raw[0]=0.75 (state[0]), raw[1]=-0.50 (state[1]), raw[11]=0.0!
    # Remap P2 logits -> (8, 10, 9) AND P1 bend -> 0 ( leaving P0 bend == 11 -> 0.0, P2 bend == 11 -> 0.0):
    nodes_ex = (
        NodeGene(18, "identity", 0.75),  # raw[0] = 0.75
        NodeGene(19, "identity", -0.50), # raw[1] = -0.50
        *nodes[2:],
    )
    cppn_ex = CPPNGenome(18, 12, nodes_ex, conns, tuple(range(18, 30)))
    exapt_genome = remapped_p2.with_profile_slots(1, bend=0)
    w_ex = BendingOrganismWorld(cppn_ex, max_cells=5, slot_genome=exapt_genome)
    for _ in range(4):
        w_ex.step()
    snap_ex = w_ex.last_completed_snapshot
    assert len(w_ex.physics_solver.hinges) == 1
    assert [c["profile"] for c in snap_ex["cells"]] == [0, 2, 1]
    # Verify raw[0]==0.75 and raw[11]==0.0 on all cells, while ONLY P1 has applied_bend == 0.75 (P0 and P2 stay 0.0)!
    for c_rec in snap_ex["cells"]:
        assert c_rec["raw_output"][0] == pytest.approx(0.75)
        assert c_rec["raw_output"][11] == pytest.approx(0.0)
    assert [c["applied_bend"] for c in snap_ex["cells"]] == pytest.approx([0.0, 0.0, 0.75])


def test_interpreter_genome_validation_and_boundary_errors():
    g_def = InterpreterGenome.default()
    with pytest.raises(ValueError, match="out of bounds"):
        g_def.with_profile_slots(0, bend=12)
    with pytest.raises(ValueError, match="integer"):
        g_def.with_profile_slots(1, contraction=True)
    with pytest.raises(ValueError, match="schema_version"):
        InterpreterGenome.from_dict({**g_def.to_dict(), "schema_version": True})
    with pytest.raises(ValueError, match="keys"):
        InterpreterGenome.from_dict({**g_def.to_dict(), "extra": 1})
    dup_doc = g_def.to_dict()
    dup_doc["profiles"] = {**dup_doc["profiles"], 0: dup_doc["profiles"]["0"]}  # type: ignore[index]
    with pytest.raises(ValueError, match="duplicate"):
        InterpreterGenome.from_dict(dup_doc)
    with pytest.raises(ValueError, match="raw_size"):
        crossover_interpreter(g_def, InterpreterGenome.default(raw_size=8), np.random.default_rng(0))

    class _FakeSlotGenome:
        raw_size = 12

    g_cppn = _static_raw_genome((0.0,) * 12)
    with pytest.raises(ValueError, match="InterpreterGenome"):
        BendingOrganismWorld(g_cppn, slot_genome=_FakeSlotGenome())  # type: ignore[arg-type]


def test_interpreter_genome_15_output_include_reproduce_layout_mutation_crossover_and_schema():
    # 1. Default 15-output layout (stem-only reproduce, 27 mutable loci):
    g15 = InterpreterGenome.default(include_reproduce=True)
    assert g15.raw_size == 15
    assert g15.include_reproduce is True
    assert g15.differing_loci_from_default() == 0
    assert set(g15.profiles[0].keys()) == {
        "bud",
        "contraction",
        "reproduce",
        "child_profile_logits",
        "bend",
    }
    assert g15.profiles[0]["reproduce"] == (8, 9, 10)
    assert g15.profiles[0]["child_profile_logits"] == (11, 12, 13)
    assert g15.profiles[0]["bend"] == 14
    for pid in (1, 2):
        assert "reproduce" not in g15.profiles[pid]
        assert g15.profiles[pid]["child_profile_logits"] == (11, 12, 13)
        assert g15.profiles[pid]["bend"] == 14
    assert g15.to_slot_defs(0)["reproduce"] == slice(8, 11)
    assert "reproduce" not in g15.to_slot_defs(1)
    assert "reproduce" not in g15.to_slot_defs(2)

    # 2. _key includes include_reproduce AND P0.reproduce:
    g15_rep = g15.with_profile_slots(0, reproduce=(8, 9, 1))
    assert g15_rep != g15
    assert g15_rep.differing_loci_from_default() == 1
    assert g15_rep.canonical_hash() != g15.canonical_hash()
    assert len({g15, g15_rep}) == 2
    # Same raw_size=15 but include_reproduce=False vs True must not compare equal:
    g15_no_rep = InterpreterGenome.default(raw_size=15, include_reproduce=False)
    assert g15 != g15_no_rep
    assert g15.canonical_hash() != g15_no_rep.canonical_hash()

    # 3. Validation edges: raw_size < 15 rejected when include_reproduce=True (also blocks BendingOrganismWorld(12)):
    with pytest.raises(ValueError, match="raw_size"):
        InterpreterGenome.default(raw_size=12, include_reproduce=True)
    with pytest.raises(ValueError, match="unknown slot"):
        g15.with_profile_slots(1, reproduce=(8, 9, 10))
    with pytest.raises(ValueError, match="raw_size"):
        BendingOrganismWorld(_static_raw_genome((0.0,) * 12), slot_genome=g15)

    # 4. Schema v1 vs v2 strict serialization & rejection:
    d12 = InterpreterGenome.default().to_dict()
    assert d12["schema_version"] == 1
    assert "include_reproduce" not in d12
    d15 = g15_rep.to_dict()
    assert d15["schema_version"] == 2
    assert d15["include_reproduce"] is True
    assert InterpreterGenome.from_dict(d15) == g15_rep
    with pytest.raises(ValueError, match="keys"):
        InterpreterGenome.from_dict({**d12, "include_reproduce": False})
    d15_missing = {k: v for k, v in d15.items() if k != "include_reproduce"}
    with pytest.raises(ValueError, match="keys"):
        InterpreterGenome.from_dict(d15_missing)
    with pytest.raises(ValueError, match="include_reproduce"):
        InterpreterGenome.from_dict({**d15, "include_reproduce": "true"})

    # 5. All 27 loci (P0: 11, P1: 8, P2: 8) reachable via mutate() and valid in BendingOrganismInterpreter(raw_size=15):
    rng = np.random.default_rng(123)
    cur = g15
    seen_loci: set[tuple[int, str, int | None]] = set()
    for _ in range(80):
        cur, changes = cur.mutate(0.25, rng)
        for ch in changes:
            assert ch["before"] != ch["after"]
            assert 0 <= int(ch["after"]) < 15
            seen_loci.add((int(ch["profile"]), str(ch["slot"]), ch["index"]))
        assert InterpreterGenome.from_dict(cur.to_dict()) == cur
        for pid in (0, 1, 2):
            interp = BendingOrganismInterpreter(cur.to_slot_defs(pid), raw_size=15)
            out = interp.interpret(np.linspace(-0.8, 0.8, 15), profile=pid)
            assert isinstance(out["contraction"], float) and isinstance(out["bend"], float)
            if pid == 0:
                assert "reproduce" in out
            else:
                assert "reproduce" not in out
    assert len(seen_loci) == 27

    # 6. crossover_interpreter rejects mismatched include_reproduce & recombines P0.reproduce:
    with pytest.raises(ValueError, match="include_reproduce"):
        crossover_interpreter(g15, g15_no_rep, np.random.default_rng(0))

    p_a = g15.with_profile_slots(0, bud=(0, 1, 2), contraction=3, reproduce=(4, 5, 6), child_profile_logits=(7, 8, 9), bend=10)
    p_b = g15.with_profile_slots(0, bud=(14, 13, 12), contraction=11, reproduce=(10, 9, 8), child_profile_logits=(6, 5, 4), bend=3)

    class _AltRNG:
        def __init__(self) -> None:
            self.k = 0
        def random(self) -> float:
            val = 0.49 if self.k % 2 == 0 else 0.50
            self.k += 1
            return val

    child, rec = crossover_interpreter(p_a, p_b, _AltRNG())  # type: ignore[arg-type]
    assert child.include_reproduce is True
    assert child.raw_size == 15
    assert rec["differing_slots"] == 5
    # P0 order: bud (0.49->A), contraction (0.50->B), reproduce (0.49->A), child_profile_logits (0.50->B), bend (0.49->A)
    assert child.profiles[0]["bud"] == p_a.profiles[0]["bud"]
    assert child.profiles[0]["contraction"] == p_b.profiles[0]["contraction"]
    assert child.profiles[0]["reproduce"] == p_a.profiles[0]["reproduce"]
    assert child.profiles[0]["child_profile_logits"] == p_b.profiles[0]["child_profile_logits"]
    assert child.profiles[0]["bend"] == p_a.profiles[0]["bend"]


