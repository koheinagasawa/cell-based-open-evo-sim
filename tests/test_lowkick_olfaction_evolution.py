"""Deterministic tests for Strategy D Ecology Track Slice 4 (Option 2: 11x11 Soil Mosaic Olfaction Audit)."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.chemical_plume_evolution import (
    handbuilt_plume_avoiding_genome,
    minimal_hinged_bending_founder_25in,
    run_part_a_mechanism_proof,
)
from experiments.shared_lifecycle.lowkick_olfaction_evolution import (
    LOWKICK_OLFACTION_CONDITIONS,
    PILOT_CONDITION_NAMES,
    STAGE2_ELIGIBLE_CONDITIONS,
    _SEEDED_GRAD_EDGES,
    LowKickCondition,
    LowKickOlfactionConfig,
    _execute_stage2_arms_parallel,
    analyze_lowkick_olfaction_suite,
    apply_structural_mutation_to_provenance,
    audit_effective_byproduct_wiring,
    build_lineage_edge_provenance,
    main as slice4_main,
    probe_functional_chemotaxis,
    run_lowkick_olfaction_suite,
    select_effective_stage2_representatives,
    strip_zero_weight_edges,
    verify_run_metadata,
    zero_wired_founder_25in,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import (
    BYPRODUCT_INPUT_SIZE,
    ByproductConfig,
    CapabilityCostConfig,
    SeparationConfig,
    SharedLifecycleWorld,
    SoilFertilityConfig,
)


def test_config_defaults_roundtrip_conditions_and_zero_wired_parity():
    cfg = LowKickOlfactionConfig()
    # Verified Slice 4 Option 2 defaults
    assert cfg.evo_width == 11
    assert cfg.evo_height == 11
    assert cfg.evo_regen_per_interval == pytest.approx(0.55)
    assert cfg.evo_max_age == 100
    assert cfg.make_evo_death_config().max_age == 100
    assert cfg.separation_config == SeparationConfig(distance=1.5, speed=0.80)
    assert cfg.evolution_steps == 1500
    assert cfg.part_a_steps == 500
    assert cfg.stage2_steps == 400
    assert cfg.stage2_timeout_seconds == pytest.approx(120.0)
    assert cfg.pilot_max_cells_cap_hit_rate == pytest.approx(0.05)
    assert cfg.mutation_config == MutationConfig(
        weight_probability=0.2,
        bias_probability=0.2,
        activation_probability=0.05,
        weight_std=0.4,
        bias_std=0.1,
    )
    assert cfg.structural_mutation_config == StructuralMutationConfig(
        split_prob=0.10,
        add_prob=0.10,
        max_hidden=12,
        max_connections=36,
        add_weight_range=3.0,
    )
    assert cfg.soil_fertility_config == SoilFertilityConfig(
        initial_fertility=1.0,
        baseline_fertility=1.0,
        min_fertility=0.35,
        max_fertility=2.0,
        corpse_fertility_gain=0.45,
        harvest_depletion_rate=0.02,
        relaxation_rate=0.01,
    )
    # Inherited Slice 2 / Slice 3 invariants preserved
    assert cfg.capability_cost == CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)
    assert cfg.dt == 0.005
    assert cfg.repulsion_stiffness == pytest.approx(200.0)
    assert cfg.max_overlap == pytest.approx(0.45)
    assert cfg.max_cells == 128
    assert cfg.seeds == (0, 1, 2, 3, 4, 5)
    assert cfg.byproduct_capacity == pytest.approx(3.0)
    assert cfg.byproduct_excretion_fraction == pytest.approx(0.50)

    # Roundtrip preserves SoilFertilityConfig and inherited nested configs
    rebuilt = LowKickOlfactionConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg
    assert isinstance(rebuilt.soil_fertility_config, SoilFertilityConfig)

    # Evo resource config has BOTH soil_fertility and byproduct; Tank B has soil_fertility=None
    res_evo = cfg.make_evo_resource_config()
    assert res_evo.width == 11
    assert res_evo.height == 11
    assert res_evo.regen_per_interval == pytest.approx(0.55)
    assert res_evo.soil_fertility == cfg.soil_fertility_config
    assert res_evo.byproduct == ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)

    res_evo_sub = cfg.make_evo_resource_config(
        excretion_fraction=0.0, resource_initial_fill=0.8
    )
    assert res_evo_sub.soil_fertility == cfg.soil_fertility_config
    assert res_evo_sub.initial_fill == pytest.approx(0.8)
    assert res_evo_sub.byproduct is not None
    assert res_evo_sub.byproduct.excretion_fraction == pytest.approx(0.0)

    res_b = cfg.make_tank_b_resource_config()
    assert res_b.soil_fertility is None
    assert res_b.byproduct == ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)

    # Option 2 3-condition spec (18 runs full, 2 runs pilot, 2 Stage-2 ON conditions)
    assert [c.name for c in LOWKICK_OLFACTION_CONDITIONS] == [
        "soil_zero_wired_on",
        "soil_zero_wired_ablated",
        "soil_unwired_on",
    ]
    assert PILOT_CONDITION_NAMES == ("soil_zero_wired_on", "soil_zero_wired_ablated")
    assert STAGE2_ELIGIBLE_CONDITIONS == ("soil_zero_wired_on", "soil_unwired_on")
    for cond in LOWKICK_OLFACTION_CONDITIONS:
        assert isinstance(cond, LowKickCondition)
        assert not hasattr(cond, "kick_speed")
        assert not hasattr(cond, "high_kick")

    # Founder geometry and 20-step unmutated parity with non-zero byproduct inputs observed
    assert _SEEDED_GRAD_EDGES == ((23, 30), (24, 31), (23, 34), (24, 35))
    g_unwired = minimal_hinged_bending_founder_25in()
    g_zero = zero_wired_founder_25in()
    assert g_zero.input_size == BYPRODUCT_INPUT_SIZE == 25
    assert g_zero.output_size == 15
    assert len(g_unwired.connections) == 11
    assert len(g_zero.connections) == 15
    seeded_map = {(c.source, c.target): c.weight for c in g_zero.connections}
    for edge in _SEEDED_GRAD_EDGES:
        assert seeded_map[edge] == 0.0

    phys_cfg = cfg.make_rft_physics_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    def _make_world(g: CPPNGenome) -> SharedLifecycleWorld:
        return SharedLifecycleWorld(
            g.copy(),
            seed=0,
            physics_dt=phys_cfg.dt,
            physics_config=phys_cfg,
            resource_config=res_evo,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            initial_energy=cfg.evo_initial_energy,
            energy_max=cfg.evo_energy_max,
            max_cells=cfg.max_cells,
            max_control_intervals=25,
            bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
            environment_sensing=True,
            byproduct_sensing=True,
            zero_byproduct_inputs=False,
            tissue_bending=True,
            interpreter_genome=interp,
        )

    w_unwired = _make_world(g_unwired)
    w_zero = _make_world(g_zero)
    max_abs_bp_input = 0.0
    for _ in range(20):
        for cell in w_zero.cells:
            inp = w_zero.inputs_for(cell.id)
            max_abs_bp_input = max(max_abs_bp_input, float(np.max(np.abs(inp[22:25]))))
        w_unwired.step()
        w_zero.step()
    for cell in w_zero.cells:
        inp = w_zero.inputs_for(cell.id)
        max_abs_bp_input = max(max_abs_bp_input, float(np.max(np.abs(inp[22:25]))))

    assert max_abs_bp_input > 0.0, "expected non-zero byproduct inputs during 20-step parity test"
    assert w_zero.balance_history == w_unwired.balance_history
    assert w_zero.snapshot()["cells"] == w_unwired.snapshot()["cells"]


def test_strip_zero_weight_edges_dead_end_pruning_and_stage2_selection():
    g_zero = zero_wired_founder_25in()
    g_zero_dict = g_zero.to_dict()
    stripped = strip_zero_weight_edges(g_zero_dict)
    # Input dict must not be mutated
    assert len(g_zero_dict["connections"]) == 15
    assert len(stripped["connections"]) == 11
    assert all(int(c["source"]) not in (22, 23, 24) for c in stripped["connections"])

    # Split of w=0 edge (23->30) produces 23->h (w=1.0) and h->30 (w=0.0):
    # strip_zero_weight_edges must prune dead-end 23->h as well!
    idx_23_30 = next(
        i for i, c in enumerate(g_zero.connections) if (c.source, c.target) == (23, 30)
    )
    new_node_id = g_zero.nodes[-1].id + 1
    g_split_zero = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=(*g_zero.nodes, NodeGene(new_node_id, "identity", 0.0)),
        connections=(
            *g_zero.connections[:idx_23_30],
            *g_zero.connections[idx_23_30 + 1 :],
            ConnectionGene(23, new_node_id, 1.0),
            ConnectionGene(new_node_id, 30, 0.0),
        ),
        output_ids=g_zero.output_ids,
    )
    stripped_split = strip_zero_weight_edges(g_split_zero.to_dict())
    assert all(int(c["source"]) not in (22, 23, 24) for c in stripped_split["connections"])
    assert len(stripped_split["connections"]) == 11

    # Actual analyzer Stage-2 representative selector:
    # A = unmutated zero_wired founder (surv=100) + B = 1 nonzero edge (surv=1) -> selects ONLY B.
    interp_dict = InterpreterGenome.default(raw_size=15, include_reproduce=True).to_dict()
    g_one_nonzero = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=g_zero.nodes,
        connections=tuple(
            ConnectionGene(c.source, c.target, -1.5 if (c.source, c.target) == (23, 34) else c.weight)
            for c in g_zero.connections
        ),
        output_ids=g_zero.output_ids,
    )
    g_one_dict = g_one_nonzero.to_dict()

    rows_a_only = [
        {
            "id": f"agent-{i:06d}",
            "agent_order": i,
            "generation": 5,
            "cell_count": 3,
            "genome_hash": "hash_zero_founder",
            "genome": g_zero_dict,
            "interpreter_genome": interp_dict,
        }
        for i in range(100)
    ]
    assert select_effective_stage2_representatives(rows_a_only, max_lineages=2) == []

    rows_split_only = [
        {
            "id": "agent-000000",
            "agent_order": 0,
            "generation": 2,
            "cell_count": 3,
            "genome_hash": "hash_split_zero",
            "genome": g_split_zero.to_dict(),
            "interpreter_genome": interp_dict,
        }
    ]
    assert select_effective_stage2_representatives(rows_split_only, max_lineages=2) == []

    rows_ab = rows_a_only + [
        {
            "id": "agent-000100",
            "agent_order": 100,
            "generation": 6,
            "cell_count": 3,
            "genome_hash": "hash_one_nonzero",
            "genome": g_one_dict,
            "interpreter_genome": interp_dict,
        }
    ]
    selected = select_effective_stage2_representatives(rows_ab, max_lineages=2)
    assert len(selected) == 1
    assert selected[0]["genome_hash"] == "hash_one_nonzero"
    assert selected[0]["byproduct_edge_count"] == 1
    # Must resolve back to original unstripped genome dict for Stage-2 execution
    assert selected[0]["genome"] == g_one_dict
    assert len(selected[0]["genome"]["connections"]) == 15


def test_provenance_tracking_and_functional_chemotaxis_probe():
    g_zero = zero_wired_founder_25in()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    interp_dict = interp.to_dict()

    # Step 0: mutate (23, 34) to -2.0 on child-1 (no structural mutation)
    g1 = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=g_zero.nodes,
        connections=tuple(
            ConnectionGene(c.source, c.target, -2.0 if (c.source, c.target) == (23, 34) else c.weight)
            for c in g_zero.connections
        ),
        output_ids=g_zero.output_ids,
    )

    # Step 1: manual split_connection specifically on (23, 34) -> child-2
    idx_23_34 = next(
        i for i, c in enumerate(g1.connections) if (c.source, c.target) == (23, 34)
    )
    # Find deterministic RNG seed whose integers(len(g1.connections)) == idx_23_34
    split_rng = None
    for s in range(1000):
        cand = np.random.default_rng(s)
        if int(cand.integers(len(g1.connections))) == idx_23_34:
            split_rng = np.random.default_rng(s)
            break
    assert split_rng is not None
    g2, split_rec = g1.split_connection(split_rng)
    assert (split_rec.removed.source, split_rec.removed.target) == (23, 34)
    split_sm = {
        "operation": "split",
        "applied": True,
        "before": {"hidden": 1, "connections": 15},
        "after": {"hidden": 2, "connections": 16},
        "reason": None,
        "change": asdict(split_rec),
    }

    # Step 2: manual add_connection recreating (23, 34) with weight=+1.5 -> child-3
    # Build exact candidate order via CPPNGenome.add_connection or directly verify through record
    g3 = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=g2.nodes,
        connections=(*g2.connections, ConnectionGene(23, 34, 1.5)),
        output_ids=g2.output_ids,
    )
    add_sm = {
        "operation": "add",
        "applied": True,
        "before": {"hidden": 2, "connections": 16},
        "after": {"hidden": 2, "connections": 17},
        "reason": None,
        "change": {"source": 23, "target": 34, "weight": 1.5},
    }

    lineage_rows = [
        {"id": "agent-000000", "agent_order": 0, "parent_agent_id": None, "generation": 0},
        {"id": "agent-000001", "agent_order": 1, "parent_agent_id": "agent-000000", "generation": 1},
        {"id": "agent-000002", "agent_order": 2, "parent_agent_id": "agent-000001", "generation": 2},
        {"id": "agent-000003", "agent_order": 3, "parent_agent_id": "agent-000002", "generation": 3},
    ]
    events_lifecycle = [
        {
            "event": "agent_birth",
            "status": "born",
            "parent_agent_id": "agent-000000",
            "child_agent_id": "agent-000001",
            "structural_mutation": {"operation": "none", "applied": False, "change": None},
        },
        {
            "event": "agent_birth",
            "status": "born",
            "parent_agent_id": "agent-000001",
            "child_agent_id": "agent-000002",
            "structural_mutation": split_sm,
        },
        {
            "event": "agent_birth",
            "status": "born",
            "parent_agent_id": "agent-000002",
            "child_agent_id": "agent-000003",
            "structural_mutation": add_sm,
        },
    ]
    prov_by_agent = build_lineage_edge_provenance(
        lineage_rows=lineage_rows,
        events_lifecycle=events_lifecycle,
        founder_genome=g_zero.to_dict(),
    )

    # Check child-1 (direct negative seeded edge)
    a1 = audit_effective_byproduct_wiring(
        g1.to_dict(), interp_dict, lineage_provenance=prov_by_agent["agent-000001"]
    )
    assert a1["seeded_repro_edge_states"] == {"23->34": "negative", "24->35": "zero"}
    assert a1["seeded_bud_edge_states"] == {"23->30": "zero", "24->31": "zero"}
    assert a1["seeded_edge_provenance"]["23->34"] == "seeded"
    assert a1["effective_byproduct_edge_count"] == 1
    assert a1["effective_seeded_descendant_edge_count"] == 1
    assert a1["effective_de_novo_edge_count"] == 0

    # Check child-2 (split of 23->34: direct edge is 'absent', split descendant is 'seeded')
    a2 = audit_effective_byproduct_wiring(
        g2.to_dict(), interp_dict, lineage_provenance=prov_by_agent["agent-000002"]
    )
    assert a2["seeded_repro_edge_states"]["23->34"] == "absent"
    assert a2["seeded_edge_provenance"]["23->34"] is None
    assert a2["effective_byproduct_sensing_reach"] is True
    assert a2["effective_byproduct_edge_count"] == 1
    assert a2["effective_seeded_descendant_edge_count"] == 1
    assert a2["effective_seeded_split_descendant_edge_count"] == 1
    assert a2["effective_de_novo_edge_count"] == 0
    assert a2["effective_seeded_origin_reach"] is True
    assert a2["effective_de_novo_origin_reach"] is False

    # Check child-3 (recreated 23->34 via add_connection must be classified as 'de_novo')
    a3 = audit_effective_byproduct_wiring(
        g3.to_dict(), interp_dict, lineage_provenance=prov_by_agent["agent-000003"]
    )
    assert a3["seeded_repro_edge_states"]["23->34"] == "positive"
    assert a3["seeded_edge_provenance"]["23->34"] == "de_novo"
    assert a3["effective_byproduct_edge_count"] == 2
    assert a3["effective_seeded_descendant_edge_count"] == 1
    assert a3["effective_de_novo_edge_count"] == 1
    assert a3["effective_recreated_seeded_coord_de_novo_count"] == 1
    assert a3["effective_seeded_origin_reach"] is True
    assert a3["effective_de_novo_origin_reach"] is True

    # Direct single-step helper consistency check
    p_step = apply_structural_mutation_to_provenance(
        prov_by_agent["agent-000001"], split_sm
    )
    assert p_step == prov_by_agent["agent-000002"]

    # Functional chemotaxis probe tests
    # 1) Unmutated zero_wired founder -> exact 0.0
    p_zero = probe_functional_chemotaxis(g_zero, interp)
    assert p_zero["repro_alignment"] == pytest.approx(0.0, abs=1e-12)
    assert p_zero["bud_alignment"] == pytest.approx(0.0, abs=1e-12)
    assert p_zero["measured_steps"] == 80

    # 2) Hand-built plume-avoiding genome -> repro < -0.5, bud == 0.0
    p_hand = probe_functional_chemotaxis(handbuilt_plume_avoiding_genome(), interp)
    assert p_hand["repro_alignment"] < -0.5
    assert p_hand["bud_alignment"] == pytest.approx(0.0, abs=1e-12)

    # 3) State-only-mediated synthetic genome (23->state[0], 24->state[1]; no direct 23/24->34/35)
    base = minimal_hinged_bending_founder_25in()
    g_state_med = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=base.nodes,
        connections=base.connections
        + (
            ConnectionGene(23, 25, -4.0),
            ConnectionGene(24, 26, -4.0),
        ),
        output_ids=base.output_ids,
    )
    p_med = probe_functional_chemotaxis(g_state_med, interp)
    assert abs(p_med["repro_alignment"]) > 0.1
    assert p_med["repro_alignment"] < -0.1

    # 4) Catches w=-6 into gaussian node 34 (signed weight looks negative, functional steering is NOT down-gradient!)
    g_gauss = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=tuple(
            NodeGene(n.id, "gaussian" if n.id == 34 else n.activation, 0.0 if n.id == 34 else n.bias)
            for n in base.nodes
        ),
        connections=tuple(c for c in base.connections if c.target != 34)
        + (ConnectionGene(23, 34, -6.0),),
        output_ids=base.output_ids,
    )
    p_gauss = probe_functional_chemotaxis(g_gauss, interp)
    assert p_gauss["repro_alignment"] == pytest.approx(0.0, abs=1e-12)

    # 5) Separates bud vs reproduce steering cleanly
    g_bud_only = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=base.nodes,
        connections=base.connections
        + (
            ConnectionGene(23, 30, -6.0),
            ConnectionGene(24, 31, -6.0),
        ),
        output_ids=base.output_ids,
    )
    p_bud = probe_functional_chemotaxis(g_bud_only, interp)
    assert p_bud["bud_alignment"] < -0.5
    assert p_bud["repro_alignment"] == pytest.approx(0.0, abs=1e-12)

    # 6) Zero-vector guard records zero-vector steps with 0.0 alignment
    g_zero_vec = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=tuple(
            NodeGene(n.id, "identity" if n.id in (34, 35) else n.activation, 0.0 if n.id in (34, 35) else n.bias)
            for n in base.nodes
        ),
        connections=tuple(c for c in base.connections if c.target not in (34, 35)),
        output_ids=base.output_ids,
    )
    p_zvec = probe_functional_chemotaxis(g_zero_vec, interp)
    assert p_zvec["repro_alignment"] == 0.0
    assert p_zvec["repro_zero_vector_steps"] == 80


def test_stage2_inline_and_parallel_workers_metadata_and_remapped_interpreter(
    tmp_path: Path,
):
    cfg = LowKickOlfactionConfig(
        stage2_steps=100,
        stage2_timeout_seconds=60.0,
    )
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    # Remap P0.reproduce from (8, 9, 10) -> (8, 11, 12) and wire 23/24 to nodes 36/37
    remapped_interp = g_def.with_profile_slots(0, reproduce=(8, 11, 12))
    base = minimal_hinged_bending_founder_25in()
    g_remapped = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=tuple(
            NodeGene(
                n.id,
                n.activation,
                1.0 if n.id == 38 else (0.05 if n.id in (36, 37) else n.bias),
            )
            for n in base.nodes
        ),
        connections=base.connections
        + (
            ConnectionGene(2, 36, 1.0),
            ConnectionGene(3, 37, 1.0),
            ConnectionGene(23, 36, -6.0),
            ConnectionGene(24, 37, -6.0),
        ),
        output_ids=base.output_ids,
    )

    def _build_items(root: Path) -> list[dict]:
        items: list[dict] = []
        specs = (
            ("handbuilt_default", handbuilt_plume_avoiding_genome(), g_def),
            ("remapped_repro", g_remapped, remapped_interp),
        )
        for label, g_obj, i_obj in specs:
            for pname, pfill, penergy in cfg.stage2_perturbations:
                for zbp in (False, True):
                    tag = "off" if zbp else "on"
                    items.append(
                        {
                            "kind": "stage2",
                            "task_key": f"S2:{label}:{pname}:{tag}",
                            "rep_id": label,
                            "perturbation_name": pname,
                            "resource_initial_fill": float(pfill),
                            "initial_energy": float(penergy),
                            "zero_byproduct_inputs": zbp,
                            "arm_out_dir": str(root / label / f"{pname}_{tag}"),
                            "label": label,
                            "genome": g_obj.to_dict(),
                            "interpreter_genome": i_obj.to_dict(),
                        }
                    )
        return items

    res_w1, t_w1 = _execute_stage2_arms_parallel(
        stage2_items=_build_items(tmp_path / "w1"),
        cfg=cfg,
        assay_workers=1,
    )
    res_w2, t_w2 = _execute_stage2_arms_parallel(
        stage2_items=_build_items(tmp_path / "w2"),
        cfg=cfg,
        assay_workers=2,
    )
    assert len(t_w1) == 12
    assert len(t_w2) == 12

    # Deterministic parity between inline (workers=1) and Job Object parallel (workers=2)
    for k in sorted(res_w1.keys()):
        d1 = {kk: vv for kk, vv in res_w1[k].items() if kk != "out_dir"}
        d2 = {kk: vv for kk, vv in res_w2[k].items() if kk != "out_dir"}
        assert d1 == d2
        assert d1["status"] == "completed"

    # Verify exact metadata.json on BOTH workers=1 and workers=2 outputs
    expected_sf = asdict(cfg.soil_fertility_config)
    for res_map in (res_w1, res_w2):
        for label, expected_interp in (
            ("handbuilt_default", g_def),
            ("remapped_repro", remapped_interp),
        ):
            traj_keys = set()
            for pname, _, _ in cfg.stage2_perturbations:
                arm_on = res_map[f"S2:{label}:{pname}:on"]
                arm_off = res_map[f"S2:{label}:{pname}:off"]
                traj_keys.add((arm_on["trajectory_hash"], arm_off["trajectory_hash"]))
                for arm, exp_zbp in ((arm_on, False), (arm_off, True)):
                    meta = json.loads(
                        (Path(arm["out_dir"]) / "metadata.json").read_text(encoding="utf-8")
                    )
                    assert meta["separation_config"]["speed"] == pytest.approx(0.80)
                    assert meta["death_config"]["max_age"] == 100
                    assert meta["resource_config"]["soil_fertility"] == expected_sf
                    assert meta["zero_byproduct_inputs"] is exp_zbp
                    assert meta["mutation_config"] is None
                    assert meta["structural_mutation_config"] is None
                    assert meta["interpreter_genome"] == expected_interp.to_dict()
                    ok_m, m_reasons = verify_run_metadata(
                        Path(arm["out_dir"]) / "metadata.json",
                        expected_cfg=cfg,
                        expected_zero_byproduct_inputs=exp_zbp,
                        expected_founder_kind=f"stage2_representative:{label}",
                        expect_mutations=False,
                    )
                    assert ok_m is True, m_reasons
            assert len(traj_keys) == 3

    # Negative check: wrong expected separation_config.speed fails verify_run_metadata on Stage-2 arm
    sample_meta_p = Path(res_w1["S2:handbuilt_default:baseline:on"]["out_dir"]) / "metadata.json"
    wrong_cfg = LowKickOlfactionConfig(
        separation_config=SeparationConfig(distance=1.5, speed=0.35)
    )
    ok_wrong, wrong_reasons = verify_run_metadata(
        sample_meta_p,
        expected_cfg=wrong_cfg,
        expected_zero_byproduct_inputs=False,
        expected_founder_kind="stage2_representative:handbuilt_default",
        expect_mutations=False,
    )
    assert ok_wrong is False
    assert any("separation_config" in r for r in wrong_reasons)


def test_part_a_soil_speed080_metadata_directional_and_parity(tmp_path: Path):
    cfg = LowKickOlfactionConfig(part_a_steps=160)
    part_a_out = tmp_path / "part_a"
    part_a = run_part_a_mechanism_proof(cfg=cfg, out_dir=part_a_out)

    assert part_a["passed"] is True
    assert part_a["flag_integrity_parity"]["passed"] is True
    assert part_a["flag_integrity_parity"]["events_equal"] is True
    assert part_a["flag_integrity_parity"]["lineage_equal"] is True
    assert part_a["flag_integrity_parity"]["cells_equal"] is True
    assert part_a["flag_integrity_parity"]["bonds_equal"] is True
    assert part_a["flag_integrity_parity"]["non_byproduct_balance_equal"] is True

    r_on = part_a["runs"]["part_a_plume_on"]
    r_ab = part_a["runs"]["part_a_plume_ablated"]
    assert r_on["cumulative_intake"] > r_ab["cumulative_intake"]
    assert r_on["agent_births"] > r_ab["agent_births"]
    assert part_a["gradient_alignment"]["part_a_plume_on"]["mean_interior_dot"] < 0.0
    assert (
        part_a["gradient_alignment"]["part_a_plume_on"]["mean_interior_dot"]
        < part_a["gradient_alignment"]["part_a_plume_ablated"]["mean_interior_dot"]
    )

    expected_sf = asdict(cfg.soil_fertility_config)
    for arm_name, exp_zbp in (
        ("part_a_plume_on", False),
        ("part_a_plume_ablated", True),
        ("part_a_no_excretion", False),
    ):
        meta = json.loads(
            (part_a_out / arm_name / "metadata.json").read_text(encoding="utf-8")
        )
        assert meta["separation_config"]["speed"] == pytest.approx(0.80)
        assert meta["death_config"]["max_age"] == 100
        assert meta["resource_config"]["soil_fertility"] == expected_sf
        assert meta["zero_byproduct_inputs"] is exp_zbp
        assert meta["mutation_config"] is None
        assert meta["structural_mutation_config"] is None


def test_smoke_3cond_2seed_holdout_parallel_parity_analyze_only_and_real_pipeline_gates(
    tmp_path: Path,
):
    cfg = LowKickOlfactionConfig(
        evolution_steps=40,
        seeds=(0, 1),
        timeout_seconds=120.0,
        part_a_steps=160,
        stage2_steps=20,
        stage2_timeout_seconds=60.0,
        assay_steps=16,
        assay_min_post_dev_steps=6,
        assay_max_cells=8,
        rarefaction_depth=2,
    )
    suite_dir = tmp_path / "smoke_suite"
    summary = run_lowkick_olfaction_suite(
        cfg=cfg, out_dir=suite_dir, pilot=False, assay_workers=6
    )
    assert summary["acceptance"]["passed"] is True
    assert summary["part_a"]["passed"] is True
    assert summary["acceptance"]["expected_runs"] == 6
    assert summary["acceptance"]["verified_runs"] == 6
    assert (suite_dir / "part_a" / "part_a_mechanism.png").is_file()
    assert (suite_dir / "lowkick_olfaction_comparison.png").is_file()
    assert (suite_dir / "README.md").is_file()
    for cond in LOWKICK_OLFACTION_CONDITIONS:
        cd = summary["conditions"][cond.name]
        assert cd["verified_runs"] == 2
        for r in cd["per_seed_runs"]:
            assert r["cumulative_intake_b"] == 0.0
            assert r["maintenance_accounting_passed"] is True
            assert r["max_cells_cap_hit_rate"] is not None
            assert isinstance(r["cell_limit_rejections"], int)

    # Holdout summary excludes seed 0 cleanly (here seed [1])
    hs = summary["holdout_summary"]
    assert hs["holdout_seeds"] == [1]
    assert set(hs["conditions"].keys()) == {c.name for c in LOWKICK_OLFACTION_CONDITIONS}
    for cond in LOWKICK_OLFACTION_CONDITIONS:
        assert hs["conditions"][cond.name]["verified_runs"] == 1
    assert set(hs["stage2_summary"]["by_condition"].keys()) == set(STAGE2_ELIGIBLE_CONDITIONS)
    assert hs["functional_chemotaxis_summary"]["paired_surviving_seeds"] <= 1
    readme_text = (suite_dir / "README.md").read_text(encoding="utf-8")
    assert "Holdout Seeds" in readme_text

    # Non-empty output directory raises FileExistsError
    with pytest.raises(FileExistsError):
        run_lowkick_olfaction_suite(
            cfg=cfg, out_dir=suite_dir, pilot=False, assay_workers=1
        )
    with pytest.raises(FileExistsError):
        analyze_lowkick_olfaction_suite(
            suite_dir=suite_dir, analysis_out_dir=suite_dir, assay_workers=1
        )

    # Exact parity between workers=1 and workers=2 via --analyze-only
    out_w1 = tmp_path / "re_w1"
    out_w2 = tmp_path / "re_w2"
    rc1 = slice4_main(
        [
            "--out-dir",
            str(suite_dir),
            "--analyze-only",
            "--analysis-out-dir",
            str(out_w1),
            "--assay-workers",
            "1",
        ]
    )
    rc2 = slice4_main(
        [
            "--out-dir",
            str(suite_dir),
            "--analyze-only",
            "--analysis-out-dir",
            str(out_w2),
            "--assay-workers",
            "2",
        ]
    )
    assert rc1 == 0
    assert rc2 == 0
    sum_w1 = json.loads((out_w1 / "suite_summary.json").read_text(encoding="utf-8"))
    sum_w2 = json.loads((out_w2 / "suite_summary.json").read_text(encoding="utf-8"))
    assert sum_w1["acceptance"] == sum_w2["acceptance"]
    assert sum_w1["conditions"] == sum_w2["conditions"]
    assert sum_w1["stage2_summary"] == sum_w2["stage2_summary"]
    assert sum_w1["functional_chemotaxis_summary"] == sum_w2["functional_chemotaxis_summary"]
    assert sum_w1["holdout_summary"] == sum_w2["holdout_summary"]
    assert json.loads(
        (out_w1 / "developmental_assays.json").read_text(encoding="utf-8")
    ) == json.loads(
        (out_w2 / "developmental_assays.json").read_text(encoding="utf-8")
    )

    # Real-pipeline Stage-0 pilot gates (metadata, saturation > 0.05, missing series, ON/ablated divergence)
    pilot_cfg = LowKickOlfactionConfig(
        evolution_steps=40,
        seeds=(0, 1, 2, 3, 4, 5),
        timeout_seconds=120.0,
        part_a_steps=160,
        stage2_steps=20,
        stage2_timeout_seconds=60.0,
        assay_steps=16,
        assay_min_post_dev_steps=6,
        assay_max_cells=8,
        rarefaction_depth=2,
    )
    pilot_dir = tmp_path / "pilot_smoke"
    pilot_sum = run_lowkick_olfaction_suite(
        cfg=pilot_cfg, out_dir=pilot_dir, pilot=True, assay_workers=6
    )
    assert pilot_sum["acceptance"]["passed"] is True
    assert pilot_sum["acceptance"]["expected_runs"] == 2
    assert set(pilot_sum["conditions"].keys()) == set(PILOT_CONDITION_NAMES)
    assert pilot_sum["pilot_gate"] is not None
    # Dynamic Option 2 multipliers check: 3 cond x 6 seeds = 18 runs, 2 Stage-2 cond x 6 x 2 x 3 x 2 = 144 arms
    pg = pilot_sum["pilot_gate"]
    assert pg["pilot_part_b_runs"] == 2
    assert pg["full_suite_runs"] == 18
    assert pg["n_stage2_conditions_full"] == 2
    assert pg["max_stage2_arms_full_suite"] == 144

    # Metadata gate 1: wrong kick_speed in Part B metadata.json fails acceptance & excludes from verified_keys
    bad_speed_dir = tmp_path / "bad_speed"
    shutil.copytree(pilot_dir, bad_speed_dir)
    meta_p = bad_speed_dir / "runs" / "soil_zero_wired_on" / "seed_0" / "metadata.json"
    meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_doc["separation_config"]["speed"] = 0.35
    meta_p.write_text(json.dumps(meta_doc), encoding="utf-8")
    sum_bad_speed = analyze_lowkick_olfaction_suite(
        suite_dir=bad_speed_dir,
        analysis_out_dir=tmp_path / "bad_speed_out",
        assay_workers=6,
    )
    assert sum_bad_speed["acceptance"]["passed"] is False
    assert ["soil_zero_wired_on", 0] not in sum_bad_speed["acceptance"]["verified_keys"]
    assert sum_bad_speed["acceptance"]["verified_runs"] == 1

    # Metadata gate 2: wrong structural_mutation_config fails acceptance & excludes from verified_keys
    bad_sm_dir = tmp_path / "bad_sm"
    shutil.copytree(pilot_dir, bad_sm_dir)
    meta_p2 = bad_sm_dir / "runs" / "soil_zero_wired_ablated" / "seed_0" / "metadata.json"
    meta_doc2 = json.loads(meta_p2.read_text(encoding="utf-8"))
    meta_doc2["structural_mutation_config"]["add_weight_range"] = 1.0
    meta_p2.write_text(json.dumps(meta_doc2), encoding="utf-8")
    sum_bad_sm = analyze_lowkick_olfaction_suite(
        suite_dir=bad_sm_dir,
        analysis_out_dir=tmp_path / "bad_sm_out",
        assay_workers=6,
    )
    assert sum_bad_sm["acceptance"]["passed"] is False
    assert ["soil_zero_wired_ablated", 0] not in sum_bad_sm["acceptance"]["verified_keys"]
    assert sum_bad_sm["acceptance"]["verified_runs"] == 1

    # Saturation gate 1: max_cells_cap_hit_rate > 0.05 fails pilot gate (while production acceptance still passes)
    sat_dir = tmp_path / "pilot_saturated"
    shutil.copytree(pilot_dir, sat_dir)
    m_path = sat_dir / "runs" / "soil_zero_wired_on" / "seed_0" / "metrics.csv"
    with m_path.open("r", encoding="utf-8", newline="") as fh:
        rows_csv = list(csv.DictReader(fh))
        fieldnames = list(rows_csv[0].keys())
    for idx in range(min(len(rows_csv), 10)):
        rows_csv[idx]["cells"] = str(float(pilot_cfg.max_cells))
    with m_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_csv)
    sum_sat = analyze_lowkick_olfaction_suite(
        suite_dir=sat_dir,
        analysis_out_dir=tmp_path / "pilot_saturated_out",
        assay_workers=6,
    )
    assert sum_sat["acceptance"]["passed"] is True
    assert sum_sat["pilot_gate"]["passed"] is False
    assert any("max_cells_cap_hit_rate" in r for r in sum_sat["pilot_gate"]["reasons"])

    # Saturation gate 2: empty/missing cells series fails pilot gate
    empty_dir = tmp_path / "pilot_empty_metrics"
    shutil.copytree(pilot_dir, empty_dir)
    m_path2 = empty_dir / "runs" / "soil_zero_wired_ablated" / "seed_0" / "metrics.csv"
    with m_path2.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
    sum_empty = analyze_lowkick_olfaction_suite(
        suite_dir=empty_dir,
        analysis_out_dir=tmp_path / "pilot_empty_out",
        assay_workers=6,
    )
    assert sum_empty["pilot_gate"]["passed"] is False
    assert any("max_cells_cap_hit_rate" in r for r in sum_empty["pilot_gate"]["reasons"])

    # Divergence gate: identical ON vs ablated seed-0 trajectories fail pilot gate
    nodiv_dir = tmp_path / "pilot_no_div"
    shutil.copytree(pilot_dir, nodiv_dir)
    src_on = nodiv_dir / "runs" / "soil_zero_wired_on" / "seed_0"
    dst_ab = nodiv_dir / "runs" / "soil_zero_wired_ablated" / "seed_0"
    shutil.rmtree(dst_ab)
    shutil.copytree(src_on, dst_ab)
    # Fix metadata & run_record condition/zero_byproduct_inputs so acceptance passes, isolating divergence check
    ab_meta_p = dst_ab / "metadata.json"
    ab_meta = json.loads(ab_meta_p.read_text(encoding="utf-8"))
    ab_meta["condition"] = "soil_zero_wired_ablated"
    ab_meta["zero_byproduct_inputs"] = True
    ab_meta_p.write_text(json.dumps(ab_meta), encoding="utf-8")
    ab_rr_p = dst_ab / "run_record.json"
    ab_rr = json.loads(ab_rr_p.read_text(encoding="utf-8"))
    ab_rr["condition"] = "soil_zero_wired_ablated"
    ab_rr_p.write_text(json.dumps(ab_rr), encoding="utf-8")
    sum_nodiv = analyze_lowkick_olfaction_suite(
        suite_dir=nodiv_dir,
        analysis_out_dir=tmp_path / "pilot_no_div_out",
        assay_workers=6,
    )
    assert sum_nodiv["acceptance"]["passed"] is True
    assert sum_nodiv["pilot_gate"]["passed"] is False
    assert any("diverge" in r for r in sum_nodiv["pilot_gate"]["reasons"])
