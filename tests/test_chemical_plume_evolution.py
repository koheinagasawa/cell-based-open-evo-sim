"""Deterministic tests for Strategy D Ecology Track Slice 3 (chemical plume olfaction)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle import chemical_plume_evolution as slice3
from experiments.shared_lifecycle.bending_ecology_evolution import (
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.chemical_plume_evolution import (
    CHEMICAL_PLUME_CONDITIONS,
    ChemicalPlumeEvolutionConfig,
    analyze_chemical_plume_suite,
    classify_stage2_ablation,
    evaluate_pilot_gate,
    evaluate_suite_acceptance,
    handbuilt_plume_avoiding_genome,
    main as slice3_main,
    minimal_hinged_bending_founder_25in,
    run_chemical_plume_suite,
    run_dual_tank_assay_for_pair,
    run_part_a_mechanism_proof,
    run_stage2_ablation_for_representative,
    select_stage2_representatives,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import (
    BYPRODUCT_INPUT_SIZE,
    ByproductConfig,
    CapabilityCostConfig,
    SharedLifecycleWorld,
)


def test_config_defaults_roundtrip_and_validation():
    cfg = ChemicalPlumeEvolutionConfig()
    # Inherited Slice 2 verified defaults
    assert cfg.capability_cost == CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)
    assert cfg.dt == 0.005
    assert cfg.repulsion_stiffness == pytest.approx(200.0)
    assert cfg.max_overlap == pytest.approx(0.45)
    assert cfg.max_cells == 128
    assert cfg.structural_mutation_config == StructuralMutationConfig(
        split_prob=0.10,
        add_prob=0.10,
        max_hidden=12,
        max_connections=36,
        add_weight_range=1.0,
    )
    assert cfg.evo_width == 9
    assert cfg.evo_height == 9
    assert cfg.evo_cell_size == pytest.approx(1.2)
    assert cfg.evo_capacity == pytest.approx(5.0)
    assert cfg.evo_regen_per_interval == pytest.approx(0.40)
    assert cfg.evo_initial_energy == pytest.approx(5.5)
    assert cfg.evo_energy_max == pytest.approx(8.5)
    assert cfg.evo_bond_energy_transfer_rate == pytest.approx(0.25)
    assert cfg.evo_max_age == 80
    assert cfg.evolution_steps == 2000
    assert cfg.seeds == (0, 1, 2, 3, 4, 5)
    assert cfg.assay_min_post_dev_steps == 50
    assert cfg.assay_reproduce_min_energy == pytest.approx(1e9)
    assert cfg.assay_tank_b_grid_size == 95
    assert cfg.assay_tank_b_max_age is None

    # Slice 3 plume & Stage-2 defaults
    assert cfg.byproduct_capacity == pytest.approx(3.0)
    assert cfg.byproduct_initial_fill == pytest.approx(0.0)
    assert cfg.byproduct_excretion_fraction == pytest.approx(0.50)
    assert cfg.byproduct_diffusion_rate == pytest.approx(0.15)
    assert cfg.byproduct_decay_rate == pytest.approx(0.10)
    assert cfg.part_a_steps == 500
    assert cfg.stage2_steps == 500
    assert cfg.stage2_timeout_seconds == pytest.approx(120.0)
    assert cfg.stage2_max_lineages_per_run == 2
    assert cfg.stage2_rel_threshold == pytest.approx(0.10)
    assert cfg.stage2_abs_threshold == pytest.approx(50.0)
    assert cfg.stage2_perturbations == (
        ("baseline", 1.0, 5.5),
        ("lower_stock", 0.8, 5.5),
        ("higher_energy", 1.0, 7.0),
    )

    # Roundtrip preserves stage2_perturbations as a tuple of (str, float, float) tuples.
    rebuilt = ChemicalPlumeEvolutionConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg
    assert isinstance(rebuilt.stage2_perturbations, tuple)
    assert all(isinstance(p, tuple) and len(p) == 3 for p in rebuilt.stage2_perturbations)
    assert all(
        isinstance(p[0], str) and isinstance(p[1], float) and isinstance(p[2], float)
        for p in rebuilt.stage2_perturbations
    )
    assert len(CHEMICAL_PLUME_CONDITIONS) == 3

    # Resource configs include byproduct cleanly.
    res_evo = cfg.make_evo_resource_config()
    assert res_evo.byproduct == ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)
    res_evo_low = cfg.make_evo_resource_config(
        excretion_fraction=0.0, resource_initial_fill=0.8
    )
    assert res_evo_low.initial_fill == pytest.approx(0.8)
    assert res_evo_low.byproduct is not None
    assert res_evo_low.byproduct.excretion_fraction == pytest.approx(0.0)
    res_a = cfg.make_tank_a_resource_config()
    assert res_a.byproduct == ByproductConfig(0.0, 0.0, 0.0, 0.0, 0.0)
    res_b = cfg.make_tank_b_resource_config()
    assert res_b.byproduct == ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)

    # Validation checks
    with pytest.raises(ValueError, match="stage2_perturbations"):
        ChemicalPlumeEvolutionConfig(stage2_perturbations=())
    with pytest.raises(ValueError, match="stage2_perturbations"):
        ChemicalPlumeEvolutionConfig(
            stage2_perturbations=(("dup", 1.0, 5.5), ("dup", 0.8, 5.5))
        )
    with pytest.raises(ValueError, match="stage2_perturbations"):
        ChemicalPlumeEvolutionConfig(
            stage2_perturbations=(("too_high_energy", 1.0, 99.0),)
        )


def test_founder_25in_trajectory_parity_with_22in_founder():
    g22 = minimal_hinged_bending_founder_genome()
    g25 = minimal_hinged_bending_founder_25in()
    assert g25.input_size == BYPRODUCT_INPUT_SIZE == 25
    assert g25.output_size == 15
    assert g25.output_ids == tuple(range(25, 40))
    assert len(g25.nodes) == len(g22.nodes)
    assert len(g25.connections) == len(g22.connections)

    cfg = ChemicalPlumeEvolutionConfig(evolution_steps=30)
    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    phys_cfg = cfg.make_rft_physics_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    w22 = SharedLifecycleWorld(
        g22.copy(),
        seed=0,
        physics_dt=phys_cfg.dt,
        physics_config=phys_cfg,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        max_control_intervals=30,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        byproduct_sensing=False,
        tissue_bending=True,
        interpreter_genome=interp,
    )
    w25 = SharedLifecycleWorld(
        g25.copy(),
        seed=0,
        physics_dt=phys_cfg.dt,
        physics_config=phys_cfg,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        max_control_intervals=30,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        byproduct_sensing=True,
        tissue_bending=True,
        interpreter_genome=interp,
    )
    for _ in range(25):
        w22.step()
        w25.step()

    snap22 = w22.snapshot()
    snap25 = w25.snapshot()
    assert snap25["cells"] == snap22["cells"]
    assert snap25["bonds"] == snap22["bonds"]
    assert [
        {k: v for k, v in ev.items() if k != "genome_hash"} for ev in w25.events
    ] == [
        {k: v for k, v in ev.items() if k != "genome_hash"} for ev in w22.events
    ]
    assert [
        {k: v for k, v in row.items() if k != "genome_hash"}
        for row in w25.agent_lineage
    ] == [
        {k: v for k, v in row.items() if k != "genome_hash"}
        for row in w22.agent_lineage
    ]


def test_handbuilt_plume_avoiding_interior_gradient_and_part_a_parity(tmp_path: Path):
    cfg = ChemicalPlumeEvolutionConfig(part_a_steps=160)
    g_hand = handbuilt_plume_avoiding_genome()
    assert g_hand.input_size == 25
    assert g_hand.output_size == 15

    # Single-step interior +x, +y chemical gradient test:
    # ON must steer down-gradient (offset · chem_grad < 0), while ablated steers up-gradient (> 0).
    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
    death_cfg = cfg.make_evo_death_config()
    phys_cfg = cfg.make_rft_physics_config()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    dots: dict[bool, float] = {}
    for zero_bp in (False, True):
        w = SharedLifecycleWorld(
            g_hand.copy(),
            seed=0,
            physics_dt=phys_cfg.dt,
            physics_config=phys_cfg,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            initial_energy=cfg.evo_initial_energy,
            energy_max=cfg.evo_energy_max,
            max_cells=cfg.max_cells,
            max_control_intervals=10,
            bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
            environment_sensing=True,
            byproduct_sensing=True,
            zero_byproduct_inputs=zero_bp,
            tissue_bending=True,
            interpreter_genome=interp,
        )
        assert w.resource_grid is not None
        assert w.resource_grid.byproduct_amounts is not None
        # Center tile (4, 4) at (0.0, 0.0): impose strong +x, +y byproduct gradient.
        assert w.resource_grid.tile_index((0.0, 0.0)) == (4, 4)
        w.resource_grid.byproduct_amounts[4, 4] = 1.2
        w.resource_grid.byproduct_amounts[4, 5] = 2.7  # right higher
        w.resource_grid.byproduct_amounts[4, 3] = 0.3  # left lower -> gx > 0
        w.resource_grid.byproduct_amounts[5, 4] = 2.7  # up higher
        w.resource_grid.byproduct_amounts[3, 4] = 0.3  # down lower -> gy > 0
        _, gx, gy = w.resource_grid.sense_local(
            (0.0, 0.0), metabolism_type=1, boundary="reflect"
        )
        assert gx > 0.0 and gy > 0.0
        w.step()
        reserved = [
            ev
            for ev in w.events
            if ev.get("event") == "agent_birth" and ev.get("status") == "reserved"
        ]
        assert len(reserved) == 1
        off = reserved[0]["offset"]
        dots[zero_bp] = float(off[0] * gx + off[1] * gy)

    assert dots[False] < 0.0
    assert dots[True] > 0.0

    # Run Part A mechanism proof (abbreviated 160 steps for fast test) and verify exact
    # flag-integrity parity (part_a_plume_ablated == part_a_no_excretion) and directional gate.
    part_a_out = tmp_path / "part_a"
    part_a = run_part_a_mechanism_proof(cfg=cfg, out_dir=part_a_out)
    assert part_a["flag_integrity_parity"]["passed"] is True
    assert part_a["flag_integrity_parity"]["events_equal"] is True
    assert part_a["flag_integrity_parity"]["lineage_equal"] is True
    assert part_a["flag_integrity_parity"]["cells_equal"] is True
    assert part_a["flag_integrity_parity"]["bonds_equal"] is True
    assert part_a["flag_integrity_parity"]["non_byproduct_balance_equal"] is True
    assert part_a["gradient_alignment"]["part_a_plume_on"]["interior_reserved_samples"] > 0
    assert part_a["gradient_alignment"]["part_a_plume_on"]["mean_interior_dot"] < 0.0
    assert (
        part_a["gradient_alignment"]["part_a_plume_on"]["mean_interior_dot"]
        < part_a["gradient_alignment"]["part_a_plume_ablated"]["mean_interior_dot"]
    )
    assert part_a["runs"]["part_a_plume_on"]["cumulative_intake_b"] == 0.0
    assert part_a["runs"]["part_a_plume_on"]["replay_exact_match"] is True
    assert (part_a_out / "part_a_mechanism.png").is_file()


def test_tank_b_condition_matched_zero_byproduct_inputs_and_cache_keys():
    cfg = ChemicalPlumeEvolutionConfig(
        evolution_steps=20,
        seeds=(0,),
        assay_steps=45,
        assay_min_post_dev_steps=15,
        assay_max_cells=16,
    )
    # 25-input 3-cell founder + direct byproduct concentration (input 22) -> bend (node 39).
    # In Tank B, excretion populates byproduct locally -> zero_byproduct_inputs=False bends,
    # whereas zero_byproduct_inputs=True sees 0.0 on input 22 and has 0.0 bend.
    base = minimal_hinged_bending_founder_25in()
    g_bp_bend = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=base.nodes,
        connections=base.connections + (ConnectionGene(22, 39, 8.0),),
        output_ids=base.output_ids,
    )
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    cost_b = cfg.make_tank_b_cost_config(use_capability_cost=True)

    tank_a_cache: dict = {}
    tank_b_cache: dict = {}
    res_on = run_dual_tank_assay_for_pair(
        genome=g_bp_bend,
        interpreter_genome=g_def,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
        zero_byproduct_inputs=False,
        tank_b_cost=cost_b,
        tank_a_cache=tank_a_cache,
        tank_b_cache=tank_b_cache,
    )
    res_off = run_dual_tank_assay_for_pair(
        genome=g_bp_bend,
        interpreter_genome=g_def,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
        zero_byproduct_inputs=True,
        tank_b_cost=cost_b,
        tank_a_cache=tank_a_cache,
        tank_b_cache=tank_b_cache,
    )

    # Distinct cache keys for zero_byproduct_inputs=False vs True in BOTH Tank A and Tank B.
    assert len(tank_a_cache) == 2
    assert len(tank_b_cache) == 2
    assert res_on["zero_byproduct_inputs"] is False
    assert res_off["zero_byproduct_inputs"] is True
    assert res_on["tank_b"]["status"] == "ok"
    assert res_off["tank_b"]["status"] == "ok"
    assert res_on["tank_b"]["evolved"]["mean_abs_bend"] > 0.05
    assert res_off["tank_b"]["evolved"]["mean_abs_bend"] == pytest.approx(0.0)
    assert res_on["tank_b"]["evolved"]["reproduce_events"] == 0
    assert res_off["tank_b"]["evolved"]["reproduce_events"] == 0


def test_stage2_remapped_reproduce_interpreter_metadata_distinct_trajectories_and_all_five_labels(
    tmp_path: Path,
):
    cfg = ChemicalPlumeEvolutionConfig(
        stage2_steps=120,
        stage2_timeout_seconds=60.0,
    )
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    # Remap P0.reproduce from default (8, 9, 10) -> (8, 11, 12) so nodes (33, 36, 37)
    # drive reproduce_gate, reproduce_dx, reproduce_dy; wire inputs 23/24 to nodes 36/37.
    remapped_interp = g_def.with_profile_slots(0, reproduce=(8, 11, 12))
    base = minimal_hinged_bending_founder_25in()
    new_nodes = tuple(
        NodeGene(n.id, n.activation, 1.0 if n.id == 38 else (0.05 if n.id in (36, 37) else n.bias))
        for n in base.nodes
    )
    g_remapped = CPPNGenome(
        input_size=25,
        output_size=15,
        nodes=new_nodes,
        connections=base.connections
        + (
            ConnectionGene(2, 36, 1.0),
            ConnectionGene(3, 37, 1.0),
            ConnectionGene(23, 36, -6.0),
            ConnectionGene(24, 37, -6.0),
        ),
        output_ids=base.output_ids,
    )

    stage2_res = run_stage2_ablation_for_representative(
        genome=g_remapped,
        interpreter_genome=remapped_interp,
        cfg=cfg,
        out_dir=tmp_path / "stage2_remapped",
        label="remapped_rep",
    )
    assert len(stage2_res["perturbations"]) == 3
    traj_keys = set()
    for pname, pdoc in stage2_res["perturbations"].items():
        assert pdoc["on"]["status"] == "completed"
        assert pdoc["off"]["status"] == "completed"
        meta_on = json.loads(
            (Path(pdoc["on"]["out_dir"]) / "metadata.json").read_text(encoding="utf-8")
        )
        meta_off = json.loads(
            (Path(pdoc["off"]["out_dir"]) / "metadata.json").read_text(encoding="utf-8")
        )
        assert meta_on["interpreter_genome"] == remapped_interp.to_dict()
        assert meta_off["interpreter_genome"] == remapped_interp.to_dict()
        traj_keys.add((pdoc["on"]["trajectory_hash"], pdoc["off"]["trajectory_hash"]))
    # All 3 perturbations must yield distinct non-directly-perturbed trajectories.
    assert len(traj_keys) == 3
    assert stage2_res["distinct_trajectory_count"] == 3

    # Deterministic representative selection: no active edges -> empty list.
    plain_rows = [
        {
            "id": "agent-000000",
            "agent_order": 0,
            "generation": 0,
            "cell_count": 3,
            "genome_hash": "plain_hash",
            "genome": minimal_hinged_bending_founder_25in().to_dict(),
            "interpreter_genome": g_def.to_dict(),
        }
    ]
    assert select_stage2_representatives(plain_rows, max_lineages=2) == []

    # Classifier covers all 5 labels cleanly.
    def _pert(on_i: float, off_i: float, th_on: str, th_off: str, status: str = "completed"):
        return {
            "on": {
                "status": status,
                "cumulative_intake": on_i,
                "trajectory_hash": th_on,
                "birth_overlap_rejection_rate": 0.1,
                "final_mean_agent_nn_dist": 2.0,
                "final_occupied_tiles": 20.0,
            },
            "off": {
                "status": "completed",
                "cumulative_intake": off_i,
                "trajectory_hash": th_off,
                "birth_overlap_rejection_rate": 0.2,
                "final_mean_agent_nn_dist": 1.5,
                "final_occupied_tiles": 15.0,
            },
        }

    # 1) adaptive_olfaction
    c_adapt = classify_stage2_ablation(
        {
            "baseline": _pert(400.0, 300.0, "a1", "b1"),
            "lower_stock": _pert(360.0, 280.0, "a2", "b2"),
            "higher_energy": _pert(420.0, 350.0, "a3", "b3"),
        },
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_adapt["classification"] == "adaptive_olfaction"

    # 2) deleterious_olfaction
    c_del = classify_stage2_ablation(
        {
            "baseline": _pert(200.0, 300.0, "a1", "b1"),
            "lower_stock": _pert(180.0, 280.0, "a2", "b2"),
            "higher_energy": _pert(220.0, 350.0, "a3", "b3"),
        },
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_del["classification"] == "deleterious_olfaction"

    # 3) neutral_hitchhiking (small delta) AND (< 2 distinct trajectories collapses to neutral)
    c_neu_small = classify_stage2_ablation(
        {
            "baseline": _pert(310.0, 300.0, "a1", "b1"),
            "lower_stock": _pert(305.0, 300.0, "a2", "b2"),
            "higher_energy": _pert(315.0, 300.0, "a3", "b3"),
        },
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_neu_small["classification"] == "neutral_hitchhiking"

    c_neu_dup = classify_stage2_ablation(
        {
            "baseline": _pert(450.0, 300.0, "same_on", "same_off"),
            "lower_stock": _pert(450.0, 300.0, "same_on", "same_off"),
            "higher_energy": _pert(450.0, 300.0, "same_on", "same_off"),
        },
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_neu_dup["classification"] == "neutral_hitchhiking"

    # 4) assay_failed
    c_fail = classify_stage2_ablation(
        {
            "baseline": _pert(400.0, 300.0, "a1", "b1", status="timeout"),
            "lower_stock": _pert(360.0, 280.0, "a2", "b2"),
            "higher_energy": _pert(420.0, 350.0, "a3", "b3"),
        },
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_fail["classification"] == "assay_failed"

    # 5) no_active_olfaction_edges (empty perturbations sentinel)
    c_none = classify_stage2_ablation(
        None,
        rel_threshold=0.10,
        abs_threshold=50.0,
    )
    assert c_none["classification"] == "no_active_olfaction_edges"


def test_smoke_suite_parallel_worker_parity_analyze_only_and_failure_modes(
    tmp_path: Path,
):
    cfg = ChemicalPlumeEvolutionConfig(
        evolution_steps=40,
        seeds=(0, 1),
        timeout_seconds=120.0,
        part_a_steps=160,
        stage2_steps=40,
        stage2_timeout_seconds=60.0,
        assay_steps=30,
        assay_min_post_dev_steps=10,
        assay_max_cells=12,
        rarefaction_depth=2,
    )
    suite_dir = tmp_path / "smoke_suite"
    summary = run_chemical_plume_suite(
        cfg=cfg, out_dir=suite_dir, pilot=False, assay_workers=1
    )
    assert summary["acceptance"]["passed"] is True
    assert summary["part_a"]["passed"] is True
    assert (suite_dir / "part_a" / "part_a_mechanism.png").is_file()
    assert (suite_dir / "chemical_plume_comparison.png").is_file()
    assert (suite_dir / "README.md").is_file()
    for cname in (
        "olfaction_coevolution",
        "olfaction_ablated_control",
        "olfaction_fixed_interpreter",
    ):
        c_sum = summary["conditions"][cname]
        assert c_sum["verified_runs"] == 2
        for r in c_sum["per_seed_runs"]:
            assert r["cumulative_intake_b"] == 0.0
            assert r["maintenance_accounting_passed"] is True

    # Non-empty output directory must raise FileExistsError.
    with pytest.raises(FileExistsError):
        run_chemical_plume_suite(
            cfg=cfg, out_dir=suite_dir, pilot=False, assay_workers=1
        )
    with pytest.raises(FileExistsError):
        analyze_chemical_plume_suite(
            suite_dir=suite_dir, analysis_out_dir=suite_dir, assay_workers=1
        )

    # Exact parity between assay_workers=1 and assay_workers=2 via --analyze-only
    # (strict_cache_only=True enforces zero parent recomputation when workers > 1).
    out_w1 = tmp_path / "re_w1"
    out_w2 = tmp_path / "re_w2"
    rc1 = slice3_main(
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
    rc2 = slice3_main(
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
    assert json.loads(
        (out_w1 / "developmental_assays.json").read_text(encoding="utf-8")
    ) == json.loads(
        (out_w2 / "developmental_assays.json").read_text(encoding="utf-8")
    )

    # Failure mode 1: missing run_record.json fails acceptance.
    missing_dir = tmp_path / "missing_rr"
    shutil.copytree(suite_dir, missing_dir)
    (missing_dir / "runs" / "olfaction_coevolution" / "seed_0" / "run_record.json").unlink()
    sum_missing = analyze_chemical_plume_suite(
        suite_dir=missing_dir,
        analysis_out_dir=tmp_path / "missing_rr_out",
        assay_workers=1,
    )
    assert sum_missing["acceptance"]["passed"] is False

    # Failure mode 2: replay_exact_match=None fails acceptance.
    replay_dir = tmp_path / "null_replay"
    shutil.copytree(suite_dir, replay_dir)
    rr_path = replay_dir / "runs" / "olfaction_coevolution" / "seed_0" / "run_record.json"
    rr_doc = json.loads(rr_path.read_text(encoding="utf-8"))
    rr_doc["replay_exact_match"] = None
    rr_path.write_text(json.dumps(rr_doc), encoding="utf-8")
    sum_replay = analyze_chemical_plume_suite(
        suite_dir=replay_dir,
        analysis_out_dir=tmp_path / "null_replay_out",
        assay_workers=1,
    )
    assert sum_replay["acceptance"]["passed"] is False

    # Failure mode 3 & 4: unexpected_reproduce > 0 and assay_timeout_failures > 0 fail acceptance.
    good_rec = {
        "condition": "olfaction_coevolution",
        "seed": 0,
        "status": "completed",
        "completed_intervals": 40,
        "replay_exact_match": True,
        "non_stem_agent_births": 0,
        "max_resource_conservation_error": 0.0,
        "max_cell_energy_conservation_error": 0.0,
        "cumulative_intake_b": 0.0,
        "final_genomes_valid": True,
        "final_snapshot_valid": True,
        "events_summary_valid": True,
        "maintenance_accounting_passed": True,
    }
    base_astat = {
        "surviving_agents": 1,
        "evaluated_pairs": 1,
        "max_residual": 0.0,
        "tank_a_unexpected_reproduce": 0,
        "tank_b_unexpected_reproduce": 0,
        "tank_a_timeout_failures": 0,
        "tank_b_timeout_failures": 0,
        "tank_b_max_abs_coord": 1.0,
    }
    acc_repro = evaluate_suite_acceptance(
        expected_pairs=[("olfaction_coevolution", 0)],
        run_records=[good_rec],
        condition_assay_stats={
            "olfaction_coevolution": {**base_astat, "tank_b_unexpected_reproduce": 1}
        },
        part_a_summary={"passed": True, "reasons": []},
        stage2_summary={"timeout_failures": 0, "assay_failed_count": 0},
        evolution_steps=40,
    )
    assert acc_repro["passed"] is False

    acc_to = evaluate_suite_acceptance(
        expected_pairs=[("olfaction_coevolution", 0)],
        run_records=[good_rec],
        condition_assay_stats={
            "olfaction_coevolution": {**base_astat, "tank_a_timeout_failures": 1}
        },
        part_a_summary={"passed": True, "reasons": []},
        stage2_summary={"timeout_failures": 0, "assay_failed_count": 0},
        evolution_steps=40,
    )
    assert acc_to["passed"] is False

    # Failure mode 5: tiny timeout_seconds=1e-9 via CLI fails cleanly with exit code 1.
    timeout_dir = tmp_path / "timeout_suite"
    rc_to = slice3_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--pilot",
            "--evolution-steps",
            "40",
            "--part-a-steps",
            "40",
            "--stage2-steps",
            "20",
            "--timeout-seconds",
            "1e-9",
            "--assay-steps",
            "20",
        ]
    )
    assert rc_to == 1
    to_sum = json.loads((timeout_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert to_sum["acceptance"]["passed"] is False
    assert to_sum["pilot_gate"]["passed"] is False


def test_evaluate_pilot_gate_formulas_and_zero_stage2_rejection():
    cfg = ChemicalPlumeEvolutionConfig()
    good_part_a = {
        "passed": True,
        "reasons": [],
        "elapsed_seconds": 30.0,
        "runs": {
            "part_a_plume_on": {
                "max_resource_conservation_error": 1e-12,
                "max_cell_energy_conservation_error": 1e-12,
            }
        },
    }
    good_recs = [
        {
            "condition": cname,
            "seed": 0,
            "status": "completed",
            "completed_intervals": 2000,
            "replay_exact_match": True,
            "extinct": False,
            "final_active_agents": 10,
            "non_stem_agent_births": 0,
            "cumulative_intake_b": 0.0,
            "maintenance_accounting_passed": True,
            "elapsed_seconds": 40.0,
            "replay_elapsed_seconds": 40.0,
            "max_resource_conservation_error": 1e-12,
            "max_cell_energy_conservation_error": 1e-12,
            "max_cells_observed": 64,
            "agent_births": 100,
            "disk_usage_bytes": {},
        }
        for cname in ("olfaction_coevolution", "olfaction_ablated_control")
    ]
    good_acc = {
        "passed": True,
        "condition_assay_gates": {
            cname: {"analytical_drift_status": "passed", "evaluated_pairs": 3}
            for cname in ("olfaction_coevolution", "olfaction_ablated_control")
        },
    }
    pg_ok = evaluate_pilot_gate(
        part_a_summary=good_part_a,
        run_records=good_recs,
        acceptance=good_acc,
        cfg=cfg,
        assay_workers=6,
        pilot_analysis_total_seconds=60.0,
        pilot_stage2_seconds=20.0,
        max_single_assay_arm_seconds=2.0,
        measured_stage2_arms=6,
        mean_stage2_arm_seconds=5.0,
        max_single_stage2_arm_seconds=8.0,
        stage2_timeout_failures=0,
    )
    assert pg_ok["passed"] is True
    assert pg_ok["pilot_non_stage2_seconds"] == pytest.approx(40.0)
    assert pg_ok["max_stage2_arms_full_suite"] == 144
    # (40/2*18 + 5*144/6) / 60 = (360 + 120) / 60 = 8.0 min
    assert pg_ok["extrapolated_18_run_analysis_minutes"] == pytest.approx(8.0)
    # 30/60 + ((80 + 80)/2*18)/60 + 8.0 = 0.5 + 24.0 + 8.0 = 32.5 min
    assert pg_ok["extrapolated_18_run_total_minutes"] == pytest.approx(32.5)

    # Zero measured Stage-2 arms MUST fail the pilot gate.
    pg_zero = evaluate_pilot_gate(
        part_a_summary=good_part_a,
        run_records=good_recs,
        acceptance=good_acc,
        cfg=cfg,
        assay_workers=6,
        pilot_analysis_total_seconds=60.0,
        pilot_stage2_seconds=0.0,
        max_single_assay_arm_seconds=2.0,
        measured_stage2_arms=0,
        mean_stage2_arm_seconds=None,
        max_single_stage2_arm_seconds=0.0,
        stage2_timeout_failures=0,
    )
    assert pg_zero["passed"] is False
    assert any("measured_stage2_arms == 0" in r for r in pg_zero["reasons"])

