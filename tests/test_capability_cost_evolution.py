"""Deterministic tests for Strategy D Ecology Track Slice 2 (capability-derived maintenance cost)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from experiments.shared_lifecycle import capability_cost_evolution as slice2
from experiments.shared_lifecycle.bending_ecology_evolution import (
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.capability_cost_evolution import (
    BODY_PLAN_CATEGORIES,
    CAPABILITY_COST_CONDITIONS,
    CapabilityCostEvolutionConfig,
    analyze_capability_cost_suite,
    classify_body_plan,
    compute_body_plan_interpreter_hamming,
    evaluate_pilot_gate,
    evaluate_suite_acceptance,
    main as slice2_main,
    run_capability_cost_suite,
    run_dual_tank_assay_for_pair,
    summarize_tank_b_body_plans,
    verify_maintenance_accounting,
)
from experiments.shared_lifecycle.ecology import run_single_ecology
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import CapabilityCostConfig


def _make_blank_22_15_genome(
    *,
    extra_nodes: tuple[NodeGene, ...] = (),
    connections: tuple[ConnectionGene, ...] = (),
    biases: dict[int, float] | None = None,
) -> CPPNGenome:
    bias_map = {} if biases is None else dict(biases)
    base_nodes = tuple(
        NodeGene(
            22 + i,
            "tanh" if i in (0, 1, 7, 14) else "identity",
            float(bias_map.get(22 + i, 0.0)),
        )
        for i in range(15)
    )
    return CPPNGenome(
        input_size=22,
        output_size=15,
        nodes=base_nodes + extra_nodes,
        connections=connections,
        output_ids=tuple(range(22, 37)),
    )


def test_config_defaults_roundtrip_and_validation():
    cfg = CapabilityCostEvolutionConfig()
    assert cfg.evolution_steps == 2000
    assert cfg.dt == 0.005
    assert cfg.repulsion_stiffness == pytest.approx(200.0)
    assert cfg.max_overlap == pytest.approx(0.45)
    assert cfg.max_cells == 128
    assert cfg.seeds == (0, 1, 2, 3, 4, 5)
    assert cfg.timeout_seconds == 300.0
    assert cfg.evo_capacity == pytest.approx(5.0)
    assert cfg.evo_regen_per_interval == pytest.approx(0.40)
    assert cfg.evo_initial_energy == pytest.approx(5.5)
    assert cfg.evo_energy_max == pytest.approx(8.5)
    assert cfg.evo_bond_energy_transfer_rate == pytest.approx(0.25)
    assert cfg.capability_cost == CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)
    assert cfg.uniform_maintenance_cost == pytest.approx(0.585)
    assert cfg.structural_mutation_config == StructuralMutationConfig(
        split_prob=0.10,
        add_prob=0.10,
        max_hidden=12,
        max_connections=36,
        add_weight_range=1.0,
    )
    assert cfg.interpreter_slot_mutation_prob == pytest.approx(0.005)
    assert cfg.assay_steps == 120
    assert cfg.assay_max_cells == 32
    assert cfg.assay_min_post_dev_steps == 50
    assert cfg.assay_reproduce_min_energy == pytest.approx(1e9)
    assert cfg.assay_tank_b_grid_size == 95
    assert cfg.assay_tank_b_max_age is None
    assert cfg.rarefaction_depth == 10

    rebuilt = CapabilityCostEvolutionConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg
    assert len(CAPABILITY_COST_CONDITIONS) == 4

    with pytest.raises(ValueError, match="evolution_steps"):
        CapabilityCostEvolutionConfig(evolution_steps=0)
    with pytest.raises(ValueError, match="quadratic_drag"):
        CapabilityCostEvolutionConfig(quadratic_drag=0.1)
    with pytest.raises(ValueError, match="seeds"):
        CapabilityCostEvolutionConfig(seeds=(0, 0))
    with pytest.raises(ValueError, match="assay_min_post_dev_steps"):
        CapabilityCostEvolutionConfig(assay_steps=20, assay_min_post_dev_steps=25)
    with pytest.raises(ValueError, match="capability_cost"):
        CapabilityCostEvolutionConfig(capability_cost="bad")  # type: ignore[arg-type]


def test_classify_body_plan_all_five_categories_and_extinct_tank_b_accounting():
    assert classify_body_plan({0: 2}) == "all_stem"
    assert classify_body_plan({0: 1, 1: 1}) == "stem_plus_muscle"
    assert classify_body_plan({0: 1, 2: 1}) == "stem_plus_skeleton"
    assert classify_body_plan({0: 1, 1: 1, 2: 1}) == "three_tissue"
    assert classify_body_plan({1: 2}) == "stemless"
    assert classify_body_plan({2: 1}) == "stemless"
    assert classify_body_plan({1: 1, 2: 1}) == "stemless"
    assert classify_body_plan({"0": 1, "1": 2, "2": 0}) == "stem_plus_muscle"

    with pytest.raises(ValueError):
        classify_body_plan({})
    with pytest.raises(ValueError):
        classify_body_plan({0: 0, 1: 0, 2: 0})
    with pytest.raises(ValueError):
        classify_body_plan({0: -1, 1: 2})

    # Tank B summary with living + extinct + failed arms does not crash and sums match exactly.
    mock_entries = [
        {
            "weight_total": 3,
            "tank_b": {
                "evolved": {
                    "status": "ok",
                    "dev_cells": 2,
                    "final_profile_counts": {"0": 1, "1": 1, "2": 0},
                }
            },
        },
        {
            "weight_total": 2,
            "tank_b": {
                "evolved": {
                    "status": "extinct",
                    "dev_cells": 0,
                    "final_profile_counts": {"0": 0, "1": 0, "2": 0},
                }
            },
        },
        {
            "weight_total": 1,
            "tank_b": {
                "evolved": {
                    "status": "failed",
                    "dev_cells": 2,
                    "final_profile_counts": {"0": 2, "1": 0, "2": 0},
                }
            },
        },
    ]
    tb_bp = summarize_tank_b_body_plans(mock_entries)
    assert set(tb_bp["category_counts_unique"].keys()) == set(BODY_PLAN_CATEGORIES)
    assert tb_bp["category_counts_unique"]["stem_plus_muscle"] == 1
    assert tb_bp["category_counts_weighted"]["stem_plus_muscle"] == 3
    assert tb_bp["unclassified_by_status_unique"]["extinct"] == 1
    assert tb_bp["unclassified_by_status_unique"]["failed"] == 1
    assert tb_bp["unclassified_by_status_weighted"]["extinct"] == 2
    assert tb_bp["unclassified_by_status_weighted"]["failed"] == 1
    assert (
        sum(tb_bp["category_counts_unique"].values())
        + sum(tb_bp["unclassified_by_status_unique"].values())
        == 3
    )
    assert (
        sum(tb_bp["category_counts_weighted"].values())
        + sum(tb_bp["unclassified_by_status_weighted"].values())
        == 6
    )

    # Between-body-plan Hamming handles single group / n < 2 as None and computes exact distance.
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    g_mut = g_def.with_profile_slots(0, bud=(1, 2, 6))
    h_single = compute_body_plan_interpreter_hamming([("all_stem", g_def)])
    assert h_single["within_condition"] is None
    assert h_single["between_body_plans"] is None
    h_same = compute_body_plan_interpreter_hamming(
        [("all_stem", g_def), ("all_stem", g_mut)]
    )
    assert h_same["within_condition"] == pytest.approx(2.0)
    assert h_same["between_body_plans"] is None
    h_cross = compute_body_plan_interpreter_hamming(
        [("all_stem", g_def), ("stem_plus_muscle", g_mut)]
    )
    assert h_cross["within_condition"] == pytest.approx(2.0)
    assert h_cross["between_body_plans"] == pytest.approx(2.0)
    assert h_cross["between_all_stem_and_differentiated"] == pytest.approx(2.0)


def test_tank_b_capability_cost_zero_reproduce_homogeneous_contrast_and_cost_hash():
    cfg = CapabilityCostEvolutionConfig(
        evolution_steps=20,
        seeds=(0,),
        assay_steps=50,
        assay_min_post_dev_steps=15,
        assay_max_cells=16,
    )
    # Muscle-differentiating finite-body genome with reproduce_gate strongly ON:
    # bud_gate = 1.0 - mask[0], bud_dir = (1, 0), reproduce_gate = 1.0, reproduce_dir = (0, 1),
    # child_profile_logits = (0, 1, 0) -> buds P1 (muscle) in 3-tissue vs P0 in homogeneous.
    g_muscle = _make_blank_22_15_genome(
        biases={
            26: 1.0,  # bud_gate
            27: 1.0,  # bud_dx
            28: 0.0,  # bud_dy
            30: 1.0,  # reproduce_gate (ON to test Tank B reproduce suppression)
            31: 0.0,  # reproduce_dx
            32: 1.0,  # reproduce_dy
            33: 0.0,  # logit P0
            34: 1.0,  # logit P1
            35: 0.0,  # logit P2
        },
        connections=(ConnectionGene(14, 26, -1.0),),
    )
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    cost_cap = cfg.make_tank_b_cost_config(use_capability_cost=True)
    cost_uni = cfg.make_tank_b_cost_config(use_capability_cost=False)
    assert cost_cap.capability_cost is not None
    assert cost_uni.capability_cost is None
    assert slice2._canonical_cost_config_hash(cost_cap) != slice2._canonical_cost_config_hash(
        cost_uni
    )

    res_cap = run_dual_tank_assay_for_pair(
        genome=g_muscle,
        interpreter_genome=g_def,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
        tank_b_cost=cost_cap,
    )
    res_homo = run_dual_tank_assay_for_pair(
        genome=g_muscle,
        interpreter_genome=g_def,
        cfg=cfg,
        homogeneous_tissue=True,
        axial_only=False,
        tank_b_cost=cost_cap,
    )

    assert res_cap["tank_a"]["evolved"]["reproduce_events"] == 0
    assert res_cap["tank_b"]["evolved"]["reproduce_events"] == 0
    assert res_homo["tank_b"]["evolved"]["reproduce_events"] == 0
    assert res_cap["tank_b"]["status"] == "ok"
    assert res_homo["tank_b"]["status"] == "ok"
    assert res_cap["tank_b"]["evolved"]["final_profile_counts"]["1"] >= 1
    assert res_homo["tank_b"]["evolved"]["final_profile_counts"]["1"] == 0
    assert res_cap["tank_b"]["evolved_body_plan"] == "stem_plus_muscle"
    assert res_homo["tank_b"]["evolved_body_plan"] == "all_stem"
    assert res_cap["tank_b"]["cost_config_hash"] == slice2._canonical_cost_config_hash(cost_cap)


def test_verify_maintenance_accounting_real_rollout_and_tampering(tmp_path: Path):
    cfg = CapabilityCostEvolutionConfig(
        evolution_steps=60,
        seeds=(0,),
        evo_max_age=25,  # forces cell deaths inside 60 intervals alongside budding
        timeout_seconds=120.0,
    )
    founder = minimal_hinged_bending_founder_genome()
    run_dir = tmp_path / "maint_rollout"
    rec = run_single_ecology(
        condition="capability_coevolution",
        seed=0,
        genome=founder.copy(),
        founder_kind="minimal_hinged_bending_founder_3cell",
        resource_config=cfg.make_evo_resource_config(),
        cost_config=cfg.make_evo_cost_config(use_capability_cost=True),
        death_config=cfg.make_evo_death_config(),
        separation_config=cfg.separation_config,
        mutation_config=cfg.mutation_config,
        structural_mutation_config=cfg.structural_mutation_config,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.evolution_steps,
        max_control_intervals=cfg.evolution_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=run_dir,
        compact_events=True,
        verify_replay=False,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        bond_signaling=False,
        physics_config=cfg.make_rft_physics_config(),
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=False,
        profile_one_reproduce_enabled=False,
        interpreter_genome=InterpreterGenome.default(
            raw_size=15, include_reproduce=True
        ),
        interpreter_slot_mutation_prob=cfg.interpreter_slot_mutation_prob,
        save_final_genomes=True,
    )
    assert rec["status"] == "completed"
    assert rec["buds"] > 0
    assert rec["cell_deaths"] > 0

    series = slice2._read_metrics_csv(run_dir / "metrics.csv")
    snap = json.loads((run_dir / "final_snapshot.json").read_text(encoding="utf-8"))

    ok = verify_maintenance_accounting(
        series=series,
        final_snapshot=snap,
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        cfg=cfg,
    )
    assert ok["passed"] is True
    assert ok["cumulative_due_error"] <= 1e-9
    assert ok["mean_maintenance_paid_per_cell_interval"] > 0.0

    # Tamper 1: inflate maintenance_paid above due_t -> fails.
    bad_paid_hi = {k: list(v) for k, v in series.items()}
    bad_paid_hi["maintenance_paid"][0] += 0.05
    res_hi = verify_maintenance_accounting(
        series=bad_paid_hi,
        final_snapshot=snap,
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        cfg=cfg,
    )
    assert res_hi["passed"] is False

    # Tamper 2: drop maintenance_paid when zero cell deaths occurred -> shortfall exceeds c_max * deaths -> fails.
    zero_death_idx = next(
        i
        for i in range(len(series["cumulative_cell_deaths"]))
        if (
            series["cumulative_cell_deaths"][i]
            - (0.0 if i == 0 else series["cumulative_cell_deaths"][i - 1])
        )
        == 0.0
        and series["maintenance_paid"][i] > 0.1
    )
    bad_paid_lo = {k: list(v) for k, v in series.items()}
    bad_paid_lo["maintenance_paid"][zero_death_idx] -= 0.05
    res_lo = verify_maintenance_accounting(
        series=bad_paid_lo,
        final_snapshot=snap,
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        cfg=cfg,
    )
    assert res_lo["passed"] is False

    # Tamper 3: wrong cumulative maintenance_due in final_snapshot -> fails.
    bad_snap = json.loads(json.dumps(snap))
    bad_snap["cumulative_balance"]["maintenance_due"] += 0.1
    res_due = verify_maintenance_accounting(
        series=series,
        final_snapshot=bad_snap,
        use_capability_cost=True,
        homogeneous_tissue=False,
        axial_only=False,
        cfg=cfg,
    )
    assert res_due["passed"] is False


def test_acceptance_gate_policy_for_repro_timeout_boundary_extinct_and_nontimeout_physics():
    base_run = {
        "condition": "capability_coevolution",
        "seed": 0,
        "status": "completed",
        "completed_intervals": 20,
        "replay_exact_match": True,
        "non_stem_agent_births": 0,
        "max_resource_conservation_error": 0.0,
        "max_cell_energy_conservation_error": 0.0,
        "final_active_agents": 4,
        "final_genomes_valid": True,
        "final_snapshot_valid": True,
        "maintenance_accounting_passed": True,
        "interpreter_mutations_total": 1,
        "final_profile1_cells": 2,
        "final_profile2_cells": 0,
        "non_stem_cell_intervals": 5,
    }

    def _base_assay_stat(**overrides):
        stat = {
            "surviving_agents": 4,
            "evaluated_pairs": 2,
            "max_residual": 1e-13,
            "tank_a_unexpected_reproduce": 0,
            "tank_b_unexpected_reproduce": 0,
            "tank_a_timeout_failures": 0,
            "tank_b_timeout_failures": 0,
            "tank_b_max_abs_coord": 10.0,
            "tank_a_non_timeout_failures_by_reason": {},
            "tank_b_non_timeout_failures_by_reason": {},
        }
        stat.update(overrides)
        return stat

    # 1. Clean pass with a rare non-timeout Tank B PhysicsFailure (overlap_limit) still passes!
    acc_ok = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[base_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(
                tank_b_non_timeout_failures_by_reason={"overlap_limit": 1}
            )
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_ok["passed"] is True
    assert acc_ok["condition_assay_gates"]["capability_coevolution"][
        "tank_b_non_timeout_failures_by_reason"
    ] == {"overlap_limit": 1}

    # 2. unexpected_reproduce > 0 hard-fails.
    acc_repro = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[base_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(tank_b_unexpected_reproduce=1)
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_repro["passed"] is False

    # 3. assay_timeout_failures > 0 hard-fails.
    acc_to = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[base_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(tank_a_timeout_failures=1)
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_to["passed"] is False

    # 4. Tank B boundary contact (>= 55.8) hard-fails.
    acc_bnd = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[base_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(tank_b_max_abs_coord=55.8)
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_bnd["passed"] is False

    # 5. Non-extinct condition with evaluated_pairs == 0 hard-fails as not_evaluated.
    acc_zero = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[base_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(
                evaluated_pairs=0, max_residual=None
            )
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_zero["passed"] is False
    assert (
        acc_zero["condition_assay_gates"]["capability_coevolution"][
            "analytical_drift_status"
        ]
        == "not_evaluated"
    )

    # 6. All-extinct condition (0 survivors) -> analytical_drift_status == "no_survivors", allowed.
    extinct_run = dict(base_run, final_active_agents=0)
    acc_ext = evaluate_suite_acceptance(
        expected_pairs=[("capability_coevolution", 0)],
        run_records=[extinct_run],
        condition_assay_stats={
            "capability_coevolution": _base_assay_stat(
                surviving_agents=0, evaluated_pairs=0, max_residual=None
            )
        },
        evolution_steps=20,
        tank_b_interior_limit=55.8,
    )
    assert acc_ext["passed"] is True
    assert (
        acc_ext["condition_assay_gates"]["capability_coevolution"][
            "analytical_drift_status"
        ]
        == "no_survivors"
    )


def test_smoke_suite_analyze_only_parallel_zero_recompute_and_failure_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = CapabilityCostEvolutionConfig(
        evolution_steps=40,
        seeds=(0, 1),
        timeout_seconds=120.0,
        assay_steps=30,
        assay_min_post_dev_steps=10,
        assay_max_cells=12,
        rarefaction_depth=2,
    )
    suite_dir = tmp_path / "smoke_suite"
    summary = run_capability_cost_suite(cfg=cfg, out_dir=suite_dir, assay_workers=2)

    assert summary["acceptance"]["passed"] is True
    assert (suite_dir / "suite_manifest.json").is_file()
    assert (suite_dir / "suite_summary.json").is_file()
    assert (suite_dir / "developmental_assays.json").is_file()
    assert (suite_dir / "capability_cost_comparison.png").is_file()
    assert (suite_dir / "README.md").is_file()

    # Non-empty output directory raises FileExistsError.
    with pytest.raises(FileExistsError):
        run_capability_cost_suite(cfg=cfg, out_dir=suite_dir)

    for cond in CAPABILITY_COST_CONDITIONS:
        cname = cond.name
        cdata = summary["conditions"][cname]
        assert cdata["verified_runs"] == 2
        assert cdata["analytical_drift_status"] == "passed"
        for seed in (0, 1):
            rdir = suite_dir / "runs" / cname / f"seed_{seed}"
            assert (rdir / "run_record.json").is_file()
            assert (rdir / "developmental_assay.json").is_file()
            assert (rdir / "events_lifecycle.json").is_file()
            assert (rdir / "events_summary.json").is_file()
            assert not (rdir / "events.json").exists()
            fg = json.loads((rdir / "final_genomes.json").read_text(encoding="utf-8"))
            for row in fg:
                assert "interpreter_genome" in row
            rec = json.loads((rdir / "run_record.json").read_text(encoding="utf-8"))
            if cname == "capability_fixed_interpreter":
                assert rec["interpreter_mutations_total"] == 0
            if cname == "capability_homogeneous":
                assert rec["final_profile1_cells"] == 0
                assert rec["final_profile2_cells"] == 0
                assert rec["non_stem_cell_intervals"] == 0
                assay_doc = json.loads(
                    (rdir / "developmental_assay.json").read_text(encoding="utf-8")
                )
                for pair in assay_doc["pairs"]:
                    assert pair["audit_full"]["observed_profiles"] == [0]
                    assert pair["audit_tank_b_observed"]["observed_profiles"] == [0]

    # --analyze-only reproduces suite_summary.json identically (modulo timing).
    re_w1 = tmp_path / "reanalyzed_w1"
    rc = slice2_main(
        [
            "--out-dir",
            str(suite_dir),
            "--analyze-only",
            "--analysis-out-dir",
            str(re_w1),
            "--assay-workers",
            "1",
        ]
    )
    assert rc == 0
    sum_w1 = json.loads((re_w1 / "suite_summary.json").read_text(encoding="utf-8"))
    assert sum_w1["acceptance"] == summary["acceptance"]
    assert sum_w1["conditions"] == summary["conditions"]

    # Non-empty analysis_out_dir raises FileExistsError, and invalid assay_workers raises ValueError.
    with pytest.raises(FileExistsError):
        analyze_capability_cost_suite(suite_dir=suite_dir, analysis_out_dir=re_w1)
    for bad_w in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="assay_workers"):
            analyze_capability_cost_suite(
                suite_dir=suite_dir,
                analysis_out_dir=tmp_path / f"bad_w_{bad_w}",
                assay_workers=bad_w,  # type: ignore[arg-type]
            )

    # assay_workers=2 matches assay_workers=1 bit-for-bit AND performs zero parent recomputation!
    def _forbid_parent_tank(*args, **kwargs):
        raise AssertionError("parent process must not recompute isolated tank when assay_workers > 1")

    monkeypatch.setattr(slice2, "_run_single_isolated_tank_interp", _forbid_parent_tank)
    re_w2 = tmp_path / "reanalyzed_w2"
    sum_w2 = analyze_capability_cost_suite(
        suite_dir=suite_dir, analysis_out_dir=re_w2, assay_workers=2
    )
    monkeypatch.undo()

    assert sum_w2["acceptance"] == sum_w1["acceptance"]
    assert sum_w2["conditions"] == sum_w1["conditions"]
    assert json.loads((re_w2 / "developmental_assays.json").read_text(encoding="utf-8")) == json.loads(
        (re_w1 / "developmental_assays.json").read_text(encoding="utf-8")
    )
    assert sum_w2["max_single_assay_arm_seconds"] >= 0.0

    # Missing run_record.json forces acceptance.passed == False.
    tamper_missing = tmp_path / "tamper_missing"
    shutil.copytree(suite_dir, tamper_missing)
    (
        tamper_missing / "runs" / "capability_coevolution" / "seed_0" / "run_record.json"
    ).unlink()
    missing_sum = analyze_capability_cost_suite(
        suite_dir=tamper_missing,
        analysis_out_dir=tmp_path / "tamper_missing_out",
        assay_workers=2,
    )
    assert missing_sum["acceptance"]["passed"] is False

    # replay_exact_match=None forces acceptance.passed == False.
    tamper_replay = tmp_path / "tamper_replay"
    shutil.copytree(suite_dir, tamper_replay)
    rr_path = (
        tamper_replay / "runs" / "capability_coevolution" / "seed_0" / "run_record.json"
    )
    rr = json.loads(rr_path.read_text(encoding="utf-8"))
    rr["replay_exact_match"] = None
    rr_path.write_text(json.dumps(rr), encoding="utf-8")
    replay_sum = analyze_capability_cost_suite(
        suite_dir=tamper_replay,
        analysis_out_dir=tmp_path / "tamper_replay_out",
        assay_workers=2,
    )
    assert replay_sum["acceptance"]["passed"] is False

    # Tiny timeout forces explicit failure and non-zero CLI exit code in --pilot mode (3 conditions).
    timeout_dir = tmp_path / "timeout_pilot"
    rc_to = slice2_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--pilot",
            "--evolution-steps",
            "50",
            "--timeout-seconds",
            "1e-9",
            "--assay-steps",
            "20",
        ]
    )
    assert rc_to == 1
    to_sum = json.loads((timeout_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert to_sum["acceptance"]["passed"] is False
    assert to_sum["acceptance"]["expected_runs"] == 3
    assert to_sum["pilot_gate"]["passed"] is False


def test_pilot_gate_evaluates_all_three_conditions_and_timing_bounds():
    ok_records = [
        {
            "condition": cname,
            "seed": 0,
            "status": "completed",
            "completed_intervals": 2000,
            "replay_exact_match": True,
            "extinct": False,
            "final_active_agents": 10,
            "non_stem_agent_births": 0,
            "elapsed_seconds": 40.0,
            "replay_elapsed_seconds": 40.0,
            "max_resource_conservation_error": 1e-12,
            "max_cell_energy_conservation_error": 1e-12,
            "maintenance_accounting_passed": True,
            "max_cells_observed": 120,
            "agent_births": 300,
            "disk_usage_bytes": {"total_dir_bytes": 1000},
        }
        for cname in (
            "capability_coevolution",
            "uniform_coevolution",
            "capability_homogeneous",
        )
    ]
    acc_ok = {
        "passed": True,
        "condition_assay_gates": {
            cname: {"analytical_drift_status": "passed", "evaluated_pairs": 5}
            for cname in (
                "capability_coevolution",
                "uniform_coevolution",
                "capability_homogeneous",
            )
        },
    }
    pg_ok = evaluate_pilot_gate(
        run_records=ok_records,
        acceptance=acc_ok,
        analysis_elapsed_seconds=30.0,
        max_single_assay_arm_seconds=2.5,
        expected_steps=2000,
    )
    assert pg_ok["passed"] is True
    assert pg_ok["extrapolated_24_run_analysis_minutes"] == pytest.approx(4.0)
    assert pg_ok["extrapolated_24_run_total_minutes"] == pytest.approx(36.0)

    # Exceeding single-arm limit (> 15.0s) fails pilot gate.
    pg_slow_arm = evaluate_pilot_gate(
        run_records=ok_records,
        acceptance=acc_ok,
        analysis_elapsed_seconds=30.0,
        max_single_assay_arm_seconds=15.1,
        expected_steps=2000,
    )
    assert pg_slow_arm["passed"] is False

    # Exceeding main run elapsed (> 150.0s) fails pilot gate.
    slow_records = [dict(r) for r in ok_records]
    slow_records[1]["elapsed_seconds"] = 151.0
    pg_slow_run = evaluate_pilot_gate(
        run_records=slow_records,
        acceptance=acc_ok,
        analysis_elapsed_seconds=30.0,
        max_single_assay_arm_seconds=2.5,
        expected_steps=2000,
    )
    assert pg_slow_run["passed"] is False
