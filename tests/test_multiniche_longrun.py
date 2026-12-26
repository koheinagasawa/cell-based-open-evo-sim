"""Deterministic tests for Strategy D Ecology Track Slice 1 (multi-niche long run)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from experiments.shared_lifecycle.bending_ecology_evolution import (
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.multiniche_longrun_evolution import (
    MultiNicheLongRunConfig,
    analyze_multiniche_longrun_suite,
    audit_operable_sensing_and_wiring,
    compute_niche_interpreter_hamming,
    evaluate_suite_acceptance,
    exact_rarefied_unique_count,
    interpreter_hamming_distance,
    is_slot_operable,
    main as multiniche_main,
    run_dual_tank_assay_for_pair,
    run_multiniche_longrun_suite,
)
from simulation.bending_organism import BENDING_TISSUE_PRESETS
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome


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


def test_config_defaults_and_validation():
    cfg = MultiNicheLongRunConfig()
    assert cfg.evolution_steps == 2500
    assert cfg.max_cells == 128
    assert cfg.seeds == (0, 1, 2, 3, 4, 5)
    assert cfg.timeout_seconds == 300.0
    assert cfg.structural_mutation_config == StructuralMutationConfig(
        split_prob=0.10,
        add_prob=0.10,
        max_hidden=6,
        max_connections=36,
        add_weight_range=1.0,
    )
    assert cfg.metabolism_mutation_prob == 0.02
    assert cfg.interpreter_slot_mutation_prob == 0.005
    assert cfg.assay_steps == 120
    assert cfg.assay_max_cells == 32
    assert cfg.assay_tank_b_grid_size == 95
    assert cfg.assay_tank_b_max_age is None
    assert cfg.rarefaction_depth == 10

    with pytest.raises(ValueError, match="evolution_steps"):
        MultiNicheLongRunConfig(evolution_steps=0)
    with pytest.raises(ValueError, match="evolution_steps"):
        MultiNicheLongRunConfig(evolution_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="quadratic_drag"):
        MultiNicheLongRunConfig(quadratic_drag=0.1)
    with pytest.raises(ValueError, match="seeds"):
        MultiNicheLongRunConfig(seeds=(0, 0))
    with pytest.raises(ValueError, match="rarefaction_depth"):
        MultiNicheLongRunConfig(rarefaction_depth=0)
    with pytest.raises(ValueError, match="assay_min_post_dev_steps"):
        MultiNicheLongRunConfig(assay_steps=20, assay_min_post_dev_steps=25)


def test_operable_slots_and_direct_vs_state_mediated_sensing_reach():
    # 1. Operable slot rules derive directly from BENDING_TISSUE_PRESETS.
    for pid, preset in BENDING_TISSUE_PRESETS.items():
        assert is_slot_operable(pid, "bud") is bool(preset.can_bud)
        assert is_slot_operable(pid, "child_profile_logits") is bool(preset.can_bud)
        assert is_slot_operable(pid, "contraction") is bool(preset.can_contract)
        assert is_slot_operable(pid, "bend") is (float(preset.max_bend_angle) > 0.0)
        assert is_slot_operable(pid, "reproduce") is (pid == 0)

    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    # 2. Input 19 reaches ONLY P2.bend (inoperable because P2 max_bend_angle == 0.0):
    #    remap P0.bend and P1.bend away from raw[14], leaving only P2.bend -> raw[14].
    g_p2_bend_only_interp = g_def.with_profile_slots(0, bend=0).with_profile_slots(
        1, bend=0
    )
    g_p2_only_cppn = _make_blank_22_15_genome(
        connections=(ConnectionGene(19, 36, 1.0),)
    )
    aud_p2 = audit_operable_sensing_and_wiring(
        g_p2_only_cppn.to_dict(), g_p2_bend_only_interp.to_dict()
    )
    assert aud_p2["direct_env_sensing_reach"] is False
    assert aud_p2["state_mediated_env_sensing_reach"] is False
    assert aud_p2["active_env_sensing_reach"] is False

    # 3. State-mediated sensing: input 19 -> state[0] (node 22), and input 2 -> bend (node 36).
    g_state_med = _make_blank_22_15_genome(
        connections=(
            ConnectionGene(19, 22, 1.0),
            ConnectionGene(2, 36, 1.0),
        )
    )
    aud_med = audit_operable_sensing_and_wiring(
        g_state_med.to_dict(), g_def.to_dict()
    )
    assert aud_med["direct_env_sensing_reach"] is False
    assert aud_med["state_mediated_env_sensing_reach"] is True
    assert aud_med["active_env_sensing_reach"] is True
    assert aud_med["direct_energy_sensing_reach"] is False
    assert aud_med["state_mediated_energy_sensing_reach"] is False

    # 4. Separate external env sensing {18, 19, 20} from internal energy {21}.
    g_energy_only = _make_blank_22_15_genome(
        connections=(ConnectionGene(21, 36, 1.0),)
    )
    aud_energy = audit_operable_sensing_and_wiring(
        g_energy_only.to_dict(), g_def.to_dict()
    )
    assert aud_energy["direct_env_sensing_reach"] is False
    assert aud_energy["state_mediated_env_sensing_reach"] is False
    assert aud_energy["active_env_sensing_reach"] is False
    assert aud_energy["direct_energy_sensing_reach"] is True
    assert aud_energy["state_mediated_energy_sensing_reach"] is True

    # 5. Tank-B observed_profiles restriction: input 19 routed ONLY to P1.bend.
    g_p1_only_interp = g_def.with_profile_slots(0, bend=0).with_profile_slots(2, bend=0)
    aud_full = audit_operable_sensing_and_wiring(
        g_p2_only_cppn.to_dict(), g_p1_only_interp.to_dict()
    )
    aud_p0_only = audit_operable_sensing_and_wiring(
        g_p2_only_cppn.to_dict(),
        g_p1_only_interp.to_dict(),
        observed_profiles={0},
    )
    aud_p0_p1 = audit_operable_sensing_and_wiring(
        g_p2_only_cppn.to_dict(),
        g_p1_only_interp.to_dict(),
        observed_profiles={0, 1},
    )
    assert aud_full["active_env_sensing_reach"] is True
    assert aud_p0_only["active_env_sensing_reach"] is False
    assert aud_p0_p1["active_env_sensing_reach"] is True


def test_27_locus_hamming_distance_and_rarefaction():
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    # Differ in 2 elements of the SAME tuple slot (P0.bud: (4,5,6) -> (1,2,6)).
    g_bud2 = g_def.with_profile_slots(0, bud=(1, 2, 6))
    assert interpreter_hamming_distance(g_def, g_def) == 0
    assert interpreter_hamming_distance(g_def, g_bud2) == 2

    g_other = g_def.with_profile_slots(1, bend=3)
    assert interpreter_hamming_distance(g_def, g_other) == 1
    assert interpreter_hamming_distance(g_bud2, g_other) == 3

    # Edge cases: empty niche or n < 2 returns None.
    res_empty = compute_niche_interpreter_hamming([g_def], [])
    assert res_empty["within_t0"] is None
    assert res_empty["within_t1"] is None
    assert res_empty["between_t0_t1"] is None

    res_one_each = compute_niche_interpreter_hamming([g_def], [g_bud2])
    assert res_one_each["within_t0"] is None
    assert res_one_each["within_t1"] is None
    assert res_one_each["between_t0_t1"] == pytest.approx(2.0)

    res_both = compute_niche_interpreter_hamming([g_def, g_bud2], [g_other, g_other])
    assert res_both["within_t0"] == pytest.approx(2.0)
    assert res_both["within_t1"] == pytest.approx(0.0)
    assert res_both["between_t0_t1"] == pytest.approx(2.0)

    # Exact hypergeometric rarefaction: < k -> None, N == k -> M, homogeneous -> 1.0, all unique -> k.
    assert exact_rarefied_unique_count(["a", "b", "c"], depth=4) is None
    assert exact_rarefied_unique_count(["a", "a", "b", "c"], depth=4) == pytest.approx(3.0)
    assert exact_rarefied_unique_count(["a"] * 12, depth=10) == pytest.approx(1.0)
    assert exact_rarefied_unique_count(
        [f"g{i}" for i in range(15)], depth=10
    ) == pytest.approx(10.0)
    # Deterministic on repeated calls
    labels = ["a"] * 6 + ["b"] * 4 + ["c"] * 2
    assert exact_rarefied_unique_count(labels, depth=5) == exact_rarefied_unique_count(
        labels, depth=5
    )


def test_dual_tank_assays_founder_caps_resource_gating_wiring_reset_and_drift_gate():
    cfg = MultiNicheLongRunConfig(
        evolution_steps=20,
        seeds=(0,),
        assay_steps=80,
        assay_min_post_dev_steps=30,
        assay_max_cells=32,
    )
    founder = minimal_hinged_bending_founder_genome()
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    # 1. Founder recovers (3c, 1h, {0:3, 1:0, 2:0}) in both tanks and analytical drift <= 1e-12.
    founder_res = run_dual_tank_assay_for_pair(
        genome=founder,
        interpreter_genome=g_def,
        cfg=cfg,
    )
    ta = founder_res["tank_a"]
    tb = founder_res["tank_b"]
    assert ta["status"] == "ok"
    assert ta["evolved"]["dev_cells"] == 3
    assert ta["evolved"]["peak_cells"] == 3
    assert ta["evolved"]["dev_hinges"] == 1
    assert ta["evolved"]["final_profile_counts"] == {"0": 3, "1": 0, "2": 0}
    assert ta["evolved"]["dev_non_stem_cells"] == 0
    assert ta["evolved"]["iso_analytical_residual"] <= 1e-12
    assert ta["evolved"]["hit_cell_cap"] is False
    assert ta["evolved"]["hit_bud_energy_limit"] is False

    assert tb["status"] == "ok"
    assert tb["evolved"]["dev_cells"] == 3
    assert tb["evolved"]["peak_cells"] == 3
    assert tb["evolved"]["dev_hinges"] == 1
    assert tb["evolved"]["final_profile_counts"] == {"0": 3, "1": 0, "2": 0}
    assert tb["evolved"]["dev_non_stem_cells"] == 0
    assert tb["evolved"]["hit_cell_cap"] is False
    assert tb["evolved"]["hit_bud_energy_limit"] is False

    # 2. Constantly-budding genome hits hit_cell_cap at assay_max_cells=8 (Tank B)
    #    staying strictly inside the 65x65 interior (no edge contact), and hits
    #    hit_bud_energy_limit in Tank A (with assay_max_cells=32).
    g_const_bud = _make_blank_22_15_genome(
        biases={26: 1.0, 27: 1.0, 28: 0.0}
    )
    cfg_cap8 = MultiNicheLongRunConfig(
        evolution_steps=20,
        seeds=(0,),
        assay_steps=40,
        assay_min_post_dev_steps=10,
        assay_max_cells=8,
    )
    res_cap8 = run_dual_tank_assay_for_pair(
        genome=g_const_bud, interpreter_genome=g_def, cfg=cfg_cap8
    )
    assert res_cap8["tank_b"]["evolved"]["hit_cell_cap"] is True
    assert res_cap8["tank_b"]["evolved"]["peak_cells"] == 8
    # 95x95 grid with cell_size=1.2 spans [-57.0, +57.0]; outer border starts at |coord| >= 55.8.
    assert res_cap8["tank_b"]["evolved"]["max_abs_coord"] < 55.8

    res_bud_lim = run_dual_tank_assay_for_pair(
        genome=g_const_bud, interpreter_genome=g_def, cfg=cfg
    )
    assert res_bud_lim["tank_a"]["evolved"]["hit_bud_energy_limit"] is True

    # 3. Resource-gated (input 18 -> bud_gate) finite-body genome:
    #    bud_gate = local_resource - mask[0] -> 0.0 <= 0.5 in Tank A (1 cell)
    #    vs 1.0 > 0.5 in Tank B (buds to >= 2 cells).
    g_res_gated = _make_blank_22_15_genome(
        biases={27: 1.0, 28: 0.0},
        connections=(
            ConnectionGene(18, 26, 1.0),
            ConnectionGene(14, 26, -1.0),
        ),
    )
    res_gated = run_dual_tank_assay_for_pair(
        genome=g_res_gated, interpreter_genome=g_def, cfg=cfg
    )
    assert res_gated["tank_a"]["evolved"]["dev_cells"] == 1
    assert res_gated["tank_b"]["evolved"]["dev_cells"] >= 2

    # 4. Paired wiring reset detects non-zero deltas when P0.bend is remapped to oscillator raw[1].
    g_bend_osc = g_def.with_profile_slots(0, bend=1)
    res_osc = run_dual_tank_assay_for_pair(
        genome=founder, interpreter_genome=g_bend_osc, cfg=cfg
    )
    assert res_osc["tank_a"]["status"] == "ok"
    assert res_osc["tank_a"]["expression_class"] == "tank_expressed"
    assert res_osc["tank_a"]["delta_mean_abs_bend"] > 0.05
    assert res_osc["tank_a"]["delta_rft_disp"] != 0.0
    assert res_osc["tank_b"]["status"] == "ok"
    assert res_osc["tank_b"]["delta_mean_abs_bend"] > 0.05

    # 5. Analytical drift gate with 0 evaluated pairs (when survivors exist) -> not_evaluated & passed=False.
    mock_runs = [
        {
            "condition": "multiniche_coevolution",
            "seed": 0,
            "status": "completed",
            "completed_intervals": 20,
            "replay_exact_match": True,
            "non_stem_agent_births": 0,
            "max_resource_conservation_error": 0.0,
            "max_cell_energy_conservation_error": 0.0,
            "final_active_agents": 5,
            "cumulative_intake_b": 1.0,
            "type1_parent_births": 0,
            "metabolism_1_to_0": 0,
            "final_genomes_valid": True,
        }
    ]
    acc = evaluate_suite_acceptance(
        expected_pairs=[("multiniche_coevolution", 0)],
        run_records=mock_runs,
        condition_drift_stats={
            "multiniche_coevolution": {
                "surviving_agents": 5,
                "evaluated_pairs": 0,
                "max_residual": None,
            }
        },
        evolution_steps=20,
    )
    assert acc["condition_drift_gates"]["multiniche_coevolution"]["status"] == "not_evaluated"
    assert acc["passed"] is False


def test_smoke_suite_analyze_only_strict_gates_and_overwrite_guard(tmp_path: Path):
    cfg = MultiNicheLongRunConfig(
        evolution_steps=40,
        seeds=(0, 1),
        timeout_seconds=120.0,
        assay_steps=40,
        assay_min_post_dev_steps=15,
        assay_max_cells=16,
        rarefaction_depth=2,
    )
    suite_dir = tmp_path / "smoke_suite"
    summary = run_multiniche_longrun_suite(cfg=cfg, out_dir=suite_dir)

    assert summary["acceptance"]["passed"] is True
    assert (suite_dir / "suite_manifest.json").is_file()
    assert (suite_dir / "suite_summary.json").is_file()
    assert (suite_dir / "developmental_assays.json").is_file()
    assert (suite_dir / "multiniche_longrun_comparison.png").is_file()
    assert (suite_dir / "README.md").is_file()

    # Non-empty output directory must raise FileExistsError.
    with pytest.raises(FileExistsError):
        run_multiniche_longrun_suite(cfg=cfg, out_dir=suite_dir)

    # All 3 conditions have interpreter_genome in final_genomes.json; single_resource
    # satisfies strict Pool-B zero invariants; fixed_interpreter has 0 interpreter mutations.
    for cname in (
        "multiniche_coevolution",
        "single_resource_coevolution",
        "multiniche_fixed_interpreter",
    ):
        cdata = summary["conditions"][cname]
        assert cdata["verified_runs"] == 2
        assert cdata["analytical_drift_status"] == "passed"
        for seed in (0, 1):
            rdir = suite_dir / "runs" / cname / f"seed_{seed}"
            assert (rdir / "run_record.json").is_file()
            assert (rdir / "events_lifecycle.json").is_file()
            assert (rdir / "events_summary.json").is_file()
            assert not (rdir / "events.json").exists()
            fg = json.loads((rdir / "final_genomes.json").read_text(encoding="utf-8"))
            for row in fg:
                assert "interpreter_genome" in row
            rec = json.loads((rdir / "run_record.json").read_text(encoding="utf-8"))
            if cname == "single_resource_coevolution":
                assert rec["cumulative_intake_b"] == 0.0
                assert rec["type1_parent_births"] == 0
                assert rec["metabolism_1_to_0"] == 0
            if cname == "multiniche_fixed_interpreter":
                assert rec["interpreter_mutations_total"] == 0

    # --analyze-only reproduces suite_summary.json identically (modulo paths/timing).
    re_out = tmp_path / "reanalyzed"
    rc = multiniche_main(
        [
            "--out-dir",
            str(suite_dir),
            "--analyze-only",
            "--analysis-out-dir",
            str(re_out),
        ]
    )
    assert rc == 0
    re_summary = json.loads((re_out / "suite_summary.json").read_text(encoding="utf-8"))
    assert re_summary["acceptance"]["passed"] is True
    assert re_summary["conditions"] == summary["conditions"]

    # --analyze-only refuses to overwrite non-empty analysis_out_dir.
    with pytest.raises(FileExistsError):
        analyze_multiniche_longrun_suite(suite_dir=suite_dir, analysis_out_dir=re_out)

    # Missing run_record.json forces acceptance.passed == False.
    tamper_missing = tmp_path / "tamper_missing"
    shutil.copytree(suite_dir, tamper_missing)
    (tamper_missing / "runs" / "multiniche_coevolution" / "seed_0" / "run_record.json").unlink()
    missing_summary = analyze_multiniche_longrun_suite(
        suite_dir=tamper_missing, analysis_out_dir=tmp_path / "tamper_missing_out"
    )
    assert missing_summary["acceptance"]["passed"] is False

    # replay_exact_match=None forces acceptance.passed == False.
    tamper_replay = tmp_path / "tamper_replay"
    shutil.copytree(suite_dir, tamper_replay)
    rr_path = tamper_replay / "runs" / "multiniche_coevolution" / "seed_0" / "run_record.json"
    rr = json.loads(rr_path.read_text(encoding="utf-8"))
    rr["replay_exact_match"] = None
    rr_path.write_text(json.dumps(rr), encoding="utf-8")
    replay_summary = analyze_multiniche_longrun_suite(
        suite_dir=tamper_replay, analysis_out_dir=tmp_path / "tamper_replay_out"
    )
    assert replay_summary["acceptance"]["passed"] is False

    # Tiny timeout forces explicit failure and non-zero CLI exit code.
    timeout_dir = tmp_path / "timeout_suite"
    rc_to = multiniche_main(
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
    to_summary = json.loads((timeout_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert to_summary["acceptance"]["passed"] is False


def test_parallel_assay_workers_exact_parity_validation_and_pilot_seed_count(tmp_path: Path):
    cfg = MultiNicheLongRunConfig(
        evolution_steps=35,
        seeds=(0, 1),
        timeout_seconds=120.0,
        assay_steps=30,
        assay_min_post_dev_steps=10,
        assay_max_cells=12,
        rarefaction_depth=2,
    )
    suite_dir = tmp_path / "pilot_src"
    pilot_summary = run_multiniche_longrun_suite(
        cfg=cfg, out_dir=suite_dir, pilot=True, assay_workers=1
    )
    assert pilot_summary["acceptance"]["passed"] is True
    readme_text = (suite_dir / "README.md").read_text(encoding="utf-8")
    assert "x `1` seeds (`[0]`)" in readme_text

    # Invalid assay_workers values must be rejected explicitly.
    for bad_w in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="assay_workers"):
            analyze_multiniche_longrun_suite(
                suite_dir=suite_dir,
                analysis_out_dir=tmp_path / f"bad_w_{bad_w}",
                assay_workers=bad_w,  # type: ignore[arg-type]
            )

    # Exact parity between assay_workers=1 and assay_workers=2 on the same runs.
    out_w1 = tmp_path / "re_w1"
    out_w2 = tmp_path / "re_w2"
    sum_w1 = analyze_multiniche_longrun_suite(
        suite_dir=suite_dir,
        analysis_out_dir=out_w1,
        assay_workers=1,
        assay_tank_b_grid_size_override=95,
    )
    sum_w2 = analyze_multiniche_longrun_suite(
        suite_dir=suite_dir,
        analysis_out_dir=out_w2,
        assay_workers=2,
        assay_tank_b_grid_size_override=95,
    )
    assert sum_w1["assay_workers"] == 1
    assert sum_w2["assay_workers"] == 2
    assert sum_w1["config"]["assay_tank_b_grid_size"] == 95
    assert sum_w2["config"]["assay_tank_b_grid_size"] == 95
    assert sum_w1["acceptance"] == sum_w2["acceptance"]
    assert sum_w1["conditions"] == sum_w2["conditions"]
    assert json.loads((out_w1 / "developmental_assays.json").read_text(encoding="utf-8")) == json.loads(
        (out_w2 / "developmental_assays.json").read_text(encoding="utf-8")
    )
    # tank_b_max_abs_coord is tracked and stays strictly inside 95x95 interior (< 55.8).
    per_run = sum_w2["conditions"]["multiniche_coevolution"]["per_seed_runs"][0]
    assert per_run["tank_b_max_abs_coord"] < 55.8


def test_audit_operable_sensing_and_wiring_25in_byproduct_and_22in_unchanged():
    from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
    from simulation.interpreter_genome import InterpreterGenome

    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    # 1) 25-input direct byproduct sensing to operable P0.bend (output_ids[14] = 39).
    nodes25 = tuple(NodeGene(25 + i, "identity", 0.0) for i in range(15))
    g25_dir = CPPNGenome(
        25, 15, nodes25, (ConnectionGene(23, 39, -2.0),), tuple(range(25, 40))
    )
    res_dir = audit_operable_sensing_and_wiring(g25_dir.to_dict(), g_def.to_dict())
    assert res_dir["direct_byproduct_sensing_reach"] is True
    assert res_dir["state_mediated_byproduct_sensing_reach"] is True
    assert res_dir["active_byproduct_sensing_reach"] is True
    assert res_dir["byproduct_direct_slots"] == ["P0.bend", "P1.bend"]
    assert res_dir["byproduct_mediated_slots"] == ["P0.bend", "P1.bend"]
    assert res_dir["operable_bend_dynamic"] is True

    # 2) 25-input state-mediated byproduct sensing: 23 -> state[0] (25), state[0] input (2) -> P0.reproduce[1] (34).
    g25_med = CPPNGenome(
        25,
        15,
        nodes25,
        (ConnectionGene(23, 25, 1.0), ConnectionGene(2, 34, -3.0)),
        tuple(range(25, 40)),
    )
    res_med = audit_operable_sensing_and_wiring(g25_med.to_dict(), g_def.to_dict())
    assert res_med["direct_byproduct_sensing_reach"] is False
    assert res_med["state_mediated_byproduct_sensing_reach"] is True
    assert res_med["active_byproduct_sensing_reach"] is True
    assert res_med["byproduct_direct_slots"] == []
    assert res_med["byproduct_mediated_slots"] == ["P0.reproduce"]

    # 3) 25-input P2.bend-only wiring (inoperable slot: BENDING_TISSUE_PRESETS[2].max_bend_angle == 0.0) -> False.
    interp_p2_only = InterpreterGenome(
        profiles={
            0: dict(g_def.profiles[0], bend=0),  # raw 0 (node 25): unconnected
            1: dict(g_def.profiles[1], bend=0),  # raw 0 (node 25): unconnected
            2: dict(g_def.profiles[2], bend=14),  # raw 14 (node 39): wired to input 23
        },
        raw_size=15,
        include_reproduce=True,
    )
    res_p2 = audit_operable_sensing_and_wiring(
        g25_dir.to_dict(), interp_p2_only.to_dict()
    )
    assert res_p2["direct_byproduct_sensing_reach"] is False
    assert res_p2["state_mediated_byproduct_sensing_reach"] is False
    assert res_p2["active_byproduct_sensing_reach"] is False
    assert res_p2["byproduct_direct_slots"] == []
    assert res_p2["byproduct_mediated_slots"] == []
    assert res_p2["operable_bend_dynamic"] is False

    # 4) 22-input genome with internal node 22..24 (state[0..2] output nodes) feeding bend (36)
    # must NOT emit any byproduct keys and must keep output keys unchanged.
    nodes22 = tuple(NodeGene(22 + i, "identity", 0.0) for i in range(15))
    g22 = CPPNGenome(
        22,
        15,
        nodes22,
        (ConnectionGene(22, 36, 1.0), ConnectionGene(24, 36, 0.5)),
        tuple(range(22, 37)),
    )
    res_22 = audit_operable_sensing_and_wiring(g22.to_dict(), g_def.to_dict())
    for k in (
        "direct_byproduct_sensing_reach",
        "state_mediated_byproduct_sensing_reach",
        "active_byproduct_sensing_reach",
        "byproduct_direct_slots",
        "byproduct_mediated_slots",
    ):
        assert k not in res_22
    assert res_22["operable_bend_dynamic"] is False

