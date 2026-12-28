"""Deterministic tests for Strategy D Slice 5 (M1-a: Local Facultative NEAT Mating)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.shared_lifecycle.local_mating_evolution import (
    LOCAL_MATING_CONDITIONS,
    STAGE2_ELIGIBLE_CONDITIONS,
    LocalMatingEvolutionConfig,
    analyze_local_mating_suite,
    main as slice5_main,
    part_a_expected_dual_edge_genome,
    part_a_founder_a_genome,
    part_a_founder_b_genome,
    run_local_mating_suite,
    run_part_a_recombination_proof,
    verify_local_mating_run_metadata,
)
from experiments.shared_lifecycle.lowkick_olfaction_evolution import (
    LowKickOlfactionConfig,
    probe_functional_chemotaxis,
)
from simulation.cppn import (
    CompatibilityConfig,
    MutationConfig,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import LocalMatingConfig, SeparationConfig


def test_config_roundtrip_explicit_stage2_max_lineages_and_validation():
    # Confirm LowKickOlfactionConfig default is 2 while LocalMatingEvolutionConfig
    # explicitly overrides base_config.stage2_max_lineages_per_run to 1 (max 108 Stage-2 arms).
    assert LowKickOlfactionConfig().stage2_max_lineages_per_run == 2

    cfg = LocalMatingEvolutionConfig()
    assert not isinstance(cfg, LowKickOlfactionConfig)
    assert isinstance(cfg.base_config, LowKickOlfactionConfig)
    assert cfg.base_config.stage2_max_lineages_per_run == 1
    assert cfg.base_config.evo_width == 11
    assert cfg.base_config.evo_height == 11
    assert cfg.base_config.evo_regen_per_interval == pytest.approx(0.55)
    assert cfg.base_config.evo_max_age == 100
    assert cfg.base_config.separation_config == SeparationConfig(1.5, 0.80)
    assert cfg.base_config.evolution_steps == 1500
    assert cfg.base_config.stage2_steps == 400
    assert cfg.base_config.dt == pytest.approx(0.005)
    assert cfg.base_config.repulsion_stiffness == pytest.approx(200.0)
    assert cfg.base_config.max_overlap == pytest.approx(0.45)
    assert cfg.base_config.structural_mutation_config.max_hidden == 12
    assert cfg.base_config.structural_mutation_config.max_connections == 36
    assert cfg.base_config.mutation_config.weight_std == pytest.approx(0.4)
    assert cfg.base_config.structural_mutation_config.add_weight_range == pytest.approx(3.0)
    assert cfg.base_config.pilot_max_cells_cap_hit_rate == pytest.approx(0.05)

    assert cfg.mating_local_config == LocalMatingConfig(
        mating_radius=2.0, crossover_prob=1.0, compatibility_config=None
    )
    assert cfg.mating_speciated_config == LocalMatingConfig(
        mating_radius=2.0,
        crossover_prob=1.0,
        compatibility_config=CompatibilityConfig(distance_threshold=0.75),
    )
    assert cfg.asexual_neat_config == LocalMatingConfig(
        mating_radius=0.0, crossover_prob=1.0, compatibility_config=None
    )
    assert cfg.part_a_founder_positions == ((0.0, -0.6), (0.0, 0.6))
    assert cfg.pilot_max_analysis_minutes == pytest.approx(20.0)

    # Max Stage-2 arms for 3 conditions x 6 seeds x 1 lineage x 3 perturbations x 2 arms = 108
    max_s2 = (
        len(STAGE2_ELIGIBLE_CONDITIONS)
        * len(cfg.base_config.seeds)
        * cfg.base_config.stage2_max_lineages_per_run
        * len(cfg.base_config.stage2_perturbations)
        * 2
    )
    assert max_s2 == 108

    rebuilt = LocalMatingEvolutionConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg
    assert rebuilt.base_config.stage2_max_lineages_per_run == 1

    assert [c.name for c in LOCAL_MATING_CONDITIONS] == [
        "mating_local",
        "mating_speciated",
        "asexual_neat_control",
    ]
    assert STAGE2_ELIGIBLE_CONDITIONS == (
        "mating_local",
        "mating_speciated",
        "asexual_neat_control",
    )

    with pytest.raises(ValueError, match="asexual_neat_config"):
        LocalMatingEvolutionConfig(
            asexual_neat_config=LocalMatingConfig(mating_radius=1.0)
        )
    with pytest.raises(ValueError, match="compatibility_config"):
        LocalMatingEvolutionConfig(
            mating_speciated_config=LocalMatingConfig(
                mating_radius=2.0, compatibility_config=None
            )
        )
    with pytest.raises(ValueError, match="part_a_founder_positions"):
        LocalMatingEvolutionConfig(
            part_a_founder_positions=((0.0, -0.3), (0.0, 0.3))
        )


def test_part_a_vertical_founders_recombination_mechanism_proof(tmp_path):
    # Verify exact founder and recombinant structures & functional chemotaxis probe.
    fa = part_a_founder_a_genome()
    fb = part_a_founder_b_genome()
    dual = part_a_expected_dual_edge_genome()
    interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    assert {(c.source, c.target): c.weight for c in fa.connections}[(23, 34)] == -6.0
    assert (24, 35) not in {(c.source, c.target) for c in fa.connections}
    assert {(c.source, c.target): c.weight for c in fb.connections}[(24, 35)] == -6.0
    assert (23, 34) not in {(c.source, c.target) for c in fb.connections}
    for g in (fa, fb, dual):
        node38 = next(n for n in g.nodes if n.id == 38)
        assert node38.bias == pytest.approx(1.0)

    probe_a = probe_functional_chemotaxis(fa, interp)
    probe_b = probe_functional_chemotaxis(fb, interp)
    probe_dual = probe_functional_chemotaxis(dual, interp)
    assert all(
        float(v["repro_alignment"]) < 0.0 for v in probe_dual["per_gradient"].values()
    )
    assert float(probe_dual["repro_alignment"]) < min(
        float(probe_a["repro_alignment"]), float(probe_b["repro_alignment"])
    ) - 0.1

    # Run short 60-interval Part A proof confirming vertical founders grow without
    # initial bud birth_overlap collision and local mating produces exact dual-edge recombinant.
    cfg = LocalMatingEvolutionConfig(
        base_config=LowKickOlfactionConfig(
            part_a_steps=60,
            stage2_max_lineages_per_run=1,
            timeout_seconds=120.0,
        )
    )
    part_a_dir = tmp_path / "part_a"
    pa = run_part_a_recombination_proof(cfg=cfg, out_dir=part_a_dir)
    assert pa["passed"] is True, f"Part A failed: {pa['reasons']}"

    asex_run = pa["runs"]["part_a_asexual_neat"]
    mate_run = pa["runs"]["part_a_local_mating"]
    assert asex_run["agent_births"] >= 1
    assert asex_run["sexual_births"] == 0
    assert asex_run["dual_edge_recombinant_births"] == 0

    assert mate_run["sexual_births"] >= 1
    assert mate_run["dual_edge_recombinant_births"] >= 1
    assert mate_run["replay_exact_match"] is True
    assert asex_run["replay_exact_match"] is True

    # Confirm BOTH vertical founders budded cleanly in intervals 0..2 without bud birth_overlap.
    for run_name in ("part_a_asexual_neat", "part_a_local_mating"):
        ev_life = json.loads(
            (part_a_dir / run_name / "events_lifecycle.json").read_text(encoding="utf-8")
        )
        early_buds = [
            ev
            for ev in ev_life
            if ev.get("event") == "bud"
            and ev.get("status") == "born"
            and int(ev.get("control_interval", 99)) <= 3
        ]
        bud_agents = {str(ev["agent_id"]) for ev in early_buds}
        assert bud_agents == {"agent-000000", "agent-000001"}

        meta_ok, meta_reasons = verify_local_mating_run_metadata(
            part_a_dir / run_name / "metadata.json",
            expected_cfg=cfg,
            expected_mating_config=(
                cfg.asexual_neat_config
                if run_name == "part_a_asexual_neat"
                else cfg.mating_local_config
            ),
            expected_zero_byproduct_inputs=False,
            expected_founder_kind="part_a_complementary_chem_founders",
            expect_mutations=False,
        )
        assert meta_ok, meta_reasons


def test_suite_smoke_serial_vs_parallel_stage2_analyze_only_and_overwrite_guard(tmp_path):
    # Use elevated add_prob in this 40-step smoke test so evolved lineages acquire
    # active byproduct edges and exercise Stage-2 _run_slice4_worker via cfg.base_config.
    base_cfg = LowKickOlfactionConfig(
        evolution_steps=40,
        part_a_steps=40,
        stage2_steps=30,
        stage2_max_lineages_per_run=1,
        seeds=(0, 1),
        max_cells=32,
        assay_steps=40,
        assay_min_post_dev_steps=15,
        assay_max_cells=16,
        assay_tank_b_grid_size=31,
        timeout_seconds=120.0,
        stage2_timeout_seconds=60.0,
        assay_timeout_seconds=30.0,
        mutation_config=MutationConfig(0.4, 0.3, 0.05, 0.5, 0.1),
        structural_mutation_config=StructuralMutationConfig(
            split_prob=0.15,
            add_prob=0.65,
            max_hidden=12,
            max_connections=36,
            add_weight_range=3.0,
        ),
    )
    cfg = LocalMatingEvolutionConfig(base_config=base_cfg)

    suite_dir = tmp_path / "suite_smoke"
    summary_serial = run_local_mating_suite(
        cfg=cfg,
        out_dir=suite_dir,
        pilot=False,
        assay_workers=1,
    )
    assert summary_serial["acceptance"]["passed"] is True, (
        f"Smoke acceptance failed: {summary_serial['acceptance']['failures']}"
    )
    assert summary_serial["part_a"]["passed"] is True
    assert (suite_dir / "part_a_mechanism.png").is_file()
    assert (suite_dir / "local_mating_comparison.png").is_file()
    assert (suite_dir / "README.md").is_file()

    # Ensure asexual_neat_control enforced sexual_births == 0 on all seeds.
    asex_runs = summary_serial["conditions"]["asexual_neat_control"]["per_seed_runs"]
    assert len(asex_runs) == 2
    assert all(int(r["sexual_births"]) == 0 for r in asex_runs)

    # Ensure Stage-2 actually evaluated at least one evolved representative!
    assert summary_serial["stage2_summary"]["total_evaluated_representatives"] > 0
    assert summary_serial["measured_stage2_arms"] > 0

    # FileExistsError guard on non-empty suite directory.
    with pytest.raises(FileExistsError):
        run_local_mating_suite(cfg=cfg, out_dir=suite_dir, pilot=False, assay_workers=1)

    # --analyze-only with assay_workers=2 must match serial results identically and exercise
    # Slice 4's _run_slice4_worker via cfg.base_config!
    an_dir_par = tmp_path / "analyze_parallel"
    rc = slice5_main(
        [
            "--out-dir",
            str(suite_dir),
            "--analyze-only",
            "--analysis-out-dir",
            str(an_dir_par),
            "--assay-workers",
            "2",
        ]
    )
    assert rc == 0
    summary_par = json.loads(
        (an_dir_par / "suite_summary.json").read_text(encoding="utf-8")
    )
    assert summary_par["acceptance"]["passed"] is True
    assert summary_par["measured_stage2_arms"] == summary_serial["measured_stage2_arms"]
    assert (an_dir_par / "part_a_mechanism.png").is_file()
    assert (an_dir_par / "local_mating_comparison.png").is_file()

    # Compare semantic analysis outputs between assay_workers=1 and assay_workers=2.
    assert summary_par["conditions"] == summary_serial["conditions"]
    for cname in STAGE2_ELIGIBLE_CONDITIONS:
        s_cond = summary_serial["stage2_summary"]["by_condition"][cname]
        p_cond = summary_par["stage2_summary"]["by_condition"][cname]
        assert p_cond["classification_counts"] == s_cond["classification_counts"]
        assert p_cond["evaluated_representatives"] == s_cond["evaluated_representatives"]

    # FileExistsError guard on non-empty --analysis-out-dir.
    with pytest.raises(FileExistsError):
        analyze_local_mating_suite(
            suite_dir=suite_dir, analysis_out_dir=an_dir_par, assay_workers=1
        )
