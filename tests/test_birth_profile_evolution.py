import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.birth_profile_evolution import (
    BirthProfileEvolutionConfig,
    main as bp_evo_main,
    run_birth_profile_evolution_suite,
)


def test_birth_profile_evolution_suite_runs_all_six_conditions_and_replays(tmp_path):
    cfg = BirthProfileEvolutionConfig(
        control_steps=30,
        switch_interval=10,
        seeds=(0,),
        birth_profile_mutation_prob=0.10,
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "bp_evo"
    run_birth_profile_evolution_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "birth_profile_comparison.png").is_file()
    assert (out_dir / "birth_profile_summary.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 6

    expected_conditions = (
        "bp_only_lower_maint",
        "bp_only_equal_maint",
        "bp_cppn_lower_maint",
        "bp_cppn_equal_maint",
        "fixed_bp0_cppn",
        "fixed_bp1_cppn",
    )
    assert set(saved["condition_aggregates"]) == set(expected_conditions)
    for cond in expected_conditions:
        assert saved["condition_aggregates"][cond]["total_runs"] == 1

    by_cond = {rec["condition"]: rec for rec in saved["runs"]}
    for cond, rec in by_cond.items():
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["profile1_agent_births"] == 0
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9
        with np.load(Path(rec["out_dir"]) / "metrics.npz") as metrics:
            for col in (
                "birth_profile0_agents",
                "birth_profile1_agents",
                "cumulative_birth_profile_mutations",
            ):
                assert col in metrics.files
            assert int(metrics["cumulative_birth_profile_mutations"][-1]) == int(
                rec["birth_profile_mutations_total"]
            )
            np.testing.assert_array_equal(
                metrics["birth_profile0_agents"] + metrics["birth_profile1_agents"],
                metrics["active_agents"],
            )

    # CPPN-fixed conditions record zero CPPN mutations; fixed-bp controls record zero bp flips.
    assert by_cond["bp_only_lower_maint"]["total_mutations_recorded"] == 0
    assert by_cond["bp_only_equal_maint"]["total_mutations_recorded"] == 0
    assert by_cond["fixed_bp0_cppn"]["birth_profile_mutations_total"] == 0
    assert by_cond["fixed_bp1_cppn"]["birth_profile_mutations_total"] == 0

    with pytest.raises(FileExistsError):
        run_birth_profile_evolution_suite(out_dir, config=cfg)


def test_birth_profile_evolution_prob_one_fires_mutations_and_matches_series(tmp_path):
    cfg = BirthProfileEvolutionConfig(
        control_steps=40,
        switch_interval=15,
        seeds=(0,),
        birth_profile_mutation_prob=1.0,
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "bp_evo_p1"
    run_birth_profile_evolution_suite(out_dir, config=cfg)
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["all_replays_matched"] is True

    by_cond = {rec["condition"]: rec for rec in saved["runs"]}
    for cond in (
        "bp_only_lower_maint",
        "bp_only_equal_maint",
        "bp_cppn_lower_maint",
        "bp_cppn_equal_maint",
    ):
        rec = by_cond[cond]
        assert rec["birth_profile_mutations_total"] > 0
        assert rec["birth_profile_0_to_1"] > 0
        assert rec["birth_profile_1_to_0"] > 0
        assert rec["first_bp1_birth_interval"] is not None
        assert rec["profile1_agent_births"] == 0
        with np.load(Path(rec["out_dir"]) / "metrics.npz") as metrics:
            assert int(metrics["cumulative_birth_profile_mutations"][-1]) == int(
                rec["birth_profile_mutations_total"]
            )

    assert by_cond["fixed_bp0_cppn"]["birth_profile_mutations_total"] == 0
    assert by_cond["fixed_bp0_cppn"]["first_bp1_birth_interval"] is None
    assert by_cond["fixed_bp1_cppn"]["birth_profile_mutations_total"] == 0
    assert by_cond["fixed_bp1_cppn"]["first_bp1_birth_interval"] == 0


def test_birth_profile_evolution_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        BirthProfileEvolutionConfig(control_steps=0)
    with pytest.raises(ValueError, match="switch_interval"):
        BirthProfileEvolutionConfig(switch_interval=0)
    with pytest.raises(ValueError, match="seeds"):
        BirthProfileEvolutionConfig(seeds=(0, 0))
    for bad_prob in (True, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="birth_profile_mutation_prob"):
            BirthProfileEvolutionConfig(
                birth_profile_mutation_prob=bad_prob  # type: ignore[arg-type]
            )

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = bp_evo_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--control-steps",
            "50",
            "--seeds",
            "0",
            "--timeout-seconds",
            "1e-9",
        ]
    )
    assert exit_code == 1
    summary = json.loads((timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] is False
    assert summary["timeout_run_count"] >= 1
    for rec in summary["runs"]:
        if rec["status"] != "completed":
            agg = summary["condition_aggregates"][rec["condition"]]
            assert agg["failed_runs"] >= 1
            assert agg["survived_runs"] == 0
            assert agg["completed_runs"] == 0

