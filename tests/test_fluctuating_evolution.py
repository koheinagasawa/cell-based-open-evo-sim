import json

import pytest

from experiments.shared_lifecycle.fluctuating_evolution import (
    FluctuatingEvolutionConfig,
    main as evo_main,
    run_fluctuating_evolution_suite,
)


def test_fluctuating_evolution_suite_runs_all_groups_aggregates_and_replays(tmp_path):
    cfg = FluctuatingEvolutionConfig(
        control_steps=20,
        switch_interval=10,
        mutate_seeds=(0, 1),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "fluct_evo"
    summary = run_fluctuating_evolution_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "evolution_comparison.png").is_file()
    assert (out_dir / "evolution_summary.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 11  # 5 mutated groups x 2 seeds + 1 clone

    expected_groups = (
        "flip_multicell_mutate",
        "static_multicell_mutate",
        "flip_soma_mutate",
        "flip_unicell_mutate",
        "static_unicell_mutate",
        "flip_multicell_clone",
    )
    assert set(saved["condition_aggregates"]) == set(expected_groups)
    for group in expected_groups:
        agg = saved["condition_aggregates"][group]
        expected_n = 1 if group == "flip_multicell_clone" else 2
        assert agg["total_runs"] == expected_n

    for rec in saved["runs"]:
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9
        assert "final_cells_per_agent_histogram" in rec
        if rec["condition"] == "flip_soma_mutate":
            assert rec["profile1_agent_births"] == 0

    clone_run = next(r for r in saved["runs"] if r["condition"] == "flip_multicell_clone")
    assert clone_run["total_mutations_recorded"] == 0
    assert clone_run["unique_genome_hashes_total"] == 1

    # Non-empty output directory is protected against overwrite.
    with pytest.raises(FileExistsError):
        run_fluctuating_evolution_suite(out_dir, config=cfg)


def test_fluctuating_evolution_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        FluctuatingEvolutionConfig(control_steps=0)
    with pytest.raises(ValueError, match="switch_interval"):
        FluctuatingEvolutionConfig(switch_interval=0)
    with pytest.raises(ValueError, match="mutate_seeds"):
        FluctuatingEvolutionConfig(mutate_seeds=(0, 0))

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = evo_main(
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
