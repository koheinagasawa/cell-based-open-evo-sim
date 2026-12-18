import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.structural_evolution import (
    StructuralEvolutionConfig,
    main as struct_evo_main,
    run_structural_evolution_suite,
)
from simulation.cppn import StructuralMutationConfig


def test_structural_evolution_suite_runs_all_five_conditions_and_replays(tmp_path):
    cfg = StructuralEvolutionConfig(
        control_steps=30,
        switch_interval=10,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "struct_evo"
    run_structural_evolution_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "structural_comparison.png").is_file()
    assert (out_dir / "structural_summary.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 5

    expected_conditions = (
        "multicell_struct_only",
        "multicell_param_only",
        "multicell_param_plus_struct",
        "unicell_param_only",
        "unicell_param_plus_struct",
    )
    assert set(saved["condition_aggregates"]) == set(expected_conditions)
    for cond in expected_conditions:
        agg = saved["condition_aggregates"][cond]
        assert agg["total_runs"] == 1
        assert agg["completed_runs"] == 1
        assert agg["failed_runs"] == 0

    by_cond = {rec["condition"]: rec for rec in saved["runs"]}
    for rec in by_cond.values():
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9
        with np.load(Path(rec["out_dir"]) / "metrics.npz") as metrics:
            for col in (
                "mean_hidden_nodes",
                "mean_connections",
                "cumulative_structural_mutations",
            ):
                assert col in metrics.files
            assert int(metrics["cumulative_structural_mutations"][-1]) == int(
                rec["structural_mutations_total"]
            )

    # Struct-only has zero parameter mutations; param-only controls have zero structural ops.
    assert by_cond["multicell_struct_only"]["total_mutations_recorded"] == 0
    assert by_cond["multicell_param_only"]["structural_mutations_total"] == 0
    assert by_cond["unicell_param_only"]["structural_mutations_total"] == 0

    with pytest.raises(FileExistsError):
        run_structural_evolution_suite(out_dir, config=cfg)


def test_structural_evolution_forced_firing_matches_lineage_and_series(tmp_path):
    cfg = StructuralEvolutionConfig(
        control_steps=40,
        switch_interval=15,
        seeds=(0,),
        structural_mutation_config=StructuralMutationConfig(0.5, 0.5, 6, 20, 1.0),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "struct_evo_fire"
    run_structural_evolution_suite(out_dir, config=cfg)
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["all_replays_matched"] is True

    by_cond = {rec["condition"]: rec for rec in saved["runs"]}
    for cond in (
        "multicell_struct_only",
        "multicell_param_plus_struct",
        "unicell_param_plus_struct",
    ):
        rec = by_cond[cond]
        assert rec["structural_mutations_total"] > 0
        assert (
            rec["structural_splits_applied"] + rec["structural_adds_applied"]
            == rec["structural_mutations_total"]
        )
        assert rec["max_connections_observed"] > (
            9 if cond.startswith("unicell") else 10
        )
        with np.load(Path(rec["out_dir"]) / "metrics.npz") as metrics:
            assert int(metrics["cumulative_structural_mutations"][-1]) == int(
                rec["structural_mutations_total"]
            )

    assert by_cond["multicell_param_only"]["structural_mutations_total"] == 0
    assert by_cond["unicell_param_only"]["structural_mutations_total"] == 0


def test_structural_evolution_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        StructuralEvolutionConfig(control_steps=0)
    with pytest.raises(ValueError, match="switch_interval"):
        StructuralEvolutionConfig(switch_interval=0)
    with pytest.raises(ValueError, match="seeds"):
        StructuralEvolutionConfig(seeds=(0, 0))

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = struct_evo_main(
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
