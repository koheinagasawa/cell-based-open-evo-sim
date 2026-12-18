import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.resource_diffusion import (
    ResourceDiffusionConfig,
    main as diff_main,
    run_resource_diffusion_suite,
)


def test_resource_diffusion_suite_runs_all_six_conditions_and_replays(tmp_path):
    cfg = ResourceDiffusionConfig(
        control_steps=45,
        switch_interval=15,
        max_age=10,
        diffusion_rate=0.10,
        corpse_return_fraction=0.8,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "res_diff"
    run_resource_diffusion_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "diffusion_comparison.png").is_file()
    assert (out_dir / "diffusion_summary.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 6

    expected_conditions = (
        "multicell_d0_c0",
        "multicell_d0_c8",
        "multicell_d10_c0",
        "multicell_d10_c8",
        "unicell_d10_c0",
        "unicell_d10_c8",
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
            for col in ("resource_diffused", "cumulative_resource_diffused"):
                assert col in metrics.files
            assert float(metrics["cumulative_resource_diffused"][-1]) == pytest.approx(
                float(rec["cumulative_resource_diffused"]), abs=1e-9
            )

    assert by_cond["multicell_d0_c0"]["cumulative_resource_diffused"] == 0.0
    assert by_cond["multicell_d0_c8"]["cumulative_resource_diffused"] == 0.0
    for cond in (
        "multicell_d10_c0",
        "multicell_d10_c8",
        "unicell_d10_c0",
        "unicell_d10_c8",
    ):
        assert by_cond[cond]["cumulative_resource_diffused"] > 0.0

    assert by_cond["multicell_d0_c0"]["cumulative_corpse_energy_returned"] == 0.0
    assert by_cond["multicell_d10_c0"]["cumulative_corpse_energy_returned"] == 0.0
    assert by_cond["unicell_d10_c0"]["cumulative_corpse_energy_returned"] == 0.0
    assert by_cond["multicell_d0_c8"]["cumulative_corpse_energy_returned"] > 0.0
    assert by_cond["multicell_d10_c8"]["cumulative_corpse_energy_returned"] > 0.0
    assert by_cond["unicell_d10_c8"]["cumulative_corpse_energy_returned"] > 0.0

    with pytest.raises(FileExistsError):
        run_resource_diffusion_suite(out_dir, config=cfg)


def test_resource_diffusion_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        ResourceDiffusionConfig(control_steps=0)
    with pytest.raises(ValueError, match="max_age"):
        ResourceDiffusionConfig(max_age=0)
    with pytest.raises(ValueError, match="diffusion_rate"):
        ResourceDiffusionConfig(diffusion_rate=0.3)
    with pytest.raises(ValueError, match="diffusion_rate"):
        ResourceDiffusionConfig(diffusion_rate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="corpse_return_fraction"):
        ResourceDiffusionConfig(corpse_return_fraction=1.5)
    with pytest.raises(ValueError, match="seeds"):
        ResourceDiffusionConfig(seeds=(0, 0))

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = diff_main(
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
