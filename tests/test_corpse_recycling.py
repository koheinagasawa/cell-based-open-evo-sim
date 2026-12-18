import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.corpse_recycling import (
    CorpseRecyclingConfig,
    main as corpse_main,
    run_corpse_recycling_suite,
)


def test_corpse_recycling_suite_runs_all_four_conditions_and_replays(tmp_path):
    cfg = CorpseRecyclingConfig(
        control_steps=45,
        switch_interval=15,
        max_age=10,
        corpse_return_fraction=0.8,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "corpse_evo"
    run_corpse_recycling_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "corpse_comparison.png").is_file()
    assert (out_dir / "corpse_summary.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 4

    expected_conditions = (
        "unicell_no_corpse",
        "unicell_corpse_return",
        "multicell_no_corpse",
        "multicell_corpse_return",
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
            for col in ("corpse_energy_returned", "cumulative_corpse_energy_returned"):
                assert col in metrics.files
            assert float(metrics["cumulative_corpse_energy_returned"][-1]) == pytest.approx(
                float(rec["cumulative_corpse_energy_returned"]), abs=1e-9
            )

    assert by_cond["unicell_no_corpse"]["cumulative_corpse_energy_returned"] == 0.0
    assert by_cond["multicell_no_corpse"]["cumulative_corpse_energy_returned"] == 0.0
    assert by_cond["unicell_corpse_return"]["cumulative_corpse_energy_returned"] > 0.0
    assert by_cond["multicell_corpse_return"]["cumulative_corpse_energy_returned"] > 0.0

    with pytest.raises(FileExistsError):
        run_corpse_recycling_suite(out_dir, config=cfg)


def test_corpse_recycling_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        CorpseRecyclingConfig(control_steps=0)
    with pytest.raises(ValueError, match="max_age"):
        CorpseRecyclingConfig(max_age=0)
    with pytest.raises(ValueError, match="corpse_return_fraction"):
        CorpseRecyclingConfig(corpse_return_fraction=1.5)
    with pytest.raises(ValueError, match="corpse_return_fraction"):
        CorpseRecyclingConfig(corpse_return_fraction=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seeds"):
        CorpseRecyclingConfig(seeds=(0, 0))

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = corpse_main(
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
