import json

import pytest

from experiments.shared_lifecycle.fluctuating_ecology import (
    FluctuatingEcologyConfig,
    main as fluctuating_main,
    run_fluctuating_ecology_suite,
)


def test_fluctuating_ecology_suite_runs_all_six_conditions_and_replays(tmp_path):
    cfg = FluctuatingEcologyConfig(
        control_steps=25,
        switch_interval=10,
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "fluctuating_suite"
    summary = run_fluctuating_ecology_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "fluctuating_comparison.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True

    expected_conditions = (
        "flip_unicell",
        "flip_omnipotent_transfer",
        "flip_soma_lower_maint_transfer",
        "flip_omnipotent_no_transfer",
        "flip_soma_no_transfer",
        "static_unicell_control",
    )
    by_cond = {r["condition"]: r for r in saved["runs"]}
    assert set(by_cond) == set(expected_conditions)

    for cond in expected_conditions:
        rec = by_cond[cond]
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9

    # Differentiated conditions have zero Profile 1 births.
    assert by_cond["flip_soma_lower_maint_transfer"]["profile1_agent_births"] == 0
    assert by_cond["flip_soma_no_transfer"]["profile1_agent_births"] == 0
    # Transfer vs no-transfer separation holds.
    assert by_cond["flip_omnipotent_transfer"]["cumulative_bond_energy_transferred"] > 0.0
    assert by_cond["flip_soma_lower_maint_transfer"]["cumulative_bond_energy_transferred"] > 0.0
    assert by_cond["flip_omnipotent_no_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)
    assert by_cond["flip_soma_no_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)

    # Non-empty output directory is protected against overwrite.
    with pytest.raises(FileExistsError):
        run_fluctuating_ecology_suite(out_dir, config=cfg)


def test_fluctuating_ecology_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="switch_interval"):
        FluctuatingEcologyConfig(switch_interval=0)
    with pytest.raises(ValueError, match="bond_energy_transfer_rate"):
        FluctuatingEcologyConfig(bond_energy_transfer_rate=0.4)
    with pytest.raises(ValueError, match="capacity"):
        FluctuatingEcologyConfig(capacity=-1.0)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = fluctuating_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--control-steps",
            "50",
            "--timeout-seconds",
            "1e-9",
        ]
    )
    assert exit_code == 1
    summary = json.loads((timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] is False
    assert summary["timeout_run_count"] >= 1
