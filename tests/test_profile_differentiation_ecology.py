import json

import pytest

from experiments.shared_lifecycle.profile_differentiation_ecology import (
    ProfileDifferentiationConfig,
    main as profile_diff_main,
    run_profile_differentiation_suite,
)


def test_profile_differentiation_suite_runs_all_six_conditions_and_replays(tmp_path):
    cfg = ProfileDifferentiationConfig(control_steps=20, timeout_seconds=60.0)
    out_dir = tmp_path / "profile_diff_suite"
    summary = run_profile_differentiation_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "profile_differentiation_comparison.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True

    expected_conditions = (
        "omnipotent_multicell_transfer",
        "soma_interp_only_transfer",
        "soma_lower_maint_transfer",
        "soma_interp_no_transfer",
        "soma_lower_maint_no_transfer",
        "unicell_baseline_transfer",
    )
    by_cond = {r["condition"]: r for r in saved["runs"]}
    assert set(by_cond) == set(expected_conditions)

    for cond in expected_conditions:
        rec = by_cond[cond]
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9

    # Differentiated conditions must actually produce Profile 1 cells and zero Profile 1 births.
    for cond in (
        "soma_interp_only_transfer",
        "soma_lower_maint_transfer",
        "soma_interp_no_transfer",
        "soma_lower_maint_no_transfer",
    ):
        rec = by_cond[cond]
        assert rec["birth_profile"] == 1
        assert rec["profile_one_reproduce_enabled"] is False
        assert rec["profile1_agent_births"] == 0
        assert rec["buds"] >= 1
        assert rec["final_profile1_cells"] >= 1

    # Transfer controls isolate bond energy flow cleanly.
    assert by_cond["soma_interp_only_transfer"]["cumulative_bond_energy_transferred"] > 0.0
    assert by_cond["soma_lower_maint_transfer"]["cumulative_bond_energy_transferred"] > 0.0
    assert by_cond["soma_interp_no_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)
    assert by_cond["soma_lower_maint_no_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)

    # Omnipotent and unicell baselines have no Profile 1 cells.
    assert by_cond["omnipotent_multicell_transfer"]["final_profile1_cells"] == 0
    assert by_cond["unicell_baseline_transfer"]["final_profile1_cells"] == 0
    assert by_cond["unicell_baseline_transfer"]["buds"] == 0

    # Non-empty output directory is protected against overwrite.
    with pytest.raises(FileExistsError):
        run_profile_differentiation_suite(out_dir, config=cfg)


def test_profile_differentiation_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        ProfileDifferentiationConfig(control_steps=0)
    with pytest.raises(ValueError, match="soma_maintenance_cost"):
        ProfileDifferentiationConfig(soma_maintenance_cost=-0.1)
    with pytest.raises(ValueError, match="bond_energy_transfer_rate"):
        ProfileDifferentiationConfig(bond_energy_transfer_rate=0.5)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = profile_diff_main(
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
