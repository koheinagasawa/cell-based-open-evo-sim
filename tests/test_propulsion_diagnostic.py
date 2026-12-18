import json
from pathlib import Path

import numpy as np
import pytest

from experiments.physics_diagnostic.propulsion import (
    PropulsionDiagnosticConfig,
    main as propulsion_main,
    run_propulsion_diagnostic_suite,
)


def test_propulsion_diagnostic_suite_converges_replays_and_plots(tmp_path):
    cfg = PropulsionDiagnosticConfig(control_steps=60)
    out_dir = tmp_path / "prop_diag"
    run_propulsion_diagnostic_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "propulsion_comparison.png").is_file()
    assert (out_dir / "propulsion_trajectories.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_passed"] is True
    assert saved["all_replays_matched"] is True

    # Analytical 1st-order convergence checks.
    for key in (
        "analytical_quadratic_decay",
        "analytical_rft_parallel",
        "analytical_rft_perpendicular",
    ):
        a = saved["analytical"][key]
        assert a["passed"] is True
        assert 1.8 <= a["error_ratio"] <= 2.2

    by_case = {c["case"]: c for c in saved["cases"]}
    assert set(by_case) == {
        "rft_l_swimmer",
        "rft_l_swimmer_reversed",
        "rft_l_swimmer_isotropic",
        "rft_l_swimmer_drive_off",
        "quad_asym_chain",
        "quad_asym_chain_reversed",
        "quad_asym_chain_isotropic",
        "quad_asym_chain_drive_off",
        "combined_l_swimmer",
    }

    for rec in by_case.values():
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["half_step_max_pos_diff"] <= cfg.pos_tol
        assert rec["half_step_max_vel_diff"] <= cfg.vel_tol
        with np.load(Path(rec["out_dir"]) / "metrics.npz") as m:
            assert "com_disp" in m.files
            assert len(m["com_disp"]) == cfg.control_steps + 1

    # Isotropic and drive-off controls remain at zero COM displacement.
    for ctrl in (
        "rft_l_swimmer_isotropic",
        "rft_l_swimmer_drive_off",
        "quad_asym_chain_isotropic",
        "quad_asym_chain_drive_off",
    ):
        assert by_case[ctrl]["final_com_disp"] <= 1e-10

    # Active swimmers propel clearly and reverse direction symmetrically.
    assert by_case["rft_l_swimmer"]["final_com_disp"] > 1e-2
    assert by_case["quad_asym_chain"]["final_com_disp"] > 1e-2
    assert by_case["combined_l_swimmer"]["final_com_disp"] > 1e-2

    rft_vec = np.asarray(by_case["rft_l_swimmer"]["final_com_vector"])
    rft_rev = np.asarray(by_case["rft_l_swimmer_reversed"]["final_com_vector"])
    np.testing.assert_allclose(rft_rev, [-rft_vec[1], -rft_vec[0]], atol=1e-10)

    quad_vec = np.asarray(by_case["quad_asym_chain"]["final_com_vector"])
    quad_rev = np.asarray(by_case["quad_asym_chain_reversed"]["final_com_vector"])
    np.testing.assert_allclose(quad_rev, [-quad_vec[0], 0.0], atol=1e-10)

    with pytest.raises(FileExistsError):
        run_propulsion_diagnostic_suite(out_dir, config=cfg)


def test_propulsion_diagnostic_config_validation_and_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        PropulsionDiagnosticConfig(control_steps=0)
    with pytest.raises(ValueError, match="bond_normal_drag"):
        PropulsionDiagnosticConfig(bond_normal_drag=-1.0)
    with pytest.raises(ValueError, match="quadratic_drag"):
        PropulsionDiagnosticConfig(quadratic_drag=True)  # type: ignore[arg-type]

    cli_dir = tmp_path / "cli_prop"
    code = propulsion_main(
        ["--out-dir", str(cli_dir), "--control-steps", "30", "--save-gif"]
    )
    assert code == 0
    assert (cli_dir / "summary.json").is_file()
    assert (cli_dir / "propulsion_animation.gif").is_file()

    # PhysicsFailure during a case records valid JSON with failure_reason and exit code 1.
    fail_dir = tmp_path / "cli_fail"
    fail_code = propulsion_main(
        [
            "--out-dir",
            str(fail_dir),
            "--control-steps",
            "5",
            "--bond-normal-drag",
            "100.0",
        ]
    )
    assert fail_code == 1
    fail_summary = json.loads((fail_dir / "summary.json").read_text(encoding="utf-8"))
    assert fail_summary["all_passed"] is False
    by_case = {c["case"]: c for c in fail_summary["cases"]}
    assert by_case["rft_l_swimmer"]["status"] == "failed"
    assert by_case["rft_l_swimmer"]["failure_reason"] == "drag_stability_limit"
    assert by_case["rft_l_swimmer"]["half_step_max_pos_diff"] is None

