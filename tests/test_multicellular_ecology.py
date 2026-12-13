import json

import pytest

from experiments.shared_lifecycle.multicellular_ecology import (
    MulticellularEcologyConfig,
    main as multicell_main,
    make_checkerboard_regen_map,
    minimal_multicellular_reproducer_genome,
    run_multicellular_ecology_suite,
)
from simulation.shared_lifecycle import EnergyCostConfig, SharedLifecycleWorld


def test_multicellular_founder_and_checkerboard_map_contracts():
    g1 = minimal_multicellular_reproducer_genome()
    g2 = minimal_multicellular_reproducer_genome()
    assert (g1.input_size, g1.output_size) == (18, 11)
    assert g1.to_dict() == g2.to_dict()

    # Under ecology costs (reproduce_min_energy=4.0), step 1 buds one bonded partner
    # and both cells stop budding on step 2 once mask[0] == 1.
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        contraction_cost_rate=0.2,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    world = SharedLifecycleWorld(
        g1, seed=0, initial_energy=6.0, energy_max=8.0, cost_config=cost_cfg
    )
    world.step()
    assert len(world.root_agent.cells) == 2
    assert len(world.agents) == 1
    assert len(world.physics_solver.bonds) == 1
    world.step()
    assert len(world.root_agent.cells) == 2
    assert len(world.physics_solver.bonds) == 1

    # Checkerboard regen map has rich center (4, 4) and mean near 0.5 on 9x9.
    rmap = make_checkerboard_regen_map(9, 9, rich=0.9, poor=0.1)
    assert len(rmap) == 9
    assert all(len(row) == 9 for row in rmap)
    assert rmap[4][4] == pytest.approx(0.9)
    assert rmap[4][5] == pytest.approx(0.1)
    assert rmap[5][4] == pytest.approx(0.1)
    mean_regen = sum(sum(row) for row in rmap) / 81.0
    assert 0.49 <= mean_regen <= 0.51


def test_multicellular_ecology_suite_runs_controls_replays_and_plots(tmp_path):
    cfg = MulticellularEcologyConfig(control_steps=20, timeout_seconds=60.0)
    out_dir = tmp_path / "multicell_suite"
    summary = run_multicellular_ecology_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "multicellular_comparison.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True

    by_cond = {r["condition"]: r for r in saved["runs"]}
    expected_conditions = (
        "patchy_multicell_transfer",
        "patchy_multicell_no_transfer",
        "patchy_unicell_transfer",
        "uniform_multicell_transfer",
        "uniform_unicell_no_transfer",
        "no_regen_multicell_transfer",
    )
    assert set(by_cond) == set(expected_conditions)

    for cond in expected_conditions:
        rec = by_cond[cond]
        assert rec["status"] == "completed"
        assert rec["replay_exact_match"] is True
        assert rec["max_resource_conservation_error"] < 1e-9
        assert rec["max_cell_energy_conservation_error"] < 1e-9

    # Mechanism checks:
    # - Multicell founders actually bud and reach >= 2 cells per agent.
    assert by_cond["patchy_multicell_transfer"]["buds"] >= 1
    assert by_cond["patchy_multicell_transfer"]["max_cells_per_agent_observed"] >= 2
    assert by_cond["patchy_multicell_transfer"]["cumulative_bond_energy_transferred"] > 0.0
    # - Without transfer, bond_energy_transferred stays strictly 0.
    assert by_cond["patchy_multicell_no_transfer"]["buds"] >= 1
    assert by_cond["patchy_multicell_no_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)
    # - Unicell founder has 0 buds and 0 bond energy transfer even with k > 0.
    assert by_cond["patchy_unicell_transfer"]["buds"] == 0
    assert by_cond["patchy_unicell_transfer"]["cumulative_bond_energy_transferred"] == pytest.approx(0.0)
    # - Depletion control has 0 regeneration.
    assert by_cond["no_regen_multicell_transfer"]["cumulative_regenerated"] == pytest.approx(0.0)

    # Non-empty output directory is protected against overwrite.
    with pytest.raises(FileExistsError):
        run_multicellular_ecology_suite(out_dir, config=cfg)


def test_multicellular_ecology_config_validation_and_timeout_cli(tmp_path):
    with pytest.raises(ValueError, match="control_steps"):
        MulticellularEcologyConfig(control_steps=0)
    with pytest.raises(ValueError, match="bond_energy_transfer_rate"):
        MulticellularEcologyConfig(bond_energy_transfer_rate=0.3)
    with pytest.raises(ValueError, match="rich_regen"):
        MulticellularEcologyConfig(rich_regen=-0.1)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = multicell_main(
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
