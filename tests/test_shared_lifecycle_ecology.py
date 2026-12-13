import json
from pathlib import Path

import pytest

from experiments.shared_lifecycle.ecology import (
    FiniteEcologyConfig,
    minimal_reproducer_genome,
    random_lifecycle_genome,
    run_finite_ecology_suite,
    run_single_ecology,
)
from simulation.cppn import MutationConfig
from simulation.shared_lifecycle import DeathConfig, EnergyCostConfig, ResourceGridConfig, SeparationConfig


def test_founders_match_18_11_contract_and_are_deterministic():
    f1 = minimal_reproducer_genome()
    f2 = minimal_reproducer_genome()
    assert (f1.input_size, f1.output_size) == (18, 11)
    assert f1.to_dict() == f2.to_dict()

    r0_a = random_lifecycle_genome(0)
    r0_b = random_lifecycle_genome(0)
    r1 = random_lifecycle_genome(1)
    assert (r0_a.input_size, r0_a.output_size) == (18, 11)
    assert r0_a.to_dict() == r0_b.to_dict()
    assert r0_a.to_dict() != r1.to_dict()


def test_single_ecology_run_tracks_conservation_post_initial_births_and_replay(tmp_path):
    cfg = FiniteEcologyConfig(
        control_steps=25,
        timeout_seconds=60.0,
        mutate_seeds=(0,),
        random_seeds=(0,),
    )
    out_dir = tmp_path / "single_run"
    result = run_single_ecology(
        condition="regen_aged_mutate",
        seed=0,
        genome=minimal_reproducer_genome(),
        founder_kind="minimal_reproducer",
        resource_config=cfg.make_resource_config(regen_per_interval=0.5),
        cost_config=cfg.cost_config,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=20),
        separation_config=cfg.separation_config,
        mutation_config=cfg.mutation_config,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.control_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=out_dir,
        verify_replay=True,
    )

    assert result["status"] == "completed"
    assert result["completed_intervals"] == 25
    assert result["replay_exact_match"] is True
    assert result["agent_births"] >= 2
    assert result["max_generation"] >= 2
    assert result["cumulative_intake"] > cfg.initial_energy
    assert result["post_initial_energy_agent_births"] >= 1
    assert result["max_resource_conservation_error"] < 1e-9
    assert result["max_cell_energy_conservation_error"] < 1e-9
    assert result["unique_genome_hashes_total"] >= 2

    for name in (
        "metrics.csv",
        "metrics.npz",
        "events.json",
        "lineage.json",
        "metadata.json",
        "final_snapshot.json",
    ):
        assert (out_dir / name).is_file()


def test_finite_ecology_suite_saves_artifacts_controls_and_plots(tmp_path):
    cfg = FiniteEcologyConfig(
        control_steps=20,
        timeout_seconds=60.0,
        max_age=15,
        mutate_seeds=(0,),
        random_seeds=(0, 1),
    )
    out_dir = tmp_path / "suite"
    summary = run_finite_ecology_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "ecology_comparison.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["config"]["control_steps"] == 20
    runs_by_key = {(r["condition"], r["seed"]): r for r in saved["runs"]}
    assert ("regen_starve_clone", 0) in runs_by_key
    assert ("regen_starve_mutate", 0) in runs_by_key
    assert ("regen_aged_clone", 0) in runs_by_key
    assert ("regen_aged_mutate", 0) in runs_by_key
    assert ("no_regen_control", 0) in runs_by_key
    assert ("random_diagnostic", 0) in runs_by_key
    assert ("random_diagnostic", 1) in runs_by_key

    for key in (
        ("regen_starve_clone", 0),
        ("regen_starve_mutate", 0),
        ("regen_aged_clone", 0),
        ("regen_aged_mutate", 0),
        ("no_regen_control", 0),
    ):
        run = runs_by_key[key]
        assert run["status"] == "completed"
        assert run["replay_exact_match"] is True
        assert run["max_resource_conservation_error"] < 1e-9
        assert run["max_cell_energy_conservation_error"] < 1e-9

    assert runs_by_key[("no_regen_control", 0)]["cumulative_regenerated"] == pytest.approx(0.0)
    assert runs_by_key[("regen_aged_clone", 0)]["cumulative_regenerated"] > 0.0
    assert summary["all_completed"] is True
    assert summary["failed_run_count"] == 0
    assert summary["all_replays_matched"] is True

    # Non-empty output directories must not be overwritten.
    with pytest.raises(FileExistsError):
        run_finite_ecology_suite(out_dir, config=cfg)


def test_ecology_config_validation_overwrite_guard_and_timeout_handling(tmp_path):
    from experiments.shared_lifecycle.ecology import main as ecology_main

    with pytest.raises(ValueError, match="control_steps"):
        FiniteEcologyConfig(control_steps=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        FiniteEcologyConfig(timeout_seconds=-1.0)
    with pytest.raises(ValueError, match="max_age"):
        FiniteEcologyConfig(max_age=0)
    with pytest.raises(ValueError, match="mutate_seeds"):
        FiniteEcologyConfig(mutate_seeds=(0, 0))

    # Non-empty single run directory is rejected.
    busy_dir = tmp_path / "busy"
    busy_dir.mkdir()
    (busy_dir / "existing.txt").write_text("keep", encoding="utf-8")
    cfg = FiniteEcologyConfig(control_steps=5)
    with pytest.raises(FileExistsError):
        run_single_ecology(
            condition="regen_aged_clone",
            seed=0,
            genome=minimal_reproducer_genome(),
            founder_kind="minimal_reproducer",
            resource_config=cfg.make_resource_config(),
            cost_config=cfg.cost_config,
            death_config=DeathConfig(kill_at_zero_energy=True, max_age=10),
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.control_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=busy_dir,
            verify_replay=False,
        )

    # Tiny wall-clock timeout saves failure.json and skips replay mismatch crash.
    timeout_dir = tmp_path / "timeout_run"
    timeout_rec = run_single_ecology(
        condition="regen_aged_clone",
        seed=0,
        genome=minimal_reproducer_genome(),
        founder_kind="minimal_reproducer",
        resource_config=cfg.make_resource_config(),
        cost_config=cfg.cost_config,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=10),
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=200,
        timeout_seconds=1e-9,
        out_dir=timeout_dir,
        verify_replay=True,
    )
    assert timeout_rec["status"] == "failed"
    assert timeout_rec["failure_reason"] == "timeout"
    assert timeout_rec["replay_exact_match"] is None
    assert (timeout_dir / "failure.json").is_file()
    assert (timeout_dir / "metadata.json").is_file()

    # CLI returns non-zero when any run fails (timeout).
    cli_timeout_dir = tmp_path / "cli_timeout"
    exit_code = ecology_main(
        [
            "--out-dir",
            str(cli_timeout_dir),
            "--control-steps",
            "50",
            "--timeout-seconds",
            "1e-9",
        ]
    )
    assert exit_code == 1
    cli_summary = json.loads((cli_timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert cli_summary["all_completed"] is False
    assert cli_summary["timeout_run_count"] >= 1

