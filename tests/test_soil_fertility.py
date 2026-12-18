"""Tests for opt-in dynamic soil fertility and niche construction (Diagnostic 13)."""

from __future__ import annotations

import json

import pytest

from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.environment_sensing import (
    chemotaxis_multicellular_genome,
)
from experiments.shared_lifecycle.soil_fertility import (
    SoilFertilityExperimentConfig,
    main as soil_main,
    run_soil_fertility_suite,
)
from simulation.shared_lifecycle import DeathConfig


def test_soil_fertility_config_initial_effective_regen_parity():
    cfg = SoilFertilityExperimentConfig()

    # Part A: all 4 conditions start at identical effective regeneration 0.10.
    r_static = cfg.make_part_a_resource_config("static_soil")
    assert r_static.soil_fertility is None
    assert r_static.regen_per_interval == pytest.approx(0.10)
    for cond in ("humus_only", "depletion_only", "humus_plus_depletion"):
        rc = cfg.make_part_a_resource_config(cond)
        assert rc.soil_fertility is not None
        assert rc.regen_per_interval * rc.soil_fertility.initial_fertility == pytest.approx(0.10)

    # Part B: both conditions start at identical effective regeneration 0.25.
    b_static = cfg.make_part_b_resource_config("evolve_static_soil")
    b_dyn = cfg.make_part_b_resource_config("evolve_dynamic_soil")
    assert b_static.soil_fertility is None
    assert b_dyn.soil_fertility is not None
    assert b_static.regen_per_interval == pytest.approx(0.25)
    assert b_dyn.regen_per_interval * b_dyn.soil_fertility.initial_fertility == pytest.approx(0.25)


def test_soil_fertility_part_a_2x2_causal_separation(tmp_path):
    cfg = SoilFertilityExperimentConfig(part_a_steps=160)
    chemo = chemotaxis_multicellular_genome()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    recs = {}
    for cond in ("static_soil", "humus_only", "depletion_only", "humus_plus_depletion"):
        recs[cond] = run_single_ecology(
            condition=cond,
            seed=0,
            genome=chemo,
            founder_kind="chemotaxis_multicellular_22",
            resource_config=cfg.make_part_a_resource_config(cond),
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.part_a_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=tmp_path / cond,
            verify_replay=True,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
        )
        assert recs[cond]["status"] == "completed"
        assert recs[cond]["replay_exact_match"] is True

    assert recs["static_soil"]["soil_fertility_enabled"] is False
    assert recs["static_soil"]["final_mean_fertility"] == 1.0

    # Positive niche construction (humus_only): enriches soil well above 0.20 and boosts intake.
    assert recs["humus_only"]["soil_fertility_enabled"] is True
    assert recs["humus_only"]["final_mean_fertility"] > 0.35
    assert recs["humus_only"]["peak_max_fertility_observed"] > 0.80
    assert recs["humus_only"]["cumulative_intake"] > recs["static_soil"]["cumulative_intake"]

    # Negative niche construction (depletion_only): depletes soil below 0.20 and lowers intake.
    assert recs["depletion_only"]["soil_fertility_enabled"] is True
    assert recs["depletion_only"]["lowest_min_fertility_observed"] < 0.20
    assert recs["depletion_only"]["final_mean_fertility"] < 0.20
    assert recs["depletion_only"]["cumulative_intake"] < recs["static_soil"]["cumulative_intake"]

    # Combined mosaic (humus_plus_depletion): produces BOTH depleted tiles and fertile oases.
    assert recs["humus_plus_depletion"]["soil_fertility_enabled"] is True
    assert recs["humus_plus_depletion"]["lowest_min_fertility_observed"] < 0.20
    assert recs["humus_plus_depletion"]["peak_max_fertility_observed"] > 0.40


def test_soil_fertility_suite_runs_all_conditions_timeout_and_gif_cli(tmp_path):
    cfg = SoilFertilityExperimentConfig(
        part_a_steps=30,
        part_b_steps=25,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "soil_suite"
    run_soil_fertility_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "soil_niche_comparison.png").is_file()
    assert (out_dir / "soil_evolution_comparison.png").is_file()
    assert (out_dir / "final_soil_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 6  # 4 Part A + 2 Part B

    by_cond = {r["condition"]: r for r in saved["runs"]}
    assert set(by_cond) == {
        "static_soil",
        "humus_only",
        "depletion_only",
        "humus_plus_depletion",
        "evolve_dynamic_soil",
        "evolve_static_soil",
    }
    assert by_cond["static_soil"]["soil_fertility_enabled"] is False
    assert by_cond["humus_only"]["soil_fertility_enabled"] is True
    assert by_cond["evolve_static_soil"]["soil_fertility_enabled"] is False
    assert by_cond["evolve_dynamic_soil"]["soil_fertility_enabled"] is True

    with pytest.raises(FileExistsError):
        run_soil_fertility_suite(out_dir, config=cfg)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = soil_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--part-a-steps",
            "40",
            "--part-b-steps",
            "40",
            "--seeds",
            "0",
            "--timeout-seconds",
            "1e-9",
            "--save-gif",
        ]
    )
    assert exit_code == 1
    assert (timeout_dir / "summary.json").is_file()
    assert not (timeout_dir / "soil_niche_animation.gif").exists()
    summary = json.loads((timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] is False
    assert summary["timeout_run_count"] >= 1
    for rec in summary["runs"]:
        if rec["status"] != "completed":
            agg = summary["condition_aggregates"][rec["condition"]]
            assert agg["failed_runs"] >= 1
            assert agg["completed_runs"] == 0
            assert agg["survived_runs"] == 0

    gif_dir = tmp_path / "soil_gif"
    gif_code = soil_main(
        [
            "--out-dir",
            str(gif_dir),
            "--part-a-steps",
            "10",
            "--gif-only",
        ]
    )
    assert gif_code == 0
    gif_path = gif_dir / "soil_niche_animation.gif"
    assert gif_path.is_file()
    assert gif_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    with pytest.raises(FileExistsError):
        soil_main(
            [
                "--out-dir",
                str(gif_dir),
                "--part-a-steps",
                "10",
                "--gif-only",
            ]
        )
