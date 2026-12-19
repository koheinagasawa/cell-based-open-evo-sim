"""Tests for Diagnostic 15 minimal 2-resource cross-feeding experiment suite."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from experiments.shared_lifecycle.crossfeeding import (
    CrossFeedingConfig,
    energy_gated_sensing_genome,
    main as crossfeeding_main,
    run_crossfeeding_suite,
    save_crossfeeding_gif,
)
from experiments.shared_lifecycle.ecology import run_single_ecology
from simulation.shared_lifecycle import DeathConfig


def test_crossfeeding_config_validation():
    cfg = CrossFeedingConfig()
    assert cfg.part_a_steps == 300
    assert cfg.part_b_steps == 300
    assert cfg.excretion_fraction == 0.80
    assert cfg.metabolism_mutation_prob == 0.10
    assert cfg.seeds == (0, 1, 2, 3, 4)

    # Verify energy_gated_sensing_genome gates bud_gate (26) & reproduce_gate (30),
    # leaving bud_dx (27) untouched.
    g = energy_gated_sensing_genome()
    node_map = {n.id: n for n in g.nodes}
    assert node_map[26].activation == "tanh"
    assert node_map[27].activation == "identity"
    assert node_map[30].activation == "tanh"
    pairs = {(c.source, c.target) for c in g.connections}
    assert (21, 26) in pairs
    assert (21, 30) in pairs
    assert (21, 27) not in pairs

    with pytest.raises(ValueError, match="part_a_steps"):
        CrossFeedingConfig(part_a_steps=0)
    with pytest.raises(ValueError, match="part_b_steps"):
        CrossFeedingConfig(part_b_steps=1001)
    with pytest.raises(ValueError, match="timeout_seconds"):
        CrossFeedingConfig(timeout_seconds=0.0)
    with pytest.raises(ValueError, match="seeds"):
        CrossFeedingConfig(seeds=(0, 0))
    with pytest.raises(ValueError, match="excretion_fraction"):
        CrossFeedingConfig(excretion_fraction=1.5)
    with pytest.raises(ValueError, match="metabolism_mutation_prob"):
        CrossFeedingConfig(metabolism_mutation_prob=-0.1)


def test_crossfeeding_part_a_obligate_dependency_and_excretion_control(tmp_path):
    cfg = CrossFeedingConfig(part_a_steps=120, seeds=(0,))
    founder = energy_gated_sensing_genome()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=cfg.max_age,
        corpse_return_fraction=cfg.corpse_return_fraction,
    )

    # 1) Type 1 alone on rich Resource A with B=0 starves with zero intake.
    rec_t1 = run_single_ecology(
        condition="type1_alone",
        seed=0,
        genome=founder,
        founder_kind="energy_gated_sensing_22",
        resource_config=cfg.make_resource_config(excretion_fraction=cfg.excretion_fraction),
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.part_a_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=tmp_path / "type1_alone",
        verify_replay=True,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=True,
        initial_metabolism_type=1,
    )
    assert rec_t1["extinct"] is True
    assert rec_t1["cumulative_intake"] == 0.0
    assert rec_t1["cumulative_intake_a"] == 0.0
    assert rec_t1["cumulative_intake_b"] == 0.0
    assert rec_t1["replay_exact_match"] is True

    # 2) Coculture with excretion=0 control: Type 1 gets zero Resource B and never reproduces.
    rec_zero = run_single_ecology(
        condition="coculture_no_excretion",
        seed=0,
        genome=founder,
        founder_kind="energy_gated_sensing_22",
        resource_config=cfg.make_resource_config(excretion_fraction=0.0),
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.part_a_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=tmp_path / "coculture_zero",
        verify_replay=True,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=True,
        second_genome=founder,
        founder_positions=cfg.part_a_founder_positions,
        initial_metabolism_type=0,
        second_metabolism_type=1,
    )
    assert rec_zero["cumulative_byproduct_excreted"] == 0.0
    assert rec_zero["cumulative_intake_b"] == 0.0
    assert rec_zero["final_type1_agents"] == 0
    assert rec_zero["type1_parent_births"] == 0
    assert rec_zero["replay_exact_match"] is True

    # 3) Coculture with excretion=0.80: Type 0 + Type 1 coexist, intake_b > 0, conservation exact.
    rec_co = run_single_ecology(
        condition="coculture_crossfeeding",
        seed=0,
        genome=founder,
        founder_kind="energy_gated_sensing_22",
        resource_config=cfg.make_resource_config(excretion_fraction=cfg.excretion_fraction),
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.part_a_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=tmp_path / "coculture_on",
        verify_replay=True,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=True,
        second_genome=founder,
        founder_positions=cfg.part_a_founder_positions,
        initial_metabolism_type=0,
        second_metabolism_type=1,
    )
    assert rec_co["status"] == "completed"
    assert rec_co["final_coexistence"] is True
    assert rec_co["coexistence_intervals"] == cfg.part_a_steps
    assert rec_co["cumulative_intake_b"] > 50.0
    assert rec_co["type1_parent_births"] > 0
    assert rec_co["max_resource_conservation_error"] < 1e-8
    assert rec_co["max_cell_energy_conservation_error"] < 1e-8
    assert rec_co["replay_exact_match"] is True
    # Paired founders start with 2 * initial_energy total cell energy.
    assert rec_co["intake_to_initial_energy_ratio"] == pytest.approx(
        rec_co["cumulative_intake"] / (2.0 * cfg.initial_energy)
    )

    data = np.load(tmp_path / "coculture_on" / "metrics.npz")
    for col in (
        "total_byproduct",
        "intake_a",
        "intake_b",
        "byproduct_excreted",
        "type0_agents",
        "type1_agents",
        "type0_cells",
        "type1_cells",
    ):
        assert col in data


def test_crossfeeding_suite_runs_all_conditions_timeout_and_gif_cli(
    tmp_path, monkeypatch
):
    cfg = CrossFeedingConfig(
        part_a_steps=25,
        part_b_steps=25,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "cf_suite"
    summary = run_crossfeeding_suite(out_dir, config=cfg)

    assert len(summary["part_a"]) == 3
    assert set(summary["part_a"]) == {
        "type1_alone",
        "type0_alone",
        "coculture_crossfeeding",
    }
    assert len(summary["part_b"]) == 2
    assert set(summary["part_b"]) == {
        "radiation_with_excretion",
        "radiation_no_excretion",
    }
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "part_a_crossfeeding.png").is_file()
    assert (out_dir / "part_b_radiation.png").is_file()
    assert (out_dir / "crossfeeding_spatial_snapshot.png").is_file()

    # Non-empty output directory guard.
    with pytest.raises(FileExistsError):
        run_crossfeeding_suite(out_dir, config=cfg)

    # Part B no-excretion control strictly yields zero B intake.
    no_exc_rec = summary["part_b"]["radiation_no_excretion"]["runs"][0]
    assert no_exc_rec["cumulative_byproduct_excreted"] == 0.0
    assert no_exc_rec["cumulative_intake_b"] == 0.0

    # Timeout failure is recorded cleanly (non-crashing).
    timeout_cfg = CrossFeedingConfig(
        part_a_steps=50,
        part_b_steps=50,
        seeds=(0,),
        timeout_seconds=1e-6,
    )
    timeout_dir = tmp_path / "cf_timeout"
    timeout_summary = run_crossfeeding_suite(timeout_dir, config=timeout_cfg)
    assert any(
        r["status"] == "failed" and r["failure_reason"] == "timeout"
        for r in timeout_summary["part_a"].values()
    )
    assert timeout_summary["all_replays_matched"] is False
    # GIF helper must skip when Part A runs failed.
    assert save_crossfeeding_gif(timeout_dir, timeout_cfg) is None

    # --gif-only CLI generates GIF and refuses overwrite.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "crossfeeding.py",
            "--out",
            str(out_dir),
            "--part-a-steps",
            "20",
            "--gif-only",
            "--gif-stride",
            "5",
        ],
    )
    crossfeeding_main()
    gif_path = out_dir / "crossfeeding_animation.gif"
    assert gif_path.is_file()
    assert gif_path.stat().st_size > 0
    with pytest.raises(FileExistsError):
        save_crossfeeding_gif(out_dir, cfg, frame_stride=5)

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["part_a"]["type1_alone"]["cumulative_intake"] == 0.0
