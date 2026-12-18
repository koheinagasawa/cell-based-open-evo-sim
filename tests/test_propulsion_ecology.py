"""Tests for 2D propulsion physics integration into SharedLifecycleWorld (Diagnostic 11)."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.propulsion_ecology import (
    PropulsionEcologyConfig,
    main as propulsion_main,
    make_foraging_patch_map,
    run_propulsion_ecology_suite,
    swimmer_forager_genome,
)
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
)
from simulation.shared_lifecycle import DeathConfig


class _DummyParticle:
    def __init__(self, cid: str, pos: tuple[float, float]) -> None:
        self.id = cid
        self.position = np.array(pos, dtype=float)
        self.velocity = np.zeros(2, dtype=float)
        self.radius = 0.5
        self.mass = 1.0


def test_propulsion_ecology_worst_case_safety_and_patch_map():
    pmap = make_foraging_patch_map(9, 9, rich_from_col=7, rich=0.6, poor=0.0)
    assert len(pmap) == 9 and len(pmap[0]) == 9
    assert all(pmap[iy][ix] == 0.0 for iy in range(9) for ix in range(7))
    assert all(pmap[iy][ix] == 0.6 for iy in range(9) for ix in (7, 8))

    with pytest.raises(ValueError, match="rich_from_col"):
        make_foraging_patch_map(9, 9, rich_from_col=9, rich=0.6, poor=0.0)

    cfg = PropulsionEcologyConfig()
    bonds = [PhysicalBond("A", "B"), PhysicalBond("B", "C")]
    for phys_cfg in (
        cfg.make_propulsion_physics_config(dt=0.01),
        cfg.make_isotropic_physics_config(dt=0.01),
    ):
        assert phys_cfg.max_cells == cfg.max_cells
        for mode in ("const_neg", "alt_4", "alt_6", "alt_8", "alt_10", "alt_12", "alt_16", "alt_20"):
            cells = [
                _DummyParticle("A", (0.0, 0.0)),
                _DummyParticle("B", (1.0, 0.0)),
                _DummyParticle("C", (2.0, 0.0)),
            ]
            solver = InertialPhysicsSolver(bonds, config=phys_cfg)
            for k in range(60):
                if mode == "const_neg":
                    v = -1.0
                else:
                    period = int(mode.split("_")[1])
                    v = 1.0 if (k % period) < (period // 2) else -1.0
                cmds = {"A": v, "B": v, "C": v}
                for _ in range(10):
                    solver.step(cells, cmds)


def test_swimmer_forager_causal_contrast_half_dt_and_replay_sensitivity(tmp_path):
    cfg = PropulsionEcologyConfig(mechanism_steps=300)
    genome = swimmer_forager_genome()
    res_cfg = cfg.make_foraging_resource_config()
    cost_cfg = cfg.make_foraging_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True, max_age=None, corpse_return_fraction=0.0
    )

    prop_cfg = cfg.make_propulsion_physics_config(dt=0.01)
    iso_cfg = cfg.make_isotropic_physics_config(dt=0.01)
    half_cfg = cfg.make_propulsion_physics_config(dt=0.005)

    def run_case(name: str, phys: InertialPhysicsConfig, *, drive_off: bool = False) -> dict:
        return run_single_ecology(
            condition=name,
            seed=0,
            genome=genome,
            founder_kind="swimmer_forager_22",
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=None,
            initial_energy=cfg.foraging_initial_energy,
            energy_max=cfg.foraging_energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.mechanism_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=tmp_path / name,
            verify_replay=True,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0,
            profile_one_reproduce_enabled=True,
            environment_sensing=True,
            zero_environment_inputs=False,
            physics_config=phys,
            drive_off=drive_off,
        )

    rec_prop = run_case("swimmer_propulsion", prop_cfg, drive_off=False)
    rec_iso = run_case("swimmer_isotropic", iso_cfg, drive_off=False)
    rec_off = run_case("swimmer_drive_off", prop_cfg, drive_off=True)
    rec_half = run_case("swimmer_propulsion_half_dt", half_cfg, drive_off=False)

    # 1) Propulsion swimmer crosses x=2.25 into rich tile ix=7, harvests, shares via bond, survives.
    assert rec_prop["status"] == "completed"
    assert rec_prop["replay_exact_match"] is True
    assert rec_prop["extinct"] is False
    assert rec_prop["final_cells"] == 3
    assert rec_prop["max_cell_x_observed"] >= 2.25
    assert rec_prop["cumulative_intake"] > 10.0
    assert rec_prop["final_com_x"] > 1.20
    assert rec_prop["physics_config"] == asdict(prop_cfg)
    assert rec_prop["drive_off"] is False
    prop_snap = json.loads(
        (tmp_path / "swimmer_propulsion" / "final_snapshot.json").read_text(encoding="utf-8")
    )
    assert prop_snap["physics"] == asdict(prop_cfg)

    # 2) Isotropic control has zero net COM drift, never reaches x=2.25, harvests 0.0, starves.
    assert rec_iso["status"] == "completed"
    assert rec_iso["replay_exact_match"] is True
    assert rec_iso["extinct"] is True
    assert rec_iso["max_cell_x_observed"] < 2.25
    assert rec_iso["cumulative_intake"] == 0.0
    assert rec_iso["physics_config"] == asdict(iso_cfg)
    with np.load(tmp_path / "swimmer_isotropic" / "metrics.npz") as iso_m:
        alive_3 = iso_m["cells"] == 3.0
        assert np.any(alive_3)
        com_x_alive = iso_m["mean_cell_x"][alive_3]
        # Only tiny birth-velocity damping (< 1e-3) occurs; steady-state COM drift is zero.
        np.testing.assert_allclose(com_x_alive, 1.0, atol=1e-3)
        assert abs(float(com_x_alive[-1] - com_x_alive[len(com_x_alive) // 2])) < 1e-6
        extinct_mask = iso_m["cells"] == 0.0
        assert np.any(extinct_mask)
        for col in (
            "mean_abs_contraction",
            "mean_cell_x",
            "mean_cell_y",
            "max_cell_x",
        ):
            assert np.all(iso_m[col][extinct_mask] == 0.0)
        # Physics runs before death in the extinction interval, so max_speed is 0 on all
        # strictly post-extinction intervals.
        extinct_speeds = iso_m["max_speed"][extinct_mask]
        assert len(extinct_speeds) > 1
        assert np.all(extinct_speeds[1:] == 0.0)

    # 3) Drive-off control keeps propulsion physics, spends 0 contraction energy, stays put, starves.
    assert rec_off["status"] == "completed"
    assert rec_off["replay_exact_match"] is True
    assert rec_off["drive_off"] is True
    assert rec_off["physics_config"] == asdict(prop_cfg)
    assert rec_off["extinct"] is True
    assert rec_off["max_cell_x_observed"] <= 2.01
    assert rec_off["cumulative_intake"] == 0.0
    assert rec_off["cumulative_action_paid"] == 0.0

    # 4) Half-step (dt=0.005) confirms foraging survival and COM agreement.
    assert rec_half["status"] == "completed"
    assert rec_half["replay_exact_match"] is True
    assert rec_half["extinct"] is False
    assert rec_half["final_cells"] == 3
    assert rec_half["max_cell_x_observed"] >= 2.25
    assert rec_half["cumulative_intake"] > 10.0
    assert abs(rec_prop["final_com_x"] - rec_half["final_com_x"]) <= 0.05

    # 5) Sensitivity: tampering physics_config or drive_off produces distinct snapshots.
    iso_snap = json.loads(
        (tmp_path / "swimmer_isotropic" / "final_snapshot.json").read_text(encoding="utf-8")
    )
    off_snap = json.loads(
        (tmp_path / "swimmer_drive_off" / "final_snapshot.json").read_text(encoding="utf-8")
    )
    assert prop_snap != iso_snap
    assert prop_snap != off_snap


def test_propulsion_ecology_suite_runs_all_conditions_timeout_and_gif_cli(tmp_path):
    cfg = PropulsionEcologyConfig(
        mechanism_steps=30,
        evolution_steps=25,
        switch_interval=15,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "prop_suite"
    run_propulsion_ecology_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "foraging_mechanism.png").is_file()
    assert (out_dir / "evolution_comparison.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 6  # 4 mechanism + 2 evolution

    by_cond = {r["condition"]: r for r in saved["runs"]}
    assert set(by_cond) == {
        "swimmer_propulsion",
        "swimmer_isotropic",
        "swimmer_drive_off",
        "swimmer_propulsion_half_dt",
        "evolve_propulsion",
        "evolve_isotropic",
    }
    assert by_cond["swimmer_drive_off"]["drive_off"] is True
    assert by_cond["swimmer_drive_off"]["physics_config"]["bond_normal_drag"] == cfg.bond_normal_drag
    assert by_cond["evolve_propulsion"]["physics_config"]["bond_normal_drag"] == cfg.bond_normal_drag
    assert by_cond["evolve_isotropic"]["physics_config"]["bond_normal_drag"] == 0.0

    with pytest.raises(FileExistsError):
        run_propulsion_ecology_suite(out_dir, config=cfg)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = propulsion_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--mechanism-steps",
            "40",
            "--evolution-steps",
            "40",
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
            assert agg["completed_runs"] == 0
            assert agg["survived_runs"] == 0

    gif_dir = tmp_path / "foraging_gif"
    gif_code = propulsion_main(
        [
            "--out-dir",
            str(gif_dir),
            "--mechanism-steps",
            "12",
            "--gif-only",
        ]
    )
    assert gif_code == 0
    gif_path = gif_dir / "foraging_swim_animation.gif"
    assert gif_path.is_file()
    assert gif_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
