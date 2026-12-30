"""Deterministic unit & mini-suite tests for Slice 12 tactile capture-and-carry harness."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import neat_tactile_carry as ntc
from simulation.bending_organism import AdhesionConfig
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
)
from simulation.interpreter_genome import InterpreterGenome


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def test_config_28_input_separation_and_gen0_parity():
    cfg = ntc.TactileCarryConfig()
    assert cfg.input_size == 28
    assert cfg.output_size == 12
    assert cfg.output_ids == tuple(range(28, 40))
    assert cfg.max_cells == 16
    assert cfg.solver_max_cells == 32
    assert cfg.episode_steps == 220
    assert cfg.total_control_intervals() == 935
    assert cfg.approved_budget is True

    phys = ntc.build_tactile_physics_config(cfg)
    assert phys.max_cells == 32
    assert cfg.max_cells == 16

    with pytest.raises(ValueError):
        ntc.TactileCarryConfig(condition="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ntc.TactileCarryConfig(max_cells=16, solver_max_cells=18)

    # Gen-0 populations across all 3 conditions MUST be bit-identical per seed.
    gen0_by_cond: dict[str, list[dict]] = {}
    for cond in ntc.TACTILE_CONDITIONS:
        c = ntc.TactileCarryConfig(seed=0, condition=cond, population_size=6)
        pop, _ = ntc.build_initial_tactile_population(c)
        assert len(pop) == 6
        for g in pop:
            cppn = g.to_cppn()
            assert cppn.input_size == 28
            assert cppn.output_size == 12
            assert cppn.output_ids == tuple(range(28, 40))
            assert len(cppn.connections) == 92
        gen0_by_cond[cond] = [g.to_dict() for g in pop]
    assert gen0_by_cond["tactile_adhesion"] == gen0_by_cond["no_tactile_adhesion"]
    assert gen0_by_cond["tactile_adhesion"] == gen0_by_cond["tactile_tree"]


def test_arena_world_max_cells_separation_batch_fastpath_and_adhesion_clone():
    cfg = ntc.TactileCarryConfig(
        condition="tactile_adhesion",
        growth_until_interval=15,
        settle_until_interval=20,
        episode_steps=10,
    )
    phys = ntc.build_tactile_physics_config(cfg)
    adh_cfg = cfg.adhesion_config_for_condition()
    assert adh_cfg == AdhesionConfig(1.25, 4)

    cppn = ntc._part_a_adhered_tactile_cppn()
    slots = InterpreterGenome.default()
    dev = ntc._TactileCarryArenaWorld(
        cppn,
        slot_genome=slots,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=cfg.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        adhesion_config=adh_cfg,
        growth_until_interval=cfg.growth_until_interval,
    )
    assert dev.max_cells == 16
    assert dev.physics_solver.config.max_cells == 32
    assert dev._can_batch_physics() is True

    for _ in range(cfg.settle_until_interval):
        dev.step()
    assert dev._fast_physics_intervals == cfg.settle_until_interval
    snap = dev.snapshot()
    morph = ntc._tactile_morphology_metrics(snap, dev.events)
    assert int(morph["adhesion_bond_count"]) > 0
    assert int(morph["cycle_count"]) > 0

    # Clone adult: assert world max_cells=16 & solver max_cells=32, adhesion preserved, strip_adhesion works.
    adult = ntc._clone_tactile_adult_at_rest(
        cppn,
        snap,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=adh_cfg,
        pos_goal=(12.0, 0.0),
    )
    assert adult.max_cells == 16
    assert adult.physics_solver.config.max_cells == 32
    assert adult._can_batch_physics() is True
    assert len(adult._adhesion_bonds) == int(morph["adhesion_bond_count"])
    assert adult.physics_solver.max_bond_degree == 4

    stripped = ntc._clone_tactile_adult_at_rest(
        cppn,
        snap,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=adh_cfg,
        pos_goal=(12.0, 0.0),
        strip_adhesion=True,
    )
    assert stripped.max_cells == 16
    assert stripped.physics_solver.config.max_cells == 32
    assert len(stripped._adhesion_bonds) == 0
    assert len(stripped.physics_solver.bonds) == (
        len(adult.physics_solver.bonds) - len(adult._adhesion_bonds)
    )
    assert stripped.physics_solver.hinges == adult.physics_solver.hinges


def test_passive_triangle_clearance_guarantee_and_fitness_formula():
    cfg = ntc.TactileCarryConfig()
    com55 = np.array([1.2, -0.5], dtype=float)
    cell_positions = [
        np.array([1.2 + k, -0.5 + (0.4 if k % 2 else -0.4)], dtype=float)
        for k in range(-3, 4)
    ]
    for ang in (0.0, 90.0, 180.0, 270.0):
        for loff in (0.80, -0.80, 1.00, -1.00):
            parts, bonds, _, _ = ntc.build_passive_triangle(
                com55, cell_positions, ang, loff, cfg
            )
            assert len(parts) == 3
            assert len(bonds) == 3
            # Verify equilateral side length == 0.90
            for i in range(3):
                for j in range(i + 1, 3):
                    d = float(np.linalg.norm(parts[i].position - parts[j].position))
                    assert d == pytest.approx(0.90, abs=1e-12)
            # Verify initial g_0 >= 0.25 strictly
            g0 = min(
                float(np.linalg.norm(cp - p.position)) - 0.5 - p.radius
                for cp in cell_positions
                for p in parts
            )
            assert g0 >= 0.25 - 1e-12

    # Enclosure angle geometry check
    obj_com = np.array([0.0, 0.0])
    # Single near cell -> 0 deg
    assert ntc._enclosure_angle_deg([np.array([1.0, 0.0])], [True], obj_com) == 0.0
    # Two opposite cells (180 deg apart) -> 180 deg
    assert ntc._enclosure_angle_deg(
        [np.array([1.0, 0.0]), np.array([-1.0, 0.0])], [True, True], obj_com
    ) == pytest.approx(180.0, abs=1e-9)
    # Three symmetric cells (120 deg apart) -> 240 deg
    pts3 = [
        np.array([math.cos(a), math.sin(a)])
        for a in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    ]
    assert ntc._enclosure_angle_deg(pts3, [True, True, True], obj_com) == pytest.approx(
        240.0, abs=1e-9
    )


def test_classifier_rules_and_skipped_no_adhesion():
    def _mock_battery(
        *,
        live_mean: float,
        live_min: float,
        abl_mean: float,
        inv_mean: float,
        ortho_mean: float,
        frozen_max: float = 0.0,
        iso_status: str = "eligible",
        iso_disp: float = 1e-15,
        adh_status: str = "skipped_no_adhesion",
    ) -> dict[str, object]:
        base_ok = {"status": "eligible", "mean_carry_progress": 0.1}
        bat: dict[str, object] = {name: dict(base_ok) for name in ntc.ALL_BATTERY_ARM_NAMES}
        bat["train_carry_4ep"] = {
            "status": "eligible",
            "mean_carry_progress": live_mean,
            "min_carry_progress": live_min,
        }
        bat["tactile_ablated"] = {"status": "eligible", "mean_carry_progress": abl_mean}
        bat["tactile_inverted"] = {"status": "eligible", "mean_carry_progress": inv_mean}
        bat["heldout_ortho_carry_4ep"] = {"status": "eligible", "mean_carry_progress": ortho_mean}
        bat["adult_frozen_drive"] = {
            "status": "eligible",
            "mean_carry_progress": frozen_max,
            "max_abs_carry_progress": abs(frozen_max),
        }
        bat["adult_adhesion_removed"] = {"status": adh_status, "mean_carry_progress": None}
        bat["train_adult_iso"] = {
            "status": iso_status,
            "max_system_com_displacement": iso_disp,
        }
        return bat

    # 1. tactile_guided_carrier (with skipped_no_adhesion treated as non-failure!)
    c1 = ntc.classify_tactile_carry_champion(
        _mock_battery(live_mean=0.50, live_min=0.20, abl_mean=0.30, inv_mean=0.10, ortho_mean=0.20)
    )
    assert c1["shared_non_iso_failures"] == 0
    assert c1["summary_label"] == "tactile_guided_carrier"

    # 2. Fails 20% relative gain (live=1.00, abl=0.84 -> diff=0.16 >= 0.15, but 1.00 < 1.20*0.84=1.008) -> responsive
    c2 = ntc.classify_tactile_carry_champion(
        _mock_battery(live_mean=1.00, live_min=0.50, abl_mean=0.84, inv_mean=0.50, ortho_mean=0.30)
    )
    assert c2["summary_label"] == "tactile_responsive_pusher"

    # 3. Blind pusher (>= 0.25 without tactile gain)
    c3 = ntc.classify_tactile_carry_champion(
        _mock_battery(live_mean=0.35, live_min=0.20, abl_mean=0.35, inv_mean=0.35, ortho_mean=0.20)
    )
    assert c3["summary_label"] == "blind_or_field_only_pusher"

    # 4. Non-carrier
    c4 = ntc.classify_tactile_carry_champion(
        _mock_battery(live_mean=0.10, live_min=0.05, abl_mean=0.10, inv_mean=0.10, ortho_mean=0.05)
    )
    assert c4["summary_label"] == "non_carrier"

    # 5. ISO failure blocks tactile_guided_carrier cleanly
    c5 = ntc.classify_tactile_carry_champion(
        _mock_battery(
            live_mean=0.60, live_min=0.30, abl_mean=0.20, inv_mean=0.10, ortho_mean=0.30,
            iso_status="ineligible", iso_disp=0.0,
        )
    )
    assert c5["summary_label"] == "tactile_responsive_pusher"


def test_part_a_early_gate_and_mini_pilot_prod_reuse_flow(tmp_path: Path):
    # 1. Verify full Part A deterministic gate under parallel-pytest load (wall-clock 3x margin is enforced by CLI --part-a / --pilot).
    part_a_dir = tmp_path / "part_a_check"
    part_a = ntc.run_part_a_diagnostics(
        part_a_dir, include_gen0_probe=False, check_wallclock_margin=False
    )
    assert part_a["all_passed"] is True, f"Part A checks failed: {part_a['checks']}"
    assert part_a["checks"]["timing_16cell_fast_path_ok"] is True
    assert float(part_a["timing_16cell_adhered"]["single_candidate_elapsed_seconds"]) > 0.0
    assert (part_a_dir / "part_a_tactile_carry.gif").exists()
    assert (part_a_dir / "part_a_tactile_carry_keyframe.png").exists()
    assert (part_a_dir / "part_a_tactile_carry_mechanism.png").exists()
    with Image.open(part_a_dir / "part_a_tactile_carry.gif") as im:
        assert getattr(im, "n_frames", 1) > 10

    # 2. Mini end-to-end pilot -> production seed-0 reuse + SHA-256 tamper rejection!
    mini_tpl = ntc.TactileCarryConfig(
        population_size=2,
        generations=1,
        selected_parents=2,
        growth_until_interval=10,
        settle_until_interval=14,
        episode_steps=16,
    )
    run_root = tmp_path / "mini_suite_root"
    # Pre-populate a passing part_a with mini_tpl provenance so pilot can proceed cleanly in seconds.
    # (Full-budget Part A was already asserted above!)
    run_root.mkdir(parents=True, exist_ok=True)
    fake_part_a_dir = run_root / "part_a"
    fake_part_a_dir.mkdir()
    prov = ntc._tactile_carry_provenance(time.perf_counter() + 60.0)
    (fake_part_a_dir / "part_a_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "all_passed": True,
                "template": ntc.asdict(mini_tpl),
                "provenance": prov,
            }
        ),
        encoding="utf-8",
    )

    pilot_rep = ntc.run_pilot_suite(
        run_root, template=mini_tpl, max_workers=2, include_gen0_probe=False
    )
    assert pilot_rep["passed"] is True, f"Mini pilot failed: {pilot_rep['gates']}"
    assert (run_root / "pilot_gate.json").exists()

    prod_summary = ntc.run_production_suite(
        run_root, template=mini_tpl, max_workers=2
    )
    assert prod_summary["trials"] == 9
    assert prod_summary["pilot_trials"] == 3
    assert prod_summary["production_trials"] == 6
    assert prod_summary["champion_replays_verified"] == 9
    assert prod_summary["champion_replay_matches"] is True
    assert (run_root / "analysis" / "tactile_carry_comparison.png").exists()
    assert (run_root / "analysis" / "best_tactile_carry.gif").exists()

    # Verify SHA-256 tamper rejection on pilot_suite!
    tampered = run_root / "pilot_suite" / "first" / "tactile_tree" / "seed_0" / "status.json"
    orig_txt = tampered.read_text(encoding="utf-8")
    tampered.write_text(orig_txt + " ", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="SHA-256|hash|mismatch"):
            ntc.compare_tactile_carry_suite(
                run_root, run_root / "analysis_tampered", verify_replays=False
            )
    finally:
        tampered.write_text(orig_txt, encoding="utf-8")
