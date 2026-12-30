"""Deterministic unit & mini-flow E2E tests for Slice 12-R (31-input mobile carry v2)."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import arena_common as ac
from experiments.body_observation import neat_tactile_carry_v2 as ntc2
from simulation.bending_organism import AdhesionConfig, PassiveParticle
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics._numba_kernels import get_backend_provenance


EXPECTED_19_ARMS: tuple[str, ...] = (
    "train_carry_4ep",
    "heldout_ortho_carry_4ep",
    "heldout_wide_offset_4ep",
    "heldout_heavy_obj_2ep",
    "heldout_goal_ortho_4ep",
    "heldout_goal_flip_2ep",
    "tactile_ablated",
    "tactile_inverted",
    "field_a_ablated",
    "field_b_ablated",
    "both_fields_ablated",
    "signaling_ablated",
    "no_object_free_swim",
    "adult_frozen_drive",
    "adult_near_recoil_check",
    "adult_axial_only",
    "adult_adhesion_removed",
    "dev_default_interpreter",
    "train_adult_iso",
)


def test_config_31_input_defaults_exact_19_arms_and_gen0_parity():
    cfg = ntc2.CarryV2Config()
    assert cfg.input_size == 31
    assert cfg.output_size == 12
    assert cfg.output_ids == tuple(range(31, 43))
    assert cfg.initial_edge_count == 100
    assert cfg.min_edges_per_output == 7
    assert cfg.population_size == 24
    assert cfg.generations == 49
    assert cfg.selected_parents == 8
    assert cfg.world_max_cells == 16
    assert cfg.solver_max_cells == 32
    assert cfg.growth_until_interval == 35
    assert cfg.settle_until_interval == 75
    assert cfg.stage1_episode_steps == 200
    assert cfg.stage2_episode_steps == 280
    assert cfg.stage1_control_intervals() == 475
    assert cfg.stage2_control_intervals() == 1195
    assert cfg.object_radius == pytest.approx(0.75)
    assert cfg.object_mass == pytest.approx(1.0)
    assert cfg.object_gap == pytest.approx(1.00)
    assert cfg.object_lat_offset == pytest.approx(0.50)
    assert cfg.proximity_threshold == pytest.approx(0.45)
    assert cfg.approach_cap == pytest.approx(0.15)
    assert cfg.goal_distance == pytest.approx(16.0)
    assert cfg.scent_sigma == pytest.approx(6.0)
    assert cfg.goal_sigma == pytest.approx(14.0)
    assert cfg.approved_budget is True

    assert ntc2.ALL_BATTERY_ARM_NAMES == EXPECTED_19_ARMS
    assert len(ntc2.ALL_BATTERY_ARM_NAMES) == 19

    # Verify shared Gen-0 across all 3 conditions per seed.
    gen0_map: dict[str, list[dict]] = {}
    for cond in ntc2.CARRY_V2_CONDITIONS:
        c = ntc2.CarryV2Config(
            seed=0, condition=cond, population_size=6, selected_parents=4
        )
        pop, _ = ntc2.build_initial_carry_v2_population(c)
        assert len(pop) == 6
        for g in pop:
            cppn = g.to_cppn()
            assert cppn.input_size == 31
            assert cppn.output_size == 12
            assert cppn.output_ids == tuple(range(31, 43))
            assert len(cppn.connections) == 100
        gen0_map[cond] = [g.to_dict() for g in pop]
    assert gen0_map["curr_tactile_adhesion"] == gen0_map["curr_no_tactile_adhesion"]
    assert gen0_map["curr_tactile_adhesion"] == gen0_map["scratch_tactile_adhesion"]


def test_31_input_exact_slot_layout():
    cfg = ntc2.CarryV2Config(growth_until_interval=15, settle_until_interval=20)
    phys = ntc2.build_carry_v2_physics_config(cfg)
    cppn = ntc2._part_a_carry_v2_cppn()
    world = ac.ArenaWorld(
        cppn,
        growth_until_interval=cfg.growth_until_interval,
        seed=0,
        physics_dt=phys.dt,
        max_cells=cfg.world_max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        adhesion_config=AdhesionConfig(1.25, 4),
        field_sensing=True,
        field_sigma=cfg.scent_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=cfg.goal_sigma,
        secondary_field_source=None,
        tactile_sensing=True,
        tactile_force_scale=cfg.tactile_force_scale,
        tactile_frame="body_local",
    )
    for _ in range(15):
        world.step()
    assert len(world.cells) >= 3
    cid = world.cells[1].id

    # Baseline: no fields, no passive disk -> [18:21]==0, [25:28]==0, [28:31]==0.
    v0 = world.inputs_for(cid)
    assert v0.shape == (31,)
    assert np.all(v0[18:21] == 0.0)
    assert np.all(v0[25:28] == 0.0)
    assert np.all(v0[28:31] == 0.0)

    # Set Field A only -> ONLY [18:21] changes.
    world.set_field_source((3.0, 2.0))
    v_a = world.inputs_for(cid)
    assert np.any(v_a[18:21] != 0.0)
    assert np.all(v_a[25:28] == 0.0)
    assert np.all(v_a[28:31] == 0.0)
    assert np.array_equal(v_a[0:18], v0[0:18])
    assert np.array_equal(v_a[21:25], v0[21:25])

    # Set Field B only -> ONLY [25:28] changes.
    world.set_field_source(None)
    world.set_secondary_field_source((-5.0, 4.0))
    v_b = world.inputs_for(cid)
    assert np.all(v_b[18:21] == 0.0)
    assert np.any(v_b[25:28] != 0.0)
    assert np.all(v_b[28:31] == 0.0)

    # Inject overlapping passive disk perpendicular to the chain to produce real unbonded repulsion -> [28:31] nonzero!
    c1_pos = world.cells[1].position
    disk = PassiveParticle(
        id="obj-0",
        position=np.array([float(c1_pos[0]), float(c1_pos[1]) + 1.15], dtype=float),
        velocity=np.zeros(2, dtype=float),
        radius=0.75,
        mass=1.0,
    )
    world.set_passive_objects([disk])
    world.step()
    v_t = world.inputs_for(cid)
    assert float(v_t[28]) > 0.0  # tanh(|F|/scale) > 0
    assert math.hypot(float(v_t[29]), float(v_t[30])) > 0.0


def test_passive_disk_g0_guarantee_and_carry_progress_formula():
    cfg = ntc2.CarryV2Config()
    com75 = np.array([2.5, -1.3], dtype=float)
    cell_positions = [
        np.array([2.5 + 0.9 * k, -1.3 + (0.6 if k % 2 else -0.5)], dtype=float)
        for k in range(-4, 5)
    ]
    for ang in (0.0, 90.0, 180.0, 270.0):
        for loff in (0.50, -0.50, 0.90, -0.90):
            disk, _, _ = ntc2.build_passive_disk(com75, cell_positions, ang, loff, cfg)
            assert disk.id == "obj-0"
            assert disk.radius == pytest.approx(0.75)
            assert disk.mass == pytest.approx(1.0)
            g0 = min(
                math.hypot(float(cp[0] - disk.position[0]), float(cp[1] - disk.position[1]))
                - 0.5
                - disk.radius
                for cp in cell_positions
            )
            assert g0 >= 1.00 - 1e-12

    # Coast exclusion and backward penalty unit checks.
    # Near (<= 0.45) + forward -> counted
    assert ntc2.compute_carry_step_delta(0.30, 0.40, 0.45) == pytest.approx(0.30)
    assert ntc2.compute_carry_step_delta(0.30, 0.45, 0.45) == pytest.approx(0.30)
    # Far (> 0.45) + forward (coasting) -> strictly 0.0
    assert ntc2.compute_carry_step_delta(0.30, 0.4501, 0.45) == pytest.approx(0.0)
    assert ntc2.compute_carry_step_delta(1.50, 2.00, 0.45) == pytest.approx(0.0)
    # Backward motion -> ALWAYS penalized whether near or far!
    assert ntc2.compute_carry_step_delta(-0.25, 0.20, 0.45) == pytest.approx(-0.25)
    assert ntc2.compute_carry_step_delta(-0.25, 1.50, 0.45) == pytest.approx(-0.25)


def test_live_field_a_tracks_moving_disk_and_adult_frozen_drive_is_zero():
    cfg = ntc2.CarryV2Config()
    phys = ntc2.build_carry_v2_physics_config(cfg)
    cppn = ntc2._part_a_carry_v2_cppn()
    slots = InterpreterGenome.default()
    dl = time.monotonic() + 120.0

    dev = ac.ArenaWorld(
        cppn,
        growth_until_interval=cfg.growth_until_interval,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=cfg.world_max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        adhesion_config=None,
        field_sensing=True,
        field_sigma=cfg.scent_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=cfg.goal_sigma,
        secondary_field_source=None,
        tactile_sensing=True,
        tactile_force_scale=cfg.tactile_force_scale,
        tactile_frame="body_local",
    )
    for _ in range(cfg.settle_until_interval):
        dev.step(deadline=dl)
    snap75 = dev.snapshot()
    com75 = np.mean([c.position for c in dev.cells], axis=0)

    captured: list[ac.ArenaWorld] = []
    ep_spec = ntc2.TRAIN_CARRY_V2_SPECS[0]
    rec = ntc2._run_carry_v2_episode(
        cppn,
        snap75,
        com75,
        ep_spec,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=None,
        mono_deadline=dl,
        on_world_created=captured.append,
    )
    assert rec["status"] == "eligible"
    assert float(rec["net_obj_goal_disp"]) > 1.0  # Disk genuinely moved!
    w = captured[0]
    live_pos = (float(w._passive_particles[0].position[0]), float(w._passive_particles[0].position[1]))
    assert w._field_source == live_pos
    # Also confirm live_pos actually moved away from initial disk position.
    p0 = rec["initial_disk_position"]
    assert math.hypot(live_pos[0] - float(p0[0]), live_pos[1] - float(p0[1])) > 1.0  # type: ignore[index]

    # Adult frozen drive check: strictly == 0.0 (<= 1e-12) at gap=1.00.
    frozen_c = {str(c["id"]): float(c["applied_contraction"]) for c in snap75["cells"]}
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in snap75["cells"]}
    rec_froz = ntc2._run_carry_v2_episode(
        cppn,
        snap75,
        com75,
        ep_spec,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        adhesion_config=None,
        mono_deadline=dl,
        frozen_contraction_commands=frozen_c,
        frozen_bend_commands=frozen_b,
    )
    assert rec_froz["status"] == "eligible"
    assert abs(float(rec_froz["carry_progress"])) <= 1e-12  # type: ignore[arg-type]


def test_classifier_positive_and_negative_edge_cases():
    def _mock_battery(
        *,
        carry: float = 2.60,
        carry_min: float = 2.00,
        body_dx: float = 3.00,
        h2: float = 0.80,
        prox: float = 0.50,
        ortho: float = 1.50,
        goal_p90: float = 0.60,
        goal_m90: float = 0.60,
        tac_abl: float = 1.80,
        frozen_max: float = 0.0,
        iso_status: str = "eligible",
        iso_disp: float = 1e-15,
        override_arm: tuple[str, dict[str, object]] | None = None,
    ) -> dict[str, object]:
        base_ok = {"status": "eligible", "mean_carry_progress": 0.5}
        bat: dict[str, object] = {name: dict(base_ok) for name in ntc2.ALL_BATTERY_ARM_NAMES}
        bat["train_carry_4ep"] = {
            "status": "eligible",
            "mean_carry_progress": carry,
            "min_carry_progress": carry_min,
            "mean_body_goal_disp": body_dx,
            "mean_second_half_carry": h2,
            "mean_proximity_ratio": prox,
        }
        bat["heldout_ortho_carry_4ep"] = {"status": "eligible", "mean_carry_progress": ortho}
        bat["heldout_goal_ortho_4ep"] = {
            "status": "eligible",
            "mean_carry_progress": 0.5 * (goal_p90 + goal_m90),
            "plus90_mean_carry_progress": goal_p90,
            "minus90_mean_carry_progress": goal_m90,
        }
        bat["tactile_ablated"] = {"status": "eligible", "mean_carry_progress": tac_abl}
        bat["adult_frozen_drive"] = {
            "status": "eligible",
            "mean_carry_progress": frozen_max,
            "max_abs_carry_progress": abs(frozen_max),
        }
        bat["adult_adhesion_removed"] = {"status": "skipped_no_adhesion", "mean_carry_progress": None}
        bat["train_adult_iso"] = {
            "status": iso_status,
            "max_system_com_displacement": iso_disp,
        }
        if override_arm is not None:
            bat[override_arm[0]] = override_arm[1]
        return bat

    # Positive: goal_directed_tactile_carrier + target_met
    c_goal = ntc2.classify_carry_v2_champion(_mock_battery())
    assert c_goal["summary_label"] == "goal_directed_tactile_carrier"
    assert c_goal["target_met"] is True

    # Negative 1: stationary arm poke (body_dx=0.05, carry=2.6) -> non_carrier!
    c_poke = ntc2.classify_carry_v2_champion(_mock_battery(carry=2.60, body_dx=0.05))
    assert c_poke["summary_label"] == "non_carrier"

    # Negative 2: biased pusher ignoring Goal B (plus90=+0.90, minus90=-0.10) -> NOT goal_directed_tactile_carrier!
    c_bias = ntc2.classify_carry_v2_champion(_mock_battery(goal_p90=0.90, goal_m90=-0.10))
    assert c_bias["summary_label"] != "goal_directed_tactile_carrier"
    assert c_bias["summary_label"] == "active_mobile_carrier"

    # Negative 3: failed required arm -> battery_failed!
    c_fail = ntc2.classify_carry_v2_champion(
        _mock_battery(override_arm=("heldout_ortho_carry_4ep", {"status": "ineligible", "reason": "bond_limit"}))
    )
    assert c_fail["summary_label"] == "battery_failed"

    # Partial carrier: carry=1.0, body_dx=0.8 -> partial_carrier, target_met=False.
    c_part = ntc2.classify_carry_v2_champion(_mock_battery(carry=1.0, carry_min=0.3, body_dx=0.8, h2=0.1))
    assert c_part["summary_label"] == "partial_carrier"
    assert c_part["target_met"] is False


def test_part_a_early_gate_and_compact_mini_flow_e2e(tmp_path: Path):
    # 1. Full Part A Early Gate check (wall-clock 3x margin checked by CLI --part-a under quiet AC load).
    part_a_dir = tmp_path / "part_a"
    part_a = ntc2.run_part_a_diagnostics(
        part_a_dir, check_wallclock_margin=False
    )
    assert part_a["all_passed"] is True, f"Part A checks failed: {part_a['checks']}"
    assert part_a["checks"]["timing_16cell_fast_path_ok"] is True
    bp = get_backend_provenance()
    if bp["effective_physics_backend"] == "numba":
        assert part_a["checks"]["numba_delta_verified"] is True
    assert (part_a_dir / "part_a_carry_v2.gif").exists()
    assert (part_a_dir / "part_a_carry_v2_keyframe.png").exists()
    assert (part_a_dir / "part_a_carry_v2_mechanism.png").exists()
    with Image.open(part_a_dir / "part_a_carry_v2.gif") as im:
        assert getattr(im, "n_frames", 1) > 10

    # 2. Fast compact mini-flow E2E (growth=12, settle=16, ep_steps=30, pop=4, gen=2, require_physics_backend=None).
    mini_tpl = ntc2.CarryV2Config(
        population_size=4,
        generations=2,
        selected_parents=2,
        curriculum_stage2_start_gen=1,
        growth_until_interval=12,
        settle_until_interval=16,
        stage1_episode_steps=30,
        stage2_episode_steps=30,
    )
    run_root = tmp_path / "mini_v2_root"
    fake_part_a = run_root / "part_a"
    fake_part_a.mkdir(parents=True, exist_ok=True)
    prov = ac.build_arena_provenance(
        time.perf_counter() + 60.0,
        extra_source_paths=(Path("experiments") / "body_observation" / "neat_tactile_carry_v2.py",),
    )
    (fake_part_a / "part_a_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "all_passed": True,
                "template": asdict(mini_tpl),
                "provenance": prov,
                "backend_provenance": prov["backend_provenance"],
            }
        ),
        encoding="utf-8",
    )

    pilot_rep = ntc2.run_pilot_suite(
        run_root,
        template=mini_tpl,
        max_workers=2,
        require_physics_backend=None,
    )
    assert pilot_rep["passed"] is True, f"Mini pilot failed: {pilot_rep['gates']}"
    assert (run_root / "pilot_gate.json").exists()
    assert (run_root / "pilot_analysis" / "pilot_summary.json").exists()

    prod_summary = ntc2.run_production_suite(
        run_root,
        template=mini_tpl,
        max_workers=2,
        require_physics_backend=None,
    )
    assert prod_summary["trials"] == 9
    assert prod_summary["pilot_trials"] == 3
    assert prod_summary["production_trials"] == 6
    assert prod_summary["champion_replays_verified"] == 9
    assert prod_summary["champion_replay_matches"] is True
    assert "three_axis_curriculum_vs_scratch" in prod_summary
    axes = prod_summary["three_axis_curriculum_vs_scratch"]
    assert "matched_total_evals" in axes
    assert "matched_control_intervals" in axes
    assert "matched_stage2_evals" in axes

    analysis_dir = run_root / "analysis"
    assert (analysis_dir / "carry_v2_comparison.png").exists()
    assert (analysis_dir / "best_curr_tactile.gif").exists()
    assert (analysis_dir / "best_scratch_tactile.gif").exists()

    # SHA-256 tamper rejection on pilot_suite.
    tampered = run_root / "pilot_suite" / "first" / "curr_tactile_adhesion" / "seed_0" / "status.json"
    orig_txt = tampered.read_text(encoding="utf-8")
    tampered.write_text(orig_txt + " ", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="SHA-256|hash|mismatch"):
            ntc2.compare_carry_v2_suite(
                run_root,
                run_root / "analysis_tampered",
                verify_replays=False,
                require_physics_backend=None,
            )
    finally:
        tampered.write_text(orig_txt, encoding="utf-8")
