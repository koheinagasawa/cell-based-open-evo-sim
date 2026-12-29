"""Deterministic tests for Slice 8 omnidirectional 360-deg steering & orbit pursuit comparison."""

from __future__ import annotations

import json
import math
import time

import matplotlib.image as mpimg
import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import neat_omnidirectional_taxis as no
from experiments.body_observation import neat_taxis_evolution as nt
from experiments.cppn_diagnostic import runner as cppn_runner
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
)
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
)
from simulation.interpreter_genome import InterpreterGenome


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _part_a_skeleton_cppn() -> CPPNGenome:
    """Part A steering swimmer with node 35 bias=+2.0 so children differentiate to Profile 2 (skeleton)."""
    base = nt._part_a_steering_cppn()
    nodes = tuple(
        NodeGene(n.id, n.activation, 2.0) if n.id == 35 else n for n in base.nodes
    )
    return CPPNGenome(
        base.input_size, base.output_size, nodes, base.connections, base.output_ids
    )


def _moving_blind_25_cppn() -> CPPNGenome:
    """25->12 CPPN that grows a 5-cell chain and swims in -x without using field inputs."""
    n_cells = 5
    theta = 0.65
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(25, "tanh", 0.10),
        NodeGene(26, "tanh", 0.0),
        NodeGene(27, "tanh", 0.0),
        NodeGene(28, "tanh", 5.0),
        NodeGene(29, "identity", 0.0),
        NodeGene(30, "identity", 1.0),
        NodeGene(31, "identity", 0.0),
        NodeGene(32, "identity", 0.0),
        NodeGene(33, "identity", 1.0),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "identity", 0.0),
        NodeGene(36, "tanh", 0.0),
        NodeGene(37, "tanh", 6.0 * (n_cells - 1.5)),
        NodeGene(38, "gaussian", 0.0),
        NodeGene(39, "tanh", -6.0),
        NodeGene(40, "tanh", 6.0),
        NodeGene(41, "tanh", 0.0),
        NodeGene(42, "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, 25, r * ct),
        ConnectionGene(3, 25, -r * st),
        ConnectionGene(2, 26, r * st),
        ConnectionGene(3, 26, r * ct),
        ConnectionGene(0, 37, -6.0),
        ConnectionGene(37, 29, 1.0),
        ConnectionGene(5, 29, -2.0),
        ConnectionGene(0, 38, 4.0),
        ConnectionGene(2, 39, 4.0),
        ConnectionGene(38, 39, 6.0),
        ConnectionGene(2, 40, 4.0),
        ConnectionGene(38, 40, -6.0),
        ConnectionGene(39, 27, 2.5),
        ConnectionGene(40, 27, 2.5),
        ConnectionGene(21, 41, 2.5),
        ConnectionGene(38, 41, 6.0),
        ConnectionGene(21, 42, 2.5),
        ConnectionGene(38, 42, -6.0),
        ConnectionGene(41, 27, 1.5),
        ConnectionGene(42, 27, 1.5),
        ConnectionGene(21, 36, 2.5),
    )
    return CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37)))


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def test_three_tissue_preservation_and_anti_homogenization_guard(monkeypatch):
    def _forbidden_clone(*args, **kwargs):
        raise AssertionError("Slice 8 must NEVER call nt._clone_taxis_adult_at_rest")

    def _forbidden_p0_loci(*args, **kwargs):
        raise AssertionError("diff_* arms must NEVER call nt._profile0_active_differing_loci")

    monkeypatch.setattr(nt, "_clone_taxis_adult_at_rest", _forbidden_clone)
    monkeypatch.setattr(nt, "_profile0_active_differing_loci", _forbidden_p0_loci)

    cfg = no.OmniTaxisArenaConfig(
        arm="diff_balanced_3dir",
        growth_until_interval=20,
        settle_until_interval=30,
        episode_steps=16,
        max_cells=10,
    )
    phys = nt.build_taxis_physics_config(cfg)
    cppn = _part_a_skeleton_cppn()
    neat_g = _neat_from_cppn(cppn)
    slots = InterpreterGenome.default()

    # Develop in differentiated mode and verify [0, 2, 2, 2, 2] profiles before & after clone.
    dev_world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slots,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=False,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        field_source=None,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step()
    snap_before = dev_world.snapshot()
    profiles_before = [int(c["profile"]) for c in snap_before["cells"]]
    assert profiles_before == [0, 2, 2, 2, 2]

    com = np.mean([c.position for c in dev_world.cells], axis=0)
    beacon = nt._beacon_position(com, 0.0, cfg.beacon_distance)
    cloned = no._clone_omni_adult_at_rest(
        cppn,
        snap_before,
        cfg,
        homogeneous_mode=False,
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=beacon,
    )
    profiles_after = [int(c.profile) for c in cloned.cells]
    assert profiles_after == [0, 2, 2, 2, 2]
    for cell in cloned.cells:
        assert cloned.preset_for(cell) == BENDING_TISSUE_PRESETS[int(cell.profile)]

    stiff_map, strain_map = cloned.physics_property_maps()
    assert stiff_map is not None and strain_map is not None
    assert stiff_map[cloned.cells[0].id] == BENDING_TISSUE_PRESETS[0].stiffness
    assert strain_map[cloned.cells[0].id] == BENDING_TISSUE_PRESETS[0].max_strain
    for skel_cell in cloned.cells[1:]:
        assert stiff_map[skel_cell.id] == BENDING_TISSUE_PRESETS[2].stiffness
        assert strain_map[skel_cell.id] == 0.0

    # After 1 step, skeleton cells (Profile 2) must have exact 0.0 contraction and bend.
    cloned.step()
    step_snap = cloned.last_completed_snapshot
    for cell_rec in step_snap["cells"][1:]:
        assert int(cell_rec["profile"]) == 2
        assert float(cell_rec["applied_contraction"]) == 0.0
        assert float(cell_rec["applied_bend"]) == 0.0

    # Adult homogenization forces all profiles to 0 and uses BENDING_HOMOGENEOUS_PRESET.
    homogenized = no._clone_omni_adult_at_rest(
        cppn,
        snap_before,
        cfg,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=beacon,
    )
    assert [int(c.profile) for c in homogenized.cells] == [0, 0, 0, 0, 0]
    for cell in homogenized.cells:
        assert homogenized.preset_for(cell) == BENDING_HOMOGENEOUS_PRESET

    # End-to-end diff_balanced_3dir evaluation & unified champion battery with monkeypatches active.
    ev = no.evaluate_omni_candidate(neat_g, slots, cfg)
    assert ev["status"] == "eligible"
    assert ev["stem_cells"] == 1
    assert ev["muscle_cells"] == 0
    assert ev["skeleton_cells"] == 4
    assert ev["tissue_composition"] == "stem_plus_skeleton"

    battery = no.run_omni_champion_battery(
        neat_g, slots, cfg, frame_stride=4, orbit_360_steps=32
    )
    assert battery["stem_cells"] == 1
    assert battery["muscle_cells"] == 0
    assert battery["skeleton_cells"] == 4
    assert battery["cell_profiles"] == [0, 2, 2, 2, 2]
    assert battery["tissue_composition"] == "stem_plus_skeleton"
    assert battery["static_adult_homogenized"]["status"] == "eligible"
    assert battery["static_adult_homogenized"]["homogenized_profiles"] == [0, 0, 0, 0, 0]

    # Single-profile diff_* organism MUST be labeled "monomorphic_stem", NEVER "differentiated".
    stem_neat = _neat_from_cppn(nt._part_a_steering_cppn())
    ev_stem = no.evaluate_omni_candidate(stem_neat, slots, cfg)
    assert ev_stem["stem_cells"] == 5
    assert ev_stem["muscle_cells"] == 0
    assert ev_stem["skeleton_cells"] == 0
    assert ev_stem["tissue_composition"] == "monomorphic_stem"


def test_orbit_schedule_and_fixed_com_scoring():
    origin = np.array([1.25, -0.75], dtype=np.float64)
    radius = 8.0
    steps = 120

    # Verify exact +/-45 deg at step_idx=59 and +/-90 deg at step_idx=119 across all 4 episodes.
    for _, start_deg, dir_sign in no.ORBIT_4QUAD_EPISODES:
        ang_mid = no.orbit_angle_deg(start_deg, dir_sign, 59, total_steps=steps)
        ang_end = no.orbit_angle_deg(start_deg, dir_sign, 119, total_steps=steps)
        assert ang_mid == pytest.approx(start_deg + dir_sign * 45.0, abs=1e-12)
        assert ang_end == pytest.approx(start_deg + dir_sign * 90.0, abs=1e-12)

        p_mid = no.orbit_beacon_position(
            origin, start_deg, dir_sign, 59, distance=radius, total_steps=steps
        )
        p_end = no.orbit_beacon_position(
            origin, start_deg, dir_sign, 119, distance=radius, total_steps=steps
        )
        delta_mid = p_mid - origin
        delta_end = p_end - origin
        assert np.linalg.norm(delta_mid) == pytest.approx(radius, abs=1e-12)
        assert np.linalg.norm(delta_end) == pytest.approx(radius, abs=1e-12)
        got_mid_deg = math.degrees(math.atan2(delta_mid[1], delta_mid[0]))
        got_end_deg = math.degrees(math.atan2(delta_end[1], delta_end[0]))
        assert math.sin(math.radians(got_mid_deg - ang_mid)) == pytest.approx(0.0, abs=1e-12)
        assert math.cos(math.radians(got_mid_deg - ang_mid)) == pytest.approx(1.0, abs=1e-12)
        assert math.sin(math.radians(got_end_deg - ang_end)) == pytest.approx(0.0, abs=1e-12)
        assert math.cos(math.radians(got_end_deg - ang_end)) == pytest.approx(1.0, abs=1e-12)

    # Fixed COM = origin + (0, 0.5) scoring check:
    # 0 deg CCW ~= +0.313, 0 deg CW ~= -0.328, static 0 deg ~= -0.016.
    fixed_com = origin + np.array([0.0, 0.5], dtype=np.float64)
    ccw_scores = [
        radius
        - float(
            np.linalg.norm(
                fixed_com
                - no.orbit_beacon_position(origin, 0.0, +1, i, distance=radius, total_steps=steps)
            )
        )
        for i in range(steps)
    ]
    cw_scores = [
        radius
        - float(
            np.linalg.norm(
                fixed_com
                - no.orbit_beacon_position(origin, 0.0, -1, i, distance=radius, total_steps=steps)
            )
        )
        for i in range(steps)
    ]
    static_0_pos = nt._beacon_position(origin, 0.0, radius)
    static_0_score = radius - float(np.linalg.norm(fixed_com - static_0_pos))

    assert float(np.mean(ccw_scores)) == pytest.approx(0.313, abs=0.002)
    assert float(np.mean(cw_scores)) == pytest.approx(-0.328, abs=0.002)
    assert static_0_score == pytest.approx(-0.016, abs=0.001)


def test_counterfactual_sense_ne_score_and_concavity_under_zero_field():
    cfg = no.OmniTaxisArenaConfig(
        arm="homo_orbit_chase",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=120,
        max_cells=16,
    )
    phys = nt.build_taxis_physics_config(cfg)
    cppn = _moving_blind_25_cppn()
    slots = InterpreterGenome.default()

    dev_w = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slots,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        field_source=None,
        zero_field_inputs=True,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_w.step()
    snap55 = dev_w.snapshot()
    com55 = np.mean([c.position for c in dev_w.cells], axis=0)
    dl = time.monotonic() + 60.0

    arm_live = no._run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        sense_mode="live",
        zero_field_inputs=True,
        record_com_trace=True,
    )
    arm_fixed_start = no._run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        sense_mode="fixed_start",
        zero_field_inputs=True,
        record_com_trace=True,
    )
    assert arm_live["status"] == "eligible"
    assert arm_fixed_start["status"] == "eligible"
    # Actively moving genome |delta| > 0.1
    assert float(arm_live["mean_com_displacement"]) > 0.1
    # All 4 trajectories bit-identical under zero_field_inputs=True
    assert arm_live["trajectories_bit_identical"] is True
    # Strict antipodal concavity forces mean_score <= 1e-12 (and < 0 for moving body)
    assert float(arm_live["mean_score"]) <= 1e-12
    assert float(arm_live["mean_score"]) < 0.0
    assert float(arm_live["balanced_score"]) <= 1e-12
    # Exact s_live == s_fixed_start -> tracking_gain == 0.0!
    assert float(arm_live["mean_score"]) == float(arm_fixed_start["mean_score"])
    for ep_name, _, _ in no.ORBIT_4QUAD_EPISODES:
        assert arm_live["episodes"][ep_name]["score"] == arm_fixed_start["episodes"][ep_name]["score"]
        assert arm_live["episodes"][ep_name]["com_trace"] == arm_fixed_start["episodes"][ep_name]["com_trace"]
    tracking_gain = float(arm_live["mean_score"]) - float(arm_fixed_start["mean_score"])
    assert tracking_gain == 0.0

    # Also verify exact antipodal cancellation of 360-deg cumulative directional progress
    # on the actively moving blind organism (abs <= 1e-12, bit-identical trajectories,
    # while time_avg_closeness is still logged as a negative secondary diagnostic).
    arm_360_blind = no._run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 90.0,
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=no._ORBIT_360_STEPS,
        sweep_deg=no._ORBIT_360_SWEEP_DEG,
        zero_field_inputs=True,
        record_com_trace=True,
    )
    assert arm_360_blind["status"] == "eligible"
    assert float(arm_360_blind["mean_com_displacement"]) > 1.0
    assert arm_360_blind["trajectories_bit_identical"] is True
    assert abs(float(arm_360_blind["mean_score"])) <= 1e-12
    assert float(arm_360_blind["mean_time_avg_closeness"]) < 0.0

    # Also verify field-sensitive genome has distinct sense_pos vs score_pos on fixed_start counterfactual.
    steer_cppn = nt._part_a_steering_cppn()
    steer_dev = nt._TaxisArenaWorld(
        steer_cppn,
        slot_genome=slots,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        field_source=None,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        steer_dev.step()
    steer_snap = steer_dev.snapshot()
    steer_com = np.mean([c.position for c in steer_dev.cells], axis=0)
    steer_fs = no._run_orbit_arm(
        steer_cppn,
        steer_snap,
        steer_com,
        cfg,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 60.0,
        sense_mode="fixed_start",
        record_frames=True,
        frame_stride=30,
    )
    ep0_frames = steer_fs["episodes"]["ep0_0_ccw"]["frames"]
    # Final frame senses fixed start (0 deg) while scoring against live end (90 deg)!
    start_b = nt._beacon_position(steer_com, 0.0, cfg.beacon_distance)
    end_b = nt._beacon_position(steer_com, 90.0, cfg.beacon_distance)
    assert np.allclose(ep0_frames[-1]["sense_beacon"], start_b)
    assert np.allclose(ep0_frames[-1]["score_beacon"], end_b)


def test_aggregation_rules():
    assert no.aggregate_scores([1.0, 1.0, -1.0, 1.0], "balanced_mean_min") == pytest.approx(
        -0.25, abs=1e-12
    )
    assert no.aggregate_scores([1.0, 1.0, -1.0, 1.0], "mean_only") == pytest.approx(
        0.50, abs=1e-12
    )
    iso_bal = no.aggregate_scores([0.8, 0.8, 0.8], "balanced_mean_min")
    gated_bal = no.aggregate_scores([0.0, 3.0, 0.0], "balanced_mean_min")
    assert iso_bal == pytest.approx(0.80, abs=1e-12)
    assert gated_bal == pytest.approx(0.50, abs=1e-12)
    assert iso_bal > gated_bal


def test_static_eval_slice7_bit_parity():
    s7_cfg = nt.TaxisArenaConfig(
        seed=0,
        condition="field_plus_signaling",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=120,
        max_cells=16,
    )
    s8_cfg = no.OmniTaxisArenaConfig(
        seed=0,
        arm="homo_mean_only_control",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=120,
        max_cells=16,
    )

    # 1. Part A hand-built steering swimmer
    steer_g = _neat_from_cppn(nt._part_a_steering_cppn())
    default_slots = InterpreterGenome.default()
    s7_res = nt.evaluate_taxis_candidate(steer_g, default_slots, s7_cfg)
    s8_res = no.evaluate_omni_candidate(steer_g, default_slots, s8_cfg)
    assert s8_res["status"] == s7_res["status"] == "eligible"
    assert s8_res["training_score"] == s7_res["taxis_score"]
    assert s8_res["mean_episode_score"] == s7_res["taxis_score"]
    assert s8_res["min_episode_score"] == s7_res["min_train_progress"]
    assert s8_res["episode_scores"]["0"] == s7_res["progress_0deg"]
    assert s8_res["episode_scores"]["120"] == s7_res["progress_120deg"]
    assert s8_res["episode_scores"]["240"] == s7_res["progress_240deg"]
    assert s8_res["mean_episode_displacement"] == s7_res["mean_episode_displacement"]

    # 2. Random Gen-0 genome with mutated InterpreterGenome
    scaffold = nt._seed_uniform_scaffold(0)
    tracker = InnovationTracker(25, 12, nt._OUTPUT_IDS, initial_node_ids=nt._OUTPUT_IDS)
    rand_g = nt._initial_uniform_genome(cppn_runner._rng([0, 0, 3, 0]), scaffold, tracker)
    mut_slots, _ = default_slots.mutate(0.30, cppn_runner._rng([0, 1, 3, 6]))
    s7_r2 = nt.evaluate_taxis_candidate(rand_g, mut_slots, s7_cfg)
    s8_r2 = no.evaluate_omni_candidate(rand_g, mut_slots, s8_cfg)
    assert s8_r2["status"] == s7_r2["status"]
    assert s8_r2["training_score"] == s7_r2["taxis_score"]


def test_part_a_full_gate_and_artifacts(tmp_path):
    part_a_dir = tmp_path / "part_a"
    part_a = no.run_part_a_diagnostics(part_a_dir)

    assert part_a["all_passed"] is True
    assert part_a["static_3dir"]["passed"] is True
    assert float(part_a["static_3dir"]["mean_progress"]) >= 0.30
    assert float(part_a["static_3dir"]["min_progress"]) >= 0.15

    assert part_a["orbit_4quad_live"]["passed"] is True
    assert float(part_a["orbit_4quad_live"]["mean_score"]) >= 0.12
    assert float(part_a["orbit_4quad_live"]["min_score"]) >= 0.08
    assert float(part_a["tracking_gain_over_fixed_start"]) >= 0.01
    assert part_a["orbit_4quad_gradient_inverted"]["passed"] is True
    assert float(part_a["orbit_4quad_gradient_inverted"]["mean_score"]) <= -0.05
    assert part_a["orbit_4quad_field_ablated"]["passed"] is True
    assert float(part_a["orbit_4quad_field_ablated"]["mean_score"]) <= 1e-12
    assert part_a["orbit_4quad_field_ablated"]["trajectories_bit_identical"] is True
    assert part_a["orbit_4quad_adult_iso"]["passed"] is True
    assert float(part_a["orbit_4quad_adult_iso"]["max_com_displacement"]) <= 1e-12

    assert part_a["orbit_360_antipodal"]["passed"] is True
    assert float(part_a["orbit_360_antipodal"]["mean_score"]) >= 0.50
    assert part_a["orbit_360_antipodal"]["mean_time_avg_closeness"] is not None
    assert part_a["orbit_360_gradient_inverted"]["passed"] is True
    assert float(part_a["orbit_360_gradient_inverted"]["mean_score"]) <= -0.50
    assert part_a["orbit_360_field_ablated"]["passed"] is True
    assert abs(float(part_a["orbit_360_field_ablated"]["mean_score"])) <= 1e-12
    assert part_a["orbit_360_field_ablated"]["trajectories_bit_identical"] is True

    img = mpimg.imread(part_a_dir / "part_a_omni_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    kf = mpimg.imread(part_a_dir / "part_a_orbit_chase_keyframe.png")
    assert kf.ndim == 3 and kf.shape[0] > 50 and kf.shape[1] > 50
    with Image.open(part_a_dir / "part_a_orbit_chase.gif") as gif:
        assert getattr(gif, "n_frames", 1) >= 10


def test_config_validation_and_tiny_smoke_suite_parity_and_overwrite_guard(tmp_path):
    # Condition other than field_plus_signaling MUST be rejected so arm is sole truth.
    with pytest.raises(ValueError):
        no.OmniTaxisArenaConfig(condition="field_only")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        no.OmniTaxisArenaConfig(condition="blind_control")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        no.OmniTaxisArenaConfig(arm="unknown_arm")  # type: ignore[arg-type]

    # Asymmetric diff_* protection: failure ONLY in static_adult_homogenized must NOT block multi_direction_taxis.
    synthetic_bat = {
        "static_train_3dir": {"status": "eligible", "mean_progress": 0.60, "min_progress": 0.40},
        "static_heldout_3dir": {"status": "eligible", "mean_progress": 0.55, "min_progress": 0.35},
        "static_gradient_inverted": {"status": "eligible", "mean_progress": -0.30, "min_progress": -0.50},
        "static_field_ablated": {"status": "eligible", "mean_progress": 0.0, "min_progress": 0.0},
        "static_adult_iso": {"status": "eligible", "max_com_displacement": 0.0},
        "static_adult_homogenized": {"status": "ineligible", "reason": "bond_limit"},
    }
    cls_name, shared_fails = no.classify_static_taxis_champion(synthetic_bat)
    assert cls_name == "multi_direction_taxis"
    assert shared_fails == 0

    tiny_cfg = no.OmniTaxisArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        growth_until_interval=6,
        settle_until_interval=10,
        episode_steps=12,
        max_cells=6,
        trial_timeout_seconds=180.0,
        suite_timeout_seconds=600.0,
        compare_timeout_seconds=300.0,
    )
    run_w1 = tmp_path / "suite_w1"
    run_w2 = tmp_path / "suite_w2"
    no.execute_omni_suite(
        run_w1,
        seeds=(0,),
        arms=no.OMNI_CONDITIONS,
        replicates=no.PILOT_REPLICATES,
        template=tiny_cfg,
        max_workers=1,
    )
    no.execute_omni_suite(
        run_w2,
        seeds=(0,),
        arms=no.OMNI_CONDITIONS,
        replicates=no.PILOT_REPLICATES,
        template=tiny_cfg,
        max_workers=2,
    )

    with pytest.raises(FileExistsError):
        no.execute_omni_suite(
            run_w1,
            seeds=(0,),
            arms=no.OMNI_CONDITIONS,
            replicates=no.PILOT_REPLICATES,
            template=tiny_cfg,
            max_workers=1,
        )

    for rep in no.PILOT_REPLICATES:
        for arm in no.OMNI_CONDITIONS:
            p1 = run_w1 / rep / arm / "seed_0"
            p2 = run_w2 / rep / arm / "seed_0"
            assert _read_jsonl(p1 / "candidates.jsonl") == _read_jsonl(
                p2 / "candidates.jsonl"
            )
            assert _read_json(p1 / "champion_battery.json") == _read_json(
                p2 / "champion_battery.json"
            )

    summary = no.compare_omni_suite(
        run_w2, tmp_path / "analysis", verify_replays=True
    )
    assert summary["status"] == "completed"
    assert summary["trials"] == 10
    assert summary["repeat_matches"] is True
    assert summary["initial_populations_match"] is True
    assert summary["champion_replay_matches"] is True
    assert summary["champion_replays_verified"] == 5
    for fname in (
        "omni_taxis_comparison.png",
        "best_omni_6dir.gif",
        "best_omni_6dir_keyframe.png",
        "best_orbit_chase.gif",
        "best_orbit_chase_keyframe.png",
    ):
        assert (tmp_path / "analysis" / fname).exists()
