"""Deterministic tests for Slice 10 body-local field gradient sensing & mean-fitness chase."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import matplotlib.image as mpimg
import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import neat_local_frame_chase as nlf
from experiments.body_observation import neat_long_horizon_chase as nlc
from experiments.body_observation import neat_taxis_evolution as nt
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


def _read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def _direct_20_to_36_hinged_cppn() -> CPPNGenome:
    """Simple 5-cell linear chain with oscillator wave + direct input 20 -> output 36 bend."""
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
        ConnectionGene(21, 36, 1.8),
        # Direct input 20 (gy in world vs g_perp in body_local) -> bend output 36
        ConnectionGene(20, 36, -1.4),
    )
    return CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37)))


def test_config_invariants_and_world_mode_bit_exact_parity_vs_slice9():
    assert issubclass(nlf.LocalFrameChaseConfig, nt.TaxisArenaConfig)

    with pytest.raises(ValueError):
        nlf.LocalFrameChaseConfig(condition="field_only")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nlf.LocalFrameChaseConfig(local_condition="unknown_cond")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nlf.LocalFrameChaseConfig(episode_steps=99)

    assert nlf.LOCAL_CONDITION_SPECS == {
        "local_stage_warp": ("stage_warp_3leg", "body_local"),
        "local_slow_orbit": ("slow_orbit_chase", "body_local"),
        "world_stage_warp_control": ("stage_warp_3leg", "world"),
    }
    for cond in nlf.LOCAL_CONDITIONS:
        cfg = nlf.LocalFrameChaseConfig(local_condition=cond)
        assert cfg.approved_budget is True
        assert cfg.total_control_intervals() == 775
        assert cfg.chase_arm == nlf.LOCAL_CONDITION_SPECS[cond][0]
        assert cfg.field_frame == nlf.LOCAL_CONDITION_SPECS[cond][1]

    # Bit-exact parity between Slice 10 world_stage_warp_control and Slice 9 stage_warp_3leg:
    # 1. Prefix snapshot (t=0..settle_until_interval)
    # 2. stage_warp episode segment_scores & com_trace
    # 3. static_frozen_drive battery arm
    cfg_s10 = nlf.LocalFrameChaseConfig(
        local_condition="world_stage_warp_control",
        growth_until_interval=20,
        settle_until_interval=30,
        override_segment_steps=8,
    )
    cfg_s9 = nlc.LongChaseArenaConfig(
        chase_arm="stage_warp_3leg",
        growth_until_interval=20,
        settle_until_interval=30,
        override_segment_steps=8,
    )
    cppn = nlc._part_a_long_chase_cppn()
    genome = _neat_from_cppn(cppn)
    slots = InterpreterGenome.default()
    phys = nt.build_taxis_physics_config(cfg_s10)

    w_s10 = nlf._LocalFrameArenaWorld(
        cppn,
        slot_genome=slots,
        seed=cfg_s10.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg_s10.field_sigma,
        field_source=None,
        field_frame="world",
        bond_signaling=True,
        growth_until_interval=cfg_s10.growth_until_interval,
    )
    w_s9 = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slots,
        seed=cfg_s9.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg_s9.field_sigma,
        field_source=None,
        bond_signaling=True,
        growth_until_interval=cfg_s9.growth_until_interval,
    )
    for _ in range(cfg_s10.settle_until_interval):
        w_s10.step()
        w_s9.step()
    snap_s10 = w_s10.snapshot()
    snap_s9 = w_s9.snapshot()
    assert snap_s10 == snap_s9
    assert "field_frame" not in snap_s10

    com0 = np.mean([c.position for c in w_s10.cells], axis=0)
    dl = time.monotonic() + 120.0
    arm_s10 = nlf._run_local_schedule_arm(
        cppn,
        snap_s10,
        com0,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg_s10,
        field_frame="world",
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        keep_com_trace=True,
    )
    arm_s9 = nlc._run_schedule_arm(
        cppn,
        snap_s9,
        com0,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg_s9,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        keep_com_trace=True,
    )
    assert arm_s10["status"] == "eligible" and arm_s9["status"] == "eligible"
    assert arm_s10["all_segment_scores"] == arm_s9["all_segment_scores"]
    assert arm_s10["mean_segment_score"] == arm_s9["mean_segment_score"]
    assert arm_s10["min_segment_score"] == arm_s9["min_segment_score"]
    for ep_id in ("ep0_ccw", "ep1_ccw"):
        assert (
            arm_s10["episodes"][ep_id]["com_trace"]
            == arm_s9["episodes"][ep_id]["com_trace"]
        )

    # Full champion battery parity on static_frozen_drive arm
    bat_s10 = nlf.run_local_frame_champion_battery(genome, slots, cfg_s10, deadline=dl)
    bat_s9 = nlc.run_long_chase_champion_battery(genome, slots, cfg_s9, deadline=dl)
    frz_s10 = bat_s10["static_frozen_drive"]
    frz_s9 = bat_s9["static_frozen_drive"]
    assert frz_s10["status"] == "eligible" and frz_s9["status"] == "eligible"
    assert frz_s10["all_segment_scores"] == frz_s9["all_segment_scores"]
    assert frz_s10["mean_segment_score"] == frz_s9["mean_segment_score"]
    assert frz_s10["min_segment_score"] == frz_s9["min_segment_score"]
    for k in ("0", "120", "240"):
        assert frz_s10["episodes"][k]["score"] == frz_s9["episodes"][k]["score"]
        assert (
            frz_s10["episodes"][k]["com_displacement"]
            == frz_s9["episodes"][k]["com_displacement"]
        )


def test_field_frame_propagation_divergence_and_dev_default_interpreter():
    cppn = _direct_20_to_36_hinged_cppn()
    genome = _neat_from_cppn(cppn)
    slots = InterpreterGenome.default()

    cfg_local = nlf.LocalFrameChaseConfig(
        local_condition="local_stage_warp",
        growth_until_interval=35,
        settle_until_interval=55,
        override_segment_steps=20,
    )
    cfg_world = nlf.LocalFrameChaseConfig(
        local_condition="world_stage_warp_control",
        growth_until_interval=35,
        settle_until_interval=55,
        override_segment_steps=20,
    )
    phys = nt.build_taxis_physics_config(cfg_local)

    # Prefix with field_source=None is 100% bit-identical (excluding snapshot field_frame key).
    w_loc = nlf._LocalFrameArenaWorld(
        cppn,
        slot_genome=slots,
        seed=0,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg_local.field_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        growth_until_interval=cfg_local.growth_until_interval,
    )
    w_wld = nlf._LocalFrameArenaWorld(
        cppn,
        slot_genome=slots,
        seed=0,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg_world.field_sigma,
        field_source=None,
        field_frame="world",
        bond_signaling=True,
        growth_until_interval=cfg_world.growth_until_interval,
    )
    assert w_loc.field_frame == "body_local"
    assert w_wld.field_frame == "world"
    for _ in range(cfg_local.settle_until_interval):
        w_loc.step()
        w_wld.step()
    snap_loc = w_loc.snapshot()
    snap_wld = w_wld.snapshot()
    assert snap_loc["field_frame"] == "body_local"
    assert "field_frame" not in snap_wld
    snap_loc_no_key = {k: v for k, v in snap_loc.items() if k != "field_frame"}
    assert snap_loc_no_key == snap_wld

    # Clone preserves exact requested field_frame.
    cloned_loc = nlf._clone_local_adult_at_rest(
        cppn,
        snap_loc,
        cfg_local,
        field_frame="body_local",
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=(0.0, 4.5),
    )
    cloned_wld = nlf._clone_local_adult_at_rest(
        cppn,
        snap_wld,
        cfg_world,
        field_frame="world",
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=(0.0, 4.5),
    )
    assert cloned_loc.field_frame == "body_local"
    assert cloned_wld.field_frame == "world"

    # Same 20->36 genome MUST produce distinct trajectories under body_local vs world!
    ev_loc = nlf.evaluate_local_frame_candidate(genome, slots, cfg_local)
    ev_wld = nlf.evaluate_local_frame_candidate(genome, slots, cfg_world)
    assert ev_loc["status"] == "eligible" and ev_wld["status"] == "eligible"
    assert ev_loc["observed_field_frame"] == "body_local"
    assert ev_wld["observed_field_frame"] == "world"
    assert not np.allclose(
        ev_loc["segment_scores"], ev_wld["segment_scores"], atol=1e-4
    )

    # Battery propagates field_frame across ALL arms including dev_default_interpreter,
    # and dev_default_interpreter strictly runs static_long_control {"0","120","240"}.
    bat_loc = nlf.run_local_frame_champion_battery(genome, slots, cfg_local)
    assert bat_loc["observed_field_frame"] == "body_local"
    for arm_name in nlc.ALL_BATTERY_ARM_NAMES:
        arm_doc = bat_loc[arm_name]
        if arm_doc.get("status") != "not_applicable":
            assert arm_doc["observed_field_frame"] == "body_local"
    dev_arm = bat_loc["dev_default_interpreter"]
    assert dev_arm["status"] == "eligible"
    assert dev_arm["observed_field_frame"] == "body_local"
    assert dev_arm["schedule_arm"] == "static_long_control"
    assert dev_arm["episode_ids"] == ["0", "120", "240"]
    assert dev_arm["episode_steps"] == cfg_local.effective_episode_steps(
        "static_long_control"
    )
    assert set(dev_arm["episode_scores"].keys()) == {"0", "120", "240"}

    # Replay verifies exact bit-identity under body_local.
    bat_loc["champion_id"] = "g0:i0"
    bat_loc["champion_generation"] = 0
    bat_loc["champion_slot"] = 0
    bat_loc["champion_training_score"] = ev_loc["training_score"]
    bat_loc["champion_genotype"] = genome.to_dict()
    rep = nlf.verify_local_frame_champion_replay(bat_loc, cfg_local)
    assert rep["matched"] is True
    assert rep["observed_field_frame"] == "body_local"

    # Full-budget dev_default_interpreter runs exact 240 steps on {"0", "120", "240"}.
    cfg_full = nlf.LocalFrameChaseConfig(local_condition="local_stage_warp")
    ev_def_full = nlf.evaluate_local_frame_candidate(
        genome,
        InterpreterGenome.default(),
        cfg_full,
        schedule_override="static_long_control",
    )
    assert ev_def_full["status"] == "eligible"
    assert ev_def_full["observed_field_frame"] == "body_local"
    assert ev_def_full["schedule_arm"] == "static_long_control"
    assert ev_def_full["episode_ids"] == ["0", "120", "240"]
    assert ev_def_full["episode_steps"] == 240


def test_training_score_is_strictly_mean_never_balanced():
    cppn = nlf._part_a_body_local_swimmer_cppn()
    genome = _neat_from_cppn(cppn)
    slots = InterpreterGenome.default()
    cfg = nlf.LocalFrameChaseConfig(
        local_condition="local_stage_warp",
        growth_until_interval=35,
        settle_until_interval=55,
        override_segment_steps=20,
    )
    ev = nlf.evaluate_local_frame_candidate(genome, slots, cfg)
    assert ev["status"] == "eligible"
    segs = [float(s) for s in ev["segment_scores"]]
    expected_mean = sum(segs) / float(len(segs))
    expected_min = min(segs)
    expected_bal = 0.5 * expected_mean + 0.5 * expected_min
    assert abs(expected_mean - expected_min) > 1e-3
    assert ev["training_score"] == pytest.approx(expected_mean, abs=1e-12)
    assert ev["mean_segment_score"] == pytest.approx(expected_mean, abs=1e-12)
    assert ev["min_segment_score"] == pytest.approx(expected_min, abs=1e-12)
    assert ev["balanced_segment_score"] == pytest.approx(expected_bal, abs=1e-12)
    assert abs(float(ev["training_score"]) - expected_bal) > 1e-3


def test_part_a_body_local_zero_relpos_edges_and_full_gate(tmp_path):
    cppn = nlf._part_a_body_local_swimmer_cppn()
    # Strictly ZERO edges from inputs 6..13 (world neighbor rel_pos).
    relpos_edges = [c for c in cppn.connections if 6 <= c.source <= 13]
    assert relpos_edges == []
    # Direct body-local g_par -> wave direction gate & g_perp -> bend output edges exist.
    edge_pairs = {(c.source, c.target) for c in cppn.connections}
    assert (19, 55) in edge_pairs
    assert (20, 36) in edge_pairs
    # ZERO gaussian cross-product / dot-product hidden nodes (41..44, 51..54, 65, 71..73).
    node_ids = {n.id for n in cppn.nodes}
    assert node_ids.isdisjoint({41, 42, 43, 44, 51, 52, 53, 54, 65, 71, 72, 73})

    part_a_dir = tmp_path / "part_a"
    part_a = nlf.run_part_a_diagnostics(part_a_dir)

    assert part_a["final_cells"] == 5
    assert part_a["hinge_count"] == 3
    assert part_a["all_passed"] is True

    assert part_a["stage_warp_3leg"]["passed"] is True
    assert float(part_a["stage_warp_3leg"]["mean_segment_score"]) >= 0.30
    assert float(part_a["stage_warp_3leg"]["min_segment_score"]) >= 0.10
    assert float(part_a["stage_warp_warp_gain_over_no_warp"]) >= 0.30
    assert float(part_a["stage_warp_grad_inv"]["mean_segment_score"]) <= -0.20
    assert abs(float(part_a["stage_warp_field_ablated"]["mean_segment_score"])) <= 1e-12
    assert part_a["stage_warp_field_ablated"]["trajectories_bit_identical"] is True
    assert float(part_a["stage_warp_adult_iso"]["max_com_displacement"]) <= 1e-12

    assert part_a["slow_orbit_chase"]["passed"] is True
    assert float(part_a["slow_orbit_chase"]["mean_segment_score"]) >= 0.60
    assert float(part_a["slow_orbit_chase"]["min_segment_score"]) >= 0.45
    assert float(part_a["slow_orbit_gain_over_fixed_start"]) >= 0.10
    assert part_a["slow_orbit_gain_over_fixed_mid"] is not None
    assert float(part_a["slow_orbit_chase"]["mean_episode_dist_reduction_frac"]) >= 0.25
    assert float(part_a["slow_orbit_grad_inv"]["mean_segment_score"]) <= -0.40
    assert abs(float(part_a["slow_orbit_field_ablated"]["mean_segment_score"])) <= 1e-12
    assert part_a["slow_orbit_field_ablated"]["trajectories_bit_identical"] is True
    assert float(part_a["slow_orbit_adult_iso"]["max_com_displacement"]) <= 1e-12

    assert part_a["static_long_control"]["passed"] is True
    assert float(part_a["static_long_control"]["mean_segment_score"]) >= 0.70
    assert float(part_a["static_long_control"]["min_segment_score"]) >= 0.30
    assert abs(float(part_a["static_field_ablated"]["mean_segment_score"])) <= 1e-12
    assert part_a["static_field_ablated"]["trajectories_bit_identical"] is True

    # 90-deg rotation invariance (strictly scoped to Part A zero-edge inputs 6..13 CPPN)
    rot90 = part_a["rotation_90deg_invariance"]
    assert rot90["passed"] is True
    assert float(rot90["body_local_max_abs_score_diff"]) <= 1e-6
    assert float(rot90["world_max_abs_score_diff"]) >= 0.15

    # Fast-path timing logged for BOTH body_local and world
    fp = part_a["fast_path_timing"]
    assert fp["all_intervals_fast_path"] is True
    for frame_key in ("body_local", "world"):
        f_doc = fp[frame_key]
        assert f_doc["prefix_fast_physics_intervals"] == 55
        assert f_doc["episode_fast_physics_intervals"] == [360, 360]
        assert f_doc["all_intervals_fast_path"] is True
        assert float(f_doc["single_candidate_elapsed_seconds"]) > 0.0

    # Positive-control classification & battery operational invariants verified
    pos_cls = part_a["positive_control_classification"]
    assert pos_cls["shared_battery_failures"] == 0
    assert pos_cls["total_battery_physics_failures"] == 0
    assert pos_cls["visual_approach_25pct"] is True
    assert part_a["positive_control_static_adult_iso_status"] == "eligible"
    assert float(part_a["positive_control_static_adult_iso_max_disp"]) <= 1e-12
    assert float(part_a["positive_control_min_hex_align"]) >= 0.51
    assert isinstance(pos_cls["summary_label"], str) and pos_cls["summary_label"] != "battery_failed"

    img = mpimg.imread(part_a_dir / "part_a_local_chase_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    kf = mpimg.imread(part_a_dir / "part_a_local_chase_keyframe.png")
    assert kf.ndim == 3 and kf.shape[0] > 50 and kf.shape[1] > 50
    with Image.open(part_a_dir / "part_a_local_chase.gif") as gif:
        assert getattr(gif, "n_frames", 1) == 121


def test_parallel_pilot_production_analyze_only_provenance_and_tamper_guards(
    tmp_path, monkeypatch
):
    tiny_cfg = nlf.LocalFrameChaseConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        growth_until_interval=6,
        settle_until_interval=10,
        override_segment_steps=4,
        max_cells=6,
        trial_timeout_seconds=180.0,
        suite_timeout_seconds=600.0,
        compare_timeout_seconds=300.0,
    )
    assert tiny_cfg.approved_budget is False

    def _stub_part_a(out_dir, *, config=None):
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=False)
        doc = {"schema_version": 1, "all_passed": True, "stubbed_for_tiny_e2e": True}
        (p / "part_a_summary.json").write_text(json.dumps(doc), encoding="utf-8")
        return doc

    monkeypatch.setattr(nlf, "run_part_a_diagnostics", _stub_part_a)

    run_root = tmp_path / "slice10_e2e"
    pilot_report = nlf.run_pilot_suite(
        run_root,
        template=tiny_cfg,
        max_workers=2,
        suite_timeout_seconds=600.0,
        compare_timeout_seconds=300.0,
    )
    assert pilot_report["passed"] is True
    assert (run_root / "pilot_suite" / "suite.json").exists()
    assert not (run_root / "prod_suite").exists()
    pilot_manifest = _read_json(run_root / "pilot_suite" / "suite.json")
    assert pilot_manifest["completed_trials"] == 3
    assert pilot_manifest["total_trials"] == 3

    # Provenance MUST include neat_local_frame_chase.py and bending_organism.py.
    prov_paths = {
        Path(s["path"]).name for s in pilot_manifest["provenance"]["sources"]
    }
    assert "neat_local_frame_chase.py" in prov_paths
    assert "neat_long_horizon_chase.py" in prov_paths
    assert "bending_organism.py" in prov_paths
    assert "world.py" in prov_paths

    # Tamper test 1: 1-byte tamper of seed-0 candidates.jsonl MUST reject before prod_suite/.
    cand_path = (
        run_root
        / "pilot_suite"
        / "first"
        / "local_stage_warp"
        / "seed_0"
        / "candidates.jsonl"
    )
    orig_cand = cand_path.read_bytes()
    cand_path.write_bytes(orig_cand + b" ")
    with pytest.raises(ValueError):
        nlf.run_production_suite(
            run_root,
            template=tiny_cfg,
            max_workers=2,
            suite_timeout_seconds=600.0,
            compare_timeout_seconds=300.0,
        )
    assert not (run_root / "prod_suite").exists()
    cand_path.write_bytes(orig_cand)

    # Real production run: seeds 1, 2 (6 trials) -> 3 + 6 = 9 completion + unified analysis.
    summary = nlf.run_production_suite(
        run_root,
        template=tiny_cfg,
        max_workers=2,
        suite_timeout_seconds=600.0,
        compare_timeout_seconds=300.0,
    )
    assert summary["status"] == "completed"
    assert summary["trials"] == 9
    assert summary["pilot_trials"] == 3
    assert summary["production_trials"] == 6
    assert summary["initial_populations_match"] is True
    assert summary["champion_replays_verified"] == 9
    assert summary["champion_replay_matches"] is True
    assert summary["causal_frame_comparison"]["treatment"] == "local_stage_warp"
    assert summary["causal_frame_comparison"]["control"] == "world_stage_warp_control"
    assert summary["observational_arms"] == ["local_slow_orbit"]

    # Verify actual runtime observed_field_frame in ALL 9 spawned worker artifacts!
    for cond in nlf.LOCAL_CONDITIONS:
        expected_frame = nlf.LOCAL_CONDITION_SPECS[cond][1]
        for seed in nlf.ALL_SEEDS:
            s_dir = run_root / ("pilot_suite" if seed == 0 else "prod_suite")
            t_dir = s_dir / "first" / cond / f"seed_{seed}"
            st = _read_json(t_dir / "status.json")
            cfg_doc = _read_json(t_dir / "config.json")
            bat = _read_json(t_dir / "champion_battery.json")
            rows = _read_jsonl(t_dir / "candidates.jsonl")
            assert st["status"] == "completed"
            assert st["observed_field_frame"] == expected_frame
            assert cfg_doc["observed_field_frame"] == expected_frame
            assert bat["observed_field_frame"] == expected_frame
            assert all(r["observed_field_frame"] == expected_frame for r in rows)

    for row in summary["per_trial"]:
        cond = row["local_condition"]
        assert row["observed_field_frame"] == nlf.LOCAL_CONDITION_SPECS[cond][1]

    for fname in (
        "summary.json",
        "summary.csv",
        "paired.csv",
        "local_vs_world_comparison.png",
        "best_local_warp.gif",
        "best_local_warp_keyframe.png",
        "best_local_orbit.gif",
        "best_local_orbit_keyframe.png",
    ):
        assert (run_root / "analysis" / fname).exists()

    # Overwrite guard: FileExistsError on existing analysis directory.
    with pytest.raises(FileExistsError):
        nlf.compare_local_frame_suite(run_root, run_root / "analysis", verify_replays=True)

    # --analyze-only after simulated doc change (git_revision/git_status change, core unchanged).
    orig_prov = nlf._local_frame_provenance

    def _sim_doc_prov(deadline: float):
        p = dict(orig_prov(deadline))
        p["git_revision"] = "cafebabe" * 5
        p["git_status"] = " M doc/roadmap_ja.md\n"
        return p

    monkeypatch.setattr(nlf, "_local_frame_provenance", _sim_doc_prov)
    re_dir = run_root / "analysis_rerender"
    re_sum = nlf.compare_local_frame_suite(run_root, re_dir, verify_replays=True)
    assert re_sum["status"] == "completed"
    assert re_sum["trials"] == 9
    assert re_sum["champion_replay_matches"] is True
    assert (re_dir / "local_vs_world_comparison.png").exists()


def test_pilot_seed0_adult_iso_gate_partial_resonance_and_rejection():
    # 1. All 3 episodes eligible <= 1e-12 and zero shared failures -> passes.
    bat_all_ok = {
        "shared_battery_failures": 0,
        "static_adult_iso": {
            "status": "eligible",
            "max_com_displacement": 6.5e-15,
            "episodes": {
                "0": {"status": "eligible", "com_displacement": 3.8e-15},
                "120": {"status": "eligible", "com_displacement": 3.1e-15},
                "240": {"status": "eligible", "com_displacement": 6.5e-15},
            },
        },
    }
    assert nlf._pilot_seed0_adult_iso_ok(bat_all_ok) is True

    # 2. Partial undamped resonance (1 episode bond_limit, 2 episodes <= 1e-12) -> passes.
    bat_partial = {
        "shared_battery_failures": 0,
        "static_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "120": {"status": "eligible", "com_displacement": 3.3e-15},
                "240": {"status": "eligible", "com_displacement": 1.2e-15},
            },
        },
    }
    assert nlf._pilot_seed0_adult_iso_ok(bat_partial) is True

    # 3. Any eligible episode violating > 1e-12 MUST fail.
    bat_viol = {
        "shared_battery_failures": 0,
        "static_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "120": {"status": "eligible", "com_displacement": 2.0e-12},
                "240": {"status": "eligible", "com_displacement": 1.2e-15},
            },
        },
    }
    assert nlf._pilot_seed0_adult_iso_ok(bat_viol) is False

    # 4. Zero eligible episodes (all 3 resonated) MUST fail.
    bat_none_elig = {
        "shared_battery_failures": 0,
        "static_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "120": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "240": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
            },
        },
    }
    assert nlf._pilot_seed0_adult_iso_ok(bat_none_elig) is False

    # 5. Any shared non-iso battery failure MUST fail even if static_adult_iso is <= 1e-12.
    bat_shared_fail = {
        "shared_battery_failures": 1,
        "static_adult_iso": bat_all_ok["static_adult_iso"],
    }
    assert nlf._pilot_seed0_adult_iso_ok(bat_shared_fail) is False
