"""Deterministic tests for Slice 9 long-horizon 360-interval stage-warp vs slow-orbit pursuit."""

from __future__ import annotations

import json
import math
import time

import matplotlib.image as mpimg
import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import neat_long_horizon_chase as nlc
from experiments.body_observation import neat_omnidirectional_taxis as nom
from experiments.body_observation import neat_taxis_evolution as nt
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


def _develop_adult(cppn: CPPNGenome, cfg: nlc.LongChaseArenaConfig):
    phys = nt.build_taxis_physics_config(cfg)
    slots = InterpreterGenome.default()
    dev = nt._TaxisArenaWorld(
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
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev.step()
    snap55 = dev.snapshot()
    com55 = np.mean([c.position for c in dev.cells], axis=0)
    return dev, snap55, com55, phys, slots


def test_schedule_and_length_invariants():
    # Config inheritance & guardrails
    assert issubclass(nlc.LongChaseArenaConfig, nt.TaxisArenaConfig)
    assert not issubclass(nlc.LongChaseArenaConfig, nom.OmniTaxisArenaConfig)

    with pytest.raises(ValueError):
        nlc.LongChaseArenaConfig(condition="field_only")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nlc.LongChaseArenaConfig(chase_arm="unknown_arm")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nlc.LongChaseArenaConfig(episode_steps=99)

    # All 3 approved conditions have exact 775 control intervals derived from SCHEDULE_SPECS.
    for arm in nlc.CHASE_CONDITIONS:
        cfg = nlc.LongChaseArenaConfig(chase_arm=arm)
        assert cfg.approved_budget is True
        assert cfg.total_control_intervals() == 775
        specs = nlc.SCHEDULE_SPECS[arm]
        assert cfg.episode_steps == specs[0].steps
        assert cfg.settle_until_interval + sum(ep.steps for ep in specs) == 775

    # Tiny override MUST set approved_budget=False while preserving equal total intervals.
    tiny = nlc.LongChaseArenaConfig(chase_arm="stage_warp_3leg", override_segment_steps=6)
    assert tiny.approved_budget is False
    assert tiny.episode_steps == 18
    assert tiny.total_control_intervals("stage_warp_3leg") == 55 + 36
    assert tiny.total_control_intervals("slow_orbit_chase") == 55 + 36
    assert tiny.total_control_intervals("static_long_control") == 55 + 36

    # Stage-warp CCW + CW simultaneous switch at step_idx 119->120 and 239->240.
    warp_ccw = nlc.SCHEDULE_SPECS["stage_warp_3leg"]
    assert warp_ccw[0].angle_fn(0) == 0.0
    assert warp_ccw[0].angle_fn(119) == 0.0
    assert warp_ccw[0].angle_fn(120) == 120.0
    assert warp_ccw[0].angle_fn(239) == 120.0
    assert warp_ccw[0].angle_fn(240) == 240.0
    assert warp_ccw[0].angle_fn(359) == 240.0
    assert warp_ccw[1].angle_fn(119) == 180.0
    assert warp_ccw[1].angle_fn(120) == 300.0
    assert warp_ccw[1].angle_fn(239) == 300.0
    assert warp_ccw[1].angle_fn(240) == 60.0

    warp_cw = nlc.STAGE_WARP_CW_SPECS
    assert warp_cw[0].angle_fn(119) == 0.0
    assert warp_cw[0].angle_fn(120) == 240.0
    assert warp_cw[0].angle_fn(239) == 240.0
    assert warp_cw[0].angle_fn(240) == 120.0
    assert warp_cw[1].angle_fn(119) == 180.0
    assert warp_cw[1].angle_fn(120) == 60.0
    assert warp_cw[1].angle_fn(239) == 60.0
    assert warp_cw[1].angle_fn(240) == 300.0

    # Slow-orbit CCW + CW exact angles at step_idx 0 and 359.
    orbit_ccw = nlc.SCHEDULE_SPECS["slow_orbit_chase"]
    assert orbit_ccw[0].angle_fn(0) == pytest.approx(-44.75, abs=1e-12)
    assert orbit_ccw[0].angle_fn(359) == pytest.approx(45.0, abs=1e-12)
    assert orbit_ccw[1].angle_fn(0) == pytest.approx(135.25, abs=1e-12)
    assert orbit_ccw[1].angle_fn(359) == pytest.approx(225.0, abs=1e-12)

    orbit_cw = nlc.SLOW_ORBIT_CW_SPECS
    assert orbit_cw[0].angle_fn(0) == pytest.approx(44.75, abs=1e-12)
    assert orbit_cw[0].angle_fn(359) == pytest.approx(-45.0, abs=1e-12)
    assert orbit_cw[1].angle_fn(0) == pytest.approx(224.75, abs=1e-12)
    assert orbit_cw[1].angle_fn(359) == pytest.approx(135.0, abs=1e-12)

    # Verify sum(seg_scores) == ep_res["score"] AND simultaneous sense/score switch on real episode.
    cfg_short = nlc.LongChaseArenaConfig(
        chase_arm="stage_warp_3leg",
        growth_until_interval=20,
        settle_until_interval=30,
        override_segment_steps=8,
    )
    cppn = nom._part_a_omni_steering_cppn()
    _, snap, com0, phys, slots = _develop_adult(cppn, cfg_short)
    ep_spec = nlc.SCHEDULE_SPECS["stage_warp_3leg"][0]
    eff_steps = cfg_short.effective_episode_steps("stage_warp_3leg")
    eff_seg = cfg_short.effective_segment_len("stage_warp_3leg")
    pos_fn = lambda i: nt._beacon_position(
        com0, ep_spec.angle_fn(i, eff_steps), cfg_short.beacon_distance
    )
    ep_res = nom._run_omni_episode(
        cppn,
        snap,
        episode_id=ep_spec.episode_id,
        steps=eff_steps,
        sense_at=pos_fn,
        score_at=pos_fn,
        metric_kind="cum_dir_progress",
        config=cfg_short,
        homogeneous_mode=True,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 60.0,
        record_frames=True,
        frame_stride=1,
        record_com_trace=True,
    )
    assert ep_res["status"] == "eligible"
    segs = nlc.score_segments_from_com_trace(
        ep_res["com_trace"],
        com0,
        pos_fn,
        eff_seg,
        beacon_distance=cfg_short.beacon_distance,
    )
    assert len(segs) == 3
    assert sum(float(s["score"]) for s in segs) == pytest.approx(
        float(ep_res["score"]), abs=1e-12
    )
    # Simultaneous switch at step_idx (eff_seg - 1) -> eff_seg (frame indices eff_seg and eff_seg + 1)
    frames = ep_res["frames"]
    assert np.allclose(frames[eff_seg]["sense_beacon"], frames[eff_seg]["score_beacon"])
    assert np.allclose(
        frames[eff_seg]["sense_beacon"],
        nt._beacon_position(com0, 0.0, cfg_short.beacon_distance),
    )
    assert np.allclose(
        frames[eff_seg + 1]["sense_beacon"], frames[eff_seg + 1]["score_beacon"]
    )
    assert np.allclose(
        frames[eff_seg + 1]["sense_beacon"],
        nt._beacon_position(com0, 120.0, cfg_short.beacon_distance),
    )

    # Truncated trace must be rejected by score_segments_from_com_trace.
    with pytest.raises(ValueError):
        nlc.score_segments_from_com_trace(
            ep_res["com_trace"][:-1],
            com0,
            pos_fn,
            eff_seg,
            beacon_distance=cfg_short.beacon_distance,
        )


def test_antipodal_blind_cancellation():
    cfg = nlc.LongChaseArenaConfig(
        chase_arm="stage_warp_3leg",
        growth_until_interval=35,
        settle_until_interval=55,
        override_segment_steps=20,
    )
    cppn = _moving_blind_25_cppn()
    _, snap, com55, phys, slots = _develop_adult(cppn, cfg)
    dl = time.monotonic() + 90.0

    warp_abl = nlc._run_schedule_arm(
        cppn,
        snap,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    assert warp_abl["status"] == "eligible"
    assert float(warp_abl["mean_com_displacement"]) > 0.1
    assert warp_abl["trajectories_bit_identical"] is True
    assert len(warp_abl["all_segment_scores"]) == 6
    assert abs(float(warp_abl["mean_segment_score"])) <= 1e-12
    assert float(warp_abl["balanced_segment_score"]) <= 0.0

    orbit_abl = nlc._run_schedule_arm(
        cppn,
        snap,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    assert orbit_abl["status"] == "eligible"
    assert float(orbit_abl["mean_com_displacement"]) > 0.1
    assert orbit_abl["trajectories_bit_identical"] is True
    assert len(orbit_abl["all_segment_scores"]) == 6
    assert abs(float(orbit_abl["mean_segment_score"])) <= 1e-12
    assert float(orbit_abl["balanced_segment_score"]) <= 0.0

    static_abl = nlc._run_schedule_arm(
        cppn,
        snap,
        com55,
        nlc.SCHEDULE_SPECS["static_long_control"],
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    assert static_abl["status"] == "eligible"
    assert float(static_abl["mean_com_displacement"]) > 0.1
    assert static_abl["trajectories_bit_identical"] is True
    assert len(static_abl["all_segment_scores"]) == 3
    assert abs(float(static_abl["mean_segment_score"])) <= 1e-12
    assert float(static_abl["balanced_segment_score"]) <= 0.0


def _synthetic_1d_reciprocating_battery(
    axis_deg: float, speed_per_step: float, *, R: float = 4.5
) -> dict[str, object]:
    """Build a synthetic battery from a 1D reciprocating swimmer along +/-axis_deg."""
    origin = np.zeros(2, dtype=np.float64)
    u_axis = np.array(
        [math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg))],
        dtype=np.float64,
    )

    def _sim_trace(sense_fn, steps: int, invert: bool = False) -> np.ndarray:
        pts = np.zeros((steps + 1, 2), dtype=np.float64)
        for i in range(steps):
            b = sense_fn(i) - origin
            u_b = b / np.linalg.norm(b)
            proj = float(np.dot(u_b, u_axis))
            if invert:
                proj = -proj
            if abs(proj) < 1e-12:
                step_vec = np.zeros(2, dtype=np.float64)
            else:
                step_vec = math.copysign(speed_per_step, proj) * u_axis
            pts[i + 1] = pts[i] + step_vec
        return pts

    def _arm_from_specs(
        specs, *, sense_mode: str = "live", invert: bool = False
    ) -> dict[str, object]:
        all_segs = []
        all_scores = []
        ep_reds = []
        episodes = {}
        for sp in specs:
            score_fn = lambda i, ep=sp: nt._beacon_position(origin, ep.angle_fn(i), R)
            if sense_mode == "live":
                sense_fn = score_fn
            elif sense_mode == "no_warp":
                p0 = nt._beacon_position(origin, sp.leg_angles_deg[0], R)
                sense_fn = lambda _i, p=p0: p
            elif sense_mode == "fixed_start":
                p0 = nt._beacon_position(origin, float(sp.orbit_start_deg), R)
                sense_fn = lambda _i, p=p0: p
            elif sense_mode == "fixed_mid":
                mid_a = float(sp.orbit_start_deg) + 0.5 * float(sp.orbit_sweep_deg)
                p0 = nt._beacon_position(origin, mid_a, R)
                sense_fn = lambda _i, p=p0: p
            else:
                raise ValueError(sense_mode)
            trace = _sim_trace(sense_fn, sp.steps, invert=invert)
            segs = nlc.score_segments_from_com_trace(
                trace, origin, score_fn, sp.segment_len, beacon_distance=R
            )
            ep_sc = sum(float(s["score"]) for s in segs)
            disp = float(np.linalg.norm(trace[-1] - origin))
            ep_start_d = float(np.linalg.norm(trace[0] - score_fn(0)))
            ep_min_d = min(float(s["min_dist"]) for s in segs)
            ep_red = (ep_start_d - ep_min_d) / max(ep_start_d, 1e-12)
            ep_reds.append(ep_red)
            all_segs.extend(segs)
            all_scores.extend(float(s["score"]) for s in segs)
            episodes[sp.episode_id] = {
                "status": "eligible",
                "score": ep_sc,
                "com_displacement": disp,
                "alignment": ep_sc / max(disp, 1e-12),
                "segments": segs,
                "episode_dist_reduction_frac": ep_red,
                "overshoot_occurred": any(bool(s["overshoot_occurred"]) for s in segs),
            }
        mean_sc = float(np.mean(all_scores))
        min_sc = float(np.min(all_scores))
        return {
            "status": "eligible",
            "mean_segment_score": mean_sc,
            "min_segment_score": min_sc,
            "balanced_segment_score": 0.5 * mean_sc + 0.5 * min_sc,
            "all_segment_scores": all_scores,
            "mean_segment_dist_reduction_frac": float(
                np.mean([float(s["dist_reduction_frac"]) for s in all_segs])
            ),
            "mean_episode_dist_reduction_frac": float(np.mean(ep_reds)),
            "overshoot_occurred": any(bool(s["overshoot_occurred"]) for s in all_segs),
            "mean_effective_dir_speed": float(
                np.mean([float(s["effective_dir_speed"]) for s in all_segs])
            ),
            "episodes": episodes,
        }

    # Build static_8dir_240
    st8_eps = {}
    st8_scores = []
    st8_reds = []
    for ang in nlc.STATIC_8DIR_ANGLES_DEG:
        b = nt._beacon_position(origin, ang, R)
        fn = lambda _i, p=b: p
        trace = _sim_trace(fn, 240, invert=False)
        segs = nlc.score_segments_from_com_trace(trace, origin, fn, 240, beacon_distance=R)
        sc = float(segs[0]["score"])
        disp = float(np.linalg.norm(trace[-1] - origin))
        key = f"{int(round(ang))}"
        st8_eps[key] = {
            "status": "eligible",
            "angle_deg": float(ang),
            "score": sc,
            "com_displacement": disp,
            "alignment": sc / max(disp, 1e-12),
            "segments": segs,
            "episode_dist_reduction_frac": float(segs[0]["dist_reduction_frac"]),
            "overshoot_occurred": bool(segs[0]["overshoot_occurred"]),
        }
        st8_scores.append(sc)
        st8_reds.append(float(segs[0]["dist_reduction_frac"]))
    hex_scores = [st8_eps[f"{int(round(a))}"]["score"] for a in nlc.STATIC_HEX_6DIR_ANGLES_DEG]
    tr_scores = [st8_eps[f"{int(round(a))}"]["score"] for a in nlc.STATIC_TRAIN_3DIR_ANGLES_DEG]
    tr_reds = [
        st8_eps[f"{int(round(a))}"]["episode_dist_reduction_frac"]
        for a in nlc.STATIC_TRAIN_3DIR_ANGLES_DEG
    ]
    static_8dir = {
        "status": "eligible",
        "episodes": st8_eps,
        "max_score": float(max(st8_scores)),
        "hex_6dir_min": float(min(hex_scores)),
        "hex_6dir_mean": float(np.mean(hex_scores)),
        "train_3dir_mean": float(np.mean(tr_scores)),
        "train_3dir_min": float(min(tr_scores)),
        "train_3dir_mean_dist_reduction_frac": float(np.mean(tr_reds)),
        "align_0deg": float(st8_eps["0"]["alignment"]),
        "align_90deg": float(st8_eps["90"]["alignment"]),
        "min_hex_align": float(
            min(st8_eps[f"{int(round(a))}"]["alignment"] for a in nlc.STATIC_HEX_6DIR_ANGLES_DEG)
        ),
        "overshoot_occurred": any(bool(e["overshoot_occurred"]) for e in st8_eps.values()),
        "mean_effective_dir_speed": float(np.mean(tr_scores)) / 24.0,
    }

    w_ccw = _arm_from_specs(nlc.SCHEDULE_SPECS["stage_warp_3leg"])
    w_cw = _arm_from_specs(nlc.STAGE_WARP_CW_SPECS)
    w_nw = _arm_from_specs(nlc.SCHEDULE_SPECS["stage_warp_3leg"], sense_mode="no_warp")
    w_inv = _arm_from_specs(nlc.SCHEDULE_SPECS["stage_warp_3leg"], invert=True)
    o_ccw = _arm_from_specs(nlc.SCHEDULE_SPECS["slow_orbit_chase"])
    o_cw = _arm_from_specs(nlc.SLOW_ORBIT_CW_SPECS)
    o_fs = _arm_from_specs(nlc.SCHEDULE_SPECS["slow_orbit_chase"], sense_mode="fixed_start")
    o_fm = _arm_from_specs(nlc.SCHEDULE_SPECS["slow_orbit_chase"], sense_mode="fixed_mid")
    o_inv = _arm_from_specs(nlc.SCHEDULE_SPECS["slow_orbit_chase"], invert=True)
    st_inv = _arm_from_specs(nlc.SCHEDULE_SPECS["static_long_control"], invert=True)

    dummy_ok = {"status": "eligible", "mean_segment_score": 0.0, "max_com_displacement": 0.0}
    return {
        "stage_warp_ccw": w_ccw,
        "stage_warp_cw_heldout": w_cw,
        "stage_warp_no_warp": w_nw,
        "stage_warp_grad_inv": w_inv,
        "stage_warp_field_ablated": dummy_ok,
        "slow_orbit_ccw": o_ccw,
        "slow_orbit_cw_heldout": o_cw,
        "slow_orbit_fixed_start": o_fs,
        "slow_orbit_fixed_mid": o_fm,
        "slow_orbit_grad_inv": o_inv,
        "slow_orbit_field_ablated": dummy_ok,
        "static_8dir_240": static_8dir,
        "static_grad_inv": st_inv,
        "static_signaling_ablated": dummy_ok,
        "static_field_ablated": dummy_ok,
        "static_adult_iso": dummy_ok,
        "static_drive_off": dummy_ok,
        "static_frozen_drive": dummy_ok,
        "static_axial_only": dummy_ok,
        "dev_default_interpreter": dummy_ok,
        "warp_gain_over_no_warp": float(w_ccw["mean_segment_score"])
        - float(w_nw["mean_segment_score"]),
        "gain_over_fixed_start_mean": float(o_ccw["mean_segment_score"])
        - float(o_fs["mean_segment_score"]),
        "gain_over_fixed_mid_mean": float(o_ccw["mean_segment_score"])
        - float(o_fm["mean_segment_score"]),
    }


def test_anti_1d_cheat_classifier():
    # 1. Pure +/-y (90 deg) 1D reciprocating trajectory: rejected as 2D slow tracker.
    bat_y = _synthetic_1d_reciprocating_battery(90.0, 0.009)
    cls_y = nlc.classify_long_chase_champion(bat_y)
    assert cls_y["is_active_2d_slow_tracker"] is False
    assert cls_y["is_active_stage_warper"] is False
    assert cls_y["is_multi_direction_taxis_240"] is False
    assert cls_y["summary_label"] == "axis_restricted_responder"

    # 2. 75-deg oblique 1D reciprocating trajectory (v=0.009/step):
    # Gets >0.25 on 0 & 180 deg and align_90deg ~= 0.966, yet align_0deg = cos(75) ~= 0.259 < 0.80!
    bat_75 = _synthetic_1d_reciprocating_battery(75.0, 0.009)
    assert float(bat_75["static_8dir_240"]["episodes"]["0"]["score"]) > 0.25
    assert float(bat_75["static_8dir_240"]["episodes"]["180"]["score"]) > 0.25
    assert float(bat_75["static_8dir_240"]["align_90deg"]) >= 0.80
    assert float(bat_75["static_8dir_240"]["align_0deg"]) == pytest.approx(
        math.cos(math.radians(75.0)), abs=1e-9
    )
    # Force high slow_orbit chunk scores & fixed_mid gain to prove align_0deg alone rejects 75-deg 1D cheat.
    bat_75["slow_orbit_ccw"]["min_segment_score"] = 0.50
    bat_75["slow_orbit_cw_heldout"]["min_segment_score"] = 0.50
    bat_75["gain_over_fixed_mid_mean"] = 0.20
    cls_75 = nlc.classify_long_chase_champion(bat_75)
    assert cls_75["is_active_2d_slow_tracker"] is False
    assert cls_75["is_active_stage_warper"] is False
    assert cls_75["is_multi_direction_taxis_240"] is False
    assert cls_75["summary_label"] == "axis_restricted_responder"

    # 2b. 60-deg worst-case 1D axis (max_phi min_hex |cos(phi-a)| == cos(60) == 0.5000 < 0.51):
    # Strictly rejected by min_hex_align >= 0.51 across ALL three 2D labels!
    bat_60 = _synthetic_1d_reciprocating_battery(60.0, 0.015)
    assert float(bat_60["static_8dir_240"]["min_hex_align"]) == pytest.approx(0.50, abs=1e-9)
    cls_60 = nlc.classify_long_chase_champion(bat_60)
    assert cls_60["is_active_stage_warper"] is False
    assert cls_60["is_active_2d_slow_tracker"] is False
    assert cls_60["is_multi_direction_taxis_240"] is False
    assert cls_60["summary_label"] == "axis_restricted_responder"

    # 3. Idle trajectory gets "non_responder".
    bat_idle = _synthetic_1d_reciprocating_battery(0.0, 0.0)
    cls_idle = nlc.classify_long_chase_champion(bat_idle)
    assert cls_idle["is_active_stage_warper"] is False
    assert cls_idle["is_active_2d_slow_tracker"] is False
    assert cls_idle["is_multi_direction_taxis_240"] is False
    assert cls_idle["summary_label"] == "non_responder"

    # 4. Failure ONLY in static_adult_iso does NOT set shared_battery_failures > 0.
    bat_iso_fail = _synthetic_1d_reciprocating_battery(0.0, 0.0)
    bat_iso_fail["static_adult_iso"] = {"status": "ineligible", "reason": "bond_limit"}
    cls_iso = nlc.classify_long_chase_champion(bat_iso_fail)
    assert cls_iso["shared_battery_failures"] == 0
    assert cls_iso["total_battery_physics_failures"] == 1
    assert cls_iso["summary_label"] == "non_responder"


def test_fast_path_proof():
    cfg = nlc.LongChaseArenaConfig(chase_arm="stage_warp_3leg")
    fp = nlc.measure_fast_path_and_timing(
        nlc._part_a_long_chase_cppn(), InterpreterGenome.default(), cfg
    )
    assert fp["prefix_fast_physics_intervals"] == 55
    assert fp["episode_fast_physics_intervals"] == [360, 360]
    assert fp["all_intervals_fast_path"] is True
    assert float(fp["seconds_per_interval"]) > 0.0
    assert float(fp["pessimistic_6worker_trial_seconds"]) > 0.0


def test_part_a_full_gate(tmp_path):
    part_a_dir = tmp_path / "part_a"
    part_a = nlc.run_part_a_diagnostics(part_a_dir)

    assert part_a["all_passed"] is True
    assert part_a["stage_warp_3leg"]["passed"] is True
    assert float(part_a["stage_warp_3leg"]["mean_segment_score"]) >= 0.30
    assert float(part_a["stage_warp_3leg"]["min_segment_score"]) >= 0.12
    assert float(part_a["stage_warp_warp_gain_over_no_warp"]) >= 0.30
    assert float(part_a["stage_warp_grad_inv"]["mean_segment_score"]) <= -0.20
    assert abs(float(part_a["stage_warp_field_ablated"]["mean_segment_score"])) <= 1e-12
    assert part_a["stage_warp_field_ablated"]["trajectories_bit_identical"] is True
    assert float(part_a["stage_warp_adult_iso"]["max_com_displacement"]) <= 1e-12

    assert part_a["slow_orbit_chase"]["passed"] is True
    assert float(part_a["slow_orbit_chase"]["mean_segment_score"]) >= 0.60
    assert float(part_a["slow_orbit_chase"]["min_segment_score"]) >= 0.45
    assert float(part_a["slow_orbit_gain_over_fixed_start"]) >= 0.10
    assert float(part_a["slow_orbit_gain_over_fixed_mid"]) >= 0.05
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

    assert part_a["fast_path_timing"]["prefix_fast_physics_intervals"] == 55
    assert part_a["fast_path_timing"]["episode_fast_physics_intervals"] == [360, 360]
    pos_cls = part_a["positive_control_classification"]
    assert pos_cls["is_active_stage_warper"] is True
    assert pos_cls["is_multi_direction_taxis_240"] is True
    assert pos_cls["summary_label"] == "active_stage_warper"
    assert part_a["positive_control_static_adult_iso_status"] == "eligible"
    assert float(part_a["positive_control_static_adult_iso_max_disp"]) <= 1e-12
    assert float(part_a["positive_control_min_hex_align"]) >= 0.51

    img = mpimg.imread(part_a_dir / "part_a_long_chase_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    kf = mpimg.imread(part_a_dir / "part_a_long_chase_keyframe.png")
    assert kf.ndim == 3 and kf.shape[0] > 50 and kf.shape[1] > 50
    with Image.open(part_a_dir / "part_a_long_chase.gif") as gif:
        assert getattr(gif, "n_frames", 1) == 121


def test_separate_suite_pilot_production_analyze_only_and_tamper_guards(
    tmp_path, monkeypatch
):
    tiny_cfg = nlc.LongChaseArenaConfig(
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

    # Stub Part A in this tiny E2E test so we test the separate-suite pilot->prod->analyze
    # pipeline & tamper guards cleanly even with reduced steps.
    def _stub_part_a(out_dir, *, config=None):
        from pathlib import Path

        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=False)
        doc = {"schema_version": 1, "all_passed": True, "stubbed_for_tiny_e2e": True}
        (p / "part_a_summary.json").write_text(json.dumps(doc), encoding="utf-8")
        return doc

    monkeypatch.setattr(nlc, "run_part_a_diagnostics", _stub_part_a)

    run_root = tmp_path / "slice9_e2e"
    pilot_report = nlc.run_pilot_suite(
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
    assert pilot_manifest["approved_budget"] is False
    assert pilot_manifest["completed_trials"] == 3
    assert pilot_manifest["total_trials"] == 3

    # --- Tamper test 1: 1-byte tamper of pilot_gate.json provenance hash ---
    gate_path = run_root / "pilot_gate.json"
    orig_gate_bytes = gate_path.read_bytes()
    tampered_gate = json.loads(orig_gate_bytes.decode("utf-8"))
    orig_sha = tampered_gate["provenance"]["sources"][0]["sha256"]
    tampered_gate["provenance"]["sources"][0]["sha256"] = (
        ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
    )
    gate_path.write_text(json.dumps(tampered_gate, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        nlc.run_production_suite(
            run_root,
            template=tiny_cfg,
            max_workers=2,
            suite_timeout_seconds=600.0,
            compare_timeout_seconds=300.0,
        )
    assert not (run_root / "prod_suite").exists()
    gate_path.write_bytes(orig_gate_bytes)

    # --- Tamper test 2: 1-byte tamper of seed-0 candidates.jsonl ---
    cand_path = (
        run_root / "pilot_suite" / "first" / "stage_warp_3leg" / "seed_0" / "candidates.jsonl"
    )
    orig_cand_bytes = cand_path.read_bytes()
    cand_path.write_bytes(orig_cand_bytes + b" ")
    with pytest.raises(ValueError):
        nlc.run_production_suite(
            run_root,
            template=tiny_cfg,
            max_workers=2,
            suite_timeout_seconds=600.0,
            compare_timeout_seconds=300.0,
        )
    assert not (run_root / "prod_suite").exists()
    cand_path.write_bytes(orig_cand_bytes)

    # --- Real production run: seeds 1, 2 (6 trials) into fresh prod_suite/ ---
    summary = nlc.run_production_suite(
        run_root,
        template=tiny_cfg,
        max_workers=2,
        suite_timeout_seconds=600.0,
        compare_timeout_seconds=300.0,
    )
    assert summary["status"] == "completed"
    assert summary["approved_budget"] is False
    assert summary["trials"] == 9
    assert summary["pilot_trials"] == 3
    assert summary["production_trials"] == 6
    assert summary["initial_populations_match"] is True
    assert summary["champion_replays_verified"] == 9
    assert summary["champion_replay_matches"] is True

    # Explicitly verify all 9/9 status.json == "completed" (catches any completed_trials early exit!)
    for arm in nlc.CHASE_CONDITIONS:
        st0 = _read_json(run_root / "pilot_suite" / "first" / arm / "seed_0" / "status.json")
        assert st0["status"] == "completed"
        for seed in (1, 2):
            st = _read_json(
                run_root / "prod_suite" / "first" / arm / f"seed_{seed}" / "status.json"
            )
            assert st["status"] == "completed"

    for fname in (
        "summary.json",
        "summary.csv",
        "paired.csv",
        "long_chase_comparison.png",
        "best_stage_warp.gif",
        "best_stage_warp_keyframe.png",
        "best_slow_orbit.gif",
        "best_slow_orbit_keyframe.png",
    ):
        assert (run_root / "analysis" / fname).exists()

    # Overwrite guard: re-running analyze-only into existing analysis dir MUST raise FileExistsError.
    with pytest.raises(FileExistsError):
        nlc.compare_long_chase_suite(run_root, run_root / "analysis", verify_replays=True)

    # Simulated doc commit / plot re-render: git_revision & git_status change while core sources stay identical.
    orig_prov_fn = nlc._long_chase_provenance

    def _simulated_doc_commit_prov(deadline: float):
        prov = orig_prov_fn(deadline)
        prov = dict(prov)
        prov["git_revision"] = "deadbeef" * 5
        prov["git_status"] = " M doc/roadmap_ja.md\n"
        return prov

    monkeypatch.setattr(nlc, "_long_chase_provenance", _simulated_doc_commit_prov)
    re_out = run_root / "analysis_rerender"
    re_summary = nlc.compare_long_chase_suite(run_root, re_out, verify_replays=True)
    assert re_summary["status"] == "completed"
    assert re_summary["trials"] == 9
    assert re_summary["champion_replay_matches"] is True
    assert (re_out / "long_chase_comparison.png").exists()
