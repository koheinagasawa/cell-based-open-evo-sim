"""Deterministic tests for Slice 11 dual-field approach-vs-flee & zero-shot hazard avoidance."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import matplotlib.image as mpimg
import numpy as np
from PIL import Image
import pytest

from experiments.body_observation import neat_dual_field_detour as ndf
from experiments.body_observation import neat_taxis_evolution as nt
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
)
from simulation.fields import FieldChannel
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


def _blind_moving_28_cppn() -> CPPNGenome:
    """5-cell swimming chain using ONLY internal oscillator + bond signals (ZERO field inputs)."""
    n_cells = 5
    theta = 0.65
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(28, "tanh", 0.10),
        NodeGene(29, "tanh", 0.0),
        NodeGene(30, "tanh", 0.0),
        NodeGene(31, "tanh", 5.0),
        NodeGene(32, "identity", 0.0),
        NodeGene(33, "identity", 1.0),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "identity", 0.0),
        NodeGene(36, "identity", 1.0),
        NodeGene(37, "identity", 0.0),
        NodeGene(38, "identity", 0.0),
        NodeGene(39, "tanh", 0.0),
        NodeGene(40, "tanh", 6.0 * (n_cells - 1.5)),
        NodeGene(41, "gaussian", 0.0),
        NodeGene(42, "tanh", -6.0),
        NodeGene(43, "tanh", 6.0),
        NodeGene(44, "tanh", 0.0),
        NodeGene(45, "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, 28, r * ct),
        ConnectionGene(3, 28, -r * st),
        ConnectionGene(2, 29, r * st),
        ConnectionGene(3, 29, r * ct),
        ConnectionGene(0, 40, -6.0),
        ConnectionGene(40, 32, 1.0),
        ConnectionGene(5, 32, -2.0),
        ConnectionGene(0, 41, 4.0),
        ConnectionGene(2, 42, 4.0),
        ConnectionGene(41, 42, 6.0),
        ConnectionGene(2, 43, 4.0),
        ConnectionGene(41, 43, -6.0),
        ConnectionGene(42, 30, 2.5),
        ConnectionGene(43, 30, 2.5),
        ConnectionGene(21, 44, 2.5),
        ConnectionGene(41, 44, 6.0),
        ConnectionGene(21, 45, 2.5),
        ConnectionGene(41, 45, -6.0),
        ConnectionGene(44, 30, 1.5),
        ConnectionGene(45, 30, 1.5),
        ConnectionGene(21, 39, 1.5),
    )
    return CPPNGenome(28, 12, nodes, conns, tuple(range(28, 40)))


def test_config_28_input_initialization_and_gen0_parity():
    cfg_default = ndf.DualFieldDetourConfig()
    assert cfg_default.input_size == 28
    assert cfg_default.output_ids == tuple(range(28, 40))
    assert cfg_default.initial_edge_count == 92
    assert cfg_default.structural.max_connections == 128
    assert cfg_default.episode_steps == 200
    assert cfg_default.hazard_lambda == 10.0
    assert cfg_default.total_control_intervals() == 855
    assert cfg_default.approved_budget is True

    with pytest.raises(ValueError):
        ndf.DualFieldDetourConfig(dual_condition="invalid_cond")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ndf.DualFieldDetourConfig(hazard_tau=0.0)
    with pytest.raises(ValueError):
        ndf.DualFieldDetourConfig(hazard_tau=1.0)
    with pytest.raises(ValueError):
        ndf.DualFieldDetourConfig(hazard_lambda=-1.0)

    # Gen-0 initial genomes across all 3 conditions MUST be bit-identical for a given seed,
    # with output_ids=28..39, 28..31="tanh", 32..39="identity", and exactly 92 edges.
    gen0_by_cond: dict[str, list[dict]] = {}
    for cond in ndf.DUAL_CONDITIONS:
        cfg = ndf.DualFieldDetourConfig(seed=0, dual_condition=cond, population_size=6)
        pop, _ = ndf.build_initial_dual_population(cfg)
        assert len(pop) == 6
        for g in pop:
            cppn = g.to_cppn()
            assert cppn.input_size == 28
            assert cppn.output_size == 12
            assert cppn.output_ids == tuple(range(28, 40))
            assert len(cppn.connections) == 92
            node_map = {n.id: n for n in cppn.nodes}
            for oid in range(28, 32):
                assert node_map[oid].activation == "tanh"
            for oid in range(32, 40):
                assert node_map[oid].activation == "identity"
        gen0_by_cond[cond] = [g.to_dict() for g in pop]
    assert gen0_by_cond["dual_field_local"] == gen0_by_cond["attract_only_control"]
    assert gen0_by_cond["dual_field_local"] == gen0_by_cond["dual_field_world_control"]


def test_secondary_inputs_independent_harness_toxin_penalty_mirror_and_blind_invariants():
    # 1. Verify inputs[25:28] non-zero on dual conditions & exact 0.0 on attract_only_control,
    # AND independent harness cell_max toxin penalty is POSITIVE & IDENTICAL across ALL 3
    # conditions (including attract_only_control!) on a blind genome with overlapping toxin!
    blind_cppn = _blind_moving_28_cppn()
    blind_genome = _neat_from_cppn(blind_cppn)
    slots = InterpreterGenome.default()

    # Dedicated overlapping-toxin config where toxin B is near origin so cells experience val_B > tau!
    overlap_cfg = ndf.DualFieldDetourConfig(
        growth_until_interval=20,
        settle_until_interval=30,
        episode_steps=20,
        detour_food_distance=7.0,
        detour_food_sigma=7.0,
        detour_toxin_distance=1.0,
        detour_toxin_sigma=1.5,
        detour_offset_deg=12.0,
        hazard_lambda=4.0,
        hazard_tau=0.25,
    )
    phys = ndf.build_dual_physics_config(overlap_cfg)

    dev_world = ndf._DualFieldArenaWorld(
        blind_cppn,
        slot_genome=slots,
        seed=overlap_cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=overlap_cfg.food_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=overlap_cfg.toxin_sigma,
        secondary_field_source=None,
        growth_until_interval=overlap_cfg.growth_until_interval,
    )
    for _ in range(overlap_cfg.settle_until_interval):
        dev_world.step()
    adult_snap = dev_world.snapshot()
    com_origin = np.mean([c.position for c in dev_world.cells], axis=0)
    dl = time.monotonic() + 120.0

    detour_by_cond: dict[str, dict] = {}
    for cond in ndf.DUAL_CONDITIONS:
        cfg_c = ndf.DualFieldDetourConfig(
            dual_condition=cond,
            growth_until_interval=20,
            settle_until_interval=30,
            episode_steps=20,
            detour_food_distance=7.0,
            detour_food_sigma=7.0,
            detour_toxin_distance=1.0,
            detour_toxin_sigma=1.5,
            detour_offset_deg=12.0,
            hazard_lambda=4.0,
            hazard_tau=0.25,
        )
        arm = ndf._run_detour_arm(
            blind_cppn,
            adult_snap,
            com_origin,
            ndf.DETOUR_0_180_SPECS,
            cfg_c,
            field_frame=cfg_c.field_frame,
            slot_genome=slots,
            physics_config=phys,
            mono_deadline=dl,
            zero_secondary_field_inputs=cfg_c.zero_secondary_field_inputs,
        )
        assert arm["status"] == "eligible"
        for ep in arm["episodes"].values():
            if cond == "attract_only_control":
                assert float(ep["step0_max_abs_secondary"]) == 0.0
            else:
                assert float(ep["step0_max_abs_secondary"]) > 0.0
            assert float(ep["cell_max_exposure"]) > 0.05
            assert float(ep["toxin_penalty"]) > 0.20
        detour_by_cond[cond] = arm

    # Blind genome ignores all fields -> exact identical cell_max exposure & penalty across ALL 3 conditions!
    ref_exp = float(detour_by_cond["dual_field_local"]["mean_cell_max_exposure"])
    ref_pen = float(detour_by_cond["dual_field_local"]["mean_toxin_penalty"])
    assert ref_exp > 0.05 and ref_pen > 0.20
    assert float(detour_by_cond["attract_only_control"]["mean_cell_max_exposure"]) == pytest.approx(
        ref_exp, abs=1e-12
    )
    assert float(detour_by_cond["dual_field_world_control"]["mean_cell_max_exposure"]) == pytest.approx(
        ref_exp, abs=1e-12
    )
    assert float(detour_by_cond["attract_only_control"]["mean_toxin_penalty"]) == pytest.approx(
        ref_pen, abs=1e-12
    )
    # Blind genome detour score MUST be <= 1e-12 (exact antipodal food cancellation - positive toxin penalty).
    assert float(detour_by_cond["dual_field_local"]["mean_score"]) <= 1e-12
    assert float(detour_by_cond["dual_field_local"]["mean_score"]) < -0.15

    # Verify hand-computed Gaussian value matches harness FieldChannel on t=55 cells!
    ep0_spec = ndf.DETOUR_0_180_SPECS[0]
    pos_b0 = nt._beacon_position(
        com_origin, ep0_spec.toxin_angle_deg, overlap_cfg.detour_toxin_distance
    )
    manual_max_t55 = max(
        math.exp(
            -0.5
            * (
                (float(c["position"][0]) - float(pos_b0[0])) ** 2
                + (float(c["position"][1]) - float(pos_b0[1])) ** 2
            )
            / (overlap_cfg.detour_toxin_sigma ** 2)
        )
        for c in adult_snap["cells"]
    )
    assert float(
        detour_by_cond["dual_field_local"]["episodes"][ep0_spec.episode_id]["t55_max_val_B"]
    ) == pytest.approx(manual_max_t55, abs=1e-12)

    # 2. Moving blind genome on 4 training episodes: 4 bit-identical trajectories & |mean| <= 1e-12.
    ev_blind = ndf.evaluate_dual_field_candidate(
        blind_genome,
        slots,
        ndf.DualFieldDetourConfig(
            growth_until_interval=20, settle_until_interval=30, episode_steps=20
        ),
    )
    assert ev_blind["status"] == "eligible"
    assert abs(float(ev_blind["training_score"])) <= 1e-12
    assert float(ev_blind["mean_episode_displacement"]) > 0.01

    # 3. attract_only_control produces bit-identical trajectories on mirror episodes (+12 vs -12, mirror_deflect == 0.0).
    part_a_cppn = ndf._part_a_dual_field_local_cppn()
    cfg_att = ndf.DualFieldDetourConfig(
        dual_condition="attract_only_control",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=40,
    )
    phys_a = ndf.build_dual_physics_config(cfg_att)
    w_att = ndf._DualFieldArenaWorld(
        part_a_cppn,
        slot_genome=slots,
        seed=0,
        physics_dt=phys_a.dt,
        max_cells=phys_a.max_cells,
        physics_config=phys_a,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg_att.food_sigma,
        field_source=None,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=cfg_att.toxin_sigma,
        secondary_field_source=None,
        zero_secondary_field_inputs=True,
        growth_until_interval=cfg_att.growth_until_interval,
    )
    for _ in range(cfg_att.settle_until_interval):
        w_att.step()
    snap_att = w_att.snapshot()
    com_att = np.mean([c.position for c in w_att.cells], axis=0)
    att_det = ndf._run_detour_arm(
        part_a_cppn,
        snap_att,
        com_att,
        ndf.DETOUR_0_180_SPECS,
        cfg_att,
        field_frame="body_local",
        slot_genome=slots,
        physics_config=phys_a,
        mono_deadline=time.monotonic() + 120.0,
        zero_secondary_field_inputs=True,
        record_com_trace=True,
    )
    assert att_det["status"] == "eligible"
    assert (
        att_det["episodes"]["det_0_pos"]["com_trace"]
        == att_det["episodes"]["det_0_neg"]["com_trace"]
    )
    assert (
        att_det["episodes"]["det_180_pos"]["com_trace"]
        == att_det["episodes"]["det_180_neg"]["com_trace"]
    )
    assert abs(float(att_det["mirror_deflect"])) <= 1e-12


def test_part_a_dual_field_full_gate_and_artifacts(tmp_path):
    cppn = ndf._part_a_dual_field_local_cppn()
    assert cppn.input_size == 28
    assert cppn.output_ids == tuple(range(28, 40))
    # Strictly ZERO edges from inputs 6..13 (world neighbor rel_pos).
    assert [c for c in cppn.connections if 6 <= c.source <= 13] == []
    edge_pairs = {(c.source, c.target) for c in cppn.connections}
    assert (19, 55) in edge_pairs
    assert (26, 55) in edge_pairs
    assert (20, 39) in edge_pairs
    assert (27, 39) in edge_pairs

    part_a_dir = tmp_path / "part_a"
    part_a = ndf.run_part_a_diagnostics(part_a_dir)

    assert part_a["final_cells"] == 5
    assert part_a["hinge_count"] == 3
    assert part_a["relpos_input_edges_count"] == 0
    assert part_a["all_passed"] is True
    pos_cls = part_a["positive_control_classification"]
    assert pos_cls["shared_non_iso_failures"] == 0
    assert pos_cls["summary_label"] == "full_dual_channel_avoider"

    tr = part_a["train_discrim_4ep"]
    assert tr["passed"] is True
    assert float(tr["food_mean"]) >= 0.70
    assert float(tr["food_min"]) >= 0.60
    assert float(tr["flee_mean"]) >= 0.70
    assert float(tr["flee_min"]) >= 0.60
    assert float(part_a["primary_grad_inv_food"]["mean_score"]) < 0.0
    assert float(part_a["secondary_grad_inv_flee"]["mean_score"]) < 0.0
    assert part_a["both_fields_ablated"]["trajectories_bit_identical"] is True
    assert abs(float(part_a["both_fields_ablated"]["mean_score"])) <= 1e-12
    assert float(part_a["adult_iso"]["max_com_displacement"]) <= 1e-12

    det = part_a["zeroshot_detour_0_180"]
    det_att = part_a["zeroshot_detour_secondary_ablated"]
    assert det["passed"] is True
    assert float(det["max_t55_max_val_B"]) < 0.25
    assert float(part_a["zeroshot_detour_90_270"]["max_t55_max_val_B"]) < 0.25
    assert float(det_att["mean_toxin_penalty"]) >= 0.15
    assert float(det["mean_cell_max_exposure"]) < float(det_att["mean_cell_max_exposure"])
    assert float(det["mean_score"]) > float(det_att["mean_score"]) + 0.05
    assert abs(float(det_att["mirror_deflect"])) <= 1e-12

    rot90 = part_a["rotation_90deg_invariance"]
    assert rot90["passed"] is True
    assert float(rot90["body_local_max_abs_score_diff"]) <= 1e-6
    assert float(rot90["world_max_abs_score_diff"]) >= 0.15

    fp = part_a["fast_path_timing"]
    assert fp["all_intervals_fast_path"] is True
    for frame_key in ("body_local", "world"):
        f_doc = fp[frame_key]
        assert f_doc["prefix_fast_physics_intervals"] == 55
        assert f_doc["episode_fast_physics_intervals"] == [200, 200, 200, 200]
        assert f_doc["all_intervals_fast_path"] is True

    img = mpimg.imread(part_a_dir / "part_a_dual_field_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    kf = mpimg.imread(part_a_dir / "part_a_detour_keyframe.png")
    assert kf.ndim == 3 and kf.shape[0] > 50 and kf.shape[1] > 50
    with Image.open(part_a_dir / "part_a_detour.gif") as gif:
        assert getattr(gif, "n_frames", 1) == 101


def test_parallel_pilot_production_analyze_only_provenance_and_tamper_guards(
    tmp_path, monkeypatch
):
    tiny_cfg = ndf.DualFieldDetourConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        growth_until_interval=6,
        settle_until_interval=10,
        episode_steps=10,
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

    monkeypatch.setattr(ndf, "run_part_a_diagnostics", _stub_part_a)

    run_root = tmp_path / "slice11_e2e"
    pilot_report = ndf.run_pilot_suite(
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

    prov_paths = {
        Path(s["path"]).name for s in pilot_manifest["provenance"]["sources"]
    }
    for req_name in (
        "neat_dual_field_detour.py",
        "neat_local_frame_chase.py",
        "neat_taxis_evolution.py",
        "bending_organism.py",
        "fields.py",
        "world.py",
        "agent.py",
        "cell.py",
        "policies.py",
        "runner.py",
    ):
        assert req_name in prov_paths

    # 1-byte tamper of seed-0 candidates.jsonl MUST reject BEFORE creating prod_suite/.
    cand_path = (
        run_root
        / "pilot_suite"
        / "first"
        / "dual_field_local"
        / "seed_0"
        / "candidates.jsonl"
    )
    orig_cand = cand_path.read_bytes()
    cand_path.write_bytes(orig_cand + b" ")
    with pytest.raises(ValueError):
        ndf.run_production_suite(
            run_root,
            template=tiny_cfg,
            max_workers=2,
            suite_timeout_seconds=600.0,
            compare_timeout_seconds=300.0,
        )
    assert not (run_root / "prod_suite").exists()
    cand_path.write_bytes(orig_cand)

    # Real production run: seeds 1, 2 (6 trials) -> 3 + 6 = 9 completion + unified analysis.
    summary = ndf.run_production_suite(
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

    # Verify actual runtime observed_field_frame & observed_secondary_sensing in ALL 9 trials!
    for cond in ndf.DUAL_CONDITIONS:
        expected_frame = ndf.DUAL_CONDITION_SPECS[cond]["field_frame"]
        expected_sec = not bool(
            ndf.DUAL_CONDITION_SPECS[cond]["zero_secondary_field_inputs"]
        )
        for seed in ndf.ALL_SEEDS:
            s_dir = run_root / ("pilot_suite" if seed == 0 else "prod_suite")
            t_dir = s_dir / "first" / cond / f"seed_{seed}"
            st = _read_json(t_dir / "status.json")
            cfg_doc = _read_json(t_dir / "config.json")
            bat = _read_json(t_dir / "champion_battery.json")
            rows = _read_jsonl(t_dir / "candidates.jsonl")
            assert st["status"] == "completed"
            assert st["observed_field_frame"] == expected_frame
            assert st["observed_secondary_sensing"] is expected_sec
            assert cfg_doc["observed_field_frame"] == expected_frame
            assert cfg_doc["observed_secondary_sensing"] is expected_sec
            assert bat["observed_field_frame"] == expected_frame
            assert bat["observed_secondary_sensing"] is expected_sec
            assert all(r["observed_field_frame"] == expected_frame for r in rows)
            assert all(r["observed_secondary_sensing"] is expected_sec for r in rows)

    for fname in (
        "summary.json",
        "summary.csv",
        "paired.csv",
        "dual_field_comparison.png",
        "best_dual_field.gif",
        "best_dual_field_keyframe.png",
    ):
        assert (run_root / "analysis" / fname).exists()

    # Overwrite guard: FileExistsError on existing analysis directory.
    with pytest.raises(FileExistsError):
        ndf.compare_dual_field_suite(
            run_root, run_root / "analysis", verify_replays=True
        )

    # --analyze-only after simulated doc-only git revision/status change.
    orig_prov = ndf._dual_field_provenance

    def _sim_doc_prov(deadline: float):
        p = dict(orig_prov(deadline))
        p["git_revision"] = "deadbeef" * 5
        p["git_status"] = " M doc/roadmap_ja.md\n"
        return p

    monkeypatch.setattr(ndf, "_dual_field_provenance", _sim_doc_prov)
    re_dir = run_root / "analysis_rerender"
    re_sum = ndf.compare_dual_field_suite(run_root, re_dir, verify_replays=True)
    assert re_sum["status"] == "completed"
    assert re_sum["trials"] == 9
    assert re_sum["champion_replay_matches"] is True
    assert (re_dir / "dual_field_comparison.png").exists()


def test_pilot_seed0_adult_iso_gate_partial_resonance_and_rejection():
    bat_ok = {
        "shared_non_iso_failures": 0,
        "train_adult_iso": {
            "status": "eligible",
            "max_com_displacement": 3.2e-15,
            "episodes": {
                "ep0_food_0": {"status": "eligible", "com_displacement": 3.2e-15},
                "ep1_food_180": {"status": "eligible", "com_displacement": 2.1e-15},
                "ep2_toxin_0": {"status": "eligible", "com_displacement": 1.1e-15},
                "ep3_toxin_180": {"status": "eligible", "com_displacement": 2.8e-15},
            },
        },
    }
    assert ndf._pilot_seed0_adult_iso_ok(bat_ok) is True

    bat_partial = {
        "shared_non_iso_failures": 0,
        "train_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "ep0_food_0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "ep1_food_180": {"status": "eligible", "com_displacement": 4.0e-15},
                "ep2_toxin_0": {"status": "eligible", "com_displacement": 2.0e-15},
                "ep3_toxin_180": {"status": "eligible", "com_displacement": 1.0e-15},
            },
        },
    }
    assert ndf._pilot_seed0_adult_iso_ok(bat_partial) is True

    bat_viol = {
        "shared_non_iso_failures": 0,
        "train_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "ep0_food_0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
                "ep1_food_180": {"status": "eligible", "com_displacement": 5.0e-12},
            },
        },
    }
    assert ndf._pilot_seed0_adult_iso_ok(bat_viol) is False

    bat_none = {
        "shared_non_iso_failures": 0,
        "train_adult_iso": {
            "status": "ineligible",
            "max_com_displacement": None,
            "episodes": {
                "ep0_food_0": {"status": "ineligible", "reason": "bond_limit", "com_displacement": None},
            },
        },
    }
    assert ndf._pilot_seed0_adult_iso_ok(bat_none) is False

    bat_shared = {
        "shared_non_iso_failures": 1,
        "train_adult_iso": bat_ok["train_adult_iso"],
    }
    assert ndf._pilot_seed0_adult_iso_ok(bat_shared) is False
