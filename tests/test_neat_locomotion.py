import json
from dataclasses import replace

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_locomotion as nl
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATConnectionGene,
    NEATGenome,
    NodeGene,
    Species,
    SpeciationResult,
)
from simulation.physics.inertial import InertialPhysicsConfig, PhysicsFailure


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def _stationary_crystal_rod_genome() -> NEATGenome:
    """Buds strictly along +x at unit spacing (zero overlap) with contraction == 0.0."""
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),  # bud_gate = 1.0 - mask[1] (buds along +x chain)
        NodeGene(23, "identity", 1.0),  # bud_dx = +1.0
        NodeGene(24, "identity", 0.0),  # bud_dy = 0.0
        NodeGene(25, "identity", 0.0),  # contraction = 0.0 always
    )
    conns = (ConnectionGene(15, 22, -1.0),)
    return _make_neat_from_cppn(CPPNGenome(18, 8, nodes, conns, tuple(range(18, 26))))


def _moving_bud_genome() -> NEATGenome:
    """Buds up to 3 cells along +x while applying positive contraction 0.5."""
    nodes = (
        NodeGene(18, "tanh", 0.3),
        NodeGene(19, "tanh", -0.2),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),
        NodeGene(23, "identity", 1.0),
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "tanh", 0.6),  # non-zero contraction during growth & measurement!
    )
    conns = (
        ConnectionGene(2, 18, 0.8),
        ConnectionGene(3, 18, -0.8),
        ConnectionGene(2, 19, 0.8),
        ConnectionGene(3, 19, 0.8),
        ConnectionGene(15, 22, -1.0),
        ConnectionGene(2, 25, 0.5),
    )
    return _make_neat_from_cppn(CPPNGenome(18, 8, nodes, conns, tuple(range(18, 26))))


def test_settling_window_applies_zero_contraction_only_during_40_to_49():
    genome = _moving_bud_genome()
    cfg = nl.LocomotionArenaConfig(
        control_steps=55,
        growth_until_interval=40,
        measure_start_interval=50,
        max_cells=3,
    )
    world = nl._LocomotionArenaWorld(
        genome.to_cppn(),
        seed=0,
        max_cells=cfg.max_cells,
        physics_config=nl.build_base_physics_config(cfg),
        growth_until_interval=cfg.growth_until_interval,
        measure_start_interval=cfg.measure_start_interval,
    )
    applied_by_step: dict[int, list[float]] = {}
    for step_idx in range(52):
        world.step()
        if step_idx in (39, 40, 49, 50):
            snap = world.last_completed_snapshot
            applied_by_step[step_idx] = [
                c["applied_contraction"] for c in snap["cells"]
            ]

    assert any(abs(v) > 0.1 for v in applied_by_step[39])
    assert all(v == 0.0 for v in applied_by_step[40])
    assert all(v == 0.0 for v in applied_by_step[49])
    assert any(abs(v) > 0.1 for v in applied_by_step[50])

    # Any birth request at interval >= 40 is rejected with growth_window_closed.
    closed_events = [
        ev
        for ev in world.events
        if ev["event"] == "birth"
        and ev["status"] == "rejected"
        and ev.get("reason") == "growth_window_closed"
    ]
    assert closed_events


def test_stationary_crystal_growth_scores_zero_while_detour_trajectory_is_exact():
    rod = _stationary_crystal_rod_genome()
    cfg = nl.LocomotionArenaConfig()
    res = nl.evaluate_locomotion_candidate(rod, cfg)
    assert res["status"] == "eligible"
    assert res["final_cells"] >= 5
    # COM from origin shifted substantially due to +x budding, yet measured displacement is ~0!
    assert res["origin_com_shift"] > 1.5
    assert res["displacement"] < 1e-11

    # Synthetic trajectory check: COM(50)=(1,2) -> detour (1,6) -> COM(140)=(4,6),
    # with distinct coordinates at 49 and 51 to catch off-by-one indexing bugs!
    pts = [np.array([-99.0, -99.0]) for _ in range(141)]
    pts[49] = np.array([-50.0, -50.0])
    pts[50] = np.array([1.0, 2.0])
    pts[51] = np.array([1.0, 6.0])  # +4.0 leg
    for k in range(52, 140):
        pts[k] = np.array([1.0, 6.0])
    pts[140] = np.array([4.0, 6.0])  # +3.0 leg -> path=7.0, net=hypot(3,4)=5.0
    traj = nl.compute_trajectory_metrics(pts, measure_start=50, control_steps=140)
    assert traj["displacement"] == pytest.approx(5.0, rel=1e-14, abs=1e-14)
    assert traj["com_path_length"] == pytest.approx(7.0, rel=1e-14, abs=1e-14)
    assert traj["com_path_length"] > traj["displacement"]


def test_continuous_isotropic_matches_analytical_decay_and_adult_isotropic_is_zero():
    genome = _moving_bud_genome()
    cfg = nl.LocomotionArenaConfig(
        control_steps=140,
        growth_until_interval=40,
        measure_start_interval=50,
        max_cells=3,
    )
    base_phys = nl.build_base_physics_config(cfg)
    iso_phys = replace(base_phys, bond_normal_drag=0.0, quadratic_drag=0.0)

    world = nl._LocomotionArenaWorld(
        genome.to_cppn(),
        seed=0,
        max_cells=cfg.max_cells,
        physics_config=iso_phys,
        growth_until_interval=cfg.growth_until_interval,
        measure_start_interval=cfg.measure_start_interval,
    )
    for _ in range(50):
        world.step()
    com_50 = np.mean([c.position for c in world.cells], axis=0)
    v_com_50 = np.mean([c.velocity for c in world.cells], axis=0)
    for _ in range(90):
        world.step()
    com_140 = np.mean([c.position for c in world.cells], axis=0)
    decay_sum = sum((1.0 - iso_phys.drag * iso_phys.dt) ** k for k in range(1, 901))
    expected_drift = v_com_50 * iso_phys.dt * decay_sum
    np.testing.assert_allclose(com_140 - com_50, expected_drift, rtol=1e-10, atol=1e-13)

    # Zero-initial-velocity adult ablation at t=50 must give < 1e-11 on adult_isotropic!
    ablation = nl.run_adult_ablation_assay(genome, cfg)
    assert ablation["adult_isotropic"]["displacement"] < 1e-11


def test_maximization_parent_pool_eligible_shortage_and_failure_classification():
    g = _stationary_crystal_rod_genome()
    # Maximization check: displacements 9.0, 8.0 (species 0) and 1.0 (species 1), limit=2
    cands = [
        nl.LocomotionCandidate("c0", 0, g, "eligible", None, 9.0, species_id=0),
        nl.LocomotionCandidate("c1", 1, g, "eligible", None, 8.0, species_id=0),
        nl.LocomotionCandidate("c2", 2, g, "eligible", None, 1.0, species_id=1),
    ]
    sp_pool = nl.select_locomotion_parent_pool(cands, 2, speciated=True)
    gl_pool = nl.select_locomotion_parent_pool(cands, 2, speciated=False)
    assert [c.displacement for c in sp_pool] == [9.0, 1.0]
    assert [c.displacement for c in gl_pool] == [9.0, 8.0]

    # Eligible counts 0, 1, 2, 5 when limit=6:
    all_bad = [
        nl.LocomotionCandidate("b0", 0, g, "ineligible", "overlap_limit", None, 0),
        nl.LocomotionCandidate("b1", 1, g, "ineligible", "bond_limit", None, 0),
    ]
    with pytest.raises(nl.LocomotionSelectionFailure, match="all_ineligible"):
        nl.select_locomotion_parent_pool(all_bad, 6, speciated=True)

    for n_elig in (1, 2, 5):
        mixed = [
            nl.LocomotionCandidate(
                f"m{i}",
                i,
                g,
                "eligible" if i < n_elig else "ineligible",
                None if i < n_elig else "overlap_limit",
                float(i + 1) if i < n_elig else None,
                species_id=i % 2,
            )
            for i in range(6)
        ]
        pool = nl.select_locomotion_parent_pool(mixed, 6, speciated=True)
        assert len(pool) == n_elig

    # All-ineligible species representative fallback picks lowest slot without TypeError:
    sp_res = SpeciationResult(
        assignments=(0, 0),
        species=(Species(0, g, (0, 1)),),
        next_species_id=1,
    )
    reps = nl.update_locomotion_representatives(all_bad, sp_res)
    assert reps == ((0, g),)

    # Failure classification injection tests:
    cfg = nl.LocomotionArenaConfig(control_steps=5, growth_until_interval=2, measure_start_interval=3)

    def make_failing_factory(exc_to_raise: Exception):
        class _FakeWorld:
            cells = []

            def step(self, *, deadline=None):
                raise exc_to_raise

        return lambda *_a, **_kw: _FakeWorld()

    arr2 = np.zeros((1, 2))
    res_ov = nl.evaluate_locomotion_candidate(
        g,
        cfg,
        world_factory=make_failing_factory(
            PhysicsFailure("overlap_limit", "after", ("c0",), arr2, arr2)
        ),
    )
    assert res_ov["status"] == "ineligible"
    assert res_ov["reason"] == "overlap_limit"
    assert res_ov["displacement"] is None

    for hard_reason in ("cell_limit", "nonfinite_calculation", "drag_stability_limit"):
        with pytest.raises(PhysicsFailure, match=hard_reason):
            nl.evaluate_locomotion_candidate(
                g,
                cfg,
                world_factory=make_failing_factory(
                    PhysicsFailure(hard_reason, "after", ("c0",), arr2, arr2)
                ),
            )
    with pytest.raises(TimeoutError):
        nl.evaluate_locomotion_candidate(
            g, cfg, world_factory=make_failing_factory(TimeoutError("deadline"))
        )


def test_small_suite_order_independence_replay_equality_and_png_gif_reload(tmp_path):
    template = nl.LocomotionArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        control_steps=20,
        growth_until_interval=6,
        measure_start_interval=10,
        max_cells=6,
        trial_timeout_seconds=60.0,
    )
    suite_fwd = tmp_path / "suite_fwd"
    analysis_fwd = tmp_path / "analysis_fwd"
    nl.execute_locomotion_suite(
        suite_fwd,
        seeds=(0,),
        conditions=nl.CONDITIONS,
        template=template,
        suite_timeout_seconds=180.0,
    )
    summary = nl.compare_locomotion_suite(
        suite_fwd, analysis_fwd, compare_timeout_seconds=60.0
    )
    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True
    assert "matplotlib_version" in summary
    assert "pillow_version" in summary

    # Verify PNG and GIF exist and reload cleanly.
    png_img = mpimg.imread(analysis_fwd / "comparison.png")
    assert png_img.ndim == 3 and png_img.shape[0] > 50 and png_img.shape[1] > 50
    with Image.open(analysis_fwd / "best_gaits.gif") as gif_img:
        assert gif_img.format == "GIF"
        assert getattr(gif_img, "n_frames", 1) >= 2

    # Standalone trial AND reversed-condition-order suite must match byte-for-byte on semantic files!
    standalone = tmp_path / "standalone_global_s0"
    nl.run_locomotion_trial(
        replace(template, seed=0, condition="neat_global"), standalone
    )
    suite_rev = tmp_path / "suite_rev"
    nl.execute_locomotion_suite(
        suite_rev,
        seeds=(0,),
        conditions=tuple(reversed(nl.CONDITIONS)),
        template=template,
        suite_timeout_seconds=180.0,
    )
    fwd_trial = suite_fwd / "first" / "neat_global" / "seed_0"
    rev_trial = suite_rev / "first" / "neat_global" / "seed_0"
    assert (
        _read_jsonl(standalone / "candidates.jsonl")
        == _read_jsonl(fwd_trial / "candidates.jsonl")
        == _read_jsonl(rev_trial / "candidates.jsonl")
    )
    assert (
        _read_json(standalone / "champion_ablation.json")
        == _read_json(fwd_trial / "champion_ablation.json")
        == _read_json(rev_trial / "champion_ablation.json")
    )

    # Tampering with repeat's champion_ablation.json must cause compare_locomotion_suite to fail!
    rep_ablation = suite_fwd / "repeat" / "neat_full" / "seed_0" / "champion_ablation.json"
    orig = rep_ablation.read_text(encoding="utf-8")
    tampered = _read_json(rep_ablation)
    tampered["adult_propulsion_on"]["displacement"] += 1.0
    rep_ablation.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="ablation"):
        nl.compare_locomotion_suite(suite_fwd, tmp_path / "tamper_check")
    rep_ablation.write_text(orig, encoding="utf-8")


def test_gif_representative_prefers_active_swimmer_over_passive_uncoiler():
    # Reviewer Finding 1 regression: passive uncoiler has higher raw prop_on (0.084)
    # but drive_off (0.090) > prop_on; active swimmer (0.079 vs 0.017) must win!
    passive_ab = {
        "champion_id": "g10:i7",
        "final_cells": 10,
        "adult_propulsion_on": {"status": "eligible", "displacement": 0.0840},
        "adult_drive_off": {"status": "eligible", "displacement": 0.0896},
        "adult_isotropic": {"status": "eligible", "displacement": 0.0},
    }
    active_ab = {
        "champion_id": "g9:i12",
        "final_cells": 9,
        "adult_propulsion_on": {"status": "eligible", "displacement": 0.0793},
        "adult_drive_off": {"status": "eligible", "displacement": 0.0173},
        "adult_isotropic": {"status": "eligible", "displacement": 0.0},
    }
    chosen_ab, title, meta = nl._select_gif_representative(
        [("neat_full", 1, passive_ab), ("neat_full", 0, active_ab)]
    )
    assert chosen_ab is active_ab
    assert meta["champion_id"] == "g9:i12"
    assert meta["selection_basis"] == "max_positive_active_gain"
    assert "Best active swimmer" in title

    # Fallback when no candidate has positive active gain must NOT claim "swimmer":
    fb_ab, fb_title, fb_meta = nl._select_gif_representative(
        [("neat_full", 1, passive_ab)]
    )
    assert fb_ab is passive_ab
    assert fb_meta["selection_basis"] == "passive_or_zero_gain_fallback"
    assert "swimmer" not in fb_title.lower()


def test_ablation_handles_ineligible_arm_and_trial_preserves_generation_artifacts_on_ablation_error(
    tmp_path, monkeypatch
):
    # Reviewer Finding 2 regression:
    # (a) If an adult counterfactual arm hits overlap_limit, record status="ineligible" without crashing.
    rod = _stationary_crystal_rod_genome()
    cfg = nl.LocomotionArenaConfig(
        population_size=2,
        generations=1,
        selected_parents=2,
        control_steps=12,
        growth_until_interval=4,
        measure_start_interval=6,
        max_cells=5,
    )
    orig_clone = nl._clone_adult_world_at_rest
    arr2 = np.zeros((1, 2))

    def clone_with_drive_off_overlap(cppn, snap, c, *, drive_off, physics_config):
        w = orig_clone(
            cppn, snap, c, drive_off=drive_off, physics_config=physics_config
        )
        if drive_off:
            def fail_step(*, deadline=None, external_forces=None):
                raise PhysicsFailure("overlap_limit", "after", ("cell-000000",), arr2, arr2)
            w.step = fail_step  # type: ignore[method-assign]
        return w

    monkeypatch.setattr(nl, "_clone_adult_world_at_rest", clone_with_drive_off_overlap)
    ab_res = nl.run_adult_ablation_assay(rod, cfg)
    assert ab_res["adult_drive_off"]["status"] == "ineligible"
    assert ab_res["adult_drive_off"]["reason"] == "overlap_limit"
    assert ab_res["adult_drive_off"]["displacement"] is None
    assert ab_res["adult_propulsion_on"]["status"] == "eligible"

    # (b) If run_adult_ablation_assay raises a hard PhysicsFailure("cell_limit"),
    # completed generation artifacts (metrics.csv, tracker.json) must still exist,
    # and status.json failure.kind must be "physics_failure" (not "numerical_failure").
    def raise_cell_limit(*_a, **_kw):
        raise PhysicsFailure("cell_limit", "before", ("cell-000000",), arr2, arr2)

    monkeypatch.setattr(nl, "run_adult_ablation_assay", raise_cell_limit)
    fail_dir = tmp_path / "ablation_hard_fail"
    with pytest.raises(PhysicsFailure, match="cell_limit"):
        nl.run_locomotion_trial(cfg, fail_dir)
    assert (fail_dir / "metrics.csv").is_file()
    assert (fail_dir / "tracker.json").is_file()
    st = _read_json(fail_dir / "status.json")
    assert st["status"] == "failed"
    assert st["failure"]["kind"] == "physics_failure"

