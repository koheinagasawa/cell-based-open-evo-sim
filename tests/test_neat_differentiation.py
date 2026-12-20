import json
from dataclasses import replace

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_differentiation as nd
from experiments.body_observation.neat_locomotion import compute_trajectory_metrics
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
)
from simulation.physics.inertial import PhysicsFailure


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _to_neat(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def _stem_skeleton_muscle_genome() -> NEATGenome:
    """Develops exact 3-cell chain [0 (stem), 2 (skeleton at dev_x=1), 1 (muscle at dev_x=2)] with active contraction."""
    # Seed (dev_x=0): logits -> Profile 2 (skeleton) via bias (0, 0, +2).
    # Skeleton at dev_x=1: hidden node 29 = gaussian(2*dev_x - 2) ~ 1 at dev_x=1 -> boosts logit[1] to +5 -> Profile 1 (muscle)!
    # Muscle at dev_x=2 cannot bud (profile_bud_disabled), and seed already has +x occupied, so body stabilizes at [0, 2, 1]!
    nodes = (
        NodeGene(18, "tanh", 0.3),       # state[0]
        NodeGene(19, "tanh", -0.2),      # state[1]
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),   # bud_gate = 1.0 (always requests bud -> tests rejection priority too!)
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "tanh", 0.7),       # non-zero raw contraction on ALL cells
        NodeGene(26, "identity", 0.0),   # logit 0 (stem)
        NodeGene(27, "identity", 0.0),   # logit 1 (muscle) -> +5 at dev_x=1
        NodeGene(28, "identity", 2.0),   # logit 2 (skeleton) -> wins at dev_x=0
        NodeGene(29, "gaussian", -2.0),  # ~1 at dev_x=1
    )
    conns = (
        ConnectionGene(2, 18, 0.8),
        ConnectionGene(3, 18, -0.8),
        ConnectionGene(2, 19, 0.8),
        ConnectionGene(3, 19, 0.8),
        ConnectionGene(0, 29, 2.0),
        ConnectionGene(29, 27, 5.0),
        ConnectionGene(2, 25, 0.4),
    )
    return _to_neat(CPPNGenome(18, 11, nodes, conns, tuple(range(18, 29))))


def test_window_boundaries_rejection_order_and_186_point_detour():
    genome = _stem_skeleton_muscle_genome()
    cfg = nd.DifferentiationArenaConfig(
        control_steps=70,
        growth_until_interval=35,
        measure_start_interval=65,
        max_cells=6,
    )
    world = nd._DifferentiatedArenaWorld(
        genome.to_cppn(),
        seed=0,
        max_cells=cfg.max_cells,
        physics_config=nd.build_base_physics_config(cfg),
        homogeneous_mode=False,
        growth_until_interval=cfg.growth_until_interval,
        measure_start_interval=cfg.measure_start_interval,
    )
    snaps: dict[int, dict] = {}
    for step_idx in range(67):
        world.step()
        if step_idx in (34, 35, 64, 65):
            snaps[step_idx] = world.last_completed_snapshot

    # Body must be [0 (stem), 2 (skeleton), 1 (muscle)].
    assert [c["profile"] for c in snaps[34]["cells"]] == [0, 2, 1]
    # At step 34 and 65: stem & muscle have non-zero applied contraction, skeleton (index 1) has 0.0!
    for active_step in (34, 65):
        cmds = [c["applied_contraction"] for c in snaps[active_step]["cells"]]
        assert abs(cmds[0]) > 0.1 and cmds[1] == 0.0 and abs(cmds[2]) > 0.1
    # At steps 35..64 (settling): ALL cells have 0.0 applied contraction!
    for settle_step in (35, 64):
        assert all(c["applied_contraction"] == 0.0 for c in snaps[settle_step]["cells"])

    # Rejection priority: before interval 35, muscle cell-000002 logs profile_bud_disabled;
    # at interval >= 35, growth_window_closed takes priority even on muscle cell-000002!
    pre_35_muscle_rej = [
        e
        for e in world.events
        if e["event"] == "birth"
        and e["status"] == "rejected"
        and e["parent_id"] == "cell-000002"
        and e["control_interval"] < 35
    ]
    post_35_muscle_rej = [
        e
        for e in world.events
        if e["event"] == "birth"
        and e["status"] == "rejected"
        and e["parent_id"] == "cell-000002"
        and e["control_interval"] >= 35
    ]
    assert pre_35_muscle_rej and all(e["reason"] == "profile_bud_disabled" for e in pre_35_muscle_rej)
    assert post_35_muscle_rej and all(e["reason"] == "growth_window_closed" for e in post_35_muscle_rej)

    # 185 intervals = 186 COM timestamps; measurement window 65..185 (120 intervals).
    pts = [np.array([-10.0, -10.0]) for _ in range(186)]
    pts[64] = np.array([-50.0, -50.0])
    pts[65] = np.array([1.0, 2.0])
    for k in range(66, 185):
        pts[k] = np.array([1.0, 6.0])
    pts[185] = np.array([4.0, 6.0])
    traj = compute_trajectory_metrics(pts, measure_start=65, control_steps=185)
    assert traj["displacement"] == pytest.approx(5.0, rel=1e-14, abs=1e-14)
    assert traj["com_path_length"] == pytest.approx(7.0, rel=1e-14, abs=1e-14)


def test_mixed_profile_adult_cloning_and_homo_bitwise_ablation_identity():
    genome = _stem_skeleton_muscle_genome()
    cfg = nd.DifferentiationArenaConfig(
        control_steps=85,
        growth_until_interval=35,
        measure_start_interval=65,
        max_cells=6,
    )
    base_phys = nd.build_base_physics_config(cfg)
    dev_world = nd._DifferentiatedArenaWorld(
        genome.to_cppn(),
        seed=0,
        max_cells=cfg.max_cells,
        physics_config=base_phys,
        homogeneous_mode=False,
        growth_until_interval=cfg.growth_until_interval,
        measure_start_interval=cfg.measure_start_interval,
    )
    for _ in range(cfg.measure_start_interval):
        dev_world.step()
    snap_65 = dev_world.snapshot()
    assert [c["profile"] for c in snap_65["cells"]] == [0, 2, 1]
    orig_maps = dev_world.physics_property_maps()

    # Clone into differentiated arm vs homogenized arm:
    cloned_diff = nd._clone_differentiated_adult_at_rest(
        genome.to_cppn(),
        snap_65,
        cfg,
        drive_off=False,
        physics_config=base_phys,
        homogeneous_mode=False,
    )
    assert [c.profile for c in cloned_diff.cells] == [0, 2, 1]
    assert cloned_diff.physics_property_maps() == orig_maps
    assert all(np.array_equal(c.velocity, [0.0, 0.0]) for c in cloned_diff.cells)

    cloned_homo = nd._clone_differentiated_adult_at_rest(
        genome.to_cppn(),
        snap_65,
        cfg,
        drive_off=False,
        physics_config=base_phys,
        homogeneous_mode=True,
    )
    assert [c.profile for c in cloned_homo.cells] == [0, 0, 0]
    assert cloned_homo.physics_property_maps() == (None, None)
    # Former skeleton cell (index 1) must unlock active non-zero contraction when homogenized!
    cloned_homo.step()
    assert abs(cloned_homo.last_completed_snapshot["cells"][1]["applied_contraction"]) > 0.1

    # Full 4-arm ablation on diff vs homo:
    ab_diff = nd.run_differentiated_ablation_assay(genome, cfg)
    assert ab_diff["profiles"] == [0, 2, 1]
    assert ab_diff["adult_isotropic"]["displacement"] < 1e-11

    cfg_homo = replace(cfg, condition="homo_neat_full")
    ab_homo = nd.run_differentiated_ablation_assay(genome, cfg_homo)
    assert ab_homo["adult_homogenized"]["displacement"] == ab_homo["adult_propulsion_on"]["displacement"]


def test_condition_crossover_wiring_gif_selector_and_failure_injection(tmp_path):
    # Verify crossover_prob=1.0 produces 2-parent offspring in diff_neat_full & homo_neat_full,
    # and 1-parent offspring in diff_neat_asexual, with identical Gen-0 genotypes!
    base = nd.DifferentiationArenaConfig(
        population_size=4,
        generations=1,
        selected_parents=2,
        crossover_prob=1.0,
        control_steps=12,
        growth_until_interval=4,
        measure_start_interval=6,
        max_cells=5,
    )
    gen0_sets = []
    for cond, expected_parent_len in (
        ("diff_neat_full", 2),
        ("homo_neat_full", 2),
        ("diff_neat_asexual", 1),
    ):
        t_dir = tmp_path / f"wiring_{cond}"
        nd.run_differentiation_trial(replace(base, condition=cond), t_dir)
        rows = _read_jsonl(t_dir / "candidates.jsonl")
        gen0_sets.append([r["genotype"] for r in rows if r["generation"] == 0])
        gen1_parents = [len(r["parent_ids"]) for r in rows if r["generation"] == 1]
        assert all(plen == expected_parent_len for plen in gen1_parents)
    assert gen0_sets[0] == gen0_sets[1] == gen0_sets[2]

    # GIF selector must prefer differentiated positive-gain swimmer over higher-gain homo or passive diff!
    homo_high = {
        "champion_id": "g5:i0",
        "final_cells": 8,
        "profiles": [0] * 8,
        "adult_propulsion_on": {"status": "eligible", "displacement": 0.25},
        "adult_drive_off": {"status": "eligible", "displacement": 0.01},
    }
    diff_passive = {
        "champion_id": "g5:i1",
        "final_cells": 9,
        "profiles": [0, 2, 1],
        "adult_propulsion_on": {"status": "eligible", "displacement": 0.15},
        "adult_drive_off": {"status": "eligible", "displacement": 0.18},
    }
    diff_active = {
        "champion_id": "g5:i2",
        "final_cells": 7,
        "profiles": [0, 2, 2, 1],
        "adult_propulsion_on": {"status": "eligible", "displacement": 0.12},
        "adult_drive_off": {"status": "eligible", "displacement": 0.02},
    }
    chosen, title, meta = nd._select_gif_representative(
        [
            ("homo_neat_full", 0, homo_high),
            ("diff_neat_full", 1, diff_passive),
            ("diff_neat_asexual", 2, diff_active),
        ]
    )
    assert chosen is diff_active
    assert meta["champion_id"] == "g5:i2"
    assert meta["selection_basis"] == "max_differentiated_active_gain"
    assert "Best differentiated active swimmer" in title

    # Failure classification injection on evaluate_differentiated_candidate:
    g = _stem_skeleton_muscle_genome()
    arr2 = np.zeros((1, 2))

    def fail_factory(exc: Exception):
        class _W:
            cells = []
            def step(self, *, deadline=None):
                raise exc
        return lambda *_a, **_kw: _W()

    ov_res = nd.evaluate_differentiated_candidate(
        g,
        base,
        world_factory=fail_factory(
            PhysicsFailure("overlap_limit", "after", ("c0",), arr2, arr2)
        ),
    )
    assert ov_res["status"] == "ineligible" and ov_res["reason"] == "overlap_limit"
    for hard in ("cell_limit", "nonfinite_calculation", "drag_stability_limit"):
        with pytest.raises(PhysicsFailure, match=hard):
            nd.evaluate_differentiated_candidate(
                g,
                base,
                world_factory=fail_factory(
                    PhysicsFailure(hard, "after", ("c0",), arr2, arr2)
                ),
            )


def test_small_differentiation_suite_replay_and_three_visual_artifacts(tmp_path):
    template = nd.DifferentiationArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        control_steps=16,
        growth_until_interval=5,
        measure_start_interval=8,
        max_cells=6,
        trial_timeout_seconds=90.0,
    )
    suite_dir = tmp_path / "suite"
    analysis_dir = tmp_path / "analysis"
    nd.execute_differentiation_suite(
        suite_dir,
        seeds=(0,),
        conditions=nd.CONDITIONS,
        template=template,
        suite_timeout_seconds=240.0,
    )
    summary = nd.compare_differentiation_suite(
        suite_dir, analysis_dir, compare_timeout_seconds=90.0
    )
    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True

    for png_name in ("comparison.png", "anatomy_gallery.png"):
        img = mpimg.imread(analysis_dir / png_name)
        assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    with Image.open(analysis_dir / "best_gaits.gif") as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) >= 2
