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


def _constant_contraction_3tissue_genome() -> NEATGenome:
    """Develops [0 (stem), 2 (skeleton), 1 (muscle)] with strictly constant nonzero contraction."""
    nodes = (
        NodeGene(18, "identity", 0.0),
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),   # bud_gate = 1.0
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.75),  # constant +0.75 raw contraction (no state input!)
        NodeGene(26, "identity", 0.0),
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 2.0),   # skeleton at dev_x=0
        NodeGene(29, "gaussian", -2.0),  # ~1 at dev_x=1 -> muscle
    )
    conns = (
        ConnectionGene(0, 29, 2.0),
        ConnectionGene(29, 27, 5.0),
    )
    return _to_neat(CPPNGenome(18, 11, nodes, conns, tuple(range(18, 29))))


def test_legacy_bitwise_init_and_prime_uniform_66_scaffold():
    import hashlib
    from collections import Counter
    from experiments.cppn_diagnostic import runner as cppn_runner

    # 1. Exact Step 2-A legacy scaffold + founder genome serialization lock:
    scaf0 = nd._seed_sparse_scaffold(0)
    tr = InnovationTracker(18, 11, nd._OUTPUT_IDS, initial_node_ids=nd._OUTPUT_IDS)
    g0 = nd._initial_sparse_genome(cppn_runner._rng([0, 0, 0, 0]), scaf0, tr)
    payload = json.dumps({"scaffold": scaf0, "g0": g0.to_dict()}, sort_keys=True)
    assert (
        hashlib.sha256(payload.encode("utf-8")).hexdigest()
        == "61bc94cdab66bd10e7032463641808ff7d9262c0e4969d3d9325052e4e738a7a"
    )

    # 2. Step 2-A' uniform 66-edge template & degree symmetry:
    prime = nd.step2a_prime_template()
    assert (
        prime.generations == 15
        and prime.control_steps == 215
        and prime.growth_until_interval == 35
        and prime.measure_start_interval == 95
        and prime.clamp_settling_contraction is False
        and prime.initial_edge_count == 66
        and prime.min_edges_per_output == 6
        and prime.weight_init_scale == 1.5
        and prime.bias_init_scale == 0.5
        and prime.structural.max_connections == 96
        and prime.structural.add_weight_range == 1.5
    )
    for seed in (0, 1, 2):
        p_scaf = nd._seed_sparse_scaffold(
            seed,
            initial_edge_count=prime.initial_edge_count,
            min_edges_per_output=prime.min_edges_per_output,
        )
        assert len(p_scaf) == 66 and len(set(p_scaf)) == 66
        assert Counter(dst for _, dst in p_scaf) == {out_id: 6 for out_id in nd._OUTPUT_IDS}
        p_tr = InnovationTracker(18, 11, nd._OUTPUT_IDS, initial_node_ids=nd._OUTPUT_IDS)
        pg = nd._initial_sparse_genome(
            cppn_runner._rng([seed, 0, 0, 0]),
            p_scaf,
            p_tr,
            weight_init_scale=prime.weight_init_scale,
            bias_init_scale=prime.bias_init_scale,
        )
        assert all(-0.5 <= n.bias <= 0.5 for n in pg.nodes)
        assert all(-1.5 <= c.weight <= 1.5 for c in pg.connections)

    # 3. Validation guards:
    with pytest.raises(ValueError, match="clamp_settling_contraction"):
        nd.DifferentiationArenaConfig(clamp_settling_contraction=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_edge_count"):
        nd.DifferentiationArenaConfig(min_edges_per_output=6, initial_edge_count=33)
    g_const = _constant_contraction_3tissue_genome()
    with pytest.raises(ValueError, match="frozen_commands"):
        nd._DifferentiatedArenaWorld(
            g_const.to_cppn(),
            drive_off=True,
            frozen_commands={"cell-000000": 0.5},
        )
    bad_frozen = nd._DifferentiatedArenaWorld(
        g_const.to_cppn(),
        drive_off=False,
        frozen_commands={},
    )
    with pytest.raises(KeyError):
        bad_frozen.step()


def test_unclamped_equilibration_frozen_drive_and_full_resolution_waveforms():
    genome = _constant_contraction_3tissue_genome()
    cfg_unclamped = nd.DifferentiationArenaConfig(
        control_steps=75,
        growth_until_interval=15,
        measure_start_interval=55,
        clamp_settling_contraction=False,
        max_cells=6,
    )
    cfg_clamped = replace(cfg_unclamped, clamp_settling_contraction=True)

    # 1. Equilibration checkpoints: unclamped stays +0.75 on stem/muscle; clamped zeroes 15..54.
    w_un = nd._DifferentiatedArenaWorld(
        genome.to_cppn(),
        max_cells=cfg_unclamped.max_cells,
        physics_config=nd.build_base_physics_config(cfg_unclamped),
        growth_until_interval=cfg_unclamped.growth_until_interval,
        measure_start_interval=cfg_unclamped.measure_start_interval,
        clamp_settling_contraction=False,
    )
    w_cl = nd._DifferentiatedArenaWorld(
        genome.to_cppn(),
        max_cells=cfg_clamped.max_cells,
        physics_config=nd.build_base_physics_config(cfg_clamped),
        growth_until_interval=cfg_clamped.growth_until_interval,
        measure_start_interval=cfg_clamped.measure_start_interval,
        clamp_settling_contraction=True,
    )
    for step_idx in range(56):
        w_un.step()
        w_cl.step()
        if step_idx in (16, 36, 54):
            un_cmds = [c["applied_contraction"] for c in w_un.last_completed_snapshot["cells"]]
            cl_cmds = [c["applied_contraction"] for c in w_cl.last_completed_snapshot["cells"]]
            assert un_cmds == pytest.approx([0.75, 0.0, 0.75])
            assert cl_cmds == [0.0, 0.0, 0.0]
        if step_idx == 55:
            un_cmds = [c["applied_contraction"] for c in w_un.last_completed_snapshot["cells"]]
            assert un_cmds == pytest.approx([0.75, 0.0, 0.75])

    # 2. Constant controller under unclamped ablation (frame_stride=1):
    # adult_propulsion_on and adult_frozen_drive must match at EVERY interval!
    ab_stride1 = nd.run_differentiated_ablation_assay(
        genome, cfg_unclamped, frame_stride=1
    )
    assert ab_stride1["baseline_arm"] == "adult_frozen_drive"
    on_arm = ab_stride1["adult_propulsion_on"]
    fr_arm = ab_stride1["adult_frozen_drive"]
    off_arm = ab_stride1["adult_drive_off"]
    assert on_arm["displacement"] == fr_arm["displacement"]
    assert on_arm["frames"] == fr_arm["frames"]
    assert on_arm["command_series"] == fr_arm["command_series"]
    assert all(row == [0.0, 0.0, 0.0] for row in off_arm["command_series"])
    assert off_arm["displacement"] > on_arm["displacement"] + 1e-3
    # Homogenized offset=0 stores pre-branch applied_contraction (0.0 on skeleton), then unlocks at offset=1!
    homo_cmds = ab_stride1["adult_homogenized"]["command_series"]
    assert homo_cmds[0] == pytest.approx([0.75, 0.0, 0.75])
    assert homo_cmds[1] == pytest.approx([0.75, 0.75, 0.75])

    # 3. Default frame_stride=3 keeps full 1-interval command_series length (measure_len + 1 = 21),
    # and homo_neat_full matches ON == homogenized across displacement, frames, and command_series!
    ab_stride3 = nd.run_differentiated_ablation_assay(genome, cfg_unclamped)
    assert len(ab_stride3["adult_propulsion_on"]["frames"]) < 21
    assert len(ab_stride3["adult_propulsion_on"]["command_series"]) == 21

    ab_homo = nd.run_differentiated_ablation_assay(
        genome, replace(cfg_unclamped, condition="homo_neat_full"), frame_stride=1
    )
    assert ab_homo["adult_homogenized"] == ab_homo["adult_propulsion_on"]


def test_waveform_metrics_passivity_and_step2a_prime_cli_preset(tmp_path, monkeypatch):
    import inspect

    # 1. Exact deadband, short-history, and per-cell oscillation checks:
    flips, ptp = nd._command_waveform_metrics([[0.5], [0.0], [-1e-7], [-0.5], [0.5]])
    assert flips == 2 and ptp == pytest.approx(1.0)
    assert nd._command_waveform_metrics([]) == (0, 0.0)
    assert nd._command_waveform_metrics([[0.4, -0.2]]) == (0, 0.0)
    # Cross-cell non-cyclic false positive (1 flip on cell 0, 1 flip on cell 1) must be False:
    assert (
        nd._has_oscillating_cell([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5]]) is False
    )
    assert (
        nd._has_oscillating_cell([[0.5, 0.0], [-0.5, 0.0], [0.5, 0.0]]) is True
    )

    # 2. Selection passivity check: waveform metrics never affect selection or champion!
    small_prime = replace(
        nd.step2a_prime_template(),
        population_size=4,
        generations=2,
        selected_parents=2,
        control_steps=16,
        growth_until_interval=5,
        measure_start_interval=8,
        max_cells=6,
        trial_timeout_seconds=90.0,
    )
    dir_a = tmp_path / "passivity_a"
    dir_b = tmp_path / "passivity_b"
    monkeypatch.setattr(nd, "_command_waveform_metrics", lambda _h: (999, 99.0))
    nd.run_differentiation_trial(small_prime, dir_a)
    monkeypatch.setattr(nd, "_command_waveform_metrics", lambda _h: (0, 0.0))
    nd.run_differentiation_trial(small_prime, dir_b)
    assert _read_json(dir_a / "parent_pools.json") == _read_json(dir_b / "parent_pools.json")
    assert _read_json(dir_a / "champion_ablation.json")["champion_id"] == _read_json(
        dir_b / "champion_ablation.json"
    )["champion_id"]
    rows_a = _read_jsonl(dir_a / "candidates.jsonl")
    rows_b = _read_jsonl(dir_b / "candidates.jsonl")
    assert [r["genotype"] for r in rows_a] == [r["genotype"] for r in rows_b]
    monkeypatch.undo()

    # 3. Suite timeout defaults, custom vs --preset=step2a_prime checks, --execute propagation, and GIF resilience:
    sig = inspect.signature(nd.execute_differentiation_suite)
    assert sig.parameters["suite_timeout_seconds"].default == 14400.0

    custom_suite = tmp_path / "custom_suite"
    custom_analysis = tmp_path / "custom_analysis"
    nd.execute_differentiation_suite(
        custom_suite,
        seeds=(0,),
        conditions=nd.CONDITIONS,
        template=small_prime,
    )
    # Explicit --preset=step2a_prime against a custom suite must raise ValueError!
    with pytest.raises(ValueError, match="preset mismatch"):
        nd.main(
            [
                "--preset=step2a_prime",
                "--run-root",
                str(custom_suite),
                "--out-dir",
                str(tmp_path / "rejected_custom"),
            ]
        )
    # Comparing without --preset accepts custom suite cleanly:
    nd.main(["--run-root", str(custom_suite), "--out-dir", str(custom_analysis)])
    custom_summary = _read_json(custom_analysis / "summary.json")
    assert custom_summary["preset"] == "custom"
    assert custom_summary["ablation_rollouts"] == 6 * 6
    assert custom_summary["gif_representative"]["baseline_arm"] == "adult_frozen_drive"

    # Full CLI --preset step2a_prime --execute path (with lightweight template + single seed):
    monkeypatch.setattr(nd, "step2a_prime_template", lambda: small_prime)
    monkeypatch.setattr(nd, "SEEDS", (0,))
    exec_suite = tmp_path / "exec_prime_suite"
    exec_analysis = tmp_path / "exec_prime_analysis"
    nd.main(
        [
            "--preset",
            "step2a_prime",
            "--execute",
            "--run-root",
            str(exec_suite),
            "--out-dir",
            str(exec_analysis),
        ]
    )
    exec_summary = _read_json(exec_analysis / "summary.json")
    assert exec_summary["preset"] == "step2a_prime"
    assert exec_summary["repeat_matches"] is True
    monkeypatch.undo()

    # Early-ineligible adult_propulsion_on (1 frame) must still render GIF cleanly alongside longer arms:
    sample_ab = _read_json(
        custom_suite / "first" / "diff_neat_full" / "seed_0" / "champion_ablation.json"
    )
    sample_ab["adult_propulsion_on"]["frames"] = sample_ab["adult_propulsion_on"]["frames"][:1]
    sample_ab["adult_propulsion_on"]["command_series"] = sample_ab["adult_propulsion_on"]["command_series"][:1]
    early_gif = tmp_path / "early_inelig.gif"
    nd._save_best_gaits_gif(early_gif, sample_ab, label_prefix="Early inelig test")
    with Image.open(early_gif) as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) >= 2

