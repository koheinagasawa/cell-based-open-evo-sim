"""Deterministic tests for Slice 7 isolated-arena FieldChannel + bond-signaling taxis evolution."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import time

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_taxis_evolution as nt
from experiments.body_observation.neat_locomotion import (
    LocomotionCandidate,
    select_locomotion_parent_pool,
)
from experiments.cppn_diagnostic import runner as cppn_runner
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
    """25->12 CPPN that grows a 5-cell chain and swims strictly in -x without using field inputs."""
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


def _continuously_budding_25_cppn() -> CPPNGenome:
    """25->12 CPPN whose bud_gate is always 1.0 in +x so growth_window_closed fires after t=35."""
    nodes = tuple(
        NodeGene(nid, "identity", 1.0 if nid in (29, 30) else 0.0)
        for nid in range(25, 37)
    )
    return CPPNGenome(25, 12, nodes, (), tuple(range(25, 37)))


def test_25_input_initialization_activations_and_three_condition_gen0_identity(tmp_path):
    scaffold = nt._seed_uniform_scaffold(0)
    assert len(scaffold) == 84
    assert nt._OUTPUT_IDS == tuple(range(25, 37))

    tracker = InnovationTracker(25, 12, nt._OUTPUT_IDS, initial_node_ids=nt._OUTPUT_IDS)
    genome = nt._initial_uniform_genome(cppn_runner._rng([0, 0, 0, 0]), scaffold, tracker)
    assert genome.input_size == 25
    assert genome.output_size == 12
    assert genome.output_ids == tuple(range(25, 37))
    assert len(genome.connections) == 84

    nodes_by_id = {n.id: n for n in genome.nodes}
    for out_id in range(25, 29):
        assert nodes_by_id[out_id].activation == "tanh"
    for out_id in range(29, 37):
        assert nodes_by_id[out_id].activation == "identity"

    # Verify relative activation rule holds for an alternate input_size (e.g., 21).
    alt_out = tuple(range(21, 33))
    alt_scaf = nt._seed_uniform_scaffold(
        0, input_size=21, output_ids=alt_out, initial_edge_count=72, min_edges_per_output=6
    )
    alt_tracker = InnovationTracker(21, 12, alt_out, initial_node_ids=alt_out)
    alt_g = nt._initial_uniform_genome(
        cppn_runner._rng([0, 0, 0, 0]),
        alt_scaf,
        alt_tracker,
        input_size=21,
        output_ids=alt_out,
    )
    alt_nodes = {n.id: n for n in alt_g.nodes}
    for oid in range(21, 25):
        assert alt_nodes[oid].activation == "tanh"
    for oid in range(25, 33):
        assert alt_nodes[oid].activation == "identity"

    # Gen-0 populations across all 3 conditions are bit-identical for the same seed.
    gen0_by_cond = {}
    for cond in nt.CONDITIONS:
        cfg = nt.TaxisArenaConfig(
            seed=0,
            condition=cond,
            population_size=4,
            generations=0,
            selected_parents=2,
            growth_until_interval=5,
            settle_until_interval=8,
            episode_steps=10,
            max_cells=6,
            trial_timeout_seconds=120.0,
        )
        out_dir = tmp_path / cond
        nt.run_taxis_trial(cfg, out_dir)
        rows = _read_jsonl(out_dir / "candidates.jsonl")
        gen0_by_cond[cond] = [
            (r["genotype"], r["interpreter_genotype"]) for r in rows
        ]
    assert gen0_by_cond["field_plus_signaling"] == gen0_by_cond["field_only"]
    assert gen0_by_cond["field_plus_signaling"] == gen0_by_cond["blind_control"]


def test_concavity_and_symmetry_under_zero_field_inputs():
    cfg = nt.TaxisArenaConfig(
        condition="blind_control",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=120,
        max_cells=16,
    )
    cppn = _moving_blind_25_cppn()
    tracker = InnovationTracker(
        25, 12, nt._OUTPUT_IDS, initial_node_ids=[n.id for n in cppn.nodes]
    )
    neat_g = NEATGenome.from_cppn(cppn, tracker)
    slots = InterpreterGenome.default()

    ev = nt.evaluate_taxis_candidate(neat_g, slots, cfg)
    assert ev["status"] == "eligible"
    # Genome actively moves |delta| > 0.1 cell diameters...
    assert float(ev["mean_episode_displacement"]) > 0.1  # type: ignore[arg-type]
    # ...yet strict convexity of equilateral beacon distance forces taxis_score <= 0 <= 1e-12!
    assert float(ev["taxis_score"]) <= 1e-12  # type: ignore[arg-type]
    assert float(ev["taxis_score"]) < 0.0  # type: ignore[arg-type]

    # Verify all 3 episode trajectories are bit-identical under zero_field_inputs=True.
    phys = nt.build_taxis_physics_config(cfg)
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
    arm = nt._run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        nt.TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 60.0,
        zero_field_inputs=True,
        record_com_trace=True,
    )
    assert arm["status"] == "eligible"
    assert arm["trajectories_bit_identical"] is True
    assert float(arm["mean_progress"]) <= 1e-12  # type: ignore[arg-type]


def test_growth_window_closed_enforces_frozen_adult_cells():
    cfg = nt.TaxisArenaConfig(
        condition="field_plus_signaling",
        growth_until_interval=35,
        settle_until_interval=55,
        episode_steps=120,
        max_cells=16,
    )
    phys = nt.build_taxis_physics_config(cfg)
    cppn = _continuously_budding_25_cppn()
    slots = InterpreterGenome.default()
    world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slots,
        seed=0,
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
    ids_at_35 = None
    for step_idx in range(cfg.settle_until_interval):
        world.step()
        if step_idx + 1 == cfg.growth_until_interval:
            ids_at_35 = [c.id for c in sorted(world.cells, key=lambda c: c.birth_order)]
    assert ids_at_35 is not None
    ids_at_55 = [c.id for c in sorted(world.cells, key=lambda c: c.birth_order)]
    assert ids_at_55 == ids_at_35
    gw_rejs = [
        ev
        for ev in world.events
        if ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "growth_window_closed"
    ]
    assert len(gw_rejs) > 0

    # Clone at t=55 and step 120 more intervals (to t=175): cell_ids remain identical!
    snap55 = world.snapshot()
    com55 = np.mean([c.position for c in world.cells], axis=0)
    adult = nt._clone_taxis_adult_at_rest(
        cppn,
        snap55,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=com55 + np.array([8.0, 0.0]),
    )
    for _ in range(cfg.episode_steps):
        adult.step()
    ids_at_175 = [c.id for c in sorted(adult.cells, key=lambda c: c.birth_order)]
    assert ids_at_175 == ids_at_35
    adult_gw_rejs = [
        ev
        for ev in adult.events
        if ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "growth_window_closed"
    ]
    assert len(adult_gw_rejs) > 0


def test_clone_taxis_adult_at_rest_bit_parity_order_invariance_and_flag_forwarding():
    cfg = nt.TaxisArenaConfig(
        condition="field_plus_signaling",
        growth_until_interval=15,
        settle_until_interval=25,
        episode_steps=30,
        max_cells=10,
    )
    phys = nt.build_taxis_physics_config(cfg)
    cppn = nt._part_a_steering_cppn()
    slots = InterpreterGenome.default()

    # Run independent reference world for 25 steps, manually zero velocities, set beacon, run 30 steps.
    ref = nt._TaxisArenaWorld(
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
        zero_field_inputs=False,
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=False,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        ref.step()
    snap25 = ref.snapshot()
    com25 = np.mean([c.position for c in ref.cells], axis=0)
    b120 = nt._beacon_position(com25, 120.0, cfg.beacon_distance)

    for c in ref.cells:
        c.velocity = np.zeros(2, dtype=float)
    ref.set_field_source(b120)
    for _ in range(cfg.episode_steps):
        ref.step()

    cloned = nt._clone_taxis_adult_at_rest(
        cppn,
        snap25,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=b120,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        zero_field_inputs=False,
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=False,
    )
    for _ in range(cfg.episode_steps):
        cloned.step()

    assert cloned.snapshot() == ref.snapshot()

    # Episode-order invariance: running (0, 120, 240) vs (240, 0, 120) gives bit-identical arm outputs.
    arm_a = nt._run_multi_angle_arm(
        cppn,
        snap25,
        com25,
        (0.0, 120.0, 240.0),
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 30.0,
    )
    arm_b = nt._run_multi_angle_arm(
        cppn,
        snap25,
        com25,
        (240.0, 0.0, 120.0),
        cfg,
        slot_genome=slots,
        physics_config=phys,
        mono_deadline=time.monotonic() + 30.0,
    )
    assert arm_a == arm_b

    # All 6 field/signaling condition flags are explicitly forwarded onto cloned worlds.
    flagged = nt._clone_taxis_adult_at_rest(
        cppn,
        snap25,
        cfg,
        slot_genome=slots,
        physics_config=phys,
        beacon_pos=b120,
        field_sensing=True,
        field_sigma=6.5,
        zero_field_inputs=True,
        invert_field_gradient=True,
        bond_signaling=True,
        zero_bond_signals=True,
    )
    fsnap = flagged.snapshot()
    assert fsnap["field_sensing"] is True
    assert fsnap["field_sigma"] == 6.5
    assert fsnap["zero_field_inputs"] is True
    assert fsnap["invert_field_gradient"] is True
    assert fsnap["bond_signaling"] is True
    assert fsnap["zero_bond_signals"] is True
    assert np.allclose(fsnap["field_source"], b120)


def test_selection_direction_approaching_beats_fleeing():
    tracker = InnovationTracker(25, 12, nt._OUTPUT_IDS, initial_node_ids=nt._OUTPUT_IDS)
    scaffold = nt._seed_uniform_scaffold(0)
    g_approach = nt._initial_uniform_genome(
        cppn_runner._rng([0, 0, 0, 0]), scaffold, tracker
    )
    g_flee = nt._initial_uniform_genome(
        cppn_runner._rng([0, 0, 1, 0]), scaffold, tracker
    )
    # Fleeing candidate has larger raw |displacement|=2.0 but negative taxis_score=-2.0;
    # approaching candidate has smaller raw displacement=0.5 but positive taxis_score=+0.5.
    c_flee = LocomotionCandidate("g0:i0", 0, g_flee, "eligible", None, -2.0, 0)
    c_approach = LocomotionCandidate("g0:i1", 1, g_approach, "eligible", None, +0.5, 0)

    selected = select_locomotion_parent_pool([c_flee, c_approach], 1, speciated=True)
    assert [c.candidate_id for c in selected] == ["g0:i1"]


def test_part_a_six_checks_and_artifacts(tmp_path):
    part_a_dir = tmp_path / "part_a"
    part_a = nt.run_part_a_diagnostics(part_a_dir)

    assert part_a["all_passed"] is True
    assert part_a["check_1_train_3dir"]["passed"] is True
    assert float(part_a["check_1_train_3dir"]["mean_progress"]) >= 0.30
    assert float(part_a["check_1_train_3dir"]["min_progress"]) >= 0.15
    assert part_a["check_2_gradient_inverted"]["passed"] is True
    assert float(part_a["check_2_gradient_inverted"]["mean_progress"]) <= -0.10
    assert part_a["check_3_zero_field"]["passed"] is True
    assert float(part_a["check_3_zero_field"]["mean_progress"]) <= 1e-12
    assert part_a["check_3_zero_field"]["trajectories_bit_identical"] is True
    assert part_a["check_4_adult_iso"]["passed"] is True
    assert float(part_a["check_4_adult_iso"]["max_com_displacement"]) <= 1e-12
    assert part_a["check_5_signaling_ablated_adult"]["passed"] is True
    assert float(part_a["check_5_signaling_ablated_adult"]["ratio_to_baseline"]) <= 0.80
    assert part_a["check_6_mid_flight_switch"]["passed"] is True
    assert float(part_a["check_6_mid_flight_switch"]["switch_approach"]) >= 0.25
    assert float(part_a["check_6_mid_flight_switch"]["extra_approach"]) >= 0.25
    assert part_a["check_6_mid_flight_switch"]["inputs_changed_at_switch"] is True

    img = mpimg.imread(part_a_dir / "part_a_taxis_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    kf = mpimg.imread(part_a_dir / "part_a_steering_keyframe.png")
    assert kf.ndim == 3 and kf.shape[0] > 50 and kf.shape[1] > 50
    with Image.open(part_a_dir / "part_a_steering.gif") as gif:
        assert getattr(gif, "n_frames", 1) >= 10


def test_tiny_suite_workers_parity_repeat_replay_and_overwrite_guard(tmp_path):
    tiny_cfg = nt.TaxisArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        growth_until_interval=6,
        settle_until_interval=10,
        episode_steps=12,
        max_cells=6,
        trial_timeout_seconds=180.0,
    )
    run_w1 = tmp_path / "suite_w1"
    run_w2 = tmp_path / "suite_w2"
    nt.execute_taxis_suite(
        run_w1,
        seeds=(0,),
        conditions=nt.CONDITIONS,
        replicates=nt.PILOT_REPLICATES,
        template=tiny_cfg,
        max_workers=1,
    )
    nt.execute_taxis_suite(
        run_w2,
        seeds=(0,),
        conditions=nt.CONDITIONS,
        replicates=nt.PILOT_REPLICATES,
        template=tiny_cfg,
        max_workers=2,
    )

    # FileExistsError overwrite guard on existing run_root
    with pytest.raises(FileExistsError):
        nt.execute_taxis_suite(
            run_w1,
            seeds=(0,),
            conditions=nt.CONDITIONS,
            replicates=nt.PILOT_REPLICATES,
            template=tiny_cfg,
            max_workers=1,
        )

    # Bit-exact parity between workers=1 and workers=2 and across first/repeat
    for rep in nt.PILOT_REPLICATES:
        for cond in nt.CONDITIONS:
            p1 = run_w1 / rep / cond / "seed_0"
            p2 = run_w2 / rep / cond / "seed_0"
            assert _read_jsonl(p1 / "candidates.jsonl") == _read_jsonl(
                p2 / "candidates.jsonl"
            )
            assert _read_json(p1 / "champion_battery.json") == _read_json(
                p2 / "champion_battery.json"
            )

    summary = nt.compare_taxis_suite(
        run_w2, tmp_path / "analysis", verify_replays=True
    )
    assert summary["status"] == "completed"
    assert summary["trials"] == 6
    assert summary["repeat_matches"] is True
    assert summary["initial_populations_match"] is True
    assert summary["champion_replay_matches"] is True
    assert summary["champion_replays_verified"] == 3

    # Also verify single-replicate (production shape) comparison & replay path!
    prod_shape = tmp_path / "suite_prod_shape"
    nt.execute_taxis_suite(
        prod_shape,
        seeds=(0,),
        conditions=nt.CONDITIONS,
        replicates=nt.PRODUCTION_REPLICATES,
        template=tiny_cfg,
        max_workers=2,
    )
    prod_summary = nt.compare_taxis_suite(
        prod_shape, tmp_path / "analysis_prod", verify_replays=True
    )
    assert prod_summary["trials"] == 3
    assert prod_summary["repeat_matches"] is None
    assert prod_summary["champion_replay_matches"] is True
    assert (tmp_path / "analysis_prod" / "taxis_evolution_comparison.png").exists()
    assert (tmp_path / "analysis_prod" / "best_taxis_3dir.gif").exists()
    assert (tmp_path / "analysis_prod" / "best_taxis_3dir_keyframe.png").exists()
