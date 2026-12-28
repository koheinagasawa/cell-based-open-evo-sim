"""Deterministic tests for Slice 6 isolated-arena adhesion evolution suite."""

from __future__ import annotations

from dataclasses import replace
import json
import math

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_adhesion_evolution as na
from experiments.body_observation import neat_interpreter_evolution as ni
from simulation.bending_organism import AdhesionConfig
from simulation.cppn import CPPNGenome, NodeGene
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import AngularHinge, PhysicalBond


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _neutral_cppn12() -> CPPNGenome:
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in range(18, 30))
    return CPPNGenome(18, 12, nodes, (), tuple(range(18, 30)))


def test_tree_bend_control_bit_parity_with_step2b_interp_diff_full(tmp_path):
    cfg_2b = ni.InterpreterArenaConfig(
        seed=0,
        condition="interp_diff_full",
        population_size=6,
        generations=2,
        selected_parents=2,
        control_steps=30,
        growth_until_interval=10,
        measure_start_interval=20,
        max_cells=6,
        trial_timeout_seconds=120.0,
    )
    cfg_s6 = na.AdhesionArenaConfig(
        seed=0,
        condition="tree_bend_control",
        population_size=6,
        generations=2,
        selected_parents=2,
        control_steps=30,
        growth_until_interval=10,
        measure_start_interval=20,
        max_cells=6,
        trial_timeout_seconds=120.0,
    )

    dir_2b = tmp_path / "step2b"
    dir_s6 = tmp_path / "slice6_tree"
    ni.run_interpreter_trial(cfg_2b, dir_2b)
    na.run_adhesion_trial(cfg_s6, dir_s6)

    assert _read_json(dir_s6 / "tracker.json") == _read_json(dir_2b / "tracker.json")
    assert _read_json(dir_s6 / "parent_pools.json") == _read_json(
        dir_2b / "parent_pools.json"
    )

    rows_2b = _read_jsonl(dir_2b / "candidates.jsonl")
    rows_s6 = _read_jsonl(dir_s6 / "candidates.jsonl")
    assert len(rows_s6) == len(rows_2b)
    shared_keys = tuple(rows_2b[0].keys())
    for r2b, rs6 in zip(rows_2b, rows_s6):
        for key in shared_keys:
            assert rs6[key] == r2b[key], f"mismatch on {r2b['candidate_id']}.{key}"


def test_adhesion_adult_clone_parity_and_tree_rehinged():
    cfg = na.AdhesionArenaConfig(
        condition="adhesion_bend_full",
        control_steps=30,
        growth_until_interval=10,
        measure_start_interval=15,
        max_cells=10,
    )
    phys = na.build_adhesion_physics_config(cfg)
    adh_cfg = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
    cppn = _neutral_cppn12()

    # Build a 60-degree triangle c0(0,0)->c1(1,0), c0->c2(0.5, sqrt(3)/2) with adhesion c1-c2 and hinges=0.
    class _TriWorld(na._AdhesionArenaWorld):
        def reserve_birth(self, parent, value) -> None:
            sched = {
                (0, "cell-000000"): (1.0, 0.0),
                (1, "cell-000000"): (0.5, math.sqrt(3.0) / 2.0),
            }
            d = sched.get((self.time, parent.id))
            if d is not None:
                super().reserve_birth(parent, (1.0, d[0], d[1]))

    dev_w = _TriWorld(
        cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=phys.dt,
        drive_off=True,
        max_cells=cfg.max_cells,
        physics_config=phys,
        axial_only=False,
        adhesion_config=adh_cfg,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(3):
        dev_w.step()
    assert dev_w._adhesion_bonds == frozenset(
        {PhysicalBond("cell-000001", "cell-000002")}
    )
    assert len(dev_w.physics_solver.hinges) == 0

    snap = dev_w.snapshot()
    # 1. Exact adult clone parity (bonds, _adhesion_bonds, hinges, max_bond_degree, inputs_for every cell).
    cloned = na._clone_adhesion_adult_at_rest(
        cppn,
        snap,
        cfg,
        slot_genome=InterpreterGenome.default(),
        drive_off=False,
        physics_config=phys,
        homogeneous_mode=False,
        axial_only=False,
        adhesion_config=adh_cfg,
    )
    assert cloned.physics_solver.bonds == dev_w.physics_solver.bonds
    assert cloned._adhesion_bonds == dev_w._adhesion_bonds
    assert cloned.physics_solver.hinges == dev_w.physics_solver.hinges
    assert cloned.physics_solver.max_bond_degree == dev_w.physics_solver.max_bond_degree
    for cell in dev_w.cells:
        assert np.array_equal(cloned.inputs_for(cell.id), dev_w.inputs_for(cell.id))

    # 2. adult_tree_rehinged under axial_only=False reconstructs 1 hinge (c1, c0, c2).
    rehinged = na._clone_adhesion_adult_at_rest(
        cppn,
        snap,
        cfg,
        slot_genome=InterpreterGenome.default(),
        drive_off=False,
        physics_config=phys,
        homogeneous_mode=False,
        axial_only=False,
        adhesion_config=adh_cfg,
        strip_adhesion=True,
        reconstruct_tree_hinges=True,
    )
    assert rehinged._adhesion_bonds == frozenset()
    assert len(rehinged.physics_solver.bonds) == 2
    assert len(rehinged.physics_solver.hinges) == 1
    h0 = rehinged.physics_solver.hinges[0]
    assert (h0.first, h0.pivot, h0.second) == (
        "cell-000001",
        "cell-000000",
        "cell-000002",
    )
    assert isinstance(h0, AngularHinge)

    # 3. adult_tree_rehinged under axial_only=True MUST keep hinges == 0!
    rehinged_axial = na._clone_adhesion_adult_at_rest(
        cppn,
        snap,
        cfg,
        slot_genome=InterpreterGenome.default(),
        drive_off=False,
        physics_config=phys,
        homogeneous_mode=False,
        axial_only=True,
        adhesion_config=adh_cfg,
        strip_adhesion=True,
        reconstruct_tree_hinges=True,
    )
    assert rehinged_axial._adhesion_bonds == frozenset()
    assert len(rehinged_axial.physics_solver.bonds) == 2
    assert len(rehinged_axial.physics_solver.hinges) == 0


def test_dt_0005_world_construction_and_part_a_diagnostics(tmp_path):
    cfg = na.AdhesionArenaConfig(max_cells=32)
    eco_phys = na.build_adhesion_physics_config(
        cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=32
    )
    w = na._AdhesionArenaWorld(
        _neutral_cppn12(),
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=0.005,
        max_cells=32,
        physics_config=eco_phys,
        adhesion_config=AdhesionConfig(1.25, 4),
    )
    assert w.physics_substeps == 20
    assert w.physics_solver.config.dt == 0.005
    w.step()
    assert w.physics_steps == 20

    part_a = na.run_part_a_diagnostics(tmp_path / "part_a")
    assert part_a["hard_gates_passed"] is True
    assert part_a["check_1_axial_truss"]["hard_gate_passed"] is True
    assert part_a["check_2_hybrid_trunk_tail"]["hard_gate_passed"] is True
    assert part_a["check_3_sheet_and_chain"]["hard_gate_passed"] is True
    assert part_a["check_4_timing_benchmark"]["hard_gate_passed"] is True
    c5 = part_a["check_5_bond_limit_stress"]
    assert c5["hard_gate_passed"] is True
    assert c5["truss_32"]["cells"] == 32
    assert c5["truss_32"]["triangle_count"] >= 20
    assert c5["truss_32"]["max_degree"] <= 4
    assert c5["truss_32"]["physics_failures"] == 0
    assert "dimer_p0_p1" in c5 and "triangle_p0_p1_p2" in c5

    img = mpimg.imread(tmp_path / "part_a" / "part_a_adhesion_mechanism.png")
    assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50


def test_tiny_suite_workers_parity_axial_zero_hinges_and_overwrite_guard(tmp_path):
    tiny_cfg = na.AdhesionArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        control_steps=20,
        growth_until_interval=6,
        measure_start_interval=12,
        max_cells=6,
        trial_timeout_seconds=120.0,
    )
    run_w1 = tmp_path / "suite_w1"
    run_w2 = tmp_path / "suite_w2"
    na.execute_adhesion_suite(
        run_w1, seeds=(0,), conditions=na.CONDITIONS, template=tiny_cfg, max_workers=1
    )
    na.execute_adhesion_suite(
        run_w2, seeds=(0,), conditions=na.CONDITIONS, template=tiny_cfg, max_workers=2
    )

    # FileExistsError overwrite guard on existing run_root
    with pytest.raises(FileExistsError):
        na.execute_adhesion_suite(
            run_w1, seeds=(0,), conditions=na.CONDITIONS, template=tiny_cfg, max_workers=1
        )

    # Bit-exact parity between workers=1 and workers=2 and across first/repeat
    for rep in na.REPLICATES:
        for cond in na.CONDITIONS:
            p1 = run_w1 / rep / cond / "seed_0"
            p2 = run_w2 / rep / cond / "seed_0"
            assert _read_jsonl(p1 / "candidates.jsonl") == _read_jsonl(
                p2 / "candidates.jsonl"
            )
            assert _read_json(p1 / "tracker.json") == _read_json(p2 / "tracker.json")
            assert _read_json(p1 / "parent_pools.json") == _read_json(
                p2 / "parent_pools.json"
            )
            assert _read_json(p1 / "champion_ablation.json") == _read_json(
                p2 / "champion_ablation.json"
            )

    # adhesion_axial_only must NEVER produce hinges
    axial_rows = _read_jsonl(
        run_w1 / "first" / "adhesion_axial_only" / "seed_0" / "candidates.jsonl"
    )
    assert all(int(r["hinges"]) == 0 for r in axial_rows)

    analysis_dir = tmp_path / "analysis"
    summary = na.compare_adhesion_suite(
        run_w1, analysis_dir, compare_timeout_seconds=120.0
    )
    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True
    for png_name in ("adhesion_evolution_comparison.png", "best_morphologies.png"):
        img = mpimg.imread(analysis_dir / png_name)
        assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    with Image.open(analysis_dir / "best_gaits.gif") as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) >= 2

    # FileExistsError overwrite guard on existing analysis out_dir
    with pytest.raises(FileExistsError):
        na.compare_adhesion_suite(
            run_w1, analysis_dir, compare_timeout_seconds=120.0
        )
