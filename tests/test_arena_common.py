"""Deterministic unit tests for the generic arena layer (arena_common.py)."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from experiments.body_observation import arena_common as ac
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    AdhesionConfig,
)
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics._numba_kernels import get_backend_provenance
from simulation.physics.inertial import InertialPhysicsConfig


def _simple_chain_cppn(input_size: int = 31) -> CPPNGenome:
    out_ids = tuple(range(input_size, input_size + 12))
    nodes = (
        NodeGene(out_ids[0], "tanh", 0.1),
        NodeGene(out_ids[1], "tanh", 0.0),
        NodeGene(out_ids[2], "tanh", 0.0),
        NodeGene(out_ids[3], "tanh", 0.0),
        NodeGene(out_ids[4], "identity", 1.0),  # bud_gate
        NodeGene(out_ids[5], "identity", 1.0),  # bud_dx
        NodeGene(out_ids[6], "identity", 0.0),  # bud_dy
        NodeGene(out_ids[7], "tanh", 0.2),      # contraction
        NodeGene(out_ids[8], "identity", 1.0),  # logit P0
        NodeGene(out_ids[9], "identity", 0.0),  # logit P1
        NodeGene(out_ids[10], "identity", 0.0), # logit P2
        NodeGene(out_ids[11], "tanh", 0.15),    # bend
    )
    conns = (
        ConnectionGene(0, out_ids[4], -0.4),
        ConnectionGene(2, out_ids[7], 0.3),
        ConnectionGene(2, out_ids[11], 0.25),
    )
    return CPPNGenome(input_size, 12, nodes, conns, out_ids)


def _adhered_cppn(input_size: int = 31) -> CPPNGenome:
    out_ids = tuple(range(input_size, input_size + 12))
    theta = 1.15
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(out_ids[0], "tanh", 0.25),
        NodeGene(out_ids[1], "tanh", 0.0),
        NodeGene(out_ids[2], "tanh", 0.0),
        NodeGene(out_ids[3], "identity", 0.0),
        NodeGene(out_ids[4], "identity", 1.0),
        NodeGene(out_ids[5], "identity", 0.1),
        NodeGene(out_ids[6], "identity", 0.0),
        NodeGene(out_ids[7], "tanh", 0.0),
        NodeGene(out_ids[8], "identity", 1.0),
        NodeGene(out_ids[9], "identity", 0.0),
        NodeGene(out_ids[10], "identity", 0.0),
        NodeGene(out_ids[11], "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, out_ids[0], r * ct),
        ConnectionGene(3, out_ids[0], -r * st),
        ConnectionGene(2, out_ids[1], r * st),
        ConnectionGene(3, out_ids[1], r * ct),
        ConnectionGene(2, out_ids[5], 1.0),
        ConnectionGene(3, out_ids[6], 1.0),
        ConnectionGene(2, out_ids[11], 0.8),
        ConnectionGene(3, out_ids[7], 0.3),
    )
    return CPPNGenome(input_size, 12, nodes, conns, out_ids)


def _phys_cfg(solver_max_cells: int = 20) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=0.01,
        drag=0.20,
        spring_stiffness=BENDING_HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=100.0,
        max_strain=BENDING_HOMOGENEOUS_PRESET.max_strain,
        max_cells=solver_max_cells,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=6.0,
        quadratic_drag=0.0,
    )


def test_contention_factor_constant():
    assert ac.CONTENTION_FACTOR == pytest.approx(1.7, abs=0.0)


def test_arena_world_validation_fastpath_and_strict_frozen_keyerror():
    cppn = _simple_chain_cppn(31)
    phys = _phys_cfg(solver_max_cells=20)
    common_kw = dict(
        seed=0,
        physics_dt=0.01,
        max_cells=10,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )

    with pytest.raises(ValueError, match="drive_off"):
        ac.ArenaWorld(
            cppn,
            growth_until_interval=10,
            drive_off=True,
            frozen_contraction_commands={"c0": 0.0},
            frozen_bend_commands={"c0": 0.0},
            **common_kw,
        )

    with pytest.raises(ValueError, match="frozen_contraction_commands"):
        ac.ArenaWorld(
            cppn,
            growth_until_interval=10,
            frozen_contraction_commands={"c0": 0.0},
            frozen_bend_commands=None,
            **common_kw,
        )

    with pytest.raises(ValueError, match="frozen_contraction_commands"):
        ac.ArenaWorld(
            cppn,
            growth_until_interval=10,
            frozen_contraction_commands=None,
            frozen_bend_commands={"c0": 0.0},
            **common_kw,
        )

    world = ac.ArenaWorld(cppn, growth_until_interval=8, **common_kw)
    assert world._can_batch_physics() is True
    for _ in range(12):
        world.step()
    assert world._fast_physics_intervals == 12
    assert len(world.cells) >= 3
    assert len(world.physics_solver.hinges) >= 1
    assert any(
        ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "growth_window_closed"
        for ev in world.events
    )
    snap = world.snapshot()

    # Missing cell ID in frozen contraction commands MUST raise KeyError (never silently zero).
    incomplete_map = {str(c["id"]): 0.0 for c in snap["cells"][:-1]}
    full_map = {str(c["id"]): 0.0 for c in snap["cells"]}
    bad_contr = ac.clone_adult_at_rest(
        cppn,
        snap,
        world_max_cells=10,
        solver_max_cells=20,
        physics_config=phys,
        growth_until_interval=8,
        frozen_contraction_commands=incomplete_map,
        frozen_bend_commands=full_map,
        seed=0,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    with pytest.raises(KeyError):
        bad_contr._control_commands()

    # Missing cell ID in frozen bend commands raises KeyError when hinges are active.
    bad_bend = ac.clone_adult_at_rest(
        cppn,
        snap,
        world_max_cells=10,
        solver_max_cells=20,
        physics_config=phys,
        growth_until_interval=8,
        frozen_contraction_commands=full_map,
        frozen_bend_commands=incomplete_map,
        seed=0,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    with pytest.raises(KeyError):
        bad_bend._bend_commands()

    # Guard preserved: axial_only=True returns 0.0 before looking up frozen bend commands.
    axial_clone = ac.clone_adult_at_rest(
        cppn,
        snap,
        world_max_cells=10,
        solver_max_cells=20,
        physics_config=phys,
        growth_until_interval=8,
        axial_only=True,
        frozen_contraction_commands=full_map,
        frozen_bend_commands=incomplete_map,
        seed=0,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    assert axial_clone._bend_commands() == {c.id: 0.0 for c in axial_clone.cells}


def test_clone_adult_at_rest_parameterized_limits_and_strip_adhesion():
    cppn = _adhered_cppn(31)
    phys = _phys_cfg(solver_max_cells=22)
    adh = AdhesionConfig(1.25, 4)
    world = ac.ArenaWorld(
        cppn,
        growth_until_interval=20,
        seed=0,
        physics_dt=0.01,
        max_cells=12,
        physics_config=phys,
        homogeneous_mode=True,
        adhesion_config=adh,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    for _ in range(25):
        world.step()
    snap = world.snapshot()
    assert len(snap["adhesion_bonds"]) > 0

    adult = ac.clone_adult_at_rest(
        cppn,
        snap,
        world_max_cells=12,
        solver_max_cells=22,
        physics_config=phys,
        growth_until_interval=20,
        adhesion_config=adh,
        seed=0,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    assert adult.max_cells == 12
    assert adult.physics_solver.config.max_cells == 22
    assert adult._can_batch_physics() is True
    assert len(adult._adhesion_bonds) == len(snap["adhesion_bonds"])
    assert adult.time == int(snap["time"])
    assert adult.physics_steps == int(snap["physics_steps"])
    for c in adult.cells:
        assert tuple(c.velocity.tolist()) == (0.0, 0.0)

    stripped = ac.clone_adult_at_rest(
        cppn,
        snap,
        world_max_cells=12,
        solver_max_cells=22,
        physics_config=phys,
        growth_until_interval=20,
        adhesion_config=adh,
        strip_adhesion=True,
        seed=0,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=6.0,
        field_frame="body_local",
        bond_signaling=True,
        secondary_field_sensing=True,
        secondary_field_sigma=14.0,
        tactile_sensing=True,
        tactile_force_scale=2.0,
        tactile_frame="body_local",
    )
    assert len(stripped._adhesion_bonds) == 0
    assert len(stripped.physics_solver.bonds) == (
        len(adult.physics_solver.bonds) - len(adult._adhesion_bonds)
    )
    assert stripped.physics_solver.hinges == adult.physics_solver.hinges

    with pytest.raises(ValueError, match="solver_max_cells"):
        ac.clone_adult_at_rest(
            cppn,
            snap,
            world_max_cells=12,
            solver_max_cells=32,
            physics_config=phys,  # max_cells=22 != 32
            growth_until_interval=20,
            adhesion_config=adh,
        )


def test_curriculum_trial_stage1_100_vs_stage2_1_metrics_nan_and_champion_isolation(
    tmp_path: Path,
):
    """Stage 1 scores=100 MUST NOT win champion; Stage 2 scores=1 win; gen-20 parents come from gen-19."""
    input_size = 6
    output_size = 4
    output_ids = tuple(range(input_size, input_size + output_size))

    def _build_init() -> tuple[list[NEATGenome], InnovationTracker]:
        scaffold = ac._seed_uniform_scaffold(
            0,
            input_size=input_size,
            output_ids=output_ids,
            initial_edge_count=12,
            min_edges_per_output=2,
        )
        tracker = InnovationTracker(input_size, output_size, output_ids)
        genomes = [
            ac._initial_uniform_genome(
                np.random.default_rng(100 + s),
                scaffold,
                tracker,
                input_size=input_size,
                output_ids=output_ids,
            )
            for s in range(4)
        ]
        return genomes, tracker

    eval_log: list[tuple[str, float]] = []

    def _eval(
        genome: NEATGenome,
        slot_genome: InterpreterGenome,
        stage: str,
        deadline: float,
    ) -> dict[str, object]:
        # Deterministic score solely by stage + first connection weight magnitude.
        w_sig = abs(float(genome.connections[0].weight)) % 0.25 if genome.connections else 0.0
        if stage == "stage1_taxis":
            score = 100.0 + w_sig
            eval_log.append((stage, score))
            return {
                "status": "eligible",
                "reason": None,
                "training_score": score,
                "control_intervals": 475,
                "mean_stage2_metric": None,
                "final_cells": 6,
            }
        score = 1.0 + w_sig
        eval_log.append((stage, score))
        return {
            "status": "eligible",
            "reason": None,
            "training_score": score,
            "control_intervals": 1195,
            "mean_stage2_metric": score * 0.5,
            "final_cells": 7,
        }

    metric_names = (
        "generation",
        "evaluations",
        "cumulative_control_intervals",
        "cumulative_stage2_evals",
        "eligible_count",
        "ineligible_count",
        "max_training_score",
        "max_stage2_metric",
        "species_count",
    )
    int_names = {
        "generation",
        "evaluations",
        "cumulative_control_intervals",
        "cumulative_stage2_evals",
        "eligible_count",
        "ineligible_count",
        "species_count",
    }
    stage2_only = {"max_stage2_metric"}

    def _summarize_gen(
        generation: int,
        stage: str,
        completed_evals: int,
        cum_intervals: int,
        cum_s2_evals: int,
        pending_records: list[dict[str, object]],
        current: list[ac.LocomotionCandidate],
        species_count: int,
    ) -> dict[str, object]:
        elig = [float(c.displacement) for c in current if c.status == "eligible" and c.displacement is not None]
        if stage == "stage2_carry":
            s2_vals = [
                float(r["evaluation"]["mean_stage2_metric"])  # type: ignore[index]
                for r in pending_records
                if r["evaluation"]["status"] == "eligible"  # type: ignore[index]
            ]
            max_s2: float | None = max(s2_vals)
        else:
            max_s2 = None
        return {
            "generation": generation,
            "evaluations": completed_evals,
            "cumulative_control_intervals": cum_intervals,
            "cumulative_stage2_evals": cum_s2_evals,
            "eligible_count": len(elig),
            "ineligible_count": len(current) - len(elig),
            "max_training_score": max(elig),
            "max_stage2_metric": max_s2,
            "species_count": species_count,
        }

    out = tmp_path / "curr_trial"
    prov = ac.build_arena_provenance(time.perf_counter() + 60.0)
    ac.run_neat_curriculum_trial(
        out_dir=out,
        seed=0,
        population_size=4,
        generations=21,
        selected_parents=2,
        crossover_prob=0.75,
        interspecies_mate_prob=0.10,
        slot_mutation_prob=0.05,
        mutation=MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15),
        structural=StructuralMutationConfig(0.12, 0.18, 6, 32, 1.5),
        compatibility=CompatibilityConfig(),
        stage2_start_gen=20,
        build_initial_population=_build_init,
        evaluate_candidate=_eval,
        metric_names=metric_names,
        int_metric_names=int_names,
        stage2_only_metric_names=stage2_only,
        summarize_generation=_summarize_gen,
        config_doc={"schema_version": 1, "experiment": "synthetic_curriculum"},
        provenance=prov,
        trial_timeout_seconds=120.0,
    )

    # 1. JSONL must have null (None) for Stage-2-only metric during Stage 1, float during Stage 2.
    raw_lines = (out / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 4 * 22
    for line in raw_lines:
        assert "NaN" not in line
        rec = json.loads(line)
        if rec["generation"] < 20:
            assert rec["stage"] == "stage1_taxis"
            assert rec["mean_stage2_metric"] is None
        else:
            assert rec["stage"] == "stage2_carry"
            assert isinstance(rec["mean_stage2_metric"], float)

    # 2. Real write_metrics_csv_npz output: float64 NaN for gen < 20, finite for gen >= 20.
    with np.load(out / "metrics.npz") as npz:
        s2_arr = npz["max_stage2_metric"]
        assert s2_arr.dtype == np.float64
        assert np.all(np.isnan(s2_arr[:20]))
        assert np.all(np.isfinite(s2_arr[20:]))
        cum_int = npz["cumulative_control_intervals"]
        assert int(cum_int[19]) == 20 * 4 * 475
        assert int(cum_int[20]) == 20 * 4 * 475 + 4 * 1195
        cum_s2 = npz["cumulative_stage2_evals"]
        assert np.all(cum_s2[:20] == 0)
        assert int(cum_s2[20]) == 4
        assert int(cum_s2[21]) == 8
    csv_rows = ac._read_csv(out / "metrics.csv")
    assert len(csv_rows) == 22
    assert csv_rows[0]["max_stage2_metric"].lower() == "nan"
    assert math.isfinite(float(csv_rows[20]["max_stage2_metric"]))

    # 3. Champion strictly from gen >= 20 (score ~1.x, NEVER Stage 1's 100.x).
    champ = ac._read_json(out / "champion.json")
    assert int(champ["champion_generation"]) >= 20
    assert champ["champion_stage"] == "stage2_carry"
    assert float(champ["champion_training_score"]) < 2.0

    # 4. Gen-20 parent pool strictly selected from gen-19.
    pools = ac._read_json(out / "parent_pools.json")
    gen20_pool = next(p for p in pools if p["generation"] == 20)
    assert gen20_pool["stage"] == "stage2_carry"
    assert len(gen20_pool["parent_ids"]) == 2
    assert all(str(pid).startswith("g19:") for pid in gen20_pool["parent_ids"])
    assert all(float(sc) >= 100.0 for sc in gen20_pool["parent_scores"])


def test_provenance_tamper_backend_flip_and_required_backend_rejection():
    prov = ac.build_arena_provenance(
        time.perf_counter() + 60.0,
        extra_source_paths=(Path("experiments") / "body_observation" / "neat_tactile_carry_v2.py",),
    )
    source_paths = {str(s["path"]) for s in prov["sources"]}  # type: ignore[index]
    for required in (
        "simulation/bending_organism.py",
        "simulation/physics/_numba_kernels.py",
        "simulation/cppn.py",
        "simulation/interpreter.py",
        "simulation/interpreter_genome.py",
        "experiments/common/metrics.py",
        "experiments/body_observation/arena_common.py",
        "experiments/body_observation/neat_differentiation.py",
        "experiments/body_observation/neat_tactile_carry_v2.py",
    ):
        assert required in source_paths

    # Self-match passes.
    ac.verify_arena_provenance_match(prov, prov)

    # 1. Tampering simulation/bending_organism.py hash MUST fail.
    tampered = json.loads(json.dumps(prov))
    for s in tampered["sources"]:
        if s["path"] == "simulation/bending_organism.py":
            s["sha256"] = "0" * 64
            break
    with pytest.raises(ValueError, match="hash|mismatch"):
        ac.verify_arena_provenance_match(prov, tampered)

    # Even if content+sha256 are both mutated consistently, diff against original prov MUST fail.
    tampered2 = json.loads(json.dumps(prov))
    for s in tampered2["sources"]:
        if s["path"] == "simulation/bending_organism.py":
            s["content"] = s["content"] + "\n# tamper\n"
            import hashlib

            s["sha256"] = hashlib.sha256(s["content"].encode("utf-8")).hexdigest()
            break
    with pytest.raises(ValueError, match="source|mismatch"):
        ac.verify_arena_provenance_match(prov, tampered2)

    # 2. Missing any required backend_provenance key MUST raise explicit ValueError.
    for key in (
        "effective_physics_backend",
        "effective_cppn_backend",
        "numba_version",
        "llvmlite_version",
        "numba_kernels_sha256",
    ):
        broken_bp = dict(prov["backend_provenance"])  # type: ignore[arg-type]
        del broken_bp[key]
        with pytest.raises(ValueError, match=key):
            ac.extract_backend_identity(broken_bp)

    # 3. EVO_NUMBA backend flip rejection (real subprocess with EVO_NUMBA=0 vs current Numba).
    cur_bp = get_backend_provenance()
    if cur_bp["effective_physics_backend"] == "numba":
        env = os.environ.copy()
        env["EVO_NUMBA"] = "0"
        out_txt = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json; from simulation.physics._numba_kernels import get_backend_provenance; "
                "print(json.dumps(get_backend_provenance()))",
            ],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stdout.strip()
        py_bp = json.loads(out_txt)
        assert py_bp["effective_physics_backend"] == "python"
        flipped = json.loads(json.dumps(prov))
        flipped["backend_provenance"] = py_bp
        with pytest.raises(ValueError, match="backend_provenance|mismatch"):
            ac.verify_arena_provenance_match(prov, flipped)

        # 4. require_physics_backend="numba" rejected under Python backend.
        with pytest.raises(ValueError, match="numba"):
            ac.check_required_physics_backend(py_bp, "numba")
    else:
        # Non-Numba environment: require_physics_backend="numba" must reject cleanly.
        with pytest.raises(ValueError, match="numba"):
            ac.check_required_physics_backend(cur_bp, "numba")
        flipped = json.loads(json.dumps(prov))
        flipped["backend_provenance"]["effective_physics_backend"] = "numba"
        with pytest.raises(ValueError, match="backend_provenance|mismatch"):
            ac.verify_arena_provenance_match(prov, flipped)


def test_python_m_cli_workers2_subprocess_pickle_roundtrip(tmp_path: Path):
    """Verify `python -m experiments.body_observation.neat_tactile_carry_v2` with `--workers 2` pickles cleanly."""
    from experiments.body_observation import neat_tactile_carry_v2 as ntc2

    mini_cfg = ntc2.CarryV2Config(
        population_size=2,
        generations=1,
        selected_parents=2,
        curriculum_stage2_start_gen=1,
        growth_until_interval=10,
        settle_until_interval=14,
        stage1_episode_steps=16,
        stage2_episode_steps=16,
    )
    run_root = tmp_path / "cli_pickle_root"
    part_a_dir = run_root / "part_a"
    part_a_dir.mkdir(parents=True, exist_ok=True)
    prov = ac.build_arena_provenance(
        time.perf_counter() + 60.0,
        extra_source_paths=(Path("experiments") / "body_observation" / "neat_tactile_carry_v2.py",),
    )
    (part_a_dir / "part_a_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "all_passed": True,
                "template": asdict(mini_cfg),
                "provenance": prov,
                "backend_provenance": prov["backend_provenance"],
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mini_cfg.json"
    cfg_path.write_text(json.dumps(asdict(mini_cfg)), encoding="utf-8")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.body_observation.neat_tactile_carry_v2",
            "--pilot",
            "--workers",
            "2",
            "--run-root",
            str(run_root),
            "--config-json",
            str(cfg_path),
            "--allow-any-backend",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"CLI --pilot --workers 2 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    gate = json.loads((run_root / "pilot_gate.json").read_text(encoding="utf-8"))
    assert gate["passed"] is True, f"Pilot gate failed: {gate['gates']}"
    assert (run_root / "pilot_suite" / "suite.json").exists()
    assert (run_root / "pilot_analysis" / "pilot_summary.json").exists()
