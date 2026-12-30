"""Reproducible interleaved multi-arm benchmark for simulation physics and CPPN hot paths.

Compares unmodified baseline revision (default: c6b8c27) extracted read-only via
`git archive` into a TemporaryDirectory against working-tree candidate arms
(`candidate_py` with EVO_NUMBA=0, `candidate_numba` with EVO_NUMBA=1, and optional
`candidate_numba_physics` / `physics_only` attribution arms).

Every timed sample runs in a fresh isolated subprocess with single-threaded BLAS,
all EVO_NUMBA* variables explicitly cleared before setting the arm's env,
setup/warmup outside the timing boundary, execution-counter proof, exact SHA-256
verification against pre-edit goldens, and optional Case B diagnostic reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pre-edit HEAD 137481f golden final-state digests (W1/W2/W3).
EXPECTED_HEAD_137481F_DIGESTS: dict[str, dict[str, str]] = {
    "W1": {
        "snapshot_sha256": "3e9812c25ebbdd20bb60674eddba3f94f200429820c04e589a8965906ee5e222",
        "events_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "bytes_sha256": "9f8cd6b3d4e849881576b1e3606a9c732d005c42ff1f133059cee2dc3ea1eaa5",
    },
    "W2": {
        "snapshot_sha256": "8d3ca0ea4ab0e64f2d923b94effd919f512d09db247053cb09b9cc1387d7a1c5",
        "events_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "bytes_sha256": "04465b68caa360f9e3e34e03067a0d921faf91a2b33fd3816854166777d8eeb6",
    },
    "W3": {
        "snapshot_sha256": "4c758c89cf9b53899c82fbf80785f0096c4bb2b5cac70f8fe0fdccbf9d66ebeb",
        "events_sha256": "ea3a86db837acd4d39743a9dfe7ba7df43dbf06d0df889f6871f0df8870deabf",
        "bytes_sha256": "adbd132efe2b87584d2bd3568fb80c55694dcf7a5145f3530f70c313f6858b75",
        "balance_sha256": "987c8ad5363fcdd197dfdbd6228f3d7d3fd6deee627e524c307ad3fbbe51e3eb",
    },
}

EXPECTED_HEAD_C6B8C27_W5_SHA256: str = (
    "53d948a92a1eea5f92d5d4352dd6165186ca81f4f43709db0c8e81a4ce7dc9bb"
)

DEFAULT_SAMPLES: dict[str, int] = {
    "W1": 7,
    "W2": 7,
    "W3": 9,
    "W4": 7,
    "W5": 7,
}

WORKLOAD_DESCRIPTIONS: dict[str, str] = {
    "W1": "16c 25-in BendingOrganismWorld hinged chain, dt=0.01, 200 int x 10 substeps, bond_normal_drag=6.0",
    "W2": "32c 2D Warren truss, dt=0.005, 100 int x 20 substeps, bond_normal_drag=6.0",
    "W3": "SharedLifecycleWorld 25-in tissue_bending+byproduct, dt=0.005, 150 int x 20 substeps, bond_normal_drag=6.0",
    "W4": "16c hinged chain direct solver.step(substeps=1) x 1000 calls, dt=0.01, bond_normal_drag=6.0",
    "W5": "Slice 12 11c adhered + 3-passive + 28-in tactile 935-interval rollout (55 + 4*220)",
}

ARM_ENV_OVERRIDES: dict[str, dict[str, str]] = {
    "baseline": {},
    "candidate_py": {"EVO_NUMBA": "0"},
    "candidate_numba": {"EVO_NUMBA": "1"},
    "candidate_numba_physics": {"EVO_NUMBA_PHYSICS": "1", "EVO_NUMBA_CPPN": "0"},
    "candidate": {},
    "physics_only": {},
}


def _sha256_json(obj: object) -> str:
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_bytes(chunks: list[bytes]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _run_single_workload(workload: str) -> dict[str, object]:
    """Execute one timed sample inside the already-configured Python process."""
    import numpy as np
    import simulation
    import simulation.cppn as cppn_mod
    import simulation.minimal_organism as minimal_mod
    import simulation.physics.inertial as inertial_mod
    from simulation.bending_organism import (
        AdhesionConfig,
        BendingOrganismWorld,
        hinges_for_new_birth,
    )
    from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
    from simulation.interpreter_genome import InterpreterGenome
    from simulation.physics.inertial import (
        AngularHinge,
        InertialPhysicsConfig,
        InertialPhysicsSolver,
        PhysicalBond,
    )
    from simulation.shared_lifecycle import SharedLifecycleWorld
    from experiments.body_observation.neat_adhesion_evolution import (
        AdhesionArenaConfig,
        _build_handbuilt_warren_truss,
        _part_a_oscillator_drive_cppn,
        build_adhesion_physics_config,
    )
    from experiments.shared_lifecycle.chemical_plume_evolution import (
        ChemicalPlumeEvolutionConfig,
        minimal_hinged_bending_founder_25in,
    )

    def build_w1_cppn() -> CPPNGenome:
        nodes = (
            NodeGene(25, "tanh", 0.05),
            NodeGene(26, "sin", -0.04),
            NodeGene(27, "tanh", 0.02),
            NodeGene(28, "identity", 0.0),
            NodeGene(29, "identity", 0.0),
            NodeGene(30, "identity", 0.0),
            NodeGene(31, "identity", 0.0),
            NodeGene(32, "tanh", 0.0),
            NodeGene(33, "identity", 0.0),
            NodeGene(34, "identity", 0.0),
            NodeGene(35, "identity", 0.0),
            NodeGene(36, "tanh", 0.0),
            NodeGene(37, "sin", 0.15),
            NodeGene(38, "tanh", -0.10),
            NodeGene(39, "gaussian", 0.05),
            NodeGene(40, "sin", -0.20),
        )
        conns = (
            ConnectionGene(0, 37, 0.45),
            ConnectionGene(2, 37, 0.85),
            ConnectionGene(3, 37, -0.70),
            ConnectionGene(37, 25, 0.75),
            ConnectionGene(2, 26, 0.60),
            ConnectionGene(3, 26, 0.65),
            ConnectionGene(18, 38, 0.80),
            ConnectionGene(19, 38, 1.20),
            ConnectionGene(20, 38, -0.90),
            ConnectionGene(21, 38, 0.35),
            ConnectionGene(22, 38, -0.35),
            ConnectionGene(6, 39, 0.50),
            ConnectionGene(7, 39, -0.40),
            ConnectionGene(23, 39, 0.25),
            ConnectionGene(24, 39, -0.25),
            ConnectionGene(0, 40, 0.35),
            ConnectionGene(37, 40, 0.65),
            ConnectionGene(38, 40, 0.55),
            ConnectionGene(38, 27, 0.70),
            ConnectionGene(39, 27, 0.40),
            ConnectionGene(40, 28, 0.30),
            ConnectionGene(37, 32, 0.28),
            ConnectionGene(39, 32, 0.15),
            ConnectionGene(40, 36, 0.65),
            ConnectionGene(38, 36, 0.25),
        )
        return CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37)))

    def build_w1() -> BendingOrganismWorld:
        phys = InertialPhysicsConfig(
            dt=0.01,
            drag=0.20,
            bond_normal_drag=6.0,
            quadratic_drag=0.0,
            max_cells=16,
        )
        world = BendingOrganismWorld(
            build_w1_cppn(),
            seed=0,
            physics_dt=0.01,
            max_cells=16,
            physics_config=phys,
            homogeneous_mode=False,
            field_sensing=True,
            field_sigma=8.0,
            field_source=(8.0, 2.0),
            bond_signaling=True,
        )
        world._recorded_cell_profiles.clear()
        cells = []
        bonds: list[PhysicalBond] = []
        hinges: list[AngularHinge] = []
        for k in range(16):
            prof = 0 if k == 0 else (k % 3)
            c = world._new_cell(
                k, (float(k), 0.0), (float(k), 0.0), 0.0, (0.0, 0.0), profile=prof
            )
            if k > 0:
                parent_id = cells[-1].id
                cell_map = {cell.id: cell for cell in cells}
                cell_map[c.id] = c
                added_h = hinges_for_new_birth(bonds, cell_map, parent_id, c)
                bonds.append(PhysicalBond(parent_id, c.id))
                hinges.extend(added_h)
            cells.append(c)
        world.cells = list(cells)
        world.agent.cells = list(cells)
        world._next_birth_order = 16
        world.physics_solver = InertialPhysicsSolver(bonds, config=phys, hinges=hinges)
        world.last_completed_snapshot = world.snapshot()
        world._validate_body()
        return world

    def build_w2():
        cfg = AdhesionArenaConfig()
        eco_phys_32 = build_adhesion_physics_config(
            cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=32
        )
        adh_cfg = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
        drive_32 = _part_a_oscillator_drive_cppn(
            0.75, gain=1.5, amp_scale=1.08, opposite_by_y=True
        )
        return _build_handbuilt_warren_truss(16, drive_32, eco_phys_32, adh_cfg)

    def build_w3() -> SharedLifecycleWorld:
        cfg = ChemicalPlumeEvolutionConfig()
        phys_cfg = cfg.make_rft_physics_config()
        res_cfg = cfg.make_evo_resource_config()
        cost_cfg = cfg.make_evo_cost_config(use_capability_cost=True)
        death_cfg = cfg.make_evo_death_config()
        interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)
        return SharedLifecycleWorld(
            minimal_hinged_bending_founder_25in(),
            seed=0,
            physics_dt=phys_cfg.dt,
            physics_config=phys_cfg,
            resource_config=res_cfg,
            cost_config=cost_cfg,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=cfg.mutation_config,
            structural_mutation_config=cfg.structural_mutation_config,
            initial_energy=cfg.evo_initial_energy,
            energy_max=cfg.evo_energy_max,
            max_cells=cfg.max_cells,
            max_control_intervals=200,
            bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
            environment_sensing=True,
            byproduct_sensing=True,
            tissue_bending=True,
            homogeneous_tissue=False,
            axial_only=False,
            profile_one_reproduce_enabled=False,
            interpreter_genome=interp,
            interpreter_slot_mutation_prob=0.01,
        )

    def digest_world(world, *, shared_extras: bool = False) -> dict[str, str]:
        snap = world.snapshot()
        ordered = sorted(world.cells, key=lambda c: c.id)
        chunks: list[bytes] = []
        for c in ordered:
            chunks.append(c.id.encode("utf-8"))
            chunks.append(np.asarray(c.position, dtype=np.float64).tobytes())
            chunks.append(np.asarray(c.velocity, dtype=np.float64).tobytes())
            chunks.append(np.asarray(c.state, dtype=np.float64).tobytes())
        if shared_extras and world.resource_grid is not None:
            chunks.append(world.resource_grid.amounts.tobytes())
            if world.resource_grid.byproduct_amounts is not None:
                chunks.append(world.resource_grid.byproduct_amounts.tobytes())
        d = {
            "snapshot_sha256": _sha256_json(snap),
            "events_sha256": _sha256_json(world.events),
            "bytes_sha256": _sha256_bytes(chunks),
        }
        if shared_extras:
            d["balance_sha256"] = _sha256_json(world.balance_history)
        return d

    has_step_many = hasattr(InertialPhysicsSolver, "step_many")
    has_compiled_cppn = "_compiled_plan" in getattr(
        CPPNGenome, "__dataclass_fields__", {}
    )
    normal_drag_policy = (
        "pure_python_float_2d_inner_product" if has_step_many else "head_137481f_np_dot"
    )

    if workload == "W1":
        warm = build_w1()
        for _ in range(3):
            warm.step()
        w = build_w1()
        cppn_nb0 = int(getattr(cppn_mod, "_numba_eval_count", 0))
        cppn_py0 = int(getattr(cppn_mod, "_python_eval_count", 0))
        t0 = time.perf_counter()
        for _ in range(200):
            w.step()
        elapsed = time.perf_counter() - t0
        digests = digest_world(w)
        fast_intervals = int(getattr(w, "_fast_physics_intervals", 0))
        expected_intervals = 200
        physics_steps = w.physics_steps
        numba_physics_substeps = int(getattr(w, "_numba_physics_substeps", 0))
        python_physics_substeps = int(getattr(w, "_python_physics_substeps", 0))
        cppn_numba_evals = int(getattr(cppn_mod, "_numba_eval_count", 0)) - cppn_nb0
        cppn_python_evals = int(getattr(cppn_mod, "_python_eval_count", 0)) - cppn_py0
    elif workload == "W2":
        warm = build_w2()
        for _ in range(3):
            warm.step()
        w = build_w2()
        cppn_nb0 = int(getattr(cppn_mod, "_numba_eval_count", 0))
        cppn_py0 = int(getattr(cppn_mod, "_python_eval_count", 0))
        t0 = time.perf_counter()
        for _ in range(100):
            w.step()
        elapsed = time.perf_counter() - t0
        digests = digest_world(w)
        fast_intervals = int(getattr(w, "_fast_physics_intervals", 0))
        expected_intervals = 100
        physics_steps = w.physics_steps
        numba_physics_substeps = int(getattr(w, "_numba_physics_substeps", 0))
        python_physics_substeps = int(getattr(w, "_python_physics_substeps", 0))
        cppn_numba_evals = int(getattr(cppn_mod, "_numba_eval_count", 0)) - cppn_nb0
        cppn_python_evals = int(getattr(cppn_mod, "_python_eval_count", 0)) - cppn_py0
    elif workload == "W3":
        warm = build_w3()
        for _ in range(3):
            warm.step()
        w = build_w3()
        cppn_nb0 = int(getattr(cppn_mod, "_numba_eval_count", 0))
        cppn_py0 = int(getattr(cppn_mod, "_python_eval_count", 0))
        t0 = time.perf_counter()
        for _ in range(150):
            w.step()
        elapsed = time.perf_counter() - t0
        digests = digest_world(w, shared_extras=True)
        fast_intervals = int(getattr(w, "_fast_physics_intervals", 0))
        expected_intervals = 150
        physics_steps = w.physics_steps
        numba_physics_substeps = int(getattr(w, "_numba_physics_substeps", 0))
        python_physics_substeps = int(getattr(w, "_python_physics_substeps", 0))
        cppn_numba_evals = int(getattr(cppn_mod, "_numba_eval_count", 0)) - cppn_nb0
        cppn_python_evals = int(getattr(cppn_mod, "_python_eval_count", 0)) - cppn_py0
    elif workload == "W4":
        # Direct solver.step() (substeps=1) single-substep regression check on 16c hinged chain.
        def build_w4_state():
            n = 16
            ids = [f"cell-{i:06d}" for i in range(n)]
            bonds = [PhysicalBond(ids[i], ids[i + 1]) for i in range(n - 1)]
            hinges = [
                AngularHinge(ids[i], ids[i + 1], ids[i + 2], 0.0)
                for i in range(n - 2)
            ]
            cfg = InertialPhysicsConfig(
                dt=0.01,
                drag=0.20,
                bond_normal_drag=6.0,
                quadratic_drag=0.0,
                max_cells=16,
            )

            class _P:
                def __init__(self, cid: str, x: float) -> None:
                    self.id = cid
                    self.position = np.array([x, 0.0], dtype=float)
                    self.velocity = np.array([0.0, 0.0], dtype=float)
                    self.radius = 0.5
                    self.mass = 1.0

            parts = [_P(ids[i], float(i)) for i in range(n)]
            stiff = {cid: 10.0 + 10.0 * (i % 3 == 2) for i, cid in enumerate(ids)}
            strain = {cid: 0.15 + 0.1 * (i % 3 == 1) for i, cid in enumerate(ids)}
            bend_k = {cid: 5.0 + 5.0 * (i % 3) for i, cid in enumerate(ids)}
            bend_ang = {cid: 0.50 if (i % 3 != 2) else 0.0 for i, cid in enumerate(ids)}
            cmds = {cid: 0.25 * math.sin(0.6 * i) for i, cid in enumerate(ids)}
            bcmds = {cid: 0.45 * math.cos(0.5 * i) for i, cid in enumerate(ids)}
            solver = InertialPhysicsSolver(bonds, config=cfg, hinges=hinges)
            return solver, parts, cmds, stiff, strain, bcmds, bend_k, bend_ang

        w_solver, w_parts, w_cmds, w_stiff, w_strain, w_bcmds, w_bk, w_ba = (
            build_w4_state()
        )
        for _ in range(10):
            w_solver.step(
                w_parts,
                w_cmds,
                cell_stiffness=w_stiff,
                cell_max_strain=w_strain,
                bend_commands=w_bcmds,
                cell_bend_stiffness=w_bk,
                cell_max_bend_angle=w_ba,
            )

        solver, parts, cmds, stiff, strain, bcmds, bend_k, bend_ang = build_w4_state()
        t0 = time.perf_counter()
        for _ in range(1000):
            solver.step(
                parts,
                cmds,
                cell_stiffness=stiff,
                cell_max_strain=strain,
                bend_commands=bcmds,
                cell_bend_stiffness=bend_k,
                cell_max_bend_angle=bend_ang,
            )
        elapsed = time.perf_counter() - t0
        digests = {
            "bytes_sha256": _sha256_bytes(
                [
                    p.position.astype(np.float64).tobytes()
                    + p.velocity.astype(np.float64).tobytes()
                    for p in parts
                ]
            )
        }
        fast_intervals = 0
        expected_intervals = 0
        physics_steps = 1000
        numba_physics_substeps = int(getattr(solver, "_numba_substeps_executed", 0))
        python_physics_substeps = int(getattr(solver, "_python_substeps_executed", 0))
        cppn_numba_evals = 0
        cppn_python_evals = 0
    elif workload == "W5":
        from experiments.body_observation.neat_tactile_carry import (
            TactileCarryConfig,
            _neat_from_cppn,
            _part_a_adhered_tactile_cppn,
            evaluate_tactile_carry_candidate,
        )

        cfg = TactileCarryConfig()
        slots = InterpreterGenome.default()
        genome = _neat_from_cppn(_part_a_adhered_tactile_cppn())
        # Warmup outside timing boundary
        _ = evaluate_tactile_carry_candidate(genome, slots, cfg)

        nb_sub0 = int(getattr(inertial_mod, "_TOTAL_NUMBA_SUBSTEPS", 0))
        py_sub0 = int(getattr(inertial_mod, "_TOTAL_PYTHON_SUBSTEPS", 0))
        fi0 = int(getattr(minimal_mod, "_TOTAL_FAST_PHYSICS_INTERVALS", 0))
        cppn_nb0 = int(getattr(cppn_mod, "_numba_eval_count", 0))
        cppn_py0 = int(getattr(cppn_mod, "_python_eval_count", 0))

        t0 = time.perf_counter()
        res = evaluate_tactile_carry_candidate(genome, slots, cfg)
        elapsed = time.perf_counter() - t0

        digests = {"result_sha256": _sha256_json(res)}
        expected_intervals = int(cfg.settle_until_interval + 4 * cfg.episode_steps)
        fast_intervals = (
            int(getattr(minimal_mod, "_TOTAL_FAST_PHYSICS_INTERVALS", 0)) - fi0
            if hasattr(minimal_mod, "_TOTAL_FAST_PHYSICS_INTERVALS")
            else expected_intervals
        )
        physics_steps = expected_intervals * 10
        numba_physics_substeps = (
            int(getattr(inertial_mod, "_TOTAL_NUMBA_SUBSTEPS", 0)) - nb_sub0
        )
        python_physics_substeps = (
            int(getattr(inertial_mod, "_TOTAL_PYTHON_SUBSTEPS", 0)) - py_sub0
        )
        cppn_numba_evals = int(getattr(cppn_mod, "_numba_eval_count", 0)) - cppn_nb0
        cppn_python_evals = int(getattr(cppn_mod, "_python_eval_count", 0)) - cppn_py0
    else:
        raise ValueError(f"unknown workload: {workload}")

    has_numba_module = hasattr(inertial_mod, "_TOTAL_NUMBA_SUBSTEPS")
    return {
        "workload": workload,
        "elapsed_seconds": elapsed,
        "physics_steps": physics_steps,
        "fast_physics_intervals": fast_intervals,
        "expected_fast_intervals": expected_intervals,
        "numba_physics_substeps": numba_physics_substeps,
        "python_physics_substeps": python_physics_substeps,
        "cppn_numba_evals": cppn_numba_evals,
        "cppn_python_evals": cppn_python_evals,
        "has_step_many": has_step_many,
        "has_compiled_cppn": has_compiled_cppn,
        "has_numba_module": has_numba_module,
        "normal_drag_policy": normal_drag_policy,
        "simulation_file": str(Path(simulation.__file__).resolve()),
        "inertial_file": str(Path(inertial_mod.__file__).resolve()),
        "cppn_file": str(Path(cppn_mod.__file__).resolve()),
        "digests": digests,
    }


def _extract_git_simulation(rev: str, dest_root: Path) -> None:
    """Read-only extraction of `simulation/` at `rev` into `dest_root` via `git archive`."""
    proc = subprocess.run(
        ["git", "archive", "--format=tar", rev, "simulation"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        tf.extractall(dest_root, filter="data")


def _prepare_physics_only_root(baseline_rev: str, dest_root: Path) -> None:
    """Copy current candidate `simulation/` and swap only `cppn.py` back to baseline_rev."""
    shutil.copytree(REPO_ROOT / "simulation", dest_root / "simulation")
    proc = subprocess.run(
        ["git", "show", f"{baseline_rev}:simulation/cppn.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    (dest_root / "simulation" / "cppn.py").write_bytes(proc.stdout)


def _run_arm_sample_subprocess(
    *,
    workload: str,
    sim_root: Path,
    timeout_seconds: float,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, object]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    for k in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
        env.pop(k, None)
    if env_overrides:
        env.update(env_overrides)
    # Prepend sim_root ahead of REPO_ROOT so `simulation` loads strictly from sim_root
    # while unmodified `experiments` loads from REPO_ROOT.
    env["PYTHONPATH"] = os.pathsep.join([str(sim_root), str(REPO_ROOT)])
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        workload,
        "--_expected-sim-root",
        str(sim_root.resolve()),
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"benchmark worker failed (workload={workload}, sim_root={sim_root}, "
            f"rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_case_b_diagnostics() -> dict[str, object]:
    """Run non-crashing Case B diagnostic diffs, conservation checks, and self-determinism."""
    diag_script = r"""
import hashlib, json, math, os, sys
import numpy as np
from simulation.bending_organism import AdhesionConfig, BendingOrganismWorld, hinges_for_new_birth
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import AngularHinge, InertialPhysicsConfig, InertialPhysicsSolver, PhysicalBond
from simulation.shared_lifecycle import SharedLifecycleWorld
from experiments.body_observation.neat_adhesion_evolution import (
    AdhesionArenaConfig, _build_handbuilt_warren_truss, _part_a_oscillator_drive_cppn, build_adhesion_physics_config
)
from experiments.body_observation.neat_tactile_carry import (
    TactileCarryConfig, _neat_from_cppn, _part_a_adhered_tactile_cppn, evaluate_tactile_carry_candidate
)
from experiments.shared_lifecycle.chemical_plume_evolution import (
    ChemicalPlumeEvolutionConfig, minimal_hinged_bending_founder_25in
)

def build_w1():
    nodes = (
        NodeGene(25, "tanh", 0.05), NodeGene(26, "sin", -0.04), NodeGene(27, "tanh", 0.02),
        NodeGene(28, "identity", 0.0), NodeGene(29, "identity", 0.0), NodeGene(30, "identity", 0.0),
        NodeGene(31, "identity", 0.0), NodeGene(32, "tanh", 0.0), NodeGene(33, "identity", 0.0),
        NodeGene(34, "identity", 0.0), NodeGene(35, "identity", 0.0), NodeGene(36, "tanh", 0.0),
        NodeGene(37, "sin", 0.15), NodeGene(38, "tanh", -0.10), NodeGene(39, "gaussian", 0.05), NodeGene(40, "sin", -0.20),
    )
    conns = (
        ConnectionGene(0, 37, 0.45), ConnectionGene(2, 37, 0.85), ConnectionGene(3, 37, -0.70),
        ConnectionGene(37, 25, 0.75), ConnectionGene(2, 26, 0.60), ConnectionGene(3, 26, 0.65),
        ConnectionGene(18, 38, 0.80), ConnectionGene(19, 38, 1.20), ConnectionGene(20, 38, -0.90),
        ConnectionGene(21, 38, 0.35), ConnectionGene(22, 38, -0.35), ConnectionGene(6, 39, 0.50),
        ConnectionGene(7, 39, -0.40), ConnectionGene(23, 39, 0.25), ConnectionGene(24, 39, -0.25),
        ConnectionGene(0, 40, 0.35), ConnectionGene(37, 40, 0.65), ConnectionGene(38, 40, 0.55),
        ConnectionGene(38, 27, 0.70), ConnectionGene(39, 27, 0.40), ConnectionGene(40, 28, 0.30),
        ConnectionGene(37, 32, 0.28), ConnectionGene(39, 32, 0.15), ConnectionGene(40, 36, 0.65), ConnectionGene(38, 36, 0.25),
    )
    phys = InertialPhysicsConfig(dt=0.01, drag=0.20, bond_normal_drag=6.0, quadratic_drag=0.0, max_cells=16)
    w = BendingOrganismWorld(
        CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37))),
        seed=0, physics_dt=0.01, max_cells=16, physics_config=phys,
        homogeneous_mode=False, field_sensing=True, field_sigma=8.0, field_source=(8.0, 2.0), bond_signaling=True,
    )
    w._recorded_cell_profiles.clear()
    cells, bonds, hinges = [], [], []
    for k in range(16):
        c = w._new_cell(k, (float(k), 0.0), (float(k), 0.0), 0.0, (0.0, 0.0), profile=(0 if k == 0 else k % 3))
        if k > 0:
            cmap = {cell.id: cell for cell in cells}
            cmap[c.id] = c
            hinges.extend(hinges_for_new_birth(bonds, cmap, cells[-1].id, c))
            bonds.append(PhysicalBond(cells[-1].id, c.id))
        cells.append(c)
    w.cells = list(cells); w.agent.cells = list(cells); w._next_birth_order = 16
    w.physics_solver = InertialPhysicsSolver(bonds, config=phys, hinges=hinges)
    w.last_completed_snapshot = w.snapshot(); w._validate_body()
    return w

def run_state(mode):
    os.environ["EVO_NUMBA"] = mode
    w1 = build_w1()
    for _ in range(200): w1.step()
    p1 = np.array([c.position for c in sorted(w1.cells, key=lambda c: c.id)], dtype=np.float64)
    v1 = np.array([c.velocity for c in sorted(w1.cells, key=lambda c: c.id)], dtype=np.float64)

    cfg2 = AdhesionArenaConfig()
    eco_phys = build_adhesion_physics_config(cfg2, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=32)
    adh = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
    w2 = _build_handbuilt_warren_truss(16, _part_a_oscillator_drive_cppn(0.75, gain=1.5, amp_scale=1.08, opposite_by_y=True), eco_phys, adh)
    for _ in range(100): w2.step()
    p2 = np.array([c.position for c in sorted(w2.cells, key=lambda c: c.id)], dtype=np.float64)
    v2 = np.array([c.velocity for c in sorted(w2.cells, key=lambda c: c.id)], dtype=np.float64)

    cfg3 = ChemicalPlumeEvolutionConfig()
    w3 = SharedLifecycleWorld(
        minimal_hinged_bending_founder_25in(), seed=0, physics_dt=cfg3.make_rft_physics_config().dt,
        physics_config=cfg3.make_rft_physics_config(), resource_config=cfg3.make_evo_resource_config(),
        cost_config=cfg3.make_evo_cost_config(use_capability_cost=True), death_config=cfg3.make_evo_death_config(),
        separation_config=cfg3.separation_config, mutation_config=cfg3.mutation_config,
        structural_mutation_config=cfg3.structural_mutation_config, initial_energy=cfg3.evo_initial_energy,
        energy_max=cfg3.evo_energy_max, max_cells=cfg3.max_cells, max_control_intervals=200,
        bond_energy_transfer_rate=cfg3.evo_bond_energy_transfer_rate, environment_sensing=True,
        byproduct_sensing=True, tissue_bending=True, homogeneous_tissue=False, axial_only=False,
        profile_one_reproduce_enabled=False, interpreter_genome=InterpreterGenome.default(raw_size=15, include_reproduce=True),
        interpreter_slot_mutation_prob=0.01,
    )
    for _ in range(150): w3.step()
    max_bal_res = max(abs(float(rec.get("residual", 0.0))) for rec in w3.balance_history) if w3.balance_history else 0.0

    cfg5 = TactileCarryConfig()
    slots5 = InterpreterGenome.default()
    g5 = _neat_from_cppn(_part_a_adhered_tactile_cppn())
    res5 = evaluate_tactile_carry_candidate(g5, slots5, cfg5)
    sha5 = hashlib.sha256(json.dumps(res5, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

    # Isotropic forced-contact COM conservation check (quad_drag=0, bond_normal_drag=0, m=1.0)
    class _P:
        def __init__(self, cid, pos):
            self.id = cid
            self.position = np.array(pos, dtype=float)
            self.velocity = np.array([0.0, 0.0], dtype=float)
            self.radius = 0.5
            self.mass = 1.0
    iso_cfg = InertialPhysicsConfig(dt=0.005, drag=0.25, bond_normal_drag=0.0, quadratic_drag=0.0, repulsion_stiffness=150.0, max_overlap=0.45, max_cells=8)
    parts = [_P("c0", [0.0, 0.0]), _P("c1", [0.85, 0.05]), _P("c2", [1.7, -0.05]), _P("c3", [0.9, 0.85])]
    bonds = [PhysicalBond("c0", "c1"), PhysicalBond("c1", "c2")]
    hinges = [AngularHinge("c0", "c1", "c2", 0.0)]
    solver = InertialPhysicsSolver(bonds, config=iso_cfg, hinges=hinges)
    com0 = np.mean([p.position for p in parts], axis=0)
    for step_i in range(40):
        ang = 0.6 * math.sin(0.3 * step_i)
        solver.step_many(
            parts, {"c0": 0.2, "c1": -0.2, "c2": 0.15}, substeps=10,
            bend_commands={"c0": ang, "c1": -ang, "c2": ang},
            cell_bend_stiffness={"c0": 6.0, "c1": 8.0, "c2": 6.0, "c3": 0.0},
            cell_max_bend_angle={"c0": 0.5, "c1": 0.5, "c2": 0.5, "c3": 0.0},
        )
    com1 = np.mean([p.position for p in parts], axis=0)
    com_drift = float(np.hypot(*(com1 - com0)))
    return {
        "p1": p1, "v1": v1, "p2": p2, "v2": v2,
        "w3_max_balance_residual": max_bal_res,
        "w5_sha": sha5, "w5_score": res5.get("training_score"),
        "iso_com_drift": com_drift,
    }

s_py = run_state("0")
s_nb1 = run_state("1")
s_nb2 = run_state("1")
print(json.dumps({
    "w1_max_pos_diff": float(np.max(np.abs(s_py["p1"] - s_nb1["p1"]))),
    "w1_max_vel_diff": float(np.max(np.abs(s_py["v1"] - s_nb1["v1"]))),
    "w2_max_pos_diff": float(np.max(np.abs(s_py["p2"] - s_nb1["p2"]))),
    "w2_max_vel_diff": float(np.max(np.abs(s_py["v2"] - s_nb1["v2"]))),
    "w5_score_diff": abs(float(s_py["w5_score"]) - float(s_nb1["w5_score"])) if (s_py["w5_score"] is not None and s_nb1["w5_score"] is not None) else None,
    "w5_sha_exact_match": s_py["w5_sha"] == s_nb1["w5_sha"],
    "w5_numba_2run_self_deterministic": s_nb1["w5_sha"] == s_nb2["w5_sha"],
    "iso_forced_contact_com_drift_numba": s_nb1["iso_com_drift"],
    "iso_forced_contact_com_drift_pass_1e12": s_nb1["iso_com_drift"] <= 1e-12,
    "w3_balance_residual_numba": s_nb1["w3_max_balance_residual"],
    "w3_balance_residual_pass_1e10": s_nb1["w3_max_balance_residual"] <= 1e-10,
}))
"""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    for k in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
        env.pop(k, None)
    proc = subprocess.run(
        [sys.executable, "-c", diag_script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180.0,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    q = statistics.quantiles(values, n=4, method="inclusive")
    return float(q[2] - q[0])


def _summarize_samples(samples: list[float]) -> dict[str, float]:
    return {
        "n": len(samples),
        "median_s": float(statistics.median(samples)),
        "iqr_s": _iqr(samples),
        "min_s": float(min(samples)),
        "max_s": float(max(samples)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interleaved multi-arm benchmark comparing baseline rev vs candidate arms."
    )
    parser.add_argument(
        "--baseline-rev",
        default="c6b8c27",
        help="Git revision for unmodified baseline simulation/ (default: c6b8c27).",
    )
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=["W1", "W2", "W3", "W4", "W5"],
        default=["W1", "W2", "W3", "W4", "W5"],
        help="Workloads to benchmark (default: W1 W2 W3 W4 W5).",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARM_ENV_OVERRIDES.keys()),
        default=None,
        help=(
            "Explicit arms to benchmark (default: baseline candidate_py candidate_numba, "
            "or baseline [physics_only] candidate if --include-physics-only is set)."
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override sample count for all selected workloads (default: 7 for W1/W2/W4/W5, 9 for W3).",
    )
    parser.add_argument(
        "--include-physics-only",
        action="store_true",
        help="Include an interleaved physics-only attribution arm (Candidate physics + baseline cppn.py).",
    )
    parser.add_argument(
        "--allow-case-b-diff",
        action="store_true",
        help="Do not crash on SHA-256 mismatch; emit Case B diagnostics instead.",
    )
    parser.add_argument(
        "--case-b-diagnostics",
        action="store_true",
        help="Always run and record Case B numerical diff and conservation diagnostics.",
    )
    parser.add_argument(
        "--sample-timeout",
        type=float,
        default=120.0,
        help="Per-sample subprocess timeout in seconds (default: 120.0).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured benchmark JSON.",
    )
    # Internal worker flags
    parser.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_expected-sim-root", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker is not None:
        # Ensure sim_root precedes script directory and REPO_ROOT.
        expected_root = Path(args._expected_sim_root).resolve()
        if str(REPO_ROOT) not in sys.path:
            sys.path.append(str(REPO_ROOT))
        sys.path.insert(0, str(expected_root))
        result = _run_single_workload(args._worker)
        loaded_sim = Path(str(result["simulation_file"])).resolve()
        if not loaded_sim.is_relative_to(expected_root / "simulation"):
            raise RuntimeError(
                f"wrong simulation root loaded: {loaded_sim} (expected under {expected_root / 'simulation'})"
            )
        print(json.dumps(result))
        return 0

    import numpy as np

    if args.arms is not None:
        arms = list(args.arms)
    elif args.include_physics_only:
        arms = ["baseline", "physics_only", "candidate"]
    else:
        arms = ["baseline", "candidate_py", "candidate_numba"]

    head_sha = subprocess.run(
        ["git", "rev-parse", "--short", args.baseline_rev],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Warm up Numba disk cache once in parent before timing any Numba arm.
    warmup_info: dict[str, object] | None = None
    if any(a.startswith("candidate_numba") for a in arms):
        w_env = os.environ.copy()
        w_env["MPLBACKEND"] = "Agg"
        w_env["EVO_NUMBA"] = "1"
        for k in ("EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
            w_env.pop(k, None)
        w_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json; from simulation.physics._numba_kernels import warmup_numba_kernels; print(json.dumps(warmup_numba_kernels()))",
            ],
            cwd=REPO_ROOT,
            env=w_env,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=True,
        )
        warmup_info = json.loads(w_proc.stdout.strip().splitlines()[-1])

    report: dict[str, object] = {
        "baseline_rev": args.baseline_rev,
        "baseline_sha": head_sha,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "arms": arms,
        "warmup": warmup_info,
        "workloads": {},
    }

    any_sha_mismatch = False
    with tempfile.TemporaryDirectory(prefix="bench_physics_ab_") as td:
        tmp_path = Path(td)
        arm_roots: dict[str, Path] = {}
        if "baseline" in arms:
            baseline_root = tmp_path / "baseline"
            baseline_root.mkdir()
            _extract_git_simulation(args.baseline_rev, baseline_root)
            arm_roots["baseline"] = baseline_root
        if "physics_only" in arms:
            phys_only_root = tmp_path / "physics_only"
            phys_only_root.mkdir()
            _prepare_physics_only_root(args.baseline_rev, phys_only_root)
            arm_roots["physics_only"] = phys_only_root
        for a in arms:
            if a not in arm_roots:
                arm_roots[a] = REPO_ROOT

        print(
            f"[benchmark] baseline={head_sha} arms={arms} "
            f"python={platform.python_version()} numpy={np.__version__}",
            flush=True,
        )

        for wl in args.workloads:
            n_samples = args.samples if args.samples is not None else DEFAULT_SAMPLES[wl]
            print(
                f"\n=== {wl}: {WORKLOAD_DESCRIPTIONS[wl]} (n={n_samples}) ===",
                flush=True,
            )
            times: dict[str, list[float]] = {arm: [] for arm in arms}
            digests_by_arm: dict[str, dict[str, str]] = {}
            policies_by_arm: dict[str, str] = {}
            fast_counts_by_arm: dict[str, set[int]] = {arm: set() for arm in arms}
            numba_substeps_by_arm: dict[str, set[int]] = {arm: set() for arm in arms}
            python_substeps_by_arm: dict[str, set[int]] = {arm: set() for arm in arms}
            cppn_nb_by_arm: dict[str, set[int]] = {arm: set() for arm in arms}
            cppn_py_by_arm: dict[str, set[int]] = {arm: set() for arm in arms}

            for s_idx in range(n_samples):
                # Alternate order across samples to cancel thermal/load drift.
                order = list(arms) if (s_idx % 2 == 0) else list(reversed(arms))
                row_parts = []
                for arm in order:
                    rec = _run_arm_sample_subprocess(
                        workload=wl,
                        sim_root=arm_roots[arm],
                        timeout_seconds=args.sample_timeout,
                        env_overrides=ARM_ENV_OVERRIDES[arm],
                    )
                    t_s = float(rec["elapsed_seconds"])
                    times[arm].append(t_s)
                    policies_by_arm[arm] = str(rec["normal_drag_policy"])
                    fc = int(rec["fast_physics_intervals"])
                    exp_fc = int(rec["expected_fast_intervals"])
                    has_sm = bool(rec["has_step_many"])
                    nb_sub = int(rec["numba_physics_substeps"])
                    py_sub = int(rec["python_physics_substeps"])
                    c_nb = int(rec["cppn_numba_evals"])
                    c_py = int(rec["cppn_python_evals"])
                    p_steps = int(rec["physics_steps"])

                    fast_counts_by_arm[arm].add(fc)
                    numba_substeps_by_arm[arm].add(nb_sub)
                    python_substeps_by_arm[arm].add(py_sub)
                    cppn_nb_by_arm[arm].add(c_nb)
                    cppn_py_by_arm[arm].add(c_py)

                    if arm != "baseline" and exp_fc > 0 and fc != exp_fc:
                        raise AssertionError(
                            f"{wl} {arm}: expected _fast_physics_intervals=={exp_fc}, got {fc}"
                        )
                    if arm == "baseline":
                        if has_sm and exp_fc > 0 and fc != exp_fc:
                            raise AssertionError(
                                f"{wl} baseline (has_step_many=True): expected _fast_physics_intervals=={exp_fc}, got {fc}"
                            )
                        if not has_sm and fc != 0:
                            raise AssertionError(
                                f"{wl} baseline (has_step_many=False): unexpected _fast_physics_intervals=={fc}"
                            )
                    if arm in ("candidate_numba", "candidate_numba_physics"):
                        if nb_sub != p_steps or py_sub != 0:
                            raise AssertionError(
                                f"{wl} {arm}: expected numba_physics_substeps=={p_steps} and python==0, "
                                f"got numba={nb_sub}, python={py_sub}"
                            )
                    if arm == "candidate_numba" and wl in ("W1", "W2", "W3", "W5"):
                        if c_nb <= 0 or c_py != 0:
                            raise AssertionError(
                                f"{wl} {arm}: expected cppn_numba_evals>0 and cppn_python==0, "
                                f"got nb={c_nb}, py={c_py}"
                            )
                    if arm == "candidate_py":
                        if nb_sub != 0 or py_sub != p_steps or c_nb != 0:
                            raise AssertionError(
                                f"{wl} {arm}: expected pure Python execution, "
                                f"got nb_sub={nb_sub}, py_sub={py_sub}, cppn_nb={c_nb}"
                            )

                    dig = dict(rec["digests"])  # type: ignore[arg-type]
                    if arm not in digests_by_arm:
                        digests_by_arm[arm] = dig
                    elif digests_by_arm[arm] != dig:
                        raise AssertionError(
                            f"{wl} {arm}: non-deterministic digest between samples!"
                        )
                    row_parts.append(f"{arm}={t_s*1000:.2f}ms")
                print(f"  sample {s_idx + 1}/{n_samples}: " + ", ".join(row_parts), flush=True)

            # Verify SHA-256 parity across arms and pre-edit goldens.
            ref_arm = "baseline" if "baseline" in digests_by_arm else arms[0]
            ref_dig = digests_by_arm[ref_arm]
            parity_by_arm: dict[str, str] = {}
            for arm in arms:
                matched = digests_by_arm[arm] == ref_dig
                parity_by_arm[arm] = "EXACT_MATCH" if matched else "MISMATCH"
                if not matched:
                    any_sha_mismatch = True
                    if not args.allow_case_b_diff:
                        raise AssertionError(
                            f"{wl}: SHA-256 MISMATCH between {ref_arm} and {arm}!\n"
                            f"  {ref_arm}={ref_dig}\n  {arm}={digests_by_arm[arm]}"
                        )
            if wl in EXPECTED_HEAD_137481F_DIGESTS:
                if ref_dig != EXPECTED_HEAD_137481F_DIGESTS[wl]:
                    raise AssertionError(
                        f"{wl}: {ref_arm} digest differs from recorded HEAD 137481f golden!"
                    )
            if wl == "W5":
                if ref_dig.get("result_sha256") != EXPECTED_HEAD_C6B8C27_W5_SHA256:
                    raise AssertionError(
                        f"W5: {ref_arm} digest {ref_dig} differs from recorded c6b8c27 golden "
                        f"{EXPECTED_HEAD_C6B8C27_W5_SHA256}!"
                    )

            arm_stats = {arm: _summarize_samples(times[arm]) for arm in arms}
            all_exact = all(v == "EXACT_MATCH" for v in parity_by_arm.values())
            wl_entry: dict[str, object] = {
                "description": WORKLOAD_DESCRIPTIONS[wl],
                "samples": n_samples,
                "sha256_parity": "EXACT_MATCH" if all_exact else "CASE_B_DIFF",
                "parity_by_arm": parity_by_arm,
                "digests": ref_dig,
                "digests_by_arm": digests_by_arm,
                "normal_drag_policy": policies_by_arm,
                "fast_physics_intervals": {
                    arm: sorted(vals) for arm, vals in fast_counts_by_arm.items()
                },
                "numba_physics_substeps": {
                    arm: sorted(vals) for arm, vals in numba_substeps_by_arm.items()
                },
                "python_physics_substeps": {
                    arm: sorted(vals) for arm, vals in python_substeps_by_arm.items()
                },
                "cppn_numba_evals": {
                    arm: sorted(vals) for arm, vals in cppn_nb_by_arm.items()
                },
                "cppn_python_evals": {
                    arm: sorted(vals) for arm, vals in cppn_py_by_arm.items()
                },
                "raw_seconds": times,
                "stats": arm_stats,
            }

            if "baseline" in arms:
                for target_arm in ("candidate", "candidate_py", "candidate_numba", "candidate_numba_physics", "physics_only"):
                    if target_arm in arms:
                        paired = [a / b for a, b in zip(times["baseline"], times[target_arm])]
                        wl_entry[f"{target_arm}_vs_baseline"] = {
                            "ratio_of_medians": arm_stats["baseline"]["median_s"]
                            / arm_stats[target_arm]["median_s"],
                            "paired_ratio_median": float(statistics.median(paired)),
                            "paired_ratio_iqr": _iqr(paired),
                        }
            if "candidate_py" in arms and "candidate_numba" in arms:
                paired_nb_py = [
                    a / b for a, b in zip(times["candidate_py"], times["candidate_numba"])
                ]
                wl_entry["candidate_numba_vs_candidate_py"] = {
                    "ratio_of_medians": arm_stats["candidate_py"]["median_s"]
                    / arm_stats["candidate_numba"]["median_s"],
                    "paired_ratio_median": float(statistics.median(paired_nb_py)),
                    "paired_ratio_iqr": _iqr(paired_nb_py),
                }
            if args.include_physics_only and "physics_only" in arms and "candidate" in arms:
                paired_cppn = [
                    a / b for a, b in zip(times["physics_only"], times["candidate"])
                ]
                wl_entry["candidate_vs_physics_only"] = {
                    "ratio_of_medians": arm_stats["physics_only"]["median_s"]
                    / arm_stats["candidate"]["median_s"],
                    "paired_ratio_median": float(statistics.median(paired_cppn)),
                    "paired_ratio_iqr": _iqr(paired_cppn),
                }

            report["workloads"][wl] = wl_entry  # type: ignore[index]
            summary_parts = [f"parity={wl_entry['sha256_parity']}"]
            for arm in arms:
                st = arm_stats[arm]
                summary_parts.append(f"{arm}={st['median_s']*1000:.2f}ms(IQR {st['iqr_s']*1000:.2f}ms)")
            if "candidate_numba_vs_baseline" in wl_entry:
                nb_b = wl_entry["candidate_numba_vs_baseline"]
                summary_parts.append(
                    f"numba/base={nb_b['paired_ratio_median']:.2f}x(IQR {nb_b['paired_ratio_iqr']:.2f}x)"
                )
            elif "candidate_vs_baseline" in wl_entry:
                c_b = wl_entry["candidate_vs_baseline"]
                summary_parts.append(
                    f"cand/base={c_b['paired_ratio_median']:.2f}x(IQR {c_b['paired_ratio_iqr']:.2f}x)"
                )
            print(f"  -> {wl} " + " | ".join(summary_parts), flush=True)
            if "candidate_numba" in arms:
                print(
                    f"     counters(numba): phys_nb={sorted(numba_substeps_by_arm['candidate_numba'])}, "
                    f"phys_py={sorted(python_substeps_by_arm['candidate_numba'])}, "
                    f"cppn_nb={sorted(cppn_nb_by_arm['candidate_numba'])}, "
                    f"cppn_py={sorted(cppn_py_by_arm['candidate_numba'])}",
                    flush=True,
                )

    if args.case_b_diagnostics or any_sha_mismatch:
        print("\n=== Running Case B Numerical Diff & Conservation Diagnostics ===", flush=True)
        diag = _run_case_b_diagnostics()
        report["case_b_diagnostics"] = diag
        print("  " + json.dumps(diag, sort_keys=True), flush=True)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"\nSaved benchmark report to {args.json_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
