"""Tests for Pillar 2 non-physics optimizations and Pillar 1 optional Numba JIT."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import pytest

import experiments.body_observation.parallel_trials as parallel_trials
from experiments.body_observation.neat_adhesion_evolution import (
    AdhesionArenaConfig,
    _build_handbuilt_warren_truss,
    _part_a_oscillator_drive_cppn,
    build_adhesion_physics_config,
)
from experiments.body_observation.neat_tactile_carry import (
    TactileCarryConfig,
    _neat_from_cppn,
    _part_a_adhered_tactile_cppn,
    evaluate_tactile_carry_candidate,
)
from experiments.shared_lifecycle.chemical_plume_evolution import (
    ChemicalPlumeEvolutionConfig,
    minimal_hinged_bending_founder_25in,
)
from simulation.bending_organism import (
    AdhesionConfig,
    BendingOrganismInterpreter,
    BendingOrganismWorld,
    hinges_for_new_birth,
)
import simulation.cppn as cppn_mod
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.fields import FieldChannel
from simulation.interpreter_genome import InterpreterGenome
import simulation.minimal_organism as minimal_mod
from simulation.minimal_organism import MinimalOrganismWorld
import simulation.physics._numba_kernels as nb_kernels
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)
from simulation.shared_lifecycle import SharedLifecycleWorld
import tests.test_physics_fastpath_and_parallel as fastpath_tests


@dataclass
class _P:
    id: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.5
    mass: float = 1.0


def _tiny_parallel_trial_worker(cfg: object, out_dir: Path) -> None:
    """Top-level picklable worker for testing parallel_trials backend_provenance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = nb_kernels.get_backend_provenance()
    (out_dir / "result.json").write_text(
        json.dumps({"cfg": cfg, "provenance": prov}, sort_keys=True),
        encoding="utf-8",
    )


def _clear_numba_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
        monkeypatch.delenv(var, raising=False)


def _sha256_json(obj: object) -> str:
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _world_bytes(world) -> bytes:
    chunks: list[bytes] = []
    for c in sorted(world.cells, key=lambda c: c.id):
        chunks.append(c.id.encode("utf-8"))
        chunks.append(np.asarray(c.position, dtype=np.float64).tobytes())
        chunks.append(np.asarray(c.velocity, dtype=np.float64).tobytes())
        chunks.append(np.asarray(c.state, dtype=np.float64).tobytes())
    return b"".join(chunks)


def _simple_bending_cppn(input_size: int = 18) -> CPPNGenome:
    out_ids = tuple(range(input_size, input_size + 12))
    nodes = tuple(NodeGene(nid, "identity", 0.0) for nid in out_ids)
    conns = (ConnectionGene(0, out_ids[0], 0.1),)
    return CPPNGenome(input_size, 12, nodes, conns, out_ids)


def _build_adhered_3cell_world() -> BendingOrganismWorld:
    phys = InertialPhysicsConfig(dt=0.01, max_cells=8)
    adh = AdhesionConfig(adhesion_radius=1.5, max_bond_degree=4)
    w = BendingOrganismWorld(
        _simple_bending_cppn(18),
        seed=0,
        physics_dt=0.01,
        max_cells=8,
        physics_config=phys,
        adhesion_config=adh,
    )
    c0 = w.cells[0]
    c0.position = np.array([0.0, 0.0], dtype=float)
    c0.state = np.array([0.1, -0.2, 0.3, -0.4], dtype=float)
    c1 = w._new_cell(1, (1.0, 0.2), (1.0, 0.0), 10.0, (0.0, 0.0), profile=0)
    c2 = w._new_cell(2, (0.3, 1.1), (0.0, 1.0), 10.0, (0.0, 0.0), profile=0)
    c1.state = np.array([0.5, 0.6, 0.7, 0.8], dtype=float)
    c2.state = np.array([-0.5, -0.6, -0.7, -0.8], dtype=float)
    w.cells = [c0, c1, c2]
    w.agent.cells = [c0, c1, c2]
    w._next_birth_order = 3
    bonds = [PhysicalBond(c0.id, c1.id), PhysicalBond(c0.id, c2.id)]
    w.physics_solver = InertialPhysicsSolver(bonds, config=phys, max_bond_degree=4)
    return w


class TestPillar2NonPhysicsOptimizations:
    def test_neighbor_cache_zeros_and_non_aliasing(self) -> None:
        w = _build_adhered_3cell_world()
        base, neighbors = w._base_inputs_and_neighbors(w.cells[0].id)
        assert base.shape == (18,)
        assert [c.id for c in neighbors] == [w.cells[1].id, w.cells[2].id]
        # Unused neighbor slots 2 and 3 (indices 10..13 and mask 16..17) must be exact 0.0
        assert np.array_equal(base[10:14], np.zeros(4, dtype=float))
        assert np.array_equal(base[14:18], np.array([1.0, 1.0, 0.0, 0.0]))
        # Mutating returned neighbor list must not corrupt cached map
        neighbors.clear()
        base2, neighbors2 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert [c.id for c in neighbors2] == [w.cells[1].id, w.cells[2].id]
        assert np.array_equal(base, base2)

    def test_neighbor_cache_invalidates_on_bonds_tuple_replacement(self) -> None:
        w = _build_adhered_3cell_world()
        base_before, n_before = w._base_inputs_and_neighbors(w.cells[0].id)
        assert len(n_before) == 2
        assert base_before[14] == 1.0 and base_before[15] == 1.0

        w.physics_solver.bonds = ()
        base_after, n_after = w._base_inputs_and_neighbors(w.cells[0].id)
        assert n_after == []
        assert np.array_equal(base_after[6:18], np.zeros(12, dtype=float))

    def test_neighbor_cache_invalidates_on_inplace_list_bonds_mutation(self) -> None:
        w = _build_adhered_3cell_world()
        bond_list = [PhysicalBond(w.cells[0].id, w.cells[1].id)]
        w.physics_solver.bonds = bond_list  # type: ignore[assignment]
        _, n1 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert [c.id for c in n1] == [w.cells[1].id]

        # In-place mutation of the exact same list object must invalidate cache.
        bond_list.append(PhysicalBond(w.cells[0].id, w.cells[2].id))
        base2, n2 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert [c.id for c in n2] == [w.cells[1].id, w.cells[2].id]
        assert np.array_equal(base2[14:18], np.array([1.0, 1.0, 0.0, 0.0]))

        bond_list.pop(0)
        base3, n3 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert [c.id for c in n3] == [w.cells[2].id]
        assert np.array_equal(base3[14:18], np.array([1.0, 0.0, 0.0, 0.0]))

    def test_neighbor_cache_invalidates_on_same_length_cells_swap(self) -> None:
        w = _build_adhered_3cell_world()
        base1, n1 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert len(n1) == 2
        assert base1[6] == pytest.approx(1.0)

        # Replace cell-000001 with a brand-new _BodyCell at the same list length.
        c1_new = w._new_cell(1, (2.5, -0.5), (1.0, 0.0), 10.0, (0.0, 0.0), profile=0)
        w.cells[1] = c1_new
        base2, n2 = w._base_inputs_and_neighbors(w.cells[0].id)
        assert n2[0] is c1_new
        assert base2[6] == pytest.approx(2.5)
        assert base2[7] == pytest.approx(-0.5)

    def test_neighbor_cache_invalidates_on_adhesion_bonds_swap(self) -> None:
        w = _build_adhered_3cell_world()
        # Query from cell-000002 (birth_order=2) connected to cell-000000 (bo=0)
        # and cell-000001 (bo=1): both bonds have max(bo)=2, so is_adhesion breaks tie!
        b20 = PhysicalBond(w.cells[2].id, w.cells[0].id)
        b21 = PhysicalBond(w.cells[2].id, w.cells[1].id)
        w.physics_solver = InertialPhysicsSolver(
            [b20, b21], config=w.physics_solver.config, max_bond_degree=4
        )
        w._adhesion_bonds = frozenset()
        _, n_no_adh = w._base_inputs_and_neighbors(w.cells[2].id)
        # Without adhesion: keys are (2, False, 0) < (2, False, 1) -> [c0, c1]
        assert [c.id for c in n_no_adh] == [w.cells[0].id, w.cells[1].id]

        # Mark b20 as adhesion: keys become (2, True, 0) > (2, False, 1) -> [c1, c0]!
        w._adhesion_bonds = frozenset({b20})
        _, n_with_adh = w._base_inputs_and_neighbors(w.cells[2].id)
        assert [c.id for c in n_with_adh] == [w.cells[1].id, w.cells[0].id]

    def test_field_sample_2d_scalars_byte_identical_to_sample(self) -> None:
        rng = np.random.default_rng(77)

        # Empty channel
        ch_empty = FieldChannel("empty", dim_space=2, sigma=4.0)
        v_s, gx_s, gy_s = ch_empty.sample_2d_scalars(1.25, -3.5)
        v_r, g_r = ch_empty.sample(np.array([1.25, -3.5]))
        assert (v_s, gx_s, gy_s) == (v_r, float(g_r[0]), float(g_r[1]))

        # Multi-source with positive/negative amounts and no cutoff
        ch_multi = FieldChannel("multi", dim_space=2, sigma=8.0, radius=None)
        for p, a in (
            ([8.0, 2.0], 1.0),
            ([-3.5, 4.25], -0.75),
            ([0.1, -9.8], 2.3),
            ([12.0, 0.0], 0.4),
        ):
            ch_multi.deposit(np.array(p, dtype=float), a)

        pts = rng.uniform(-25.0, 25.0, size=(500, 2))
        for pt in pts:
            v_r, g_r = ch_multi.sample(pt)
            v_s, gx_s, gy_s = ch_multi.sample_2d_scalars(float(pt[0]), float(pt[1]))
            assert v_s == v_r
            assert gx_s == float(g_r[0])
            assert gy_s == float(g_r[1])

        # Radius cutoff: inside, exact boundary, outside
        ch_cut = FieldChannel("cut", dim_space=2, sigma=3.0, radius=5.0)
        ch_cut.deposit(np.array([0.0, 0.0]), 1.5)
        ch_cut.deposit(np.array([3.0, 4.0]), -0.8)
        for pt in (
            np.array([0.0, 0.0]),
            np.array([3.0, 4.0]),
            np.array([5.0, 0.0]),
            np.array([5.000001, 0.0]),
            np.array([-4.0, -3.0]),
            *rng.uniform(-10.0, 10.0, size=(100, 2)),
        ):
            v_r, g_r = ch_cut.sample(pt)
            v_s, gx_s, gy_s = ch_cut.sample_2d_scalars(float(pt[0]), float(pt[1]))
            assert v_s == v_r
            assert gx_s == float(g_r[0])
            assert gy_s == float(g_r[1])

        # sigma <= 0 edge cases (r2 == 0 and r2 > 0)
        ch_zero_sig = FieldChannel("zsig", dim_space=2, sigma=0.0)
        ch_zero_sig.deposit(np.array([1.0, 2.0]), 2.0)
        for pt in (np.array([1.0, 2.0]), np.array([1.0, 2.1]), np.array([0.0, 0.0])):
            v_r, g_r = ch_zero_sig.sample(pt)
            v_s, gx_s, gy_s = ch_zero_sig.sample_2d_scalars(float(pt[0]), float(pt[1]))
            assert v_s == v_r
            assert gx_s == float(g_r[0])
            assert gy_s == float(g_r[1])

        # dim_space != 2 rejected explicitly
        ch_3d = FieldChannel("3d", dim_space=3, sigma=2.0)
        with pytest.raises(ValueError, match="dim_space == 2"):
            ch_3d.sample_2d_scalars(0.0, 0.0)

    def test_snapshot_adhesion_config_dict_non_aliasing(self) -> None:
        w = _build_adhered_3cell_world()
        snap1 = w.snapshot()
        assert snap1["adhesion_config"]["adhesion_radius"] == 1.5
        snap1["adhesion_config"]["adhesion_radius"] = 999.0
        snap1["adhesion_config"]["injected"] = True
        snap2 = w.snapshot()
        assert snap2["adhesion_config"]["adhesion_radius"] == 1.5
        assert "injected" not in snap2["adhesion_config"]

    def test_bending_interpreter_scalar_clamp_and_logits_non_aliasing(self) -> None:
        interp = BendingOrganismInterpreter(raw_size=12)
        for val in (-1.5, -1.0, -0.0, 0.0, 0.25, 1.0, 1.5):
            raw = np.zeros(12, dtype=float)
            raw[7] = val
            raw[11] = -val
            raw[8:11] = np.array([0.2, 0.4, 0.6], dtype=float)
            slots = interp.interpret(raw, profile=0)
            exp_c = float(np.clip(val, -1.0, 1.0))
            exp_b = float(np.clip(-val, -1.0, 1.0))
            assert math.copysign(1.0, slots["contraction"]) == math.copysign(1.0, exp_c)
            assert slots["contraction"] == exp_c
            assert math.copysign(1.0, slots["bend"]) == math.copysign(1.0, exp_b)
            assert slots["bend"] == exp_b
            # Mutating returned child_profile_logits must never mutate raw vector
            slots["child_profile_logits"][0] = 123.0
            assert raw[8] == 0.2


class TestPillar1NumbaDifferentialAndContracts:
    def test_w1_w2_w3_w4_w5_small_equivalents_bit_exact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)

        # W1 small equivalent: 6-cell hinged BendingOrganismWorld with field+signaling
        def run_w1(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            phys = InertialPhysicsConfig(
                dt=0.01, drag=0.20, bond_normal_drag=6.0, max_cells=8
            )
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
                NodeGene(37, "gaussian", 0.1),
            )
            conns = (
                ConnectionGene(0, 37, 0.5),
                ConnectionGene(18, 37, -0.4),
                ConnectionGene(37, 32, 0.6),
                ConnectionGene(37, 36, 0.7),
                ConnectionGene(2, 25, 0.5),
                ConnectionGene(19, 26, -0.5),
            )
            cppn = CPPNGenome(25, 12, nodes, conns, tuple(range(25, 37)))
            w = BendingOrganismWorld(
                cppn,
                seed=0,
                physics_dt=0.01,
                max_cells=8,
                physics_config=phys,
                homogeneous_mode=False,
                field_sensing=True,
                field_sigma=8.0,
                field_source=(6.0, 2.0),
                bond_signaling=True,
            )
            w._recorded_cell_profiles.clear()
            cells, bonds, hinges = [], [], []
            for k in range(6):
                c = w._new_cell(
                    k, (float(k), 0.0), (float(k), 0.0), 0.0, (0.0, 0.0), profile=k % 3
                )
                if k > 0:
                    cmap = {cell.id: cell for cell in cells}
                    cmap[c.id] = c
                    hinges.extend(hinges_for_new_birth(bonds, cmap, cells[-1].id, c))
                    bonds.append(PhysicalBond(cells[-1].id, c.id))
                cells.append(c)
            w.cells = list(cells)
            w.agent.cells = list(cells)
            w._next_birth_order = 6
            w.physics_solver = InertialPhysicsSolver(bonds, config=phys, hinges=hinges)
            w.last_completed_snapshot = w.snapshot()
            for _ in range(15):
                w.step()
            return w

        w1_py = run_w1("0")
        w1_nb = run_w1("1")
        assert _world_bytes(w1_py) == _world_bytes(w1_nb)
        assert _sha256_json(w1_py.snapshot()) == _sha256_json(w1_nb.snapshot())
        assert w1_nb._numba_physics_substeps == 150
        assert w1_nb._python_physics_substeps == 0
        assert w1_py._numba_physics_substeps == 0
        assert w1_py._python_physics_substeps == 150
        assert w1_nb.agent.genome._numba_eval_count == 15 * 6
        assert w1_nb.agent.genome._python_eval_count == 0

        # W2 small equivalent: 12-cell Warren truss
        def run_w2(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            cfg = AdhesionArenaConfig()
            phys = build_adhesion_physics_config(
                cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=16
            )
            adh = AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4)
            drive = _part_a_oscillator_drive_cppn(
                0.75, gain=1.5, amp_scale=1.08, opposite_by_y=True
            )
            w = _build_handbuilt_warren_truss(6, drive, phys, adh)
            for _ in range(8):
                w.step()
            return w

        w2_py = run_w2("0")
        w2_nb = run_w2("1")
        assert _world_bytes(w2_py) == _world_bytes(w2_nb)
        assert _sha256_json(w2_py.snapshot()) == _sha256_json(w2_nb.snapshot())
        assert w2_nb._numba_physics_substeps == 160
        assert w2_nb._python_physics_substeps == 0

        # W3 small equivalent: SharedLifecycleWorld with cell births (solver rebuild!)
        def run_w3(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            cfg = ChemicalPlumeEvolutionConfig()
            phys = cfg.make_rft_physics_config()
            interp = InterpreterGenome.default(raw_size=15, include_reproduce=True)
            w = SharedLifecycleWorld(
                minimal_hinged_bending_founder_25in(),
                seed=0,
                physics_dt=phys.dt,
                physics_config=phys,
                resource_config=cfg.make_evo_resource_config(),
                cost_config=cfg.make_evo_cost_config(use_capability_cost=True),
                death_config=cfg.make_evo_death_config(),
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                structural_mutation_config=cfg.structural_mutation_config,
                initial_energy=cfg.evo_initial_energy,
                energy_max=cfg.evo_energy_max,
                max_cells=cfg.max_cells,
                max_control_intervals=50,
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
            for _ in range(25):
                w.step()
            return w

        w3_py = run_w3("0")
        w3_nb = run_w3("1")
        assert _world_bytes(w3_py) == _world_bytes(w3_nb)
        assert _sha256_json(w3_py.snapshot()) == _sha256_json(w3_nb.snapshot())
        assert _sha256_json(w3_py.balance_history) == _sha256_json(w3_nb.balance_history)
        assert len(w3_nb.cells) > 1, "expected cell births to verify counter persistence across solver rebuilds"
        assert w3_nb._numba_physics_substeps == w3_nb.physics_steps > 0
        assert w3_nb._python_physics_substeps == 0

        # W4 small equivalent: direct solver.step(substeps=1) x 50
        def run_w4(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            ids = [f"cell-{i:06d}" for i in range(6)]
            bonds = [PhysicalBond(ids[i], ids[i + 1]) for i in range(5)]
            hinges = [AngularHinge(ids[i], ids[i + 1], ids[i + 2], 0.0) for i in range(4)]
            cfg = InertialPhysicsConfig(dt=0.01, drag=0.20, bond_normal_drag=6.0, max_cells=8)
            parts = [_P(ids[i], np.array([float(i), 0.0]), np.zeros(2)) for i in range(6)]
            solver = InertialPhysicsSolver(bonds, config=cfg, hinges=hinges)
            cmds = {cid: 0.25 * math.sin(0.6 * i) for i, cid in enumerate(ids)}
            bcmds = {cid: 0.45 * math.cos(0.5 * i) for i, cid in enumerate(ids)}
            bk = {cid: 6.0 for cid in ids}
            ba = {cid: 0.4 for cid in ids}
            for _ in range(50):
                solver.step(
                    parts,
                    cmds,
                    bend_commands=bcmds,
                    cell_bend_stiffness=bk,
                    cell_max_bend_angle=ba,
                )
            return solver, parts

        s4_py, p4_py = run_w4("0")
        s4_nb, p4_nb = run_w4("1")
        for a, b in zip(p4_py, p4_nb):
            assert np.array_equal(a.position, b.position)
            assert np.array_equal(a.velocity, b.velocity)
        assert s4_nb._numba_substeps_executed == 50
        assert s4_nb._python_substeps_executed == 0
        assert s4_py._numba_substeps_executed == 0
        assert s4_py._python_substeps_executed == 50

        # W5 small equivalent: shortened Slice 12 tactile carry candidate (settle=40, ep=25)
        def run_w5(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            cfg = TactileCarryConfig(
                growth_until_interval=35,
                settle_until_interval=40,
                episode_steps=25,
            )
            slots = InterpreterGenome.default()
            genome = _neat_from_cppn(_part_a_adhered_tactile_cppn())
            return evaluate_tactile_carry_candidate(genome, slots, cfg)

        r5_py = run_w5("0")
        r5_nb = run_w5("1")
        assert _sha256_json(r5_py) == _sha256_json(r5_nb)
        assert r5_nb["status"] == "eligible"

    @pytest.mark.parametrize(
        ("quad_drag", "normal_drag"),
        [(0.15, 0.0), (0.15, 6.0)],
    )
    def test_quadratic_and_combined_bond_normal_drag_bit_exact(
        self, monkeypatch: pytest.MonkeyPatch, quad_drag: float, normal_drag: float
    ) -> None:
        _clear_numba_env(monkeypatch)

        def run(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            ids = [f"c{i}" for i in range(5)]
            bonds = [PhysicalBond(ids[i], ids[i + 1]) for i in range(4)]
            hinges = [AngularHinge(ids[i], ids[i + 1], ids[i + 2], 0.1 * i) for i in range(3)]
            cfg = InertialPhysicsConfig(
                dt=0.01,
                drag=0.25,
                quadratic_drag=quad_drag,
                bond_normal_drag=normal_drag,
                max_cells=8,
            )
            parts = [
                _P(
                    ids[i],
                    np.array([float(i) * 0.96, 0.08 * math.sin(i)]),
                    np.array([0.4 * math.cos(i), -0.35 * math.sin(i + 1)]),
                    radius=0.5,
                    mass=1.0 + 0.15 * i,
                )
                for i in range(5)
            ]
            solver = InertialPhysicsSolver(bonds, config=cfg, hinges=hinges)
            diag = solver.step_many(
                parts,
                {cid: 0.2 * ((-1) ** i) for i, cid in enumerate(ids)},
                substeps=25,
                external_forces={"c0": [0.8, -0.4], "c4": [-0.3, 0.9]},
                bend_commands={cid: 0.3 * math.sin(i) for i, cid in enumerate(ids)},
                cell_bend_stiffness={cid: 5.0 + i for cid in ids for i in (1,)},
                cell_max_bend_angle={cid: 0.45 for cid in ids},
            )
            return solver, parts, diag

        s_py, p_py, d_py = run("0")
        s_nb, p_nb, d_nb = run("1")
        assert d_py == d_nb
        for a, b in zip(p_py, p_nb):
            assert np.array_equal(a.position, b.position)
            assert np.array_equal(a.velocity, b.velocity)
        assert s_nb._numba_substeps_executed == 25
        assert s_nb._python_substeps_executed == 0

    def test_overlapping_bonded_and_unbonded_prepopulated_unbonded_sum_20_substeps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)

        def run(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            cfg = InertialPhysicsConfig(
                dt=0.005,
                drag=0.20,
                bond_normal_drag=4.0,
                repulsion_stiffness=150.0,
                max_overlap=0.45,
                max_cells=8,
            )
            bonds = [PhysicalBond("c0", "c1"), PhysicalBond("c1", "c2")]
            parts = [
                _P("c0", np.array([0.0, 0.0]), np.array([0.1, 0.0])),
                _P("c1", np.array([0.88, 0.0]), np.array([0.0, 0.1])),
                _P("c2", np.array([1.76, 0.0]), np.array([-0.1, 0.0])),
                # Unbonded particle overlapping both c0 and c1
                _P("p0", np.array([0.44, 0.72]), np.array([0.0, -0.25]), radius=0.45),
            ]
            solver = InertialPhysicsSolver(bonds, config=cfg)
            pre = {
                "c0": np.array([0.125, -0.375], dtype=float),
                "p0": np.array([-0.5, 0.25], dtype=float),
            }
            diag = solver.step_many(
                parts,
                {"c0": 0.1, "c1": -0.1, "c2": 0.05},
                substeps=20,
                external_forces={"p0": [0.2, -0.6]},
                unbonded_force_sum=pre,
            )
            return solver, parts, diag, pre

        s_py, p_py, d_py, u_py = run("0")
        s_nb, p_nb, d_nb, u_nb = run("1")
        assert d_py == d_nb
        for a, b in zip(p_py, p_nb):
            assert np.array_equal(a.position, b.position)
            assert np.array_equal(a.velocity, b.velocity)
        assert set(u_py.keys()) == set(u_nb.keys())
        for cid in u_py:
            assert np.array_equal(u_py[cid], u_nb[cid])
        # Verify unbonded force actually accumulated on overlapping unbonded pair
        assert not np.array_equal(u_nb["p0"], np.array([-0.5, 0.25], dtype=float))
        assert s_nb._numba_substeps_executed == 20
        assert s_nb._python_substeps_executed == 0

    def test_mass_1e_minus_310_and_1e200_overflow_leave_particles_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)
        monkeypatch.setenv("EVO_NUMBA", "1")

        # 1. mass=1e-310 + external force (1e10, 0) -> nonfinite_calculation ("integration")
        p_tiny = [_P("a", np.array([0.25, -0.5]), np.array([0.1, 0.2]), mass=1e-310)]
        pos0 = p_tiny[0].position.copy()
        vel0 = p_tiny[0].velocity.copy()
        s_tiny = InertialPhysicsSolver(config=InertialPhysicsConfig(dt=0.01, max_cells=4))
        with pytest.raises(PhysicsFailure) as exc_tiny:
            s_tiny.step_many(p_tiny, substeps=3, external_forces={"a": (1e10, 0.0)})
        assert exc_tiny.value.reason == "nonfinite_calculation"
        assert exc_tiny.value.stage == "integration"
        assert np.array_equal(p_tiny[0].position, pos0)
        assert np.array_equal(p_tiny[0].velocity, vel0)
        assert s_tiny._numba_substeps_executed == 0
        assert s_tiny._python_substeps_executed == 1

        # 2. 1e200 intermediate distance-squared overflow
        p_big = [
            _P("a", np.array([0.0, 0.0]), np.zeros(2)),
            _P("b", np.array([1e200, 0.0]), np.zeros(2)),
        ]
        b0_pos = p_big[1].position.copy()
        cfg_big = InertialPhysicsConfig(
            dt=0.01, max_distance=1e300, max_speed=1e300, max_cells=4
        )
        s_big = InertialPhysicsSolver(config=cfg_big)
        with pytest.raises(PhysicsFailure) as exc_big:
            s_big.step_many(p_big, substeps=2)
        assert exc_big.value.reason == "nonfinite_calculation"
        assert exc_big.value.stage == "integration"
        assert np.array_equal(p_big[1].position, b0_pos)

    def test_multicell_limits_and_3cell_degenerate_hinge_exact_parity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)

        def compare_failure(builder):
            monkeypatch.setenv("EVO_NUMBA", "0")
            s_py, p_py, kw_py = builder()
            with pytest.raises(PhysicsFailure) as e_py:
                s_py.step_many(p_py, **kw_py)

            monkeypatch.setenv("EVO_NUMBA", "1")
            s_nb, p_nb, kw_nb = builder()
            with pytest.raises(PhysicsFailure) as e_nb:
                s_nb.step_many(p_nb, **kw_nb)

            assert e_nb.value.reason == e_py.value.reason
            assert e_nb.value.stage == e_py.value.stage
            assert e_nb.value.cell_ids == e_py.value.cell_ids
            assert np.array_equal(e_nb.value.positions, e_py.value.positions)
            assert np.array_equal(e_nb.value.velocities, e_py.value.velocities)
            for a, b in zip(p_py, p_nb):
                assert np.array_equal(a.position, b.position)
                assert np.array_equal(a.velocity, b.velocity)
            return e_nb.value

        # Multi-cell speed_limit (2 cells breach simultaneously on substep 2)
        def mk_speed():
            cfg = InertialPhysicsConfig(dt=0.01, drag=0.01, max_speed=1.0, max_cells=4)
            parts = [
                _P("a", np.array([0.0, 0.0]), np.array([0.85, 0.0])),
                _P("b", np.array([3.0, 0.0]), np.array([0.85, 0.0])),
                _P("c", np.array([6.0, 0.0]), np.array([0.10, 0.0])),
            ]
            return InertialPhysicsSolver(config=cfg), parts, {
                "substeps": 5,
                "external_forces": {"a": (10.0, 0.0), "b": (10.0, 0.0)},
            }

        exc = compare_failure(mk_speed)
        assert exc.reason == "speed_limit" and exc.cell_ids == ("a", "b")

        # Multi-cell distance_limit
        def mk_dist():
            cfg = InertialPhysicsConfig(dt=0.01, drag=0.01, max_distance=2.0, max_cells=4)
            parts = [
                _P("a", np.array([1.96, 0.0]), np.array([5.0, 0.0])),
                _P("b", np.array([-1.96, 0.0]), np.array([-5.0, 0.0])),
                _P("c", np.array([0.0, 0.0]), np.array([0.0, 0.0])),
            ]
            return InertialPhysicsSolver(config=cfg), parts, {"substeps": 5}

        exc = compare_failure(mk_dist)
        assert exc.reason == "distance_limit" and exc.cell_ids == ("a", "b")

        # Multi-cell drag_stability_limit
        def mk_drag():
            cfg = InertialPhysicsConfig(
                dt=0.01, drag=0.2, quadratic_drag=50.0, max_speed=10.0, max_cells=4
            )
            parts = [
                _P("a", np.array([0.0, 0.0]), np.array([2.1, 0.0])),
                _P("b", np.array([3.0, 0.0]), np.array([0.1, 0.0])),
                _P("c", np.array([6.0, 0.0]), np.array([2.2, 0.0])),
            ]
            return InertialPhysicsSolver(config=cfg), parts, {"substeps": 3}

        exc = compare_failure(mk_drag)
        assert exc.reason == "drag_stability_limit" and exc.cell_ids == ("a", "c")

        # 3-cell degenerate_hinge (even when kh == 0.0!)
        def mk_hinge():
            cfg = InertialPhysicsConfig(
                dt=0.01, drag=1e-9, repulsion_stiffness=1e-9, max_overlap=0.9999999, max_cells=4
            )
            bonds = [PhysicalBond("a", "b"), PhysicalBond("b", "c")]
            hinges = [AngularHinge("a", "b", "c", 0.0)]
            parts = [
                _P("a", np.array([0.0, 0.0]), np.zeros(2)),
                _P("b", np.array([5e-7, 0.0]), np.zeros(2)),
                _P("c", np.array([1.0, 0.0]), np.zeros(2)),
            ]
            return InertialPhysicsSolver(bonds, config=cfg, hinges=hinges), parts, {
                "substeps": 2,
                "cell_bend_stiffness": {"a": 0.0, "b": 0.0, "c": 0.0},
            }

        exc = compare_failure(mk_hinge)
        assert exc.reason == "degenerate_hinge" and exc.cell_ids == ("a", "b", "c")

    def test_5_substep_mid_interval_timeout_byte_exact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)

        def run(mode: str):
            monkeypatch.setenv("EVO_NUMBA", mode)
            cfg = InertialPhysicsConfig(dt=0.01, drag=0.2, bond_normal_drag=4.0, max_cells=8)
            w = fastpath_tests._make_failure_world(
                "bending",
                cfg,
                [((0.0, 0.0), (0.6, 0.1)), ((1.0, 0.0), (-0.4, -0.2))],
                [(0, 1)],
            )
            counter = {"n": 0}

            def fake_mono():
                counter["n"] += 1
                # Call 1 = before control/substep 0; calls 2..6 = substeps 0..4; call 7 = substep 5!
                return 10.0 if counter["n"] >= 7 else 0.0

            monkeypatch.setattr(minimal_mod.time, "monotonic", fake_mono)
            with pytest.raises(TimeoutError):
                w.step(deadline=1.0)
            return w

        w_py = run("0")
        w_nb = run("1")
        assert w_py.physics_steps == 5
        assert w_nb.physics_steps == 5
        assert w_nb._numba_physics_substeps == 5
        assert w_nb._python_physics_substeps == 0
        assert _world_bytes(w_py) == _world_bytes(w_nb)
        assert _sha256_json(w_py.snapshot()) == _sha256_json(w_nb.snapshot())

    @pytest.mark.parametrize(
        "case_key", sorted(fastpath_tests._HEAD_137481F_FAILURE_GOLDENS.keys())
    )
    def test_all_60_mid_interval_failure_modes_numba_parity(
        self, case_key: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)
        monkeypatch.setenv("EVO_NUMBA", "1")
        # Runs the exact 60 golden failure modes (comparing reason, stage, cell_ids,
        # exc.positions, exc.velocities, committed state, snapshot, events against 137481f).
        fastpath_tests.test_world_mid_interval_failure_parity_against_head_137481f_goldens(
            case_key, monkeypatch
        )

    def test_cppn_4_activations_nonfinite_node_id_and_pickle_roundtrip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _clear_numba_env(monkeypatch)
        nodes = (
            NodeGene(3, "identity", 0.1),
            NodeGene(4, "tanh", -0.2),
            NodeGene(5, "sin", 0.3),
            NodeGene(6, "gaussian", -0.15),
        )
        conns = (
            ConnectionGene(0, 3, 0.7),
            ConnectionGene(1, 3, -0.4),
            ConnectionGene(3, 4, 1.2),
            ConnectionGene(2, 5, 2.5),
            ConnectionGene(4, 5, -0.8),
            ConnectionGene(5, 6, 1.5),
            ConnectionGene(0, 6, -0.5),
        )
        g = CPPNGenome(3, 4, nodes, conns, (3, 4, 5, 6))
        rng = np.random.default_rng(42)

        for _ in range(25):
            inp = rng.uniform(-5.0, 5.0, size=3)
            monkeypatch.setenv("EVO_NUMBA", "0")
            out_py = g.activate(inp)
            monkeypatch.setenv("EVO_NUMBA", "1")
            out_nb = g.activate(inp)
            assert np.array_equal(out_py, out_nb)

        assert g._numba_eval_count == 25
        assert g._python_eval_count == 25

        # Pickle roundtrip preserves CSR arrays and produces identical Numba results
        g_unpickled = pickle.loads(pickle.dumps(g))
        monkeypatch.setenv("EVO_NUMBA", "1")
        inp = np.array([0.75, -1.25, 2.5], dtype=np.float64)
        assert np.array_equal(g.activate(inp), g_unpickled.activate(inp))
        assert g_unpickled == g
        assert hash(g_unpickled) == hash(g)

        # Non-finite input -> ValueError
        with pytest.raises(ValueError, match="finite float64"):
            g.activate(np.array([0.0, float("nan"), 0.0], dtype=np.float64))

        # Non-finite weighted sum -> exact node-ID FloatingPointError via Python fallback
        g_over = CPPNGenome(
            1,
            1,
            (NodeGene(42, "tanh", 0.0),),
            (ConnectionGene(0, 42, 1e308),),
            (42,),
        )
        monkeypatch.setenv("EVO_NUMBA", "1")
        with pytest.raises(FloatingPointError, match="non-finite weighted sum at node 42"):
            g_over.activate(np.array([10.0], dtype=np.float64))
        assert g_over._numba_eval_count == 0
        assert g_over._python_eval_count == 1

    def test_lazy_import_fail_closed_env_precedence_and_version_mismatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])

        # 1. Fresh subprocess with EVO_NUMBA=0 MUST NEVER import numba
        env_off = os.environ.copy()
        env_off["MPLBACKEND"] = "Agg"
        for k in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
            env_off.pop(k, None)
        env_off["EVO_NUMBA"] = "0"
        code_off = (
            "import sys, numpy as np\n"
            "from simulation.physics.inertial import InertialPhysicsSolver, InertialPhysicsConfig\n"
            "from simulation.cppn import CPPNGenome, NodeGene, ConnectionGene\n"
            "class P:\n"
            "    def __init__(self):\n"
            "        self.id = 'a'\n"
            "        self.position = np.zeros(2)\n"
            "        self.velocity = np.zeros(2)\n"
            "        self.radius = 0.5\n"
            "        self.mass = 1.0\n"
            "InertialPhysicsSolver(config=InertialPhysicsConfig()).step_many([P()], substeps=2)\n"
            "CPPNGenome(1, 1, (NodeGene(1, 'tanh', 0.0),), (ConnectionGene(0, 1, 1.0),), (1,)).activate([0.5])\n"
            "from simulation.physics._numba_kernels import get_backend_provenance\n"
            "prov = get_backend_provenance()\n"
            "assert prov['effective_physics_backend'] == 'python'\n"
            "assert prov['effective_cppn_backend'] == 'python'\n"
            "assert 'numba' not in sys.modules, f'numba unexpectedly imported: {sys.modules[\"numba\"]}'\n"
            "print('OK_LAZY')\n"
        )
        p_off = subprocess.run(
            [sys.executable, "-c", code_off],
            cwd=repo_root,
            env=env_off,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=True,
        )
        assert "OK_LAZY" in p_off.stdout

        # 2. Fresh subprocess with explicit EVO_NUMBA=1 and blocked numba MUST raise RuntimeError
        env_on = os.environ.copy()
        env_on["MPLBACKEND"] = "Agg"
        for k in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
            env_on.pop(k, None)
        env_on["EVO_NUMBA"] = "1"
        code_fail = (
            "import sys\n"
            "sys.modules['numba'] = None\n"
            "from simulation.physics._numba_kernels import get_physics_kernels\n"
            "try:\n"
            "    get_physics_kernels()\n"
            "except RuntimeError as e:\n"
            "    print('OK_FAIL_CLOSED:', e)\n"
            "else:\n"
            "    raise SystemExit('expected RuntimeError')\n"
        )
        p_fail = subprocess.run(
            [sys.executable, "-c", code_fail],
            cwd=repo_root,
            env=env_on,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=True,
        )
        assert "OK_FAIL_CLOSED:" in p_fail.stdout

        # 3. Default-ON on pinned runtime + env precedence
        _clear_numba_env(monkeypatch)
        prov_def = nb_kernels.get_backend_provenance()
        assert prov_def["effective_physics_backend"] == "numba"
        assert prov_def["effective_cppn_backend"] == "numba"
        assert prov_def["physics_toggle_source"] == "default"
        assert prov_def["cppn_toggle_source"] == "default"

        monkeypatch.setenv("EVO_NUMBA", "1")
        monkeypatch.setenv("EVO_NUMBA_PHYSICS", "0")
        prov = nb_kernels.get_backend_provenance()
        assert prov["effective_physics_backend"] == "python"
        assert prov["effective_cppn_backend"] == "numba"

        monkeypatch.setenv("EVO_NUMBA", "0")
        monkeypatch.setenv("EVO_NUMBA_PHYSICS", "1")
        monkeypatch.setenv("EVO_NUMBA_CPPN", "0")
        prov2 = nb_kernels.get_backend_provenance()
        assert prov2["effective_physics_backend"] == "numba"
        assert prov2["effective_cppn_backend"] == "python"

        # Invalid env value raises ValueError explicitly
        monkeypatch.setenv("EVO_NUMBA", "invalid_flag")
        monkeypatch.delenv("EVO_NUMBA_PHYSICS", raising=False)
        with pytest.raises(ValueError, match="Invalid boolean value"):
            nb_kernels.get_backend_provenance()

        # 4. Default-ON version mismatch falls back gracefully to pure Python
        _clear_numba_env(monkeypatch)
        monkeypatch.setattr(nb_kernels, "_DEFAULT_NUMBA_PHYSICS", True)
        monkeypatch.setattr(nb_kernels, "_COMPILED_PHYSICS_KERNELS", None)
        monkeypatch.setattr(nb_kernels, "_PINNED_VERSIONS", ("99.0.0", "99.0.0", "99.0.0"))
        monkeypatch.setattr(nb_kernels, "_DEFAULT_FALLBACK_REASON", None)
        monkeypatch.setattr(nb_kernels, "_DEFAULT_FALLBACK_WARNED", False)
        with pytest.warns(RuntimeWarning, match="version mismatch"):
            assert nb_kernels.get_physics_kernels() is None
        assert nb_kernels._DEFAULT_FALLBACK_REASON is not None
        assert "version mismatch" in nb_kernels._DEFAULT_FALLBACK_REASON

    def test_fresh_subprocess_warmup_zero_recompilation(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        for k in ("EVO_NUMBA", "EVO_NUMBA_PHYSICS", "EVO_NUMBA_CPPN"):
            env.pop(k, None)
        env["EVO_NUMBA"] = "1"
        code = (
            "import json, numpy as np\n"
            "from simulation.physics._numba_kernels import warmup_numba_kernels, get_physics_kernels, get_cppn_kernel\n"
            "from simulation.physics.inertial import InertialPhysicsSolver, InertialPhysicsConfig, PhysicalBond, AngularHinge\n"
            "from simulation.cppn import CPPNGenome, NodeGene, ConnectionGene\n"
            "prov = warmup_numba_kernels()\n"
            "inspect_jit, step_jit = get_physics_kernels()\n"
            "cppn_jit = get_cppn_kernel()\n"
            "s0 = (len(inspect_jit.signatures), len(step_jit.signatures), len(cppn_jit.signatures))\n"
            "class P:\n"
            "  def __init__(self, cid, x): self.id=cid; self.position=np.array([x, 0.0]); self.velocity=np.zeros(2); self.radius=0.5; self.mass=1.0\n"
            "# Production variant A: no bonds, no hinges, no ext, record_unbonded=False\n"
            "InertialPhysicsSolver(config=InertialPhysicsConfig()).step_many([P('a', 0.0), P('b', 0.9)], substeps=3)\n"
            "# Production variant B: bonds + hinges + ext + record_unbonded=True\n"
            "s_b = InertialPhysicsSolver([PhysicalBond('a','b'), PhysicalBond('b','c')], config=InertialPhysicsConfig(bond_normal_drag=4.0), hinges=[AngularHinge('a','b','c',0.0)])\n"
            "unb = {}\n"
            "s_b.step_many([P('a',0.0), P('b',0.95), P('c',1.9)], {'a':0.1}, substeps=3, external_forces={'a':[0.2,0.0]}, bend_commands={'b':0.3}, cell_bend_stiffness={'a':5.0,'b':5.0,'c':5.0}, cell_max_bend_angle={'a':0.4,'b':0.4,'c':0.4}, unbonded_force_sum=unb)\n"
            "# Production variant C: CPPN with and without edges\n"
            "CPPNGenome(2, 1, (NodeGene(2, 'tanh', 0.0),), (), (2,)).activate(np.array([0.1, 0.2]))\n"
            "CPPNGenome(2, 2, (NodeGene(2, 'sin', 0.1), NodeGene(3, 'gaussian', -0.1)), (ConnectionGene(0,2,0.5), ConnectionGene(2,3,0.4)), (2,3)).activate(np.array([0.1, 0.2]))\n"
            "s1 = (len(inspect_jit.signatures), len(step_jit.signatures), len(cppn_jit.signatures))\n"
            "print(json.dumps({'before': s0, 'after': s1, 'warmup_sigs': prov['compiled_signatures']}))\n"
            "assert s0 == (1, 1, 1) and s1 == (1, 1, 1), f'recompilation detected: {s0} -> {s1}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=90.0,
            check=True,
        )
        rec = json.loads(proc.stdout.strip().splitlines()[-1])
        assert rec["before"] == [1, 1, 1]
        assert rec["after"] == [1, 1, 1]

    @pytest.mark.parametrize("max_workers", [1, 2])
    def test_parallel_trials_records_backend_provenance_in_suite_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int
    ) -> None:
        _clear_numba_env(monkeypatch)
        monkeypatch.setenv("EVO_NUMBA_PHYSICS", "1")
        monkeypatch.setenv("EVO_NUMBA_CPPN", "0")

        tasks = [
            parallel_trials.SuiteTrialTask(
                label=f"trial_{i}",
                out_dir=tmp_path / f"trial_{i}",
                config={"idx": i},
                template_trial_timeout=20.0,
            )
            for i in range(max_workers)
        ]
        manifest: dict[str, object] = {
            "status": "running",
            "completed_trials": 0,
            "total_trials": len(tasks),
            "active_trial": None,
            "active_trials": [],
            "elapsed_seconds": 0.0,
            "failure": None,
        }
        manifest_path = tmp_path / "suite.json"
        parallel_trials.run_suite_trials(
            tasks=tasks,
            worker_module=__name__,
            worker_func="_tiny_parallel_trial_worker",
            manifest=manifest,
            manifest_path=manifest_path,
            suite_started_perf=time.perf_counter(),
            suite_timeout_seconds=45.0,
            max_workers=max_workers,
        )
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        prov = saved["backend_provenance"]
        assert prov["effective_physics_backend"] == "numba"
        assert prov["effective_cppn_backend"] == "python"
        assert prov["evo_numba_physics_env"] == "1"
        assert prov["evo_numba_cppn_env"] == "0"
        assert prov["numba_version"] == "0.68.1"
        assert prov["llvmlite_version"] == "0.50.0"
        assert len(prov["numba_kernels_sha256"]) == 64
        for i in range(max_workers):
            child = json.loads((tmp_path / f"trial_{i}" / "result.json").read_text(encoding="utf-8"))
            assert child["provenance"]["effective_physics_backend"] == "numba"
            assert child["provenance"]["effective_cppn_backend"] == "python"

