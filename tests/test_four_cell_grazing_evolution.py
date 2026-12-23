"""Tests for Step 3-D: 4-cell grazing-depletion movement-pressure evolution."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.shared_lifecycle.four_cell_grazing_evolution import (
    STEP3D_CONDITIONS,
    FourCellGrazingConfig,
    count_agents_with_min_hinges,
    evaluate_suite_acceptance,
    is_refuge_tile,
    make_refuge_grazing_regen_map,
    make_reproducing_four_cell_swimmer_reference,
    minimal_four_cell_bending_founder_genome,
    run_step3d_suite,
)
from experiments.shared_lifecycle.interpreter_ecology_evolution import (
    audit_interpreted_wiring,
    run_paired_interpreter_ablation,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import SharedLifecycleWorld

_DEFAULT_INTERP_15 = InterpreterGenome.default(raw_size=15, include_reproduce=True)


def test_minimal_four_cell_founder_develops_4cell_2hinge_all_stem_and_oscillates() -> None:
    cfg = FourCellGrazingConfig()
    founder = minimal_four_cell_bending_founder_genome()

    # Structural & interpreted wiring audit: 0 bend / profile / contraction wiring.
    audit = audit_interpreted_wiring(founder.to_dict(), _DEFAULT_INTERP_15.to_dict())
    assert audit["any_bend_active"] is False
    assert audit["any_profile_logits_active"] is False
    assert audit["profiles"]["0"]["contraction"]["active"] is False
    assert len(founder.connections) == 14

    # Isolated tank assay: exact 4-cell 2-hinge all-stem chain, zero RFT propulsion.
    ablation = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert ablation["status"] == "ok"
    assert ablation["expression_class"] == "identical_to_default"
    assert ablation["evolved_arm"]["final_cells"] == 4
    assert ablation["evolved_arm"]["rft_disp"] <= 1e-9
    assert ablation["evolved_arm"]["iso_disp"] <= 1e-9
    assert ablation["evolved_arm"]["mean_abs_bend_post"] == 0.0

    # Stationary development on the refuge-grazing map: exact 4-cell 2-hinge chain,
    # stationary tile breakdown (refuge=0.75, meadow=0.25, out_of_grid=0.0),
    # and oscillator state[0] changes sign at least twice in 60 intervals.
    world_no_repro = SharedLifecycleWorld(
        genome=founder.copy(),
        seed=0,
        physics_config=cfg.make_rft_physics_config(max_cells=16),
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=False,
        profile_one_reproduce_enabled=False,
        environment_sensing=True,
        bond_signaling=False,
        initial_energy=28.0,
        energy_max=28.0,
        max_cells=16,
        resource_config=cfg.make_evo_resource_config(),
        cost_config=cfg.make_evo_cost_config().__class__(
            maintenance_cost=0.025,
            contraction_cost_rate=0.01,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=1e9,
            bend_cost_rate=0.01,
        ),
        death_config=None,
        separation_config=cfg.separation_config,
        mutation_config=None,
        structural_mutation_config=None,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        interpreter_genome=_DEFAULT_INTERP_15,
        interpreter_slot_mutation_prob=0.0,
    )
    state0_trace: list[float] = []
    for step in range(60):
        world_no_repro.step()
        state0_trace.append(float(world_no_repro.cells[0].state[0]))
        if step == 9:
            assert len(world_no_repro.cells) == 4
            assert len(world_no_repro.physics_solver.hinges) == 2
            assert {c.profile for c in world_no_repro.cells} == {0}
            active_2h, topo_2h = count_agents_with_min_hinges(world_no_repro, min_hinges=2)
            assert active_2h == 1
            assert topo_2h == 1
            refuge_n = 0
            meadow_n = 0
            out_n = 0
            assert world_no_repro.resource_grid is not None
            for cell in world_no_repro.cells:
                idx = world_no_repro.resource_grid.tile_index(cell.position)
                if idx is None:
                    out_n += 1
                elif is_refuge_tile(
                    idx[0],
                    idx[1],
                    width=cfg.evo_width,
                    height=cfg.evo_height,
                    refuge_size=cfg.refuge_size,
                ):
                    refuge_n += 1
                else:
                    meadow_n += 1
            assert refuge_n / 4 == pytest.approx(0.75)
            assert meadow_n / 4 == pytest.approx(0.25)
            assert out_n == 0

    sign_changes = sum(
        1
        for a, b in zip(state0_trace[:-1], state0_trace[1:])
        if (a > 0.0 and b < 0.0) or (a < 0.0 and b > 0.0)
    )
    assert sign_changes >= 2

    # On the actual Step 3-D grazing ecology, reproduction must produce generation-1
    # daughters whose inherited (genome, interpreter) redevelops from a seed into an exact
    # 4-cell 2-hinge all-stem adult, and live descendants must also reach 4-cell 2-hinge adults.
    grazing_world = SharedLifecycleWorld(
        genome=founder.copy(),
        seed=0,
        physics_config=cfg.make_rft_physics_config(),
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=False,
        profile_one_reproduce_enabled=False,
        environment_sensing=True,
        bond_signaling=False,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        resource_config=cfg.make_evo_resource_config(),
        cost_config=cfg.make_evo_cost_config(),
        death_config=cfg.make_evo_death_config(),
        separation_config=cfg.separation_config,
        mutation_config=None,
        structural_mutation_config=None,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        interpreter_genome=_DEFAULT_INTERP_15,
        interpreter_slot_mutation_prob=0.0,
    )
    gen1_genome = None
    gen1_interp = None
    descendant_reached_4cell_2hinge = False
    for _ in range(100):
        grazing_world.step()
        cell_to_agent = {c.id: a.id for a in grazing_world.agents.values() for c in a.cells}
        hinges_by_agent: dict[str, int] = {}
        for h in grazing_world.physics_solver.hinges:
            aid = cell_to_agent.get(h.pivot)
            if aid is not None:
                hinges_by_agent[aid] = hinges_by_agent.get(aid, 0) + 1
        for agent in grazing_world.agents.values():
            if agent.generation == 1 and gen1_genome is None:
                gen1_genome = agent.genome.copy()
                gen1_interp = agent.interpreter_genome
            if (
                agent.generation >= 1
                and len(agent.cells) == 4
                and hinges_by_agent.get(agent.id, 0) == 2
                and {c.profile for c in agent.cells} == {0}
            ):
                descendant_reached_4cell_2hinge = True
        if gen1_genome is not None and descendant_reached_4cell_2hinge:
            break
    assert gen1_genome is not None
    assert gen1_interp is not None
    assert descendant_reached_4cell_2hinge is True

    gen1_redev = run_paired_interpreter_ablation(
        genome=gen1_genome,
        interpreter_genome=gen1_interp,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert gen1_redev["status"] == "ok"
    assert gen1_redev["evolved_arm"]["final_cells"] == 4
    assert gen1_redev["evolved_arm"]["rft_disp"] <= 1e-9


def test_refuge_grazing_map_and_config_validation() -> None:
    cfg = FourCellGrazingConfig()
    assert cfg.max_cells == 80
    assert cfg.make_rft_physics_config().max_cells == 80
    assert cfg.interpreter_slot_mutation_prob == pytest.approx(0.01)

    regen_map = make_refuge_grazing_regen_map(
        width=cfg.evo_width,
        height=cfg.evo_height,
        refuge_size=cfg.refuge_size,
        refuge_regen=cfg.evo_rich_regen,
        meadow_regen=cfg.evo_poor_regen,
    )
    assert len(regen_map) == 16
    assert all(len(row) == 16 for row in regen_map)
    refuge_count = 0
    for iy in range(cfg.evo_height):
        for ix in range(cfg.evo_width):
            in_refuge = is_refuge_tile(
                iy,
                ix,
                width=cfg.evo_width,
                height=cfg.evo_height,
                refuge_size=cfg.refuge_size,
            )
            if in_refuge:
                refuge_count += 1
                assert regen_map[iy][ix] == pytest.approx(cfg.evo_rich_regen)
            else:
                assert regen_map[iy][ix] == pytest.approx(cfg.evo_poor_regen)
    assert refuge_count == cfg.refuge_size * cfg.refuge_size == 36

    res_cfg = cfg.make_evo_resource_config()
    assert res_cfg.regen_maps is None
    assert res_cfg.regen_switch_interval is None
    assert res_cfg.regen_map is not None
    assert np.array_equal(np.asarray(res_cfg.regen_map), regen_map)

    with pytest.raises(ValueError, match="refuge_size"):
        FourCellGrazingConfig(refuge_size=0)
    with pytest.raises(ValueError, match="refuge_size"):
        FourCellGrazingConfig(refuge_size=17)
    with pytest.raises(ValueError, match="reference_seeds"):
        FourCellGrazingConfig(reference_seeds=())


def test_explicit_interpreter_wiring_ablation_expresses_bend() -> None:
    cfg = FourCellGrazingConfig()
    founder = minimal_four_cell_bending_founder_genome()
    rewired_interp = _DEFAULT_INTERP_15.with_profile_slots(0, bend=0)

    ablation = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=rewired_interp,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert ablation["status"] == "ok"
    assert ablation["expression_class"] == "tank_expressed"
    assert "P0.bend" in ablation["expressed_differing_slots"]
    assert ablation["default_arm"]["mean_abs_bend_post"] == 0.0
    assert ablation["evolved_arm"]["mean_abs_bend_post"] > 0.0


def test_reference_swimmer_tank_gate_and_all_stem_derivation() -> None:
    cfg = FourCellGrazingConfig()
    ref_stem = make_reproducing_four_cell_swimmer_reference(all_stem=True)
    ref_3t = make_reproducing_four_cell_swimmer_reference(all_stem=False)

    audit_stem = audit_interpreted_wiring(ref_stem.to_dict(), _DEFAULT_INTERP_15.to_dict())
    audit_3t = audit_interpreted_wiring(ref_3t.to_dict(), _DEFAULT_INTERP_15.to_dict())
    assert audit_stem["any_profile_logits_active"] is False
    assert audit_3t["any_profile_logits_active"] is True
    assert audit_stem["any_bend_active"] is True
    assert audit_3t["any_bend_active"] is True

    abl_stem = run_paired_interpreter_ablation(
        genome=ref_stem,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    abl_3t = run_paired_interpreter_ablation(
        genome=ref_3t,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    abl_3t_axial = run_paired_interpreter_ablation(
        genome=ref_3t,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=True,
    )

    assert abl_stem["status"] == "ok"
    assert abl_stem["evolved_arm"]["final_cells"] == 4
    assert abl_stem["evolved_arm"]["rft_disp"] > 0.30
    assert (abl_stem["evolved_arm"]["rft_disp"] - abl_stem["evolved_arm"]["iso_disp"]) > 0.30

    assert abl_3t["status"] == "ok"
    assert abl_3t["evolved_arm"]["final_cells"] == 4
    assert abl_3t["evolved_arm"]["rft_disp"] > 0.30
    assert (abl_3t["evolved_arm"]["rft_disp"] - abl_3t["evolved_arm"]["iso_disp"]) > 0.30
    assert abl_3t["evolved_arm"]["rft_disp"] > abl_stem["evolved_arm"]["rft_disp"]

    assert abl_3t_axial["status"] == "ok"
    assert abl_3t_axial["evolved_arm"]["rft_disp"] <= 1e-9


def test_per_agent_two_hinge_counter_distinguishes_two_one_hinge_agents() -> None:
    class _CellStub:
        def __init__(self, cid: str) -> None:
            self.id = cid

    class _AgentStub:
        def __init__(self, aid: str, cids: list[str]) -> None:
            self.id = aid
            self.cells = [_CellStub(c) for c in cids]

    class _HingeStub:
        def __init__(self, pivot: str) -> None:
            self.pivot = pivot

    class _BondStub:
        def __init__(self, a: str, b: str) -> None:
            self.first = a
            self.second = b

    class _SolverStub:
        def __init__(self, hinges: list[_HingeStub], bonds: list[_BondStub]) -> None:
            self.hinges = tuple(hinges)
            self.bonds = tuple(bonds)

    class _WorldStub:
        def __init__(
            self,
            agents: dict[str, _AgentStub],
            hinges: list[_HingeStub],
            bonds: list[_BondStub],
        ) -> None:
            self.agents = agents
            self.physics_solver = _SolverStub(hinges, bonds)

    # Two agents each with 1 hinge (total 2 hinges globally) -> 0 two-hinge agents.
    w_two_one = _WorldStub(
        agents={
            "a0": _AgentStub("a0", ["c0", "c1", "c2"]),
            "a1": _AgentStub("a1", ["c3", "c4", "c5"]),
        },
        hinges=[_HingeStub("c1"), _HingeStub("c4")],
        bonds=[
            _BondStub("c0", "c1"),
            _BondStub("c1", "c2"),
            _BondStub("c3", "c4"),
            _BondStub("c4", "c5"),
        ],
    )
    assert count_agents_with_min_hinges(w_two_one, min_hinges=2) == (0, 0)

    # One agent with 2 hinges (4-cell chain) -> 1 two-hinge agent (active & topological).
    w_one_two = _WorldStub(
        agents={"a0": _AgentStub("a0", ["c0", "c1", "c2", "c3"])},
        hinges=[_HingeStub("c1"), _HingeStub("c2")],
        bonds=[
            _BondStub("c0", "c1"),
            _BondStub("c1", "c2"),
            _BondStub("c2", "c3"),
        ],
    )
    assert count_agents_with_min_hinges(w_one_two, min_hinges=2) == (1, 1)

    # Same 4-cell chain under axial_only=True (0 active hinges, 2 topological hinges).
    w_axial = _WorldStub(
        agents={"a0": _AgentStub("a0", ["c0", "c1", "c2", "c3"])},
        hinges=[],
        bonds=[
            _BondStub("c0", "c1"),
            _BondStub("c1", "c2"),
            _BondStub("c2", "c3"),
        ],
    )
    assert count_agents_with_min_hinges(w_axial, min_hinges=2) == (0, 1)


def _clean_synthetic_suite(evolution_steps: int = 100) -> dict:
    def _clean_run(seed: int) -> dict:
        return {
            "seed": seed,
            "status": "completed",
            "completed_intervals": evolution_steps,
            "replay_exact_match": True,
            "non_stem_agent_births": 0,
            "max_resource_conservation_error": 1e-12,
            "max_cell_energy_conservation_error": 1e-12,
            "observation": {
                "status": "ok",
                "parity_exact": True,
            },
        }

    return {
        "config": {"evolution_steps": evolution_steps},
        "founder_ablation": {
            "status": "ok",
            "evolved_arm": {"rft_disp": 0.0, "iso_disp": 0.0},
        },
        "reference_gate": {
            "passed": True,
            "tank_passed": True,
            "ecology_passed": True,
            "runs": {
                "ref_all_stem_rft": [_clean_run(0)],
                "ref_all_stem_axial": [_clean_run(0)],
                "ref_3tissue_rft": [_clean_run(0)],
                "ref_3tissue_axial": [_clean_run(0)],
                "founder_stationary": [_clean_run(0)],
            },
        },
        "conditions": {
            c.name: {
                "runs": [_clean_run(0)],
                "ablation_summary": {
                    "ok_pairs": 2,
                    "max_iso_analytical_residual": 1e-15,
                },
            }
            for c in STEP3D_CONDITIONS
        },
    }


def test_evaluate_suite_acceptance_rejects_every_failure_mode() -> None:
    clean = _clean_synthetic_suite(evolution_steps=100)
    ok_res = evaluate_suite_acceptance(clean, require_replay=True)
    assert ok_res["passed"] is True
    assert ok_res["analytical_drift_status"] == "passed"
    assert ok_res["failures"] == []

    # 1. status == "failed" even if replay_exact_match is True
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["status"] = "failed"
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 2. timeout with replay_exact_match is None
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["replay_exact_match"] = None
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 3. short completed_intervals
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["completed_intervals"] = 99
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 4. observation parity False
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["observation"]["parity_exact"] = False
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 5. conservation error > 1e-9
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["max_resource_conservation_error"] = 1e-6
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 6. non-stem agent births > 0
    s = copy.deepcopy(clean)
    s["conditions"]["four_cell_coevolution"]["runs"][0]["non_stem_agent_births"] = 1
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 7. missing required key (no silent .get(..., 0))
    s = copy.deepcopy(clean)
    del s["conditions"]["four_cell_coevolution"]["runs"][0]["non_stem_agent_births"]
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 8. failed founder tank
    s = copy.deepcopy(clean)
    s["founder_ablation"]["status"] = "failed"
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 9. failed reference run
    s = copy.deepcopy(clean)
    s["reference_gate"]["runs"]["ref_all_stem_rft"][0]["status"] = "failed"
    assert evaluate_suite_acceptance(s, require_replay=True)["passed"] is False

    # 10. 0 ok_pairs must NOT vacuously pass analytical drift
    s = copy.deepcopy(clean)
    for cname in s["conditions"]:
        s["conditions"][cname]["ablation_summary"]["ok_pairs"] = 0
        s["conditions"][cname]["ablation_summary"]["max_iso_analytical_residual"] = 0.0
    zero_res = evaluate_suite_acceptance(s, require_replay=True)
    assert zero_res["analytical_drift_status"] == "not_evaluated"


def test_integration_timeout_failure_rejected_by_suite_acceptance(tmp_path: Path) -> None:
    cfg = FourCellGrazingConfig(
        evolution_steps=10,
        seeds=(0,),
        reference_seeds=(0,),
        timeout_seconds=1e-9,
    )
    summary = run_step3d_suite(
        cfg=cfg,
        out_dir=tmp_path / "timeout_suite",
        verify_replay=True,
        enforce_reference_eco_gate=False,
    )
    assert summary["acceptance"]["passed"] is False
    # Reference runs timed out, so observation pass was explicitly skipped (not zero-filled)
    first_ref = summary["reference_gate"]["runs"]["ref_all_stem_rft"][0]
    assert first_ref["status"] == "failed"
    assert first_ref["observation"]["status"] == "skipped_main_failed"


def test_step3d_short_smoke_all_three_conditions_and_artifacts(tmp_path: Path) -> None:
    cfg = FourCellGrazingConfig(
        evolution_steps=30,
        seeds=(0,),
        reference_seeds=(0,),
        timeout_seconds=120.0,
    )
    out_dir = tmp_path / "step3d_smoke"
    summary = run_step3d_suite(
        cfg=cfg,
        out_dir=out_dir,
        verify_replay=True,
        enforce_reference_eco_gate=False,
    )

    assert summary["reference_gate"]["tank_passed"] is True
    assert summary["acceptance"]["passed"] is True
    assert summary["founder_ablation"]["status"] == "ok"
    assert summary["founder_ablation"]["evolved_arm"]["rft_disp"] <= 1e-9

    # Extended provenance hashes must include bending_ecology.py and new module
    src_hashes = summary["provenance"]["source_hashes"]
    assert "experiments/shared_lifecycle/bending_ecology.py" in src_hashes
    assert "experiments/shared_lifecycle/four_cell_grazing_evolution.py" in src_hashes

    # All 3 conditions completed with exact replay and observation parity (snapshot + events)
    for cond in STEP3D_CONDITIONS:
        c_sum = summary["conditions"][cond.name]
        assert len(c_sum["runs"]) == 1
        run = c_sum["runs"][0]
        assert run["status"] == "completed"
        assert run["completed_intervals"] == 30
        assert run["replay_exact_match"] is True
        assert run["non_stem_agent_births"] == 0
        assert run["max_resource_conservation_error"] <= 1e-9
        assert run["max_cell_energy_conservation_error"] <= 1e-9
        obs = run["observation"]
        assert obs["status"] == "ok"
        assert obs["parity_exact"] is True
        assert obs["snapshot_parity_exact"] is True
        assert obs["events_parity_exact"] is True
        # 3-way tile partition sums to 1.0 when cells were alive
        if obs["total_cell_intervals"] > 0:
            total_frac = (
                obs["refuge_fraction"]
                + obs["meadow_fraction"]
                + obs["out_of_grid_fraction"]
            )
            assert total_frac == pytest.approx(1.0)

    # Required top-level artifacts exist and summary.json parses cleanly
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "four_cell_grazing_comparison.png").is_file()
    parsed = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert parsed["acceptance"]["passed"] is True
