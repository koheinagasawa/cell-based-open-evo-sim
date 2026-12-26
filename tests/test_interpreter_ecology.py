"""Deterministic tests for Step 3-C: InterpreterGenome in SharedLifecycleWorld."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.shared_lifecycle.bending_ecology_evolution import (
    BendingEvolutionConfig,
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.interpreter_ecology_evolution import (
    InterpreterEvolutionConfig,
    audit_interpreted_wiring,
    run_paired_interpreter_ablation,
    run_step3c_suite,
)
from simulation.cppn import CPPNGenome
from simulation.interpreter_genome import InterpreterGenome
from simulation.shared_lifecycle import (
    SharedLifecycleWorld,
    _build_tissue_bending_interpreter,
)

# Pre-change golden digests captured on 30 intervals of SharedLifecycleWorld(tissue_bending=True, seed=7)
# before adding InterpreterGenome support.
_PRE_CHANGE_SNAP_DIGEST = (
    "ec863c7d972ba875732e19387ccd3bf609eeab4c12380dec557943914323003f"
)
_PRE_CHANGE_EV_DIGEST = (
    "150936daf21e93f433f51f5c1896323583aea591f5badce0f27d54c23c73077e"
)
_PRE_CHANGE_LIN_DIGEST = (
    "c6589cbffdad5448362dbec35dc8e79c29b42328a0d8316a3e9c22d792869ebc"
)


def _canonical_sha256(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _strip_interpreter_keys(obj: object) -> object:
    if isinstance(obj, dict):
        return {
            k: _strip_interpreter_keys(v)
            for k, v in obj.items()
            if not k.startswith("interpreter_")
        }
    if isinstance(obj, list):
        return [_strip_interpreter_keys(x) for x in obj]
    return obj


def _make_step3b_world(
    *,
    seed: int = 7,
    include_interpreter_kwargs: bool = False,
    interpreter_genome: InterpreterGenome | None = None,
    interpreter_slot_mutation_prob: float = 0.0,
    second_genome: CPPNGenome | None = None,
    founder_positions: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> SharedLifecycleWorld:
    cfg = BendingEvolutionConfig()
    phys_cfg = cfg.make_rft_physics_config()
    kwargs: dict[str, object] = {
        "seed": seed,
        "physics_dt": phys_cfg.dt,
        "physics_config": phys_cfg,
        "tissue_bending": True,
        "profile_one_reproduce_enabled": False,
        "environment_sensing": True,
        "bond_signaling": False,
        "initial_energy": cfg.evo_initial_energy,
        "energy_max": cfg.evo_energy_max,
        "max_cells": cfg.max_cells,
        "resource_config": cfg.make_evo_resource_config(),
        "cost_config": cfg.make_evo_cost_config(),
        "death_config": cfg.make_evo_death_config(),
        "separation_config": cfg.separation_config,
        "mutation_config": cfg.mutation_config,
        "structural_mutation_config": cfg.structural_mutation_config,
        "bond_energy_transfer_rate": cfg.evo_bond_energy_transfer_rate,
        "second_genome": second_genome,
        "founder_positions": founder_positions,
    }
    if include_interpreter_kwargs:
        kwargs["interpreter_genome"] = interpreter_genome
        kwargs["interpreter_slot_mutation_prob"] = interpreter_slot_mutation_prob
    return SharedLifecycleWorld(minimal_hinged_bending_founder_genome(), **kwargs)


def test_inactive_parity_golden_and_default_interpreter_trajectory_parity():
    # Slot-definition metadata parity: None vs default(raw_size=15, include_reproduce=True)
    interp_none = _build_tissue_bending_interpreter(None)
    interp_def = _build_tissue_bending_interpreter(
        InterpreterGenome.default(raw_size=15, include_reproduce=True)
    )
    assert interp_none.to_metadata() == interp_def.to_metadata()

    # Test A: omitted kwargs vs explicit (None, 0.0) both match pre-change golden digests bit-for-bit
    # and emit zero interpreter_* keys.
    w_omitted = _make_step3b_world(seed=7, include_interpreter_kwargs=False)
    w_explicit = _make_step3b_world(
        seed=7,
        include_interpreter_kwargs=True,
        interpreter_genome=None,
        interpreter_slot_mutation_prob=0.0,
    )
    # Test B: active default InterpreterGenome with slot_mutation_prob=0.0 produces identical trajectory
    w_default = _make_step3b_world(
        seed=7,
        include_interpreter_kwargs=True,
        interpreter_genome=InterpreterGenome.default(raw_size=15, include_reproduce=True),
        interpreter_slot_mutation_prob=0.0,
    )
    assert w_omitted.root_agent.interpreter_genome is None
    assert w_explicit.root_agent.interpreter_genome is None
    assert w_default.root_agent.interpreter_genome == InterpreterGenome.default(
        raw_size=15, include_reproduce=True
    )

    for _ in range(30):
        w_omitted.step()
        w_explicit.step()
        w_default.step()

    snap_omitted = w_omitted.snapshot()
    snap_explicit = w_explicit.snapshot()
    assert snap_omitted == snap_explicit
    assert w_omitted.events == w_explicit.events
    assert w_omitted.agent_lineage == w_explicit.agent_lineage
    assert _canonical_sha256(snap_omitted) == _PRE_CHANGE_SNAP_DIGEST
    assert _canonical_sha256(w_omitted.events) == _PRE_CHANGE_EV_DIGEST
    assert _canonical_sha256(w_omitted.agent_lineage) == _PRE_CHANGE_LIN_DIGEST
    assert "interpreter_slot_mutation_prob" not in snap_omitted
    for entry in w_omitted.agent_lineage:
        assert not any(k.startswith("interpreter_") for k in entry)

    # Test B: after stripping interpreter_* keys, active default matches inactive bit-for-bit:
    snap_def = w_default.snapshot()
    assert "interpreter_slot_mutation_prob" in snap_def
    assert _strip_interpreter_keys(snap_def) == snap_omitted
    assert _strip_interpreter_keys(w_default.events) == w_omitted.events
    assert _strip_interpreter_keys(w_default.agent_lineage) == w_omitted.agent_lineage


def test_interpreter_world_validation_and_paired_founders_ownership():
    g15 = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    g12 = InterpreterGenome.default(raw_size=12, include_reproduce=False)
    g15_norep = InterpreterGenome.default(raw_size=15, include_reproduce=False)

    # Reject invalid slot_mutation_prob & non-tissue_bending combinations
    with pytest.raises(ValueError, match="interpreter_slot_mutation_prob"):
        _make_step3b_world(
            include_interpreter_kwargs=True, interpreter_slot_mutation_prob=-0.1
        )
    with pytest.raises(ValueError, match="interpreter_slot_mutation_prob"):
        _make_step3b_world(
            include_interpreter_kwargs=True, interpreter_slot_mutation_prob=1.5
        )
    with pytest.raises(ValueError, match="interpreter_slot_mutation_prob"):
        _make_step3b_world(
            include_interpreter_kwargs=True,
            interpreter_slot_mutation_prob=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="include_reproduce"):
        _make_step3b_world(include_interpreter_kwargs=True, interpreter_genome=g12)
    with pytest.raises(ValueError, match="include_reproduce"):
        _make_step3b_world(
            include_interpreter_kwargs=True, interpreter_genome=g15_norep
        )
    # tissue_bending=False must reject interpreter_genome or prob > 0
    from simulation.cppn import NodeGene

    g11 = CPPNGenome(
        input_size=18,
        output_size=11,
        nodes=tuple(NodeGene(18 + i, "identity", 0.0) for i in range(11)),
        connections=(),
        output_ids=tuple(range(18, 29)),
    )
    with pytest.raises(ValueError, match="tissue_bending"):
        SharedLifecycleWorld(g11, tissue_bending=False, interpreter_genome=g15)
    with pytest.raises(ValueError, match="tissue_bending"):
        SharedLifecycleWorld(
            g11, tissue_bending=False, interpreter_slot_mutation_prob=0.05
        )

    # Paired founders ownership: both founders receive resolved InterpreterGenome and mutate cleanly
    w_pair = _make_step3b_world(
        seed=3,
        include_interpreter_kwargs=True,
        interpreter_genome=None,
        interpreter_slot_mutation_prob=0.2,
        second_genome=minimal_hinged_bending_founder_genome(),
        founder_positions=((-2.0, 0.0), (2.0, 0.0)),
    )
    assert len(w_pair.agents) == 2
    for ag in w_pair.agents.values():
        assert ag.interpreter_genome == g15
    for _ in range(25):
        w_pair.step()
    assert len(w_pair.agent_lineage) > 2
    for entry in w_pair.agent_lineage:
        assert "interpreter_hash" in entry
        assert "interpreter_mutation_count" in entry


def test_active_interpreter_mutation_replay_and_final_genomes_roundtrip(tmp_path: Path):
    cfg = BendingEvolutionConfig()
    phys_cfg = cfg.make_rft_physics_config()
    out_dir = tmp_path / "active_interp"
    summary = run_single_ecology(
        condition="interp_test",
        seed=2,
        genome=minimal_hinged_bending_founder_genome(),
        founder_kind="minimal_hinged_bending_founder_3cell",
        resource_config=cfg.make_evo_resource_config(),
        cost_config=cfg.make_evo_cost_config(),
        death_config=cfg.make_evo_death_config(),
        separation_config=cfg.separation_config,
        mutation_config=cfg.mutation_config,
        structural_mutation_config=cfg.structural_mutation_config,
        initial_energy=cfg.evo_initial_energy,
        energy_max=cfg.evo_energy_max,
        max_cells=cfg.max_cells,
        control_steps=40,
        timeout_seconds=60.0,
        out_dir=out_dir,
        verify_replay=True,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        bond_signaling=False,
        physics_config=phys_cfg,
        tissue_bending=True,
        interpreter_slot_mutation_prob=0.15,
        save_final_genomes=True,
    )
    assert summary["status"] == "completed"
    assert summary["replay_exact_match"] is True
    assert summary["non_stem_agent_births"] == 0
    assert summary["agent_births"] >= 1
    assert summary["interpreter_mutations_total"] > 0
    assert summary["unique_interpreter_hashes_total"] >= 2

    # Verify born agent_birth events & lineage consistency and final_genomes.json round-trip
    events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    lineage = json.loads((out_dir / "lineage.json").read_text(encoding="utf-8"))
    final_genomes = json.loads(
        (out_dir / "final_genomes.json").read_text(encoding="utf-8")
    )
    born_events = [
        e for e in events if e.get("event") == "agent_birth" and e.get("status") == "born"
    ]
    assert len(born_events) == summary["agent_births"]
    assert any(int(e["interpreter_mutation_count"]) > 0 for e in born_events)
    assert sum(int(e["interpreter_mutation_count"]) for e in born_events) == sum(
        int(row["interpreter_mutation_count"]) for row in lineage
    )
    assert len(final_genomes) >= 1
    for row in final_genomes:
        assert "interpreter_genome" in row
        assert "interpreter_differing_loci" in row
        restored = InterpreterGenome.from_dict(row["interpreter_genome"])
        assert restored.include_reproduce is True
        assert restored.raw_size == 15
        assert restored.differing_loci_from_default() == int(
            row["interpreter_differing_loci"]
        )
        # Verify exact match with lineage hash
        lin_entry = next(e for e in lineage if e["id"] == row["id"])
        assert restored.canonical_hash() == lin_entry["interpreter_hash"]


def test_slot_aware_wiring_audit_and_causal_paired_ablation():
    founder = minimal_hinged_bending_founder_genome()
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)

    # 1. Default founder: P0.bend points to raw[14] (node 36, unconnected, bias 0.0)
    audit_def = audit_interpreted_wiring(founder.to_dict(), g_def.to_dict())
    assert audit_def["any_bend_active"] is False
    assert audit_def["profiles"]["0"]["bend"]["raw_index"] == 14
    assert audit_def["profiles"]["0"]["bend"]["output_node_id"] == 36
    assert audit_def["profiles"]["0"]["bend"]["dynamic_routed"] is False

    # 2. Remap ONLY P0.bend -> raw[1] (node 23, state oscillator, dynamically driven by inputs 2,3!)
    g_bend_osc = g_def.with_profile_slots(0, bend=1)
    audit_osc = audit_interpreted_wiring(founder.to_dict(), g_bend_osc.to_dict())
    assert audit_osc["any_bend_active"] is True
    assert audit_osc["profiles"]["0"]["bend"]["raw_index"] == 1
    assert audit_osc["profiles"]["0"]["bend"]["output_node_id"] == 23
    assert audit_osc["profiles"]["0"]["bend"]["dynamic_routed"] is True

    # 3. Causal paired ablation: remapping P0.bend -> 1 changes applied_bend & displacement under shared window
    cfg = InterpreterEvolutionConfig(
        evolution_steps=10,
        seeds=(0,),
        assay_steps=80,
        assay_min_post_dev_steps=30,
    )
    pair_expressed = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=g_bend_osc,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert pair_expressed["status"] == "ok"
    assert pair_expressed["expression_class"] == "tank_expressed"
    assert pair_expressed["evolved_arm"]["mean_abs_bend_post"] > 0.05
    assert pair_expressed["default_arm"]["mean_abs_bend_post"] == pytest.approx(0.0)
    assert pair_expressed["delta_rft_disp"] != 0.0
    assert (
        pair_expressed["evolved_arm"]["t_settle_common"]
        == pair_expressed["default_arm"]["t_settle_common"]
    )

    # 4. Unexpressed-only mutations: P0.reproduce-only OR undeveloped P2.bend-only -> tank_unexpressed_only
    g_rep_only = g_def.with_profile_slots(0, reproduce=(0, 1, 2))
    pair_rep = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=g_rep_only,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert pair_rep["status"] == "ok"
    assert pair_rep["expression_class"] == "tank_unexpressed_only"
    assert pair_rep["delta_rft_disp"] == pytest.approx(0.0)

    g_p2_only = g_def.with_profile_slots(2, bend=1)
    pair_p2 = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=g_p2_only,
        cfg=cfg,
        homogeneous_tissue=False,
        axial_only=False,
    )
    assert pair_p2["status"] == "ok"
    assert pair_p2["expression_class"] == "tank_unexpressed_only"
    assert pair_p2["delta_rft_disp"] == pytest.approx(0.0)


def test_step3c_suite_two_seed_smoke_provenance_and_plot(tmp_path: Path):
    cfg = InterpreterEvolutionConfig(
        evolution_steps=35,
        seeds=(0, 1),
        interpreter_slot_mutation_prob=0.10,
        assay_steps=60,
        assay_min_post_dev_steps=20,
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "step3c_smoke"
    summary = run_step3c_suite(cfg=cfg, out_dir=out_dir, verify_replay=True)

    assert (out_dir / "suite_summary.json").exists()
    assert (out_dir / "step3c_interpreter_comparison.png").exists()
    hashes = summary["source_hashes"]
    assert "simulation/interpreter_genome.py" in hashes
    assert "experiments/shared_lifecycle/interpreter_ecology_evolution.py" in hashes
    assert set(summary["conditions"].keys()) == {
        "interp_coevolution",
        "fixed_interpreter",
        "interp_only",
    }
    for cname, cdata in summary["conditions"].items():
        assert cdata["completed_runs"] == 2
        assert cdata["failed_runs"] == 0
        assert cdata["replay_exact_matches"] == 2
        assert cdata["max_resource_conservation_error"] <= 1e-9
        assert cdata["max_cell_energy_conservation_error"] <= 1e-9
        assert cdata["non_stem_agent_births_total"] == 0
        if cname == "fixed_interpreter":
            assert cdata["interpreter_mutations_total"] == 0
        else:
            assert cdata["interpreter_mutations_total"] > 0


def test_isolated_tank_opt_in_extensions_return_keys_deadline_and_bud_limit():
    import time

    from experiments.shared_lifecycle.interpreter_ecology_evolution import (
        _evaluate_arm_on_window,
        _run_single_isolated_tank_interp,
    )
    from simulation.shared_lifecycle import (
        DeathConfig,
        EnergyCostConfig,
        ResourceGridConfig,
        SeparationConfig,
    )

    founder = minimal_hinged_bending_founder_genome()
    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    cfg = InterpreterEvolutionConfig(
        evolution_steps=10,
        seeds=(0,),
        assay_steps=25,
        assay_min_post_dev_steps=10,
        assay_max_cells=16,
    )

    # 1. Reproducing founder with reproduce_min_energy=1e9 triggers agent_birth energy_limit
    #    rejections every step, which MUST NOT set hit_bud_energy_limit=True.
    tank_default = _run_single_isolated_tank_interp(
        founder,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        separation_config=SeparationConfig(1.5, 0.0),
        bond_energy_transfer_rate=0.0,
    )
    assert tank_default["status"] == "completed"
    assert tank_default["peak_cells"] == 3
    assert tank_default["final_cells"] == 3
    assert tank_default["final_profile_counts"] == {0: 3, 1: 0, 2: 0}
    assert tank_default["cell_deaths"] == 0
    assert tank_default["hit_cell_cap"] is False
    assert tank_default["hit_bud_energy_limit"] is False

    # 2. Tight energy budget with bud_cost=10.0 causes bud energy_limit rejection -> True.
    tank_bud_lim = _run_single_isolated_tank_interp(
        founder,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        initial_energy=2.0,
        energy_max=2.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.01,
            contraction_cost_rate=0.0,
            bend_cost_rate=0.0,
            bud_cost=10.0,
            reproduce_cost=2.0,
            reproduce_min_energy=1e9,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=None),
        bond_energy_transfer_rate=0.0,
    )
    assert tank_bud_lim["status"] == "completed"
    assert tank_bud_lim["hit_bud_energy_limit"] is True
    assert tank_bud_lim["peak_cells"] == 1

    # 3. Custom fed resource_config + max_age tracks cell_deaths and custom energy_max.
    fed_res = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.2,
        capacity=4.5,
        regen_per_interval=4.5,
        max_intake_per_cell=1.5,
        initial_fill=1.0,
        diffusion_rate=0.0,
    )
    tank_fed = _run_single_isolated_tank_interp(
        founder,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        resource_config=fed_res,
        initial_energy=4.5,
        energy_max=8.0,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.40,
            contraction_cost_rate=0.10,
            bend_cost_rate=0.10,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=1e9,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=10),
        separation_config=SeparationConfig(1.5, 0.0),
        bond_energy_transfer_rate=0.2,
    )
    assert tank_fed["cell_deaths"] >= 1
    assert set(tank_fed["final_profile_counts"].keys()) == {0, 1, 2}

    # 4. Expired deadline returns explicit timeout failure with all keys present.
    tank_to = _run_single_isolated_tank_interp(
        founder,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        deadline=time.monotonic() - 1.0,
    )
    assert tank_to["status"] == "failed"
    assert tank_to["failure_reason"] == "timeout"
    assert "peak_cells" in tank_to
    assert "final_profile_counts" in tank_to
    assert "hit_bud_energy_limit" in tank_to

    # 5. Low reproduce_min_energy preserves unexpected_reproduce detection.
    tank_rep = _run_single_isolated_tank_interp(
        founder,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        cost_config=EnergyCostConfig(
            maintenance_cost=0.025,
            contraction_cost_rate=0.01,
            bend_cost_rate=0.01,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        ),
    )
    assert tank_rep["reproduce_events"] > 0
    eval_rep = _evaluate_arm_on_window(
        {"rft": tank_rep, "iso": tank_rep}, t_settle_common=0, cfg=cfg
    )
    assert eval_rep["status"] == "unexpected_reproduce"


def test_audit_interpreted_wiring_25in_byproduct_and_ecology_keys(tmp_path: Path):
    from experiments.shared_lifecycle.interpreter_ecology_evolution import (
        _run_single_isolated_tank_interp,
    )
    from simulation.cppn import ConnectionGene, NodeGene
    from simulation.shared_lifecycle import (
        ByproductConfig,
        DeathConfig,
        EnergyCostConfig,
        ResourceGridConfig,
        SeparationConfig,
    )

    g_def = InterpreterGenome.default(raw_size=15, include_reproduce=True)
    # 25-input genome with {22..24}-only wiring to bend (output_ids[14] = 39).
    nodes25 = tuple(NodeGene(25 + i, "identity", 0.0) for i in range(15))
    g25 = CPPNGenome(
        25,
        15,
        nodes25,
        (ConnectionGene(23, 39, -2.0),),
        tuple(range(25, 40)),
    )
    rep25 = audit_interpreted_wiring(g25.to_dict(), g_def.to_dict())
    assert rep25["any_bend_active"] is True
    assert rep25["any_bend_dynamic"] is True
    assert rep25["p0_bend_dynamic"] is True
    assert rep25["profiles"]["0"]["bend"]["input_ancestors"] == [23]

    # 22-input genome with internal node 22 (state[0] output) feeding bend (node 36)
    # must NOT count node 22 as an input ancestor.
    nodes22 = tuple(NodeGene(22 + i, "identity", 0.0) for i in range(15))
    g22 = CPPNGenome(
        22,
        15,
        nodes22,
        (ConnectionGene(22, 36, 1.0),),
        tuple(range(22, 37)),
    )
    rep22 = audit_interpreted_wiring(g22.to_dict(), g_def.to_dict())
    assert rep22["profiles"]["0"]["bend"]["input_ancestors"] == []
    assert rep22["any_bend_dynamic"] is False

    # ecology.py default byproduct_sensing=False emits zero byproduct keys;
    # byproduct_sensing=True emits the exact expected metadata & summary keys.
    res_bp = ResourceGridConfig(
        width=5,
        height=5,
        cell_size=1.2,
        capacity=5.0,
        regen_per_interval=0.4,
        max_intake_per_cell=1.5,
        initial_fill=1.0,
        byproduct=ByproductConfig(
            capacity=3.0,
            initial_fill=0.0,
            excretion_fraction=0.5,
            diffusion_rate=0.15,
            decay_rate=0.10,
        ),
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4,
        contraction_cost_rate=0.1,
        bend_cost_rate=0.1,
        bud_cost=1.0,
        reproduce_cost=2.0,
        reproduce_min_energy=4.0,
    )
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=80)
    sep_cfg = SeparationConfig(distance=1.5, speed=0.0)

    founder22 = minimal_hinged_bending_founder_genome()
    out_22 = tmp_path / "eco_22"
    sum_22 = run_single_ecology(
        condition="c22",
        seed=0,
        genome=founder22,
        founder_kind="founder22",
        resource_config=res_bp,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=sep_cfg,
        mutation_config=None,
        initial_energy=5.5,
        energy_max=8.5,
        max_cells=16,
        control_steps=5,
        timeout_seconds=30.0,
        out_dir=out_22,
        environment_sensing=True,
        tissue_bending=True,
        interpreter_genome=g_def,
    )
    meta_22 = json.loads((out_22 / "metadata.json").read_text(encoding="utf-8"))
    for k in (
        "byproduct_sensing",
        "zero_byproduct_inputs",
        "final_byproduct_edge_agents",
        "final_mean_byproduct_edges",
        "total_byproduct_edge_births",
    ):
        assert k not in meta_22
        assert k not in sum_22

    out_25 = tmp_path / "eco_25"
    sum_25 = run_single_ecology(
        condition="c25",
        seed=0,
        genome=g25,
        founder_kind="founder25",
        resource_config=res_bp,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=sep_cfg,
        mutation_config=None,
        initial_energy=5.5,
        energy_max=8.5,
        max_cells=16,
        control_steps=5,
        timeout_seconds=30.0,
        out_dir=out_25,
        environment_sensing=True,
        byproduct_sensing=True,
        zero_byproduct_inputs=False,
        tissue_bending=True,
        interpreter_genome=g_def,
    )
    meta_25 = json.loads((out_25 / "metadata.json").read_text(encoding="utf-8"))
    assert meta_25["byproduct_sensing"] is True
    assert meta_25["zero_byproduct_inputs"] is False
    assert sum_25["byproduct_sensing"] is True
    assert sum_25["zero_byproduct_inputs"] is False
    assert sum_25["final_byproduct_edge_agents"] == 1
    assert sum_25["final_mean_byproduct_edges"] == pytest.approx(1.0)
    assert sum_25["total_byproduct_edge_births"] == 0

    # _run_single_isolated_tank_interp accepts byproduct_sensing & zero_byproduct_inputs.
    cfg = InterpreterEvolutionConfig(assay_steps=10, assay_min_post_dev_steps=3)
    tank25 = _run_single_isolated_tank_interp(
        g25,
        g_def,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=False,
        axial_only=False,
        resource_config=res_bp,
        byproduct_sensing=True,
        zero_byproduct_inputs=True,
    )
    assert tank25["status"] == "completed"

