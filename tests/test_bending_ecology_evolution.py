from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from experiments.shared_lifecycle.bending_ecology import (
    bending_swimmer_forager_genome,
)
from experiments.shared_lifecycle.bending_ecology_evolution import (
    BendingEvolutionConfig,
    audit_genome_wiring,
    minimal_hinged_bending_founder_genome,
    run_bending_evolution_suite,
    run_isolated_rft_assay,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def test_minimal_hinged_founder_develops_exact_3cell_chain_and_unwired_outputs() -> None:
    founder = minimal_hinged_bending_founder_genome()
    cfg = BendingEvolutionConfig()

    assert founder.input_size == 22
    assert founder.output_size == 15
    assert founder.output_ids == tuple(range(22, 37))
    hidden_count = len(founder.nodes) - founder.output_size
    assert hidden_count == 1
    assert len(founder.connections) == 11
    assert hidden_count <= cfg.structural_mutation_config.max_hidden
    assert len(founder.connections) <= cfg.structural_mutation_config.max_connections

    node_by_id = {n.id: n for n in founder.nodes}
    for out_id in (33, 34, 35, 36):
        assert node_by_id[out_id].bias == 0.0
        assert not any(c.target == out_id or c.source == out_id for c in founder.connections)

    # Verify exact 3-cell straight chain (-1, 0) - (0, 0) - (+1, 0) with reproduction blocked.
    phys = cfg.make_rft_physics_config(max_cells=cfg.assay_max_cells)
    res_zero = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.0,
        capacity=0.0,
        regen_per_interval=0.0,
        max_intake_per_cell=0.0,
        initial_fill=0.0,
    )
    world = SharedLifecycleWorld(
        founder.copy(),
        seed=0,
        physics_dt=phys.dt,
        physics_config=phys,
        resource_config=res_zero,
        cost_config=EnergyCostConfig(
            maintenance_cost=cfg.assay_maintenance_cost,
            contraction_cost_rate=cfg.assay_contraction_cost_rate,
            bud_cost=cfg.assay_bud_cost,
            reproduce_cost=2.0,
            reproduce_min_energy=cfg.assay_reproduce_min_energy,
            bend_cost_rate=cfg.assay_bend_cost_rate,
        ),
        death_config=DeathConfig(
            kill_at_zero_energy=True,
            max_age=None,
            corpse_return_fraction=0.0,
        ),
        separation_config=cfg.separation_config,
        mutation_config=None,
        structural_mutation_config=None,
        initial_energy=cfg.assay_initial_energy,
        energy_max=cfg.assay_initial_energy,
        max_cells=cfg.assay_max_cells,
        bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        tissue_bending=True,
    )
    for step in range(1, 21):
        world.step()
        if step == 2:
            dev_positions = sorted(
                (round(float(c.development_position[0]), 6), round(float(c.development_position[1]), 6))
                for c in world.cells
            )
            assert dev_positions == [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
        if step >= 3:
            assert len(world.cells) == 3
            assert world.last_physics_hinge_count == 1
        assert all(c.profile == 0 for c in world.cells)

    assert world.cumulative_balance["bend_cost_paid"] == 0.0
    assert not any(ev.get("type") == "reproduce" for ev in world.events)


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="evolution_steps"):
        BendingEvolutionConfig(evolution_steps=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        BendingEvolutionConfig(timeout_seconds=0.0)
    with pytest.raises(ValueError, match="seeds"):
        BendingEvolutionConfig(seeds=())
    with pytest.raises(ValueError, match="assay_steps"):
        BendingEvolutionConfig(assay_steps=40, assay_min_post_dev_steps=50)
    with pytest.raises(ValueError, match="assay_max_cells"):
        BendingEvolutionConfig(assay_max_cells=2)


def test_wiring_audit_distinguishes_founder_bias_static_and_dynamic() -> None:
    founder = minimal_hinged_bending_founder_genome()
    base = audit_genome_wiring(founder.to_dict())
    assert base["bend_bias_nonzero"] is False
    assert base["bend_incoming_count"] == 0
    assert base["bend_any_input_connected"] is False
    assert base["bend_dynamic_connected"] is False
    assert base["profile_logits_connected"] == 0
    assert base["profile_logits_bias_nonzero"] is False

    # Bias-only bend mutant + profile logit bias mutant
    nodes_bias = tuple(
        NodeGene(n.id, n.activation, 0.25 if n.id in (34, 36) else n.bias)
        for n in founder.nodes
    )
    bias_genome = CPPNGenome(22, 15, nodes_bias, founder.connections, founder.output_ids)
    bias_res = audit_genome_wiring(bias_genome.to_dict())
    assert bias_res["bend_bias_nonzero"] is True
    assert bias_res["bend_incoming_count"] == 0
    assert bias_res["bend_any_input_connected"] is False
    assert bias_res["bend_dynamic_connected"] is False
    assert bias_res["profile_logits_connected"] == 0
    assert bias_res["profile_logits_bias_nonzero"] is True

    # Static dev_x -> bend only (not dynamic)
    static_genome = CPPNGenome(
        22,
        15,
        founder.nodes,
        founder.connections + (ConnectionGene(0, 36, 0.5),),
        founder.output_ids,
    )
    static_res = audit_genome_wiring(static_genome.to_dict())
    assert static_res["bend_incoming_count"] == 1
    assert static_res["bend_any_input_connected"] is True
    assert static_res["bend_dynamic_connected"] is False

    # Dynamic multi-hop state[0] -> hidden(38) -> bend(36) + profile_logit(34) connection
    dynamic_genome = CPPNGenome(
        22,
        15,
        founder.nodes + (NodeGene(38, "tanh", 0.0),),
        founder.connections
        + (
            ConnectionGene(2, 38, 1.0),
            ConnectionGene(38, 36, 0.8),
            ConnectionGene(14, 34, 1.5),
        ),
        founder.output_ids,
    )
    dyn_dict = dynamic_genome.to_dict()
    dyn_dict["connections"].append({"source": 3, "target": 36, "weight": 0.4, "enabled": False})
    dyn_res = audit_genome_wiring(dyn_dict)
    assert dyn_res["bend_incoming_count"] == 1
    assert dyn_res["bend_any_input_connected"] is True
    assert dyn_res["bend_dynamic_connected"] is True
    assert dyn_res["profile_logits_connected"] == 1


def test_isolated_rft_assay_uses_post_dev_baseline_and_analytical_isotropic_drift() -> None:
    cfg = BendingEvolutionConfig(assay_steps=120, assay_min_post_dev_steps=50)

    # 1. Founder (non-swimming 3-cell chain)
    founder_res = run_isolated_rft_assay(
        minimal_hinged_bending_founder_genome(),
        config=cfg,
    )
    assert founder_res["status"] == "ok"
    assert founder_res["reproduce_events_rft"] == 0
    assert founder_res["reproduce_events_iso"] == 0
    assert founder_res["t_settle"] == 2
    assert founder_res["n_post"] == 118
    assert founder_res["final_cells_rft"] == 3
    assert founder_res["hinge_intervals_rft"] > 100
    assert founder_res["iso_analytical_error"] < 1e-11
    assert founder_res["rft_disp"] < 0.05

    # 2. Hand-built 4-cell bending swimmer (mechanism sanity check)
    swimmer_res = run_isolated_rft_assay(
        bending_swimmer_forager_genome(),
        config=cfg,
    )
    assert swimmer_res["status"] == "ok"
    assert swimmer_res["reproduce_events_rft"] == 0
    assert swimmer_res["reproduce_events_iso"] == 0
    assert swimmer_res["t_settle"] == 2
    assert swimmer_res["final_cells_rft"] == 4
    assert swimmer_res["iso_analytical_error"] < 1e-11
    assert swimmer_res["rft_disp"] > 0.3
    assert swimmer_res["net_rft_disp"] > 0.3

    # 3. Unsettled late-budding mutant is explicitly reported as unsettled_development
    founder = minimal_hinged_bending_founder_genome()
    # Unbounded budding on every cell until hitting assay_max_cells=16
    nodes_runaway = tuple(
        NodeGene(n.id, n.activation, 2.0 if n.id == 26 else n.bias)
        for n in founder.nodes
    )
    conns_runaway = tuple(c for c in founder.connections if c.target != 26)
    runaway_genome = CPPNGenome(22, 15, nodes_runaway, conns_runaway, founder.output_ids)
    short_cfg = BendingEvolutionConfig(assay_steps=16, assay_min_post_dev_steps=12)
    unsettled = run_isolated_rft_assay(runaway_genome, config=short_cfg)
    assert unsettled["status"] in ("unsettled_development", "failed")
    assert unsettled["net_rft_disp"] is None


def test_step3b_short_smoke_suite_integrity_replay_and_artifacts(tmp_path: Path) -> None:
    cfg = BendingEvolutionConfig(
        evolution_steps=40,
        seeds=(0, 1),
        timeout_seconds=60.0,
        assay_steps=20,
        assay_min_post_dev_steps=10,
    )
    out_dir = tmp_path / "step3b_smoke"
    summary = run_bending_evolution_suite(out_dir, config=cfg, verify_replay=True)

    assert summary["run_integrity_ok"] is True
    assert summary["hinges_exercised"] is True
    assert "experiments/shared_lifecycle/bending_ecology_evolution.py" in summary["source_hashes"]
    assert "experiments/shared_lifecycle/bending_ecology.py" in summary["source_hashes"]
    assert isinstance(summary["founder_genome_hash"], str) and len(summary["founder_genome_hash"]) == 64

    by_cond = summary["conditions"]
    for cond in ("tissue_bending", "axial_only", "homogeneous_tissue"):
        agg = by_cond[cond]
        assert agg["completed_runs"] == 2
        assert agg["failed_runs"] == 0
        assert agg["strict_conservation_ok"] is True
        assert agg["all_replay_exact_match"] is True
        assert agg["all_non_stem_births_zero"] is True
        assert agg["max_resource_conservation_error"] <= 1e-11
        assert agg["max_cell_energy_conservation_error"] <= 1e-11

    assert by_cond["tissue_bending"]["total_hinge_intervals"] > 0
    assert by_cond["homogeneous_tissue"]["total_hinge_intervals"] > 0
    assert by_cond["axial_only"]["total_hinge_intervals"] == 0
    assert by_cond["homogeneous_tissue"]["mean_non_stem_cell_intervals"] == 0.0

    # Artifacts exist
    assert (out_dir / "suite_summary.json").is_file()
    assert (out_dir / "step3b_evolution_comparison.png").is_file()
    saved = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert saved["run_integrity_ok"] is True
    assert len(saved["founder_assays"]) == 3

    # Non-empty out_dir refusal
    with pytest.raises(FileExistsError):
        run_bending_evolution_suite(out_dir, config=cfg, verify_replay=False)
