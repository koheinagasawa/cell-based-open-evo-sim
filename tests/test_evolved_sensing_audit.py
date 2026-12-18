"""Tests for long-horizon autonomous sensing evolution & post-hoc causal ablation audit (Diagnostic 14)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.environment_sensing import (
    chemotaxis_multicellular_genome,
    minimal_multicellular_sensing_founder_genome,
)
from experiments.shared_lifecycle.evolved_sensing_audit import (
    EvolvedSensingAuditConfig,
    classify_ablation_outcome,
    main as audit_main,
    run_evolved_sensing_audit_suite,
    select_representative_evolved_genomes,
    zero_wired_sensing_founder_genome,
)
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def test_zero_wired_founder_exact_edges_12_step_parity_and_weight_response():
    g_zero = zero_wired_sensing_founder_genome()
    g_unconn = minimal_multicellular_sensing_founder_genome()
    g_blind = minimal_multicellular_reproducer_genome()

    assert g_zero.input_size == 22 and g_zero.output_size == 11
    assert g_zero.nodes == g_unconn.nodes
    zero_edges = {(c.source, c.target): c.weight for c in g_zero.connections if c.source in (18, 19, 20, 21)}
    assert zero_edges == {
        (19, 27): 0.0,
        (20, 28): 0.0,
        (19, 31): 0.0,
        (20, 32): 0.0,
    }
    assert len(g_zero.connections) == len(g_unconn.connections) + 4

    cfg = EvolvedSensingAuditConfig(evolution_steps=12, switch_interval=6, seeds=(0,))
    res_cfg = cfg.make_trained_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(True, max_age=cfg.max_age, corpse_return_fraction=cfg.corpse_return_fraction)

    def build(g: CPPNGenome, env_sense: bool) -> SharedLifecycleWorld:
        return SharedLifecycleWorld(
            g.copy(), seed=0, initial_energy=cfg.initial_energy, energy_max=cfg.energy_max,
            max_cells=cfg.max_cells, resource_config=res_cfg, cost_config=cost_cfg,
            death_config=death_cfg, separation_config=cfg.separation_config,
            bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
            birth_profile=0, profile_one_reproduce_enabled=True,
            environment_sensing=env_sense,
        )

    w18 = build(g_blind, False)
    w22 = build(g_unconn, True)
    wz = build(g_zero, True)
    for _ in range(12):
        w18.step()
        w22.step()
        wz.step()

    def strip_hash(evs: list[dict]) -> list[dict]:
        return [{k: v for k, v in e.items() if k != "genome_hash"} for e in evs]

    assert strip_hash(w18.events) == strip_hash(w22.events) == strip_hash(wz.events)
    assert w18.balance_history == w22.balance_history == wz.balance_history
    assert w18.snapshot()["cells"] == w22.snapshot()["cells"] == wz.snapshot()["cells"]

    # Deterministic weight perturbation on (19, 31) immediately produces gradient-dependent output.
    perturbed_conns = tuple(
        ConnectionGene(c.source, c.target, 2.0 if (c.source, c.target) == (19, 31) else c.weight)
        for c in g_zero.connections
    )
    g_pert = CPPNGenome(22, 11, g_zero.nodes, perturbed_conns, g_zero.output_ids)
    inp_left = np.zeros(22); inp_left[19] = -0.5
    inp_right = np.zeros(22); inp_right[19] = +0.5
    assert g_pert.activate(inp_left)[9] < g_pert.activate(inp_right)[9] - 1.5


def test_save_final_genomes_roundtrip_hidden_node_ablation_and_classifier(tmp_path):
    # 1) save_final_genomes=False vs True: metadata.json keys identical, round-trip matches agents.
    cfg = EvolvedSensingAuditConfig(evolution_steps=15, assay_steps=10, seeds=(0,))
    res_cfg = cfg.make_trained_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(True, max_age=cfg.max_age, corpse_return_fraction=cfg.corpse_return_fraction)
    g = minimal_multicellular_sensing_founder_genome()

    rec_off = run_single_ecology(
        condition="no_save", seed=0, genome=g, founder_kind="test",
        resource_config=res_cfg, cost_config=cost_cfg, death_config=death_cfg,
        separation_config=cfg.separation_config, mutation_config=cfg.mutation_config,
        structural_mutation_config=cfg.structural_mutation_config,
        initial_energy=cfg.initial_energy, energy_max=cfg.energy_max, max_cells=cfg.max_cells,
        control_steps=12, timeout_seconds=60.0, out_dir=tmp_path / "no_save",
        verify_replay=True, bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0, profile_one_reproduce_enabled=True, environment_sensing=True,
        save_final_genomes=False,
    )
    rec_on = run_single_ecology(
        condition="with_save", seed=0, genome=g, founder_kind="test",
        resource_config=res_cfg, cost_config=cost_cfg, death_config=death_cfg,
        separation_config=cfg.separation_config, mutation_config=cfg.mutation_config,
        structural_mutation_config=cfg.structural_mutation_config,
        initial_energy=cfg.initial_energy, energy_max=cfg.energy_max, max_cells=cfg.max_cells,
        control_steps=12, timeout_seconds=60.0, out_dir=tmp_path / "with_save",
        verify_replay=True, bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0, profile_one_reproduce_enabled=True, environment_sensing=True,
        save_final_genomes=True,
    )
    assert not (tmp_path / "no_save" / "final_genomes.json").exists()
    fg_path = tmp_path / "with_save" / "final_genomes.json"
    assert fg_path.is_file()
    meta_off = json.loads((tmp_path / "no_save" / "metadata.json").read_text(encoding="utf-8"))
    meta_on = json.loads((tmp_path / "with_save" / "metadata.json").read_text(encoding="utf-8"))
    assert set(meta_off.keys()) == set(meta_on.keys())

    loaded = json.loads(fg_path.read_text(encoding="utf-8"))
    assert len(loaded) == rec_on["final_active_agents"] > 0
    for entry in loaded:
        restored = CPPNGenome.from_dict(entry["genome"])
        assert restored.input_size == 22 and restored.output_size == 11
    assert [e["agent_order"] for e in loaded] == sorted(e["agent_order"] for e in loaded)

    # 2) Hidden-node multi-hop sensing path is completely silenced by zero_environment_inputs=True.
    nodes_h = (
        *g.nodes,
        NodeGene(33, "tanh", 0.0),  # hidden node relaying grad_x (19) -> reproduce_dx (31)
    )
    conns_h = (*g.connections, ConnectionGene(19, 33, 4.0), ConnectionGene(33, 31, 4.0))
    g_hidden = CPPNGenome(22, 11, nodes_h, conns_h, g.output_ids)
    res_grad = ResourceGridConfig(
        width=9, height=9, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
    )

    def eval_hidden_repro_dx(zero_env: bool, left_val: float) -> float:
        w = SharedLifecycleWorld(
            g_hidden.copy(), seed=0, initial_energy=6.0, energy_max=6.0,
            resource_config=res_grad, cost_config=EnergyCostConfig(),
            environment_sensing=True, zero_environment_inputs=zero_env,
        )
        w.resource_grid.amounts[:, :4] = left_val
        w.resource_grid.amounts[:, 4] = 1.0
        inp = w.inputs_for("cell-000000")
        return float(g_hidden.activate(inp)[9])

    # With zero_environment_inputs=True, varying the environment gradient leaves output identical.
    assert eval_hidden_repro_dx(True, 2.0) == pytest.approx(eval_hidden_repro_dx(True, 0.0), abs=1e-14)
    # With zero_environment_inputs=False, hidden-node path responds strongly to gradient sign.
    assert eval_hidden_repro_dx(False, 2.0) < eval_hidden_repro_dx(False, 0.0) - 2.0

    # 3) Representative selection tie-break & top_sensing secondary extraction.
    g_chemo = chemotaxis_multicellular_genome()
    synthetic_fg = [
        {"id": "a0", "agent_order": 0, "generation": 5, "cell_count": 2, "genome_hash": "h_blind", "genome": g.to_dict()},
        {"id": "a1", "agent_order": 1, "generation": 6, "cell_count": 2, "genome_hash": "h_blind", "genome": g.to_dict()},
        {"id": "a2", "agent_order": 2, "generation": 7, "cell_count": 3, "genome_hash": "h_sens", "genome": g_chemo.to_dict()},
    ]
    picked = select_representative_evolved_genomes(synthetic_fg, environment_sensing=True)
    assert picked["dominant"] is not None and picked["dominant"]["genome_hash"] == "h_blind"
    assert picked["top_sensing"] is not None and picked["top_sensing"]["genome_hash"] == "h_sens"

    # 4) All 5 classify_ablation_outcome branches (including zero-weight & off_intake==0 boundary).
    g_zero = zero_wired_sensing_founder_genome()
    ok_alive = {"status": "completed", "extinct": False, "cumulative_intake": 1000.0}
    ok_low = {"status": "completed", "extinct": False, "cumulative_intake": 500.0}
    ok_zero = {"status": "completed", "extinct": True, "cumulative_intake": 0.0}
    ok_ext = {"status": "completed", "extinct": True, "cumulative_intake": 200.0}
    failed = {"status": "failed", "extinct": False, "cumulative_intake": 0.0}

    assert classify_ablation_outcome(g_chemo, failed, ok_alive) == "assay_failed"
    assert classify_ablation_outcome(g, ok_alive, ok_low) == "no_active_sensing_edges"
    assert classify_ablation_outcome(g_zero, ok_alive, ok_alive) == "no_active_sensing_edges"
    assert classify_ablation_outcome(g_chemo, ok_alive, ok_ext) == "adaptive_sensing"
    assert classify_ablation_outcome(g_chemo, ok_alive, ok_low) == "adaptive_sensing"
    assert classify_ablation_outcome(g_chemo, ok_ext, ok_zero) == "adaptive_sensing"
    assert classify_ablation_outcome(g_chemo, ok_ext, ok_alive) == "deleterious_sensing"
    assert classify_ablation_outcome(g_chemo, ok_low, ok_alive) == "deleterious_sensing"
    assert classify_ablation_outcome(g_chemo, ok_alive, {"status": "completed", "extinct": False, "cumulative_intake": 960.0}) == "neutral_hitchhiking"


def test_evolved_sensing_audit_suite_runs_all_three_arms_stage2_and_timeout_cli(tmp_path):
    cfg = EvolvedSensingAuditConfig(
        evolution_steps=35,
        assay_steps=20,
        switch_interval=15,
        harsh_switch_interval=15,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "audit_suite"
    run_evolved_sensing_audit_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "arena_evolution_comparison.png").is_file()
    assert (out_dir / "ablation_causal_audit.png").is_file()
    assert (out_dir / "evolved_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert len(saved["stage1_runs"]) == 3
    assert set(r["condition"] for r in saved["stage1_runs"]) == {
        "long_unconnected",
        "long_zero_wired",
        "long_blind",
    }
    # Baseline assays exist for both trained and harsh arenas.
    assert set(saved["founder_baselines"].keys()) == {"trained", "harsh"}
    # Any surviving Stage 1 run received Stage 2 assays with valid classifications.
    surviving_s1 = [r for r in saved["stage1_runs"] if not r["extinct"]]
    if surviving_s1:
        assert len(saved["stage2_assays"]) >= len(surviving_s1) * 2
        for assay in saved["stage2_assays"]:
            assert assay["outcome"] in (
                "adaptive_sensing",
                "deleterious_sensing",
                "neutral_hitchhiking",
                "no_active_sensing_edges",
                "blind_control",
            )

    with pytest.raises(FileExistsError):
        run_evolved_sensing_audit_suite(out_dir, config=cfg)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = audit_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--evolution-steps",
            "40",
            "--assay-steps",
            "20",
            "--seeds",
            "0",
            "--timeout-seconds",
            "1e-9",
        ]
    )
    assert exit_code == 1
    summary = json.loads((timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] is False
    assert summary["timeout_run_count"] >= 1
    assert summary["stage2_assays"] == []
