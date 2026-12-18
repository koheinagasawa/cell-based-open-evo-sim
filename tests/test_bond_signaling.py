"""Tests for opt-in 26-input bond-mediated cell-to-cell signaling (Diagnostic 12)."""

from __future__ import annotations

import json
from collections import deque

import pytest

from experiments.shared_lifecycle.bond_signaling import (
    BondSignalingConfig,
    main as signaling_main,
    minimal_multicellular_signaling_founder_genome,
    run_bond_signaling_suite,
    soma_to_germline_relay_genome,
)
from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.environment_sensing import (
    minimal_multicellular_sensing_founder_genome,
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


def _has_directed_path(genome: CPPNGenome, src: int, dst: int) -> bool:
    adj: dict[int, list[int]] = {}
    for conn in genome.connections:
        adj.setdefault(conn.source, []).append(conn.target)
    seen = {src}
    q = deque([src])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt == dst:
                return True
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def test_18_22_26_unconnected_founders_exact_parity():
    cfg = BondSignalingConfig(control_steps=12, switch_interval=6, seeds=(0,))
    res_cfg = cfg.make_resource_config()
    cost_cfg = cfg.make_cost_config()
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=40, corpse_return_fraction=0.8)

    w18 = SharedLifecycleWorld(
        minimal_multicellular_reproducer_genome(),
        seed=0,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=False,
        bond_signaling=False,
    )
    w22 = SharedLifecycleWorld(
        minimal_multicellular_sensing_founder_genome(),
        seed=0,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=True,
        bond_signaling=False,
    )
    w26 = SharedLifecycleWorld(
        minimal_multicellular_signaling_founder_genome(),
        seed=0,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=0,
        profile_one_reproduce_enabled=True,
        environment_sensing=True,
        bond_signaling=True,
    )
    for _ in range(12):
        w18.step()
        w22.step()
        w26.step()

    def strip_hash(evs: list[dict]) -> list[dict]:
        return [{k: v for k, v in e.items() if k != "genome_hash"} for e in evs]

    assert strip_hash(w18.events) == strip_hash(w22.events) == strip_hash(w26.events)
    assert w18.balance_history == w22.balance_history == w26.balance_history
    s18, s22, s26 = w18.snapshot(), w22.snapshot(), w26.snapshot()
    assert s18["cells"] == s22["cells"] == s26["cells"]
    assert s18["bonds"] == s22["bonds"] == s26["bonds"]
    assert s18["resources"]["amounts"] == s22["resources"]["amounts"] == s26["resources"]["amounts"]


def test_soma_to_germline_relay_topology_and_causal_ablation(tmp_path):
    g_relay = soma_to_germline_relay_genome()
    assert g_relay.input_size == 26 and g_relay.output_size == 11
    # Pin exact causal pathway: grad_x(19) -> state[2](28), nbr_signal[0](22) -> reproduce_dx(35),
    # and NO direct or indirect path from grad_x(19) to reproduce_dx(35).
    assert _has_directed_path(g_relay, 19, 28) is True
    assert _has_directed_path(g_relay, 22, 35) is True
    assert _has_directed_path(g_relay, 19, 35) is False

    # Direct quantitative spawn-position check under a fixed leftward gradient.
    res_grad = ResourceGridConfig(
        width=9, height=9, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.0, max_intake_per_cell=0.0, initial_fill=0.0,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.1, contraction_cost_rate=0.0,
        bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )

    def first_offspring_after_soma_signal(zero_sig: bool) -> dict:
        w = SharedLifecycleWorld(
            g_relay.copy(), seed=0, initial_energy=60.0, energy_max=60.0,
            resource_config=res_grad, cost_config=cost_cfg,
            separation_config=SeparationConfig(1.5, 0.8),
            birth_profile=1, profile_one_reproduce_enabled=False,
            environment_sensing=True, bond_signaling=True, zero_bond_signals=zero_sig,
        )
        # Left rich (ix < 4 = 2.0), center (ix=4) = 1.0, right poor (ix > 4 = 0.0) -> grad_x = -0.5
        w.resource_grid.amounts[:, :4] = 2.0
        w.resource_grid.amounts[:, 4] = 1.0
        # t=0: germline buds soma; t=1: soma computes state[2]=tanh(-3); t=2: germline reads nbr_signal[0]
        for _ in range(4):
            w.step()
        births = [
            e for e in w.events
            if e["event"] == "agent_birth" and e["status"] == "born" and e["control_interval"] >= 2
        ]
        assert births, "expected germline reproduction after somatic signal arrives"
        return births[0]

    b_on = first_offspring_after_soma_signal(False)
    b_off = first_offspring_after_soma_signal(True)
    assert b_on["position"][0] < -0.5
    assert abs(float(b_on["position"][0]) - float(b_off["position"][0])) >= 0.2

    # Full 300-step ecological causal contrast: ON survives, ablated goes extinct; Profile 1 never reproduces.
    cfg = BondSignalingConfig(control_steps=300, switch_interval=40, seeds=(0,))
    res_cfg = cfg.make_resource_config()
    evo_cost = cfg.make_cost_config()
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=cfg.max_age, corpse_return_fraction=cfg.corpse_return_fraction)

    rec_on = run_single_ecology(
        condition="relay_signaling_on",
        seed=0,
        genome=g_relay,
        founder_kind="soma_to_germline_relay_26",
        resource_config=res_cfg,
        cost_config=evo_cost,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.control_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=tmp_path / "relay_on",
        verify_replay=True,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=1,
        profile_one_reproduce_enabled=False,
        environment_sensing=True,
        bond_signaling=True,
        zero_bond_signals=False,
    )
    rec_off = run_single_ecology(
        condition="relay_signaling_ablated",
        seed=0,
        genome=g_relay,
        founder_kind="soma_to_germline_relay_26",
        resource_config=res_cfg,
        cost_config=evo_cost,
        death_config=death_cfg,
        separation_config=cfg.separation_config,
        mutation_config=None,
        initial_energy=cfg.initial_energy,
        energy_max=cfg.energy_max,
        max_cells=cfg.max_cells,
        control_steps=cfg.control_steps,
        timeout_seconds=cfg.timeout_seconds,
        out_dir=tmp_path / "relay_off",
        verify_replay=True,
        bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
        birth_profile=1,
        profile_one_reproduce_enabled=False,
        environment_sensing=True,
        bond_signaling=True,
        zero_bond_signals=True,
    )
    assert rec_on["profile1_agent_births"] == 0
    assert rec_off["profile1_agent_births"] == 0
    assert rec_on["extinct"] is False
    assert rec_on["cumulative_intake"] > 1500.0
    assert rec_on["max_generation"] >= 10
    assert rec_off["extinct"] is True
    assert rec_on["cumulative_intake"] > rec_off["cumulative_intake"] * 1.5
    assert rec_on["final_signaling_edge_agents"] > 0


def test_22_input_edge_from_node_22_never_counts_as_signaling(tmp_path):
    # Under 22-input mode (bond_signaling=False), node 22 is an output node (state[0]),
    # NOT a bond signaling input. An edge from node 22 must never be counted as a signaling edge.
    g22_with_22_src = CPPNGenome(
        22,
        11,
        tuple(NodeGene(22 + i, "identity", 0.0) for i in range(11)),
        (ConnectionGene(22, 26, 0.5),),
        tuple(range(22, 33)),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5,
    )
    rec = run_single_ecology(
        condition="sensing_22_guard",
        seed=0,
        genome=g22_with_22_src,
        founder_kind="test_22",
        resource_config=res_cfg,
        cost_config=EnergyCostConfig(maintenance_cost=0.4),
        death_config=DeathConfig(True, max_age=20),
        separation_config=SeparationConfig(1.5, 0.8),
        mutation_config=None,
        initial_energy=6.0,
        energy_max=6.0,
        max_cells=16,
        control_steps=5,
        timeout_seconds=30.0,
        out_dir=tmp_path / "guard_22",
        verify_replay=True,
        environment_sensing=True,
        bond_signaling=False,
    )
    assert rec["bond_signaling"] is False
    assert rec["final_signaling_edge_agents"] == 0
    assert rec["final_mean_signaling_edges"] == 0.0
    assert rec["total_signaling_edge_births"] == 0


def test_bond_signaling_suite_runs_all_four_conditions_timeout_and_gif_cli(tmp_path):
    cfg = BondSignalingConfig(
        control_steps=30,
        switch_interval=15,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "sig_suite"
    run_bond_signaling_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "signaling_comparison.png").is_file()
    assert (out_dir / "signaling_summary.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 4

    by_cond = {r["condition"]: r for r in saved["runs"]}
    assert set(by_cond) == {
        "relay_signaling_on",
        "relay_signaling_ablated",
        "signaling_evolve",
        "no_signaling_evolve",
    }
    assert by_cond["relay_signaling_on"]["bond_signaling"] is True
    assert by_cond["relay_signaling_on"]["zero_bond_signals"] is False
    assert by_cond["relay_signaling_ablated"]["zero_bond_signals"] is True
    assert by_cond["no_signaling_evolve"]["bond_signaling"] is False
    assert by_cond["no_signaling_evolve"]["final_signaling_edge_agents"] == 0
    assert by_cond["no_signaling_evolve"]["total_signaling_edge_births"] == 0

    with pytest.raises(FileExistsError):
        run_bond_signaling_suite(out_dir, config=cfg)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = signaling_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--control-steps",
            "40",
            "--seeds",
            "0",
            "--timeout-seconds",
            "1e-9",
            "--save-gif",
        ]
    )
    assert exit_code == 1
    assert (timeout_dir / "summary.json").is_file()
    assert not (timeout_dir / "bond_signaling_animation.gif").exists()
    summary = json.loads((timeout_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] is False
    assert summary["timeout_run_count"] >= 1
    for rec in summary["runs"]:
        if rec["status"] != "completed":
            agg = summary["condition_aggregates"][rec["condition"]]
            assert agg["failed_runs"] >= 1
            assert agg["completed_runs"] == 0
            assert agg["survived_runs"] == 0

    gif_dir = tmp_path / "sig_gif"
    gif_code = signaling_main(
        [
            "--out-dir",
            str(gif_dir),
            "--control-steps",
            "8",
            "--switch-interval",
            "4",
            "--seeds",
            "0",
            "--gif-only",
        ]
    )
    assert gif_code == 0
    gif_path = gif_dir / "bond_signaling_animation.gif"
    assert gif_path.is_file()
    assert gif_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    with pytest.raises(FileExistsError):
        signaling_main(
            [
                "--out-dir",
                str(gif_dir),
                "--control-steps",
                "8",
                "--switch-interval",
                "4",
                "--seeds",
                "0",
                "--gif-only",
            ]
        )
