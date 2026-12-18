import json

import numpy as np
import pytest

from experiments.shared_lifecycle.ecology import run_single_ecology
from experiments.shared_lifecycle.environment_sensing import (
    EnvironmentSensingConfig,
    chemotaxis_multicellular_genome,
    main as sensing_main,
    make_half_plane_regen_maps,
    minimal_multicellular_sensing_founder_genome,
    run_environment_sensing_suite,
)
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.shared_lifecycle import (
    SENSING_INPUT_IDS,
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)


def test_sensing_founder_matches_18_input_founder_and_chemotaxis_follows_x_and_y_gradients():
    g18 = minimal_multicellular_reproducer_genome()
    g22 = minimal_multicellular_sensing_founder_genome()
    assert g22.input_size == 22 and g22.output_size == 11
    assert all(e.source not in SENSING_INPUT_IDS for e in g22.connections)

    # 1) Exact output equality on random inputs with arbitrary nonzero sensing slots.
    rng = np.random.default_rng(42)
    for _ in range(25):
        base = rng.uniform(-1.0, 1.0, size=18)
        extra = rng.uniform(-1.0, 1.0, size=4)
        np.testing.assert_allclose(
            g22.activate(np.concatenate((base, extra))),
            g18.activate(base),
            atol=1e-15,
        )

    # 2) 10-step rollout parity between 18-input and 22-input unconnected founders.
    p0, p1 = make_half_plane_regen_maps(9, 9, rich=0.9, poor=0.0)
    res_cfg = ResourceGridConfig(
        width=9, height=9, cell_size=1.0, capacity=2.0, regen_per_interval=0.45,
        max_intake_per_cell=1.5, initial_fill=1.0, regen_maps=(p0, p1),
        regen_switch_interval=40, diffusion_rate=0.10,
    )
    cost_cfg = EnergyCostConfig(
        maintenance_cost=0.4, contraction_cost_rate=0.2,
        bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0,
    )
    w18 = SharedLifecycleWorld(
        g18.copy(), seed=0, initial_energy=6.0, energy_max=6.0,
        resource_config=res_cfg, cost_config=cost_cfg,
        death_config=DeathConfig(True, max_age=40, corpse_return_fraction=0.8),
        separation_config=SeparationConfig(1.5, 0.8),
        bond_energy_transfer_rate=0.2, environment_sensing=False,
    )
    w22 = SharedLifecycleWorld(
        g22.copy(), seed=0, initial_energy=6.0, energy_max=6.0,
        resource_config=res_cfg, cost_config=cost_cfg,
        death_config=DeathConfig(True, max_age=40, corpse_return_fraction=0.8),
        separation_config=SeparationConfig(1.5, 0.8),
        bond_energy_transfer_rate=0.2, environment_sensing=True,
    )
    for _ in range(10):
        w18.step()
        w22.step()
    assert len(w18.cells) == len(w22.cells)
    for c1, c2 in zip(w18.cells, w22.cells):
        np.testing.assert_allclose(c1.position, c2.position, atol=1e-12)
        assert c1.energy == pytest.approx(c2.energy, abs=1e-12)

    # 3) Hand-built chemotaxis genome steers bud_dx/dy & reproduce_dx/dy along BOTH x and y gradients.
    g_chemo = chemotaxis_multicellular_genome()
    base_zero = np.zeros(18, dtype=float)
    out_pos_x = g_chemo.activate(np.concatenate((base_zero, [0.5, +0.4, 0.0, 0.8])))
    out_neg_x = g_chemo.activate(np.concatenate((base_zero, [0.5, -0.4, 0.0, 0.8])))
    out_pos_y = g_chemo.activate(np.concatenate((base_zero, [0.5, 0.0, +0.4, 0.8])))
    out_neg_y = g_chemo.activate(np.concatenate((base_zero, [0.5, 0.0, -0.4, 0.8])))
    # Output indices: 5=bud_dx, 6=bud_dy, 9=reproduce_dx, 10=reproduce_dy
    assert out_pos_x[5] > 0.5 and out_pos_x[9] > 0.5
    assert out_neg_x[5] < -0.5 and out_neg_x[9] < -0.5
    assert out_pos_y[6] > 0.5 and out_pos_y[10] > 0.5
    assert out_neg_y[6] < -0.5 and out_neg_y[10] < -0.5

    # Deterministic spawn check: with left half rich (grad_x < 0), chemotaxis buds toward -x
    # while zero_environment_inputs=True ignores the gradient.
    res_grad = ResourceGridConfig(
        width=9, height=9, cell_size=1.0, capacity=2.0, regen_per_interval=0.0,
        max_intake_per_cell=1.5, initial_fill=0.0,
    )

    def spawn_once(zero_flag: bool):
        w = SharedLifecycleWorld(
            g_chemo.copy(), seed=0, initial_energy=6.0, energy_max=6.0,
            resource_config=res_grad, cost_config=cost_cfg,
            separation_config=SeparationConfig(1.5, 0.8),
            environment_sensing=True, zero_environment_inputs=zero_flag,
        )
        # Left side rich (ix < 4 = 2.0), center (ix=4) = 1.0, right side (ix > 4) = 0.0 -> grad_x = -0.5.
        w.resource_grid.amounts[:, :4] = 2.0
        w.resource_grid.amounts[:, 4] = 1.0
        w.step()
        return w

    w_on = spawn_once(False)
    w_off = spawn_once(True)
    bud_on = next(e for e in w_on.events if e["event"] == "bud" and e["status"] == "born")
    bud_off = next(e for e in w_off.events if e["event"] == "bud" and e["status"] == "born")
    assert bud_on["position"][0] < -0.5
    assert bud_off["position"][0] != pytest.approx(bud_on["position"][0], abs=0.1)


def test_blind_18_input_edge_from_node_18_never_counts_as_sensing(tmp_path):
    # Under 18-input blind mode, node 18 is an output node (state[0]), NOT a sensing input.
    g18_with_18_src = CPPNGenome(
        18,
        11,
        tuple(NodeGene(18 + i, "identity", 0.0) for i in range(11)),
        (ConnectionGene(18, 22, 0.5),),
        tuple(range(18, 29)),
    )
    res_cfg = ResourceGridConfig(
        width=5, height=5, cell_size=1.0, capacity=2.0,
        regen_per_interval=0.5, max_intake_per_cell=1.5,
    )
    rec = run_single_ecology(
        condition="blind_check",
        seed=0,
        genome=g18_with_18_src,
        founder_kind="test_18",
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
        out_dir=tmp_path / "blind_18",
        verify_replay=True,
        environment_sensing=False,
    )
    assert rec["final_sensing_edge_agents"] == 0
    assert rec["final_mean_sensing_edges"] == 0.0
    assert rec["total_sensing_edge_births"] == 0


def test_environment_sensing_suite_runs_all_four_conditions_and_timeout_cli(tmp_path):
    cfg = EnvironmentSensingConfig(
        control_steps=40,
        switch_interval=20,
        seeds=(0,),
        timeout_seconds=60.0,
    )
    out_dir = tmp_path / "env_sense"
    run_environment_sensing_suite(out_dir, config=cfg)

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "sensing_comparison.png").is_file()
    assert (out_dir / "sensing_summary.png").is_file()
    assert (out_dir / "final_spatial_snapshots.png").is_file()

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["all_completed"] is True
    assert saved["failed_run_count"] == 0
    assert saved["all_replays_matched"] is True
    assert saved["replayed_run_count"] == 4

    by_cond = {rec["condition"]: rec for rec in saved["runs"]}
    assert set(by_cond) == {
        "handbuilt_chemotaxis",
        "handbuilt_chemotaxis_ablated",
        "sensing_evolve",
        "blind_evolve",
    }
    assert by_cond["handbuilt_chemotaxis"]["environment_sensing"] is True
    assert by_cond["handbuilt_chemotaxis"]["zero_environment_inputs"] is False
    assert by_cond["handbuilt_chemotaxis_ablated"]["zero_environment_inputs"] is True
    assert by_cond["blind_evolve"]["environment_sensing"] is False
    assert by_cond["blind_evolve"]["final_sensing_edge_agents"] == 0
    assert by_cond["blind_evolve"]["total_sensing_edge_births"] == 0

    with pytest.raises(FileExistsError):
        run_environment_sensing_suite(out_dir, config=cfg)

    timeout_dir = tmp_path / "cli_timeout"
    exit_code = sensing_main(
        [
            "--out-dir",
            str(timeout_dir),
            "--control-steps",
            "50",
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
    for rec in summary["runs"]:
        if rec["status"] != "completed":
            agg = summary["condition_aggregates"][rec["condition"]]
            assert agg["failed_runs"] >= 1
            assert agg["survived_runs"] == 0
            assert agg["completed_runs"] == 0


def test_environment_sensing_gif_only_cli_renders_valid_gif(tmp_path):
    gif_dir = tmp_path / "sensing_gif"
    exit_code = sensing_main(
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
    assert exit_code == 0
    gif_path = gif_dir / "environment_sensing_animation.gif"
    assert gif_path.is_file()
    header = gif_path.read_bytes()[:6]
    assert header in (b"GIF87a", b"GIF89a")
