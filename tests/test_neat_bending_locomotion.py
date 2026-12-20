import json
import math
from dataclasses import replace

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_bending_locomotion as nb
from simulation.bending_organism import BendingOrganismWorld
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _to_neat12(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        18,
        12,
        tuple(range(18, 30)),
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def _oscillating_bend_only_3tissue_genome() -> NEATGenome:
    """Develops [0 (stem), 2 (skeleton), 1 (muscle)] with contraction==0 and time-varying nonzero bend."""
    nodes = (
        NodeGene(18, "tanh", 0.25),      # state[0]
        NodeGene(19, "tanh", -0.10),     # state[1]
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 1.0),   # bud_gate
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),   # contraction strictly 0.0!
        NodeGene(26, "identity", 0.0),
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 2.0),   # skeleton at dev_x=0
        NodeGene(29, "tanh", 0.20),      # bend driven by state[0] (nonzero & oscillating!)
        NodeGene(30, "gaussian", -2.0),  # ~1 at dev_x=1 -> muscle
    )
    conns = (
        ConnectionGene(2, 18, 0.85),
        ConnectionGene(3, 18, -0.95),
        ConnectionGene(2, 19, 0.95),
        ConnectionGene(3, 19, 0.85),
        ConnectionGene(0, 30, 2.0),
        ConnectionGene(30, 27, 5.0),
        ConnectionGene(2, 29, 1.4),
    )
    return _to_neat12(CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30))))


def _branched_degree3_genome() -> CPPNGenome:
    """Seed cell buds 3 neighbors (+x, +y, -y) creating a degree-3 pivot with 3*2/2 = 3 canonical hinges."""
    # Use state[0] to rotate budding direction across intervals 0, 1, 2, then stop!
    nodes = (
        NodeGene(18, "identity", 1.0),   # state[0] increments 0 -> 1 -> 2 -> 3
        NodeGene(19, "identity", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 2.0),   # bud only on seed (dev_x==0 & dev_y==0) while state[0] < 3
        NodeGene(23, "sin", math.pi / 2),  # dx = cos(2.0 * state[0])
        NodeGene(24, "sin", 0.0),        # dy = sin(2.0 * state[0])
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", 0.0),
        NodeGene(27, "identity", 2.0),   # children are muscle (can_bud=False) so ONLY seed buds!
        NodeGene(28, "identity", 0.0),
        NodeGene(29, "identity", 0.5),
    )
    conns = (
        ConnectionGene(2, 18, 1.0),
        ConnectionGene(2, 22, -0.6),     # stops after 3 births (state[0]=3 -> 2.0 - 1.8 = 0.2 <= 0.5)
        ConnectionGene(2, 23, 2.0),
        ConnectionGene(2, 24, 2.0),
    )
    return CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))


def test_output29_isolation_branched_hinges_and_adult_cloning():
    # 1. Branched degree-3 pivot produces exact 3 canonical hinges:
    w_branch = BendingOrganismWorld(_branched_degree3_genome(), max_cells=8)
    for _ in range(5):
        w_branch.step()
    assert len(w_branch.cells) == 4
    assert len(w_branch.physics_solver.hinges) == 3
    pivots = [h.pivot for h in w_branch.physics_solver.hinges]
    assert pivots == ["cell-000000", "cell-000000", "cell-000000"]
    assert all(h.first < h.second for h in w_branch.physics_solver.hinges)

    # 2. Output-29-only oscillating 3-tissue genome + adult cloning & 6-arm ablation invariants:
    genome = _oscillating_bend_only_3tissue_genome()
    cfg = nb.BendingArenaConfig(
        condition="bend_diff_full",
        control_steps=115,
        growth_until_interval=35,
        measure_start_interval=95,
        max_cells=6,
    )
    dev_w = nb._BendingArenaWorld(
        genome.to_cppn(),
        max_cells=cfg.max_cells,
        physics_config=nb.build_bending_physics_config(cfg),
        homogeneous_mode=False,
        axial_only=False,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.measure_start_interval):
        dev_w.step()
    snap95 = dev_w.snapshot()
    assert [c["profile"] for c in snap95["cells"]] == [0, 2, 1]
    assert len(snap95["hinges"]) == 1
    # Contraction is strictly 0.0; stem & muscle have nonzero applied_bend while skeleton (index 1) has 0.0!
    assert [c["applied_contraction"] for c in snap95["cells"]] == [0.0, 0.0, 0.0]
    bend94 = [float(c["applied_bend"]) for c in snap95["cells"]]
    assert abs(bend94[0]) > 0.05 and bend94[1] == 0.0 and abs(bend94[2]) > 0.05

    # Clone with hinges vs axial_only:
    base_phys = nb.build_bending_physics_config(cfg)
    c_bend = nb._clone_bending_adult_at_rest(
        genome.to_cppn(),
        snap95,
        cfg,
        drive_off=False,
        physics_config=base_phys,
        homogeneous_mode=False,
        axial_only=False,
    )
    c_axial = nb._clone_bending_adult_at_rest(
        genome.to_cppn(),
        snap95,
        cfg,
        drive_off=False,
        physics_config=base_phys,
        homogeneous_mode=False,
        axial_only=True,
    )
    assert all(np.array_equal(c.velocity, [0.0, 0.0]) for c in c_bend.cells)
    assert c_bend.physics_solver.hinges == dev_w.physics_solver.hinges
    assert len(c_axial.physics_solver.hinges) == 0

    # 3. 6-arm ablation invariants across conditions:
    ab_diff = nb.run_bending_ablation_assay(genome, cfg, frame_stride=1)
    assert ab_diff["adult_isotropic"]["displacement"] <= 1e-11
    # Frozen-drive must match exact interval-94 applied commands throughout adulthood, while ON varies and OFF is 0:
    fr_bends = ab_diff["adult_frozen_drive"]["bend_series"]
    on_bends = ab_diff["adult_propulsion_on"]["bend_series"]
    off_bends = ab_diff["adult_drive_off"]["bend_series"]
    assert all(row == pytest.approx(bend94) for row in fr_bends)
    assert np.max(np.ptp(np.asarray(on_bends), axis=0)) > 0.2
    assert all(row == [0.0, 0.0, 0.0] for row in off_bends)
    # Because contraction==0 everywhere, adult_axial_only (hinges=()) has zero applied_bend and zero active drive!
    assert all(row == [0.0, 0.0, 0.0] for row in ab_diff["adult_axial_only"]["bend_series"])
    assert ab_diff["adult_propulsion_on"]["displacement"] > ab_diff["adult_axial_only"]["displacement"] + 1e-4

    # In axial_diff_full, physically disconnected bend slot must report bend_sign_flips == 0 and has_oscillating_cell is False!
    ev_ax = nb.evaluate_bending_candidate(genome, replace(cfg, condition="axial_diff_full"))
    assert ev_ax["bend_sign_flips"] == 0 and ev_ax["has_oscillating_cell"] is False

    # bend_homo_full: adult_homogenized == adult_propulsion_on
    ab_homo = nb.run_bending_ablation_assay(
        genome, replace(cfg, condition="bend_homo_full"), frame_stride=1
    )
    assert ab_homo["adult_homogenized"] == ab_homo["adult_propulsion_on"]

    # axial_diff_full: adult_axial_only == adult_propulsion_on
    ab_ax = nb.run_bending_ablation_assay(
        genome, replace(cfg, condition="axial_diff_full"), frame_stride=1
    )
    assert ab_ax["adult_axial_only"] == ab_ax["adult_propulsion_on"]


def test_four_condition_gen0_identity_and_small_suite_artifacts(tmp_path):
    template = nb.BendingArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        control_steps=16,
        growth_until_interval=5,
        measure_start_interval=8,
        max_cells=6,
        trial_timeout_seconds=90.0,
    )
    suite_dir = tmp_path / "suite"
    analysis_dir = tmp_path / "analysis"
    nb.execute_bending_suite(
        suite_dir,
        seeds=(0,),
        conditions=nb.CONDITIONS,
        template=template,
    )
    summary = nb.compare_bending_suite(
        suite_dir, analysis_dir, compare_timeout_seconds=90.0
    )
    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True
    assert summary["initial_populations_match"] is True
    assert summary["trials"] == 8  # 4 conditions x 1 seed x 2 replicates
    assert summary["ablation_rollouts"] == 8 * 7  # 1 continuous + 6 adult arms

    for png_name in ("comparison.png", "anatomy_gallery.png"):
        img = mpimg.imread(analysis_dir / png_name)
        assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    with Image.open(analysis_dir / "best_gaits.gif") as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) >= 2
