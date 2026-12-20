import json
from dataclasses import replace

import matplotlib.image as mpimg
import numpy as np
import pytest
from PIL import Image

from experiments.body_observation import neat_interpreter_evolution as ni
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    NEATGenome,
    NodeGene,
    speciate,
)
from simulation.interpreter_genome import InterpreterGenome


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


def _exaptation_3tissue_genome() -> tuple[NEATGenome, InterpreterGenome]:
    """CPPN has raw[0]=0.75, raw[1]=-0.50, raw[8..10]=[0.0, 0.2, 2.0], raw[11]=0.0.
    With evolved Interpreter (P0 bend->1, P1 bend->0, P2 logits->(8,10,9)):
    - Develops 3-cell hinge body [0 (Stem), 2 (Skeleton), 1 (Muscle)] (whereas default Interpreter grows 6-cell [0,2,2,2,2,2]!).
    - In adult cloning: ON decodes P1 bend=0.75 & P0 bend=-0.50; adult_default_interpreter decodes 0.0; adult_homogenized decodes P0 bend=-0.50 on all 3 cells!
    """
    nodes = (
        NodeGene(18, "identity", 0.75),  # raw[0] = +0.75
        NodeGene(19, "identity", -0.50), # raw[1] = -0.50
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", 0.0),   # bud_gate > 0.5 on unbudded seed or degree-1 tip
        NodeGene(23, "identity", 1.0),   # +x
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),   # raw[7] = 0.0
        NodeGene(26, "identity", 0.0),   # raw[8]
        NodeGene(27, "identity", 0.2),   # raw[9]
        NodeGene(28, "identity", 2.0),   # raw[10]
        NodeGene(29, "identity", 0.0),   # raw[11] = 0.0
        NodeGene(30, "gaussian", 0.0),
        NodeGene(31, "tanh", -3.0),
    )
    conns = (
        ConnectionGene(0, 30, 3.0),
        ConnectionGene(30, 31, 2.0),
        ConnectionGene(14, 31, 2.0),
        ConnectionGene(31, 22, -2.0),
        ConnectionGene(15, 22, -2.0),
    )
    neat_g = _to_neat12(CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30))))
    slot_g = (
        InterpreterGenome.default()
        .with_profile_slots(0, bend=1)
        .with_profile_slots(1, bend=0)
        .with_profile_slots(2, child_profile_logits=(8, 10, 9))
    )
    return neat_g, slot_g


def test_adult_cloning_slot_propagation_and_independent_redevelopment():
    neat_g, slot_g = _exaptation_3tissue_genome()
    cfg = ni.InterpreterArenaConfig(
        condition="interp_diff_full",
        control_steps=30,
        growth_until_interval=10,
        measure_start_interval=20,
        max_cells=6,
    )
    ab = ni.run_interpreter_ablation_assay(neat_g, slot_g, cfg, frame_stride=1)

    # 1. Intact develops [0, 2, 1] (3 cells), whereas redev_default_interpreter independently grows [0, 2, 2, 2, 2, 2] (6 cells, 0 muscle)!
    assert ab["profiles"] == [0, 2, 1] and ab["final_cells"] == 3
    redev = ab["redev_default_interpreter"]
    assert redev["final_cells"] == 6 and redev["muscle_cells"] == 0

    indep_def = ni.evaluate_interpreter_candidate(
        neat_g, InterpreterGenome.default(), cfg
    )
    assert redev["displacement"] == indep_def["displacement"]
    assert redev["final_cells"] == indep_def["final_cells"]

    # 2. Adult arms decode evolved vs default vs homogenized slot_genome accurately (step 1 = bend_series[1]):
    assert ab["adult_propulsion_on"]["bend_series"][1] == pytest.approx([-0.50, 0.0, 0.75])
    assert ab["adult_default_interpreter"]["bend_series"][1] == pytest.approx([0.0, 0.0, 0.0])
    assert ab["adult_homogenized"]["bend_series"][1] == pytest.approx([-0.50, -0.50, -0.50])

    # Verify every cloned cell shares adult.agent.interpreter:
    base_phys = ni.build_interpreter_physics_config(cfg)
    dev_w = ni._InterpreterArenaWorld(
        neat_g.to_cppn(),
        slot_genome=slot_g,
        max_cells=cfg.max_cells,
        physics_config=base_phys,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.measure_start_interval):
        dev_w.step()
    cloned = ni._clone_interpreter_adult_at_rest(
        neat_g.to_cppn(),
        dev_w.snapshot(),
        cfg,
        slot_genome=slot_g,
        drive_off=False,
        physics_config=base_phys,
        homogeneous_mode=False,
        axial_only=False,
    )
    assert all(c.interpreter is cloned.agent.interpreter for c in cloned.cells)

    # 3. In fixed_diff_full (InterpreterGenome.default()), both redev_default_interpreter and adult_default_interpreter match intact!
    cfg_fixed = replace(cfg, condition="fixed_diff_full")
    ab_fixed = ni.run_interpreter_ablation_assay(
        neat_g, InterpreterGenome.default(), cfg_fixed, frame_stride=1
    )
    assert ab_fixed["redev_default_interpreter"]["displacement"] == ab_fixed["continuous_displacement"]
    assert ab_fixed["adult_default_interpreter"] == ab_fixed["adult_propulsion_on"]


def test_rng_isolation_crossover_invariance_and_repeat_perturbation_guard(tmp_path):
    # 1. Speciation depends purely on NEATGenome, invariant to distinct InterpreterGenomes:
    neat_g, slot_g = _exaptation_3tissue_genome()
    pop_cppn = [neat_g, neat_g.copy()]
    sp_a = speciate(pop_cppn, CompatibilityConfig())
    sp_b = speciate(pop_cppn, CompatibilityConfig())
    assert sp_a.assignments == sp_b.assignments == (0, 0)
    assert slot_g != InterpreterGenome.default()

    # 2. Zero-mutation RNG stream parity: with slot_mutation_prob=0.0, interp_diff_full reproduces fixed_diff_full identically!
    zero_mut_cfg = ni.InterpreterArenaConfig(
        population_size=4,
        generations=2,
        selected_parents=2,
        crossover_prob=1.0,
        slot_mutation_prob=0.0,
        control_steps=16,
        growth_until_interval=5,
        measure_start_interval=8,
        max_cells=6,
        trial_timeout_seconds=90.0,
    )
    dir_interp0 = tmp_path / "interp_zero"
    dir_fixed = tmp_path / "fixed"
    ni.run_interpreter_trial(replace(zero_mut_cfg, condition="interp_diff_full"), dir_interp0)
    ni.run_interpreter_trial(replace(zero_mut_cfg, condition="fixed_diff_full"), dir_fixed)
    rows_i0 = _read_jsonl(dir_interp0 / "candidates.jsonl")
    rows_fx = _read_jsonl(dir_fixed / "candidates.jsonl")
    assert [r["genotype"] for r in rows_i0] == [r["genotype"] for r in rows_fx]
    assert [r["displacement"] for r in rows_i0] == [r["displacement"] for r in rows_fx]
    assert _read_json(dir_interp0 / "parent_pools.json") == _read_json(dir_fixed / "parent_pools.json")

    # 3. Sexual vs asexual crossover check + small 4-condition suite + repeat perturbation failure:
    small_cfg = replace(zero_mut_cfg, slot_mutation_prob=0.20)
    suite_dir = tmp_path / "suite"
    analysis_dir = tmp_path / "analysis"
    ni.execute_interpreter_suite(
        suite_dir,
        seeds=(0,),
        conditions=ni.CONDITIONS,
        template=small_cfg,
    )
    # Check Gen >= 1 crossover records in sexual vs asexual:
    sex_rows = _read_jsonl(suite_dir / "first" / "interp_diff_full" / "seed_0" / "candidates.jsonl")
    asex_rows = _read_jsonl(suite_dir / "first" / "interp_diff_asexual" / "seed_0" / "candidates.jsonl")
    assert all(r["interpreter_crossover"] is not None for r in sex_rows if r["generation"] > 0)
    assert all(r["interpreter_crossover"] is None and r["crossover"] is None for r in asex_rows if r["generation"] > 0)

    summary = ni.compare_interpreter_suite(suite_dir, analysis_dir, compare_timeout_seconds=90.0)
    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True
    assert summary["initial_populations_match"] is True
    for png_name in ("comparison.png", "anatomy_gallery.png"):
        img = mpimg.imread(analysis_dir / png_name)
        assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
    with Image.open(analysis_dir / "best_gaits.gif") as gif:
        assert gif.format == "GIF"
        assert getattr(gif, "n_frames", 1) >= 2

    # Perturbing one single interpreter locus in repeat candidates.jsonl MUST fail verification!
    rep_jsonl = suite_dir / "repeat" / "interp_diff_full" / "seed_0" / "candidates.jsonl"
    rep_rows = _read_jsonl(rep_jsonl)
    old_bend = rep_rows[-1]["interpreter_genotype"]["profiles"]["1"]["bend"]
    rep_rows[-1]["interpreter_genotype"]["profiles"]["1"]["bend"] = (int(old_bend) + 1) % 12
    rep_jsonl.write_text(
        "\n".join(json.dumps(r) for r in rep_rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeat mismatch"):
        ni.compare_interpreter_suite(suite_dir, tmp_path / "bad_analysis", compare_timeout_seconds=90.0)
