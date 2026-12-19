import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.cppn_diagnostic import neat
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATConnectionGene,
    NEATGenome,
    NodeGene,
    Species,
    SpeciationResult,
    StructuralMutationConfig,
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _const_genome(y0: float, y1: float) -> NEATGenome:
    return NEATGenome(
        input_size=2,
        output_size=2,
        nodes=(NodeGene(2, "identity", y0), NodeGene(3, "identity", y1)),
        connections=(),
        output_ids=(2, 3),
    )


def _grid_delta_genome(xk: float, yk: float, channel: int, amp: float = 1.0) -> NEATGenome:
    """Construct a pure CPPN whose channel output is `amp` at (xk, yk) and ~0 elsewhere on the 5x5 grid."""
    scale = 20.0
    # Node 2: gaussian(20*(x - xk)); Node 3: gaussian(20*(y - yk))
    # Node 4: gaussian(10*g_x + 10*g_y - 20) == 1 at (xk, yk), <= exp(-100) elsewhere.
    nodes = (
        NodeGene(2, "gaussian", -scale * xk),
        NodeGene(3, "gaussian", -scale * yk),
        NodeGene(4, "gaussian", -20.0),
        NodeGene(6, "identity", 0.0),
        NodeGene(7, "identity", 0.0),
    )
    target_out = 6 if channel == 0 else 7
    conns = (
        NEATConnectionGene(0, 2, scale, 0, True),
        NEATConnectionGene(1, 3, scale, 1, True),
        NEATConnectionGene(2, 4, 10.0, 2, True),
        NEATConnectionGene(3, 4, 10.0, 3, True),
        NEATConnectionGene(4, target_out, amp, 4, True),
    )
    return NEATGenome(2, 2, nodes, conns, (6, 7))


def test_composite_evaluator_checks_both_outputs_all_25_points_and_overflow():
    assert len(neat.GRID_INPUTS) == 25
    assert len(set(neat.GRID_INPUTS)) == 25

    err_00 = neat.evaluate_composite_pattern(_const_genome(0.0, 0.0))
    err_01 = neat.evaluate_composite_pattern(_const_genome(0.0, 1.0))
    # t1(x, y) is odd under (x, y) -> (-x, -y), so sum(t1) == 0 and MSE increases by 25/50 = 0.5.
    assert err_01 - err_00 == pytest.approx(0.5, rel=1e-13, abs=1e-13)

    # Every single one of the 25 grid points and both output channels must contribute exact delta/50.
    for (xk, yk), (t0, t1) in zip(neat.GRID_INPUTS, neat.GRID_TARGETS):
        g_ch0 = _grid_delta_genome(xk, yk, channel=0, amp=1.0)
        expected_delta_0 = ((1.0 - t0) ** 2 - (0.0 - t0) ** 2) / 50.0
        assert neat.evaluate_composite_pattern(g_ch0) - err_00 == pytest.approx(
            expected_delta_0, rel=1e-12, abs=1e-13
        )
        g_ch1 = _grid_delta_genome(xk, yk, channel=1, amp=1.0)
        expected_delta_1 = ((1.0 - t1) ** 2 - (0.0 - t1) ** 2) / 50.0
        assert neat.evaluate_composite_pattern(g_ch1) - err_00 == pytest.approx(
            expected_delta_1, rel=1e-12, abs=1e-13
        )

    # Overflow solely on the second output channel (1e200 ** 2 -> inf) must raise FloatingPointError.
    overflow_second = _const_genome(0.0, 1e200)
    with pytest.raises(FloatingPointError):
        neat.evaluate_composite_pattern(overflow_second)


def test_parent_pool_allocation_and_species_representative_update():
    g_a0 = _const_genome(0.0, 0.0)
    g_a1 = _const_genome(0.1, 0.0)
    g_b2 = _const_genome(0.0, 0.2)
    candidates = [
        neat.EvaluatedCandidate("g0:i0", 0, g_a0, 0.1, species_id=10),
        neat.EvaluatedCandidate("g0:i1", 1, g_a1, 0.2, species_id=10),
        neat.EvaluatedCandidate("g0:i2", 2, g_b2, 0.9, species_id=11),
    ]
    speciated_pool = neat.select_parent_pool(candidates, 2, speciated=True)
    global_pool = neat.select_parent_pool(candidates, 2, speciated=False)
    assert [c.slot for c in speciated_pool] == [0, 2]
    assert [c.slot for c in global_pool] == [0, 1]

    # Representative update selects lowest error in species, breaking ties by lowest slot.
    tie_candidates = [
        neat.EvaluatedCandidate("g0:i0", 0, g_a0, 0.8, species_id=5),
        neat.EvaluatedCandidate("g0:i1", 1, g_a1, 0.1, species_id=5),
        neat.EvaluatedCandidate("g0:i2", 2, g_b2, 0.1, species_id=5),
    ]
    sp_result = SpeciationResult(
        assignments=(5, 5, 5),
        species=(Species(5, g_a0, (0, 1, 2)),),
        next_species_id=6,
    )
    updated_reps = neat.update_species_representatives(tie_candidates, sp_result)
    assert updated_reps == ((5, g_a1),)


def test_small_suite_matches_standalone_trial_and_detects_tampering(tmp_path):
    template = neat.NEATDiagnosticConfig(
        population_size=6,
        generations=3,
        selected_parents=3,
        timeout_seconds=15.0,
    )
    suite_root = tmp_path / "suite_runs"
    analysis_out = tmp_path / "analysis"
    neat.execute_neat_suite(
        suite_root, seeds=(0, 1), template=template, suite_timeout_seconds=60.0
    )
    summary = neat.compare_neat_suite(suite_root, analysis_out)

    assert summary["status"] == "completed"
    assert summary["repeat_matches"] is True
    assert summary["initial_populations_match"] is True
    assert (analysis_out / "summary.json").is_file()
    assert (analysis_out / "comparison.png").is_file()

    # Standalone trial must match the corresponding trial executed inside execute_neat_suite.
    standalone_dir = tmp_path / "standalone_full_s1"
    neat.run_neat_diagnostic(
        replace(template, seed=1, condition="neat_full"), standalone_dir
    )
    suite_trial_dir = suite_root / "first" / "neat_full" / "seed_1"
    assert _read_jsonl(standalone_dir / "candidates.jsonl") == _read_jsonl(
        suite_trial_dir / "candidates.jsonl"
    )
    assert _read_json(standalone_dir / "tracker.json") == _read_json(
        suite_trial_dir / "tracker.json"
    )

    # Check required candidate record schema and provenance inclusion of neat.py.
    sample_rows = _read_jsonl(suite_trial_dir / "candidates.jsonl")
    expected_keys = {
        "candidate_id",
        "generation",
        "slot",
        "species_id",
        "selection_used_species",
        "mate_mode",
        "parent_ids",
        "rng_seeds",
        "crossover",
        "mutations",
        "structural_mutation",
        "genotype",
        "error",
    }
    assert set(sample_rows[-1].keys()) == expected_keys
    prov = _read_json(suite_trial_dir / "provenance.json")
    recorded_paths = {entry["path"].replace("\\", "/") for entry in prov["sources"]}
    assert "experiments/cppn_diagnostic/neat.py" in recorded_paths

    # Tamper 1: modify second parent ID on a crossover candidate in repeat -> must fail.
    repeat_candidates_path = suite_root / "repeat" / "neat_full" / "seed_1" / "candidates.jsonl"
    orig_text = repeat_candidates_path.read_text(encoding="utf-8")
    rows = _read_jsonl(repeat_candidates_path)
    mated_idx = next(i for i, r in enumerate(rows) if len(r["parent_ids"]) == 2)
    rows[mated_idx]["parent_ids"][1] = "g0:i999"
    repeat_candidates_path.write_text(
        "\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeat mismatch"):
        neat.compare_neat_suite(suite_root, tmp_path / "tamper_parent")
    repeat_candidates_path.write_text(orig_text, encoding="utf-8")

    # Tamper 2: modify species_id in repeat -> must fail.
    rows = _read_jsonl(repeat_candidates_path)
    rows[-1]["species_id"] = rows[-1]["species_id"] + 99
    repeat_candidates_path.write_text(
        "\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeat mismatch"):
        neat.compare_neat_suite(suite_root, tmp_path / "tamper_species")
    repeat_candidates_path.write_text(orig_text, encoding="utf-8")

    # Tamper 3: modify tracker.json in repeat -> must fail.
    repeat_tracker_path = suite_root / "repeat" / "neat_full" / "seed_1" / "tracker.json"
    orig_tracker = repeat_tracker_path.read_text(encoding="utf-8")
    t_data = _read_json(repeat_tracker_path)
    t_data["next_node_id"] += 5
    repeat_tracker_path.write_text(json.dumps(t_data), encoding="utf-8")
    with pytest.raises(ValueError, match="tracker"):
        neat.compare_neat_suite(suite_root, tmp_path / "tamper_tracker")
    repeat_tracker_path.write_text(orig_tracker, encoding="utf-8")


def test_invalid_config_and_timeout_are_reported_distinctly(tmp_path):
    with pytest.raises(ValueError):
        neat.NEATDiagnosticConfig(selected_parents=1, crossover_prob=0.75)
    with pytest.raises(ValueError):
        neat.NEATDiagnosticConfig(condition="unknown")  # type: ignore[arg-type]

    tiny_timeout = neat.NEATDiagnosticConfig(
        population_size=8, generations=5, selected_parents=4, timeout_seconds=1e-9
    )
    out = tmp_path / "timeout_trial"
    with pytest.raises(TimeoutError):
        neat.run_neat_diagnostic(tiny_timeout, out)
    status = _read_json(out / "status.json")
    assert status["status"] == "failed"
    assert status["failure"]["kind"] == "timeout"
