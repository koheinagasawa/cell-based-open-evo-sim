import json

import numpy as np
import pytest

from experiments.body_observation import disturbance, runner, selection


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def short_config():
    return selection.SelectionConfig(
        children=1,
        rounds=2,
        seeds=(0,),
        protocol=disturbance.DisturbanceConfig(
            start_interval=2,
            pulse_intervals=2,
            observation=runner.ObservationConfig(control_steps=6),
        ),
    )


def candidate(role, score, *, eligible=True):
    return {
        "candidate_id": role,
        "role": role,
        "status": "eligible" if eligible else "ineligible",
        "score": score,
        "reason": None if eligible else "no_physical_bond",
    }


def test_best_selection_preserves_parent_on_exact_tie_and_child_order():
    rng = np.random.default_rng(4)
    rows = [candidate("child_1", 1.0), candidate("parent", 1.0)]
    assert selection.choose_candidate(rows, "selected", rng)["role"] == "parent"
    rows = [
        candidate("parent", 2.0),
        candidate("child_1", 1.0),
        candidate("child_2", 1.0),
    ]
    assert selection.choose_candidate(rows, "selected", rng)["role"] == "child_1"
    rows[2]["score"] = np.nextafter(1.0, 0.0)
    assert selection.choose_candidate(rows, "selected", rng)["role"] == "child_2"


def test_random_selection_uses_all_eligible_candidates_without_score_weighting():
    rows = [
        candidate("parent", 0.0),
        candidate("child_1", None, eligible=False),
        candidate("child_2", 100.0),
    ]
    rng, reference = np.random.default_rng(3), np.random.default_rng(3)
    eligible = [rows[0], rows[2]]
    for _ in range(20):
        assert (
            selection.choose_candidate(rows, "random", rng)
            == eligible[int(reference.integers(2))]
        )


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, True, None])
def test_invalid_scores_cannot_be_ranked(score):
    with pytest.raises(selection.SelectionFailure):
        selection.choose_candidate(
            [candidate("parent", score)], "selected", np.random.default_rng(0)
        )


def test_all_ineligible_is_explicit_interruption_not_zero_score():
    with pytest.raises(selection.SelectionFailure, match="all_ineligible"):
        selection.choose_candidate(
            [candidate("parent", None, eligible=False)],
            "selected",
            np.random.default_rng(0),
        )


def test_bounded_series_records_lineage_replays_and_plot_data(test_output_dir):
    out = test_output_dir / "selection"
    config = short_config()
    selection.run_selection(out, config=config)
    saved = read_json(out / "config.json")
    assert saved["planned_rollouts"] == 48
    assert saved["contract_conditions"] is False
    status = read_json(out / "status.json")
    assert status["status"] == "completed"
    assert len(status["candidates"]) == 24
    assert all(
        row["status"] in ("eligible", "ineligible") for row in status["candidates"]
    )
    comparison = read_json(out / "comparison.json")
    assert len(comparison["replay_matches"]) == 3
    assert all(comparison["replay_matches"].values())
    founder = runner.initial_genome(0).to_dict()
    for condition in selection.CONDITIONS:
        first = read_json(out / condition / "seed_0" / "normal" / "series.json")
        second = read_json(out / condition / "seed_0" / "replay" / "series.json")
        assert first == second
        assert first["founder"] == founder
        assert len(first["rounds"]) == 2
        previous = first["founder_id"]
        for round_record in first["rounds"]:
            rows = round_record["candidates"]
            assert len(rows) == 2
            assert all(row["source_id"] == previous for row in rows)
            winner = next(
                row
                for row in rows
                if row["candidate_id"] == round_record["selected_id"]
            )
            previous = winner["candidate_id"]
            if condition != "random":
                assert winner["score"] == min(
                    row["score"] for row in rows if row["status"] == "eligible"
                )
            if condition == "copy":
                assert all(row["genotype"] == founder for row in rows)
                assert all(row["mutation"] == [] for row in rows)
                assert winner["role"] == "parent"
        assert first["rounds"][1]["candidates"][0]["genotype"] == next(
            row["genotype"]
            for row in first["rounds"][0]["candidates"]
            if row["candidate_id"] == first["rounds"][0]["selected_id"]
        )
    with np.load(out / "selection.npz", allow_pickle=False) as archive:
        assert len(archive["round"]) == 6
        assert np.isfinite(archive["selected_score"]).all()
    csv = np.genfromtxt(out / "selection.csv", delimiter=",", names=True)
    with np.load(out / "selection.npz", allow_pickle=False) as archive:
        for name in archive.files:
            np.testing.assert_array_equal(csv[name], archive[name])
    assert (out / "selection.png").is_file()
    metadata = read_json(out / "metadata.json")
    assert metadata["mode"] == "selection"
    assert metadata["initialization"]["rollout_seed"] == 0
    assert any(
        item["path"].endswith("selection.py") for item in metadata["source_snapshot"]
    )


def test_pair_score_is_maximum_absolute_saved_distance_response(test_output_dir):
    out = test_output_dir / "candidate"
    protocol = short_config().protocol
    result = selection.evaluate_candidate(
        runner.initial_genome(0), out, protocol=protocol, candidate_id="test"
    )
    baseline = runner._read_records(out / "normal" / "frames.jsonl")
    loaded = runner._read_records(out / "force" / "frames.jsonl")
    target = loaded[-1]["disturbance_target"]["cell_ids"]

    def lengths(frames):
        values = []
        for frame in frames[protocol.start_interval :]:
            cells = {cell["id"]: cell for cell in frame["cells"]}
            values.append(
                np.linalg.norm(
                    np.array(cells[target[1]]["position"])
                    - cells[target[0]]["position"]
                )
            )
        return np.array(values)

    expected = lengths(loaded) - lengths(baseline)
    assert result["status"] == "eligible"
    assert result["score"] == float(np.max(np.abs(expected)))
    assert result["samples"] == 5
    with np.load(out / "responses.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["length_response"], expected)
    assert read_json(out / "evaluation.json") == result


def test_missing_bond_is_ineligible_with_partial_evidence_not_a_score(test_output_dir):
    out = test_output_dir / "candidate"
    result = selection.evaluate_candidate(
        runner.initial_genome(1),
        out,
        protocol=short_config().protocol,
        candidate_id="no-bond",
    )
    assert result["status"] == "ineligible"
    assert result["score"] is None
    assert result["reason"] == "no_physical_bond"
    assert set(result["evidence_sha256"]) == {"normal", "force"}
    for condition in ("normal", "force"):
        status = read_json(out / condition / "status.json")
        assert status["reason"] == "not_applicable"
        assert status["completed_control_intervals"] == 2
        assert (out / condition / "failure.json").is_file()


def test_timeout_interrupts_without_selecting_or_retrying(test_output_dir, monkeypatch):
    original = runner._run_trial
    calls = []

    def fail(*args, **kwargs):
        record = original(*args, **kwargs)
        calls.append(record)
        record.update(status="failed", reason="timeout")
        return record

    monkeypatch.setattr(runner, "_run_trial", fail)
    out = test_output_dir / "selection"
    with pytest.raises(selection.SelectionFailure, match="timeout"):
        selection.run_selection(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["status"] == "failed"
    assert len(calls) == 1
    assert all(row["status"] == "not_run" for row in status["candidates"][1:])


def test_replay_checks_cell_state_not_just_scores(test_output_dir, monkeypatch):
    original = runner.read_candidate_evidence

    def changed(result, *args, **kwargs):
        evidence = original(result, *args, **kwargs)
        if "replay" in result.out_dir.parts:
            evidence["frames"][-1]["cells"][0]["state"][0] += 0.1
        return evidence

    monkeypatch.setattr(runner, "read_candidate_evidence", changed)
    out = test_output_dir / "selection"
    with pytest.raises(selection.SelectionFailure, match="replay"):
        selection.run_selection(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["status"] == "failed"
    assert any(row["status"] == "not_run" for row in status["candidates"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"children": 0},
        {"children": True},
        {"rounds": 3},
        {"seeds": (0, 0)},
        {"seeds": (True,)},
        {"seeds": ()},
        {"repeats": 3},
        {"protocol": None},
    ],
)
def test_invalid_budgets_are_rejected(kwargs):
    with pytest.raises(ValueError):
        selection.SelectionConfig(**kwargs)


def test_existing_output_is_not_overwritten(test_output_dir):
    with pytest.raises(FileExistsError):
        selection.run_selection(test_output_dir, config=short_config())


def test_default_budget_is_exactly_216_rollouts():
    config = selection.SelectionConfig()
    assert (
        len(selection.CONDITIONS)
        * len(config.seeds)
        * config.repeats
        * config.rounds
        * (config.children + 1)
        * 2
    ) == 216


def test_all_ineligible_stops_series_without_mutation_retries(
    test_output_dir, monkeypatch
):
    silent = runner.initial_genome(1)
    calls = []

    def unchanged(self, config, rng):
        calls.append(self.to_dict())
        return type(self).from_dict(self.to_dict()), ()

    monkeypatch.setattr(runner, "initial_genome", lambda seed: silent)
    monkeypatch.setattr(type(silent), "mutate", unchanged)
    out = test_output_dir / "selection"
    with pytest.raises(selection.SelectionFailure, match="all_ineligible"):
        selection.run_selection(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["reason"] == "all_ineligible"
    assert len(calls) == 1
    assert all(row["status"] == "ineligible" for row in status["candidates"][:2])
    assert all(row["status"] == "not_run" for row in status["candidates"][2:])
    record = read_json(out / "selected" / "seed_0" / "normal" / "series.json")
    assert record["rounds"][0]["selected_id"] is None
    assert record["rounds"][0]["candidates"][1]["mutation"] == []


def test_missing_metrics_interrupts_instead_of_scoring(test_output_dir, monkeypatch):
    original = runner.read_candidate_evidence

    def missing(result, *args, **kwargs):
        (result.out_dir / "metrics.csv").unlink()
        return original(result, *args, **kwargs)

    monkeypatch.setattr(runner, "read_candidate_evidence", missing)
    out = test_output_dir / "selection"
    with pytest.raises(FileNotFoundError):
        selection.run_selection(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "artifact"
    assert all(row["status"] == "not_run" for row in status["candidates"][1:])


def test_no_bond_partial_evidence_requires_explicit_reader_permission(test_output_dir):
    out = test_output_dir / "candidate"
    protocol = short_config().protocol
    genome = runner.initial_genome(1)
    selection.evaluate_candidate(genome, out, protocol=protocol, candidate_id="no-bond")
    directory = out / "normal"
    result = runner._candidate_result(read_json(directory / "status.json"), directory)
    with pytest.raises(runner.ObservationMismatch):
        runner.read_candidate_evidence(result, genome.to_dict(), protocol.observation)
    saved = runner.read_candidate_evidence(
        result, genome.to_dict(), protocol.observation, allow_not_applicable=True
    )
    assert len(saved["frames"]) == protocol.start_interval + 1


def test_unmatched_preload_state_is_not_a_valid_score(test_output_dir, monkeypatch):
    original = runner.read_candidate_evidence

    def changed(result, *args, **kwargs):
        evidence = original(result, *args, **kwargs)
        if result.out_dir.name == "force":
            evidence["frames"][0]["cells"][0]["state"][0] += 0.1
        return evidence

    monkeypatch.setattr(runner, "read_candidate_evidence", changed)
    out = test_output_dir / "candidate"
    with pytest.raises(selection.SelectionFailure, match="prefix"):
        selection.evaluate_candidate(
            runner.initial_genome(0),
            out,
            protocol=short_config().protocol,
            candidate_id="mismatch",
        )
    assert not (out / "evaluation.json").exists()
