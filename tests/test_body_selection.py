import hashlib
import json
import shutil
from dataclasses import replace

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
    config = replace(short_config(), rounds=4)
    selection.run_selection(out, config=config)
    saved = read_json(out / "config.json")
    assert saved["planned_rollouts"] == 96
    assert saved["contract_conditions"] is False
    status = read_json(out / "status.json")
    assert status["status"] == "completed"
    assert len(status["candidates"]) == 48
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
        assert [record["round"] for record in first["rounds"]] == [1, 2, 3, 4]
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
        assert len(archive["round"]) == 12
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
        {"rounds": 5},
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


def test_four_round_cli_uses_main_budget_without_running_rollouts(tmp_path, monkeypatch):
    out = tmp_path / "selection"

    def inspect_budget(*args, **kwargs):
        raise ValueError("stop before first rollout")

    monkeypatch.setattr(selection, "_metadata", inspect_budget)
    with pytest.raises(ValueError, match="stop before first rollout"):
        selection.main(["--out", str(out), "--rounds", "4"])
    saved = read_json(out / "config.json")
    assert saved["selection"]["rounds"] == 4
    assert saved["planned_rollouts"] == 432
    assert saved["contract_conditions"] is True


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


def file_hashes(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_checkpoint_resume_matches_continuous_without_repeating_rollouts(
    test_output_dir, monkeypatch
):
    config = short_config()
    continuous = test_output_dir / "continuous"
    paused = test_output_dir / "paused"
    resumed = test_output_dir / "resumed"
    original = runner._run_trial
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["candidate_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_run_trial", capture)
    selection.run_selection(continuous, config=config)
    assert len(calls) == 48
    selection.run_selection(paused, config=config, stop_after_round=1)
    assert len(calls) == 72
    status = read_json(paused / "status.json")
    assert status["status"] == "paused" and status["failure"] is None
    assert sum(row["status"] == "not_run" for row in status["candidates"]) == 12
    assert (paused / "checkpoint.json").is_file()
    before = file_hashes(paused)
    selection.run_selection(resumed, resume_from=paused)
    assert len(calls) == 96
    assert all(":r2:" in name for name in calls[72:])
    assert file_hashes(paused) == before
    assert read_json(resumed / "status.json")["status"] == "completed"
    assert read_json(resumed / "resume.json")["source"] == str(paused.resolve())
    assert read_json(resumed / "source_metadata.json") == read_json(
        paused / "metadata.json"
    )
    for source in continuous.glob("*/*/*/series.json"):
        assert read_json(source) == read_json(resumed / source.relative_to(continuous))
    assert read_json(continuous / "comparison.json") == read_json(
        resumed / "comparison.json"
    )
    np.testing.assert_array_equal(
        np.genfromtxt(continuous / "selection.csv", delimiter=",", names=True),
        np.genfromtxt(resumed / "selection.csv", delimiter=",", names=True),
    )
    # The copied prefix must remain readable without its original directory.
    paused.rename(test_output_dir / "moved_source")
    for entry in read_json(resumed / "status.json")["candidates"]:
        for condition in ("normal", "force"):
            directory = resumed / entry["path"] / condition
            saved = read_json(directory / "result.json")
            assert saved["out_dir"] == str(directory)
            result = runner._candidate_result(
                read_json(directory / "status.json"), directory
            )
            evidence = runner.read_candidate_evidence(
                result,
                read_json(directory / "config.json")["genotype"],
                config.protocol.observation,
                allow_not_applicable=True,
            )
            evaluation = read_json(directory.parent / "evaluation.json")
            assert (
                selection._digest(evidence) == evaluation["evidence_sha256"][condition]
            )


@pytest.fixture(scope="module")
def paused_selection(run_output_root):
    directory = run_output_root / "checkpoint_rejection_source"
    selection.run_selection(
        directory,
        config=selection.SelectionConfig(
            children=1,
            rounds=2,
            seeds=(0,),
            repeats=1,
            protocol=short_config().protocol,
        ),
        stop_after_round=1,
    )
    return directory


@pytest.mark.parametrize(
    "damage",
    ["missing", "corrupt", "schema", "rng", "artifact", "config", "failed", "running"],
)
def test_checkpoint_rejects_incomplete_or_changed_records(
    test_output_dir, paused_selection, monkeypatch, damage
):
    source = test_output_dir / "source"
    shutil.copytree(paused_selection, source)
    checkpoint = source / "checkpoint.json"
    if damage == "missing":
        checkpoint.unlink()
    elif damage == "corrupt":
        checkpoint.write_text("{", encoding="utf-8")
    elif damage == "schema":
        saved = read_json(checkpoint)
        saved["schema_version"] = True
        runner._write_json(checkpoint, saved)
    elif damage == "rng":
        saved = read_json(checkpoint)
        saved["series"][0]["mutation_rng"]["state"]["state"] += 1
        runner._write_json(checkpoint, saved)
    elif damage == "artifact":
        next(source.rglob("frames.jsonl")).unlink()
    elif damage == "config":
        saved = read_json(source / "config.json")
        saved["selection"]["rounds"] = 1
        runner._write_json(source / "config.json", saved)
    else:
        saved = read_json(source / "status.json")
        saved["status"] = damage
        runner._write_json(source / "status.json", saved)
    before = file_hashes(source)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid checkpoint must not execute a rollout")

    monkeypatch.setattr(runner, "_run_trial", unexpected)
    with pytest.raises((selection.SelectionFailure, ValueError, OSError)):
        selection.run_selection(test_output_dir / "rejected", resume_from=source)
    assert file_hashes(source) == before


@pytest.mark.parametrize(
    "field", ["revision", "workspace_diff", "versions", "source_snapshot"]
)
def test_checkpoint_rejects_current_environment_changes(
    test_output_dir, paused_selection, monkeypatch, field
):
    original = selection._metadata

    def changed(out, protocol, **kwargs):
        original(out, protocol, **kwargs)
        data = read_json(out / "metadata.json")
        data[field] = "changed"
        runner._write_json(out / "metadata.json", data)

    monkeypatch.setattr(selection, "_metadata", changed)
    with pytest.raises(selection.SelectionFailure, match="compatibility"):
        selection.run_selection(
            test_output_dir / "rejected", resume_from=paused_selection
        )


def test_checkpoint_is_not_published_when_atomic_replace_fails(
    test_output_dir, monkeypatch
):
    from pathlib import Path

    original = Path.replace

    def fail_checkpoint(self, target):
        if Path(target).name == "checkpoint.json":
            raise OSError("checkpoint publication failed")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", fail_checkpoint)
    with pytest.raises(OSError, match="publication"):
        selection.run_selection(
            test_output_dir / "paused",
            config=selection.SelectionConfig(
                children=1,
                rounds=2,
                seeds=(0,),
                repeats=1,
                protocol=short_config().protocol,
            ),
            stop_after_round=1,
        )
    assert not (test_output_dir / "paused" / "checkpoint.json").exists()
    assert read_json(test_output_dir / "paused" / "status.json")["status"] == "failed"


def test_checkpoint_copy_failure_preserves_source_and_records_failure(
    test_output_dir, paused_selection, monkeypatch
):
    before = file_hashes(paused_selection)

    def fail(*args, **kwargs):
        raise OSError("copy failed")

    monkeypatch.setattr(selection.shutil, "copytree", fail)
    out = test_output_dir / "failed_copy"
    with pytest.raises(OSError, match="copy failed"):
        selection.run_selection(out, resume_from=paused_selection)
    assert file_hashes(paused_selection) == before
    status = read_json(out / "status.json")
    assert status["status"] == "failed"
    assert status["failure"]["stage"] == "artifact"
    assert not (out / "checkpoint.json").exists()


def test_checkpoint_resume_cannot_overwrite_source_or_change_budget(
    test_output_dir, paused_selection
):
    before = file_hashes(paused_selection)
    with pytest.raises(ValueError, match="outside"):
        selection.run_selection(
            paused_selection / "nested", resume_from=paused_selection
        )
    with pytest.raises(ValueError, match="override"):
        selection.run_selection(
            test_output_dir / "changed",
            resume_from=paused_selection,
            config=short_config(),
        )
    with pytest.raises(FileExistsError):
        selection.run_selection(test_output_dir, resume_from=paused_selection)
    assert file_hashes(paused_selection) == before
