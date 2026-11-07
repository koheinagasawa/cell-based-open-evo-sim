import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.body_observation import inheritance, runner
from simulation.cppn import MutationConfig


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def short_config():
    return runner.ObservationConfig(control_steps=3)


def test_fixed_inheritance_preserves_lineage_and_replay(test_output_dir):
    out = test_output_dir / "inheritance"
    inheritance.run_inheritance(out, config=short_config())
    cohort = read_json(out / "cohort.json")
    parent = runner.initial_genome(0)
    child, changes = parent.mutate(
        MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1),
        np.random.Generator(np.random.PCG64(np.random.SeedSequence(1))),
    )
    assert cohort["parent"]["genotype"] == parent.to_dict()
    assert cohort["mutated"]["genotype"] == child.to_dict()
    assert cohort["copy"]["genotype"] == parent.to_dict()
    assert len(cohort["mutated"]["mutations"]) == len(changes) > 0
    assert cohort["mutated"]["parent_id"] == cohort["parent"]["candidate_id"]
    assert cohort["copy"]["parent_id"] == cohort["parent"]["candidate_id"]
    assert cohort["copy"]["mutations"] == []
    assert cohort["parent"]["generation"] == 0
    assert cohort["mutated"]["generation"] == cohort["copy"]["generation"] == 1
    config = read_json(out / "config.json")
    assert config["initialization_seed"] == config["rollout_seed"] == 0
    assert config["mutation_seed"] == 1
    assert config["contract_conditions"] is False
    status = read_json(out / "status.json")
    assert status["status"] == "completed"
    assert len(status["runs"]) == 6
    assert all(row["status"] == "completed" for row in status["runs"])
    comparison = read_json(out / "comparison.json")
    assert comparison["parent_unchanged"]
    assert comparison["copy_matches_parent"]
    assert all(comparison["replay_matches"].values())
    assert comparison["mutated_vs_parent"]["changed_frames"] > 0
    metadata = read_json(out / "metadata.json")
    assert metadata["mode"] == "inheritance"
    assert any(
        source["path"].endswith("inheritance.py")
        for source in metadata["source_snapshot"]
    )
    for row in status["runs"]:
        directory = out / row["path"]
        saved = read_json(directory / "result.json")
        assert saved["seed"] == 0 and saved["status"] == "completed"
        assert saved["completed_control_intervals"] == 3
        assert (directory / "frames.jsonl").is_file()
        assert (directory / "events.jsonl").is_file()
        assert (directory / "metrics.csv").is_file()
        assert (directory / "metrics.npz").is_file()


def test_repeat_generation_and_semantic_comparison_are_deterministic(test_output_dir):
    first, second = test_output_dir / "first", test_output_dir / "second"
    inheritance.run_inheritance(first, config=short_config())
    inheritance.run_inheritance(second, config=short_config())
    assert read_json(first / "cohort.json") == read_json(second / "cohort.json")
    assert read_json(first / "comparison.json") == read_json(second / "comparison.json")


@pytest.mark.parametrize("reason", ["numerical_failure", "timeout"])
def test_failed_rollout_interrupts_and_preserves_unexecuted_runs(
    test_output_dir, monkeypatch, reason
):
    original = runner.run_candidate

    def fail(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, status="failed", reason=reason)

    monkeypatch.setattr(runner, "run_candidate", fail)
    out = test_output_dir / reason
    with pytest.raises(inheritance.InheritanceFailure, match=reason):
        inheritance.run_inheritance(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "execution"
    assert status["failure"]["reason"] == reason
    assert status["runs"][0]["status"] == "failed"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])
    assert not (out / "parent" / "replay").exists()


@pytest.mark.parametrize("artifact", ["frames.jsonl", "events.jsonl", "metrics.npz"])
def test_missing_artifacts_are_failures_not_empty_evidence(
    test_output_dir, monkeypatch, artifact
):
    original = runner.run_candidate

    def remove(*args, **kwargs):
        result = original(*args, **kwargs)
        (result.out_dir / artifact).unlink()
        return result

    monkeypatch.setattr(runner, "run_candidate", remove)
    out = test_output_dir / "missing"
    with pytest.raises(OSError):
        inheritance.run_inheritance(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["status"] == "failed"
    assert status["failure"]["stage"] == "artifact"
    assert status["runs"][0]["execution_status"] == "completed"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])


@pytest.mark.parametrize("tamper", ["state", "order", "metrics"])
def test_semantic_mismatch_interrupts_without_discarding_cell_ids(
    test_output_dir, monkeypatch, tamper
):
    original = runner.run_candidate

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.out_dir.name != "replay":
            return result
        if tamper == "metrics":
            path = result.out_dir / "metrics.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays["cells"][0] += 1
            np.savez_compressed(path, **arrays)
        else:
            path = result.out_dir / "frames.jsonl"
            frames = runner._read_records(path)
            if tamper == "state":
                frames[-1]["cells"][0]["state"][0] += 1
            else:
                frames[-1]["cells"].reverse()
            path.write_text(
                "\n".join(json.dumps(frame) for frame in frames) + "\n",
                encoding="utf-8",
            )
        return result

    monkeypatch.setattr(runner, "run_candidate", corrupt)
    out = test_output_dir / "mismatch"
    with pytest.raises(inheritance.InheritanceFailure):
        inheritance.run_inheritance(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "comparison"
    assert all(row["status"] == "not_run" for row in status["runs"][2:])


def test_empty_mutation_is_recorded_without_retry(test_output_dir, monkeypatch):
    calls = []
    original = inheritance.CPPNGenome.mutate

    def unchanged(self, config, rng):
        calls.append(config)
        return original(self, MutationConfig(0, 0, 0, 0, 0), rng)

    monkeypatch.setattr(inheritance.CPPNGenome, "mutate", unchanged)
    out = test_output_dir / "unchanged"
    inheritance.run_inheritance(out, config=short_config())
    assert len(calls) == 1
    assert read_json(out / "cohort.json")["mutated"]["mutations"] == []
    comparison = read_json(out / "comparison.json")
    assert comparison["mutated_vs_parent"]["changed_frames"] == 0
    assert comparison["mutated_vs_parent"]["events_match"]


def test_generation_failure_is_recorded_before_any_rollout(
    test_output_dir, monkeypatch
):
    def fail(self, config, rng):
        raise FloatingPointError("injected mutation failure")

    monkeypatch.setattr(inheritance.CPPNGenome, "mutate", fail)
    out = test_output_dir / "generation"
    with pytest.raises(FloatingPointError, match="mutation"):
        inheritance.run_inheritance(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "generation"
    assert all(row["status"] == "not_run" for row in status["runs"])
    assert read_json(out / "cohort.json")["parent"]["genotype"] == (
        runner.initial_genome(0).to_dict()
    )


def test_provenance_failure_preserves_execution_and_stops(
    test_output_dir, monkeypatch
):
    original = runner._provenance

    def fail(*args, **kwargs):
        if kwargs.get("candidate") is not None:
            raise OSError("injected candidate provenance failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_provenance", fail)
    out = test_output_dir / "provenance"
    with pytest.raises(OSError, match="provenance"):
        inheritance.run_inheritance(out, config=short_config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "artifact"
    assert status["runs"][0]["execution_status"] == "completed"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])


def test_comparison_save_failure_is_not_retried(test_output_dir, monkeypatch):
    original = runner._write_json
    writes = []
    out = test_output_dir / "save_failure"

    def fail(path, value):
        if path == out / "comparison.json":
            writes.append(path)
            raise OSError("injected comparison save failure")
        return original(path, value)

    monkeypatch.setattr(runner, "_write_json", fail)
    with pytest.raises(OSError, match="comparison save"):
        inheritance.run_inheritance(out, config=short_config())
    assert len(writes) == 1
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "artifact"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])


def test_existing_output_is_not_overwritten(test_output_dir):
    marker = test_output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        inheritance.run_inheritance(test_output_dir, config=short_config())
    assert marker.read_text(encoding="utf-8") == "keep"


def test_invalid_config_does_not_create_output(test_output_dir):
    out = test_output_dir / "invalid"
    with pytest.raises(ValueError, match="ObservationConfig"):
        inheritance.run_inheritance(out, config=object())
    assert not out.exists()
