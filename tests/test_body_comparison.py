import csv
import hashlib
import json
import shutil

import numpy as np
import pytest

from experiments.body_observation import comparison, disturbance, runner, selection


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hashes(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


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


@pytest.fixture(scope="module")
def source_run(run_output_root):
    out = run_output_root / "body_comparison_source"
    selection.run_selection(out, config=short_config())
    return out


def assert_tables_match(directory, name):
    with (directory / f"{name}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(directory / f"{name}.npz", allow_pickle=False) as arrays:
        for key in arrays.files:
            values = np.asarray([row[key] for row in rows], dtype=arrays[key].dtype)
            np.testing.assert_array_equal(values, arrays[key])


def test_all_candidates_are_reported_without_simulation(
    test_output_dir, source_run, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("comparison must not execute a simulation")

    monkeypatch.setattr(runner, "_run_trial", forbidden)
    before = hashes(source_run)
    out = test_output_dir / "report"
    comparison.run_comparison(source_run, out)
    assert hashes(source_run) == before
    status = read(out / "status.json")
    assert status["status"] == "completed"
    assert len(status["groups"]) == 6
    assert status["displayed_candidates"] == 12
    assert status["additional_rollouts"] == 0
    assert read(out / "source_metadata.json") == read(source_run / "metadata.json")
    assert read(out / "metadata.json")["mode"] == "body_comparison"
    assert read(out / "metadata.json")["seeds"] == [0]
    assert read(out / "metadata.json")["runs"] == []
    for group in status["groups"]:
        directory = out / group["path"]
        saved = read(directory / "comparison.json")
        assert saved["snapshot_times"] == [i * 0.1 for i in (0, 2, 4, 6)]
        assert [row["role"] for row in saved["candidates"]] == ["parent", "child_1"]
        assert sum(row["selected"] for row in saved["candidates"]) == 1
        for row in saved["candidates"]:
            assert row["genotype"] and "mutation" in row and row["source_id"]
            for env in ("normal", "force"):
                assert len(row["snapshots"][env]) == 4
                assert row["trajectory_times"][env] == [0, 6 * 0.1]
        for name in ("cells", "bonds", "responses"):
            assert_tables_match(directory, name)
        for name in ("bodies.png", "trajectories.png", "commands_response.png"):
            assert (directory / name).stat().st_size > 0
        with np.load(directory / "cells.npz", allow_pickle=False) as cells:
            assert np.isfinite(cells["state_0"]).all()
            assert set(cells["profile"]) == {0}
            candidate_id = saved["candidates"][0]["candidate_id"]
            frames = runner._read_records(
                source_run
                / group["path"].replace("round_", "normal\\round_")
                / "parent"
                / "normal"
                / "frames.jsonl"
            )
            for frame in frames:
                for cell in frame["cells"]:
                    mask = (
                        (cells["candidate_id"] == candidate_id)
                        & (cells["environment"] == "normal")
                        & (cells["time"] == frame["simulation_time"])
                        & (cells["cell_id"] == cell["id"])
                    )
                    assert mask.sum() == 1
                    assert cells["x"][mask][0] == cell["position"][0]
                    assert cells["growth_budget"][mask][0] == cell["energy"]


def test_ineligible_has_partial_body_and_no_fabricated_response(test_output_dir):
    protocol = short_config().protocol
    genome = runner.initial_genome(1)
    directory = test_output_dir / "ineligible"
    evaluation = selection.evaluate_candidate(
        genome, directory, protocol=protocol, candidate_id="ineligible"
    )
    row = {
        **evaluation,
        "role": "child_1",
        "source_id": "parent",
        "genotype": genome.to_dict(),
        "mutation": [],
    }
    evidence = comparison._load_candidate(directory, row, protocol)
    out = test_output_dir / "group"
    comparison._write_group(out, [row], [evidence], protocol, selected_id=None)
    saved = read(out / "comparison.json")["candidates"][0]
    assert saved["status"] == "ineligible" and saved["score"] is None
    for environment in ("normal", "force"):
        snapshots = saved["snapshots"][environment]
        assert snapshots[0] is not None and snapshots[1] is not None
        assert snapshots[2:] == [None, None]
        assert saved["trajectory_times"][environment] == [0, 0.2]
    with np.load(out / "cells.npz", allow_pickle=False) as cells:
        assert cells["time"].max() == 0.2
    with np.load(out / "responses.npz", allow_pickle=False) as responses:
        assert len(responses["time"]) == 0
    assert_tables_match(out, "responses")
    evidence["normal"]["frames"][0]["cells"][0]["state"].append(123)
    with pytest.raises(comparison.ComparisonFailure, match="column"):
        comparison._write_group(
            test_output_dir / "invalid_state",
            [row],
            [evidence],
            protocol,
            selected_id=None,
        )


@pytest.mark.parametrize("damage", ["missing", "replay", "lineage", "score", "paused"])
def test_inconsistent_source_stops_report(
    test_output_dir, source_run, monkeypatch, damage
):
    source = test_output_dir / "source"
    shutil.copytree(source_run, source)
    base = source / "selected" / "seed_0"
    if damage == "missing":
        (base / "normal" / "round_1" / "parent" / "normal" / "metrics.csv").unlink()
    elif damage == "replay":
        path = base / "replay" / "round_1" / "parent" / "normal" / "frames.jsonl"
        frames = runner._read_records(path)
        frames[-1]["cells"][0]["state"][0] += 1
        path.write_text(
            "".join(runner.json_record(frame) + "\n" for frame in frames),
            encoding="utf-8",
        )
    elif damage in ("lineage", "score"):
        for repeat in ("normal", "replay"):
            path = base / repeat / "series.json"
            series = read(path)
            row = series["rounds"][0]["candidates"][0]
            if damage == "lineage":
                row["source_id"] = "unrelated-parent"
            else:
                row["score"] += 1
                evaluation_path = (
                    base / repeat / "round_1" / "parent" / "evaluation.json"
                )
                evaluation = read(evaluation_path)
                evaluation["score"] = row["score"]
                runner._write_json(evaluation_path, evaluation)
            runner._write_json(path, series)
    else:
        status = read(source / "status.json")
        status["status"] = "paused"
        runner._write_json(source / "status.json", status)
    before = hashes(source)
    with pytest.raises(
        (comparison.ComparisonFailure, runner.ObservationMismatch, OSError)
    ):
        comparison.run_comparison(source, test_output_dir / "failed")
    assert hashes(source) == before
    failed = read(test_output_dir / "failed" / "status.json")
    assert failed["status"] == "failed"
    if failed["groups"]:
        assert failed["groups"][-1]["status"] == "failed"


def test_comparison_never_writes_inside_source(test_output_dir, source_run):
    before = hashes(source_run)
    with pytest.raises(ValueError):
        comparison.run_comparison(source_run, source_run / "report")
    with pytest.raises(FileExistsError):
        comparison.run_comparison(source_run, test_output_dir)
    assert hashes(source_run) == before
