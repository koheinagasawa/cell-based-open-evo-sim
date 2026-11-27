import json

import numpy as np
import pytest

from experiments.body_observation import disturbance, runner


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config():
    return disturbance.DisturbanceConfig(
        start_interval=2,
        pulse_intervals=2,
        observation=runner.ObservationConfig(control_steps=6),
    )


def test_protocol_defaults_match_approved_contract():
    protocol = disturbance.DisturbanceConfig()
    assert protocol.start_interval == 200
    assert protocol.pulse_intervals == 10
    assert protocol.force == 1
    assert protocol.observation == runner.ObservationConfig()


def test_profile_factorial_compares_matched_load_pairs_and_replays(test_output_dir):
    from experiments.body_observation.profile_tensile import run

    out = test_output_dir / "factorial"
    run(out, protocol=config())
    report = read_json(out / "comparison.json")
    assert report["status"] == "completed"
    assert len(report["pairs"]) == 8
    for condition in ("baseline", "profile_only", "slot_only", "combined"):
        directory = out / condition / "initial"
        normal, force = [
            runner._read_records(directory / name / "frames.jsonl")
            for name in ("normal", "force")
        ]

        def distance(frame):
            a, b = frame["cells"][:2]
            return np.linalg.norm(np.subtract(a["position"], b["position"]))

        expected = [distance(b) - distance(a) for a, b in zip(normal[2:], force[2:])]
        with np.load(directory / "responses.npz") as data:
            np.testing.assert_allclose(
                data["length_response"], expected, rtol=0, atol=1e-15
            )
        assert report["pairs"][condition + "/initial"][
            "peak_response"
        ] == pytest.approx(max(map(abs, expected)))
    for name in ("profile_only", "slot_only"):
        contrast = report["contrasts"][name + "-baseline"]
        assert contrast["max_response_series_difference"] == 0
        assert contrast["commands"]["force"]["max_common_difference"] == 0
    for reference in ("baseline", "profile_only", "slot_only"):
        assert (
            report["contrasts"]["combined-" + reference]["commands"]["normal"][
                "max_common_difference"
            ]
            > 0
        )


def test_profile_factorial_stops_on_missing_target(test_output_dir, monkeypatch):
    from experiments.body_observation.profile_tensile import run

    silent = runner.initial_genome(1)
    monkeypatch.setattr(runner, "initial_genome", lambda _: silent)
    out = test_output_dir / "no_target"
    with pytest.raises(ValueError, match="no_physical_bond"):
        run(out, protocol=config())
    assert read_json(out / "comparison.json")["status"] == "failed"
    assert not (out / "baseline" / "initial" / "force").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_interval": 0},
        {"start_interval": True},
        {"pulse_intervals": 0},
        {"pulse_intervals": 0.5},
        {"force": 0},
        {"force": np.inf},
        {"force": True},
        {"observation": object()},
        {"start_interval": 999},
    ],
)
def test_invalid_protocol_is_rejected(kwargs):
    with pytest.raises(ValueError):
        disturbance.DisturbanceConfig(**kwargs)


def test_eight_runs_preserve_prefix_replay_forces_and_response_data(test_output_dir):
    out = test_output_dir / "disturbance"
    disturbance.run_disturbance(out, config=config())
    status = read_json(out / "status.json")
    assert status["status"] == "completed"
    assert len(status["runs"]) == 8
    assert all(row["status"] == "completed" for row in status["runs"])
    comparison = read_json(out / "comparison.json")
    assert all(comparison["replay_matches"].values())
    assert all(comparison["prefix_matches"].values())
    assert comparison["force_substeps"] == {
        "normal": 0,
        "drive_off": 0,
        "force": 20,
        "force_drive_off": 20,
    }
    assert read_json(out / "config.json")["contract_conditions"] is False
    for condition in disturbance.CONDITIONS:
        path = out / condition / "normal"
        frames = runner._read_records(path / "frames.jsonl")
        assert len(frames) == 7
        assert not frames[2]["drive_off"]
        assert frames[3]["drive_off"] == ("drive_off" in condition)
        events = runner._read_records(path / "events.jsonl")
        forces = [event for event in events if event["event"] == "external_force"]
        assert len(forces) == (20 if condition.startswith("force") else 0)
        for event in forces:
            assert event["status"] == "applied"
            assert 20 <= event["physics_step"] < 40
            assert 0.2 <= event["time"] < 0.4
            vectors = list(event["forces"].values())
            np.testing.assert_array_equal(np.sum(vectors, axis=0), [0, 0])
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1])
        assert frames[5]["last_interval_external_forces"] == {}
        if "drive_off" in condition:
            assert all(
                cell["applied_contraction"] == 0
                for frame in frames[3:]
                for cell in frame["cells"]
            )
    with np.load(out / "responses.npz", allow_pickle=False) as responses:
        np.testing.assert_allclose(responses["time"], [0.2, 0.3, 0.4, 0.5, 0.6])
        assert np.max(np.abs(responses["active_length_response"])) > 0
        assert np.max(np.abs(responses["drive_off_length_response"])) > 0
    assert (out / "responses.csv").is_file()
    assert (out / "response.png").is_file()
    metadata = read_json(out / "metadata.json")
    assert metadata["mode"] == "disturbance"
    assert any(
        source["path"].endswith("disturbance.py")
        for source in metadata["source_snapshot"]
    )


def test_force_direction_and_target_are_fixed_at_start():
    world = disturbance.DisturbanceWorld(
        runner.initial_genome(0), protocol=config(), force_on=True, stop_drive=False
    )
    world.step()
    world.step()
    world.step()
    selection = [e for e in world.events if e["event"] == "disturbance_target"][0]
    target = selection["cell_ids"]
    direction = np.array(selection["direction"])
    snapshot = world.snapshot()
    snapshot["disturbance_target"]["direction"][0] = 999
    snapshot["disturbance_target"]["cell_ids"][0] = "missing"
    assert world.snapshot()["disturbance_target"] == {
        "cell_ids": target,
        "direction": direction.tolist(),
    }
    forces = [e for e in world.events if e["event"] == "external_force"]
    np.testing.assert_array_equal(forces[0]["forces"][target[0]], -direction)
    np.testing.assert_array_equal(forces[0]["forces"][target[1]], direction)
    first = world.cells[0]
    second = world.cells[1]
    relative = second.position - first.position
    second.position = first.position + np.array([-relative[1], relative[0]])
    world.step()
    for event in world.events:
        if event["event"] == "external_force":
            assert event["forces"] == forces[0]["forces"]


def test_failed_physical_substep_records_attempt_without_claiming_application(
    monkeypatch,
):
    world = disturbance.DisturbanceWorld(
        runner.initial_genome(0), protocol=config(), force_on=True, stop_drive=False
    )
    world.step()
    world.step()

    def fail(*args, **kwargs):
        raise FloatingPointError("injected force integration failure")

    monkeypatch.setattr(world.physics_solver, "step", fail)
    with pytest.raises(FloatingPointError, match="integration"):
        world.step()
    assert world.time == 2 and world.physics_steps == 20
    forces = [e for e in world.events if e["event"] == "external_force"]
    assert len(forces) == 1 and forces[0]["status"] == "attempted"


def test_no_target_is_explicitly_not_applicable_and_interrupts(
    test_output_dir, monkeypatch
):
    original = runner.initial_genome
    monkeypatch.setattr(runner, "initial_genome", lambda seed: original(1))
    out = test_output_dir / "no_target"
    with pytest.raises(disturbance.DisturbanceFailure, match="not_applicable"):
        disturbance.run_disturbance(out, config=config())
    status = read_json(out / "status.json")
    assert status["status"] == "not_applicable"
    assert status["failure"]["stage"] == "applicability"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])
    record = read_json(out / "normal" / "normal" / "result.json")
    assert record["reason"] == "not_applicable"
    assert record["completed_control_intervals"] == 2


def test_missing_artifact_interrupts_without_fallback(test_output_dir, monkeypatch):
    original = runner._run_trial

    def remove(*args, **kwargs):
        record = original(*args, **kwargs)
        (args[4] / "frames.jsonl").unlink()
        return record

    monkeypatch.setattr(runner, "_run_trial", remove)
    out = test_output_dir / "missing"
    with pytest.raises(OSError):
        disturbance.run_disturbance(out, config=config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "artifact"
    assert status["runs"][0]["execution_status"] == "completed"
    assert all(row["status"] == "not_run" for row in status["runs"][1:])


def test_replay_mismatch_stops_subsequent_conditions(test_output_dir, monkeypatch):
    original = runner._run_trial

    def corrupt(*args, **kwargs):
        record = original(*args, **kwargs)
        path = args[4] / "frames.jsonl"
        if args[4].name == "replay":
            frames = runner._read_records(path)
            frames[-1]["cells"][0]["state"][0] += 1
            path.write_text(
                "\n".join(json.dumps(frame) for frame in frames) + "\n",
                encoding="utf-8",
            )
        return record

    monkeypatch.setattr(runner, "_run_trial", corrupt)
    out = test_output_dir / "mismatch"
    with pytest.raises(disturbance.DisturbanceFailure, match="replay"):
        disturbance.run_disturbance(out, config=config())
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "comparison"
    assert all(row["status"] == "not_run" for row in status["runs"][2:])


def test_existing_output_is_preserved(test_output_dir):
    marker = test_output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        disturbance.run_disturbance(test_output_dir, config=config())
    assert marker.read_text(encoding="utf-8") == "keep"
