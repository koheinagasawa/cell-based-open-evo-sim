import json

import numpy as np
import pytest

from experiments.body_observation import disturbance, runner
from tests.test_candidate_rollout import growing_genome


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def short_protocol():
    return disturbance.DisturbanceConfig(
        start_interval=2,
        pulse_intervals=2,
        observation=runner.ObservationConfig(control_steps=6),
    )


def make_reference(out, genotype, protocol):
    record = runner._run_trial(
        genotype.to_dict(),
        0,
        False,
        0.01,
        out,
        protocol.observation,
        candidate_id="reference",
        world_factory=lambda *args, **kwargs: disturbance.DisturbanceWorld(
            *args, protocol=protocol, force_on=False, stop_drive=False, **kwargs
        ),
    )
    result = runner._candidate_result(record, out)
    runner._provenance(out, protocol.observation, candidate=result)
    runner._write_json(out / "result.json", result.to_dict())
    evidence = runner.read_candidate_evidence(
        result, genotype.to_dict(), protocol.observation
    )
    reference = disturbance.make_command_reference(
        evidence, genotype.to_dict(), protocol, source="normal\\normal"
    )
    path = out / "command_reference.json"
    runner._write_json(path, reference)
    return path, evidence


def test_eight_replay_runs_use_one_saved_reference_and_match_controls(test_output_dir):
    out = test_output_dir / "comparison"
    disturbance.run_disturbance(out, config=short_protocol(), command_replay=True)
    config = read_json(out / "config.json")
    assert config["experiment"] == "body_tensile_command_replay"
    assert config["contract_conditions"] is False
    reference = read_json(out / "command_reference.json")
    assert reference["source"] == "normal\\normal"
    assert reference["source_candidate_id"] == "normal:normal"
    assert len(reference["intervals"]) == 6
    comparison = read_json(out / "comparison.json")
    assert comparison["reference_matches_without_force"]
    assert all(comparison["replay_matches"].values())
    assert all(comparison["prefix_matches"].values())
    assert comparison["force_substeps"]["force_command_replay"] == 20
    status = read_json(out / "status.json")
    assert status["status"] == "completed" and len(status["runs"]) == 8
    reference_commands = reference["intervals"]
    for condition in ("command_replay", "force_command_replay"):
        for repeat in ("normal", "replay"):
            directory = out / condition / repeat
            frames = runner._read_records(directory / "frames.jsonl")
            events = runner._read_records(directory / "events.jsonl")
            held = [e for e in events if e["event"] == "command_replay"]
            assert [e["control_interval"] for e in held] == [2, 3, 4, 5]
            for interval in range(2, 6):
                expected = reference_commands[interval]["commands"]
                assert held[interval - 2]["commands"] == expected
                for cell in frames[interval + 1]["cells"]:
                    assert cell["applied_contraction"] == expected[cell["id"]]
            metadata = read_json(directory / "metadata.json")
            assert metadata["command_reference"]["source"] == "normal\\normal"
            assert metadata["command_reference"]["sha256"]
    arrays_path = out / "responses.npz"
    with np.load(arrays_path, allow_pickle=False) as archive:
        active = archive["active_length_response"]
        replay = archive["command_replay_length_response"]
        np.testing.assert_array_equal(
            archive["active_minus_replay_length_response"], active - replay
        )
        assert "command_replay_applied_command_max_abs_difference" in archive.files
        np.testing.assert_array_equal(
            archive["command_replay_applied_command_max_abs_difference"],
            np.zeros(5),
        )
    assert (out / "response.png").is_file()


def test_reference_commands_belong_to_interval_start_cells_not_newborns(
    test_output_dir,
):
    protocol = short_protocol()
    path, evidence = make_reference(
        test_output_dir / "reference", growing_genome(), protocol
    )
    reference = read_json(path)
    for interval, row in enumerate(reference["intervals"]):
        start_ids = [cell["id"] for cell in evidence["frames"][interval]["cells"]]
        assert row["cell_ids"] == start_ids
        assert set(row["commands"]) == set(start_ids)
        newborns = set(
            cell["id"] for cell in evidence["frames"][interval + 1]["cells"]
        ) - set(start_ids)
        assert newborns.isdisjoint(row["commands"])
    world = disturbance.CommandReplayWorld(
        growing_genome(),
        protocol=protocol,
        force_on=False,
        stop_drive=False,
        reference_path=path,
    )
    for _ in range(6):
        world.step()
    frames = evidence["frames"]
    assert world.snapshot() == frames[-1]
    assert len(world.cells) == 7


@pytest.mark.parametrize(
    "change", ["missing", "extra", "nan", "boolean", "range", "order"]
)
def test_invalid_reference_is_explicitly_not_applicable(test_output_dir, change):
    protocol = short_protocol()
    path, _ = make_reference(
        test_output_dir / "reference", runner.initial_genome(0), protocol
    )
    data = read_json(path)
    row = data["intervals"][2]
    cell_id = row["cell_ids"][0]
    if change == "missing":
        del row["commands"][cell_id]
    elif change == "extra":
        row["commands"]["missing"] = 0
    elif change == "order":
        row["control_interval"] = 3
    else:
        row["commands"][cell_id] = {
            "nan": float("nan"),
            "boolean": True,
            "range": 2,
        }[change]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(runner.ObservationNotApplicable, match="reference"):
        disturbance.CommandReplayWorld(
            runner.initial_genome(0),
            protocol=protocol,
            force_on=False,
            stop_drive=False,
            reference_path=path,
        )


def test_reference_and_world_cells_must_correspond_without_fallback(test_output_dir):
    protocol = short_protocol()
    path, _ = make_reference(
        test_output_dir / "reference", runner.initial_genome(0), protocol
    )
    world = disturbance.CommandReplayWorld(
        runner.initial_genome(0),
        protocol=protocol,
        force_on=True,
        stop_drive=False,
        reference_path=path,
    )
    world.step()
    world.step()
    world.cells[1].id = "other"
    with pytest.raises(runner.ObservationNotApplicable, match="Cell"):
        world.step()
    assert world.time == 2 and world.physics_steps == 20


def test_missing_reference_file_is_not_replaced_by_live_commands(test_output_dir):
    with pytest.raises(FileNotFoundError):
        disturbance.CommandReplayWorld(
            runner.initial_genome(0),
            protocol=short_protocol(),
            force_on=False,
            stop_drive=False,
            reference_path=test_output_dir / "missing.json",
        )


def test_replay_commands_are_held_for_each_physical_substep(
    test_output_dir, monkeypatch
):
    protocol = short_protocol()
    path, _ = make_reference(
        test_output_dir / "reference", runner.initial_genome(0), protocol
    )
    reference = read_json(path)
    world = disturbance.CommandReplayWorld(
        runner.initial_genome(0),
        protocol=protocol,
        force_on=True,
        stop_drive=False,
        reference_path=path,
    )
    world.step()
    world.step()
    original = world.physics_solver.step
    calls = []

    def capture(cells, commands, **kwargs):
        calls.append((world.time, dict(commands)))
        return original(cells, commands, **kwargs)

    monkeypatch.setattr(world.physics_solver, "step", capture)
    for _ in range(4):
        world.step()
    assert len(calls) == 40
    for interval, commands in calls:
        assert commands == reference["intervals"][interval]["commands"]
    assert any(
        cell["requested_contraction"] != cell["applied_contraction"]
        for cell in world.snapshot()["cells"]
    )


@pytest.mark.parametrize("malformed", [[], {"intervals": [None] * 6}])
def test_malformed_reference_does_not_escape_as_an_attribute_error(
    test_output_dir, malformed
):
    protocol = short_protocol()
    path, _ = make_reference(
        test_output_dir / "reference", runner.initial_genome(0), protocol
    )
    if isinstance(malformed, dict):
        document = read_json(path)
        document.update(malformed)
        malformed = document
    path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(runner.ObservationNotApplicable, match="reference"):
        disturbance.CommandReplayWorld(
            runner.initial_genome(0),
            protocol=protocol,
            force_on=False,
            stop_drive=False,
            reference_path=path,
        )


def test_reference_mismatch_interrupts_following_trials(test_output_dir, monkeypatch):
    original = disturbance.make_command_reference

    def corrupt(*args, **kwargs):
        data = original(*args, **kwargs)
        row = data["intervals"][2]
        row["commands"][row["cell_ids"][1]] += 0.1
        return data

    monkeypatch.setattr(disturbance, "make_command_reference", corrupt)
    out = test_output_dir / "mismatch"
    with pytest.raises(disturbance.DisturbanceFailure):
        disturbance.run_disturbance(out, config=short_protocol(), command_replay=True)
    status = read_json(out / "status.json")
    assert status["failure"]["stage"] == "comparison"
    assert all(row["status"] == "not_run" for row in status["runs"][3:])


def test_replay_switch_is_validated_before_creating_output(test_output_dir):
    out = test_output_dir / "invalid"
    with pytest.raises(ValueError, match="command_replay"):
        disturbance.run_disturbance(out, command_replay="yes")
    assert not out.exists()
