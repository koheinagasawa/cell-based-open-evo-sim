import csv
import json

import numpy as np
import pytest

from experiments.shared_lifecycle import co_culture, ecology
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.shared_lifecycle import _genome_hash


def test_co_culture_matches_actual_founders_counts_and_independent_replays(tmp_path):
    out = tmp_path / "paired"
    co_culture.run_co_culture_suite(out, control_steps=12)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_completed"] and summary["all_replays_matched"]
    assert summary["replayed_run_count"] == len(summary["runs"]) == 8
    assert (out / "comparison.png").stat().st_size > 0
    hashes = {
        "U": _genome_hash(ecology.minimal_reproducer_genome()),
        "M": _genome_hash(minimal_multicellular_reproducer_genome()),
    }
    seen = set()
    for run in summary["runs"]:
        pair, order = run["condition"].split("_")
        seen.add((pair, order))
        assert run["replay_exact_match"] is True
        assert run["checkpoints"] == {}
        folder = out / run["condition"]
        initial = json.loads(
            (folder / "initial_snapshot.json").read_text(encoding="utf-8")
        )
        assert initial["cumulative_balance"]["initial_energy"] == 12
        with (folder / "metrics.csv").open(encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 12
        with np.load(folder / "metrics.npz") as data, np.load(
            folder / "replay" / "metrics.npz"
        ) as replay:
            for name in data.files:
                np.testing.assert_array_equal(data[name], replay[name])
            for i, side in enumerate(order):
                kind = pair[0 if side == "L" else 1]
                cell = initial["cells"][i]
                assert cell["position"] == ([-1, -1] if side == "L" else [1, 1])
                assert cell["agent_id"] == initial["agent_lineage"][i]["id"]
                assert initial["agent_lineage"][i]["genome_hash"] == hashes[kind]
                root = run["founders"][side]
                assert root["kind"] == kind
                assert (
                    root["final_agents"]
                    == 1 + root["agent_births"] - root["agent_deaths"]
                )
                assert root["final_cells"] == data[f"founder_{i}_cells"][-1]
                if kind == "U":
                    assert root["buds"] == 0
                else:
                    assert root["buds"] > 0
                if pair[0] != pair[1]:
                    assert root["control"] == f"{kind * 2}_{order}"
            np.testing.assert_array_equal(
                data["founder_0_agents"] + data["founder_1_agents"],
                data["active_agents"],
            )
            assert run["shared_scarce_tiles"] == data["shared_scarce_tiles"].sum()
    assert seen == {(p, o) for p in ("UU", "UM", "MU", "MM") for o in ("LR", "RL")}
    with pytest.raises(FileExistsError):
        co_culture.run_co_culture_suite(out, control_steps=2)


def test_replay_only_timeout_excludes_pair_and_fails_cli(tmp_path, monkeypatch):
    execute = ecology._execute_world
    calls = 0

    def interrupt_second_call(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            kwargs["timeout_seconds"] = -1.0
        return execute(**kwargs)

    monkeypatch.setattr(ecology, "_execute_world", interrupt_second_call)
    out = tmp_path / "timeout"
    assert co_culture.main(["--out-dir", str(out), "--control-steps", "2"]) == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert not summary["all_completed"] and not summary["all_replays_matched"]
    assert summary["replayed_run_count"] == 7
    failed = summary["runs"][0]
    assert failed["status"] == "failed" and failed["failure_reason"] == "timeout"
    assert failed["failure_stage"] == "replay"
    assert "founders" not in failed and "checkpoints" not in failed
    folder = out / failed["condition"]
    assert (folder / "metrics.csv").is_file()
    assert (folder / "replay" / "failure.json").is_file()
    failure = json.loads(
        (folder / "replay" / "failure.json").read_text(encoding="utf-8")
    )
    assert failure["phase"] == "control"


def test_incorrect_founder_counts_fail_even_when_totals_match(tmp_path, monkeypatch):
    execute = ecology._execute_world

    def misattribute_cell(**kwargs):
        result = execute(**kwargs)
        series = result[1]
        series["founder_0_cells"][0] += 1
        series["founder_1_cells"][0] -= 1
        return result

    monkeypatch.setattr(ecology, "_execute_world", misattribute_cell)
    folder = tmp_path / "UM_LR"
    record = co_culture._run_condition(folder, "UM", "LR", co_culture._config(3), {})
    assert record["status"] == "failed"
    assert "cell events disagree" in record["failure_reason"]
    assert (folder / "events.json").is_file()
    with np.load(folder / "metrics.npz") as data:
        assert len(data["cells"]) == 3
