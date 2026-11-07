"""Check one fixed CPPN parent, mutated child and unmutated redevelopment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.body_observation import runner
from simulation.cppn import CPPNGenome, MutationConfig

_ROLES = ("parent", "mutated", "copy")
_MUTATION = MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)


class InheritanceFailure(RuntimeError):
    def __init__(self, reason: str, stage: str):
        super().__init__(reason)
        self.reason = reason
        self.stage = stage


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata(out: Path, config: runner.ObservationConfig) -> None:
    runner._provenance(out, config)
    metadata = _read_json(out / "metadata.json")
    root = Path(__file__).resolve().parents[2]
    content = Path(__file__).read_text(encoding="utf-8")
    metadata["source_snapshot"].append(
        {
            "path": str(Path(__file__).resolve().relative_to(root)),
            "content": content,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }
    )
    metadata.update(
        mode="inheritance",
        purpose="fixed-parent inheritance and redevelopment; no scoring or selection",
        seeds=[0],
        runs=["normal", "replay"],
        conditions=list(_ROLES),
        initialization={
            "method": "initial_genome(0); explicitly selected mechanism example",
            "initialization_seed": 0,
            "mutation_rng": "PCG64(SeedSequence(1))",
            "mutation_seed": 1,
            "rollout_seed": 0,
            "parent_selection": "fixed parent; no selection RNG",
        },
    )
    runner._write_json(out / "metadata.json", metadata)


def _evidence(
    result: runner.CandidateResult, genotype: dict, config: runner.ObservationConfig
) -> dict:
    out = result.out_dir
    frames = runner._read_records(out / "frames.jsonl")
    events = runner._read_records(out / "events.jsonl")
    saved_config = _read_json(out / "config.json")
    status = _read_json(out / "status.json")
    saved_result = _read_json(out / "result.json")
    _read_json(out / "metadata.json")
    if (
        saved_config["genotype"] != genotype
        or saved_config["seed"] != 0
        or saved_config["drive_off"] is not False
        or saved_config["physics_dt"] != 0.01
        or saved_config["control_steps"] != config.control_steps
        or saved_result != result.to_dict()
        or status["status"] != "completed"
        or status["completed_control_intervals"] != config.control_steps
        or result.completed_control_intervals != config.control_steps
        or len(frames) != config.control_steps + 1
    ):
        raise InheritanceFailure("incoherent rollout artifacts", "comparison")
    expected = {name: [] for name in runner._METRICS}
    for interval, frame in enumerate(frames):
        if frame["time"] != interval or frame["seed"] != 0:
            raise InheritanceFailure("incoherent frame sequence", "comparison")
        cells = frame["cells"]
        centroid = np.mean([cell["position"] for cell in cells], axis=0)
        values = {
            "time": frame["simulation_time"],
            "cells": len(cells),
            "growth_budget": sum(cell["energy"] for cell in cells),
            **frame["physics_diagnostics"],
            "centroid_x": float(centroid[0]),
            "centroid_y": float(centroid[1]),
        }
        for name in expected:
            expected[name].append(values[name])
    with np.load(out / "metrics.npz", allow_pickle=False) as archive:
        metrics = {name: archive[name].tolist() for name in archive.files}
    if metrics.keys() != expected.keys() or metrics != expected:
        raise InheritanceFailure("metrics do not match saved frames", "comparison")
    with (out / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(runner._METRICS):
            raise InheritanceFailure("invalid metrics CSV header", "comparison")
        rows = list(reader)
    csv_metrics = {
        name: [float(row[name]) for row in rows] for name in runner._METRICS
    }
    if csv_metrics != metrics or any(
        not np.isfinite(values).all() for values in metrics.values()
    ):
        raise InheritanceFailure("invalid or inconsistent metrics CSV", "comparison")
    semantic_result = {
        key: value
        for key, value in saved_result.items()
        if key not in ("candidate_id", "out_dir", "elapsed_seconds")
    }
    return {
        "frames": frames,
        "events": events,
        "metrics": metrics,
        "result": semantic_result,
    }


def _differences(parent: dict, child: dict) -> dict:
    fields = (
        "position",
        "velocity",
        "development_position",
        "state",
        "profile",
        "energy",
        "age",
        "raw_output",
        "requested_contraction",
        "applied_contraction",
    )
    return {
        "changed_frames": sum(
            first != second for first, second in zip(parent["frames"], child["frames"])
        ),
        "changed_frames_by_cell_field": {
            field: sum(
                [(cell["id"], cell[field]) for cell in first["cells"]]
                != [(cell["id"], cell[field]) for cell in second["cells"]]
                for first, second in zip(parent["frames"], child["frames"])
            )
            for field in fields
        },
        "changed_topology_frames": sum(
            first["bonds"] != second["bonds"]
            for first, second in zip(parent["frames"], child["frames"])
        ),
        "events_match": parent["events"] == child["events"],
        "changed_metrics": [
            name
            for name in runner._METRICS
            if parent["metrics"][name] != child["metrics"][name]
        ],
        "parent_result": parent["result"],
        "child_result": child["result"],
        "interpretation": "descriptive differences, not fitness or selection response",
    }


def run_inheritance(
    out_dir: str | Path, *, config: runner.ObservationConfig | None = None
) -> Path:
    """Run six independent rollouts; stop and preserve evidence on any failure.

    A supplied observation config supports short deterministic tests. The saved
    contract_conditions flag distinguishes them from the approved 1,000-step run.
    """
    config = runner.ObservationConfig() if config is None else config
    if not isinstance(config, runner.ObservationConfig):
        raise ValueError("config must be an ObservationConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    runs = [
        {
            "role": role,
            "candidate_id": f"g{0 if role == 'parent' else 1}:{role}",
            "repeat": repeat,
            "path": str(Path(role) / repeat),
            "status": "not_run",
        }
        for role in _ROLES
        for repeat in ("normal", "replay")
    ]
    status = {"status": "running", "runs": runs, "failure": None}
    comparison = {
        "parent_unchanged": None,
        "replay_matches": {},
        "copy_matches_parent": None,
        "mutated_vs_parent": None,
    }
    runner._write_json(out / "status.json", status)
    stage = "artifact"
    active = None
    try:
        runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "experiment": "body_inheritance_connection",
                "definition_version": 1,
                "observation": asdict(config),
                "contract_conditions": config == runner.ObservationConfig(),
                "initialization_seed": 0,
                "mutation_seed": 1,
                "rollout_seed": 0,
                "mutation_rng": "PCG64(SeedSequence(1))",
                "mutation": asdict(_MUTATION),
                "physics_dt": 0.01,
                "drive_off": False,
                "planned_rollouts": 6,
                "selection": "none; fixed parent",
            },
        )
        _metadata(out, config)
        stage = "generation"
        parent = runner.initial_genome(0)
        original_parent = parent.to_dict()
        cohort = {
            "parent": {
                "candidate_id": "g0:parent",
                "parent_id": None,
                "generation": 0,
                "genotype": original_parent,
                "mutations": [],
            }
        }
        stage = "artifact"
        runner._write_json(out / "cohort.json", cohort)
        stage = "generation"
        child, mutations = parent.mutate(
            _MUTATION, np.random.Generator(np.random.PCG64(np.random.SeedSequence(1)))
        )
        genomes = {"parent": parent, "mutated": child, "copy": parent.copy()}
        if parent.to_dict() != original_parent:
            comparison["parent_unchanged"] = False
            raise InheritanceFailure("parent changed during generation", "generation")
        comparison["parent_unchanged"] = True
        cohort = {
            role: {
                "candidate_id": f"g{0 if role == 'parent' else 1}:{role}",
                "parent_id": None if role == "parent" else "g0:parent",
                "generation": 0 if role == "parent" else 1,
                "genotype": genome.to_dict(),
                "mutations": (
                    [asdict(change) for change in mutations]
                    if role == "mutated" else []
                ),
            }
            for role, genome in genomes.items()
        }
        stage = "artifact"
        runner._write_json(out / "cohort.json", cohort)
        normal = {}
        for active in runs:
            role = active["role"]
            active["status"] = "running"
            stage = "artifact"
            runner._write_json(out / "status.json", status)
            stage = "execution"
            result = runner.run_candidate(
                active["candidate_id"],
                CPPNGenome.from_dict(cohort[role]["genotype"]),
                seed=0,
                out_dir=out / active["path"],
                config=config,
                drive_off=False,
                physics_dt=0.01,
            )
            active["execution_status"] = result.status
            if result.status != "completed":
                if result.reason is None:
                    raise InheritanceFailure("failed rollout has no reason", "execution")
                raise InheritanceFailure(result.reason, "execution")
            stage = "artifact"
            evidence = _evidence(result, cohort[role]["genotype"], config)
            stage = "comparison"
            if parent.to_dict() != original_parent:
                comparison["parent_unchanged"] = False
                raise InheritanceFailure("parent changed during execution", "comparison")
            if active["repeat"] == "normal":
                normal[role] = evidence
            else:
                matches = normal[role] == evidence
                comparison["replay_matches"][role] = matches
                if not matches:
                    raise InheritanceFailure(f"{role} replay mismatch", "comparison")
                if role == "mutated":
                    comparison["mutated_vs_parent"] = _differences(
                        normal["parent"], normal[role]
                    )
                elif role == "copy":
                    matches = normal["parent"] == normal[role]
                    comparison["copy_matches_parent"] = matches
                    if not matches:
                        raise InheritanceFailure("unmutated copy mismatch", "comparison")
            active["status"] = "completed"
            stage = "artifact"
            runner._write_json(out / "comparison.json", comparison)
            runner._write_json(out / "status.json", status)
        status["status"] = "completed"
        runner._write_json(out / "status.json", status)
    except (
        InheritanceFailure,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        failure_stage = exc.stage if isinstance(exc, InheritanceFailure) else stage
        if isinstance(exc, (OSError, subprocess.SubprocessError)):
            failure_stage = "artifact"
        status["status"] = "failed"
        status["failure"] = {
            "stage": failure_stage,
            "reason": (
                exc.reason if isinstance(exc, InheritanceFailure)
                else type(exc).__name__
            ),
            "message": str(exc),
        }
        if active is not None:
            active["status"] = "failed"
            active["failure"] = status["failure"]
            candidate_status = out / active["path"] / "status.json"
            if "execution_status" not in active and candidate_status.is_file():
                try:
                    saved = _read_json(candidate_status)
                    active["execution_status"] = saved.get(
                        "execution_status", saved["status"]
                    )
                except (OSError, ValueError, TypeError, KeyError) as status_error:
                    status["failure"]["status_artifact_error"] = str(status_error)
                    exc.add_note(f"Could not read execution status: {status_error}")
        runner._write_json(out / "status.json", status)
        if failure_stage == "comparison":
            runner._write_json(out / "comparison.json", comparison)
        raise
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_inheritance(args.out)


if __name__ == "__main__":
    main()
