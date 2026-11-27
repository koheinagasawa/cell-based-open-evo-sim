"""Bounded external selection on a paired tensile-deformation measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from functools import partial
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from experiments.body_observation import disturbance, runner
from experiments.common.metrics import write_metrics_csv_npz
from simulation.cppn import CPPNGenome, MutationConfig

CONDITIONS = ("selected", "random", "copy")
MUTATION = MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
REPEATS = ("normal", "replay")


@dataclass(frozen=True)
class SelectionConfig:
    children: int = 2
    rounds: int = 2
    seeds: tuple[int, ...] = (0, 1, 2)
    repeats: int = 2
    protocol: disturbance.DisturbanceConfig = field(
        default_factory=disturbance.DisturbanceConfig
    )

    def __post_init__(self):
        for name, maximum in (("children", 2), ("rounds", 4), ("repeats", 2)):
            value = getattr(self, name)
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or not 1 <= value <= maximum
            ):
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if (
            not isinstance(self.seeds, tuple)
            or not 1 <= len(self.seeds) <= 3
            or any(
                not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0
                for seed in self.seeds
            )
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError(
                "seeds must contain one to three unique nonnegative integers"
            )
        if not isinstance(self.protocol, disturbance.DisturbanceConfig):
            raise ValueError("protocol must be a DisturbanceConfig")


class SelectionFailure(RuntimeError):
    def __init__(self, reason: str, stage: str = "comparison"):
        super().__init__(reason)
        self.reason, self.stage = reason, stage


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value):
    content = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _metadata(out, protocol, *, candidate=None):
    runner._provenance(out, protocol.observation, candidate=candidate)
    data = _read(out / "metadata.json")
    root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__).resolve(), Path(disturbance.__file__).resolve()):
        content = path.read_text(encoding="utf-8")
        data["source_snapshot"].append(
            {
                "path": str(path.relative_to(root)),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    data.update(
        mode="selection",
        purpose="external selection connection; not autonomous reproduction or OEE",
        protocol=asdict(protocol),
        conditions=list(CONDITIONS),
        initialization={
            "founder": "initial_genome(0); previously chosen budding example",
            "candidate": "restore supplied genotype; independent seed-cell redevelopment",
            "rollout_seed": 0,
            "rng": "PCG64; SeedSequence(experiment_seed).spawn(2)",
            "streams": {"mutation": 0, "selection": 1},
            "reset": "fresh streams per condition and full independent repeat",
        },
    )
    runner._write_json(out / "metadata.json", data)


def choose_candidate(candidates, condition, rng):
    if condition not in CONDITIONS:
        raise ValueError("unknown selection condition")
    eligible = []
    for row in candidates:
        score = row["score"]
        if row["status"] == "ineligible":
            if score is not None or row["reason"] != "no_physical_bond":
                raise SelectionFailure("invalid ineligible candidate")
        elif (
            row["status"] != "eligible"
            or not isinstance(score, Real)
            or isinstance(score, bool)
            or not np.isfinite(score)
            or score < 0
        ):
            raise SelectionFailure("invalid candidate score")
        else:
            eligible.append(row)
    if not eligible:
        raise SelectionFailure("all_ineligible", "selection")
    if condition == "random":
        return eligible[int(rng.integers(len(eligible)))]
    return min(eligible, key=lambda row: (row["score"], row["role"] != "parent"))


def _check_no_bond(evidence, directory, protocol):
    frames, events = evidence["frames"], evidence["events"]
    target_events = [
        event for event in events if event["event"] == "disturbance_target"
    ]
    failure = _read(directory / "failure.json")
    if (
        len(frames) != protocol.start_interval + 1
        or frames[-1]["bonds"]
        or target_events
        != [
            {
                "event": "disturbance_target",
                "status": "not_applicable",
                "control_interval": protocol.start_interval,
                "time": protocol.start_interval * 0.1,
            }
        ]
        or failure["reason"] != "not_applicable"
        or any(event["event"] == "external_force" for event in events)
    ):
        raise SelectionFailure("invalid no-physical-bond evidence")


def evaluate_candidate(genotype, out_dir, *, protocol, candidate_id):
    if not isinstance(genotype, CPPNGenome) or not isinstance(
        protocol, disturbance.DisturbanceConfig
    ):
        raise ValueError("invalid genotype or protocol")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "running",
        "candidate_id": candidate_id,
        "trials": [
            {"condition": name, "status": "not_run"} for name in ("normal", "force")
        ],
        "failure": None,
    }
    runner._write_json(out / "status.json", status)
    evidence = {}
    active = None
    stage = "execution"
    try:
        for active in status["trials"]:
            name = active["condition"]
            active["status"] = "running"
            stage = "artifact"
            runner._write_json(out / "status.json", status)
            stage = "execution"
            directory = out / name
            record = runner._run_trial(
                genotype.to_dict(),
                0,
                False,
                0.01,
                directory,
                protocol.observation,
                candidate_id=candidate_id,
                world_factory=partial(
                    disturbance.DisturbanceWorld,
                    protocol=protocol,
                    force_on=name == "force",
                    stop_drive=False,
                ),
            )
            active["execution_status"] = record["status"]
            result = runner._candidate_result(record, directory)
            stage = "artifact"
            _metadata(directory, protocol, candidate=result)
            runner._write_json(directory / "result.json", result.to_dict())
            runner._write_json(
                directory / "intervention.json",
                {
                    "protocol": asdict(protocol),
                    "force_on": name == "force",
                    "drive_off": False,
                    "command_replay": False,
                },
            )
            if result.status != "completed" and result.reason != "not_applicable":
                raise SelectionFailure(
                    result.reason or "missing failure reason", "execution"
                )
            stage = "comparison"
            current = runner.read_candidate_evidence(
                result,
                genotype.to_dict(),
                protocol.observation,
                allow_not_applicable=True,
            )
            if result.reason == "not_applicable":
                _check_no_bond(current, directory, protocol)
                active["status"] = "ineligible"
            else:
                disturbance._check_intervention(current, name, protocol)
                active["status"] = "completed"
            evidence[name] = current
            stage = "artifact"
            runner._write_json(out / "status.json", status)
        stage = "comparison"
        baseline, loaded = evidence["normal"], evidence["force"]
        end = protocol.start_interval + 1
        if baseline["frames"][:end] != loaded["frames"][:end] or [
            e
            for e in baseline["events"]
            if e["control_interval"] < protocol.start_interval
        ] != [
            e
            for e in loaded["events"]
            if e["control_interval"] < protocol.start_interval
        ]:
            raise SelectionFailure("pre-intervention prefix mismatch")
        ineligible = baseline["result"]["reason"] == "not_applicable"
        if ineligible != (loaded["result"]["reason"] == "not_applicable"):
            raise SelectionFailure("paired applicability mismatch")
        evaluation = {
            "candidate_id": candidate_id,
            "status": "ineligible" if ineligible else "eligible",
            "reason": "no_physical_bond" if ineligible else None,
            "score": None,
            "samples": 0,
            "evidence_sha256": {
                name: _digest(value) for name, value in evidence.items()
            },
        }
        if ineligible:
            if baseline != loaded:
                raise SelectionFailure("ineligible paired evidence mismatch")
        else:
            targets = [
                next(
                    e
                    for e in evidence[name]["events"]
                    if e["event"] == "disturbance_target"
                )
                for name in ("normal", "force")
            ]
            if targets[0] != targets[1]:
                raise SelectionFailure("paired target mismatch")
            series, _ = disturbance._response_series(evidence, protocol)
            response = series["force"]["length"] - series["normal"]["length"]
            times = np.array(
                [
                    frame["simulation_time"]
                    for frame in baseline["frames"][protocol.start_interval :]
                ]
            )
            loaded_times = np.array(
                [
                    frame["simulation_time"]
                    for frame in loaded["frames"][protocol.start_interval :]
                ]
            )
            if (
                len(response)
                != protocol.observation.control_steps - protocol.start_interval + 1
                or not np.isfinite(response).all()
                or not np.isfinite(times).all()
                or not np.array_equal(times, loaded_times)
            ):
                raise SelectionFailure("invalid response samples")
            evaluation.update(
                score=float(np.max(np.abs(response))),
                samples=len(response),
                target_cell_ids=targets[0]["cell_ids"],
            )
            stage = "artifact"
            write_metrics_csv_npz(
                out,
                {"time": times, "length_response": response},
                header=("time", "length_response"),
                csv_name="responses.csv",
                npz_name="responses.npz",
            )
        stage = "artifact"
        runner._write_json(out / "evaluation.json", evaluation)
        status["status"] = evaluation["status"]
        runner._write_json(out / "status.json", status)
        return evaluation
    except (
        SelectionFailure,
        disturbance.DisturbanceFailure,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        failure = _failure(exc, stage)
        status.update(status="failed", failure=failure)
        if active is not None and active["status"] == "running":
            active.update(status="failed", failure=failure)
        runner._write_json(out / "status.json", status)
        raise


def _failure(exc, stage):
    if isinstance(exc, (SelectionFailure, disturbance.DisturbanceFailure)):
        stage, reason = exc.stage, exc.reason
    else:
        reason = type(exc).__name__
    if isinstance(exc, (OSError, subprocess.SubprocessError)):
        stage = "artifact"
    return {"stage": stage, "reason": reason, "message": str(exc)}


def _save_summary(out, series_records):
    names = (
        "condition",
        "seed",
        "round",
        "parent_score",
        "selected_score",
        "eligible_candidates",
    )
    columns = {name: [] for name in names}
    for series in series_records:
        for record in series["rounds"]:
            rows = record["candidates"]
            parent = rows[0]
            winner = next(
                row for row in rows if row["candidate_id"] == record["selected_id"]
            )
            if parent["status"] != "eligible":
                raise SelectionFailure("previously selected parent became ineligible")
            values = (
                CONDITIONS.index(series["condition"]),
                series["seed"],
                record["round"],
                parent["score"],
                winner["score"],
                sum(row["status"] == "eligible" for row in rows),
            )
            for name, value in zip(names, values):
                columns[name].append(value)
    arrays = {name: np.array(values) for name, values in columns.items()}
    write_metrics_csv_npz(
        out,
        arrays,
        header=names,
        csv_name="selection.csv",
        npz_name="selection.npz",
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    seeds = sorted({series["seed"] for series in series_records})
    figure = Figure(figsize=(5 * len(seeds), 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(1, len(seeds)))
    for axis, seed in zip(axes, seeds):
        for condition_index, condition in enumerate(CONDITIONS):
            mask = (arrays["seed"] == seed) & (arrays["condition"] == condition_index)
            scores = arrays["selected_score"][mask]
            axis.plot(
                [0, *arrays["round"][mask]],
                [arrays["parent_score"][mask][0], *scores],
                marker="o",
                label=condition,
            )
        axis.set(
            title=f"Experiment seed {seed}",
            xlabel="Selection round",
            ylabel="Peak sampled bond-length response",
        )
        axis.legend()
    figure.savefig(out / "selection.png", dpi=150)
    figure.clear()


def _artifact_hashes(directory):
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise SelectionFailure(
                "checkpoint artifacts must not be symlinks", "checkpoint"
            )
        if path.is_file() and path != directory / "checkpoint.json":
            hashes[str(path.relative_to(directory))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return hashes


def _boundary(directory, root):
    series = _read(directory / "series.json")
    record = series["rounds"][-1]
    winners = [
        row
        for row in record["candidates"]
        if row["candidate_id"] == record["selected_id"] and row["status"] == "eligible"
    ]
    if len(winners) != 1 or record["round"] != len(series["rounds"]):
        raise SelectionFailure("invalid checkpoint selection boundary", "checkpoint")
    return {
        "path": str(directory.relative_to(root)),
        "completed_rounds": record["round"],
        "parent_id": winners[0]["candidate_id"],
        "genotype": winners[0]["genotype"],
        "mutation_rng": record["mutation_rng_after"],
        "selection_rng": record["selection_rng_after"],
    }


def _publish_checkpoint(out, directories):
    checkpoint = {
        "schema_version": 1,
        "series": [_boundary(directory, out) for directory in directories],
        "files": _artifact_hashes(out),
    }
    temporary = out / ".checkpoint.json.tmp"
    runner._write_json(temporary, checkpoint)
    temporary.replace(out / "checkpoint.json")


def _resume_config(source):
    saved = _read(source / "config.json")["selection"]
    protocol = dict(saved["protocol"])
    protocol["observation"] = runner.ObservationConfig(**protocol["observation"])
    return SelectionConfig(
        **{
            **saved,
            "seeds": tuple(saved["seeds"]),
            "protocol": disturbance.DisturbanceConfig(**protocol),
        }
    )


def _restore_checkpoint(source, out, config, entries):
    checkpoint = _read(source / "checkpoint.json")
    if (
        type(checkpoint["schema_version"]) is not int
        or checkpoint["schema_version"] != 1
        or checkpoint["files"] != _artifact_hashes(source)
    ):
        raise SelectionFailure("checkpoint artifact integrity mismatch", "checkpoint")
    saved_status = _read(source / "status.json")
    stop = saved_status.get("paused_after_round")
    if (
        saved_status["status"] != "paused"
        or saved_status["failure"] is not None
        or type(stop) is not int
        or not 1 <= stop < config.rounds
    ):
        raise SelectionFailure(
            "checkpoint requires a normal boundary pause", "checkpoint"
        )
    if _digest(_read(source / "config.json")) != _digest(_read(out / "config.json")):
        raise SelectionFailure("checkpoint configuration mismatch", "checkpoint")
    current_metadata = _read(out / "metadata.json")
    previous_metadata = _read(source / "metadata.json")
    identity_fields = ("revision", "workspace_diff", "source_snapshot", "versions")
    if any(current_metadata[key] != previous_metadata[key] for key in identity_fields):
        raise SelectionFailure("checkpoint compatibility mismatch", "checkpoint")
    directories = [
        source / condition / f"seed_{seed}" / repeat
        for condition in CONDITIONS
        for seed in config.seeds
        for repeat in REPEATS[: config.repeats]
    ]
    boundaries = [_boundary(directory, source) for directory in directories]
    if checkpoint["series"] != boundaries or any(
        item["completed_rounds"] != stop for item in boundaries
    ):
        raise SelectionFailure("checkpoint boundary state mismatch", "checkpoint")
    expected_entries = []
    for entry in entries:
        expected = dict(entry)
        if entry["round"] <= stop:
            evaluation = _read(source / entry["path"] / "evaluation.json")
            if evaluation["status"] not in ("eligible", "ineligible"):
                raise SelectionFailure(
                    "checkpoint contains unfinished evaluation", "checkpoint"
                )
            expected["status"] = evaluation["status"]
        elif (source / entry["path"]).exists():
            raise SelectionFailure(
                "checkpoint contains an unfinished round", "checkpoint"
            )
        expected_entries.append(expected)
    if saved_status["candidates"] != expected_entries:
        raise SelectionFailure("checkpoint candidate status mismatch", "checkpoint")

    shutil.copytree(source, out, dirs_exist_ok=True)
    if checkpoint["files"] != _artifact_hashes(out):
        raise SelectionFailure("checkpoint copy integrity mismatch", "checkpoint")
    (out / "metadata.json").replace(out / "source_metadata.json")
    (out / "checkpoint.json").replace(out / "source_checkpoint.json")
    runner._write_json(out / "metadata.json", current_metadata)
    runner._write_json(
        out / "resume.json",
        {
            "source": str(source.resolve()),
            "source_checkpoint_sha256": _digest(checkpoint),
            "completed_rounds": stop,
        },
    )
    for entry, saved in zip(entries, expected_entries):
        entry.update(saved)
        if entry["round"] <= stop:
            for name in ("normal", "force"):
                directory = out / entry["path"] / name
                result = _read(directory / "result.json")
                result["out_dir"] = str(directory)
                runner._write_json(directory / "result.json", result)
    return {item["path"]: item for item in boundaries}


def run_selection(out_dir, *, config=None, stop_after_round=None, resume_from=None):
    source = None if resume_from is None else Path(resume_from)
    if source is not None:
        if config is not None or stop_after_round is not None:
            raise ValueError(
                "resume cannot override configuration or request another pause"
            )
        if (
            source.resolve() == Path(out_dir).resolve()
            or source.resolve() in Path(out_dir).resolve().parents
        ):
            raise ValueError("resume output must be outside the source directory")
        config = _resume_config(source)
    config = SelectionConfig() if config is None else config
    if not isinstance(config, SelectionConfig):
        raise ValueError("config must be a SelectionConfig")
    if stop_after_round is not None and (
        type(stop_after_round) is not int or not 1 <= stop_after_round < config.rounds
    ):
        raise ValueError("stop_after_round must precede the final selection round")
    last_round = config.rounds if stop_after_round is None else stop_after_round
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    roles = ("parent", *(f"child_{i + 1}" for i in range(config.children)))
    entries = [
        {
            "condition": condition,
            "seed": int(seed),
            "repeat": repeat,
            "round": generation,
            "role": role,
            "status": "not_run",
            "path": str(
                Path(condition) / f"seed_{seed}" / repeat / f"round_{generation}" / role
            ),
        }
        for condition in CONDITIONS
        for seed in config.seeds
        for repeat in REPEATS[: config.repeats]
        for generation in range(1, config.rounds + 1)
        for role in roles
    ]
    status = {"status": "running", "candidates": entries, "failure": None}
    comparison = {"replay_matches": {}}
    runner._write_json(out / "status.json", status)
    primary = []
    cursor = 0
    active = None
    stage = "artifact"
    directories = []
    try:
        runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "experiment": "body_tensile_selection",
                "definition_version": 1,
                "selection": asdict(config),
                "mutation": asdict(MUTATION),
                "initialization_seed": 0,
                "rollout_seed": 0,
                "conditions": list(CONDITIONS),
                "planned_rollouts": len(entries) * 2,
                "contract_conditions": config in (
                    SelectionConfig(), SelectionConfig(rounds=4)
                ),
            },
        )
        _metadata(out, config.protocol)
        boundaries = (
            {} if source is None else _restore_checkpoint(source, out, config, entries)
        )
        runner._write_json(out / "status.json", status)
        for condition in CONDITIONS:
            for seed in config.seeds:
                for repeat in REPEATS[: config.repeats]:
                    stage = "generation"
                    parent = runner.initial_genome(0)
                    founder_id = f"{condition}:seed{seed}:founder"
                    source_id = founder_id
                    mutation_seed, selection_seed = np.random.SeedSequence(
                        int(seed)
                    ).spawn(2)
                    mutation_rng = np.random.Generator(np.random.PCG64(mutation_seed))
                    selection_rng = np.random.Generator(np.random.PCG64(selection_seed))
                    directory = out / condition / f"seed_{seed}" / repeat
                    directories.append(directory)
                    series = {
                        "condition": condition,
                        "seed": int(seed),
                        "founder_id": founder_id,
                        "founder": parent.to_dict(),
                        "rng_initial": {
                            "mutation": mutation_rng.bit_generator.state,
                            "selection": selection_rng.bit_generator.state,
                        },
                        "rounds": [],
                    }
                    boundary = boundaries.get(str(directory.relative_to(out)))
                    first_round = 1
                    if boundary is None:
                        directory.mkdir(parents=True, exist_ok=False)
                        runner._write_json(directory / "series.json", series)
                    else:
                        series = _read(directory / "series.json")
                        parent = CPPNGenome.from_dict(boundary["genotype"])
                        source_id = boundary["parent_id"]
                        mutation_rng.bit_generator.state = boundary["mutation_rng"]
                        selection_rng.bit_generator.state = boundary["selection_rng"]
                        first_round = boundary["completed_rounds"] + 1
                        cursor += boundary["completed_rounds"] * len(roles)
                    for generation in range(first_round, last_round + 1):
                        stage = "generation"
                        parent_before = parent.to_dict()
                        children = []
                        for _ in range(config.children):
                            if condition == "copy":
                                child, mutation = (
                                    CPPNGenome.from_dict(parent_before),
                                    (),
                                )
                            else:
                                child, mutation = parent.mutate(MUTATION, mutation_rng)
                            children.append(
                                (child, [asdict(item) for item in mutation])
                            )
                        if parent.to_dict() != parent_before:
                            raise SelectionFailure(
                                "mutation modified parent", "generation"
                            )
                        candidates = [
                            (CPPNGenome.from_dict(parent_before), []),
                            *children,
                        ]
                        round_record = {
                            "round": generation,
                            "candidates": [],
                            "selected_id": None,
                            "mutation_rng_after": mutation_rng.bit_generator.state,
                        }
                        series["rounds"].append(round_record)
                        for role, (genome, mutation) in zip(roles, candidates):
                            active = entries[cursor]
                            cursor += 1
                            candidate_id = (
                                f"{condition}:seed{seed}:r{generation}:{role}"
                            )
                            row = {
                                "candidate_id": candidate_id,
                                "source_id": source_id,
                                "role": role,
                                "genotype": genome.to_dict(),
                                "mutation": mutation,
                                "status": "running",
                            }
                            round_record["candidates"].append(row)
                            active["status"] = "running"
                            stage = "artifact"
                            runner._write_json(out / "status.json", status)
                            runner._write_json(directory / "series.json", series)
                            stage = "evaluation"
                            evaluation = evaluate_candidate(
                                genome,
                                out / active["path"],
                                protocol=config.protocol,
                                candidate_id=candidate_id,
                            )
                            row.update(evaluation)
                            active["status"] = row["status"]
                            stage = "artifact"
                            runner._write_json(directory / "series.json", series)
                            runner._write_json(out / "status.json", status)
                        stage = "selection"
                        winner = choose_candidate(
                            round_record["candidates"], condition, selection_rng
                        )
                        round_record["selected_id"] = winner["candidate_id"]
                        round_record["selection_rng_after"] = (
                            selection_rng.bit_generator.state
                        )
                        parent = CPPNGenome.from_dict(winner["genotype"])
                        source_id = winner["candidate_id"]
                        stage = "artifact"
                        runner._write_json(directory / "series.json", series)
                    cursor += (config.rounds - last_round) * len(roles)
                    if repeat == "normal":
                        primary.append(series)
                    else:
                        stage = "comparison"
                        reference = _read(directory.parent / "normal" / "series.json")
                        matches = _digest(reference) == _digest(series)
                        comparison["replay_matches"][
                            f"{condition}:seed{seed}"
                        ] = matches
                        runner._write_json(out / "comparison.json", comparison)
                        if not matches:
                            raise SelectionFailure(
                                "full selection series replay mismatch"
                            )
        stage = "artifact"
        _save_summary(out, primary)
        runner._write_json(out / "comparison.json", comparison)
        status["status"] = "completed" if stop_after_round is None else "paused"
        if stop_after_round is not None:
            status["paused_after_round"] = stop_after_round
        runner._write_json(out / "status.json", status)
        if stop_after_round is not None:
            _publish_checkpoint(out, directories)
    except (
        SelectionFailure,
        disturbance.DisturbanceFailure,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        status.update(status="failed", failure=_failure(exc, stage))
        if active is not None and active["status"] == "running":
            active.update(status="failed", failure=status["failure"])
        runner._write_json(out / "status.json", status)
        raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rounds",
        type=int,
        choices=range(1, 5),
        help="selection rounds for a new run (default: 2; main experiment: 4)",
    )
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--stop-after-round", type=int)
    operation.add_argument("--resume-from", type=Path)
    args = parser.parse_args(argv)
    if args.resume_from is not None and args.rounds is not None:
        parser.error("--resume-from uses the saved round count; omit --rounds")
    run_selection(
        args.out,
        config=None if args.rounds is None else SelectionConfig(rounds=args.rounds),
        stop_after_round=args.stop_after_round,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
