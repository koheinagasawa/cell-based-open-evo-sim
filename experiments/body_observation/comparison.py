"""Compare all parents and children from a saved tensile-selection experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from experiments.body_observation import disturbance, runner, selection
from experiments.common.metrics import write_metrics_csv_npz
from simulation.cppn import CPPNGenome

ENVIRONMENTS = ("normal", "force")


class ComparisonFailure(ValueError):
    pass


def _load_candidate(directory, row, protocol):
    evaluation = selection._read(directory / "evaluation.json")
    if any(row[key] != value for key, value in evaluation.items()):
        raise ComparisonFailure("candidate evaluation disagrees with series")
    if row["status"] not in ("eligible", "ineligible"):
        raise ComparisonFailure("candidate has no completed evaluation")
    evidence = {}
    for environment in ENVIRONMENTS:
        trial = directory / environment
        saved = selection._read(trial / "result.json")
        result = runner._candidate_result(
            selection._read(trial / "status.json"), Path(saved["out_dir"])
        )
        if result.candidate_id != row["candidate_id"]:
            raise ComparisonFailure("candidate identity mismatch")
        current = runner.read_candidate_evidence(
            result,
            row["genotype"],
            protocol.observation,
            allow_not_applicable=True,
            artifact_dir=trial,
        )
        if (
            result.seed != 0
            or result.physics_dt != 0.01
            or result.drive_off
            or any(
                frame["simulation_time"] != frame["time"] * 0.1
                for frame in current["frames"]
            )
            or selection._digest(current) != row["evidence_sha256"][environment]
        ):
            raise ComparisonFailure("candidate evidence mismatch")
        if row["status"] == "ineligible":
            if row["score"] is not None or row["reason"] != "no_physical_bond":
                raise ComparisonFailure("invalid ineligible candidate")
            selection._check_no_bond(current, trial, protocol)
        else:
            disturbance._check_intervention(current, environment, protocol)
        evidence[environment] = current
    normal, force = (evidence[name] for name in ENVIRONMENTS)
    if (
        normal["frames"][: protocol.start_interval + 1]
        != force["frames"][: protocol.start_interval + 1]
    ):
        raise ComparisonFailure("paired pre-intervention state mismatch")
    if row["status"] == "ineligible":
        if normal != force or any(
            (directory / f"responses.{ext}").exists() for ext in ("csv", "npz")
        ):
            raise ComparisonFailure("invalid ineligible paired evidence")
    else:
        series, pair = disturbance._response_series(evidence, protocol)
        targets = [
            [
                event
                for event in evidence[name]["events"]
                if event["event"] == "disturbance_target"
            ]
            for name in ENVIRONMENTS
        ]
        response = series["force"]["length"] - series["normal"]["length"]
        times = np.asarray(
            [
                frame["simulation_time"]
                for frame in normal["frames"][protocol.start_interval :]
            ]
        )
        expected = {"time": times, "length_response": response}
        if (
            targets[0] != targets[1]
            or pair != row["target_cell_ids"]
            or len(response) != row["samples"]
            or not np.isfinite(response).all()
            or float(np.max(np.abs(response))) != row["score"]
        ):
            raise ComparisonFailure("saved score or target mismatch")
        with np.load(directory / "responses.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(expected) or any(
                not np.array_equal(archive[key], values)
                for key, values in expected.items()
            ):
                raise ComparisonFailure("response NPZ mismatch")
        with (directory / "responses.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(expected):
                raise ComparisonFailure("response CSV header mismatch")
            records = list(reader)
        if any(
            not np.array_equal([float(record[key]) for record in records], values)
            for key, values in expected.items()
        ):
            raise ComparisonFailure("response CSV mismatch")
    return evidence


def _table(out, name, columns, rows):
    if any(len(row) != len(columns) for row in rows):
        raise ComparisonFailure(f"invalid {name} column count")
    arrays = {
        key: np.asarray([row[index] for row in rows])
        for index, key in enumerate(columns)
    }
    if any(
        values.dtype.kind in "fc" and not np.isfinite(values).all()
        for values in arrays.values()
    ):
        raise ComparisonFailure(f"nonfinite {name} values")
    write_metrics_csv_npz(
        out, arrays, header=columns, csv_name=f"{name}.csv", npz_name=f"{name}.npz"
    )


def _trajectory_indices(frames):
    return sorted(set(range(0, len(frames), 10)) | {len(frames) - 1})


def _write_group(out, rows, evidence, protocol, *, selected_id):
    out.mkdir(parents=True, exist_ok=False)
    indices = (
        0,
        protocol.start_interval,
        protocol.start_interval + protocol.pulse_intervals,
        protocol.observation.control_steps,
    )
    descriptors, cells, bonds, responses, events = [], [], [], [], []
    all_positions = []
    for row, trials in zip(rows, evidence):
        descriptor = {
            **row,
            "selected": row["candidate_id"] == selected_id,
            "snapshots": {},
            "trajectory_times": {},
        }
        for environment in ENVIRONMENTS:
            frames = trials[environment]["frames"]
            trajectory = _trajectory_indices(frames)
            descriptor["snapshots"][environment] = [
                frames[index] if index < len(frames) else None for index in indices
            ]
            descriptor["trajectory_times"][environment] = [
                frames[index]["simulation_time"] for index in trajectory
            ]
            events.append(
                {
                    "candidate_id": row["candidate_id"],
                    "environment": environment,
                    "events": trials[environment]["events"],
                }
            )
            for index, frame in enumerate(frames):
                prefix = (row["candidate_id"], environment, frame["simulation_time"])
                positions = {}
                for cell in frame["cells"]:
                    positions[cell["id"]] = np.asarray(cell["position"])
                    all_positions.append(cell["position"])
                    cells.append(
                        (
                            *prefix,
                            cell["id"],
                            cell["birth_order"],
                            *cell["position"],
                            *cell["velocity"],
                            *cell["development_position"],
                            *cell["state"],
                            cell["profile"],
                            cell["age"],
                            cell["requested_contraction"],
                            cell["applied_contraction"],
                            cell["energy"],
                            int(index in indices),
                            int(index in trajectory),
                        )
                    )
                for first, second in frame["bonds"]:
                    bonds.append(
                        (
                            *prefix,
                            first,
                            second,
                            float(np.linalg.norm(positions[second] - positions[first])),
                        )
                    )
        if row["status"] == "eligible":
            lengths, pair = disturbance._response_series(trials, protocol)
            for frame, baseline, loaded in zip(
                trials["normal"]["frames"][protocol.start_interval :],
                lengths["normal"]["length"],
                lengths["force"]["length"],
            ):
                responses.append(
                    (
                        row["candidate_id"],
                        frame["simulation_time"],
                        *pair,
                        baseline,
                        loaded,
                        loaded - baseline,
                    )
                )
        descriptors.append(descriptor)
    _table(
        out,
        "cells",
        (
            "candidate_id",
            "environment",
            "time",
            "cell_id",
            "birth_order",
            "x",
            "y",
            "vx",
            "vy",
            "development_x",
            "development_y",
            "state_0",
            "state_1",
            "state_2",
            "state_3",
            "profile",
            "age",
            "requested_contraction",
            "applied_contraction",
            "growth_budget",
            "snapshot",
            "trajectory",
        ),
        cells,
    )
    _table(
        out,
        "bonds",
        ("candidate_id", "environment", "time", "first", "second", "length"),
        bonds,
    )
    _table(
        out,
        "responses",
        (
            "candidate_id",
            "time",
            "first",
            "second",
            "normal_length",
            "force_length",
            "length_response",
        ),
        responses,
    )
    positions = np.asarray(all_positions)
    lower, upper = positions.min(axis=0) - 0.75, positions.max(axis=0) + 0.75
    bounds = [float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1])]
    saved = {
        "selected_id": selected_id,
        "snapshot_times": [index * 0.1 for index in indices],
        "bounds": bounds,
        "candidates": descriptors,
        "identity": "Cell IDs identify cells within a candidate, not homologous cells across candidates.",
        "cell_glyph_radius": 0.5,
    }
    runner._write_json(out / "comparison.json", saved)
    runner._write_json(out / "events.json", events)
    _render(out, saved, evidence, protocol)
    return saved


def _body_axes(axis, bounds):
    axis.set(xlim=bounds[:2], ylim=bounds[2:], aspect="equal")
    axis.grid(alpha=0.15)


def _render(out, saved, evidence, protocol):
    rows, bounds = saved["candidates"], saved["bounds"]
    # Use one color per birth order within each candidate, not across lineages.
    from matplotlib import colormaps

    colors = colormaps["tab10"]
    bodies = Figure(figsize=(14, 4 * len(rows)), layout="constrained")
    FigureCanvasAgg(bodies)
    axes = bodies.subplots(len(rows) * 2, 4, squeeze=False)
    trajectories = Figure(figsize=(10, 3.5 * len(rows)), layout="constrained")
    FigureCanvasAgg(trajectories)
    paths = trajectories.subplots(len(rows), 2, squeeze=False)
    commands = Figure(figsize=(16, 3.2 * len(rows)), layout="constrained")
    FigureCanvasAgg(commands)
    curves = commands.subplots(len(rows), 3, squeeze=False)
    peak = max([row["score"] for row in rows if row["score"] is not None] + [1e-6])
    for ri, (row, trials) in enumerate(zip(rows, evidence)):
        label = row["role"] + (" [selected]" if row["selected"] else "")
        for ei, environment in enumerate(ENVIRONMENTS):
            frames = trials[environment]["frames"]
            for ti, (time, frame) in enumerate(
                zip(saved["snapshot_times"], row["snapshots"][environment])
            ):
                axis = axes[ri * 2 + ei, ti]
                _body_axes(axis, bounds)
                axis.set_title(f"{label} / {environment}\nt={time:g}", fontsize=9)
                if frame is None:
                    axis.text(
                        0.5, 0.5, "Not observed", transform=axis.transAxes, ha="center"
                    )
                    continue
                positions = {cell["id"]: cell["position"] for cell in frame["cells"]}
                for first, second in frame["bonds"]:
                    axis.plot(
                        *np.asarray([positions[first], positions[second]]).T,
                        color="black",
                        linewidth=1,
                    )
                for cell in frame["cells"]:
                    axis.add_patch(
                        Circle(
                            cell["position"],
                            0.5,
                            color=colors(cell["birth_order"] % 10),
                            alpha=0.4,
                        )
                    )
                    axis.text(
                        *cell["position"],
                        str(cell["birth_order"]),
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
            axis = paths[ri, ei]
            _body_axes(axis, bounds)
            axis.set_title(f"{label} / {environment}")
            sampled = [frames[index] for index in _trajectory_indices(frames)]
            ids = sorted({cell["id"] for frame in frames for cell in frame["cells"]})
            for cell_id in ids:
                entries = [
                    (frame["simulation_time"], cell)
                    for frame in frames
                    for cell in frame["cells"]
                    if cell["id"] == cell_id
                ]
                birth_order = entries[0][1]["birth_order"]
                color = colors(birth_order % 10)
                points = [
                    cell["position"]
                    for frame in sampled
                    for cell in frame["cells"]
                    if cell["id"] == cell_id
                ]
                if points:
                    axis.plot(
                        *np.asarray(points).T,
                        marker=".",
                        color=color,
                        label=f"b{birth_order}",
                    )
                for ci, field in enumerate(
                    ("requested_contraction", "applied_contraction")
                ):
                    curves[ri, ci].plot(
                        [time for time, _ in entries],
                        [cell[field] for _, cell in entries],
                        color=color,
                        linestyle="--" if environment == "normal" else "-",
                        label=f"{environment}:b{birth_order}",
                    )
            axis.legend(fontsize=6)
        for ci, title in enumerate(
            ("Requested contraction", "Applied contraction", "Bond-length response")
        ):
            axis = curves[ri, ci]
            axis.set_title(f"{label}: {title}", fontsize=10)
            axis.set_xlabel("Simulation time")
            axis.axvspan(
                protocol.start_interval * 0.1,
                (protocol.start_interval + protocol.pulse_intervals) * 0.1,
                alpha=0.1,
                color="gray",
            )
            if ci < 2:
                axis.set_ylim(-1.05, 1.05)
                axis.legend(fontsize=6, ncol=2)
        axis = curves[ri, 2]
        if row["status"] == "ineligible":
            axis.text(
                0.5,
                0.5,
                "Ineligible: no physical bond\nNo response observed",
                transform=axis.transAxes,
                ha="center",
            )
        else:
            series, _ = disturbance._response_series(trials, protocol)
            axis.plot(
                [
                    frame["simulation_time"]
                    for frame in trials["normal"]["frames"][protocol.start_interval :]
                ],
                series["force"]["length"] - series["normal"]["length"],
            )
            axis.set_title(f"{label}: response\nscore={row['score']:.9g}", fontsize=10)
        axis.set_ylim(-peak * 1.1, peak * 1.1)
    for figure, name in (
        (bodies, "bodies.png"),
        (trajectories, "trajectories.png"),
        (commands, "commands_response.png"),
    ):
        figure.suptitle(rows[0]["candidate_id"].rsplit(":", 1)[0], fontsize=12)
        figure.savefig(out / name, dpi=120)
        figure.clear()


def _read_series(source, condition, seed, config):
    directory = source / condition / f"seed_{seed}"
    normal = selection._read(directory / "normal" / "series.json")
    replay = selection._read(directory / "replay" / "series.json")
    if normal != replay:
        raise ComparisonFailure("selection series replay mismatch")
    if (
        normal["condition"] != condition
        or normal["seed"] != seed
        or len(normal["rounds"]) != config.rounds
    ):
        raise ComparisonFailure("selection series identity or length mismatch")
    previous_id, genotype = normal["founder_id"], normal["founder"]
    roles = ["parent", *(f"child_{i+1}" for i in range(config.children))]
    for generation, record in enumerate(normal["rounds"], 1):
        rows = record["candidates"]
        if record["round"] != generation or [row["role"] for row in rows] != roles:
            raise ComparisonFailure("candidate order or round mismatch")
        for row in rows:
            CPPNGenome.from_dict(row["genotype"])
            if (
                row["source_id"] != previous_id
                or row["candidate_id"]
                != f"{condition}:seed{seed}:r{generation}:{row['role']}"
            ):
                raise ComparisonFailure("candidate lineage mismatch")
        if rows[0]["genotype"] != genotype:
            raise ComparisonFailure("parent genotype inheritance mismatch")
        winners = [
            row
            for row in rows
            if row["candidate_id"] == record["selected_id"]
            and row["status"] == "eligible"
        ]
        if len(winners) != 1:
            raise ComparisonFailure("invalid selected candidate")
        if (
            condition != "random"
            and selection.choose_candidate(rows, condition, None)["candidate_id"]
            != record["selected_id"]
        ):
            raise ComparisonFailure("selected candidate disagrees with scores")
        previous_id, genotype = winners[0]["candidate_id"], winners[0]["genotype"]
    return normal


def run_comparison(source_dir, out_dir):
    source, out = Path(source_dir), Path(out_dir)
    if source.resolve() == out.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError("comparison output must be outside its source")
    out.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "running",
        "groups": [],
        "displayed_candidates": 0,
        "additional_rollouts": 0,
        "failure": None,
    }
    runner._write_json(out / "status.json", status)
    active = None
    try:
        config = selection._resume_config(source)
        source_config = selection._read(source / "config.json")
        source_status = selection._read(source / "status.json")
        if (
            source_status["status"] != "completed"
            or source_status["failure"] is not None
            or config.repeats != 2
            or source_config["conditions"] != list(selection.CONDITIONS)
            or source_config["mutation"] != asdict(selection.MUTATION)
            or source_config["schema_version"] != 1
            or source_config["definition_version"] != 1
            or source_config["experiment"] != "body_tensile_selection"
            or source_config["initialization_seed"] != 0
            or source_config["rollout_seed"] != 0
        ):
            raise ComparisonFailure("unsupported or incomplete selection source")
        expected_count = (
            len(selection.CONDITIONS)
            * len(config.seeds)
            * config.rounds
            * (config.children + 1)
            * 2
        )
        if (
            len(source_status["candidates"]) != expected_count
            or source_config["planned_rollouts"] != expected_count * 2
        ):
            raise ComparisonFailure("source candidate budget mismatch")
        matches = selection._read(source / "comparison.json")["replay_matches"]
        if matches != {
            f"{condition}:seed{seed}": True
            for condition in selection.CONDITIONS
            for seed in config.seeds
        }:
            raise ComparisonFailure("source replay verification is incomplete")
        runner._write_json(
            out / "source_metadata.json", selection._read(source / "metadata.json")
        )
        selection._metadata(out, config.protocol)
        metadata = selection._read(out / "metadata.json")
        content = Path(__file__).read_text(encoding="utf-8")
        metadata["source_snapshot"].append(
            {
                "path": str(
                    Path(__file__)
                    .resolve()
                    .relative_to(Path(__file__).resolve().parents[2])
                ),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
        metadata.update(
            mode="body_comparison",
            purpose="descriptive saved parent-child comparison; no new simulation",
            source=str(source.resolve()),
            source_config=source_config,
            additional_rollouts=0,
            trajectory_interval=1.0,
            seeds=list(config.seeds),
            runs=[],
            initialization={"method": "none; read saved artifacts", "rng": "none"},
        )
        runner._write_json(out / "metadata.json", metadata)
        expected_statuses = []
        for condition in selection.CONDITIONS:
            for seed in config.seeds:
                series = _read_series(source, condition, seed, config)
                for record in series["rounds"]:
                    path = Path(condition) / f"seed_{seed}" / f"round_{record['round']}"
                    entry = {"path": str(path), "status": "running"}
                    active = entry
                    status["groups"].append(entry)
                    runner._write_json(out / "status.json", status)
                    records = []
                    for row in record["candidates"]:
                        primary = None
                        for repeat in selection.REPEATS:
                            relative = (
                                Path(condition)
                                / f"seed_{seed}"
                                / repeat
                                / f"round_{record['round']}"
                                / row["role"]
                            )
                            expected_statuses.append(
                                {
                                    "condition": condition,
                                    "seed": seed,
                                    "repeat": repeat,
                                    "round": record["round"],
                                    "role": row["role"],
                                    "status": row["status"],
                                    "path": str(relative),
                                }
                            )
                            current = _load_candidate(
                                source / relative, row, config.protocol
                            )
                            if primary is None:
                                primary = current
                            elif primary != current:
                                raise ComparisonFailure("candidate replay mismatch")
                        records.append(primary)
                    _write_group(
                        out / path,
                        record["candidates"],
                        records,
                        config.protocol,
                        selected_id=record["selected_id"],
                    )
                    entry["status"] = "completed"
                    active = None
                    status["displayed_candidates"] += len(records)
                    runner._write_json(out / "status.json", status)
        by_path = lambda entries: sorted(entries, key=lambda entry: entry["path"])
        if by_path(source_status["candidates"]) != by_path(expected_statuses):
            raise ComparisonFailure("source status and lineage disagree")
        status["status"] = "completed"
        runner._write_json(out / "status.json", status)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ArithmeticError,
        StopIteration,
        selection.SelectionFailure,
        disturbance.DisturbanceFailure,
        subprocess.SubprocessError,
    ) as exc:
        status.update(
            status="failed", failure={"type": type(exc).__name__, "message": str(exc)}
        )
        if active is not None:
            active.update(status="failed", failure=status["failure"])
        runner._write_json(out / "status.json", status)
        raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_comparison(args.source, args.out)


if __name__ == "__main__":
    main()
