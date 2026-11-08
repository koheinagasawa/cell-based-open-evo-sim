"""Compare a finite tensile load with matched active and drive-off controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from functools import partial
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from experiments.body_observation import runner
from experiments.common.metrics import write_metrics_csv_npz
from simulation.cppn import CPPNGenome
from simulation.minimal_organism import MinimalOrganismWorld

CONDITIONS = ("normal", "drive_off", "force", "force_drive_off")
REPLAY_CONDITIONS = ("normal", "command_replay", "force", "force_command_replay")


@dataclass(frozen=True)
class DisturbanceConfig:
    start_interval: int = 200
    pulse_intervals: int = 10
    force: float = 1.0
    observation: runner.ObservationConfig = field(
        default_factory=runner.ObservationConfig
    )

    def __post_init__(self):
        for name in ("start_interval", "pulse_intervals"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if (
            not isinstance(self.force, Real)
            or isinstance(self.force, bool)
            or not np.isfinite(self.force)
            or self.force <= 0
        ):
            raise ValueError("force must be positive and finite")
        object.__setattr__(self, "force", float(self.force))
        if not isinstance(self.observation, runner.ObservationConfig):
            raise ValueError("observation must be an ObservationConfig")
        if self.start_interval + self.pulse_intervals >= self.observation.control_steps:
            raise ValueError("observation must include time after force removal")


class DisturbanceFailure(RuntimeError):
    def __init__(self, reason: str, stage: str):
        super().__init__(reason)
        self.reason, self.stage = reason, stage


class DisturbanceWorld(MinimalOrganismWorld):
    def __init__(
        self,
        genome: CPPNGenome,
        *,
        protocol: DisturbanceConfig,
        force_on: bool,
        stop_drive: bool,
        **kwargs,
    ):
        if not isinstance(protocol, DisturbanceConfig):
            raise ValueError("protocol must be a DisturbanceConfig")
        if not isinstance(force_on, bool) or not isinstance(stop_drive, bool):
            raise ValueError("disturbance switches must be boolean")
        self.protocol = protocol
        self.force_on = force_on
        self.stop_drive = stop_drive
        self.target = None
        super().__init__(genome, **kwargs)
        if self.drive_off:
            raise ValueError("disturbance trials must start with active drive")

    def step(self, *, deadline: float | None = None):
        if self.failed:
            super().step(deadline=deadline)
        start = self.protocol.start_interval
        end = start + self.protocol.pulse_intervals
        if self.time == start:
            self._validate_body()
            cells = {cell.id: cell for cell in self.cells}
            bonds = sorted(
                self.physics_solver.bonds,
                key=lambda bond: tuple(
                    sorted(
                        (cells[bond.first].birth_order, cells[bond.second].birth_order)
                    )
                ),
            )
            if not bonds:
                self.events.append(
                    {
                        "event": "disturbance_target",
                        "status": "not_applicable",
                        "control_interval": self.time,
                        "time": self.time * 0.1,
                    }
                )
                raise runner.ObservationNotApplicable(
                    "not_applicable: no physical bond"
                )
            pair = sorted(
                (bonds[0].first, bonds[0].second),
                key=lambda cell_id: cells[cell_id].birth_order,
            )
            relative = cells[pair[1]].position - cells[pair[0]].position
            length = float(np.linalg.norm(relative))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("target bond has no finite positive length")
            self.target = {"cell_ids": pair, "direction": (relative / length).tolist()}
            self.events.append(
                {
                    "event": "disturbance_target",
                    "status": "selected",
                    "control_interval": self.time,
                    "time": self.time * 0.1,
                    "cell_ids": list(pair),
                    "direction": list(self.target["direction"]),
                }
            )
            if self.stop_drive:
                self.drive_off = True
                self.events.append(
                    {
                        "event": "drive_switch",
                        "drive_off": True,
                        "control_interval": self.time,
                        "time": self.time * 0.1,
                    }
                )
        if self.time == end and self.force_on:
            self.events.append(
                {
                    "event": "force_removed",
                    "control_interval": self.time,
                    "time": self.time * 0.1,
                }
            )
        forces = None
        if self.force_on and start <= self.time < end:
            if self.target is None:
                raise ValueError("disturbance target was not selected")
            first, second = self.target["cell_ids"]
            vector = self.protocol.force * np.array(self.target["direction"])
            forces = {first: -vector, second: vector}
        super().step(deadline=deadline, external_forces=forces)

    def _step_physics(self):
        event = None
        if self._external_forces:
            event = {
                "event": "external_force",
                "status": "attempted",
                "control_interval": self.time,
                "physics_step": self.physics_steps,
                "time": self.physics_steps * self.physics_solver.config.dt,
                "end_time": (self.physics_steps + 1) * self.physics_solver.config.dt,
                "forces": {
                    cell_id: vector.tolist()
                    for cell_id, vector in self._external_forces.items()
                },
            }
            self.events.append(event)
        super()._step_physics()
        if event is not None:
            event["status"] = "applied"

    def snapshot(self):
        return {
            **super().snapshot(),
            "disturbance_target": (
                {name: list(value) for name, value in self.target.items()}
                if self.target is not None
                else None
            ),
            "last_interval_external_forces": {
                cell_id: vector.tolist()
                for cell_id, vector in self._external_forces.items()
            },
        }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_command_reference(
    evidence: dict, genotype: dict, protocol: DisturbanceConfig, *, source: str
) -> dict:
    frames = evidence["frames"]
    if len(frames) != protocol.observation.control_steps + 1:
        raise DisturbanceFailure("incomplete reference frames", "comparison")
    intervals = []
    for interval, (before, after) in enumerate(zip(frames, frames[1:])):
        ids = [cell["id"] for cell in before["cells"]]
        after_cells = {cell["id"]: cell for cell in after["cells"]}
        if (
            before["time"] != interval
            or after["time"] != interval + 1
            or len(set(ids)) != len(ids)
            or not set(ids).issubset(after_cells)
        ):
            raise DisturbanceFailure("invalid reference Cell sequence", "comparison")
        intervals.append(
            {
                "control_interval": interval,
                "cell_ids": ids,
                "commands": {
                    cell_id: after_cells[cell_id]["applied_contraction"]
                    for cell_id in ids
                },
            }
        )
    return {
        "schema_version": 1,
        "source": source,
        "source_candidate_id": "normal:normal",
        "protocol": asdict(protocol),
        "genotype": genotype,
        "intervals": intervals,
        "semantics": "interval-start Cells; commands held during physics before births",
    }


class CommandReplayWorld(DisturbanceWorld):
    def __init__(self, genome, *, reference_path: Path, **kwargs):
        reference = _read_json(reference_path)
        super().__init__(genome, **kwargs)
        if not isinstance(reference, dict):
            raise runner.ObservationNotApplicable("invalid command reference document")
        rows = reference.get("intervals")
        if (
            reference.get("schema_version") != 1
            or reference.get("protocol") != asdict(self.protocol)
            or reference.get("genotype") != genome.to_dict()
            or self.seed != 0
            or self.stop_drive
            or not isinstance(rows, list)
            or len(rows) != self.protocol.observation.control_steps
        ):
            raise runner.ObservationNotApplicable("invalid command reference contract")
        self._reference_commands = []
        for interval, row in enumerate(rows):
            if not isinstance(row, dict):
                raise runner.ObservationNotApplicable(
                    f"invalid command reference row at interval {interval}"
                )
            ids, commands = row.get("cell_ids"), row.get("commands")
            if (
                row.get("control_interval") != interval
                or isinstance(row.get("control_interval"), bool)
                or not isinstance(ids, list)
                or not all(isinstance(cell_id, str) and cell_id for cell_id in ids)
                or len(set(ids)) != len(ids)
                or not isinstance(commands, dict)
                or set(commands) != set(ids)
                or any(
                    not isinstance(value, Real)
                    or isinstance(value, bool)
                    or not np.isfinite(value)
                    or not -1 <= value <= 1
                    for value in commands.values()
                )
            ):
                raise runner.ObservationNotApplicable(
                    f"invalid command reference at interval {interval}"
                )
            self._reference_commands.append(dict(commands))
        self._reference_commands = tuple(self._reference_commands)

    def step(self, *, deadline: float | None = None):
        if (
            self.protocol.start_interval
            <= self.time
            < self.protocol.observation.control_steps
        ):
            expected = self._reference_commands[self.time]
            if set(expected) != {cell.id for cell in self.cells}:
                self.events.append(
                    {
                        "event": "command_replay",
                        "status": "not_applicable",
                        "control_interval": self.time,
                        "expected_cell_ids": list(expected),
                        "actual_cell_ids": [cell.id for cell in self.cells],
                    }
                )
                raise runner.ObservationNotApplicable(
                    f"reference Cell mismatch at interval {self.time}"
                )
        super().step(deadline=deadline)

    def _control_commands(self) -> dict[str, float]:
        if self.time < self.protocol.start_interval:
            return super()._control_commands()
        commands = dict(self._reference_commands[self.time])
        self.events.append(
            {
                "event": "command_replay",
                "status": "held",
                "control_interval": self.time,
                "time": self.time * 0.1,
                "commands": dict(commands),
            }
        )
        return commands


def _check_command_replay(evidence, reference, protocol):
    events = [e for e in evidence["events"] if e["event"] == "command_replay"]
    intervals = reference["intervals"][protocol.start_interval :]
    if [e["control_interval"] for e in events] != [
        row["control_interval"] for row in intervals
    ]:
        raise DisturbanceFailure("command replay interval mismatch", "comparison")
    for row, event in zip(intervals, events):
        before = evidence["frames"][row["control_interval"]]
        after = evidence["frames"][row["control_interval"] + 1]
        after_cells = {cell["id"]: cell for cell in after["cells"]}
        if (
            [cell["id"] for cell in before["cells"]] != row["cell_ids"]
            or event["status"] != "held"
            or event["commands"] != row["commands"]
            or any(
                after_cells[cell_id]["applied_contraction"] != value
                for cell_id, value in row["commands"].items()
            )
            or any(
                cell["applied_contraction"] != 0
                for cell in after["cells"]
                if cell["id"] not in row["commands"]
            )
        ):
            raise DisturbanceFailure(
                "command replay application mismatch", "comparison"
            )


def _without_replay_history(evidence):
    return {
        **evidence,
        "events": [e for e in evidence["events"] if e["event"] != "command_replay"],
    }


def _metadata(
    out: Path,
    protocol: DisturbanceConfig,
    *,
    candidate: runner.CandidateResult | None = None,
    condition: str | None = None,
    command_reference: Path | None = None,
):
    runner._provenance(out, protocol.observation, candidate=candidate)
    data = _read_json(out / "metadata.json")
    content = Path(__file__).read_text(encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    data["source_snapshot"].append(
        {
            "path": str(Path(__file__).resolve().relative_to(root)),
            "content": content,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }
    )
    data.update(
        mode="disturbance",
        purpose="finite external-load response; no scoring or selection",
        protocol=asdict(protocol),
        condition=condition,
        seeds=[0],
        runs=["normal", "replay"],
        conditions=(
            list(REPLAY_CONDITIONS if command_reference is not None else CONDITIONS)
            if condition is None
            else [condition]
        ),
        initialization={
            "method": "initial_genome(0); independent seed-cell redevelopment"
        },
    )
    if command_reference is not None:
        content = command_reference.read_bytes()
        data["command_reference"] = {
            "source": _read_json(command_reference)["source"],
            "path": str(command_reference),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    runner._write_json(out / "metadata.json", data)


def _check_intervention(evidence, condition, protocol):
    start, end = (
        protocol.start_interval,
        protocol.start_interval + protocol.pulse_intervals,
    )
    selection = [e for e in evidence["events"] if e["event"] == "disturbance_target"]
    if len(selection) != 1 or selection[0]["control_interval"] != start:
        raise DisturbanceFailure("invalid target selection history", "comparison")
    target = {name: selection[0][name] for name in ("cell_ids", "direction")}
    first, second = target["cell_ids"]
    vector = np.array(target["direction"]) * protocol.force
    expected_forces = {first: (-vector).tolist(), second: vector.tolist()}
    force_events = [e for e in evidence["events"] if e["event"] == "external_force"]
    expected_steps = (
        list(range(start * 10, end * 10)) if condition.startswith("force") else []
    )
    if [e["physics_step"] for e in force_events] != expected_steps:
        raise DisturbanceFailure(
            "incorrect external-force substep count or order", "comparison"
        )
    for event in force_events:
        if (
            event["status"] != "applied"
            or event["forces"] != expected_forces
            or event["time"] != event["physics_step"] * 0.01
            or event["end_time"] != (event["physics_step"] + 1) * 0.01
        ):
            raise DisturbanceFailure(
                "incorrect external-force application", "comparison"
            )
    for frame in evidence["frames"]:
        loaded = condition.startswith("force") and start < frame["time"] <= end
        if (
            frame["last_interval_external_forces"]
            != (expected_forces if loaded else {})
            or frame["drive_off"]
            != ("drive_off" in condition and frame["time"] > start)
            or (frame["time"] > start and frame["disturbance_target"] != target)
        ):
            raise DisturbanceFailure("inconsistent intervention snapshot", "comparison")
        if (
            "drive_off" in condition
            and frame["time"] > start
            and any(cell["applied_contraction"] != 0 for cell in frame["cells"])
        ):
            raise DisturbanceFailure(
                "drive-off applied a nonzero command", "comparison"
            )
    switches = [e for e in evidence["events"] if e["event"] == "drive_switch"]
    removals = [e for e in evidence["events"] if e["event"] == "force_removed"]
    if [e["control_interval"] for e in switches] != (
        [start] if "drive_off" in condition else []
    ) or [e["control_interval"] for e in removals] != (
        [end] if condition.startswith("force") else []
    ):
        raise DisturbanceFailure("incorrect intervention boundary events", "comparison")
    return len(force_events)


def _response_series(evidence, protocol):
    selected = next(
        e for e in evidence["normal"]["events"] if e["event"] == "disturbance_target"
    )
    pair = selected["cell_ids"]
    series = {}
    for condition, record in evidence.items():
        frames = record["frames"][protocol.start_interval :]
        values = {"relative": [], "state": [], "requested": [], "applied": []}
        for frame in frames:
            cells = {cell["id"]: cell for cell in frame["cells"]}
            first, second = (cells[cell_id] for cell_id in pair)
            values["relative"].append(np.array(second["position"]) - first["position"])
            values["state"].append([first["state"], second["state"]])
            values["requested"].append(
                [first["requested_contraction"], second["requested_contraction"]]
            )
            values["applied"].append(
                [first["applied_contraction"], second["applied_contraction"]]
            )
        series[condition] = {name: np.asarray(rows) for name, rows in values.items()}
        series[condition]["length"] = np.linalg.norm(
            series[condition]["relative"], axis=1
        )
    return series, pair


def _responses(out, evidence, protocol, *, command_replay=False):
    series, pair = _response_series(evidence, protocol)
    arrays = {
        "time": np.array(
            [
                frame["simulation_time"]
                for frame in evidence["normal"]["frames"][protocol.start_interval :]
            ]
        ),
    }
    control = "command_replay" if command_replay else "drive_off"
    for prefix, loaded, baseline in (
        ("active", "force", "normal"),
        (control, f"force_{control}", control),
    ):
        arrays[f"{prefix}_length_response"] = (
            series[loaded]["length"] - series[baseline]["length"]
        )
        for dimension, axis in enumerate(("x", "y")):
            arrays[f"{prefix}_relative_{axis}_response"] = (
                series[loaded]["relative"][:, dimension]
                - series[baseline]["relative"][:, dimension]
            )
        arrays[f"{prefix}_state_max_abs_difference"] = np.max(
            np.abs(series[loaded]["state"] - series[baseline]["state"]), axis=(1, 2)
        )
        arrays[f"{prefix}_requested_command_max_abs_difference"] = np.max(
            np.abs(series[loaded]["requested"] - series[baseline]["requested"]), axis=1
        )
        if command_replay:
            arrays[f"{prefix}_applied_command_max_abs_difference"] = np.max(
                np.abs(series[loaded]["applied"] - series[baseline]["applied"]), axis=1
            )
    if command_replay:
        for suffix in ("length_response", "relative_x_response", "relative_y_response"):
            arrays[f"active_minus_replay_{suffix}"] = (
                arrays[f"active_{suffix}"] - arrays[f"command_replay_{suffix}"]
            )
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise DisturbanceFailure("nonfinite response evidence", "comparison")
    write_metrics_csv_npz(
        out,
        arrays,
        header=tuple(arrays),
        csv_name="responses.csv",
        npz_name="responses.npz",
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6), layout="constrained")
    FigureCanvasAgg(figure)
    for axis, suffix, label in zip(
        figure.subplots(2, 1),
        ("length_response", "requested_command_max_abs_difference"),
        (
            "Bond-length response",
            "Requested-command difference",
        ),
    ):
        for prefix in ("active", control):
            axis.plot(arrays["time"], arrays[f"{prefix}_{suffix}"], label=prefix)
        axis.axvspan(
            protocol.start_interval * 0.1,
            (protocol.start_interval + protocol.pulse_intervals) * 0.1,
            alpha=0.15,
        )
        axis.set(xlabel="Simulation time", ylabel=label)
        axis.legend()
    figure.savefig(out / "response.png", dpi=140)
    summary = {
        "target_cell_ids": pair,
        "active_peak_absolute_length_response": float(
            np.max(np.abs(arrays["active_length_response"]))
        ),
        f"{control}_peak_absolute_length_response": float(
            np.max(np.abs(arrays[f"{control}_length_response"]))
        ),
        "active_final_length_response": float(arrays["active_length_response"][-1]),
        f"{control}_final_length_response": float(
            arrays[f"{control}_length_response"][-1]
        ),
        "active_peak_requested_command_difference": float(
            np.max(arrays["active_requested_command_max_abs_difference"])
        ),
        f"{control}_peak_requested_command_difference": float(
            np.max(arrays[f"{control}_requested_command_max_abs_difference"])
        ),
        "interpretation": "descriptive response, not a score or evidence of adaptation",
    }
    if command_replay:
        summary["peak_absolute_active_minus_replay_length_response"] = float(
            np.max(np.abs(arrays["active_minus_replay_length_response"]))
        )
        summary["final_active_minus_replay_length_response"] = float(
            arrays["active_minus_replay_length_response"][-1]
        )
    return summary


def run_disturbance(
    out_dir: str | Path,
    *,
    config: DisturbanceConfig | None = None,
    command_replay: bool = False,
) -> Path:
    protocol = DisturbanceConfig() if config is None else config
    if not isinstance(protocol, DisturbanceConfig):
        raise ValueError("config must be a DisturbanceConfig")
    if not isinstance(command_replay, bool):
        raise ValueError("command_replay must be boolean")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    runs = [
        {
            "condition": condition,
            "repeat": repeat,
            "path": str(Path(condition) / repeat),
            "status": "not_run",
        }
        for condition in (REPLAY_CONDITIONS if command_replay else CONDITIONS)
        for repeat in ("normal", "replay")
    ]
    status = {"status": "running", "runs": runs, "failure": None}
    comparison = {
        "replay_matches": {},
        "prefix_matches": {},
        "force_substeps": {},
        "response": None,
    }
    runner._write_json(out / "status.json", status)
    stage, active = "artifact", None
    evidence = {}
    reference = None
    reference_path = out / "command_reference.json"
    try:
        stage = "initialization"
        genotype = runner.initial_genome(0).to_dict()
        stage = "artifact"
        runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": (
                    "body_tensile_command_replay"
                    if command_replay
                    else "body_tensile_disturbance"
                ),
                "protocol": asdict(protocol),
                "genotype": genotype,
                "initialization_seed": 0,
                "rollout_seed": 0,
                "physics_dt": 0.01,
                "planned_rollouts": 8,
                "contract_conditions": protocol == DisturbanceConfig(),
            },
        )
        _metadata(out, protocol)
        for active in runs:
            condition = active["condition"]
            directory = out / active["path"]
            active["status"] = "running"
            stage = "artifact"
            runner._write_json(out / "status.json", status)
            stage = "execution"
            factory = partial(
                DisturbanceWorld,
                protocol=protocol,
                force_on=condition.startswith("force"),
                stop_drive="drive_off" in condition,
            )
            if "command_replay" in condition:
                factory = partial(
                    CommandReplayWorld,
                    protocol=protocol,
                    force_on=condition.startswith("force"),
                    stop_drive=False,
                    reference_path=reference_path,
                )
            record = runner._run_trial(
                genotype,
                0,
                False,
                0.01,
                directory,
                protocol.observation,
                candidate_id=f"{condition}:{active['repeat']}",
                world_factory=factory,
            )
            active["execution_status"] = record["status"]
            result = runner._candidate_result(record, directory)
            stage = "artifact"
            runner._write_json(
                directory / "intervention.json",
                {
                    "protocol": asdict(protocol),
                    "condition": condition,
                    "initial_drive_off": False,
                    "drive_off_after_start": "drive_off" in condition,
                    "force_on": condition.startswith("force"),
                    "command_replay_after_start": "command_replay" in condition,
                },
            )
            _metadata(
                directory,
                protocol,
                candidate=result,
                condition=condition,
                command_reference=reference_path if reference is not None else None,
            )
            runner._write_json(directory / "result.json", result.to_dict())
            if result.status != "completed":
                reason = result.reason
                if reason is None:
                    raise DisturbanceFailure(
                        "failed rollout has no reason", "execution"
                    )
                raise DisturbanceFailure(
                    reason,
                    "applicability" if reason == "not_applicable" else "execution",
                )
            try:
                current = runner.read_candidate_evidence(
                    result, genotype, protocol.observation
                )
            except runner.ObservationMismatch as exc:
                raise DisturbanceFailure(str(exc), "comparison") from exc
            stage = "comparison"
            count = _check_intervention(current, condition, protocol)
            if (
                command_replay
                and condition == "normal"
                and active["repeat"] == "normal"
            ):
                reference = make_command_reference(
                    current, genotype, protocol, source=str(Path("normal") / "normal")
                )
                stage = "artifact"
                runner._write_json(reference_path, reference)
                _metadata(out, protocol, command_reference=reference_path)
                stage = "comparison"
            if "command_replay" in condition:
                if reference is None:
                    raise DisturbanceFailure("missing command reference", "comparison")
                _check_command_replay(current, reference, protocol)
                if condition == "command_replay":
                    matches = _without_replay_history(current) == evidence["normal"]
                    comparison["reference_matches_without_force"] = matches
                    if not matches:
                        raise DisturbanceFailure(
                            "no-force reference replay mismatch", "comparison"
                        )
            baseline = evidence["normal"] if evidence else current
            matches = current["frames"][: protocol.start_interval + 1] == baseline[
                "frames"
            ][: protocol.start_interval + 1] and [
                e
                for e in current["events"]
                if e["control_interval"] < protocol.start_interval
            ] == [
                e
                for e in baseline["events"]
                if e["control_interval"] < protocol.start_interval
            ]
            if not matches:
                raise DisturbanceFailure(
                    "common pre-intervention prefix mismatch", "comparison"
                )
            comparison["prefix_matches"][condition] = matches
            if active["repeat"] == "normal":
                evidence[condition] = current
                comparison["force_substeps"][condition] = count
            else:
                matches = evidence[condition] == current
                comparison["replay_matches"][condition] = matches
                if not matches:
                    raise DisturbanceFailure(
                        f"{condition} replay mismatch", "comparison"
                    )
            active["status"] = "completed"
            stage = "artifact"
            runner._write_json(out / "comparison.json", comparison)
            runner._write_json(out / "status.json", status)
        comparison["response"] = _responses(
            out, evidence, protocol, command_replay=command_replay
        )
        runner._write_json(out / "comparison.json", comparison)
        status["status"] = "completed"
        runner._write_json(out / "status.json", status)
    except (
        DisturbanceFailure,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        failure_stage = exc.stage if isinstance(exc, DisturbanceFailure) else stage
        if isinstance(exc, (OSError, subprocess.SubprocessError)):
            failure_stage = "artifact"
        reason = (
            exc.reason if isinstance(exc, DisturbanceFailure) else type(exc).__name__
        )
        status["status"] = "not_applicable" if reason == "not_applicable" else "failed"
        status["failure"] = {
            "stage": failure_stage,
            "reason": reason,
            "message": str(exc),
        }
        if active is not None:
            active["status"] = status["status"]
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


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--command-replay", action="store_true")
    args = parser.parse_args(argv)
    run_disturbance(args.out, command_replay=args.command_replay)


if __name__ == "__main__":
    main()
