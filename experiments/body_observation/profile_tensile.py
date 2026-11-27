"""Compare paired tensile responses for fixed birth-rule and contraction-slot combinations."""

import argparse
import hashlib
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from subprocess import SubprocessError

import numpy as np

from experiments.body_observation import birth_profile, disturbance, runner
from experiments.common.metrics import write_metrics_csv_npz

CONDITIONS = {
    "baseline": (0, 7),
    "profile_only": (1, 7),
    "slot_only": (0, 0),
    "combined": (1, 0),
}


def _pair(path, genotype, profile, slot, protocol):
    evidence, commands, direct = {}, {}, {}
    for name in ("normal", "force"):
        out = path / name
        status = runner._run_trial(
            genotype,
            0,
            False,
            0.01,
            out,
            protocol.observation,
            world_factory=partial(
                disturbance.DisturbanceWorld,
                protocol=protocol,
                force_on=name == "force",
                stop_drive=False,
                birth_profile=profile,
                profile_one_contraction_slot=slot,
            ),
        )
        result = runner._candidate_result(status, out)
        runner._write_json(out / "result.json", result.to_dict())
        disturbance._metadata(out, protocol, candidate=result, condition=name)
        if result.status != "completed":
            raise ValueError(
                f"{out}: {('no_physical_bond' if result.reason == 'not_applicable' else result.reason)}"
            )
        record = runner.read_candidate_evidence(result, genotype, protocol.observation)
        mappings = json.loads((out / "config.json").read_bytes())["interpreter"][
            "profiles"
        ]
        if any(
            mappings[key]["slot_defs"]["contraction"]["index"] != expected
            for key, expected in (("0", 7), ("1", slot))
        ):
            raise ValueError(f"{out}: contraction mapping mismatch")
        disturbance._check_intervention(record, name, protocol)
        frames = record["frames"]
        birth_profile.verify_profiles(frames, record["events"], profile)
        rows = birth_profile.verify_commands(frames, slot)
        direct[name] = {
            "profile_one_updates": len(rows),
            "different_on_same_vector": sum(
                r["slot_0_command"] != r["slot_7_command"] for r in rows
            ),
        }
        commands[name] = {
            (f["time"], c["id"]): c["requested_contraction"]
            for f in frames
            for c in f["cells"]
            if c["raw_output"] is not None
        }
        evidence[name] = record
    start = protocol.start_interval
    normal, force = evidence.values()
    if normal["frames"][: start + 1] != force["frames"][: start + 1] or [
        e
        for e in normal["events"]
        if e["control_interval"] < start or e["event"] == "disturbance_target"
    ] != [
        e
        for e in force["events"]
        if e["control_interval"] < start or e["event"] == "disturbance_target"
    ]:
        raise ValueError(f"{path}: paired prefix or target mismatch")
    series, pair = disturbance._response_series(evidence, protocol)
    response = series["force"]["length"] - series["normal"]["length"]
    times = np.array([f["simulation_time"] for f in normal["frames"][start:]])
    if (
        not np.isfinite(response).all()
        or len(response) != protocol.observation.control_steps - start + 1
    ):
        raise ValueError(f"{path}: invalid length response")
    write_metrics_csv_npz(
        path,
        {"time": times, "length_response": response},
        header=("time", "length_response"),
        csv_name="responses.csv",
        npz_name="responses.npz",
    )
    csv = np.genfromtxt(path / "responses.csv", names=True, delimiter=",")
    with np.load(path / "responses.npz", allow_pickle=False) as saved:
        for key, expected in (("time", times), ("length_response", response)):
            if not np.array_equal(saved[key], expected) or not np.array_equal(
                csv[key], expected
            ):
                raise ValueError(f"{path}: saved {key} mismatch")
    digest = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return (
        {
            "peak_response": float(np.max(np.abs(response))),
            "target_cell_ids": pair,
            "direct_commands": direct,
            "evidence_sha256": digest,
        },
        response,
        commands,
    )


def run(out: Path, *, protocol=None):
    protocol = disturbance.DisturbanceConfig() if protocol is None else protocol
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "pairs": {}, "contrasts": {}}
    save = runner._write_json
    save(out / "comparison.json", report)
    try:
        genotype = runner.initial_genome(0).to_dict()
        save(
            out / "config.json",
            {
                "conditions_birth_profile_and_slot": CONDITIONS,
                "protocol": asdict(protocol),
                "genotype": genotype,
                "initial_genome_seed": 0,
                "rollout_seed": 0,
                "repeats": ["initial", "replay"],
            },
        )
        disturbance._metadata(out, protocol)
        meta = json.loads((out / "metadata.json").read_bytes())
        for filename in (__file__, birth_profile.__file__):
            source = Path(filename).resolve()
            content = source.read_text(encoding="utf-8")
            meta["source_snapshot"].append(
                {
                    "path": str(
                        source.relative_to(Path(__file__).resolve().parents[2])
                    ),
                    "content": content,
                    "sha256": hashlib.sha256(content.encode()).hexdigest(),
                }
            )
        meta.update(
            mode="profile_tensile",
            conditions=list(CONDITIONS),
            runs=["initial", "replay"],
        )
        save(out / "metadata.json", meta)
        initial = {}
        for condition, (profile, slot) in CONDITIONS.items():
            for repeat in ("initial", "replay"):
                path = out / condition / repeat
                summary, response, commands = _pair(
                    path, genotype, profile, slot, protocol
                )
                if repeat == "initial":
                    initial[condition] = (summary, response, commands)
                elif summary != initial[condition][0] or not np.array_equal(
                    response, initial[condition][1]
                ):
                    raise ValueError(f"{path}: independent replay mismatch")
                report["pairs"][f"{condition}/{repeat}"] = summary
                save(out / "comparison.json", report)
        for condition in ("profile_only", "slot_only", "combined"):
            for reference in (
                ("baseline", "profile_only", "slot_only")
                if condition == "combined"
                else ("baseline",)
            ):
                current, a, first = initial[condition]
                ref, b, second = initial[reference]
                contrast = {}
                for name in first:
                    x, y = first[name], second[name]
                    common = x.keys() & y.keys()
                    contrast[name] = {
                        "unmatched_updates": len(x.keys() ^ y.keys()),
                        "max_common_difference": max(abs(x[k] - y[k]) for k in common),
                    }
                report["contrasts"][f"{condition}-{reference}"] = {
                    "peak_response_difference": current["peak_response"]
                    - ref["peak_response"],
                    "max_response_series_difference": float(np.max(np.abs(a - b))),
                    "commands": contrast,
                }
        report["status"] = "completed"
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        SubprocessError,
        disturbance.DisturbanceFailure,
    ) as exc:
        report.update(status="failed", reason=str(exc))
        raise
    finally:
        save(out / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
