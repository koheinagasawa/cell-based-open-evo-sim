"""Compare one inherited budding Profile rule across independently redeveloped Agents."""

import argparse
import hashlib
import json
from pathlib import Path
from subprocess import SubprocessError

import numpy as np

from experiments.body_observation import runner
from simulation.minimal_organism import MinimalOrganismWorld


def verify_profiles(frames, events, rule):
    if not frames or len(frames[0]["cells"]) != 1:
        raise ValueError("expected one initial seed Cell")
    seed = frames[0]["cells"][0]["id"]
    births = {}
    for event in events:
        if event["event"] == "birth" and event["status"] == "born":
            cid = event["child_id"]
            if cid == seed or cid in births or event["child_profile"] != rule:
                raise ValueError("duplicate birth or wrong birth profile")
            births[cid] = event["control_interval"] + 1
            if not 0 < births[cid] < len(frames) or event["parent_id"] not in {
                c["id"] for c in frames[births[cid] - 1]["cells"]
            }:
                raise ValueError("birth interval or parent not found")
    updated = set()
    for i, frame in enumerate(frames):
        expected = {seed} | {cid for cid, start in births.items() if start <= i}
        cells = frame["cells"]
        if (
            frame["time"] != i
            or len(cells) != len(expected)
            or {c["id"] for c in cells} != expected
        ):
            raise ValueError("frame membership disagrees with birth events")
        for cell in cells:
            cid = cell["id"]
            if cell["profile"] != (0 if cid == seed else rule):
                raise ValueError("cell profile differs from birth rule")
            if (
                cid in births
                and i > births[cid]
                and cell["age"] > 0
                and cell["raw_output"] is not None
            ):
                updated.add(cid)
    return {
        "status": (
            "confirmed" if updated else "no_post_birth_update" if births else "no_birth"
        ),
        "birth_frames": births,
        "updated_children": sorted(updated),
    }


def verify_commands(frames, slot):
    rows = []
    for frame in frames:
        for cell in frame["cells"]:
            raw = cell["raw_output"]
            if cell["age"] == 0 and raw is None:
                continue
            if np.shape(raw) != (8,) or not np.isfinite(raw).all():
                raise ValueError("missing or invalid Raw Vector for control update")
            old, new = (float(np.clip(raw[i], -1, 1)) for i in (7, 0))
            actual = cell["requested_contraction"]
            if actual != (new if cell["profile"] == 1 and slot == 0 else old):
                raise ValueError("requested command differs from inherited assignment")
            if cell["profile"] == 1:
                rows.append(
                    {
                        "frame": frame["time"],
                        "cell_id": cell["id"],
                        "slot_7_command": old,
                        "slot_0_command": new,
                        "requested": actual,
                    }
                )
    return rows


def run(out: Path, *, contraction_slot: bool = False):
    out.mkdir(parents=True, exist_ok=False)
    config = runner.ObservationConfig(control_steps=6)
    report = {"status": "running", "trials": {}}
    save = runner._write_json
    save(out / "comparison.json", report)
    try:
        runner._provenance(out, config)
        meta = json.loads((out / "metadata.json").read_bytes())
        source = Path(__file__).read_text(encoding="utf-8")
        meta["source_snapshot"].append(
            {
                "path": str(
                    Path(__file__)
                    .resolve()
                    .relative_to(Path(__file__).resolve().parents[2])
                ),
                "content": source,
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
            }
        )
        meta.update(
            mode="contraction_slot" if contraction_slot else "birth_profile",
            purpose=(
                "contraction slot inheritance, not selection"
                if contraction_slot
                else "birth rule inheritance, not selection"
            ),
            seeds=[0],
            runs=["initial", "replay"],
            conditions=["parent", "copy", "changed"],
        )
        save(out / "metadata.json", meta)
        first = {}
        for repeat in meta["runs"]:
            agents = {}
            for role in meta["conditions"]:
                path = out / repeat / role
                parent = agents.get("parent") if role != "parent" else None
                before = None if parent is None else parent.birth_profile
                rule = (
                    1 if parent is None else (before if role == "copy" else 1 - before)
                )
                slot = 7
                if contraction_slot:
                    rule = 1
                    before = (
                        None
                        if parent is None
                        else parent.interpreter.profiles[1].slot_defs["contraction"]
                    )
                    slot = 7 if parent is None else before if role == "copy" else 0
                genotype = (
                    runner.initial_genome(0) if parent is None else parent.genome.copy()
                )

                def create(genome, **kwargs):
                    world = MinimalOrganismWorld(
                        genome,
                        birth_profile=rule,
                        profile_one_contraction_slot=slot,
                        **kwargs,
                    )
                    agents[role] = world.agent
                    return world

                status = runner._run_trial(
                    genotype.to_dict(),
                    0,
                    False,
                    0.01,
                    path,
                    config,
                    candidate_id=role,
                    world_factory=create,
                )
                if (
                    status["status"] != "completed"
                    or status["completed_control_intervals"] != 6
                ):
                    raise ValueError(f"{path}: incomplete rollout: {status['reason']}")
                lineage = {
                    "candidate": role,
                    "parent_candidate": None if parent is None else "parent",
                    "before": before,
                    "after": agents[role].birth_profile,
                }
                if contraction_slot:
                    lineage.update(
                        parameter="profile_one_contraction_slot",
                        birth_profile=agents[role].birth_profile,
                        after=agents[role]
                        .interpreter.profiles[1]
                        .slot_defs["contraction"],
                    )
                save(path / "lineage.json", lineage)
                frames = runner._read_records(path / "frames.jsonl")
                events = runner._read_records(path / "events.jsonl")
                expected = 0 if role == "changed" else (7 if contraction_slot else 1)
                if len(frames) != 7 or lineage["after"] != expected:
                    raise ValueError(f"{path}: unexpected rule or frame count")
                result = verify_profiles(frames, events, rule)
                if contraction_slot:
                    comparison = verify_commands(frames, slot)
                    result["command_comparison"] = comparison
                    result["different_commands"] = sum(
                        r["slot_7_command"] != r["slot_0_command"] for r in comparison
                    )
                evidence = (genotype.to_dict(), lineage, frames, events, result)
                if repeat == "initial":
                    first[role] = evidence
                elif first[role] != evidence:
                    raise ValueError(f"{path}: independent replay differs")
                report["trials"][f"{repeat}/{role}"] = result
                save(out / "comparison.json", report)
        report["status"] = (
            "confirmed"
            if all(r["status"] == "confirmed" for r in report["trials"].values())
            else "inconclusive"
        )
    except (
        ValueError,
        KeyError,
        OSError,
        ArithmeticError,
        TypeError,
        SubprocessError,
    ) as exc:
        report.update(status="failed", reason=str(exc))
        raise
    finally:
        save(out / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--contraction-slot",
        action="store_true",
        help="compare Profile 1 contraction assignments instead of birth rules",
    )
    args = parser.parse_args()
    run(args.out, contraction_slot=args.contraction_slot)
