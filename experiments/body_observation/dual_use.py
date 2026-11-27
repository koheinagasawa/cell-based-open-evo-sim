"""Trace direct and downstream effects of two read-side interventions (P4-07)."""

import argparse
import hashlib
import json
from pathlib import Path
from subprocess import SubprocessError

import numpy as np

from experiments.body_observation import birth_profile, runner
from simulation.minimal_organism import MinimalOrganismWorld


class _ObservedWorld(MinimalOrganismWorld):
    def snapshot(self):
        frame = super().snapshot()
        buds = {c.id: c.output_slots.get("bud") for c in self.cells}
        for cell in frame["cells"]:
            bud = buds[cell["id"]]
            cell["requested_bud"] = None if bud is None else bud.tolist()
        return frame


def contrast(baseline, intervention):
    metrics = {
        key: {"first_difference": None, "max_absolute_difference": None}
        for key in ("later_raw", "later_requested", "later_applied", "bond_length")
    }

    def observe(key, t, a, b):
        delta = float(np.max(np.abs(np.subtract(a, b))))
        m = metrics[key]
        if delta and m["first_difference"] is None:
            m["first_difference"] = t
        m["max_absolute_difference"] = max(m["max_absolute_difference"] or 0, delta)

    first = None
    direct, structure = [], []
    for a, b in zip(baseline, intervention, strict=True):
        t = a["time"]
        if t != b["time"]:
            raise ValueError("unaligned frames")
        left, right = ({c["id"]: c for c in f["cells"]} for f in (a, b))
        bonds_a, bonds_b = (
            {tuple(sorted(edge)) for edge in f["bonds"]} for f in (a, b)
        )
        if left.keys() != right.keys() or bonds_a != bonds_b:
            structure.append(
                {
                    "frame": t,
                    "unmatched_cells": sorted(left.keys() ^ right.keys()),
                    "unmatched_bonds": sorted(bonds_a ^ bonds_b),
                }
            )
        for cid in sorted(left.keys() & right.keys()):
            x, y = left[cid], right[cid]
            if x["raw_output"] is None or y["raw_output"] is None:
                continue
            if first is None and x["profile"] == y["profile"] == 1:
                first = t
            if t == first and x["profile"] == y["profile"] == 1:
                if x["raw_output"] != y["raw_output"]:
                    raise ValueError(
                        "first Profile 1 update has a different Raw Vector"
                    )
                direct.append(
                    {
                        "frame": t,
                        "cell_id": cid,
                        "raw": x["raw_output"],
                        "state0_difference": y["state"][0] - x["state"][0],
                        "requested_difference": y["requested_contraction"]
                        - x["requested_contraction"],
                    }
                )
            elif first is not None and t > first:
                for key, field in (
                    ("later_raw", "raw_output"),
                    ("later_requested", "requested_contraction"),
                    ("later_applied", "applied_contraction"),
                ):
                    observe(key, t, x[field], y[field])
        if first is not None:
            for i, j in sorted(bonds_a & bonds_b):
                lengths = [
                    np.linalg.norm(np.subtract(c[i]["position"], c[j]["position"]))
                    for c in (left, right)
                ]
                observe("bond_length", t, *lengths)
    return {"direct": direct, "structure_differences": structure, **metrics}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = runner.ObservationConfig(control_steps=6)
    save = runner._write_json
    report = {"status": "running", "contrasts": {}}
    save(out / "comparison.json", report)
    try:
        runner._provenance(out, cfg)
        meta = json.loads((out / "metadata.json").read_bytes())
        for filename in (__file__, birth_profile.__file__):
            path = Path(filename).resolve()
            text = path.read_text(encoding="utf-8")
            meta["source_snapshot"].append(
                {
                    "path": str(path.relative_to(Path(__file__).resolve().parents[2])),
                    "content": text,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        conditions = ("intact", "restore_contraction", "block_state")
        meta.update(
            mode="dual_use",
            purpose="read-side interventions, not evolution",
            seeds=[0],
            conditions=conditions,
            runs=["initial", "replay"],
            roles=["parent", "copy"],
        )
        save(out / "metadata.json", meta)
        initial = {}
        for repeat in meta["runs"]:
            parent = None
            for role in meta["roles"]:
                genome = (
                    runner.initial_genome(0)
                    if role == "parent"
                    else parent.genome.copy()
                )
                rule = 1 if role == "parent" else parent.birth_profile
                inherited = (
                    0
                    if role == "parent"
                    else parent.interpreter.profiles[1].slot_defs["contraction"]
                )
                for condition in conditions:
                    directory = out / repeat / role / condition
                    slot = 7 if condition == "restore_contraction" else inherited
                    blocked = condition == "block_state"

                    def factory(g, **kwargs):
                        nonlocal parent
                        world = _ObservedWorld(
                            g,
                            birth_profile=rule,
                            profile_one_contraction_slot=slot,
                            block_profile_one_state0=blocked,
                            **kwargs,
                        )
                        if role == "parent" and condition == "intact":
                            parent = world.agent
                        return world

                    status = runner._run_trial(
                        genome.to_dict(),
                        0,
                        False,
                        0.01,
                        directory,
                        cfg,
                        candidate_id=role,
                        world_factory=factory,
                    )
                    if (
                        status["status"] != "completed"
                        or status["completed_control_intervals"] != 6
                    ):
                        raise ValueError(f"{directory}: {status['reason']}")
                    lineage = {
                        "role": role,
                        "source": None if role == "parent" else "parent/intact",
                        "birth_profile": rule,
                        "inherited_slot": inherited,
                        "effective_slot": slot,
                        "block_state": blocked,
                    }
                    save(directory / "lineage.json", lineage)
                    frames = runner._read_records(directory / "frames.jsonl")
                    events = runner._read_records(directory / "events.jsonl")
                    if len(frames) != 7:
                        raise ValueError("incomplete observation")
                    birth_profile.verify_profiles(frames, events, 1)
                    birth_profile.verify_commands(frames, slot)
                    for frame in frames:
                        for c in frame["cells"]:
                            raw = c["raw_output"]
                            if raw is not None:
                                state = raw[:4]
                                if blocked and c["profile"] == 1:
                                    state[0] = 0
                                if (
                                    c["state"] != state
                                    or c["requested_bud"] != raw[4:7]
                                ):
                                    raise ValueError(
                                        f"{directory}: State or budding assignment mismatch"
                                    )
                    if condition == "intact":
                        baseline = frames
                    result = contrast(baseline, frames)
                    key = f"{role}/{condition}"
                    evidence = genome.to_dict(), lineage, frames, events, result
                    if repeat == "initial":
                        initial[key] = evidence
                    elif evidence != initial[key]:
                        raise ValueError(f"{key}: replay mismatch")
                    if role == "copy" and (evidence[0], *evidence[2:]) != (
                        initial["parent/" + condition][0],
                        *initial["parent/" + condition][2:],
                    ):
                        raise ValueError(f"{key}: copy redevelopment mismatch")
                    report["contrasts"][f"{repeat}/{key}"] = result
                    save(out / "comparison.json", report)
        report["status"] = (
            "completed"
            if all(
                r["direct"] and r["later_raw"]["max_absolute_difference"] is not None
                for r in report["contrasts"].values()
            )
            else "inconclusive"
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ArithmeticError,
        SubprocessError,
    ) as exc:
        report.update(status="failed", reason=str(exc))
        raise
    finally:
        save(out / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
