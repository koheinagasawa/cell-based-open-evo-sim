"""Compare paired tensile responses for fixed birth-rule and contraction-slot combinations."""

import argparse
import hashlib
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from subprocess import SubprocessError

import numpy as np

from experiments.body_observation import birth_profile, disturbance, runner, selection
from experiments.common.metrics import write_metrics_csv_npz
from simulation.cppn import CPPNGenome

CONDITIONS = {
    "baseline": (0, 7),
    "profile_only": (1, 7),
    "slot_only": (0, 0),
    "combined": (1, 0),
}

TRAIT_CHANGES = {
    "baseline": (),
    "profile_only": ("birth_profile",),
    "slot_only": ("contraction_slot",),
    "combined": ("birth_profile", "contraction_slot"),
}


GENOME_TRAIT_CHANGES = {
    "baseline": (),
    "genome_only": ("genome",),
    "traits_only": ("birth_profile", "contraction_slot"),
    "combined": ("genome", "birth_profile", "contraction_slot"),
}


def _pair(path, genotype, profile, slot, protocol, *, allow_ineligible=False):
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
        missing = result.reason == "not_applicable" and allow_ineligible
        if result.status != "completed" and not missing:
            raise ValueError(
                f"{out}: {('no_physical_bond' if result.reason == 'not_applicable' else result.reason)}"
            )
        record = runner.read_candidate_evidence(
            result,
            genotype,
            protocol.observation,
            allow_not_applicable=allow_ineligible,
        )
        mappings = json.loads((out / "config.json").read_bytes())["interpreter"][
            "profiles"
        ]
        if any(
            mappings[key]["slot_defs"]["contraction"]["index"] != expected
            for key, expected in (("0", 7), ("1", slot))
        ):
            raise ValueError(f"{out}: contraction mapping mismatch")
        if missing:
            selection._check_no_bond(record, out, protocol)
            evidence[name] = record
            continue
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
    if any(
        record["result"]["reason"] == "not_applicable" for record in evidence.values()
    ):
        if normal != force:
            raise ValueError(f"{path}: paired applicability or evidence mismatch")
        return (
            {
                "peak_response": None,
                "reason": "no_physical_bond",
                "evidence_sha256": selection._digest(evidence),
            },
            None,
            None,
        )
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


def _run_selection(out, genotype, protocol, report, changes=TRAIT_CHANGES, seed=None):
    for condition, allowed in changes.items():
        if seed is not None:
            condition = f"{condition}/{seed}"
        repeats = report["rounds"][condition] = {}
        for repeat in ("initial", "replay"):
            parent_genotype = genotype
            rounds = repeats[repeat] = []
            source_id = f"{condition}:founder"
            profile, slot = 1, 0
            for number in (1, 2):
                record = {"round": number, "candidates": []}
                rounds.append(record)
                for role, p, s in (
                    ("parent", profile, slot),
                    (
                        "child_1",
                        1 - profile if "birth_profile" in allowed else profile,
                        slot,
                    ),
                    (
                        "child_2",
                        profile,
                        7 - slot if "contraction_slot" in allowed else slot,
                    ),
                ):
                    path = out / condition / repeat / f"round_{number}" / role
                    row = {
                        "candidate_id": f"{condition}:r{number}:{role}",
                        "role": role,
                        "source_id": source_id,
                        "birth_profile": p,
                        "contraction_slot": s,
                        "status": "running",
                    }
                    record["candidates"].append(row)
                    report["active_candidate"] = row
                    runner._write_json(out / "comparison.json", report)
                    if seed is None:
                        summary, _, _ = _pair(path, genotype, p, s, protocol)
                    else:
                        candidate = parent_genotype
                        words, mutations = None, ()
                        if role != "parent" and "genome" in allowed:
                            words = [seed, number, 1 if role == "child_1" else 2]
                            rng = np.random.Generator(
                                np.random.PCG64(np.random.SeedSequence(words))
                            )
                            child, mutations = CPPNGenome.from_dict(
                                parent_genotype
                            ).mutate(selection.MUTATION, rng)
                            candidate = child.to_dict()
                        row.update(
                            genotype=candidate,
                            mutation_seed_words=words,
                            mutations=[asdict(m) for m in mutations],
                        )
                        summary, _, _ = _pair(
                            path, candidate, p, s, protocol, allow_ineligible=True
                        )
                    row.update(
                        status=(
                            "ineligible"
                            if summary.get("reason") == "no_physical_bond"
                            else "eligible"
                        ),
                        score=summary["peak_response"],
                        evaluation=summary,
                    )
                    if seed is not None:
                        row["reason"] = summary.get("reason")
                    del report["active_candidate"]
                rows = record["candidates"]
                winner = selection.choose_candidate(rows, "selected", None)
                tied = [
                    r["candidate_id"] for r in rows if r["score"] == winner["score"]
                ]
                reason = (
                    "unique_minimum"
                    if len(tied) == 1
                    else (
                        "parent_tie" if winner["role"] == "parent" else "child_slot_tie"
                    )
                )
                source_id = winner["candidate_id"]
                if seed is not None:
                    parent_genotype = winner["genotype"]
                profile, slot = winner["birth_profile"], winner["contraction_slot"]
                record.update(
                    selected_id=source_id, minimum_ids=tied, selection_reason=reason
                )
                runner._write_json(out / "comparison.json", report)
                if repeat == "replay" and record != repeats["initial"][number - 1]:
                    raise ValueError(
                        f"{condition} round {number}: independent replay mismatch"
                    )


def run(out: Path, *, protocol=None, select_traits=False, select_genome_traits=False):
    if select_genome_traits and select_traits:
        raise ValueError("choose only one selection mode")
    selecting = select_traits or select_genome_traits
    changes = GENOME_TRAIT_CHANGES if select_genome_traits else TRAIT_CHANGES
    protocol = disturbance.DisturbanceConfig() if protocol is None else protocol
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        **({"rounds": {}} if selecting else {"pairs": {}, "contrasts": {}}),
    }
    save = runner._write_json
    save(out / "comparison.json", report)
    try:
        genotype = runner.initial_genome(0).to_dict()
        save(
            out / "config.json",
            {
                **(
                    {
                        "allowed_changes": changes,
                        "founder": {"birth_profile": 1, "contraction_slot": 0},
                        "rounds": 2,
                        "planned_rollouts": 288 if select_genome_traits else 96,
                    }
                    if selecting
                    else {"conditions_birth_profile_and_slot": CONDITIONS}
                ),
                "protocol": asdict(protocol),
                "genotype": genotype,
                "initial_genome_seed": 0,
                "rollout_seed": 0,
                "repeats": ["initial", "replay"],
                **(
                    {
                        "mutation_seeds": [0, 1, 2],
                        "mutation": asdict(selection.MUTATION),
                        "mutation_rng": "PCG64(SeedSequence([mutation_seed, round, child_slot]))",
                    }
                    if select_genome_traits
                    else {}
                ),
            },
        )
        disturbance._metadata(out, protocol)
        meta = json.loads((out / "metadata.json").read_bytes())
        sources = [__file__, birth_profile.__file__]
        if selecting:
            sources.append(selection.__file__)
        for filename in sources:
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
            mode=(
                "genome_trait_selection"
                if select_genome_traits
                else "profile_tensile_selection" if select_traits else "profile_tensile"
            ),
            conditions=list(changes if selecting else CONDITIONS),
            runs=["initial", "replay"],
        )
        if select_traits:
            meta["purpose"] = (
                "external parent selection on paired tensile response; fixed CPPN"
            )
        elif select_genome_traits:
            meta["purpose"] = (
                "external parent selection with fixed-graph Genome and discrete trait variation"
            )
        save(out / "metadata.json", meta)
        if selecting:
            for seed in ((0, 1, 2) if select_genome_traits else (None,)):
                _run_selection(out, genotype, protocol, report, changes, seed)
            report["status"] = "completed"
            return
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
        selection.SelectionFailure,
    ) as exc:
        report.update(status="failed", reason=str(exc))
        if "active_candidate" in report:
            report["active_candidate"].update(status="failed", reason=str(exc))
        raise
    finally:
        save(out / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--select-traits",
        action="store_true",
        help="run the two-round external selection comparison",
    )
    modes.add_argument(
        "--select-genome-traits",
        action="store_true",
        help="compare Genome and discrete trait variation across three mutation seeds",
    )
    args = parser.parse_args()
    run(
        args.out,
        select_traits=args.select_traits,
        select_genome_traits=args.select_genome_traits,
    )
