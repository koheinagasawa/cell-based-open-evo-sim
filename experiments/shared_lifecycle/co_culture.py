"""Compare two fixed founder lineages in one periodically flipping resource grid."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir, write_metrics_csv_npz
from experiments.shared_lifecycle import ecology, fluctuating_ecology
from experiments.shared_lifecycle.multicellular_ecology import (
    minimal_multicellular_reproducer_genome,
)
from simulation.shared_lifecycle import (
    DeathConfig,
    SeparationConfig,
    SharedLifecycleWorld,
    _genome_hash,
)

POSITIONS = {"L": (-1.0, -1.0), "R": (1.0, 1.0)}
PAIRS = ("UU", "UM", "MU", "MM")
ORDERS = ("LR", "RL")


def _config(control_steps: int) -> fluctuating_ecology.FluctuatingEcologyConfig:
    return fluctuating_ecology.FluctuatingEcologyConfig(
        control_steps=control_steps,
        timeout_seconds=120.0,
        seed=0,
        max_cells=64,
        resource_width=9,
        resource_height=9,
        cell_size=1.0,
        capacity=2.0,
        initial_fill=1.0,
        rich_regen=0.9,
        poor_regen=0.0,
        switch_interval=20,
        initial_energy=6.0,
        energy_max=6.0,
        max_intake_per_cell=1.5,
        bond_energy_transfer_rate=0.2,
        germline_maintenance_cost=0.4,
        death_config=DeathConfig(kill_at_zero_energy=True, max_age=None),
        separation_config=SeparationConfig(distance=1.5, speed=0.8),
    )


def _check_lineages(
    initial: dict, lineage: list[dict], founders: list[dict]
) -> dict[str, int]:
    """Derive ancestry from parent links, independently of the observed founder IDs."""
    if len(initial["cells"]) != 2 or len(initial["agent_lineage"]) != 2:
        raise ValueError("expected two initial seeds and two founders")
    for i, expected in enumerate(founders):
        cell = initial["cells"][i]
        agent = initial["agent_lineage"][i]
        if (
            cell["id"] != f"cell-{i:06d}"
            or cell["agent_id"] != agent["id"]
            or agent["id"] != expected["id"]
            or cell["position"] != list(expected["position"])
            or agent["genome_hash"] != expected["genome_hash"]
        ):
            raise ValueError(f"incorrect initial founder at registration index {i}")

    root_index = {f["id"]: i for i, f in enumerate(founders)}
    ancestry = {}
    generations = {}
    for entry in lineage:
        aid, parent = entry["id"], entry["parent_agent_id"]
        if aid in ancestry or (parent is None) != (aid in root_index):
            raise ValueError(f"invalid founder or duplicate agent: {aid}")
        i = root_index[aid] if parent is None else ancestry[parent]
        generation = 0 if parent is None else generations[parent] + 1
        if (
            entry["founder_agent_id"] != founders[i]["id"]
            or entry["generation"] != generation
            or entry["genome_hash"] != founders[i]["genome_hash"]
            or entry["mutation_count"]
            or entry["mutations"]
        ):
            raise ValueError(f"incorrect ancestry or unexpected mutation: {aid}")
        ancestry[aid] = i
        generations[aid] = generation
    if not root_index.keys() <= ancestry.keys():
        raise ValueError("missing founder in lineage")
    return ancestry


def _lineage_metrics(
    evidence: dict, series: dict[str, list[float]], founders: list[dict], order: str
) -> dict:
    ancestry = _check_lineages(
        evidence["initial_snapshot"], evidence["lineage"], founders
    )
    steps = len(series["control_interval"])
    if series["control_interval"] != list(range(steps)):
        raise ValueError("non-contiguous control intervals")
    if series["shared_scarce_tiles"] != [
        row["shared_scarce_tiles"] for row in evidence["balance_history"]
    ]:
        raise ValueError("scarce tile counts disagree with interval balances")
    event_columns = {
        "agent_birth": "agent_births",
        "agent_death": "agent_deaths",
        "bud": "buds",
        "cell_death": "cell_deaths",
    }
    for i in range(2):
        for col in event_columns.values():
            series[f"founder_{i}_{col}"] = [0] * steps
    for event in evidence["events"]:
        kind = event["event"]
        if kind in ("bud", "agent_birth") and event["status"] != "born":
            continue
        if kind == "agent_birth":
            i = ancestry[event["parent_agent_id"]]
            if ancestry[event["child_agent_id"]] != i:
                raise ValueError("birth crosses founder lineages")
        else:
            i = ancestry[event["agent_id"]]
        series[f"founder_{i}_{event_columns[kind]}"][event["control_interval"]] += 1

    for col, total in (("agents", "active_agents"), ("cells", "cells")):
        if not np.array_equal(
            np.add(series[f"founder_0_{col}"], series[f"founder_1_{col}"]),
            series[total],
        ):
            raise ValueError(f"founder counts disagree with {total}")

    final = evidence["final_snapshot"]
    results = {}
    for i, founder in enumerate(founders):
        prefix = f"founder_{i}_"
        agents, cells = series[prefix + "agents"], series[prefix + "cells"]
        births, deaths = (
            series[prefix + "agent_births"],
            series[prefix + "agent_deaths"],
        )
        buds, lost = series[prefix + "buds"], series[prefix + "cell_deaths"]
        if not np.array_equal(agents, 1 + np.cumsum(np.subtract(births, deaths))):
            raise ValueError(f"agent events disagree with {prefix}agents")
        if not np.array_equal(cells, 1 + np.cumsum(np.add(births, buds) - lost)):
            raise ValueError(f"cell events disagree with {prefix}cells")
        if founder["kind"] == "U" and (any(buds) or agents != cells):
            raise ValueError("unicellular lineage grew a multicellular body")
        final_agents = sum(ancestry[a["id"]] == i for a in final["agents"])
        final_cells = sum(ancestry[c["agent_id"]] == i for c in final["cells"])
        if agents[-1] != final_agents or cells[-1] != final_cells:
            raise ValueError("final snapshot disagrees with founder counts")
        results[founder["side"]] = {
            "id": founder["id"],
            "kind": founder["kind"],
            "control": f"{founder['kind'] * 2}_{order}",
            "agent_births": sum(births),
            "agent_deaths": sum(deaths),
            "buds": sum(buds),
            "cell_deaths": sum(lost),
            "extinction_interval": agents.index(0) if 0 in agents else None,
            "final_agents": agents[-1],
            "final_cells": cells[-1],
        }

    checkpoints = {}
    for t in (200, 300):
        if t <= steps:
            counts = {
                side: series[f"founder_{i}_agents"][t - 1]
                for i, side in enumerate(order)
            }
            survivors = "".join(side for side in "LR" if counts[side])
            checkpoints[str(t)] = {"agents": counts, "survivors": survivors or "none"}
    return {
        "founders": results,
        "checkpoints": checkpoints,
        "shared_scarce_tiles": sum(series["shared_scarce_tiles"]),
    }


def _verify_files(folder: Path, series: dict, evidence: dict) -> None:
    for name, value in evidence.items():
        saved = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        if saved != value:
            raise ValueError(f"saved {name} differs from simulation")
    with np.load(folder / "metrics.npz", allow_pickle=False) as data:
        if set(data.files) != set(series) or any(
            not np.array_equal(data[key], values) for key, values in series.items()
        ):
            raise ValueError("saved NPZ differs from metrics")
    with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != list(series):
            raise ValueError("incorrect metrics CSV header")
        for row, expected in zip(rows, zip(*series.values(), strict=True), strict=True):
            if tuple(map(float, row)) != expected:
                raise ValueError("saved CSV differs from metrics")


def _save_rollout(
    dest: Path,
    world: SharedLifecycleWorld,
    initial: dict,
    series: dict,
    metadata: dict,
    order: str,
    reason: str | None,
) -> tuple[dict, dict]:
    evidence = {
        "initial_snapshot": initial,
        "events": world.events,
        "lineage": world.agent_lineage,
        "balance_history": world.balance_history,
        "final_snapshot": world.snapshot(),
    }
    try:
        for name, value in evidence.items():
            ecology._write_json(dest / f"{name}.json", value)
        if reason is not None:
            raise ValueError(reason)
        if (
            world.time != metadata["control_steps"]
            or len(series["cells"]) != world.time
        ):
            raise ValueError("incomplete rollout")
        outcome = _lineage_metrics(evidence, series, metadata["founders"], order)
    finally:
        # Preserve the measured rows even if the independent event audit fails.
        write_metrics_csv_npz(
            dest, {k: np.asarray(v) for k, v in series.items()}, header=series.keys()
        )
    _verify_files(dest, series, evidence)
    saved = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(metadata, allow_nan=False)):
        raise ValueError("saved metadata differs from experiment settings")
    return evidence, outcome


def _run_condition(
    folder: Path,
    pair: str,
    order: str,
    cfg: fluctuating_ecology.FluctuatingEcologyConfig,
    provenance: dict,
) -> dict:
    genomes = {
        "U": ecology.minimal_reproducer_genome(),
        "M": minimal_multicellular_reproducer_genome(),
    }
    kinds = dict(zip("LR", pair, strict=True))
    founders = [
        {
            "id": f"agent-{i:06d}",
            "side": side,
            "position": POSITIONS[side],
            "kind": kinds[side],
            "genome_hash": _genome_hash(genomes[kinds[side]]),
            "genome": genomes[kinds[side]].to_dict(),
        }
        for i, side in enumerate(order)
    ]
    resource = cfg.make_flipping_resource_config()
    costs = cfg.make_cost_config(lower_soma_maintenance=False)
    metadata = {
        **provenance,
        "condition": folder.name,
        "founders": founders,
        "resource_config": asdict(resource),
        "cost_config": asdict(costs),
        "death_config": asdict(cfg.death_config),
        "separation_config": asdict(cfg.separation_config),
        "seed": cfg.seed,
        "initial_energy_per_seed": cfg.initial_energy,
        "energy_max": cfg.energy_max,
        "max_cells": cfg.max_cells,
        "control_steps": cfg.control_steps,
        "timeout_seconds": cfg.timeout_seconds,
        "bond_energy_transfer_rate": cfg.bond_energy_transfer_rate,
        "birth_profile": 0,
        "profile_one_reproduce_enabled": True,
        "mutation_config": None,
    }
    record = {"condition": folder.name, "status": "failed", "replay_exact_match": None}
    reference = None
    for stage, dest in (("primary", folder), ("replay", folder / "replay")):
        ensure_dir(dest)
        failure = {"stage": stage}
        try:
            initial = {}
            world, series, status, reason, elapsed = ecology._execute_world(
                genome=genomes[kinds[order[0]]],
                second_genome=genomes[kinds[order[1]]],
                founder_positions=(POSITIONS[order[0]], POSITIONS[order[1]]),
                initial_snapshot=initial,
                seed=cfg.seed,
                resource_config=resource,
                cost_config=costs,
                death_config=cfg.death_config,
                separation_config=cfg.separation_config,
                initial_energy=cfg.initial_energy,
                energy_max=cfg.energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.control_steps,
                timeout_seconds=cfg.timeout_seconds,
                bond_energy_transfer_rate=cfg.bond_energy_transfer_rate,
                birth_profile=0,
                profile_one_reproduce_enabled=True,
                mutation_config=None,
            )
            record[stage] = {
                "status": status,
                "elapsed_seconds": elapsed,
                "completed_intervals": world.time,
                "max_cells_observed": int(
                    max([len(initial["cells"]), *series["cells"]])
                ),
            }
            if world.failure is not None:
                failure.update(
                    phase=world.failure["phase"], message=world.failure["message"]
                )
            metadata["physics_config"] = asdict(world.physics_solver.config)
            metadata["physics_substeps"] = world.physics_substeps
            ecology._write_json(dest / "metadata.json", metadata)
            evidence, outcome = _save_rollout(
                dest, world, initial, series, metadata, order, reason
            )
            if status != "completed":
                raise ValueError(f"unexpected rollout status: {status}")
            res_err, energy_err = ecology._conservation_errors(world)
            if not all(math.isfinite(e) and e <= 1e-8 for e in (res_err, energy_err)):
                raise ValueError(
                    f"conservation errors: resource={res_err}, energy={energy_err}"
                )
            record[stage].update(
                max_resource_conservation_error=res_err,
                max_cell_energy_conservation_error=energy_err,
            )
            if stage == "primary":
                reference = (evidence, series)
            else:
                record["replay_exact_match"] = reference == (evidence, series)
                if not record["replay_exact_match"]:
                    raise ValueError("independent replay mismatch")
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            FloatingPointError,
            BadZipFile,
        ) as exc:
            record.update(failure_stage=stage, failure_reason=str(exc))
            ecology._write_json(dest / "failure.json", {**failure, "reason": str(exc)})
            return record
    record.update(
        outcome,
        status="completed",
        cell_limit_reached=record["primary"]["max_cells_observed"] >= cfg.max_cells,
    )
    return record


def _plot_comparison(folder: Path, runs: list[dict]) -> None:
    fig, axes = plt.subplots(
        4, 2, figsize=(12, 10), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle(
        "Fixed founders: live agents by starting position (U: unicellular, M: multicellular)"
    )
    for ax, run in zip(axes.flat, runs, strict=True):
        pair, order = run["condition"].split("_")
        ax.set_title(f"L: {pair[0]}   R: {pair[1]}   |   {order[0]} registered first")
        if run["status"] != "completed":
            ax.text(0.5, 0.5, "Not verified", ha="center", transform=ax.transAxes)
            continue
        with np.load(
            folder / run["condition"] / "metrics.npz", allow_pickle=False
        ) as data:
            t = data["control_interval"] + 1
            for side, color, style in (("L", "#0072B2", "-"), ("R", "#D55E00", "--")):
                n = data[f"founder_{order.index(side)}_agents"]
                ax.step(t, n, where="post", color=color, linestyle=style, label=side)
            ax.legend(loc="upper right", ncol=2)
            ax.grid(alpha=0.2)
    fig.supxlabel("Completed control intervals")
    fig.supylabel("Living agents")
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


def run_co_culture_suite(out_dir: str | Path, *, control_steps: int = 300) -> dict:
    cfg = _config(control_steps)
    folder = Path(out_dir)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {folder}"
        )
    ensure_dir(folder)
    source = Path(__file__).resolve()
    root = source.parents[2]
    hashes = fluctuating_ecology._source_hashes(root)
    hashes[str(source.relative_to(root))] = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()
    provenance = {
        "git": ecology._git_provenance(root),
        "source_hashes": hashes,
        "command": sys.argv,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    runs = []
    for pair in PAIRS:
        for order in ORDERS:
            run = _run_condition(
                folder / f"{pair}_{order}", pair, order, cfg, provenance
            )
            runs.append(run)
            print(
                f"{run['condition']}: {run['status']} {run.get('failure_reason', '')}",
                flush=True,
            )
    replayed = sum(r["replay_exact_match"] is not None for r in runs)
    summary = {
        "experiment": "fixed_co_culture",
        "control_steps": cfg.control_steps,
        "runs": runs,
        "replayed_run_count": replayed,
        "all_replays_matched": replayed == 8
        and all(r["replay_exact_match"] for r in runs),
        "all_completed": len(runs) == 8
        and all(r["status"] == "completed" for r in runs),
    }
    _plot_comparison(folder, runs)
    if not (folder / "comparison.png").stat().st_size:
        raise ValueError("empty comparison plot")
    ecology._write_json(folder / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--control-steps", type=int, default=300)
    args = parser.parse_args(argv)
    summary = run_co_culture_suite(args.out_dir, control_steps=args.control_steps)
    return 0 if summary["all_completed"] and summary["all_replays_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
