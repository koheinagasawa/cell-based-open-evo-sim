"""Evolve the same ancestors apart in two habitats that differ only in food regrowth.

Selection uses food eaten only. Afterwards every final body and every ancestor is
grown in both habitats, normally and with its motion stopped once it has grown, so
that inherited differences are compared in a common garden. Hand-built swimmers are
never used as ancestors. The contract is in doc\\SharedLifecycleContract_ja.md.

Usage:
  python -m experiments.shared_lifecycle.habitat_divergence_evolution smoke --out DIR
  python -m experiments.shared_lifecycle.habitat_divergence_evolution run --out DIR
  python -m experiments.shared_lifecycle.habitat_divergence_evolution analyze --run DIR --out DIR
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation import arena_common as ac  # noqa: E402
from experiments.cppn_diagnostic import runner as cppn_runner  # noqa: E402
from experiments.shared_lifecycle import feeding_growth_evolution as fg  # noqa: E402
from simulation.cppn import NEATGenome  # noqa: E402
from simulation.interpreter_genome import InterpreterGenome  # noqa: E402

HABITATS = {"slow": 0.005, "fast": 0.1}  # food regrowth per tile and interval
SEEDS = (200, 201, 202)
LATE_START = 200
MAJORITY = 12
TRAVELLER_COUNT = 6
MIN_VALID = 12
MOVING = ("moving_travel", "moving_in_place")
CLASS_COLORS = {
    "moving_travel": "#d62828",
    "moving_in_place": "#f77f00",
    "spreading": "#2a9d8f",
    "other": "#6c757d",
    "undeveloped": "#adb5bd",
    "undetermined": "#000000",
}
# A home measurement must reproduce these fields of the evolution record.
_REPRODUCED = (
    "status",
    "reason",
    "intake",
    "completed_intervals",
    "extinct",
    "peak_cells",
    "body",
    "shape",
)
_MODULE = "experiments.shared_lifecycle.habitat_divergence_evolution"
_EXTRA_SOURCES = (
    *fg._EXTRA_SOURCES,
    Path("experiments") / "shared_lifecycle" / "habitat_divergence_evolution.py",
    Path("experiments") / "cppn_diagnostic" / "structure.py",
    Path("experiments") / "body_observation" / "neat_omnidirectional_taxis.py",
)


def habitat_config(habitat: str, *, seed: int) -> fg.FeedingGrowthConfig:
    return fg.FeedingGrowthConfig(
        seed=seed,
        condition="intake_ranking",
        control_steps=600,
        max_cells=128,
        patch_tiles=51,
        tile_capacity=6.0,
        tile_regen=HABITATS[habitat],
        initial_energy=100.0,
        energy_max=100.0,
        maintenance_cost=0.03,
        bud_cost=8.0,
        rollout_timeout_seconds=120.0,
        trial_timeout_seconds=12600.0,
        suite_timeout_seconds=12600.0,
    )


# --- Evolution, then common-garden measurement --------------------------------


@dataclass(frozen=True)
class MeasurementConfig:
    evolution_dir: str
    habitat: str
    seed: int
    trial_timeout_seconds: float
    habitats: Mapping[str, float] = field(default_factory=lambda: dict(HABITATS))
    late_start: int = LATE_START
    leaders: bool = False


def planned_bodies(
    evolution: Mapping[tuple[str, int], Sequence[Mapping]], *, leaders: bool = False
) -> dict[tuple[str, int, int], dict[str, Mapping]]:
    """Return {(origin, seed, slot): {habitat: evolution record}} for every body to measure.

    These are the final population and generation 0, or with ``leaders`` the best-fed
    eligible body of every generation, whose origin is then the generation's name.
    """
    planned: dict[tuple[str, int, int], dict[str, Mapping]] = {}
    for (habitat, seed), saved in evolution.items():
        last = max(r["generation"] for r in saved)
        if leaders:
            chosen = []
            for generation in range(last + 1):
                eligible = [
                    r for r in saved if r["generation"] == generation and r["status"] == "eligible"
                ]
                best = max(eligible, key=lambda r: (r["intake"], -r["slot"]))
                chosen.append((f"g{generation}", best))
        else:
            chosen = [(habitat, r) for r in saved if r["generation"] == last]
            chosen += [("generation0", r) for r in saved if r["generation"] == 0]
        for origin, r in chosen:
            planned.setdefault((origin, seed, r["slot"]), {})[habitat] = r
    return planned


def measure_population(config: MeasurementConfig, out_dir: str | Path) -> Path:
    """Measure one trial's planned bodies, sharing generation 0 between habitats."""
    deadline = time.perf_counter() + config.trial_timeout_seconds
    trial = Path(config.evolution_dir) / config.habitat / f"seed_{config.seed}"
    base = fg._config_from(trial)
    share = list(config.habitats).index(config.habitat)
    with (trial / "candidates.jsonl").open(encoding="utf-8") as stream:
        saved = [json.loads(line) for line in stream]
    planned = planned_bodies({(config.habitat, config.seed): saved}, leaders=config.leaders)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "measurements.jsonl").open("w", encoding="utf-8") as stream:
        for (origin, seed, slot), records in planned.items():
            if origin == "generation0" and slot % len(config.habitats) != share:
                continue
            row = records[config.habitat]
            for garden, regrowth in config.habitats.items():
                for stop in (False, True):
                    budget = min(base.rollout_timeout_seconds, cppn_runner._remaining(deadline))
                    result = fg.grow_in_tank(
                        NEATGenome.from_dict(row["genotype"]).to_cppn(),
                        replace(base, tile_regen=regrowth),
                        interpreter=InterpreterGenome.from_dict(row["interpreter_genotype"]),
                        deadline=time.monotonic() + budget,
                        probe=fg.LateProbe(start=config.late_start, stop_motion=stop),
                    )
                    key = {
                        "origin": origin,
                        "seed": seed,
                        "candidate_id": row["candidate_id"],
                        "slot": slot,
                        "garden": garden,
                        "stop_motion": stop,
                    }
                    stream.write(json.dumps({**key, **result}, allow_nan=False) + "\n")
            stream.flush()
    return out


def run_experiment(
    out_dir: str | Path,
    *,
    template: fg.FeedingGrowthConfig | None = None,
    seeds: Sequence[int] = SEEDS,
    max_workers: int = 6,
    require_physics_backend: str | None = "numba",
    habitats: Mapping[str, float] = HABITATS,
    late_start: int = LATE_START,
    approved: bool | None = None,
    extra_sources: Sequence[Path] = (),
) -> Path:
    """Run evolution and measurement under one shared wall-clock limit.

    Another experiment may supply its own habitats, start of the late probe and sources.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    base = habitat_config("slow", seed=seeds[0]) if template is None else template
    deadline = time.perf_counter() + base.suite_timeout_seconds
    if approved is None:
        approved = template is None and tuple(seeds) == SEEDS

    def execute(name, tasks, module, function):
        remaining = cppn_runner._remaining(deadline)
        return ac.execute_arena_suite(
            root / name,
            tasks=tasks,
            worker_module=module,
            worker_func=function,
            template_dict={**asdict(base), "habitats": dict(habitats), "late_start": late_start},
            seeds=seeds,
            conditions=tuple(habitats),
            replicates=("first",),
            suite_role="production",
            approved_budget=approved,
            suite_timeout_seconds=remaining,
            max_workers=max_workers,
            extra_source_paths=(*_EXTRA_SOURCES, *extra_sources),
            require_physics_backend=require_physics_backend,
        )

    def tasks(name, build):
        return [
            ac.SuiteTrialTask(
                label=f"{name}/{habitat}/seed_{seed}",
                out_dir=root / name / habitat / f"seed_{seed}",
                config=build(habitat, seed),
                template_trial_timeout=base.trial_timeout_seconds,
            )
            for seed in seeds
            for habitat in habitats
        ]

    evolve = tasks(
        "evolution", lambda h, seed: replace(base, seed=seed, tile_regen=habitats[h])
    )
    execute("evolution", evolve, fg._MODULE, "run_trial")
    measure = tasks(
        "measurement",
        lambda h, seed: MeasurementConfig(
            str(root / "evolution"),
            h,
            seed,
            base.trial_timeout_seconds,
            dict(habitats),
            late_start,
        ),
    )
    execute("measurement", measure, _MODULE, "measure_population")
    return root


# --- Classification and verdicts ------------------------------------------------


def motion_dependence(normal: Mapping, stopped: Mapping) -> float | None:
    """Share of late food lost when motion stops; negative values are kept."""
    late = normal["late"]["intake"]
    if not late or stopped["late"]["intake"] is None:
        return None
    return 1.0 - stopped["late"]["intake"] / late


def classify(normal: Mapping, stopped: Mapping) -> str:
    if normal["status"] != "eligible" or stopped["status"] != "eligible":
        return "undetermined"
    late, travel = normal["late"]["intake"], normal["late"]["translation"]
    if late is None or late < 10.0:
        return "undeveloped"
    dependence = motion_dependence(normal, stopped)
    if dependence is None or travel is None:
        return "undetermined"
    if dependence >= 0.5:
        return "moving_travel" if travel >= 5.0 else "moving_in_place"
    shape = normal["shape"]
    if travel < 5.0 and shape["body_cells"] >= 30 and not shape["is_rod"]:
        return "spreading"
    return "other"


def judge(counts: Sequence[Mapping[str, Mapping[str, int]]]) -> str:
    """Apply the predeclared rule to per-seed counts made in a common garden."""
    if len(counts) != len(SEEDS):
        return "indeterminate"

    def local_majority(row, key, local):
        return row[key][local] >= MAJORITY

    def inherited(row, key, local):
        others = [v for origin, v in row[key].items() if origin != local]
        return local_majority(row, key, local) and row[key][local] > max(others)

    for rule, verdict in ((inherited, "diverged"), (local_majority, "home_difference_only")):
        if (
            sum(
                rule(r, "moving_in_slow", "slow") and rule(r, "spreading_in_fast", "fast")
                for r in counts
            )
            >= 2
        ):
            return verdict
    return "not_diverged"


def local_advantage(rows: Sequence[Mapping]) -> dict[str, dict[str, object]]:
    """Compare origins in each garden using genotypes eligible in both gardens."""
    eaten = {(r["origin"], r["slot"], r["garden"]): r for r in rows}
    valid = {
        origin: [
            slot
            for slot in sorted({r["slot"] for r in rows if r["origin"] == origin})
            if all(eaten[(origin, slot, g)]["status"] == "eligible" for g in HABITATS)
        ]
        for origin in HABITATS
    }
    result = {}
    for garden in HABITATS:
        medians = {
            origin: float(np.median([eaten[(origin, s, garden)]["intake"] for s in slots]))
            if slots
            else None
            for origin, slots in valid.items()
        }
        other = next(h for h in HABITATS if h != garden)
        enough = min(map(len, valid.values())) >= MIN_VALID
        result[garden] = {
            "medians": medians,
            "valid": {origin: len(slots) for origin, slots in valid.items()},
            "local_wins": medians[garden] > medians[other] if enough else None,
        }
    return result


# --- Analysis from saved records --------------------------------------------------


def load_measurements(run_dir: str | Path) -> list[dict]:
    root = Path(run_dir) / "measurement"
    manifest = ac._read_json(root / "suite.json")
    if manifest["status"] != "trials_completed":
        raise ValueError(f"measurement is not complete: {manifest['status']}")
    rows = []
    for habitat in manifest["conditions"]:
        for seed in manifest["seeds"]:
            path = root / habitat / f"seed_{seed}" / "measurements.jsonl"
            with path.open(encoding="utf-8") as stream:
                rows.extend(json.loads(line) for line in stream)
    return rows


def _key(row: Mapping) -> tuple:
    return tuple(row[k] for k in ("origin", "seed", "slot", "garden", "stop_motion"))


def verify_shared_ancestors(evolution: Mapping[tuple[str, int], Sequence[Mapping]]) -> None:
    for seed in {s for _, s in evolution}:
        founders = [
            [
                (r["slot"], r["genotype"], r["interpreter_genotype"])
                for r in evolution[(habitat, seed)]
                if r["generation"] == 0
            ]
            for habitat in HABITATS
        ]
        if founders[0] != founders[1]:
            raise ValueError(f"generation 0 genotypes differ between habitats: seed {seed}")


def verify_measurements(
    evolution: Mapping[tuple[str, int], Sequence[Mapping]],
    rows: Sequence[Mapping],
    *,
    gardens: Sequence[str] = tuple(HABITATS),
    late_start: int = LATE_START,
    leaders: bool = False,
) -> None:
    """Require every planned run once, and home runs equal to the evolution record."""
    planned = planned_bodies(evolution, leaders=leaders)
    expected = Counter((*o, g, stop) for o in planned for g in gardens for stop in (False, True))
    if Counter(map(_key, rows)) != expected:
        raise ValueError("measurement records are missing or duplicate")
    for row in rows:
        records = planned[(row["origin"], row["seed"], row["slot"])]
        planned_id = next(iter(records.values()))["candidate_id"]
        measured = (row["candidate_id"], row["late"]["start"], row["late"]["stop_motion"])
        if measured != (planned_id, late_start, row["stop_motion"]):
            raise ValueError(f"{_key(row)} was not measured as planned")
        source = records.get(row["garden"])
        if source is not None and not row["stop_motion"]:
            if any(row[k] != source[k] for k in _REPRODUCED):
                raise ValueError(f"{_key(row)} differs from the evolution record")


def load_run(
    run_dir: str | Path,
    *,
    gardens: Sequence[str] = tuple(HABITATS),
    late_start: int = LATE_START,
):
    """Return the verified evolution records, their configs and the measurements."""
    root = Path(run_dir)
    evolution = fg.load_suite(root / "evolution")
    configs = {
        (h, s): fg._config_from(root / "evolution" / h / f"seed_{s}") for h, s in evolution
    }
    for key, saved in evolution.items():
        fg.verify_candidates(saved)
        fg._verify_metrics(root / "evolution" / key[0] / f"seed_{key[1]}", saved, configs[key])
    rows = load_measurements(root)
    verify_measurements(evolution, rows, gardens=gardens, late_start=late_start)
    return evolution, configs, rows


def classified_bodies(rows: Sequence[Mapping]) -> list[dict]:
    """Pair each normal run with its stopped run and attach the class."""
    runs = {_key(r): r for r in rows}
    bodies = []
    for key, normal in runs.items():
        if key[-1]:
            continue
        stopped = runs[(*key[:-1], True)]
        bodies.append(
            {
                **normal,
                "strategy": classify(normal, stopped),
                "motion_dependence": motion_dependence(normal, stopped),
                "births_after_stop": stopped["late"]["births"],
            }
        )
    return bodies


def analyze(run_dir: str | Path, out_dir: str | Path) -> dict[str, object]:
    out = Path(out_dir)
    evolution, configs, rows = load_run(run_dir)
    verify_shared_ancestors(evolution)
    bodies = classified_bodies(rows)
    seeds = sorted({s for _, s in evolution})
    origins = (*HABITATS, "generation0")

    def count(seed, origin, garden, classes):
        return sum(
            b["seed"] == seed
            and b["origin"] == origin
            and b["garden"] == garden
            and b["strategy"] in classes
            for b in bodies
        )

    counts = [
        {
            "seed": seed,
            "moving_in_slow": {o: count(seed, o, "slow", MOVING) for o in origins},
            "spreading_in_fast": {o: count(seed, o, "fast", ("spreading",)) for o in origins},
            "travellers_in_slow": {o: count(seed, o, "slow", ("moving_travel",)) for o in origins},
        }
        for seed in seeds
    ]
    out.mkdir(parents=True, exist_ok=False)
    replays, films = _replay_best(bodies, evolution, configs)
    report = {
        "schema_version": 1,
        "verdict": judge(counts),
        "counts": counts,
        "traveller_seeds": [
            c["seed"]
            for c in counts
            if c["travellers_in_slow"]["slow"] >= TRAVELLER_COUNT
            and c["travellers_in_slow"]["slow"] > c["travellers_in_slow"]["generation0"]
        ],
        "local_adaptation": {
            str(seed): local_advantage([b for b in bodies if b["seed"] == seed and b["origin"] in HABITATS])
            for seed in seeds
        },
        "strategies": {
            f"{o} grown in {g}": dict(
                Counter(b["strategy"] for b in bodies if b["origin"] == o and b["garden"] == g)
            )
            for o in origins
            for g in HABITATS
        },
        "measurements": len(rows),
        "ineligible_during_evolution": {
            f"{h}/seed_{s}": sum(r["status"] != "eligible" for r in saved)
            for (h, s), saved in evolution.items()
        },
        "cell_cap_hits_at_home": {
            h: sum(
                b["peak_cells"] >= configs[(h, b["seed"])].max_cells
                for b in bodies
                if b["origin"] == b["garden"] == h
            )
            for h in HABITATS
        },
        "replays": replays,
    }
    cppn_runner._write_json(out / "analysis.json", report)
    _write_table(bodies, out / "bodies.csv")
    _plot_strategies(bodies, out / "strategies.png")
    _plot_progress(
        evolution,
        configs,
        out / "progress.png",
        colors={"slow": "#d62828", "fast": "#2a9d8f"},
        title="red: slow regrowth, green: fast regrowth (one line per seed)",
    )
    for origin in origins:
        for garden in HABITATS:
            chosen = sorted(
                (b for b in bodies if b["origin"] == origin and b["garden"] == garden),
                key=lambda b: (b["seed"], -b["intake"]),
            )
            fg.plot_bodies(
                chosen,
                f"{origin} bodies grown in the {garden} habitat (seeds in order, most food first)\n"
                "red: travels to eat, orange: moves in place to eat, green: spreads, "
                "grey: other, pale: undeveloped, black: undetermined",
                out / f"bodies_{origin}_in_{garden}.png",
                colors=[CLASS_COLORS[b["strategy"]] for b in chosen],
            )
    fg._animate_growth(films, configs[("slow", seeds[0])], out / "foraging.gif")
    return report


def _replay_best(bodies, evolution, configs, *, late_start=LATE_START, frame_stride=10):
    """Regrow the best-fed eligible body of each origin and seed, chosen only by intake."""
    replays, films = [], []
    for (habitat, seed), saved in evolution.items():
        home = [
            b
            for b in bodies
            if b["origin"] == b["garden"] == habitat
            and b["seed"] == seed
            and b["status"] == "eligible"
        ]
        best = max(home, key=lambda b: (b["intake"], -b["slot"]))
        source = next(r for r in saved if r["candidate_id"] == best["candidate_id"])
        frames: list[dict[str, object]] = []
        config = configs[(habitat, seed)]
        again = fg.grow_in_tank(
            NEATGenome.from_dict(source["genotype"]).to_cppn(),
            config,
            interpreter=InterpreterGenome.from_dict(source["interpreter_genotype"]),
            deadline=time.monotonic() + config.rollout_timeout_seconds,
            frames=frames,
            frame_stride=frame_stride,
            probe=fg.LateProbe(start=late_start),
        )
        # Records saved before a late field existed are compared on what they hold.
        matches = all(again[k] == best[k] for k in _REPRODUCED) and all(
            again["late"][k] == v for k, v in best["late"].items()
        )
        if not matches:
            raise ValueError(f"replay differs for {habitat} seed {seed} {best['candidate_id']}")
        replays.append(
            {
                "habitat": habitat,
                "seed": seed,
                "candidate_id": best["candidate_id"],
                "intake": best["intake"],
                "strategy": best["strategy"],
                "motion_dependence": best["motion_dependence"],
                "late": best["late"],
                "shape": best["shape"],
                "matches": matches,
            }
        )
        films.append((f"{habitat} seed {seed}: {best['strategy']}", frames))
    films.sort(key=lambda film: film[0].split()[0] != "slow")
    return replays, films


def _write_table(bodies, path: Path) -> None:
    ac._write_csv(
        path,
        [
            {
                **{k: b[k] for k in ("origin", "seed", "slot", "garden", "status", "strategy")},
                "intake": b["intake"],
                "late_intake": b["late"]["intake"],
                "motion_dependence": b["motion_dependence"],
                "translation": b["late"]["translation"],
                "late_births": b["late"]["births"],
                "late_births_after_stop": b["births_after_stop"],
                "intervals": b["completed_intervals"],
                "body_cells": b["shape"]["body_cells"],
                "branch_cells": b["shape"]["branch_cells"],
            }
            for b in bodies
        ],
    )


def _plot_strategies(bodies, path: Path) -> None:
    """Motion dependence against translation, one panel per garden and origin."""
    origins = ("generation0", *HABITATS)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for line, garden in zip(axes, HABITATS):
        for ax, origin in zip(line, origins):
            chosen = [b for b in bodies if b["origin"] == origin and b["garden"] == garden]
            for b in chosen:
                if b["motion_dependence"] is not None and b["late"]["translation"] is not None:
                    ax.scatter(
                        b["late"]["translation"],
                        max(b["motion_dependence"], -1.0),
                        s=8 + 0.8 * b["shape"]["body_cells"],
                        color=CLASS_COLORS[b["strategy"]],
                        alpha=0.7,
                    )
            tally = Counter(b["strategy"] for b in chosen)
            ax.set(xlim=(-0.5, 16), ylim=(-1.1, 1.05), xlabel="translation after interval 200")
            ax.set_ylabel("late food lost when motion stops (clipped at -1)")
            ax.axhline(0.5, color="k", lw=0.6, ls=":")
            ax.axvline(5.0, color="k", lw=0.6, ls=":")
            ax.set_title(
                f"{origin} grown in {garden}\n"
                + ", ".join(f"{k} {tally[k]}" for k in CLASS_COLORS if tally[k]),
                fontsize=8,
            )
    fig.suptitle("point size: cells in the final body")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_progress(evolution, configs, path: Path, *, colors, title: str) -> None:
    names = ("median_intake", "max_intake", "median_body_cells", "eligible_count")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), layout="constrained")
    for key, saved in evolution.items():
        series = [
            fg.generation_metrics([r for r in saved if r["generation"] == g], configs[key].max_cells)
            for g in range(configs[key].generations + 1)
        ]
        for ax, name in zip(axes, names):
            ax.plot([s[name] for s in series], color=colors[key[0]], lw=1.4)
    for ax, name in zip(axes, names):
        ax.set(title=name, xlabel="generation", yscale="log" if "intake" in name else "linear")
    fig.suptitle(title)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "run", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name == "analyze":
            command.add_argument("--run", type=Path, required=True)
        else:
            command.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        # Seed 0 was used for calibration, so this cannot leak a production result.
        run_experiment(
            args.out,
            template=replace(habitat_config("slow", seed=0), generations=2),
            seeds=(0,),
            max_workers=args.workers,
        )
    elif args.command == "run":
        run_experiment(args.out, max_workers=args.workers)
    else:
        report = analyze(args.run, args.out)
        shown = ("verdict", "counts", "traveller_seeds", "local_adaptation", "strategies")
        print(json.dumps({k: report[k] for k in shown}, indent=1))


if __name__ == "__main__":
    main()
