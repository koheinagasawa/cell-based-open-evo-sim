"""Ask whether swimming evolves where a swimmer eats more than a body that stays.

Food is thin, regrows slowly and is watched long enough for a body that eats up its
surroundings to starve. Selection still uses food eaten only, starts from unselected
genomes and never sees a hand-built or previously evolved swimmer. Running, measuring
and replaying reuse the habitat experiment. The contract is in
doc\\SharedLifecycleContract_ja.md.

Usage:
  python -m experiments.shared_lifecycle.swimming_niche_evolution smoke --out DIR
  python -m experiments.shared_lifecycle.swimming_niche_evolution run --out DIR
  python -m experiments.shared_lifecycle.swimming_niche_evolution analyze --run DIR --out DIR
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path

from experiments.cppn_diagnostic import runner as cppn_runner
from experiments.shared_lifecycle import feeding_growth_evolution as fg
from experiments.shared_lifecycle import habitat_divergence_evolution as hd

HABITAT = "scarce"
HABITATS = {HABITAT: 0.002}  # food regrowth per tile and interval
SEEDS = (300, 301, 302, 303, 304, 305)
LATE_START = 600
REQUIRED_SWIMMERS = 12
REPEATED_SEEDS = 4
_SOURCE = Path("experiments") / "shared_lifecycle" / "swimming_niche_evolution.py"


def niche_config(*, seed: int) -> fg.FeedingGrowthConfig:
    return replace(
        hd.habitat_config("slow", seed=seed),
        generations=39,  # inclusive last index, so 40 generations
        control_steps=2400,
        patch_tiles=151,
        tile_capacity=3.0,
        tile_regen=HABITATS[HABITAT],
        maintenance_cost=0.01,
        trial_timeout_seconds=18000.0,
        suite_timeout_seconds=18000.0,
    )


def run_experiment(
    out_dir: str | Path,
    *,
    template: fg.FeedingGrowthConfig | None = None,
    seeds: Sequence[int] = SEEDS,
    max_workers: int = 6,
    require_physics_backend: str | None = "numba",
) -> Path:
    return hd.run_experiment(
        out_dir,
        template=niche_config(seed=seeds[0]) if template is None else template,
        seeds=seeds,
        max_workers=max_workers,
        require_physics_backend=require_physics_backend,
        habitats=HABITATS,
        late_start=LATE_START,
        approved=template is None and tuple(seeds) == SEEDS,
        extra_sources=(_SOURCE,),
    )


# --- Verdict --------------------------------------------------------------------


def follows_contract(configs: Mapping[tuple[str, int], fg.FeedingGrowthConfig]) -> bool:
    """Whether the saved trials are exactly the six agreed ones.

    The supervisor stores the time that was left, so that limit is not compared.
    """
    agreed = {(HABITAT, seed): niche_config(seed=seed) for seed in SEEDS}
    limit = niche_config(seed=0).trial_timeout_seconds
    return agreed == {
        key: replace(config, trial_timeout_seconds=limit) for key, config in configs.items()
    }


def judge(swimmers: Sequence[Mapping[str, int]], *, as_agreed: bool) -> str:
    """Apply the predeclared rule to per-seed swimmer counts out of 24."""
    if not as_agreed or len(swimmers) != len(SEEDS):
        return "indeterminate"
    met = sum(
        s["final"] >= REQUIRED_SWIMMERS and s["final"] > s["generation0"] for s in swimmers
    )
    if met >= REPEATED_SEEDS:
        return "repeated"
    if met:
        return "some_seeds"
    return "below_criterion" if any(s["final"] for s in swimmers) else "none_detected"


def feeds_itself(body: Mapping, control_steps: int) -> bool:
    """A swimmer that lives to the end and eats at least the upkeep it was charged."""
    late = body["late"]
    return (
        body["strategy"] == "moving_travel"
        and not body["extinct"]
        and body["completed_intervals"] == control_steps
        and late["intake"] >= late["maintenance"]
    )


# --- Analysis from saved records ----------------------------------------------------


def verify_selection(evolution: Mapping[tuple[str, int], Sequence[Mapping]]) -> None:
    """Eligible candidates must have been ranked by food eaten and nothing else."""
    for key, saved in evolution.items():
        for r in saved:
            expected = r["intake"] if r["status"] == "eligible" else None
            if r["training_score"] != expected:
                raise ValueError(f"{key} {r['candidate_id']} was not ranked by food eaten")


def verify_late_fields(rows: Sequence[Mapping]) -> None:
    for r in rows:
        if not {"maintenance", "outside"} <= r["late"].keys():
            raise ValueError(f"{hd._key(r)} lacks the late upkeep or patch record")


def summarize(bodies: Sequence[Mapping], control_steps: int) -> dict[str, object]:
    return {
        "swimmers": sum(b["strategy"] == "moving_travel" for b in bodies),
        "self_feeding_swimmers": sum(feeds_itself(b, control_steps) for b in bodies),
        "strategies": dict(Counter(b["strategy"] for b in bodies)),
        "alive_at_end": sum(
            b["status"] == "eligible" and not b["extinct"] for b in bodies
        ),
        "left_patch": sum(b["late"]["outside"] for b in bodies),
        "max_intake": max(b["intake"] for b in bodies),
    }


def analyze(run_dir: str | Path, out_dir: str | Path) -> dict[str, object]:
    out = Path(out_dir)
    evolution, configs, rows = hd.load_run(
        run_dir, gardens=tuple(HABITATS), late_start=LATE_START
    )
    verify_selection(evolution)
    verify_late_fields(rows)
    bodies = hd.classified_bodies(rows)
    seeds = sorted(seed for _, seed in evolution)
    per_seed = {
        seed: {
            name: summarize(
                [b for b in bodies if b["seed"] == seed and b["origin"] == origin],
                configs[(HABITAT, seed)].control_steps,
            )
            for name, origin in (("generation0", "generation0"), ("final", HABITAT))
        }
        for seed in seeds
    }
    swimmers = [{k: v["swimmers"] for k, v in per_seed[seed].items()} for seed in seeds]

    out.mkdir(parents=True, exist_ok=False)
    replays, films = hd._replay_best(
        bodies, evolution, configs, late_start=LATE_START, frame_stride=40
    )
    report = {
        "schema_version": 1,
        "verdict": judge(swimmers, as_agreed=follows_contract(configs)),
        "per_seed": per_seed,
        "ineligible_during_evolution": {
            seed: dict(
                Counter(r["reason"] for r in evolution[(HABITAT, seed)] if r["reason"] is not None)
            )
            for seed in seeds
        },
        "measurements": len(rows),
        "replays": replays,
    }
    cppn_runner._write_json(out / "analysis.json", report)
    hd._write_table(bodies, out / "bodies.csv")
    hd._plot_progress(
        evolution,
        configs,
        out / "progress.png",
        colors={HABITAT: "#1d3557"},
        title="scarce habitat, one line per seed",
    )
    for origin in ("generation0", HABITAT):
        chosen = sorted(
            (b for b in bodies if b["origin"] == origin),
            key=lambda b: (b["seed"], -b["intake"]),
        )
        fg.plot_bodies(
            chosen,
            f"{origin} bodies at the end (seeds in order, most food first)\n"
            "red: travels to eat, orange: moves in place to eat, green: spreads, "
            "grey: other, pale: undeveloped, black: undetermined",
            out / f"bodies_{origin}.png",
            colors=[hd.CLASS_COLORS[b["strategy"]] for b in chosen],
        )
    fg._animate_growth(films, configs[(HABITAT, seeds[0])], out / "foraging.gif", zoom=True)
    return report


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
            template=replace(niche_config(seed=0), generations=2),
            seeds=(0,),
            max_workers=args.workers,
        )
    elif args.command == "run":
        run_experiment(args.out, max_workers=args.workers)
    else:
        report = analyze(args.run, args.out)
        print(json.dumps({k: report[k] for k in ("verdict", "per_seed")}, indent=1))


if __name__ == "__main__":
    main()
