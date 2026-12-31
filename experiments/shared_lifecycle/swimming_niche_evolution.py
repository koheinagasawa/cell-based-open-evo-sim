"""Ask whether swimming evolves where a swimmer eats more than a body that stays.

Food is thin, regrows slowly and is watched long enough for a body that eats up its
surroundings to starve. Selection still uses food eaten only, starts from unselected
genomes and never sees a hand-built or previously evolved swimmer. Running, measuring
and replaying reuse the habitat experiment. The contract is in
doc\\SharedLifecycleContract_ja.md.

Each later variant changes one thing and is compared with the run before it on the same
seeds: ``gentle`` mutates genes less often, ``costly_growth`` also raises the price of a
new cell.

Usage (prefix: python -m experiments.shared_lifecycle.swimming_niche_evolution):
  smoke --out DIR [--variant NAME]
  run --out DIR [--variant NAME]
  analyze --run DIR --out DIR
  leaders --run DIR --out DIR
  compare --before DIR --before-leaders DIR --after DIR --after-leaders DIR --out DIR
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.body_observation import arena_common as ac
from experiments.cppn_diagnostic import runner as cppn_runner
from experiments.shared_lifecycle import feeding_growth_evolution as fg
from experiments.shared_lifecycle import habitat_divergence_evolution as hd

HABITAT = "scarce"
HABITATS = {HABITAT: 0.002}  # food regrowth per tile and interval
SEEDS = (300, 301, 302, 303, 304, 305)
LATE_START = 600
REQUIRED_SWIMMERS = 12
REPEATED_SEEDS = 4
CLEAR_SEEDS = 5
# Factor on the three mutation probabilities, and the energy price of a new cell.
VARIANTS = {"standard": (1.0, 8.0), "gentle": (0.25, 8.0), "costly_growth": (0.25, 12.0)}
COMPARED = (("standard", "gentle"), ("gentle", "costly_growth"))
VARIANT_COLORS = ("#8d99ae", "#1d3557")
LEADER_TIMEOUT_SECONDS = 3600.0
_SOURCE = Path("experiments") / "shared_lifecycle" / "swimming_niche_evolution.py"


def niche_config(*, seed: int, variant: str = "standard") -> fg.FeedingGrowthConfig:
    base, (factor, bud_cost) = hd.habitat_config("slow", seed=seed), VARIANTS[variant]
    usual = base.mutation
    return replace(
        base,
        mutation=replace(
            usual,
            weight_probability=usual.weight_probability * factor,
            bias_probability=usual.bias_probability * factor,
            activation_probability=usual.activation_probability * factor,
        ),
        generations=39,  # inclusive last index, so 40 generations
        control_steps=2400,
        patch_tiles=151,
        tile_capacity=3.0,
        tile_regen=HABITATS[HABITAT],
        maintenance_cost=0.01,
        bud_cost=bud_cost,
        trial_timeout_seconds=18000.0,
        suite_timeout_seconds=18000.0,
    )


def run_experiment(
    out_dir: str | Path,
    *,
    template: fg.FeedingGrowthConfig | None = None,
    seeds: Sequence[int] = SEEDS,
    variant: str = "standard",
    max_workers: int = 6,
    require_physics_backend: str | None = "numba",
) -> Path:
    """Run the agreed trials of one variant, or a caller's ``template``."""
    return hd.run_experiment(
        out_dir,
        template=niche_config(seed=seeds[0], variant=variant) if template is None else template,
        seeds=seeds,
        max_workers=max_workers,
        require_physics_backend=require_physics_backend,
        habitats=HABITATS,
        late_start=LATE_START,
        approved=template is None and tuple(seeds) == SEEDS,
        extra_sources=(_SOURCE,),
    )


def measure_leaders(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    max_workers: int = 6,
    require_physics_backend: str | None = "numba",
) -> Path:
    """Regrow the best-fed eligible body of every generation, with and without late motion."""
    source, root = Path(run_dir) / "evolution", Path(out_dir)
    seeds = [seed for _, seed in fg.load_suite(source)]
    root.mkdir(parents=True, exist_ok=False)
    suite = root / "measurement"
    tasks = [
        ac.SuiteTrialTask(
            label=f"leaders/{HABITAT}/seed_{seed}",
            out_dir=suite / HABITAT / f"seed_{seed}",
            config=hd.MeasurementConfig(
                str(source),
                HABITAT,
                seed,
                LEADER_TIMEOUT_SECONDS,
                dict(HABITATS),
                LATE_START,
                leaders=True,
            ),
            template_trial_timeout=LEADER_TIMEOUT_SECONDS,
        )
        for seed in seeds
    ]
    ac.execute_arena_suite(
        suite,
        tasks=tasks,
        worker_module=hd._MODULE,
        worker_func="measure_population",
        template_dict={"evolution": str(source), "late_start": LATE_START, "leaders": True},
        seeds=seeds,
        conditions=tuple(HABITATS),
        replicates=("first",),
        suite_role="production",
        approved_budget=tuple(seeds) == SEEDS,
        suite_timeout_seconds=LEADER_TIMEOUT_SECONDS,
        max_workers=max_workers,
        extra_source_paths=(*hd._EXTRA_SOURCES, _SOURCE),
        require_physics_backend=require_physics_backend,
    )
    return root


# --- Verdict --------------------------------------------------------------------


def follows_contract(configs: Mapping[tuple[str, int], fg.FeedingGrowthConfig]) -> str | None:
    """Return the variant whose six agreed trials these are, if any.

    The supervisor stores the time that was left, so that limit is not compared.
    """
    limit = niche_config(seed=0).trial_timeout_seconds
    saved = {
        key: replace(config, trial_timeout_seconds=limit) for key, config in configs.items()
    }
    for name in VARIANTS:
        if saved == {(HABITAT, seed): niche_config(seed=seed, variant=name) for seed in SEEDS}:
            return name
    return None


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
        "verdict": judge(swimmers, as_agreed=follows_contract(configs) is not None),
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


# --- Comparison of one variant with the next ---------------------------------------------


def judge_intake(before: Sequence[float], after: Sequence[float]) -> str:
    """Compare paired final medians; more food alone does not show better inheritance."""
    if len(before) != len(SEEDS) or len(after) != len(SEEDS):
        return "indeterminate"
    if sum(b > a for a, b in zip(before, after)) >= CLEAR_SEEDS:
        return "increased"
    if sum(b < a for a, b in zip(before, after)) >= CLEAR_SEEDS:
        return "decreased"
    return "unclear"


def longest_run(generations: Sequence[int]) -> int:
    """Length of the longest stretch of consecutive generations."""
    present = set(generations)
    best = 0
    for start in present:
        if start - 1 not in present:
            end = start
            while end + 1 in present:
                end += 1
            best = max(best, end - start + 1)
    return best


def offspring_ratio(saved: Sequence[Mapping]) -> dict[str, object]:
    """Median of child intake over the mean intake of its parents, after generation 0."""
    eaten = {r["candidate_id"]: r["intake"] for r in saved}
    ratios, without = [], 0
    for r in saved:
        if r["generation"] == 0:
            continue
        parents = float(np.mean([eaten[p] for p in r["parent_ids"]]))
        if parents > 0.0:
            ratios.append(r["intake"] / parents)
        else:
            without += 1
    return {
        "median": float(np.median(ratios)) if ratios else None,
        "children_without_ratio": without,
    }


def changes_per_child(saved: Sequence[Mapping]) -> dict[str, float]:
    children = [r for r in saved if r["generation"] > 0]
    totals = Counter(m["parameter"] for r in children for m in r["mutations"])
    return {name: totals[name] / len(children) for name in ("weight", "bias", "activation")}


def same_price(names: Sequence[str]) -> bool:
    """Whether two variants share the price of a cell, so that food eaten is comparable."""
    first, second = (VARIANTS[name][1] for name in names)
    return first == second


def verify_pairing(before, after) -> tuple[str, str]:
    """Return the names of an agreed pair that starts from identical ancestors.

    Ancestors must also have eaten the same unless the variants price cells differently.
    """
    names = tuple(follows_contract(configs) for _, configs in (before, after))
    if names not in COMPARED:
        raise ValueError(f"expected one of {COMPARED}, found {names}")
    fields = ("slot", "genotype", "interpreter_genotype")
    if same_price(names):
        fields += hd._REPRODUCED
    for key, saved in before[0].items():
        first, second = (
            [
                tuple(r[k] for k in fields)
                for r in rows
                if r["generation"] == 0
            ]
            for rows in (saved, after[0][key])
        )
        if first != second:
            raise ValueError(f"generation 0 differs between the runs: {key}")
    return names


def load_leaders(leaders_dir: str | Path, evolution) -> list[dict]:
    rows = hd.load_measurements(leaders_dir)
    hd.verify_measurements(
        evolution, rows, gardens=tuple(HABITATS), late_start=LATE_START, leaders=True
    )
    verify_late_fields(rows)
    return hd.classified_bodies(rows)


def compare(
    before: str | Path,
    before_leaders: str | Path,
    after: str | Path,
    after_leaders: str | Path,
    out_dir: str | Path,
) -> dict[str, object]:
    loaded = []
    for run, leaders in ((before, before_leaders), (after, after_leaders)):
        evolution, configs, rows = hd.load_run(
            run, gardens=tuple(HABITATS), late_start=LATE_START
        )
        verify_selection(evolution)
        verify_late_fields(rows)
        loaded.append(
            (evolution, configs, hd.classified_bodies(rows), load_leaders(leaders, evolution))
        )
    names = verify_pairing(loaded[0][:2], loaded[1][:2])
    runs = dict(zip(names, loaded))

    seeds = sorted(seed for _, seed in loaded[0][0])
    summary = {}
    for name, (evolution, _, bodies, leaders) in runs.items():
        summary[name] = {}
        for seed in seeds:
            saved = evolution[(HABITAT, seed)]
            last = max(r["generation"] for r in saved)
            led = sorted(
                int(b["origin"][1:])
                for b in leaders
                if b["seed"] == seed and b["strategy"] == "moving_travel"
            )
            summary[name][seed] = {
                "final_median_intake": float(
                    np.median([r["intake"] for r in saved if r["generation"] == last])
                ),
                "final_swimmers": sum(
                    b["strategy"] == "moving_travel"
                    for b in bodies
                    if b["seed"] == seed and b["origin"] == HABITAT
                ),
                "generations_led_by_swimmer": led,
                "longest_led_run": longest_run(led),
                "offspring_ratio": offspring_ratio(saved),
                "changes_per_child": changes_per_child(saved),
            }
    report = {
        "schema_version": 1,
        "intake": judge_intake(
            *([summary[n][s]["final_median_intake"] for s in seeds] for n in names)
        )
        if same_price(names)
        else "not_comparable",
        **summary,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cppn_runner._write_json(out / "comparison.json", report)
    _plot_comparison(runs, summary, seeds, out / "comparison.png")
    return report


def _plot_comparison(runs, summary, seeds, path: Path) -> None:
    columns = min(3, len(seeds))
    lines = -(-len(seeds) // columns)
    fig, axes = plt.subplots(
        lines, columns, figsize=(5 * columns, 3.4 * lines), squeeze=False, layout="constrained"
    )
    for ax, seed in zip(axes.flat, seeds):
        for name, color in zip(runs, VARIANT_COLORS):
            saved = runs[name][0][(HABITAT, seed)]
            generations = range(max(r["generation"] for r in saved) + 1)
            eaten = [[r["intake"] for r in saved if r["generation"] == g] for g in generations]
            ax.plot([np.median(e) for e in eaten], color=color, lw=1.8, label=f"{name} median")
            ax.plot([max(e) for e in eaten], color=color, lw=0.8, ls="--", label=f"{name} best")
            led = summary[name][seed]["generations_led_by_swimmer"]
            ax.scatter(led, [max(eaten[g]) for g in led], color=color, ec="#d62828", marker="*", s=90, zorder=3)
        ax.set(title=f"seed {seed}", xlabel="generation", ylabel="food eaten")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(" and ".join(runs) + "; stars: generations led by a swimmer")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "run", "analyze", "leaders", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name in ("analyze", "leaders"):
            command.add_argument("--run", type=Path, required=True)
        if name == "compare":
            for side in ("before", "before-leaders", "after", "after-leaders"):
                command.add_argument(f"--{side}", type=Path, required=True)
        if name in ("smoke", "run"):
            command.add_argument("--variant", choices=tuple(VARIANTS), default="standard")
        if name in ("smoke", "run", "leaders"):
            command.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        # Seed 0 was used for calibration, so this cannot leak a production result.
        run_experiment(
            args.out,
            template=replace(niche_config(seed=0, variant=args.variant), generations=2),
            seeds=(0,),
            max_workers=args.workers,
        )
    elif args.command == "run":
        run_experiment(args.out, variant=args.variant, max_workers=args.workers)
    elif args.command == "leaders":
        measure_leaders(args.run, args.out, max_workers=args.workers)
    elif args.command == "compare":
        report = compare(
            args.before, args.before_leaders, args.after, args.after_leaders, args.out
        )
        print(json.dumps(report, indent=1))
    else:
        report = analyze(args.run, args.out)
        print(json.dumps({k: report[k] for k in ("verdict", "per_seed")}, indent=1))


if __name__ == "__main__":
    main()
