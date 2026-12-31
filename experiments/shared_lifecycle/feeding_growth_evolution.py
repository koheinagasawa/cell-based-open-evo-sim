"""Select seed-grown bodies only by food eaten and ask whether large branched bodies spread.

One Agent grows from a seed cell in a finite food patch with birth-time 2D adhesion.
Shape, cell count and adhesion never enter the ranking value. The control keeps the
same species and crossover machinery but ranks candidates by fresh random numbers.
The contract is recorded in doc\\SharedLifecycleContract_ja.md.

Usage:
  python -m experiments.shared_lifecycle.feeding_growth_evolution smoke --out DIR
  python -m experiments.shared_lifecycle.feeding_growth_evolution run --out DIR
  python -m experiments.shared_lifecycle.feeding_growth_evolution analyze --suite DIR --out DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation import arena_common as ac  # noqa: E402
from experiments.cppn_diagnostic import runner as cppn_runner  # noqa: E402
from simulation.bending_organism import AdhesionConfig  # noqa: E402
from simulation.cppn import (  # noqa: E402
    CompatibilityConfig,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome  # noqa: E402
from simulation.physics.inertial import InertialPhysicsConfig, PhysicsFailure  # noqa: E402
from simulation.shared_lifecycle import (  # noqa: E402
    DeathConfig,
    EnergyCostConfig,
    ResourceGrid,
    ResourceGridConfig,
    SharedLifecycleWorld,
)
from visualization.body_drawing import (  # noqa: E402
    Body,
    bond_neighbors,
    connected_pieces,
    draw_body,
)

CONDITIONS = ("intake_ranking", "random_ranking")
SEEDS = (100, 101, 102)
LARGE_BODY_CELLS = 30
REQUIRED_COUNT = 12
_INPUT_SIZE = 22
_OUTPUT_SIZE = 15
_OUTPUT_IDS = tuple(range(_INPUT_SIZE, _INPUT_SIZE + _OUTPUT_SIZE))
_CONTROL_RNG_TAG = 0x46454544
_MODULE = "experiments.shared_lifecycle.feeding_growth_evolution"
_EXTRA_SOURCES = (
    Path("experiments") / "shared_lifecycle" / "feeding_growth_evolution.py",
    Path("simulation") / "shared_lifecycle.py",
    Path("visualization") / "body_drawing.py",
)
_INT_METRICS = frozenset(
    {
        "generation",
        "evaluations",
        "cumulative_control_intervals",
        "cumulative_stage2_evals",
        "species_count",
        "eligible_count",
        "large_branched_count",
        "rod_count",
        "extinct_count",
        "cell_cap_count",
        "max_body_cells",
    }
)
_FLOAT_METRICS = ("max_intake", "median_intake", "median_body_cells")
_METRICS = (*sorted(_INT_METRICS), *_FLOAT_METRICS)


@dataclass(frozen=True)
class FeedingGrowthConfig:
    seed: int = 100
    condition: str = "intake_ranking"
    population_size: int = 24
    generations: int = 19  # inclusive last index, so 20 generations
    selected_parents: int = 8
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    control_steps: int = 120
    max_cells: int = 256
    patch_tiles: int = 15
    tile_capacity: float = 4.0
    tile_regen: float = 0.2
    max_intake_per_cell: float = 1.0
    initial_energy: float = 4.0
    energy_max: float = 8.0
    maintenance_cost: float = 0.1
    bud_cost: float = 1.0
    bond_energy_transfer_rate: float = 0.25
    rollout_timeout_seconds: float = 60.0
    trial_timeout_seconds: float = 7200.0
    suite_timeout_seconds: float = 7200.0
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 128, 1.5)
    )
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")


def default_interpreter() -> InterpreterGenome:
    return InterpreterGenome.default(raw_size=_OUTPUT_SIZE, include_reproduce=True)


def initial_population(
    config: FeedingGrowthConfig,
) -> tuple[list[NEATGenome], InnovationTracker]:
    """Unselected genomes that depend on the seed but not on the condition."""
    scaffold = ac._seed_uniform_scaffold(
        config.seed,
        input_size=_INPUT_SIZE,
        output_ids=_OUTPUT_IDS,
        initial_edge_count=100,
        min_edges_per_output=6,
    )
    tracker = InnovationTracker(_INPUT_SIZE, _OUTPUT_SIZE, _OUTPUT_IDS)
    genomes = [
        ac._initial_uniform_genome(
            cppn_runner._rng([config.seed, 0, slot, 0]),
            scaffold,
            tracker,
            input_size=_INPUT_SIZE,
            output_ids=_OUTPUT_IDS,
            weight_init_scale=1.5,
            bias_init_scale=1.0,
        )
        for slot in range(config.population_size)
    ]
    return genomes, tracker


# --- One body in the food patch ---------------------------------------------


def _body_record(snapshot: Mapping[str, object]) -> dict[str, object]:
    adhesion = {tuple(pair) for pair in snapshot["adhesion_bonds"]}
    return {
        "ids": [c["id"] for c in snapshot["cells"]],  # already in birth order
        "positions": [c["position"] for c in snapshot["cells"]],
        "bonds": [[a, b, (a, b) in adhesion] for a, b in snapshot["bonds"]],
    }


def _body(record: Mapping[str, object]) -> Body:
    return Body(
        list(record["ids"]),
        list(record["positions"]),
        [0] * len(record["ids"]),
        [(a, b) for a, b, _ in record["bonds"]],
    )


def shape_metrics(record: Mapping[str, object]) -> dict[str, object]:
    """Describe the largest connected piece; fragments are never summed."""
    pieces = connected_pieces(_body(record))
    if not pieces:
        return {
            "agent_cells": 0,
            "body_cells": 0,
            "pieces": 0,
            "branch_cells": 0,
            "adhesion_bonds": 0,
            "width_over_length": None,
            "is_rod": False,
            "is_large_branched": False,
        }
    piece = pieces[0]
    n = len(piece.ids)
    members = set(piece.ids)
    lineage = [(a, b) for a, b, adhesive in record["bonds"] if not adhesive and a in members]
    adhesion = sum(1 for a, _, adhesive in record["bonds"] if adhesive and a in members)
    degrees = bond_neighbors(Body(piece.ids, piece.positions, piece.profiles, lineage))
    branch_cells = sum(len(others) >= 3 for others in degrees.values())
    ratio = None
    if n >= 3:
        spread = np.linalg.eigvalsh(np.cov(np.asarray(piece.positions).T))
        ratio = float(math.sqrt(max(spread[0], 0.0) / spread[1]))
    return {
        "agent_cells": len(record["ids"]),
        "body_cells": n,
        "pieces": len(pieces),
        "branch_cells": branch_cells,
        "adhesion_bonds": adhesion,
        "width_over_length": ratio,
        "is_rod": n >= 8 and branch_cells == 0 and 100 * adhesion <= 15 * n,
        "is_large_branched": n >= LARGE_BODY_CELLS and branch_cells >= 1,
    }


@dataclass(frozen=True)
class LateProbe:
    """Observe a grown body from ``start`` on, optionally with its motion stopped."""

    start: int = 200
    window: int = 50
    stop_motion: bool = False


def chained_translation(
    records: Sequence[Mapping[str, object]],
) -> tuple[float | None, int, int]:
    """Return (length, measured windows, windows without a common cell).

    Each window averages the displacement of cells that belong to the largest
    piece at its start and still live at its end. Growth, death and complete
    rotation therefore add nothing. Without any measured window the length is None.
    """
    total, measured, empty = np.zeros(2), 0, 0
    for before, after in zip(records, records[1:]):
        pieces = connected_pieces(_body(before))
        end = dict(zip(after["ids"], after["positions"]))
        piece = pieces[0] if pieces else Body([], [], [], [])
        moves = [
            np.subtract(end[cid], start)
            for cid, start in zip(piece.ids, piece.positions)
            if cid in end
        ]
        if moves:
            total += np.mean(moves, axis=0)
            measured += 1
        else:
            empty += 1
    return (float(np.hypot(*total)) if measured else None), measured, empty


def left_patch(records: Sequence[Mapping[str, object]], grid: ResourceGrid) -> bool:
    """Whether every cell of a living body was outside the food patch in some record."""
    return any(
        bool(r["positions"]) and all(grid.tile_index(p) is None for p in r["positions"])
        for r in records
    )


def _late_summary(probe, records, at_start, balance, events, grid) -> dict[str, object]:
    reached = at_start is not None

    def since_start(name: str) -> float | None:
        return float(balance[name]) - float(at_start[name]) if reached else None

    length, measured, empty = chained_translation(records)
    births = sum(
        e["event"] == "bud" and e["status"] == "born" and e["control_interval"] >= probe.start
        for e in events
    )
    return {
        "start": probe.start,
        "stop_motion": probe.stop_motion,
        "intake": since_start("intake"),
        "maintenance": since_start("maintenance_due"),
        "births": births if reached else None,
        "translation": length,
        "windows": measured,
        "empty_windows": empty,
        "outside": left_patch(records, grid),
    }


def grow_in_tank(
    genome: CPPNGenome,
    config: FeedingGrowthConfig,
    *,
    interpreter: InterpreterGenome | None = None,
    deadline: float | None = None,
    frames: list[dict[str, object]] | None = None,
    frame_stride: int = 1,
    probe: LateProbe | None = None,
) -> dict[str, object]:
    """Grow one body and return compact final geometry; ``deadline`` is monotonic.

    Frames with a stride above one also keep the food map. A probe adds a ``late``
    entry and leaves every other result unchanged unless it stops motion. A network
    whose State diverges is ineligible, like a body that breaks physically.
    """
    world = SharedLifecycleWorld(
        genome,
        seed=0,
        physics_dt=0.005,
        physics_config=InertialPhysicsConfig(
            dt=0.005,
            drag=0.2,
            spring_stiffness=10.0,
            repulsion_stiffness=200.0,
            max_strain=0.2,
            max_cells=config.max_cells,
            max_speed=15.0,
            max_distance=100.0,
            max_overlap=0.45,
            max_bond_ratio=2.2,
            bond_normal_drag=6.0,
        ),
        tissue_bending=True,
        homogeneous_tissue=True,
        initial_energy=config.initial_energy,
        energy_max=config.energy_max,
        max_cells=config.max_cells,
        max_control_intervals=config.control_steps,
        resource_config=ResourceGridConfig(
            width=config.patch_tiles,
            height=config.patch_tiles,
            cell_size=1.0,
            capacity=config.tile_capacity,
            regen_per_interval=config.tile_regen,
            max_intake_per_cell=config.max_intake_per_cell,
            initial_fill=1.0,
        ),
        cost_config=EnergyCostConfig(
            maintenance_cost=config.maintenance_cost,
            bud_cost=config.bud_cost,
            # Unreachable by construction: descendants are created outside World.
            reproduce_min_energy=1000.0 * config.energy_max,
        ),
        death_config=DeathConfig(kill_at_zero_energy=True),
        bond_energy_transfer_rate=config.bond_energy_transfer_rate,
        environment_sensing=True,
        interpreter_genome=default_interpreter() if interpreter is None else interpreter,
        adhesion_config=AdhesionConfig(adhesion_radius=1.25, max_bond_degree=4),
    )
    status, reason, peak = "eligible", None, len(world.cells)
    late_records: list[dict[str, object]] = []
    at_start: Mapping[str, float] | None = None
    try:
        for _ in range(config.control_steps):
            world.step(deadline=deadline)
            peak = max(peak, len(world.cells))
            snapshot = world.last_completed_snapshot
            if frames is not None and world.time % frame_stride == 0:
                frame = {**_body_record(snapshot), "interval": world.time}
                if frame_stride > 1:
                    frame["food"] = snapshot["resources"]["amounts"]
                frames.append(frame)
            if probe is not None and world.time >= probe.start and not world.extinct:
                if (world.time - probe.start) % probe.window == 0:
                    late_records.append(_body_record(snapshot))
                if world.time == probe.start:
                    at_start = dict(snapshot["cumulative_balance"])
                    if probe.stop_motion:
                        world.drive_off = True
            if world.extinct:
                break
    except PhysicsFailure as exc:
        if exc.reason not in ac.INELIGIBLE_PHYSICS_REASONS:
            raise
        status, reason = "ineligible", exc.reason
    except FloatingPointError:
        status, reason = "ineligible", "non_finite_state"
    snapshot = world.last_completed_snapshot
    body = _body_record(snapshot)
    intake = float(snapshot["cumulative_balance"]["intake"])
    result = {
        "status": status,
        "reason": reason,
        "intake": intake,
        "completed_intervals": int(snapshot["time"]),
        "extinct": not body["ids"],
        "peak_cells": peak,
        "body": body,
        "shape": shape_metrics(body),
    }
    if probe is not None:
        result["late"] = _late_summary(
            probe,
            late_records,
            at_start,
            snapshot["cumulative_balance"],
            world.events,
            world.resource_grid,
        )
    return result


# --- Selection trial --------------------------------------------------------


def ranking_value(
    evaluation: Mapping[str, object], config: FeedingGrowthConfig, index: int
) -> float | None:
    if evaluation["status"] != "eligible":
        return None
    if config.condition == "intake_ranking":
        return float(evaluation["intake"])
    return float(cppn_runner._rng([config.seed, index, _CONTROL_RNG_TAG]).random())


def generation_metrics(rows: Sequence[Mapping[str, object]], max_cells: int) -> dict[str, object]:
    """Aggregate one generation from saved per-candidate data only."""
    shapes = [r["shape"] for r in rows]
    intakes = [float(r["intake"]) for r in rows]
    cells = [int(s["body_cells"]) for s in shapes]
    return {
        "eligible_count": sum(r["status"] == "eligible" for r in rows),
        "large_branched_count": sum(bool(s["is_large_branched"]) for s in shapes),
        "rod_count": sum(bool(s["is_rod"]) for s in shapes),
        "extinct_count": sum(bool(r["extinct"]) for r in rows),
        "cell_cap_count": sum(r["peak_cells"] >= max_cells for r in rows),
        "max_body_cells": max(cells),
        "max_intake": max(intakes),
        "median_intake": float(np.median(intakes)),
        "median_body_cells": float(np.median(cells)),
    }


def run_trial(config: FeedingGrowthConfig, out_dir: str | Path) -> Path:
    deadline = time.perf_counter() + config.trial_timeout_seconds
    evaluated = 0

    def evaluate(genome, slot_genome, stage, trial_deadline):
        nonlocal evaluated
        budget = min(config.rollout_timeout_seconds, cppn_runner._remaining(trial_deadline))
        result = grow_in_tank(
            genome.to_cppn(),
            config,
            interpreter=slot_genome,
            deadline=time.monotonic() + budget,
        )
        result["training_score"] = ranking_value(result, config, evaluated)
        result["control_intervals"] = config.control_steps
        evaluated += 1
        return result

    def summarize(generation, stage, completed, intervals, stage2, pending, current, species):
        metrics = generation_metrics([r["evaluation"] for r in pending], config.max_cells)
        if metrics["eligible_count"] < 2:
            raise ac.LocomotionSelectionFailure("fewer_than_two_eligible")
        return {
            "generation": generation,
            "evaluations": completed,
            "cumulative_control_intervals": intervals,
            "cumulative_stage2_evals": stage2,
            "species_count": species,
            **metrics,
        }

    return ac.run_neat_curriculum_trial(
        out_dir=out_dir,
        seed=config.seed,
        population_size=config.population_size,
        generations=config.generations,
        selected_parents=config.selected_parents,
        crossover_prob=config.crossover_prob,
        interspecies_mate_prob=config.interspecies_mate_prob,
        slot_mutation_prob=0.0,
        mutation=config.mutation,
        structural=config.structural,
        compatibility=config.compatibility,
        stage2_start_gen=0,
        build_initial_population=lambda: initial_population(config),
        evaluate_candidate=evaluate,
        metric_names=_METRICS,
        int_metric_names=_INT_METRICS,
        stage2_only_metric_names=frozenset(),
        summarize_generation=summarize,
        config_doc={"schema_version": 1, "config": asdict(config)},
        provenance=ac.build_arena_provenance(deadline, extra_source_paths=_EXTRA_SOURCES),
        trial_timeout_seconds=config.trial_timeout_seconds,
        stage2_label="feeding_growth",
        initial_interpreter=default_interpreter(),
    )


def run_suite(
    suite_dir: str | Path,
    *,
    template: FeedingGrowthConfig | None = None,
    seeds: Sequence[int] = SEEDS,
    max_workers: int = 6,
    require_physics_backend: str | None = "numba",
) -> Path:
    root = Path(suite_dir)
    base = FeedingGrowthConfig() if template is None else template
    tasks = [
        ac.SuiteTrialTask(
            label=f"{condition}/seed_{seed}",
            out_dir=root / condition / f"seed_{seed}",
            config=replace(base, seed=seed, condition=condition),
            template_trial_timeout=base.trial_timeout_seconds,
        )
        for seed in seeds
        for condition in CONDITIONS
    ]
    approved = base == FeedingGrowthConfig() and tuple(seeds) == SEEDS
    return ac.execute_arena_suite(
        root,
        tasks=tasks,
        worker_module=_MODULE,
        worker_func="run_trial",
        template_dict=asdict(base),
        seeds=seeds,
        conditions=CONDITIONS,
        replicates=("first",),
        suite_role="production",
        approved_budget=approved,
        suite_timeout_seconds=base.suite_timeout_seconds,
        max_workers=max_workers,
        extra_source_paths=_EXTRA_SOURCES,
        require_physics_backend=require_physics_backend,
    )


# --- Analysis from saved candidates -----------------------------------------


def _config_from(trial: Path) -> FeedingGrowthConfig:
    raw = dict(ac._read_json(trial / "config.json")["config"])
    raw["mutation"] = MutationConfig(**raw["mutation"])
    raw["structural"] = StructuralMutationConfig(**raw["structural"])
    raw["compatibility"] = CompatibilityConfig(**raw["compatibility"])
    return FeedingGrowthConfig(**raw)


def load_suite(suite_dir: str | Path) -> dict[tuple[str, int], list[dict]]:
    root = Path(suite_dir)
    manifest = ac._read_json(root / "suite.json")
    if manifest["status"] != "trials_completed":
        raise ValueError(f"suite is not complete: {manifest['status']}")
    trials = {}
    for condition in manifest["conditions"]:
        for seed in manifest["seeds"]:
            path = root / condition / f"seed_{seed}" / "candidates.jsonl"
            with path.open(encoding="utf-8") as stream:
                trials[(condition, int(seed))] = [json.loads(line) for line in stream]
    return trials


def verify_candidates(rows: Sequence[Mapping[str, object]]) -> int:
    for row in rows:
        if shape_metrics(row["body"]) != row["shape"]:
            raise ValueError(f"saved shape metrics disagree with the body: {row['candidate_id']}")
    return len(rows)


def _verify_metrics(trial: Path, rows: Sequence[Mapping], config: FeedingGrowthConfig) -> None:
    saved = ac._read_csv(trial / "metrics.csv")
    if len(rows) != config.population_size * (config.generations + 1):
        raise ValueError(f"unexpected candidate count in {trial}: {len(rows)}")
    for generation, line in enumerate(saved):
        members = [r for r in rows if r["generation"] == generation]
        for name, value in generation_metrics(members, config.max_cells).items():
            if float(line[name]) != float(value):
                raise ValueError(f"{trial} generation {generation}: {name} disagrees")


def judge(rows: Sequence[Mapping[str, int]]) -> str:
    """Apply the predeclared rule to large-branched counts out of 24."""
    if len(rows) != len(SEEDS):
        return "indeterminate"
    increased = sum(
        r["final"] >= REQUIRED_COUNT and r["final"] > max(r["generation0"], r["control_final"])
        for r in rows
    )
    if increased >= 2:
        return "increased"
    if sum(r["final"] <= r["control_final"] for r in rows) >= 2:
        return "no_advantage_over_control"
    return "neither_criterion_met"


def analyze_suite(suite_dir: str | Path, out_dir: str | Path) -> dict[str, object]:
    root, out = Path(suite_dir), Path(out_dir)
    trials = load_suite(root)
    seeds = sorted({seed for _, seed in trials})
    configs, verified = {}, 0
    for (condition, seed), rows in trials.items():
        trial = root / condition / f"seed_{seed}"
        configs[(condition, seed)] = _config_from(trial)
        verified += verify_candidates(rows)
        _verify_metrics(trial, rows, configs[(condition, seed)])
    for seed in seeds:
        first, second = (
            [r for r in trials[(c, seed)] if r["generation"] == 0] for c in CONDITIONS
        )
        for a, b in zip(first, second, strict=True):
            for key in ("genotype", "interpreter_genotype", "status", "intake", "body"):
                if a[key] != b[key]:
                    raise ValueError(f"generation 0 differs between conditions: seed {seed} {key}")

    out.mkdir(parents=True, exist_ok=False)
    last = {key: configs[key].generations for key in trials}

    def count(condition: str, seed: int, generation: int) -> int:
        return sum(
            bool(r["shape"]["is_large_branched"])
            for r in trials[(condition, seed)]
            if r["generation"] == generation
        )

    per_seed = [
        {
            "seed": seed,
            "generation0": count("intake_ranking", seed, 0),
            "final": count("intake_ranking", seed, last[("intake_ranking", seed)]),
            "control_final": count("random_ranking", seed, last[("random_ranking", seed)]),
        }
        for seed in seeds
    ]
    replays, films = [], []
    for (condition, seed), rows in trials.items():
        key = (condition, seed)
        final = [r for r in rows if r["generation"] == last[key] and r["status"] == "eligible"]
        best = max(final, key=lambda r: (r["intake"], -r["slot"]))
        frames: list[dict[str, object]] = []
        again = grow_in_tank(
            NEATGenome.from_dict(best["genotype"]).to_cppn(),
            configs[key],
            interpreter=InterpreterGenome.from_dict(best["interpreter_genotype"]),
            deadline=time.monotonic() + configs[key].rollout_timeout_seconds,
            frames=frames,
        )
        matches = all(again[k] == best[k] for k in ("status", "intake", "body", "shape"))
        replays.append(
            {
                "condition": condition,
                "seed": seed,
                "candidate_id": best["candidate_id"],
                "intake": best["intake"],
                "shape": best["shape"],
                "replay_matches": matches,
            }
        )
        if not matches:
            raise ValueError(f"replay differs for {condition} seed {seed} {best['candidate_id']}")
        if condition == "intake_ranking":
            films.append((f"seed {seed} {best['candidate_id']}", frames))

    report = {
        "schema_version": 1,
        "verdict": judge(per_seed),
        "large_branched_counts": per_seed,
        "candidates_verified": verified,
        "replays": replays,
        "ineligible": {
            f"{c}/seed_{s}": sum(r["status"] != "eligible" for r in rows)
            for (c, s), rows in trials.items()
        },
    }
    _plot_progress(trials, configs, out / "progress.png")
    for condition in CONDITIONS:
        _plot_final_bodies(trials, last, condition, seeds, out / f"final_bodies_{condition}.png")
    _animate_growth(films, configs[("intake_ranking", seeds[0])], out / "growth.gif")
    cppn_runner._write_json(out / "analysis.json", report)
    return report


# --- Figures ----------------------------------------------------------------


def _panel(ax, half: float, center: Sequence[float] = (0.0, 0.0)) -> None:
    x, y = center
    ax.set(xlim=(x - half, x + half), ylim=(y - half, y + half), aspect="equal", xticks=[], yticks=[])


def _plot_progress(trials, configs, path: Path) -> None:
    names = ("large_branched_count", "median_body_cells", "median_intake", "rod_count")
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6), layout="constrained")
    for (condition, seed), rows in trials.items():
        config = configs[(condition, seed)]
        series = [
            generation_metrics([r for r in rows if r["generation"] == g], config.max_cells)
            for g in range(config.generations + 1)
        ]
        color = "#2a9d8f" if condition == "intake_ranking" else "#999999"
        for ax, name in zip(axes, names):
            ax.plot([s[name] for s in series], color=color, lw=1.4)
    for ax, name in zip(axes, names):
        ax.set(title=name, xlabel="generation")
    axes[0].axhline(REQUIRED_COUNT, color="k", lw=0.8, ls=":")
    fig.suptitle("green: ranked by intake, grey: random ranking (one line per seed)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_final_bodies(trials, last, condition: str, seeds, path: Path) -> None:
    rows = [
        r
        for seed in seeds
        for r in sorted(
            (r for r in trials[(condition, seed)] if r["generation"] == last[(condition, seed)]),
            key=lambda r: -r["intake"],
        )
    ]
    title = (
        f"{condition}: every final-generation body, seeds {list(seeds)} in order, "
        "sorted by intake within a seed; one shared scale"
    )
    plot_bodies(rows, title, path)


def plot_bodies(
    rows: Sequence[Mapping[str, object]],
    title: str,
    path: Path,
    *,
    colors: Sequence[str] | None = None,
) -> None:
    """Draw every body at one shared scale, 12 per line."""
    columns = 12
    bodies = [_body(r["body"]) for r in rows]
    half = 1.0 + max(
        (float(np.ptp(np.asarray(b.positions), axis=0).max()) / 2 for b in bodies if b.ids),
        default=0.0,
    )
    count = math.ceil(len(rows) / columns)
    fig, axes = plt.subplots(
        count, columns, figsize=(columns * 1.5, count * 1.75 + 0.5), squeeze=False, layout="constrained"
    )
    for ax in axes.flat:
        ax.axis("off")
    for k, (ax, row, body) in enumerate(zip(axes.flat, rows, bodies)):
        ax.axis("on")
        if body.ids:
            low, high = np.min(body.positions, axis=0), np.max(body.positions, axis=0)
            shifted = (np.asarray(body.positions) - (low + high) / 2).tolist()
            draw_body(
                ax,
                replace(body, positions=shifted),
                line_width=0.5,
                center=False,
                color=None if colors is None else colors[k],
            )
        else:
            ax.text(0, 0, "extinct", ha="center", va="center", fontsize=8)
        _panel(ax, half)
        label = f"{row['candidate_id']} {row['shape']['body_cells']}c"
        ax.set_title(label if row["reason"] is None else f"{label}\n{row['reason']}", fontsize=7)
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _animate_growth(films, config: FeedingGrowthConfig, path: Path, *, zoom: bool = False) -> None:
    """Animate every film at one shared scale; ``zoom`` frames only where the bodies went."""
    edge = config.patch_tiles / 2
    half = 1.0 + max(
        [edge]
        + [abs(v) for _, frames in films for f in frames for p in f["positions"] for v in p]
    )
    centers = [(0.0, 0.0)] * len(films)
    if zoom:
        boxes = []
        for _, frames in films:
            points = np.array([p for f in frames for p in f["positions"]])
            boxes.append((points.min(axis=0), points.max(axis=0)))
        centers = [tuple((low + high) / 2) for low, high in boxes]
        half = 2.0 + max(float(np.max(high - low)) / 2 for low, high in boxes)
    columns = min(3, len(films))
    lines = math.ceil(len(films) / columns)
    fig, axes = plt.subplots(
        lines, columns, figsize=(4 * columns, 4.3 * lines), squeeze=False
    )
    length = max(len(frames) for _, frames in films)

    def update(k: int):
        for ax, (label, frames), middle in zip(axes.flat, films, centers):
            ax.clear()
            frame = frames[min(k, len(frames) - 1)]
            if "food" in frame:
                ax.imshow(
                    frame["food"],
                    origin="lower",
                    extent=(-edge, edge, -edge, edge),
                    cmap="YlGn",
                    vmin=0,
                    vmax=config.tile_capacity,
                )
            else:
                ax.add_patch(
                    plt.Rectangle((-edge, -edge), 2 * edge, 2 * edge, fc="#eef7e6", ec="#9bc27a")
                )
            color = "#c1121f" if "food" in frame else None
            draw_body(ax, _body(frame), line_width=0.5, center=False, color=color)
            _panel(ax, half, middle)
            ax.set_title(
                f"{label}\nt={frame['interval']} cells={len(frame['ids'])}", fontsize=9
            )

    steps = range(0, length, max(1, length // 60))
    animation.FuncAnimation(fig, update, frames=steps).save(
        path, writer=animation.PillowWriter(fps=10), dpi=75
    )
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "run", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name == "run":
            command.add_argument("--workers", type=int, default=6)
        if name == "analyze":
            command.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        # Seed 0 was used for calibration, so this cannot leak a production result.
        run_trial(FeedingGrowthConfig(seed=0, generations=2), args.out)
    elif args.command == "run":
        run_suite(args.out, max_workers=args.workers)
    else:
        report = analyze_suite(args.suite, args.out)
        print(json.dumps({k: report[k] for k in ("verdict", "large_branched_counts")}, indent=1))


if __name__ == "__main__":
    main()
