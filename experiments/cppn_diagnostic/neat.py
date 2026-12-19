"""Step 1-A NEAT CPPN composite 2D pattern diagnostic, suite runner, and comparator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from itertools import product
from numbers import Integral, Real
from operator import attrgetter
from pathlib import Path
from typing import Literal

import numpy as np

from experiments.common.metrics import write_metrics_csv_npz
from experiments.cppn_diagnostic import runner
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    NodeGene,
    SpeciationResult,
    StructuralMutationConfig,
    crossover,
    speciate,
)

Condition = Literal["neat_full", "neat_asexual", "neat_global"]
CONDITIONS: tuple[Condition, ...] = ("neat_full", "neat_asexual", "neat_global")
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
REPLICATES: tuple[str, ...] = ("first", "repeat")
GRID_INPUTS: tuple[tuple[float, float], ...] = tuple(
    product((-1.0, -0.5, 0.0, 0.5, 1.0), repeat=2)
)


def _target_pair(x: float, y: float) -> tuple[float, float]:
    t0 = math.exp(-3.0 * ((x - 0.35) ** 2 + (y + 0.25) ** 2)) - 0.5 * math.exp(
        -2.0 * (x * x + y * y)
    )
    t1 = math.sin(math.pi * x) * math.cos(math.pi * y) + 0.5 * math.sin(
        math.pi * (x + y)
    )
    return (t0, t1)


GRID_TARGETS: tuple[tuple[float, float], ...] = tuple(
    _target_pair(x, y) for x, y in GRID_INPUTS
)
_TARGET_ARRAY = np.asarray(GRID_TARGETS, dtype=np.float64)
_INITIAL_NODE_IDS = (2, 3, 4, 5, 6, 7)
_OUTPUT_IDS = (6, 7)
_METRIC_NAMES = (
    "generation",
    "evaluations",
    "min_error",
    "median_error",
    "species_count",
    "mean_hidden",
    "mean_enabled_connections",
)
_SUITE_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    ArithmeticError,
    TimeoutError,
    OSError,
    subprocess.SubprocessError,
    ImportError,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class NEATDiagnosticConfig:
    seed: int = 0
    condition: Condition = "neat_full"
    population_size: int = 24
    generations: int = 25
    selected_parents: int = 8
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    timeout_seconds: float = 15.0
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.10, 0.15, 12, 32, 1.0)
    )
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)

    def __post_init__(self) -> None:
        for name in ("seed", "population_size", "generations", "selected_parents"):
            val = getattr(self, name)
            minimum = 0 if name in ("seed", "generations") else 1
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if self.selected_parents > self.population_size:
            raise ValueError("selected_parents must not exceed population_size")
        if not isinstance(self.condition, str) or self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        for prob_name in ("crossover_prob", "interspecies_mate_prob"):
            raw_p = getattr(self, prob_name)
            if not isinstance(raw_p, Real) or isinstance(raw_p, bool):
                raise ValueError(f"{prob_name} must be a real number in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{prob_name} must be in [0, 1]")
            object.__setattr__(self, prob_name, p_val)
        eff_cross = 0.0 if self.condition == "neat_asexual" else self.crossover_prob
        if eff_cross > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        if not isinstance(self.timeout_seconds, Real) or isinstance(
            self.timeout_seconds, bool
        ):
            raise ValueError("timeout_seconds must be a positive finite real number")
        timeout = float(self.timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("timeout_seconds must be positive and finite")
        object.__setattr__(self, "timeout_seconds", timeout)
        if not isinstance(self.mutation, MutationConfig):
            raise ValueError("mutation must be a MutationConfig")
        if not isinstance(self.structural, StructuralMutationConfig):
            raise ValueError("structural must be a StructuralMutationConfig")
        if not isinstance(self.compatibility, CompatibilityConfig):
            raise ValueError("compatibility must be a CompatibilityConfig")
        if self.structural.max_hidden < 4 or self.structural.max_connections < 16:
            raise ValueError(
                "structural limits must accommodate the 4-hidden, 16-edge initial topology"
            )


@dataclass(frozen=True)
class EvaluatedCandidate:
    candidate_id: str
    slot: int
    genome: NEATGenome
    error: float
    species_id: int


def evaluate_composite_pattern(genome: NEATGenome) -> float:
    """Evaluate all 25 grid points on both outputs; non-finite values raise FloatingPointError."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if genome.input_size != 2 or genome.output_size != 2:
        raise ValueError("composite 2D diagnostic requires 2 inputs and 2 outputs")
    predictions = np.array([genome.activate(point) for point in GRID_INPUTS], dtype=np.float64)
    if predictions.shape != (25, 2) or not np.isfinite(predictions).all():
        raise FloatingPointError("non-finite CPPN prediction on composite 2D grid")
    with np.errstate(over="raise", invalid="raise"):
        diff = predictions - _TARGET_ARRAY
        squared = np.square(diff)
        error = float(np.mean(squared))
    if not math.isfinite(error):
        raise FloatingPointError("non-finite composite diagnostic MSE")
    return error


def select_parent_pool(
    population: Sequence[EvaluatedCandidate], limit: int, *, speciated: bool
) -> list[EvaluatedCandidate]:
    """Select `limit` parents globally or by P4-03-style species rank round-robin."""
    if not 1 <= limit <= len(population):
        raise ValueError("parent pool size must be between 1 and the population size")
    by_score = attrgetter("error", "slot")
    ordered = sorted(population, key=by_score)
    if not speciated:
        return ordered[:limit]

    species_counts: Counter[int] = Counter()
    ranked: list[tuple[int, int]] = []
    for index, candidate in enumerate(ordered):
        species_counts[candidate.species_id] += 1
        ranked.append((species_counts[candidate.species_id], index))
    chosen = [ordered[index] for _, index in sorted(ranked)[:limit]]
    return sorted(chosen, key=by_score)


def update_species_representatives(
    population: Sequence[EvaluatedCandidate], species_result: SpeciationResult
) -> tuple[tuple[int, NEATGenome], ...]:
    """Choose the lowest-(error, slot) member of each surviving species as next representative."""
    reps: list[tuple[int, NEATGenome]] = []
    for sp in sorted(species_result.species, key=attrgetter("species_id")):
        best_member = min(
            (population[idx] for idx in sp.member_indices),
            key=attrgetter("error", "slot"),
        )
        reps.append((sp.species_id, best_member.genome))
    return tuple(reps)


def _initial_neat_genome(
    rng: np.random.Generator, tracker: InnovationTracker
) -> NEATGenome:
    nodes = [
        NodeGene(
            node_id,
            "tanh" if node_id < 6 else "identity",
            float(rng.uniform(-1.0, 1.0)),
        )
        for node_id in _INITIAL_NODE_IDS
    ]
    endpoints = [
        (source, target) for source in range(2) for target in range(2, 6)
    ] + [(source, target) for source in range(2, 6) for target in _OUTPUT_IDS]
    connections = [
        ConnectionGene(source, target, float(rng.uniform(-1.0, 1.0)))
        for source, target in endpoints
    ]
    cppn = CPPNGenome(2, 2, nodes, connections, _OUTPUT_IDS)
    return NEATGenome.from_cppn(cppn, tracker)


def _provenance(deadline: float) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        Path("experiments") / "cppn_diagnostic" / "neat.py",
        Path("experiments") / "cppn_diagnostic" / "runner.py",
        Path("simulation") / "cppn.py",
        Path("experiments") / "common" / "metrics.py",
    )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-pager", *args],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=runner._remaining(deadline),
        ).stdout

    sources = []
    for relative in source_paths:
        content = (root / relative).read_text(encoding="utf-8")
        sources.append(
            {
                "path": str(relative),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    return {
        "git_revision": git("rev-parse", "HEAD").strip(),
        "git_status": git("status", "--short"),
        "git_diff": git("diff", "HEAD", "--", *(str(path) for path in source_paths)),
        "sources": sources,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "argv": sys.argv,
    }


def _write_metrics(
    out_dir: Path,
    rows: list[tuple[int, int, float, float, int, float, float]],
) -> None:
    int_cols = {"generation", "evaluations", "species_count"}
    arrays = {
        name: np.asarray(
            [row[index] for row in rows],
            dtype=np.int64 if name in int_cols else np.float64,
        )
        for index, name in enumerate(_METRIC_NAMES)
    }
    write_metrics_csv_npz(out_dir, arrays, header=_METRIC_NAMES)


def _config_from_dict(data: dict[str, object]) -> NEATDiagnosticConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))
    structural = StructuralMutationConfig(**raw.pop("structural"))
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))
    return NEATDiagnosticConfig(
        **raw,
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def run_neat_diagnostic(config: NEATDiagnosticConfig, out_dir: str | Path) -> Path:
    """Run one bounded NEAT composite-pattern trial with an isolated InnovationTracker."""
    if not isinstance(config, NEATDiagnosticConfig):
        raise ValueError("config must be a NEATDiagnosticConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.timeout_seconds
    status: dict[str, object] = {
        "status": "running",
        "completed_evaluations": 0,
        "completed_input_evaluations": 0,
        "last_completed_generation": None,
        "active_candidate": None,
        "failure": None,
        "elapsed_seconds": 0.0,
    }
    runner._write_json(out / "status.json", status)

    speciated = config.condition in ("neat_full", "neat_asexual")
    eff_crossover_prob = (
        0.0 if config.condition == "neat_asexual" else config.crossover_prob
    )
    planned = config.population_size * (config.generations + 1)

    try:
        runner._remaining(deadline)
        runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_composite_2d_diagnostic",
                "config": asdict(config),
                "effective_crossover_prob": eff_crossover_prob,
                "selection_uses_species": speciated,
                "max_connections_counts": "enabled",
                "inputs": [list(pt) for pt in GRID_INPUTS],
                "targets": [list(tg) for tg in GRID_TARGETS],
                "rng": {
                    "algorithm": "PCG64",
                    "seed_words": ["root_seed", "generation", "slot", "purpose"],
                    "purposes": {
                        "initialization": 0,
                        "parent_selection": 1,
                        "crossover": 2,
                        "mutation": 3,
                        "structure": 4,
                    },
                },
                "planned_evaluations": planned,
                "planned_input_evaluations": planned * len(GRID_INPUTS),
            },
        )
        runner._write_json(out / "provenance.json", _provenance(deadline))

        tracker = InnovationTracker(
            2, 2, _OUTPUT_IDS, initial_node_ids=_INITIAL_NODE_IDS
        )
        representatives: tuple[tuple[int, NEATGenome], ...] = ()
        next_species_id = 0
        previous: list[EvaluatedCandidate] = []
        parent_pools: list[dict[str, object]] = []
        metrics: list[tuple[int, int, float, float, int, float, float]] = []
        species_rows: list[dict[str, object]] = []
        completed = 0

        with (out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
            for generation in range(config.generations + 1):
                pool: list[EvaluatedCandidate] = []
                if generation > 0:
                    pool = select_parent_pool(
                        previous, config.selected_parents, speciated=speciated
                    )
                    parent_pools.append(
                        {
                            "parent_generation": generation - 1,
                            "candidate_ids": [p.candidate_id for p in pool],
                            "species_ids": [p.species_id for p in pool],
                        }
                    )
                    runner._write_json(out / "parent_pools.json", parent_pools)

                pending_records: list[dict[str, object]] = []
                gen_genomes: list[NEATGenome] = []
                gen_errors: list[float] = []

                for slot in range(config.population_size):
                    cid = f"g{generation}:i{slot}"
                    status["active_candidate"] = {
                        "candidate_id": cid,
                        "generation": generation,
                        "slot": slot,
                    }
                    runner._remaining(deadline)
                    words = [config.seed, generation, slot]
                    seeds: dict[str, list[int] | None] = {
                        "initialization": None,
                        "parent_selection": None,
                        "crossover": None,
                        "mutation": None,
                        "structure": None,
                    }
                    crossover_rec: dict[str, object] | None = None
                    struct_rec: dict[str, object] | None = None

                    if generation == 0:
                        seeds["initialization"] = [*words, 0]
                        genome = _initial_neat_genome(
                            runner._rng([*words, 0]), tracker
                        )
                        mate_mode = "founder"
                        parent_ids: list[str] = []
                        mut_changes = ()
                    else:
                        seeds["parent_selection"] = [*words, 1]
                        rng_sel = runner._rng([*words, 1])
                        if eff_crossover_prob > 0.0 and rng_sel.random() < eff_crossover_prob:
                            p1 = pool[int(rng_sel.integers(len(pool)))]
                            others = [p for p in pool if p.slot != p1.slot]
                            if not speciated:
                                p2 = others[int(rng_sel.integers(len(others)))]
                                mate_mode = "global_crossover"
                            else:
                                same_sp = [
                                    p for p in others if p.species_id == p1.species_id
                                ]
                                diff_sp = [
                                    p for p in others if p.species_id != p1.species_id
                                ]
                                if same_sp and diff_sp:
                                    if rng_sel.random() < config.interspecies_mate_prob:
                                        p2 = diff_sp[
                                            int(rng_sel.integers(len(diff_sp)))
                                        ]
                                        mate_mode = "interspecies"
                                    else:
                                        p2 = same_sp[
                                            int(rng_sel.integers(len(same_sp)))
                                        ]
                                        mate_mode = "intraspecies"
                                elif not same_sp:
                                    p2 = diff_sp[int(rng_sel.integers(len(diff_sp)))]
                                    mate_mode = "interspecies_fallback"
                                else:
                                    p2 = same_sp[int(rng_sel.integers(len(same_sp)))]
                                    mate_mode = "intraspecies_only"
                            parent_ids = [p1.candidate_id, p2.candidate_id]
                            pref: Literal["first", "second", "equal"] = (
                                "first"
                                if p1.error < p2.error
                                else ("second" if p2.error < p1.error else "equal")
                            )
                            seeds["crossover"] = [*words, 2]
                            genome, crossover_rec = crossover(
                                p1.genome,
                                p2.genome,
                                runner._rng([*words, 2]),
                                preference=pref,
                                max_hidden=config.structural.max_hidden,
                                max_enabled_connections=config.structural.max_connections,
                            )
                        else:
                            p1 = pool[int(rng_sel.integers(len(pool)))]
                            parent_ids = [p1.candidate_id]
                            mate_mode = "asexual"
                            genome = p1.genome.copy()

                        seeds["mutation"] = [*words, 3]
                        genome, mut_changes = genome.mutate(
                            config.mutation, runner._rng([*words, 3])
                        )
                        seeds["structure"] = [*words, 4]
                        genome, struct_rec = genome.mutate_structure(
                            config.structural, runner._rng([*words, 4]), tracker
                        )

                    error = evaluate_composite_pattern(genome)
                    gen_genomes.append(genome)
                    gen_errors.append(error)
                    pending_records.append(
                        {
                            "candidate_id": cid,
                            "generation": generation,
                            "slot": slot,
                            "selection_used_species": speciated,
                            "mate_mode": mate_mode,
                            "parent_ids": parent_ids,
                            "rng_seeds": seeds,
                            "crossover": crossover_rec,
                            "mutations": [asdict(ch) for ch in mut_changes],
                            "structural_mutation": struct_rec,
                            "genotype": genome.to_dict(),
                            "error": error,
                        }
                    )
                    completed += 1
                    status["completed_evaluations"] = completed
                    status["completed_input_evaluations"] = completed * len(GRID_INPUTS)
                    runner._remaining(deadline)

                sp_result = speciate(
                    gen_genomes,
                    config.compatibility,
                    representatives=representatives,
                    next_species_id=next_species_id,
                )
                current: list[EvaluatedCandidate] = []
                for slot, rec in enumerate(pending_records):
                    sid = sp_result.assignments[slot]
                    ordered_rec = {
                        "candidate_id": rec["candidate_id"],
                        "generation": rec["generation"],
                        "slot": rec["slot"],
                        "species_id": sid,
                        "selection_used_species": rec["selection_used_species"],
                        "mate_mode": rec["mate_mode"],
                        "parent_ids": rec["parent_ids"],
                        "rng_seeds": rec["rng_seeds"],
                        "crossover": rec["crossover"],
                        "mutations": rec["mutations"],
                        "structural_mutation": rec["structural_mutation"],
                        "genotype": rec["genotype"],
                        "error": rec["error"],
                    }
                    stream.write(json.dumps(ordered_rec, allow_nan=False) + "\n")
                    current.append(
                        EvaluatedCandidate(
                            str(rec["candidate_id"]),
                            slot,
                            gen_genomes[slot],
                            gen_errors[slot],
                            sid,
                        )
                    )
                stream.flush()

                representatives = update_species_representatives(current, sp_result)
                next_species_id = sp_result.next_species_id

                for sp in sorted(sp_result.species, key=attrgetter("species_id")):
                    sp_errs = [current[idx].error for idx in sp.member_indices]
                    species_rows.append(
                        {
                            "generation": generation,
                            "species_id": sp.species_id,
                            "size": len(sp.member_indices),
                            "min_error": float(min(sp_errs)),
                            "median_error": float(np.median(sp_errs)),
                        }
                    )

                with np.errstate(over="raise", invalid="raise"):
                    median_err = float(np.median(gen_errors))
                    mean_hidden = float(
                        np.mean([len(g.nodes) - g.output_size for g in gen_genomes])
                    )
                    mean_enabled = float(
                        np.mean(
                            [
                                sum(1 for e in g.connections if e.enabled)
                                for g in gen_genomes
                            ]
                        )
                    )
                if not math.isfinite(median_err):
                    raise FloatingPointError("non-finite generation median")
                metrics.append(
                    (
                        generation,
                        completed,
                        float(min(gen_errors)),
                        median_err,
                        len(sp_result.species),
                        mean_hidden,
                        mean_enabled,
                    )
                )
                status["active_candidate"] = None
                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                runner._write_json(out / "status.json", status)
                previous = current

        runner._remaining(deadline)
        _write_metrics(out, metrics)
        _write_csv(out / "species_summary.csv", species_rows)
        runner._write_json(out / "parent_pools.json", parent_pools)
        runner._write_json(out / "tracker.json", tracker.to_dict())
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        runner._write_json(out / "status.json", status)
        return out
    except BaseException as exc:
        status["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        )
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {
            "kind": (
                "interrupted"
                if isinstance(exc, KeyboardInterrupt)
                else runner._failure_kind(exc)  # type: ignore[arg-type]
            ),
            "exception": type(exc).__name__,
            "message": str(exc),
        }
        runner._write_json(out / "status.json", status)
        raise


def _seeds_tuple(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(NEATDiagnosticConfig(seed=v).seed for v in values)
    _require(
        1 <= len(result) <= 5 and len(set(result)) == len(result),
        "seed plan must contain 1 to 5 distinct nonnegative integer seeds",
    )
    return result


def execute_neat_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    template: NEATDiagnosticConfig | None = None,
    suite_timeout_seconds: float = 480.0,
) -> Path:
    """Execute primary and independent repeat trials sequentially under explicit deadlines."""
    seeds = _seeds_tuple(seeds)
    template = NEATDiagnosticConfig() if template is None else template
    if not isinstance(template, NEATDiagnosticConfig):
        raise ValueError("template must be a NEATDiagnosticConfig")
    if (
        not isinstance(suite_timeout_seconds, Real)
        or isinstance(suite_timeout_seconds, bool)
        or not math.isfinite(float(suite_timeout_seconds))
        or float(suite_timeout_seconds) <= 0.0
    ):
        raise ValueError("suite_timeout_seconds must be positive and finite")
    suite_timeout = float(suite_timeout_seconds)

    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + suite_timeout
    total_trials = len(REPLICATES) * len(CONDITIONS) * len(seeds)

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "template": asdict(template),
        "seeds": seeds,
        "conditions": list(CONDITIONS),
        "replicates": list(REPLICATES),
        "suite_timeout_seconds": suite_timeout,
        "approved_budget": seeds == SEEDS and template == NEATDiagnosticConfig(),
        "completed_trials": 0,
        "total_trials": total_trials,
        "active_trial": None,
        "elapsed_seconds": 0.0,
        "failure": None,
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    runner._write_json(root / "suite.json", manifest)

    completed = 0
    try:
        manifest["provenance"] = _provenance(suite_deadline)
        manifest["matplotlib_version"] = version("matplotlib")
        runner._write_json(root / "suite.json", manifest)

        for replicate in REPLICATES:
            for condition in CONDITIONS:
                for seed in seeds:
                    remaining_suite = runner._remaining(suite_deadline)
                    trial_timeout = min(template.timeout_seconds, remaining_suite)
                    trial_cfg = replace(
                        template,
                        seed=seed,
                        condition=condition,
                        timeout_seconds=trial_timeout,
                    )
                    out = root / replicate / condition / f"seed_{seed}"
                    rel_label = str(out.relative_to(root))
                    manifest["active_trial"] = rel_label
                    manifest["elapsed_seconds"] = time.perf_counter() - suite_started
                    runner._write_json(root / "suite.json", manifest)

                    t0 = time.perf_counter()
                    run_neat_diagnostic(trial_cfg, out)
                    dt = time.perf_counter() - t0
                    completed += 1
                    manifest["completed_trials"] = completed
                    manifest["elapsed_seconds"] = time.perf_counter() - suite_started
                    runner._write_json(root / "suite.json", manifest)
                    print(
                        f"[{completed}/{total_trials}] {rel_label} completed in {dt:.2f}s",
                        flush=True,
                    )

        manifest["active_trial"] = None
        manifest["status"] = "trials_completed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        runner._write_json(root / "suite.json", manifest)
    except _SUITE_ERRORS as exc:
        manifest["status"] = "failed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        manifest["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        runner._write_json(root / "suite.json", manifest)
        raise
    return root


def _provenance_identity(data: dict[str, object]) -> dict[str, object]:
    for src in data["sources"]:  # type: ignore[index]
        digest = hashlib.sha256(src["content"].encode("utf-8")).hexdigest()
        _require(digest == src["sha256"], "source snapshot hash mismatch")
    return {
        name: data[name]
        for name in (
            "git_revision",
            "python_version",
            "numpy_version",
            "platform",
            "sources",
        )
    }


@dataclass(frozen=True)
class _LoadedTrial:
    rows: list[dict[str, object]]
    initial_genotypes: list[dict[str, object]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: NEATDiagnosticConfig, suite_prov: dict[str, object]
) -> _LoadedTrial:
    status = _read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    _require(
        status["status"] == "completed"
        and status["failure"] is None
        and status["active_candidate"] is None
        and status["completed_evaluations"] == planned
        and status["completed_input_evaluations"] == planned * len(GRID_INPUTS)
        and status["last_completed_generation"] == expected_cfg.generations,
        f"{path}: incomplete trial or budget mismatch",
    )
    cfg_doc = _read_json(path / "config.json")
    saved_cfg = _config_from_dict(cfg_doc["config"])
    # Trial timeout inside suite may be clamped only if remaining_suite < template.timeout_seconds;
    # semantic evolution config (all non-timeout fields) must match exactly.
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["definition_version"] == 1
        and cfg_doc["experiment"] == "neat_composite_2d_diagnostic"
        and cfg_doc["max_connections_counts"] == "enabled"
        and replace(saved_cfg, timeout_seconds=expected_cfg.timeout_seconds)
        == expected_cfg,
        f"{path}: config mismatch",
    )
    trial_prov = _provenance_identity(_read_json(path / "provenance.json"))
    _require(trial_prov == suite_prov, f"{path}: provenance mismatch")

    tracker_dict = _read_json(path / "tracker.json")
    # Validate tracker schema and bijection round-trip.
    _require(
        InnovationTracker.from_dict(tracker_dict).to_dict() == tracker_dict,
        f"{path}: malformed tracker.json",
    )
    parent_pools = _read_json(path / "parent_pools.json")
    species_csv = _read_csv(path / "species_summary.csv")

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}
    csv_metrics = _read_csv(path / "metrics.csv")
    _require(
        len(csv_metrics) == expected_cfg.generations + 1,
        f"{path}: metrics row count mismatch",
    )

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    mate_counts: Counter[str] = Counter()
    struct_applied: Counter[str] = Counter()
    struct_blocked: Counter[str] = Counter()
    skipped_cycles = 0
    skipped_limits = 0

    for line in lines:
        row = json.loads(line)
        restored = NEATGenome.from_dict(row["genotype"])
        _require(
            restored.to_dict() == row["genotype"],
            f"{path}: genotype round-trip mismatch at {row['candidate_id']}",
        )
        rows.append(row)
        if row["generation"] > 0:
            mate_counts[row["mate_mode"]] += 1
            if row["crossover"] is not None:
                skipped_cycles += len(row["crossover"]["skipped_cycle_innovations"])
                skipped_limits += len(row["crossover"]["skipped_limit_innovations"])
            sm = row["structural_mutation"]
            if sm is not None:
                if sm["applied"]:
                    struct_applied[sm["operation"]] += 1
                elif sm["operation"] != "none" and sm["reason"] is not None:
                    struct_blocked[sm["reason"]] += 1

    initial_genotypes = [
        r["genotype"] for r in rows[: expected_cfg.population_size]
    ]
    trial_summary: dict[str, object] = {
        "condition": expected_cfg.condition,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "initial_min_error": float(metrics["min_error"][0]),
        "final_min_error": float(metrics["min_error"][-1]),
        "min_error_change": float(metrics["min_error"][-1] - metrics["min_error"][0]),
        "initial_median_error": float(metrics["median_error"][0]),
        "final_median_error": float(metrics["median_error"][-1]),
        "median_error_change": float(
            metrics["median_error"][-1] - metrics["median_error"][0]
        ),
        "initial_species_count": int(metrics["species_count"][0]),
        "final_species_count": int(metrics["species_count"][-1]),
        "max_species_count": int(np.max(metrics["species_count"])),
        "final_mean_hidden": float(metrics["mean_hidden"][-1]),
        "final_mean_enabled_connections": float(
            metrics["mean_enabled_connections"][-1]
        ),
        "total_innovations": int(tracker_dict["next_innovation"]),
        "mate_asexual": int(mate_counts["asexual"]),
        "mate_intraspecies": int(mate_counts["intraspecies"]),
        "mate_interspecies": int(mate_counts["interspecies"]),
        "mate_interspecies_fallback": int(mate_counts["interspecies_fallback"]),
        "mate_intraspecies_only": int(mate_counts["intraspecies_only"]),
        "mate_global_crossover": int(mate_counts["global_crossover"]),
        "split_applied": int(struct_applied["split"]),
        "add_applied": int(struct_applied["add"]),
        "blocked_connection_limit": int(struct_blocked["connection_limit"]),
        "blocked_hidden_limit": int(struct_blocked["hidden_limit"]),
        "blocked_no_legal_connection": int(struct_blocked["no_legal_connection"]),
        "crossover_skipped_cycle_edges": skipped_cycles,
        "crossover_skipped_limit_edges": skipped_limits,
    }
    return _LoadedTrial(
        rows=rows,
        initial_genotypes=initial_genotypes,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        metrics=metrics,
        summary=trial_summary,
    )


def _plot_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: dict[tuple[str, int], dict[str, np.ndarray]],
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {
        "neat_full": "tab:blue",
        "neat_asexual": "tab:orange",
        "neat_global": "tab:green",
    }
    labels = {
        "neat_full": "neat_full (speciated + crossover)",
        "neat_asexual": "neat_asexual (speciated, no crossover)",
        "neat_global": "neat_global (global pool + crossover)",
    }

    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_min, ax_med, ax_sp, ax_pair = axes.flat

    for cond in CONDITIONS:
        min_stack = np.vstack([curves[(cond, s)]["min_error"] for s in seeds])
        med_stack = np.vstack([curves[(cond, s)]["median_error"] for s in seeds])
        sp_stack = np.vstack([curves[(cond, s)]["species_count"] for s in seeds])

        for s_idx in range(len(seeds)):
            ax_min.plot(
                generations, min_stack[s_idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )
            ax_med.plot(
                generations, med_stack[s_idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )
            ax_sp.plot(
                generations, sp_stack[s_idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )

        ax_min.plot(
            generations,
            np.mean(min_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )
        ax_med.plot(
            generations,
            np.mean(med_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )
        ax_sp.plot(
            generations,
            np.mean(sp_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )

    ax_min.set(
        title="Best (min) MSE across generations",
        xlabel="Generation",
        ylabel="50-scalar MSE",
    )
    ax_min.legend(fontsize=8)
    ax_min.grid(alpha=0.3)

    ax_med.set(
        title="Population median MSE across generations",
        xlabel="Generation",
        ylabel="50-scalar MSE",
    )
    ax_med.legend(fontsize=8)
    ax_med.grid(alpha=0.3)

    ax_sp.set(
        title="Active species count across generations",
        xlabel="Generation",
        ylabel="Species count",
    )
    ax_sp.legend(fontsize=8)
    ax_sp.grid(alpha=0.3)

    for s in seeds:
        vals = [float(curves[(cond, s)]["min_error"][-1]) for cond in CONDITIONS]
        ax_pair.plot(range(len(CONDITIONS)), vals, marker="o", label=f"seed {s}")
    ax_pair.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    ax_pair.set(
        title="Final generation min MSE (paired by seed)",
        ylabel="Final min MSE",
    )
    ax_pair.legend(fontsize=8)
    ax_pair.grid(alpha=0.3)

    figure.suptitle("Step 1-A NEAT CPPN composite 2D pattern diagnostic")
    figure.tight_layout()
    try:
        figure.savefig(path, dpi=130)
    finally:
        plt.close(figure)


def compare_neat_suite(run_root: str | Path, out_dir: str | Path) -> dict[str, object]:
    """Semantically compare first vs repeat pair-by-pair, release candidate memory, and plot."""
    root, out = Path(run_root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    compare_started = time.perf_counter()
    status: dict[str, object] = {"status": "running", "failure": None}
    runner._write_json(out / "status.json", status)

    try:
        manifest = _read_json(root / "suite.json")
        seeds = _seeds_tuple(manifest["seeds"])
        template = _config_from_dict(manifest["template"])
        expected_trials = len(seeds) * len(CONDITIONS) * len(REPLICATES)
        _require(
            manifest["schema_version"] == 1
            and manifest["status"] == "trials_completed"
            and manifest["completed_trials"] == expected_trials
            and manifest["failure"] is None
            and manifest["conditions"] == list(CONDITIONS)
            and manifest["replicates"] == list(REPLICATES),
            "suite incomplete or plan mismatch",
        )
        suite_prov = _provenance_identity(manifest["provenance"])
        _require(
            suite_prov["python_version"] == sys.version
            and suite_prov["numpy_version"] == np.__version__
            and suite_prov["platform"] == platform.platform(),
            "comparison requires the recorded Python/NumPy/platform",
        )
        current_prov = _provenance_identity(_provenance(time.perf_counter() + 30.0))
        _require(
            all(
                current_prov[k] == suite_prov[k]
                for k in current_prov
                if k != "git_revision"
            ),
            "comparison requires unchanged core sources",
        )

        curves: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in seeds:
            seed_initial_ref: list[dict[str, object]] | None = None
            seed_min: dict[str, float] = {}
            seed_med: dict[str, float] = {}
            seed_sp: dict[str, int] = {}

            for condition in CONDITIONS:
                cfg = replace(template, seed=seed, condition=condition)
                first = _load_and_verify_trial(
                    root / "first" / condition / f"seed_{seed}", cfg, suite_prov
                )
                repeat = _load_and_verify_trial(
                    root / "repeat" / condition / f"seed_{seed}", cfg, suite_prov
                )
                _require(
                    first.tracker == repeat.tracker,
                    f"tracker mismatch: {condition}, seed {seed}",
                )
                _require(
                    first.parent_pools == repeat.parent_pools,
                    f"parent_pools mismatch: {condition}, seed {seed}",
                )
                _require(
                    first.species_csv == repeat.species_csv,
                    f"species_summary mismatch: {condition}, seed {seed}",
                )
                for key in _METRIC_NAMES:
                    _require(
                        np.array_equal(first.metrics[key], repeat.metrics[key]),
                        f"metrics.{key} mismatch: {condition}, seed {seed}",
                    )
                for row_a, row_b in zip(first.rows, repeat.rows):
                    _require(
                        row_a == row_b,
                        f"repeat mismatch: {condition}, seed {seed}, candidate {row_a['candidate_id']}",
                    )

                if seed_initial_ref is None:
                    seed_initial_ref = first.initial_genotypes
                else:
                    _require(
                        first.initial_genotypes == seed_initial_ref,
                        f"initial population mismatch across conditions: seed {seed}",
                    )

                restored_genotypes += len(first.rows) + len(repeat.rows)
                curves[(condition, seed)] = first.metrics
                per_trial.append(first.summary)
                seed_min[condition] = float(first.summary["final_min_error"])  # type: ignore[arg-type]
                seed_med[condition] = float(first.summary["final_median_error"])  # type: ignore[arg-type]
                seed_sp[condition] = int(first.summary["final_species_count"])  # type: ignore[arg-type]

                # Release candidate lists immediately after verifying this (first, repeat) pair.
                del first, repeat

            paired.append(
                {
                    "seed": seed,
                    "min_neat_full": seed_min["neat_full"],
                    "min_neat_asexual": seed_min["neat_asexual"],
                    "min_neat_global": seed_min["neat_global"],
                    "median_neat_full": seed_med["neat_full"],
                    "median_neat_asexual": seed_med["neat_asexual"],
                    "median_neat_global": seed_med["neat_global"],
                    "species_neat_full": seed_sp["neat_full"],
                    "species_neat_asexual": seed_sp["neat_asexual"],
                    "species_neat_global": seed_sp["neat_global"],
                    "full_minus_asexual_min": seed_min["neat_full"]
                    - seed_min["neat_asexual"],
                    "full_minus_global_min": seed_min["neat_full"]
                    - seed_min["neat_global"],
                    "full_minus_asexual_median": seed_med["neat_full"]
                    - seed_med["neat_asexual"],
                    "full_minus_global_median": seed_med["neat_full"]
                    - seed_med["neat_global"],
                }
            )

        planned = template.population_size * (template.generations + 1)
        approved = seeds == SEEDS and template == NEATDiagnosticConfig()
        _require(
            manifest["approved_budget"] == approved, "approved budget label mismatch"
        )

        condition_aggregates: dict[str, dict[str, float]] = {}
        for cond in CONDITIONS:
            cond_rows = [r for r in per_trial if r["condition"] == cond]
            condition_aggregates[cond] = {
                "mean_final_min_error": float(
                    np.mean([r["final_min_error"] for r in cond_rows])
                ),
                "median_final_min_error": float(
                    np.median([r["final_min_error"] for r in cond_rows])
                ),
                "mean_final_median_error": float(
                    np.mean([r["final_median_error"] for r in cond_rows])
                ),
                "mean_final_species_count": float(
                    np.mean([r["final_species_count"] for r in cond_rows])
                ),
                "mean_max_species_count": float(
                    np.mean([r["max_species_count"] for r in cond_rows])
                ),
                "mean_total_innovations": float(
                    np.mean([r["total_innovations"] for r in cond_rows])
                ),
                "total_intraspecies_mates": int(
                    sum(int(r["mate_intraspecies"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_interspecies_mates": int(
                    sum(int(r["mate_interspecies"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_interspecies_fallbacks": int(
                    sum(int(r["mate_interspecies_fallback"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_intraspecies_only_mates": int(
                    sum(int(r["mate_intraspecies_only"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_global_crossovers": int(
                    sum(int(r["mate_global_crossover"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_asexual_offspring": int(
                    sum(int(r["mate_asexual"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
            }

        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_comparison(out / "comparison.png", seeds, curves)

        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": approved,
            "comparison_structure": (
                "two single-factor pairs pivoted on neat_full: "
                "neat_full vs neat_asexual (crossover effect under speciation), "
                "neat_full vs neat_global (speciation effect under crossover)"
            ),
            "trials": expected_trials,
            "repeat_pairs": len(seeds) * len(CONDITIONS),
            "individual_evaluations": expected_trials * planned,
            "input_evaluations": expected_trials * planned * len(GRID_INPUTS),
            "scalar_target_evaluations": expected_trials
            * planned
            * len(GRID_INPUTS)
            * 2,
            "restored_genotypes": restored_genotypes,
            "repeat_matches": True,
            "initial_populations_match": True,
            "suite_elapsed_seconds": float(manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - compare_started,
            "full_beats_asexual_min_seeds": int(
                sum(r["full_minus_asexual_min"] < 0 for r in paired)  # type: ignore[misc]
            ),
            "full_beats_global_min_seeds": int(
                sum(r["full_minus_global_min"] < 0 for r in paired)  # type: ignore[misc]
            ),
            "full_beats_asexual_median_seeds": int(
                sum(r["full_minus_asexual_median"] < 0 for r in paired)  # type: ignore[misc]
            ),
            "full_beats_global_median_seeds": int(
                sum(r["full_minus_global_median"] < 0 for r in paired)  # type: ignore[misc]
            ),
            "condition_aggregates": condition_aggregates,
            "per_trial": per_trial,
            "paired": paired,
        }
        runner._write_json(out / "summary.json", summary)
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - compare_started
        runner._write_json(out / "status.json", status)
        return summary
    except _SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - compare_started
        status["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        runner._write_json(out / "status.json", status)
        raise


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the 30-trial diagnostic suite before comparison.",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=480.0,
        help="Cooperative suite-wide deadline in seconds (default: 480.0).",
    )
    args = parser.parse_args(argv)
    if args.execute:
        execute_neat_suite(args.run_root, suite_timeout_seconds=args.suite_timeout)
    summary = compare_neat_suite(args.run_root, args.out_dir)
    print(
        f"Comparison completed: {summary['trials']} trials verified, "
        f"repeat_matches={summary['repeat_matches']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
