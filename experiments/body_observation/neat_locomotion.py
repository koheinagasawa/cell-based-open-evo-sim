"""Step 1-B multicellular 2D propulsion evolution arena (NEAT + crossover x development x 2D drag)."""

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
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from numbers import Integral, Real
from operator import attrgetter
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import write_metrics_csv_npz
from experiments.cppn_diagnostic import runner as cppn_runner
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
from simulation.minimal_organism import MinimalOrganismWorld
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

Condition = Literal["neat_full", "neat_asexual", "neat_global"]
CONDITIONS: tuple[Condition, ...] = ("neat_full", "neat_asexual", "neat_global")
SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first", "repeat")
INELIGIBLE_PHYSICS_REASONS: tuple[str, ...] = (
    "overlap_limit",
    "bond_limit",
    "speed_limit",
    "distance_limit",
)
_INPUT_SIZE = 18
_OUTPUT_SIZE = 8
_OUTPUT_IDS: tuple[int, ...] = tuple(range(18, 26))
_INITIAL_EDGE_COUNT = 24
_METRIC_NAMES = (
    "generation",
    "evaluations",
    "eligible_count",
    "ineligible_count",
    "max_displacement",
    "median_displacement",
    "species_count",
    "mean_final_cells",
    "max_final_cells",
)
_SUITE_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    ArithmeticError,
    RuntimeError,
    TimeoutError,
    OSError,
    subprocess.SubprocessError,
    ImportError,
)


class LocomotionSelectionFailure(RuntimeError):
    """Explicit failure when no candidate in a generation is physically eligible."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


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
        for row in rows:
            writer.writerow(
                {
                    k: (
                        json.dumps(v, sort_keys=True)
                        if isinstance(v, (dict, list))
                        else v
                    )
                    for k, v in row.items()
                }
            )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class LocomotionArenaConfig:
    seed: int = 0
    condition: Condition = "neat_full"
    population_size: int = 16
    generations: int = 10
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    control_steps: int = 140
    growth_until_interval: int = 40
    measure_start_interval: int = 50
    max_cells: int = 16
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 15.0
    trial_timeout_seconds: float = 360.0
    bond_normal_drag: float = 4.0
    quadratic_drag: float = 2.0
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 64, 1.0)
    )
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)

    def __post_init__(self) -> None:
        for name, minimum in (
            ("seed", 0),
            ("population_size", 1),
            ("generations", 0),
            ("selected_parents", 1),
            ("control_steps", 2),
            ("growth_until_interval", 1),
            ("measure_start_interval", 1),
            ("max_cells", 2),
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if self.max_cells > 64:
            raise ValueError("max_cells must be <= 64")
        if self.selected_parents > self.population_size:
            raise ValueError("selected_parents must not exceed population_size")
        if not (
            self.growth_until_interval
            <= self.measure_start_interval
            < self.control_steps
            <= 1000
        ):
            raise ValueError(
                "require growth_until_interval <= measure_start_interval < control_steps <= 1000"
            )
        if not isinstance(self.condition, str) or self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        for p_name in ("crossover_prob", "interspecies_mate_prob"):
            raw_p = getattr(self, p_name)
            if not isinstance(raw_p, Real) or isinstance(raw_p, bool):
                raise ValueError(f"{p_name} must be a real number in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{p_name} must be in [0, 1]")
            object.__setattr__(self, p_name, p_val)
        eff_cross = 0.0 if self.condition == "neat_asexual" else self.crossover_prob
        if eff_cross > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for t_name in ("rollout_timeout_seconds", "trial_timeout_seconds"):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)
        for d_name in ("bond_normal_drag", "quadratic_drag"):
            raw_d = getattr(self, d_name)
            if not isinstance(raw_d, Real) or isinstance(raw_d, bool):
                raise ValueError(f"{d_name} must be nonnegative and finite")
            d_val = float(raw_d)
            if not math.isfinite(d_val) or d_val < 0.0:
                raise ValueError(f"{d_name} must be nonnegative and finite")
            object.__setattr__(self, d_name, d_val)
        if not isinstance(self.mutation, MutationConfig):
            raise ValueError("mutation must be a MutationConfig")
        if not isinstance(self.structural, StructuralMutationConfig):
            raise ValueError("structural must be a StructuralMutationConfig")
        if not isinstance(self.compatibility, CompatibilityConfig):
            raise ValueError("compatibility must be a CompatibilityConfig")
        if self.structural.max_connections < _INITIAL_EDGE_COUNT:
            raise ValueError(
                f"structural.max_connections must be >= {_INITIAL_EDGE_COUNT}"
            )


def build_base_physics_config(config: LocomotionArenaConfig) -> InertialPhysicsConfig:
    """Dynamics match propulsion.py; multi-cell safety bounds match Diagnostic 11."""
    return InertialPhysicsConfig(
        dt=0.01,
        drag=1.0,
        spring_stiffness=10.0,
        repulsion_stiffness=100.0,
        max_strain=0.2,
        max_cells=config.max_cells,
        max_speed=10.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=config.bond_normal_drag,
        quadratic_drag=config.quadratic_drag,
    )


class _LocomotionArenaWorld(MinimalOrganismWorld):
    """Experiment-scoped subclass enforcing the development and passive-settling windows."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        drive_off: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
        growth_until_interval: int = 40,
        measure_start_interval: int = 50,
    ) -> None:
        self._growth_until_interval = int(growth_until_interval)
        self._measure_start_interval = int(measure_start_interval)
        super().__init__(
            genome,
            seed=seed,
            physics_dt=0.01,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
        )

    def reserve_birth(self, parent, value) -> None:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("bud requires finite gate and two direction elements")
        if vector[0] <= 0.5:
            return
        if self.time >= self._growth_until_interval:
            self._birth_event(
                "rejected",
                parent,
                reason="growth_window_closed",
                spent_cost=0,
            )
            return
        super().reserve_birth(parent, value)

    def _control_commands(self) -> dict[str, float]:
        in_settling = (
            self._growth_until_interval <= self.time < self._measure_start_interval
        )
        if self.drive_off or in_settling:
            return {c.id: 0.0 for c in self.cells}
        return {c.id: float(c.output_slots["contraction"]) for c in self.cells}


@dataclass(frozen=True)
class LocomotionCandidate:
    candidate_id: str
    slot: int
    genome: NEATGenome
    status: Literal["eligible", "ineligible"]
    reason: str | None
    displacement: float | None
    species_id: int


def compute_trajectory_metrics(
    com_history: Sequence[np.ndarray], measure_start: int, control_steps: int
) -> dict[str, float]:
    """Compute net displacement, path length, and straightness strictly over [measure_start, control_steps]."""
    if len(com_history) != control_steps + 1:
        raise ValueError("com_history must have length control_steps + 1")
    if not 0 <= measure_start < control_steps:
        raise ValueError("measure_start must be in [0, control_steps - 1]")
    start_pt = np.asarray(com_history[measure_start], dtype=np.float64)
    end_pt = np.asarray(com_history[control_steps], dtype=np.float64)
    net = float(np.hypot(*(end_pt - start_pt)))
    path_len = 0.0
    for idx in range(measure_start, control_steps):
        step_vec = np.asarray(com_history[idx + 1], dtype=np.float64) - np.asarray(
            com_history[idx], dtype=np.float64
        )
        path_len += float(np.hypot(*step_vec))
    origin_shift = float(
        np.hypot(*(end_pt - np.asarray(com_history[0], dtype=np.float64)))
    )
    straightness = net / path_len if path_len > 1e-12 else 0.0
    return {
        "displacement": net,
        "com_path_length": path_len,
        "straightness": straightness,
        "origin_com_shift": origin_shift,
    }


def _body_morphology_metrics(world: MinimalOrganismWorld) -> dict[str, object]:
    n_cells = len(world.cells)
    bonds = world.physics_solver.bonds
    degrees: Counter[str] = Counter()
    for bond in bonds:
        degrees[bond.first] += 1
        degrees[bond.second] += 1
    deg_vals = [degrees[c.id] for c in world.cells]
    max_deg = max(deg_vals) if deg_vals else 0
    branch_cells = sum(1 for d in deg_vals if d >= 3)
    positions = np.array([c.position for c in world.cells], dtype=np.float64)
    com = np.mean(positions, axis=0)
    rg = float(np.sqrt(np.mean(np.sum(np.square(positions - com), axis=1))))
    return {
        "final_cells": n_cells,
        "bonds": len(bonds),
        "max_degree": int(max_deg),
        "branch_cells": int(branch_cells),
        "body_radius_gyration": rg,
    }


def evaluate_locomotion_candidate(
    genome: NEATGenome,
    config: LocomotionArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
    world_factory: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Run one 140-step arena rollout; classify physical vs numerical/operational failures."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    phys = (
        build_base_physics_config(config)
        if physics_override is None
        else physics_override
    )
    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        # `deadline` is a perf_counter timestamp; convert remaining budget to monotonic clock.
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    factory = _LocomotionArenaWorld if world_factory is None else world_factory
    world = factory(
        genome.to_cppn(),
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=phys,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
    )

    com_history: list[np.ndarray] = [
        np.mean([c.position for c in world.cells], axis=0)
        if world.cells
        else np.zeros(2, dtype=np.float64)
    ]
    completed_steps = 0
    try:
        for _ in range(config.control_steps):
            world.step(deadline=mono_deadline)
            completed_steps += 1
            com_history.append(np.mean([c.position for c in world.cells], axis=0))
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "completed_intervals": completed_steps,
                "displacement": None,
                "com_path_length": None,
                "straightness": None,
                "origin_com_shift": None,
                "final_cells": len(world.cells),
                "bonds": 0,
                "max_degree": 0,
                "branch_cells": 0,
                "body_radius_gyration": 0.0,
            }
        raise

    traj = compute_trajectory_metrics(
        com_history, config.measure_start_interval, config.control_steps
    )
    morph = _body_morphology_metrics(world)  # type: ignore[arg-type]
    return {
        "status": "eligible",
        "reason": None,
        "completed_intervals": completed_steps,
        **traj,
        **morph,
    }


def _clone_adult_world_at_rest(
    cppn: CPPNGenome,
    source_snapshot: dict[str, object],
    config: LocomotionArenaConfig,
    *,
    drive_off: bool,
    physics_config: InertialPhysicsConfig,
) -> _LocomotionArenaWorld:
    adult = _LocomotionArenaWorld(
        cppn,
        seed=config.rollout_seed,
        drive_off=drive_off,
        max_cells=config.max_cells,
        physics_config=physics_config,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
    )
    cloned_cells = []
    max_order = -1
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        b_order = int(cell_rec["birth_order"])
        max_order = max(max_order, b_order)
        c_obj = adult._new_cell(
            b_order,
            cell_rec["position"],
            cell_rec["development_position"],
            float(cell_rec["energy"]),
            (0.0, 0.0),
        )
        c_obj.state[:] = np.asarray(cell_rec["state"], dtype=np.float64)
        c_obj.age = int(cell_rec["age"])
        cloned_cells.append(c_obj)

    adult.cells = list(cloned_cells)
    adult.agent.cells = list(cloned_cells)
    adult._next_birth_order = max_order + 1
    adult.time = int(source_snapshot["time"])  # type: ignore[arg-type]
    adult.physics_steps = int(source_snapshot["physics_steps"])  # type: ignore[arg-type]
    bonds = tuple(
        PhysicalBond(u, v) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    adult.physics_solver = InertialPhysicsSolver(bonds, config=physics_config)
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def run_adult_ablation_assay(
    genome: NEATGenome,
    config: LocomotionArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 2,
) -> dict[str, object]:
    """Replay champion to interval `measure_start_interval` and run 3 zero-velocity adult arms."""
    cppn = genome.to_cppn()
    base_phys = build_base_physics_config(config)
    iso_phys = replace(base_phys, bond_normal_drag=0.0, quadratic_drag=0.0)

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    # Develop body continuously up to measure_start_interval, then continue for continuous reference.
    dev_world = _LocomotionArenaWorld(
        cppn,
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=base_phys,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
    )
    dl = _mono_dl()
    for _ in range(config.measure_start_interval):
        dev_world.step(deadline=dl)
    adult_snap = dev_world.snapshot()
    com_50_cont = np.mean([c.position for c in dev_world.cells], axis=0)

    dl = _mono_dl()
    for _ in range(config.control_steps - config.measure_start_interval):
        dev_world.step(deadline=dl)
    com_end_cont = np.mean([c.position for c in dev_world.cells], axis=0)
    continuous_disp = float(np.hypot(*(com_end_cont - com_50_cont)))

    arms = (
        ("adult_propulsion_on", False, base_phys),
        ("adult_drive_off", True, base_phys),
        ("adult_isotropic", False, iso_phys),
    )
    measure_len = config.control_steps - config.measure_start_interval
    results: dict[str, object] = {
        "note": (
            "Adult arms branch from the exact developed body at measure_start_interval "
            "with zero initial cell velocities; continuous_displacement keeps pre-50 velocities."
        ),
        "continuous_displacement": continuous_disp,
        "measure_start_interval": config.measure_start_interval,
        "control_steps": config.control_steps,
        "cell_ids": [c["id"] for c in adult_snap["cells"]],
        "bonds": adult_snap["bonds"],
        "final_cells": len(adult_snap["cells"]),
    }

    for arm_name, is_drive_off, arm_phys in arms:
        arm_world = _clone_adult_world_at_rest(
            cppn,
            adult_snap,
            config,
            drive_off=is_drive_off,
            physics_config=arm_phys,
        )
        dl = _mono_dl()
        com_seq: list[np.ndarray] = [
            np.mean([c.position for c in arm_world.cells], axis=0)
        ]
        frames: list[dict[str, object]] = [
            {
                "interval": config.measure_start_interval,
                "positions": [c.position.tolist() for c in arm_world.cells],
                "com": com_seq[0].tolist(),
            }
        ]
        in_inelig: str | None = None
        try:
            for offset in range(1, measure_len + 1):
                arm_world.step(deadline=dl)
                com_now = np.mean([c.position for c in arm_world.cells], axis=0)
                com_seq.append(com_now)
                if offset % max(1, frame_stride) == 0 or offset == measure_len:
                    frames.append(
                        {
                            "interval": config.measure_start_interval + offset,
                            "positions": [c.position.tolist() for c in arm_world.cells],
                            "com": com_now.tolist(),
                        }
                    )
        except PhysicsFailure as exc:
            if exc.reason in INELIGIBLE_PHYSICS_REASONS:
                in_inelig = exc.reason
            else:
                raise
        if in_inelig is not None:
            results[arm_name] = {
                "status": "ineligible",
                "reason": in_inelig,
                "displacement": None,
                "com_path_length": None,
                "frames": frames,
            }
        else:
            arm_disp = float(np.hypot(*(com_seq[-1] - com_seq[0])))
            arm_path = sum(
                float(np.hypot(*(com_seq[i + 1] - com_seq[i])))
                for i in range(len(com_seq) - 1)
            )
            results[arm_name] = {
                "status": "eligible",
                "reason": None,
                "displacement": arm_disp,
                "com_path_length": arm_path,
                "frames": frames,
            }
    return results


def select_locomotion_parent_pool(
    candidates: Sequence[LocomotionCandidate], limit: int, *, speciated: bool
) -> list[LocomotionCandidate]:
    """Filter eligible candidates, clamp pool size, and rank by (-displacement, slot)."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    eligible = [c for c in candidates if c.status == "eligible"]
    if not eligible:
        raise LocomotionSelectionFailure("all_ineligible")
    effective_limit = min(int(limit), len(eligible))

    def score_key(cand: LocomotionCandidate) -> tuple[float, int]:
        assert cand.displacement is not None
        return (-cand.displacement, cand.slot)

    ordered = sorted(eligible, key=score_key)
    if not speciated:
        return ordered[:effective_limit]

    sp_counts: Counter[int] = Counter()
    ranked: list[tuple[int, int]] = []
    for idx, cand in enumerate(ordered):
        sp_counts[cand.species_id] += 1
        ranked.append((sp_counts[cand.species_id], idx))
    chosen = [ordered[idx] for _, idx in sorted(ranked)[:effective_limit]]
    return sorted(chosen, key=score_key)


def update_locomotion_representatives(
    candidates: Sequence[LocomotionCandidate], species_result: SpeciationResult
) -> tuple[tuple[int, NEATGenome], ...]:
    """Pick highest-displacement eligible member per species; fallback to lowest slot if all ineligible."""
    reps: list[tuple[int, NEATGenome]] = []
    for sp in sorted(species_result.species, key=attrgetter("species_id")):
        members = [candidates[idx] for idx in sp.member_indices]
        elig_members = [m for m in members if m.status == "eligible"]
        if elig_members:
            best = min(
                elig_members,
                key=lambda m: (-float(m.displacement), m.slot),  # type: ignore[arg-type]
            )
        else:
            best = min(members, key=attrgetter("slot"))
        reps.append((sp.species_id, best.genome))
    return tuple(reps)


def _seed_sparse_scaffold(seed: int) -> tuple[tuple[int, int], ...]:
    """Deterministically draw 24 input->output edges (at least 2 per output) shared across conditions."""
    rng = cppn_runner._rng([seed, 0, 0, 99])
    chosen: set[tuple[int, int]] = set()
    for out_id in _OUTPUT_IDS:
        inputs = rng.choice(_INPUT_SIZE, size=2, replace=False)
        for inp in inputs:
            chosen.add((int(inp), out_id))
    remaining = [
        (inp, out_id)
        for out_id in _OUTPUT_IDS
        for inp in range(_INPUT_SIZE)
        if (inp, out_id) not in chosen
    ]
    extra_indices = rng.choice(
        len(remaining), size=_INITIAL_EDGE_COUNT - len(chosen), replace=False
    )
    for idx in extra_indices:
        chosen.add(remaining[int(idx)])
    return tuple(sorted(chosen))


def _initial_sparse_genome(
    rng: np.random.Generator,
    scaffold: Sequence[tuple[int, int]],
    tracker: InnovationTracker,
) -> NEATGenome:
    nodes = [
        NodeGene(
            out_id,
            "tanh" if out_id < 22 else "identity",
            float(rng.uniform(-1.0, 1.0)),
        )
        for out_id in _OUTPUT_IDS
    ]
    connections = [
        ConnectionGene(src, dst, float(rng.uniform(-1.0, 1.0)))
        for src, dst in scaffold
    ]
    cppn = CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, connections, _OUTPUT_IDS)
    return NEATGenome.from_cppn(cppn, tracker)


def _provenance(deadline: float) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        Path("experiments") / "body_observation" / "neat_locomotion.py",
        Path("simulation") / "minimal_organism.py",
        Path("simulation") / "physics" / "inertial.py",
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
            timeout=cppn_runner._remaining(deadline),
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
        "git_diff": git("diff", "HEAD", "--", *(str(p) for p in source_paths)),
        "sources": sources,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "matplotlib_version": version("matplotlib"),
        "pillow_version": version("pillow"),
        "platform": platform.platform(),
        "argv": sys.argv,
    }


def _config_from_dict(data: dict[str, object]) -> LocomotionArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))
    structural = StructuralMutationConfig(**raw.pop("structural"))
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))
    return LocomotionArenaConfig(
        **raw,
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def _write_metrics(
    out_dir: Path,
    rows: list[tuple[int, int, int, int, float, float, int, float, int]],
) -> None:
    int_cols = {
        "generation",
        "evaluations",
        "eligible_count",
        "ineligible_count",
        "species_count",
        "max_final_cells",
    }
    arrays = {
        name: np.asarray(
            [row[idx] for row in rows],
            dtype=np.int64 if name in int_cols else np.float64,
        )
        for idx, name in enumerate(_METRIC_NAMES)
    }
    write_metrics_csv_npz(out_dir, arrays, header=_METRIC_NAMES)


def run_locomotion_trial(config: LocomotionArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded multicellular locomotion evolution trial + champion ablation assay."""
    if not isinstance(config, LocomotionArenaConfig):
        raise ValueError("config must be a LocomotionArenaConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.trial_timeout_seconds

    status: dict[str, object] = {
        "status": "running",
        "completed_evaluations": 0,
        "last_completed_generation": None,
        "active_candidate": None,
        "failure": None,
        "elapsed_seconds": 0.0,
        "ablation_elapsed_seconds": 0.0,
    }
    cppn_runner._write_json(out / "status.json", status)

    speciated = config.condition in ("neat_full", "neat_asexual")
    eff_crossover_prob = (
        0.0 if config.condition == "neat_asexual" else config.crossover_prob
    )
    planned = config.population_size * (config.generations + 1)

    try:
        cppn_runner._remaining(deadline)
        scaffold = _seed_sparse_scaffold(config.seed)
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_multicellular_2d_locomotion",
                "config": asdict(config),
                "effective_crossover_prob": eff_crossover_prob,
                "selection_uses_species": speciated,
                "max_connections_counts": "enabled",
                "ineligible_physics_reasons": list(INELIGIBLE_PHYSICS_REASONS),
                "initial_scaffold": [list(edge) for edge in scaffold],
                "planned_evaluations": planned,
            },
        )
        cppn_runner._write_json(out / "provenance.json", _provenance(deadline))

        tracker = InnovationTracker(
            _INPUT_SIZE, _OUTPUT_SIZE, _OUTPUT_IDS, initial_node_ids=_OUTPUT_IDS
        )
        representatives: tuple[tuple[int, NEATGenome], ...] = ()
        next_species_id = 0
        previous: list[LocomotionCandidate] = []
        parent_pools: list[dict[str, object]] = []
        metrics: list[tuple[int, int, int, int, float, float, int, float, int]] = []
        species_rows: list[dict[str, object]] = []
        generation_timings: list[dict[str, object]] = []
        completed = 0

        best_overall_key: tuple[float, int, int] | None = None
        best_overall_info: dict[str, object] | None = None
        best_overall_genome: NEATGenome | None = None

        with (out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
            for generation in range(config.generations + 1):
                gen_t0 = time.perf_counter()
                pool: list[LocomotionCandidate] = []
                if generation > 0:
                    pool = select_locomotion_parent_pool(
                        previous, config.selected_parents, speciated=speciated
                    )
                    parent_pools.append(
                        {
                            "parent_generation": generation - 1,
                            "effective_pool_size": len(pool),
                            "candidate_ids": [p.candidate_id for p in pool],
                            "species_ids": [p.species_id for p in pool],
                        }
                    )
                    cppn_runner._write_json(out / "parent_pools.json", parent_pools)

                pending_records: list[dict[str, object]] = []
                gen_genomes: list[NEATGenome] = []

                for slot in range(config.population_size):
                    cid = f"g{generation}:i{slot}"
                    status["active_candidate"] = {
                        "candidate_id": cid,
                        "generation": generation,
                        "slot": slot,
                    }
                    cppn_runner._remaining(deadline)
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
                        genome = _initial_sparse_genome(
                            cppn_runner._rng([*words, 0]), scaffold, tracker
                        )
                        mate_mode = "founder"
                        parent_ids: list[str] = []
                        mut_changes = ()
                    else:
                        seeds["parent_selection"] = [*words, 1]
                        rng_sel = cppn_runner._rng([*words, 1])
                        if len(pool) == 1:
                            p1 = pool[0]
                            parent_ids = [p1.candidate_id]
                            mate_mode = "asexual_single_eligible"
                            genome = p1.genome.copy()
                        elif (
                            eff_crossover_prob > 0.0
                            and rng_sel.random() < eff_crossover_prob
                        ):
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
                            assert p1.displacement is not None and p2.displacement is not None
                            pref: Literal["first", "second", "equal"] = (
                                "first"
                                if p1.displacement > p2.displacement
                                else (
                                    "second"
                                    if p2.displacement > p1.displacement
                                    else "equal"
                                )
                            )
                            seeds["crossover"] = [*words, 2]
                            genome, crossover_rec = crossover(
                                p1.genome,
                                p2.genome,
                                cppn_runner._rng([*words, 2]),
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
                            config.mutation, cppn_runner._rng([*words, 3])
                        )
                        seeds["structure"] = [*words, 4]
                        genome, struct_rec = genome.mutate_structure(
                            config.structural,
                            cppn_runner._rng([*words, 4]),
                            tracker,
                        )

                    eval_res = evaluate_locomotion_candidate(
                        genome, config, deadline=deadline
                    )
                    gen_genomes.append(genome)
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
                            "evaluation": eval_res,
                        }
                    )
                    completed += 1
                    status["completed_evaluations"] = completed
                    cppn_runner._remaining(deadline)

                sp_result = speciate(
                    gen_genomes,
                    config.compatibility,
                    representatives=representatives,
                    next_species_id=next_species_id,
                )
                current: list[LocomotionCandidate] = []
                for slot, rec in enumerate(pending_records):
                    sid = sp_result.assignments[slot]
                    ev = rec["evaluation"]  # type: ignore[assignment]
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
                        **ev,
                    }
                    stream.write(json.dumps(ordered_rec, allow_nan=False) + "\n")
                    cand_obj = LocomotionCandidate(
                        str(rec["candidate_id"]),
                        slot,
                        gen_genomes[slot],
                        ev["status"],
                        ev["reason"],
                        ev["displacement"],
                        sid,
                    )
                    current.append(cand_obj)
                    if cand_obj.status == "eligible":
                        assert cand_obj.displacement is not None
                        cand_key = (-cand_obj.displacement, generation, slot)
                        if best_overall_key is None or cand_key < best_overall_key:
                            best_overall_key = cand_key
                            best_overall_genome = gen_genomes[slot]
                            best_overall_info = dict(ordered_rec)
                stream.flush()

                elig_disps = [
                    float(c.displacement)
                    for c in current
                    if c.status == "eligible" and c.displacement is not None
                ]
                if not elig_disps:
                    raise LocomotionSelectionFailure("all_ineligible")

                representatives = update_locomotion_representatives(current, sp_result)
                next_species_id = sp_result.next_species_id

                for sp in sorted(sp_result.species, key=attrgetter("species_id")):
                    sp_members = [current[idx] for idx in sp.member_indices]
                    sp_elig = [
                        float(m.displacement)
                        for m in sp_members
                        if m.status == "eligible" and m.displacement is not None
                    ]
                    species_rows.append(
                        {
                            "generation": generation,
                            "species_id": sp.species_id,
                            "size": len(sp_members),
                            "eligible_size": len(sp_elig),
                            "max_displacement": float(max(sp_elig)) if sp_elig else 0.0,
                            "median_displacement": (
                                float(np.median(sp_elig)) if sp_elig else 0.0
                            ),
                        }
                    )

                cell_counts = [
                    int(r["evaluation"]["final_cells"])  # type: ignore[index]
                    for r in pending_records
                ]
                elig_count = len(elig_disps)
                inelig_count = config.population_size - elig_count
                metrics.append(
                    (
                        generation,
                        completed,
                        elig_count,
                        inelig_count,
                        float(max(elig_disps)),
                        float(np.median(elig_disps)),
                        len(sp_result.species),
                        float(np.mean(cell_counts)),
                        int(max(cell_counts)),
                    )
                )
                gen_elapsed = time.perf_counter() - gen_t0
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": gen_elapsed,
                        "mean_final_cells": float(np.mean(cell_counts)),
                        "max_final_cells": int(max(cell_counts)),
                        "ineligible_count": inelig_count,
                    }
                )
                status["active_candidate"] = None
                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)
                previous = current

        # Persist completed evolutionary artifacts BEFORE running counterfactual adult ablations.
        cppn_runner._remaining(deadline)
        _write_metrics(out, metrics)
        _write_csv(out / "species_summary.csv", species_rows)
        cppn_runner._write_json(out / "parent_pools.json", parent_pools)
        cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

        assert best_overall_genome is not None and best_overall_info is not None
        ab_t0 = time.perf_counter()
        ablation = run_adult_ablation_assay(
            best_overall_genome, config, deadline=deadline
        )
        ab_elapsed = time.perf_counter() - ab_t0
        status["ablation_elapsed_seconds"] = ab_elapsed

        champion_payload = {
            "champion_id": best_overall_info["candidate_id"],
            "generation": best_overall_info["generation"],
            "slot": best_overall_info["slot"],
            "species_id": best_overall_info["species_id"],
            "recorded_displacement": best_overall_info["displacement"],
            "final_cells": best_overall_info["final_cells"],
            "bond_count": best_overall_info["bonds"],
            "max_degree": best_overall_info["max_degree"],
            "branch_cells": best_overall_info["branch_cells"],
            **ablation,
        }

        cppn_runner._remaining(deadline)
        cppn_runner._write_json(out / "champion_ablation.json", champion_payload)
        cppn_runner._write_json(
            out / "timing_log.json",
            {
                "total_elapsed_seconds": time.perf_counter() - started,
                "ablation_elapsed_seconds": ab_elapsed,
                "generations": generation_timings,
            },
        )
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
        return out
    except BaseException as exc:
        status["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        )
        status["elapsed_seconds"] = time.perf_counter() - started
        if isinstance(exc, KeyboardInterrupt):
            fail_kind = "interrupted"
        elif isinstance(exc, LocomotionSelectionFailure):
            fail_kind = "all_ineligible"
        elif isinstance(exc, PhysicsFailure) and exc.reason not in (
            "nonfinite_state",
            "nonfinite_calculation",
            "drag_stability_limit",
        ):
            fail_kind = "physics_failure"
        else:
            fail_kind = cppn_runner._failure_kind(exc)  # type: ignore[arg-type]
        status["failure"] = {
            "kind": fail_kind,
            "exception": type(exc).__name__,
            "message": str(exc),
        }
        cppn_runner._write_json(out / "status.json", status)
        raise


def _seeds_tuple(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(LocomotionArenaConfig(seed=v).seed for v in values)
    _require(
        1 <= len(result) <= 5 and len(set(result)) == len(result),
        "seed plan must contain 1 to 5 distinct nonnegative integer seeds",
    )
    return result


def execute_locomotion_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    conditions: Sequence[Condition] = CONDITIONS,
    template: LocomotionArenaConfig | None = None,
    suite_timeout_seconds: float = 6600.0,
) -> Path:
    """Execute primary and independent repeat trials sequentially under explicit deadlines."""
    seeds = _seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(CONDITIONS) and len(cond_tuple) == len(CONDITIONS),
        "conditions must be a permutation of CONDITIONS",
    )
    template = LocomotionArenaConfig() if template is None else template
    if not isinstance(template, LocomotionArenaConfig):
        raise ValueError("template must be a LocomotionArenaConfig")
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
    total_trials = len(REPLICATES) * len(cond_tuple) * len(seeds)

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "template": asdict(template),
        "seeds": seeds,
        "conditions": list(CONDITIONS),
        "execution_condition_order": list(cond_tuple),
        "replicates": list(REPLICATES),
        "suite_timeout_seconds": suite_timeout,
        "approved_budget": seeds == SEEDS and template == LocomotionArenaConfig(),
        "completed_trials": 0,
        "total_trials": total_trials,
        "active_trial": None,
        "elapsed_seconds": 0.0,
        "failure": None,
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    cppn_runner._write_json(root / "suite.json", manifest)

    completed = 0
    try:
        manifest["provenance"] = _provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        for replicate in REPLICATES:
            for condition in cond_tuple:
                for seed in seeds:
                    rem_suite = cppn_runner._remaining(suite_deadline)
                    trial_timeout = min(template.trial_timeout_seconds, rem_suite)
                    trial_cfg = replace(
                        template,
                        seed=seed,
                        condition=condition,
                        trial_timeout_seconds=trial_timeout,
                    )
                    out = root / replicate / condition / f"seed_{seed}"
                    rel_label = str(out.relative_to(root))
                    manifest["active_trial"] = rel_label
                    manifest["elapsed_seconds"] = time.perf_counter() - suite_started
                    cppn_runner._write_json(root / "suite.json", manifest)

                    t0 = time.perf_counter()
                    run_locomotion_trial(trial_cfg, out)
                    dt = time.perf_counter() - t0
                    completed += 1
                    manifest["completed_trials"] = completed
                    manifest["elapsed_seconds"] = time.perf_counter() - suite_started
                    cppn_runner._write_json(root / "suite.json", manifest)
                    print(
                        f"[{completed}/{total_trials}] {rel_label} completed in {dt:.2f}s",
                        flush=True,
                    )

        manifest["active_trial"] = None
        manifest["status"] = "trials_completed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        cppn_runner._write_json(root / "suite.json", manifest)
    except _SUITE_ERRORS as exc:
        manifest["status"] = "failed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        manifest["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        cppn_runner._write_json(root / "suite.json", manifest)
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
class _LoadedLocomotionTrial:
    rows: list[dict[str, object]]
    initial_genotypes: list[dict[str, object]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    ablation: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: LocomotionArenaConfig, suite_prov: dict[str, object]
) -> _LoadedLocomotionTrial:
    status = _read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    _require(
        status["status"] == "completed"
        and status["failure"] is None
        and status["active_candidate"] is None
        and status["completed_evaluations"] == planned
        and status["last_completed_generation"] == expected_cfg.generations,
        f"{path}: incomplete trial or budget mismatch",
    )
    cfg_doc = _read_json(path / "config.json")
    saved_cfg = _config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_multicellular_2d_locomotion"
        and cfg_doc["max_connections_counts"] == "enabled"
        and replace(saved_cfg, trial_timeout_seconds=expected_cfg.trial_timeout_seconds)
        == expected_cfg,
        f"{path}: config mismatch",
    )
    trial_prov = _provenance_identity(_read_json(path / "provenance.json"))
    _require(trial_prov == suite_prov, f"{path}: provenance mismatch")

    tracker_dict = _read_json(path / "tracker.json")
    _require(
        InnovationTracker.from_dict(tracker_dict).to_dict() == tracker_dict,
        f"{path}: malformed tracker.json",
    )
    parent_pools = _read_json(path / "parent_pools.json")
    species_csv = _read_csv(path / "species_summary.csv")
    ablation = _read_json(path / "champion_ablation.json")
    iso_disp = ablation["adult_isotropic"]["displacement"]
    _require(
        iso_disp is None or float(iso_disp) <= 1e-10,
        f"{path}: adult_isotropic displacement exceeded physical invariance bound",
    )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    mate_counts: Counter[str] = Counter()
    inelig_reasons: Counter[str] = Counter()
    multicellular_3plus = 0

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
        if row["status"] == "ineligible":
            inelig_reasons[str(row["reason"])] += 1
        elif int(row["final_cells"]) >= 3:
            multicellular_3plus += 1

    initial_genotypes = [r["genotype"] for r in rows[: expected_cfg.population_size]]
    best_disp_overall = float(np.max(metrics["max_displacement"]))
    trial_summary: dict[str, object] = {
        "condition": expected_cfg.condition,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "initial_max_displacement": float(metrics["max_displacement"][0]),
        "final_max_displacement": float(metrics["max_displacement"][-1]),
        "best_overall_displacement": best_disp_overall,
        "final_median_displacement": float(metrics["median_displacement"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
        "max_species_count": int(np.max(metrics["species_count"])),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "eligible_3plus_cell_candidates": multicellular_3plus,
        "total_innovations": int(tracker_dict["next_innovation"]),
        "champion_id": ablation["champion_id"],
        "champion_cells": int(ablation["final_cells"]),
        "champion_bonds": int(ablation["bond_count"]),
        "champion_max_degree": int(ablation["max_degree"]),
        "champion_branch_cells": int(ablation["branch_cells"]),
        "champion_continuous_displacement": float(ablation["continuous_displacement"]),
        "champion_adult_propulsion_on": (
            None
            if ablation["adult_propulsion_on"]["displacement"] is None
            else float(ablation["adult_propulsion_on"]["displacement"])
        ),
        "champion_adult_drive_off": (
            None
            if ablation["adult_drive_off"]["displacement"] is None
            else float(ablation["adult_drive_off"]["displacement"])
        ),
        "champion_adult_isotropic": (
            None
            if ablation["adult_isotropic"]["displacement"] is None
            else float(ablation["adult_isotropic"]["displacement"])
        ),
        "mate_counts": dict(mate_counts),
    }
    return _LoadedLocomotionTrial(
        rows=rows,
        initial_genotypes=initial_genotypes,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        ablation=ablation,
        metrics=metrics,
        summary=trial_summary,
    )


def _plot_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: dict[tuple[str, int], dict[str, np.ndarray]],
    ablations: dict[tuple[str, int], dict[str, object]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    colors = {
        "neat_full": "tab:blue",
        "neat_asexual": "tab:orange",
        "neat_global": "tab:green",
    }
    labels = {
        "neat_full": "neat_full (speciated + crossover)",
        "neat_asexual": "neat_asexual (speciated, asexual)",
        "neat_global": "neat_global (global + crossover)",
    }
    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_max, ax_sp, ax_cells, ax_ab = axes.flat

    for cond in CONDITIONS:
        max_stack = np.vstack([curves[(cond, s)]["max_displacement"] for s in seeds])
        sp_stack = np.vstack([curves[(cond, s)]["species_count"] for s in seeds])
        cell_stack = np.vstack([curves[(cond, s)]["mean_final_cells"] for s in seeds])
        for idx in range(len(seeds)):
            ax_max.plot(
                generations, max_stack[idx], color=colors[cond], alpha=0.22, linewidth=1.0
            )
            ax_sp.plot(
                generations, sp_stack[idx], color=colors[cond], alpha=0.22, linewidth=1.0
            )
            ax_cells.plot(
                generations, cell_stack[idx], color=colors[cond], alpha=0.22, linewidth=1.0
            )
        ax_max.plot(
            generations,
            np.mean(max_stack, axis=0),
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
        ax_cells.plot(
            generations,
            np.mean(cell_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )

    ax_max.set(
        title="Generation max displacement ||Δx_COM||",
        xlabel="Generation",
        ylabel="Displacement",
    )
    ax_max.legend(fontsize=8)
    ax_max.grid(alpha=0.3)

    ax_sp.set(
        title="Active species count across generations",
        xlabel="Generation",
        ylabel="Species count",
    )
    ax_sp.legend(fontsize=8)
    ax_sp.grid(alpha=0.3)

    ax_cells.set(
        title="Population mean developed cell count",
        xlabel="Generation",
        ylabel="Cells",
    )
    ax_cells.legend(fontsize=8)
    ax_cells.grid(alpha=0.3)

    # Panel 4: Causal ablation on neat_full champions across seeds (propulsion_on vs drive_off vs isotropic)
    x_pos = np.arange(len(seeds))
    width = 0.25
    prop_vals = [
        float(ablations[("neat_full", s)]["adult_propulsion_on"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    off_vals = [
        float(ablations[("neat_full", s)]["adult_drive_off"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    iso_vals = [
        float(ablations[("neat_full", s)]["adult_isotropic"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    ax_ab.bar(x_pos - width, prop_vals, width, label="adult_propulsion_on", color="tab:blue")
    ax_ab.bar(x_pos, off_vals, width, label="adult_drive_off", color="tab:gray")
    ax_ab.bar(x_pos + width, iso_vals, width, label="adult_isotropic", color="tab:red")
    ax_ab.set_xticks(x_pos, [f"seed {s}" for s in seeds])
    ax_ab.set(
        title="Causal ablation on neat_full champions (from t=50 rest)",
        ylabel="Adult displacement",
    )
    ax_ab.legend(fontsize=8)
    ax_ab.grid(alpha=0.3, axis="y")

    fig.suptitle("Step 1-B Multicellular 2D Propulsion Evolution (NEAT + Development + Drag)")
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=130)
    finally:
        plt.close(fig)


def _select_gif_representative(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    """Prefer genuine active swimmers (adult_propulsion_on > adult_drive_off) over passive uncoilers."""
    if not entries:
        raise ValueError("entries must be nonempty")
    active_candidates: list[tuple[float, float, str, int, dict[str, object]]] = []
    fallback_candidates: list[tuple[float, str, int, dict[str, object]]] = []
    for cond, seed, ab in entries:
        p_raw = ab["adult_propulsion_on"]["displacement"]  # type: ignore[index]
        d_raw = ab["adult_drive_off"]["displacement"]  # type: ignore[index]
        p_val = -1.0 if p_raw is None else float(p_raw)
        fallback_candidates.append((p_val, cond, seed, ab))
        if p_raw is not None and d_raw is not None:
            gain = float(p_raw) - float(d_raw)
            if gain > 1e-9:
                active_candidates.append((gain, float(p_raw), cond, seed, ab))

    if active_candidates:
        gain, p_val, cond, seed, chosen = max(
            active_candidates, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best active swimmer: {cond} seed {seed} "
            f"({chosen['champion_id']}, {chosen['final_cells']} cells, active Δ={gain:+.4f})"
        )
        meta = {
            "condition": cond,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "selection_basis": "max_positive_active_gain",
            "active_gain": gain,
            "adult_propulsion_on": p_val,
        }
        return chosen, title, meta

    p_val, cond, seed, chosen = max(fallback_candidates, key=lambda item: item[0])
    title = (
        f"Top adult-displacement candidate (passive/zero active gain): "
        f"{cond} seed {seed} ({chosen['champion_id']}, {chosen['final_cells']} cells)"
    )
    meta = {
        "condition": cond,
        "seed": seed,
        "champion_id": chosen["champion_id"],
        "selection_basis": "passive_or_zero_gain_fallback",
        "active_gain": None,
        "adult_propulsion_on": None if p_val < 0 else p_val,
    }
    return chosen, title, meta


def _save_best_gaits_gif(
    path: Path,
    champion_ablation: dict[str, object],
    *,
    label_prefix: str,
    fps: int = 12,
) -> None:
    arms = (
        ("adult_propulsion_on", "Propulsion ON (RFT + Quad)", "#1f77b4"),
        ("adult_drive_off", "Drive OFF Control", "#7f7f7f"),
        ("adult_isotropic", "Isotropic Drag Control", "#d62728"),
    )
    cell_ids: list[str] = champion_ablation["cell_ids"]  # type: ignore[assignment]
    bonds: list[list[str]] = champion_ablation["bonds"]  # type: ignore[assignment]
    idx_map = {cid: i for i, cid in enumerate(cell_ids)}
    n_frames = max(
        len(champion_ablation[arm_key]["frames"]) for arm_key, _, _ in arms  # type: ignore[index]
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    panel_artists = []

    for ax, (arm_key, title, color) in zip(axes, arms):
        arm_frames = champion_ablation[arm_key]["frames"]  # type: ignore[index]
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        com_pts = np.array([f["com"] for f in arm_frames], dtype=np.float64)
        pad = 0.9
        x_lo, x_hi = float(np.min(all_pts[:, :, 0])) - pad, float(np.max(all_pts[:, :, 0])) + pad
        y_lo, y_hi = float(np.min(all_pts[:, :, 1])) - pad, float(np.max(all_pts[:, :, 1])) + pad
        span = max(x_hi - x_lo, y_hi - y_lo, 2.5)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=45, zorder=2)

        b_lines = [
            ax.plot([], [], color="#222222", linewidth=2.2, zorder=3)[0] for _ in bonds
        ]
        circles = []
        for _ in cell_ids:
            circ = patches.Circle(
                (0.0, 0.0),
                radius=0.5,
                facecolor=color,
                edgecolor="black",
                linewidth=1.0,
                alpha=0.55,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="crimson", linewidth=1.8, zorder=5)[0]
        com_dot = ax.plot([], [], color="crimson", marker="o", markersize=5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=9.5)
        panel_artists.append(
            (arm_frames, com_pts, title, b_lines, circles, com_line, com_dot, title_obj)
        )

    suptitle = fig.suptitle(f"{label_prefix} (interval = 0)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    def update(f_idx: int):
        ref_frames = panel_artists[0][0]
        interval_num = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        suptitle.set_text(f"{label_prefix} (interval = {interval_num})")
        for (
            arm_frames,
            com_pts,
            title,
            b_lines,
            circles,
            com_line,
            com_dot,
            title_obj,
        ) in panel_artists:
            eff_idx = min(f_idx, len(arm_frames) - 1)
            pts = np.asarray(arm_frames[eff_idx]["positions"], dtype=np.float64)
            for line, (u, v) in zip(b_lines, bonds):
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                line.set_data([pu[0], pv[0]], [pu[1], pv[1]])
            for circ, pt in zip(circles, pts):
                circ.center = (float(pt[0]), float(pt[1]))
            com_line.set_data(com_pts[: eff_idx + 1, 0], com_pts[: eff_idx + 1, 1])
            com_dot.set_data([com_pts[eff_idx, 0]], [com_pts[eff_idx, 1]])
            disp_now = float(np.hypot(*(com_pts[eff_idx] - com_pts[0])))
            title_obj.set_text(f"{title}\n||ΔCOM|| = {disp_now:.4f}")
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=max(1, int(1000 / fps)), blit=False
    )
    try:
        anim.save(path, writer=animation.PillowWriter(fps=fps))
    finally:
        plt.close(fig)


def compare_locomotion_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float = 180.0,
) -> dict[str, object]:
    """Read-only semantic comparator and PNG/GIF renderer (no new physics rollouts)."""
    root, out = Path(run_root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + float(compare_timeout_seconds)
    status: dict[str, object] = {"status": "running", "failure": None}
    cppn_runner._write_json(out / "status.json", status)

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
        current_prov = _provenance_identity(_provenance(deadline))
        _require(
            all(
                current_prov[k] == suite_prov[k]
                for k in current_prov
                if k != "git_revision"
            ),
            "comparison requires unchanged core sources",
        )

        curves: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        ablations: dict[tuple[str, int], dict[str, object]] = {}
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        restored_genotypes = 0

        ablation_entries: list[tuple[str, int, dict[str, object]]] = []

        for seed in seeds:
            seed_init_ref: list[dict[str, object]] | None = None
            seed_best: dict[str, float] = {}
            seed_sp: dict[str, int] = {}

            for condition in CONDITIONS:
                cppn_runner._remaining(deadline)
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
                _require(
                    first.ablation == repeat.ablation,
                    f"champion_ablation mismatch: {condition}, seed {seed}",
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

                if seed_init_ref is None:
                    seed_init_ref = first.initial_genotypes
                else:
                    _require(
                        first.initial_genotypes == seed_init_ref,
                        f"initial population mismatch across conditions: seed {seed}",
                    )

                restored_genotypes += len(first.rows) + len(repeat.rows)
                curves[(condition, seed)] = first.metrics
                ablations[(condition, seed)] = first.ablation
                ablation_entries.append((condition, seed, first.ablation))
                per_trial.append(first.summary)

                b_val = float(first.summary["best_overall_displacement"])  # type: ignore[arg-type]
                seed_best[condition] = b_val
                seed_sp[condition] = int(first.summary["final_species_count"])  # type: ignore[arg-type]

                del first, repeat

            paired.append(
                {
                    "seed": seed,
                    "best_neat_full": seed_best["neat_full"],
                    "best_neat_asexual": seed_best["neat_asexual"],
                    "best_neat_global": seed_best["neat_global"],
                    "species_neat_full": seed_sp["neat_full"],
                    "species_neat_asexual": seed_sp["neat_asexual"],
                    "species_neat_global": seed_sp["neat_global"],
                    "full_minus_asexual_best": seed_best["neat_full"]
                    - seed_best["neat_asexual"],
                    "full_minus_global_best": seed_best["neat_full"]
                    - seed_best["neat_global"],
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_comparison(out / "comparison.png", seeds, curves, ablations)
        gif_ablation, gif_label, gif_meta = _select_gif_representative(ablation_entries)
        _save_best_gaits_gif(
            out / "best_gaits.gif",
            gif_ablation,
            label_prefix=gif_label,
        )

        condition_aggregates: dict[str, dict[str, float | None]] = {}
        for cond in CONDITIONS:
            cond_rows = [r for r in per_trial if r["condition"] == cond]
            p_list = [
                float(r["champion_adult_propulsion_on"])
                for r in cond_rows
                if r["champion_adult_propulsion_on"] is not None
            ]
            d_list = [
                float(r["champion_adult_drive_off"])
                for r in cond_rows
                if r["champion_adult_drive_off"] is not None
            ]
            i_list = [
                float(r["champion_adult_isotropic"])
                for r in cond_rows
                if r["champion_adult_isotropic"] is not None
            ]
            condition_aggregates[cond] = {
                "mean_best_displacement": float(
                    np.mean([r["best_overall_displacement"] for r in cond_rows])
                ),
                "max_best_displacement": float(
                    np.max([r["best_overall_displacement"] for r in cond_rows])
                ),
                "mean_final_max_displacement": float(
                    np.mean([r["final_max_displacement"] for r in cond_rows])
                ),
                "mean_final_species_count": float(
                    np.mean([r["final_species_count"] for r in cond_rows])
                ),
                "mean_final_cells": float(
                    np.mean([r["final_mean_cells"] for r in cond_rows])
                ),
                "max_developed_cells": int(
                    max(int(r["final_max_cells"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_ineligible": int(
                    sum(int(r["total_ineligible"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "mean_champion_adult_propulsion_on": (
                    float(np.mean(p_list)) if p_list else None
                ),
                "mean_champion_adult_drive_off": (
                    float(np.mean(d_list)) if d_list else None
                ),
                "max_champion_adult_isotropic": (
                    float(np.max(i_list)) if i_list else None
                ),
            }

        planned = template.population_size * (template.generations + 1)
        approved = seeds == SEEDS and template == LocomotionArenaConfig()
        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": approved,
            "trials": expected_trials,
            "repeat_pairs": len(seeds) * len(CONDITIONS),
            "candidate_rollouts": expected_trials * planned,
            "ablation_rollouts": expected_trials * 4,
            "restored_genotypes": restored_genotypes,
            "repeat_matches": True,
            "initial_populations_match": True,
            "matplotlib_version": version("matplotlib"),
            "pillow_version": version("pillow"),
            "suite_elapsed_seconds": float(manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "gif_representative": gif_meta,
            "full_beats_asexual_seeds": int(
                sum(r["full_minus_asexual_best"] > 0 for r in paired)  # type: ignore[misc]
            ),
            "full_beats_global_seeds": int(
                sum(r["full_minus_global_best"] > 0 for r in paired)  # type: ignore[misc]
            ),
            "condition_aggregates": condition_aggregates,
            "per_trial": per_trial,
            "paired": paired,
        }
        cppn_runner._write_json(out / "summary.json", summary)
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
        return summary
    except _SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        cppn_runner._write_json(out / "status.json", status)
        raise


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the 18-trial locomotion suite before comparison.",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=6600.0,
        help="Cooperative suite-wide deadline in seconds (default: 6600.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=180.0,
        help="Cooperative comparison/plotting deadline in seconds (default: 180.0).",
    )
    args = parser.parse_args(argv)
    if args.execute:
        execute_locomotion_suite(args.run_root, suite_timeout_seconds=args.suite_timeout)
    summary = compare_locomotion_suite(
        args.run_root, args.out_dir, compare_timeout_seconds=args.compare_timeout
    )
    print(
        f"Locomotion comparison completed: {summary['trials']} trials verified, "
        f"repeat_matches={summary['repeat_matches']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
