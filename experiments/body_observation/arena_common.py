"""Generic reusable isolated-arena utilities for Strategy D NEAT experiments.

This module intentionally contains ZERO task-specific plotting, ZERO hardcoded
cell-count limits, ZERO task-specific metric names, and ZERO duplicate process
supervisors. All parallel trial execution delegates directly to
``experiments.body_observation.parallel_trials.run_suite_trials``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import ctypes
from dataclasses import asdict
import hashlib
from importlib.metadata import version as pkg_version
import json
import math
from numbers import Integral, Real
from operator import attrgetter
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Literal

import numpy as np

from experiments.body_observation.neat_locomotion import (
    INELIGIBLE_PHYSICS_REASONS,
    LocomotionCandidate,
    LocomotionSelectionFailure,
    _read_csv,
    _read_json,
    _require,
    _write_csv,
    select_locomotion_parent_pool,
    update_locomotion_representatives,
)
from experiments.body_observation.neat_long_horizon_chase import (
    _hash_directory_files,
    _opt_float,
    _verify_pilot_suite_file_hashes,
)
from experiments.body_observation.neat_taxis_evolution import (
    _SUITE_ERRORS,
    _initial_uniform_genome,
    _profile0_active_differing_loci,
    _seed_uniform_scaffold,
    _seeds_tuple,
)
from experiments.body_observation.parallel_trials import (
    SuiteTrialTask,
    failure_exception_name,
    run_suite_trials,
)
from experiments.common.metrics import write_metrics_csv_npz
from experiments.cppn_diagnostic import runner as cppn_runner
from simulation.bending_organism import AdhesionConfig, BendingOrganismWorld
from simulation.cppn import (
    CompatibilityConfig,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    StructuralMutationConfig,
    crossover,
    speciate,
)
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.minimal_organism import _MAX_NEIGHBOR_INPUT_SLOTS
from simulation.physics._numba_kernels import (
    get_backend_provenance,
    warmup_numba_kernels,
)
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
)

# Shared multi-worker thermal/CPU contention factor used by both Part A and Pilot gates.
CONTENTION_FACTOR: float = 1.7

REQUIRED_BACKEND_PROVENANCE_KEYS: tuple[str, ...] = (
    "effective_physics_backend",
    "effective_cppn_backend",
    "numba_version",
    "llvmlite_version",
    "numba_kernels_sha256",
)

ARENA_PROVENANCE_SOURCE_PATHS: tuple[Path, ...] = (
    Path("simulation") / "bending_organism.py",
    Path("simulation") / "differentiated_organism.py",
    Path("simulation") / "minimal_organism.py",
    Path("simulation") / "physics" / "inertial.py",
    Path("simulation") / "physics" / "repulsion.py",
    Path("simulation") / "physics" / "_numba_kernels.py",
    Path("simulation") / "cppn.py",
    Path("simulation") / "fields.py",
    Path("simulation") / "world.py",
    Path("simulation") / "agent.py",
    Path("simulation") / "cell.py",
    Path("simulation") / "policies.py",
    Path("simulation") / "interpreter.py",
    Path("simulation") / "interpreter_genome.py",
    Path("experiments") / "common" / "metrics.py",
    Path("experiments") / "cppn_diagnostic" / "runner.py",
    Path("experiments") / "body_observation" / "parallel_trials.py",
    Path("experiments") / "body_observation" / "neat_locomotion.py",
    Path("experiments") / "body_observation" / "neat_differentiation.py",
    Path("experiments") / "body_observation" / "neat_adhesion_evolution.py",
    Path("experiments") / "body_observation" / "neat_taxis_evolution.py",
    Path("experiments") / "body_observation" / "neat_long_horizon_chase.py",
    Path("experiments") / "body_observation" / "neat_local_frame_chase.py",
    Path("experiments") / "body_observation" / "arena_common.py",
)

_CLONE_RESERVED_KWARGS: frozenset[str] = frozenset(
    {
        "max_cells",
        "physics_config",
        "adhesion_config",
        "axial_only",
        "growth_until_interval",
        "frozen_contraction_commands",
        "frozen_bend_commands",
    }
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _validate_max_workers(max_workers: int) -> int:
    if (
        not isinstance(max_workers, Integral)
        or isinstance(max_workers, bool)
        or not (1 <= int(max_workers) <= 6)
    ):
        raise ValueError("max_workers must be an integer in [1, 6]")
    return int(max_workers)


def get_power_status() -> dict[str, object]:
    """Return lightweight host power status without spawning slow shells."""
    if os.name == "nt":
        class _SystemPowerStatus(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_ubyte),
                ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        sps = _SystemPowerStatus()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps))
        if ok:
            ac_code = int(sps.ACLineStatus)
            ac_label = {0: "battery", 1: "ac_online"}.get(ac_code, "unknown")
            pct = int(sps.BatteryLifePercent)
            return {
                "ac_line_status": ac_code,
                "power_source": ac_label,
                "battery_percent": None if pct == 255 else pct,
            }
    return {"ac_line_status": None, "power_source": "unknown", "battery_percent": None}


# ---------------------------------------------------------------------------
# Generic Arena World & Adult Rest Cloner (Preserves Numba / step_many Fast-Path)
# ---------------------------------------------------------------------------


class ArenaWorld(BendingOrganismWorld):
    """BendingOrganismWorld with growth-window closing and strict frozen-command replay.

    Intentionally does NOT override ``_step_physics``, ``_step_solver``, or
    ``_step_physics_interval`` so ``_can_batch_physics()`` stays ``True`` and
    Numba Case A kernels execute without fallback.
    """

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        growth_until_interval: int,
        frozen_contraction_commands: Mapping[str, float] | None = None,
        frozen_bend_commands: Mapping[str, float] | None = None,
        **world_kwargs: object,
    ) -> None:
        if (
            not isinstance(growth_until_interval, Integral)
            or isinstance(growth_until_interval, bool)
            or int(growth_until_interval) < 1
        ):
            raise ValueError("growth_until_interval must be an integer >= 1")
        drive_off = bool(world_kwargs.get("drive_off", False))
        if drive_off and (
            frozen_contraction_commands is not None or frozen_bend_commands is not None
        ):
            raise ValueError("cannot combine drive_off=True with frozen commands")
        if (frozen_contraction_commands is None) != (frozen_bend_commands is None):
            raise ValueError(
                "frozen_contraction_commands and frozen_bend_commands must both be set or both be None"
            )
        self._growth_until_interval = int(growth_until_interval)
        if frozen_contraction_commands is None:
            self._frozen_contraction_commands: dict[str, float] | None = None
            self._frozen_bend_commands: dict[str, float] | None = None
        else:
            assert frozen_bend_commands is not None
            self._frozen_contraction_commands = {}
            for cid, val in frozen_contraction_commands.items():
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"non-finite frozen contraction command for {cid}")
                self._frozen_contraction_commands[str(cid)] = fval
            self._frozen_bend_commands = {}
            for cid, val in frozen_bend_commands.items():
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"non-finite frozen bend command for {cid}")
                self._frozen_bend_commands[str(cid)] = fval

        super().__init__(genome, **world_kwargs)  # type: ignore[arg-type]

    def _pre_birth_rejection(self, parent) -> str | None:
        if self.time >= self._growth_until_interval:
            return "growth_window_closed"
        return super()._pre_birth_rejection(parent)

    def _control_commands(self) -> dict[str, float]:
        if self._frozen_contraction_commands is not None:
            return {
                c.id: self._frozen_contraction_commands[c.id] for c in self.cells
            }
        return super()._control_commands()

    def _bend_commands(self) -> dict[str, float]:
        if self.drive_off or self.axial_only or not self.physics_solver.hinges:
            return {c.id: 0.0 for c in self.cells}
        if self._frozen_bend_commands is not None:
            return {c.id: self._frozen_bend_commands[c.id] for c in self.cells}
        return super()._bend_commands()


def clone_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    *,
    world_max_cells: int,
    solver_max_cells: int,
    physics_config: InertialPhysicsConfig,
    growth_until_interval: int,
    adhesion_config: AdhesionConfig | None = None,
    strip_adhesion: bool = False,
    axial_only: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    **world_kwargs: object,
) -> ArenaWorld:
    """Clone a settled adult snapshot at rest with explicit world/solver capacity separation."""
    if (
        not isinstance(world_max_cells, Integral)
        or isinstance(world_max_cells, bool)
        or int(world_max_cells) < 2
    ):
        raise ValueError("world_max_cells must be an integer >= 2")
    if (
        not isinstance(solver_max_cells, Integral)
        or isinstance(solver_max_cells, bool)
        or int(solver_max_cells) < int(world_max_cells)
    ):
        raise ValueError("solver_max_cells must be an integer >= world_max_cells")
    if not isinstance(physics_config, InertialPhysicsConfig):
        raise ValueError("physics_config must be an InertialPhysicsConfig")
    if int(physics_config.max_cells) != int(solver_max_cells):
        raise ValueError(
            f"physics_config.max_cells ({physics_config.max_cells}) != "
            f"solver_max_cells ({solver_max_cells})"
        )
    if not isinstance(strip_adhesion, bool):
        raise ValueError("strip_adhesion must be a boolean")
    if not isinstance(axial_only, bool):
        raise ValueError("axial_only must be a boolean")

    conflict = _CLONE_RESERVED_KWARGS.intersection(world_kwargs.keys())
    if conflict:
        raise ValueError(
            f"world_kwargs contains reserved clone parameter(s): {sorted(conflict)}"
        )

    eff_kwargs = dict(world_kwargs)
    if "physics_dt" in eff_kwargs:
        if float(eff_kwargs["physics_dt"]) != float(physics_config.dt):  # type: ignore[arg-type]
            raise ValueError("physics_dt in world_kwargs disagrees with physics_config.dt")
    else:
        eff_kwargs["physics_dt"] = physics_config.dt

    eff_adhesion = None if strip_adhesion else adhesion_config
    adult = ArenaWorld(
        cppn,
        growth_until_interval=growth_until_interval,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
        max_cells=int(world_max_cells),
        physics_config=physics_config,
        axial_only=axial_only,
        adhesion_config=eff_adhesion,
        **eff_kwargs,
    )

    adult._recorded_cell_profiles.clear()
    cloned_cells = []
    max_order = -1
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        b_order = int(cell_rec["birth_order"])
        max_order = max(max_order, b_order)
        prof = int(cell_rec.get("profile", 0))
        c_obj = adult._new_cell(
            b_order,
            cell_rec["position"],
            cell_rec["development_position"],
            float(cell_rec["energy"]),
            (0.0, 0.0),
            profile=prof,
        )
        c_obj.state[:] = np.asarray(cell_rec["state"], dtype=np.float64)
        c_obj.age = int(cell_rec["age"])
        cloned_cells.append(c_obj)

    adult.cells = list(cloned_cells)
    adult.agent.cells = list(cloned_cells)
    adult._next_birth_order = max_order + 1
    adult.time = int(source_snapshot["time"])  # type: ignore[arg-type]
    adult.physics_steps = int(source_snapshot["physics_steps"])  # type: ignore[arg-type]

    all_bonds = tuple(
        PhysicalBond(str(u), str(v)) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    src_adhesion = frozenset(
        PhysicalBond(str(u), str(v))
        for u, v in source_snapshot.get("adhesion_bonds", ())  # type: ignore[union-attr]
    )
    max_deg = (
        _MAX_NEIGHBOR_INPUT_SLOTS
        if adhesion_config is None
        else int(adhesion_config.max_bond_degree)
    )
    if strip_adhesion:
        bonds = tuple(b for b in all_bonds if b not in src_adhesion)
        adult._adhesion_bonds = frozenset()
    else:
        bonds = all_bonds
        adult._adhesion_bonds = src_adhesion
    adult._max_bond_degree = max_deg

    hinges = (
        ()
        if axial_only
        else tuple(
            AngularHinge(str(f), str(p), str(s), float(ang))
            for f, p, s, ang in source_snapshot.get("hinges", ())  # type: ignore[union-attr]
        )
    )
    adult.physics_solver = InertialPhysicsSolver(
        bonds, config=physics_config, hinges=hinges, max_bond_degree=max_deg
    )
    adult._neighbor_cache = None
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()

    _require(
        adult.max_cells == int(world_max_cells),
        f"cloned adult max_cells={adult.max_cells} != world_max_cells={world_max_cells}",
    )
    _require(
        adult.physics_solver.config.max_cells == int(solver_max_cells),
        f"cloned solver max_cells={adult.physics_solver.config.max_cells} != solver_max_cells={solver_max_cells}",
    )
    return adult


# ---------------------------------------------------------------------------
# Full Provenance & Strict 4-Key + Kernel-SHA Backend Identity Verification
# ---------------------------------------------------------------------------


def extract_backend_identity(backend_prov: Mapping[str, object]) -> dict[str, object]:
    """Extract and validate required backend provenance identity fields."""
    if not isinstance(backend_prov, Mapping):
        raise ValueError("backend_provenance must be a mapping")
    ident: dict[str, object] = {}
    for key in REQUIRED_BACKEND_PROVENANCE_KEYS:
        if key not in backend_prov:
            raise ValueError(f"backend_provenance missing required key: {key}")
        ident[key] = backend_prov[key]
    for bkey in ("effective_physics_backend", "effective_cppn_backend"):
        if ident[bkey] not in ("numba", "python"):
            raise ValueError(f"invalid {bkey}: {ident[bkey]!r}")
    ksha = ident["numba_kernels_sha256"]
    if not isinstance(ksha, str) or len(ksha) != 64:
        raise ValueError(f"invalid numba_kernels_sha256: {ksha!r}")
    return ident


def check_required_physics_backend(
    backend_prov: Mapping[str, object],
    require_physics_backend: str | None,
) -> dict[str, object]:
    """Validate backend provenance and enforce optional required physics backend."""
    ident = extract_backend_identity(backend_prov)
    if require_physics_backend is not None:
        if require_physics_backend not in ("numba", "python"):
            raise ValueError(
                f"require_physics_backend must be None, 'numba', or 'python'; got {require_physics_backend!r}"
            )
        if ident["effective_physics_backend"] != require_physics_backend:
            raise ValueError(
                f"required physics backend '{require_physics_backend}', "
                f"but active backend is '{ident['effective_physics_backend']}'"
            )
    return ident


def verify_backend_provenance_match(
    left: Mapping[str, object],
    right: Mapping[str, object],
    *,
    label_left: str = "left",
    label_right: str = "right",
) -> None:
    """Reject any mismatch in the 4-key backend provenance identity + kernel SHA-256."""
    id_l = extract_backend_identity(left)
    id_r = extract_backend_identity(right)
    if id_l != id_r:
        diffs = {
            k: (id_l[k], id_r[k])
            for k in REQUIRED_BACKEND_PROVENANCE_KEYS
            if id_l[k] != id_r[k]
        }
        raise ValueError(
            f"backend_provenance mismatch between {label_left} and {label_right}: {diffs}"
        )


def build_arena_provenance(
    deadline: float,
    *,
    extra_source_paths: Sequence[str | Path] = (),
) -> dict[str, object]:
    """Capture full source SHA-256 snapshots, git metadata, runtime versions, and backend provenance."""
    root = _repo_root()
    ordered_paths: list[Path] = []
    seen_posix: set[str] = set()
    for raw in (*ARENA_PROVENANCE_SOURCE_PATHS, *extra_source_paths):
        rel = Path(raw)
        if rel.is_absolute():
            rel = rel.resolve().relative_to(root)
        posix_key = rel.as_posix()
        if posix_key in seen_posix:
            continue
        seen_posix.add(posix_key)
        ordered_paths.append(rel)

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-pager", *args],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=cppn_runner._remaining(deadline),
        ).stdout

    sources: list[dict[str, str]] = []
    for rel in ordered_paths:
        full = root / rel
        content = full.read_text(encoding="utf-8")
        sources.append(
            {
                "path": rel.as_posix(),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )

    backend_prov = get_backend_provenance()
    extract_backend_identity(backend_prov)
    return {
        "git_revision": _git("rev-parse", "HEAD").strip(),
        "git_status": _git("status", "--short"),
        "git_diff": _git("diff", "HEAD", "--", *(p.as_posix() for p in ordered_paths)),
        "sources": sources,
        "backend_provenance": backend_prov,
        "python_version": sys.version,
        "numpy_version": str(np.__version__),
        "matplotlib_version": pkg_version("matplotlib"),
        "pillow_version": pkg_version("pillow"),
        "platform": platform.platform(),
        "argv": list(sys.argv),
    }


def arena_provenance_identity(
    data: Mapping[str, object],
    *,
    exclude_paths: Sequence[str | Path] = (),
) -> dict[str, object]:
    """Validate internal SHA-256 hashes & backend_provenance, returning canonical comparison key."""
    if not isinstance(data, Mapping):
        raise ValueError("provenance must be a mapping")
    raw_sources = data.get("sources")
    if not isinstance(raw_sources, Sequence) or not raw_sources:
        raise ValueError("provenance missing non-empty sources list")
    excluded = {Path(p).as_posix() for p in exclude_paths}
    verified_sources: list[dict[str, str]] = []
    for src in raw_sources:
        if not isinstance(src, Mapping):
            raise ValueError("malformed source entry in provenance")
        path_key = Path(str(src["path"])).as_posix()
        content = str(src["content"])
        recorded_sha = str(src["sha256"])
        actual_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        _require(
            actual_sha == recorded_sha,
            f"source snapshot hash mismatch for {path_key}",
        )
        if path_key not in excluded:
            verified_sources.append(
                {"path": path_key, "content": content, "sha256": recorded_sha}
            )
    if "backend_provenance" not in data:
        raise ValueError("provenance missing required backend_provenance")
    backend_id = extract_backend_identity(data["backend_provenance"])  # type: ignore[arg-type]
    return {
        "git_revision": data["git_revision"],
        "python_version": data["python_version"],
        "numpy_version": data["numpy_version"],
        "platform": data["platform"],
        "backend_identity": backend_id,
        "sources": verified_sources,
    }


def verify_arena_provenance_match(
    left: Mapping[str, object],
    right: Mapping[str, object],
    *,
    label_left: str = "left",
    label_right: str = "right",
    exclude_paths: Sequence[str | Path] = (),
) -> None:
    """Strictly verify matching sources, runtime metadata, and 4-key backend identity."""
    id_l = arena_provenance_identity(left, exclude_paths=exclude_paths)
    id_r = arena_provenance_identity(right, exclude_paths=exclude_paths)

    if id_l["backend_identity"] != id_r["backend_identity"]:
        raise ValueError(
            f"backend_provenance mismatch between {label_left} and {label_right}: "
            f"{id_l['backend_identity']} != {id_r['backend_identity']}"
        )
    for meta_k in ("git_revision", "python_version", "numpy_version", "platform"):
        if id_l[meta_k] != id_r[meta_k]:
            raise ValueError(
                f"provenance {meta_k} mismatch between {label_left} and {label_right}"
            )
    src_l = {s["path"]: s["sha256"] for s in id_l["sources"]}  # type: ignore[index]
    src_r = {s["path"]: s["sha256"] for s in id_r["sources"]}  # type: ignore[index]
    if src_l != src_r or id_l["sources"] != id_r["sources"]:
        changed = sorted(
            p for p in (set(src_l) | set(src_r)) if src_l.get(p) != src_r.get(p)
        )
        raise ValueError(
            f"source provenance mismatch between {label_left} and {label_right}: {changed}"
        )


# ---------------------------------------------------------------------------
# Generic Two-Stage Curriculum / Scratch NEAT Trial Loop
# ---------------------------------------------------------------------------


def _write_arena_metrics(
    out_dir: Path,
    metric_rows: Sequence[Mapping[str, object]],
    *,
    metric_names: Sequence[str],
    int_metric_names: AbstractSet[str],
    stage2_only_metric_names: AbstractSet[str],
) -> None:
    arrays: dict[str, np.ndarray] = {}
    for name in metric_names:
        if name in int_metric_names:
            vals_int: list[int] = []
            for row in metric_rows:
                raw = row[name]
                if raw is None:
                    raise ValueError(f"integer metric '{name}' cannot be None")
                vals_int.append(int(raw))  # type: ignore[arg-type]
            arrays[name] = np.asarray(vals_int, dtype=np.int64)
        else:
            vals_flt: list[float] = []
            for row in metric_rows:
                raw = row[name]
                if raw is None:
                    if name not in stage2_only_metric_names:
                        raise ValueError(
                            f"non-stage2-only metric '{name}' cannot be None"
                        )
                    vals_flt.append(np.nan)
                else:
                    vals_flt.append(float(raw))  # type: ignore[arg-type]
            arrays[name] = np.asarray(vals_flt, dtype=np.float64)
    write_metrics_csv_npz(out_dir, arrays, header=metric_names)


def run_neat_curriculum_trial(
    *,
    out_dir: str | Path,
    seed: int,
    population_size: int,
    generations: int,
    selected_parents: int,
    crossover_prob: float,
    interspecies_mate_prob: float,
    slot_mutation_prob: float,
    mutation: MutationConfig,
    structural: StructuralMutationConfig,
    compatibility: CompatibilityConfig,
    stage2_start_gen: int,
    build_initial_population: Callable[[], tuple[list[NEATGenome], InnovationTracker]],
    evaluate_candidate: Callable[
        [NEATGenome, InterpreterGenome, str, float], dict[str, object]
    ],
    metric_names: Sequence[str],
    int_metric_names: AbstractSet[str],
    stage2_only_metric_names: AbstractSet[str],
    summarize_generation: Callable[
        [
            int,
            str,
            int,
            int,
            int,
            list[dict[str, object]],
            list[LocomotionCandidate],
            int,
        ],
        Mapping[str, object],
    ],
    config_doc: Mapping[str, object],
    provenance: Mapping[str, object],
    trial_timeout_seconds: float,
    stage1_label: str = "stage1_taxis",
    stage2_label: str = "stage2_carry",
    run_champion_battery: Callable[
        [NEATGenome, InterpreterGenome, dict[str, object], float], dict[str, object]
    ]
    | None = None,
    status_extra: Mapping[str, object] | None = None,
    verify_observed: Callable[[list[dict[str, object]]], Mapping[str, object]]
    | None = None,
    initial_interpreter: InterpreterGenome | None = None,
) -> Path:
    """Run one bounded NEAT + InterpreterGenome trial with optional 2-stage curriculum.

    Contract guarantees:
    - ``0 <= stage2_start_gen <= generations`` is the single source of truth for stage transitions.
    - Species representatives evolve continuously across all generations.
    - Champion updates and final champion selection are strictly restricted to
      ``generation >= stage2_start_gen`` (Stage-1 scores can NEVER win champion).
    - During Stage 1, ``stage2_only_metric_names`` are ``None`` (JSON ``null``) in
      ``candidates.jsonl`` and explicit ``np.float64`` ``np.nan`` in ``metrics.csv/npz``.
    - ``cumulative_control_intervals`` and ``cumulative_stage2_evals`` are recorded
      every generation in ``metrics.csv/npz``.
    """
    if (
        not isinstance(stage2_start_gen, Integral)
        or isinstance(stage2_start_gen, bool)
        or not (0 <= int(stage2_start_gen) <= int(generations))
    ):
        raise ValueError(
            f"stage2_start_gen must satisfy 0 <= stage2_start_gen <= generations "
            f"(got {stage2_start_gen} vs generations={generations})"
        )
    s2_start = int(stage2_start_gen)
    if (
        "cumulative_control_intervals" not in metric_names
        or "cumulative_stage2_evals" not in metric_names
    ):
        raise ValueError(
            "metric_names must include 'cumulative_control_intervals' and 'cumulative_stage2_evals'"
        )
    if stage2_only_metric_names.intersection(int_metric_names):
        raise ValueError(
            "stage2_only_metric_names must be float metrics (cannot overlap int_metric_names)"
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + float(trial_timeout_seconds)

    status: dict[str, object] = {
        "status": "running",
        "stage2_start_gen": s2_start,
        "completed_evaluations": 0,
        "cumulative_control_intervals": 0,
        "cumulative_stage2_evals": 0,
        "last_completed_generation": None,
        "active_candidate": None,
        "failure": None,
        "elapsed_seconds": 0.0,
        "ablation_elapsed_seconds": 0.0,
    }
    if status_extra:
        status.update(status_extra)
    cppn_runner._write_json(out / "status.json", status)

    planned = int(population_size) * (int(generations) + 1)
    speciated = True
    all_eval_results: list[dict[str, object]] = []

    try:
        cppn_runner._remaining(deadline)
        gen0_genomes, tracker = build_initial_population()
        if len(gen0_genomes) != int(population_size):
            raise ValueError(
                f"build_initial_population returned {len(gen0_genomes)} != {population_size}"
            )
        mutable_config_doc = dict(config_doc)
        cppn_runner._write_json(out / "config.json", mutable_config_doc)
        cppn_runner._write_json(out / "provenance.json", dict(provenance))

        previous: list[LocomotionCandidate] = []
        prev_slot_genomes: dict[str, InterpreterGenome] = {}
        representatives: tuple[tuple[int, NEATGenome], ...] = ()
        next_species_id = 1
        completed = 0
        cumulative_control_intervals = 0
        cumulative_stage2_evals = 0
        metric_rows: list[Mapping[str, object]] = []
        parent_pools: list[dict[str, object]] = []
        species_rows: list[dict[str, object]] = []
        generation_timings: list[dict[str, object]] = []

        best_s2_key: tuple[float, int, int] | None = None
        best_s2_genome: NEATGenome | None = None
        best_s2_slots: InterpreterGenome | None = None
        best_s2_info: dict[str, object] | None = None

        with (out / "candidates.jsonl").open("w", encoding="utf-8") as stream:
            for generation in range(int(generations) + 1):
                gen_t0 = time.perf_counter()
                cppn_runner._remaining(deadline)
                stage = stage2_label if generation >= s2_start else stage1_label

                if generation > 0:
                    pool = select_locomotion_parent_pool(
                        previous, int(selected_parents), speciated=speciated
                    )
                    parent_pools.append(
                        {
                            "generation": generation,
                            "stage": stage,
                            "parent_ids": [p.candidate_id for p in pool],
                            "parent_scores": [p.displacement for p in pool],
                            "parent_species": [p.species_id for p in pool],
                        }
                    )
                    cppn_runner._write_json(out / "parent_pools.json", parent_pools)
                else:
                    pool = []

                gen_genomes: list[NEATGenome] = []
                gen_slots: list[InterpreterGenome] = []
                pending_records: list[dict[str, object]] = []

                for slot in range(int(population_size)):
                    cid = f"g{generation}:i{slot}"
                    status["active_candidate"] = {
                        "candidate_id": cid,
                        "generation": generation,
                        "stage": stage,
                        "slot": slot,
                    }
                    cppn_runner._write_json(out / "status.json", status)

                    seeds = {
                        "init": [int(seed), generation, slot, 0],
                        "mate": [int(seed), generation, slot, 1],
                        "crossover": [int(seed), generation, slot, 2],
                        "mutation": [int(seed), generation, slot, 3],
                        "structural": [int(seed), generation, slot, 4],
                        "interpreter": [int(seed), generation, slot, 5],
                    }
                    if generation == 0:
                        genome = gen0_genomes[slot]
                        slot_genome = (
                            InterpreterGenome.default()
                            if initial_interpreter is None
                            else initial_interpreter.copy()
                        )
                        mate_mode = "initial"
                        parent_ids: list[str] = []
                        crossover_rec = None
                        mut_changes: list = []
                        struct_rec = None
                        interp_crossover_rec = None
                        interp_mut_changes: list = []
                    else:
                        mate_rng = cppn_runner._rng(seeds["mate"])
                        do_cross = float(mate_rng.random()) < float(crossover_prob)
                        if do_cross:
                            p1 = pool[int(mate_rng.integers(0, len(pool)))]
                            same_sp = [
                                p
                                for p in pool
                                if p.species_id == p1.species_id
                                and p.candidate_id != p1.candidate_id
                            ]
                            diff_sp = [
                                p for p in pool if p.species_id != p1.species_id
                            ]
                            inter = float(mate_rng.random()) < float(
                                interspecies_mate_prob
                            )
                            if inter and diff_sp:
                                p2 = diff_sp[int(mate_rng.integers(0, len(diff_sp)))]
                                mate_mode = "interspecies_crossover"
                            elif same_sp:
                                p2 = same_sp[int(mate_rng.integers(0, len(same_sp)))]
                                mate_mode = "intraspecies_crossover"
                            else:
                                others = [
                                    p for p in pool if p.candidate_id != p1.candidate_id
                                ]
                                p2 = others[int(mate_rng.integers(0, len(others)))]
                                mate_mode = "fallback_crossover"
                            assert (
                                p1.displacement is not None
                                and p2.displacement is not None
                            )
                            pref: Literal["first", "second", "equal"] = (
                                "first"
                                if p1.displacement > p2.displacement
                                else (
                                    "second"
                                    if p2.displacement > p1.displacement
                                    else "equal"
                                )
                            )
                            parent_ids = [p1.candidate_id, p2.candidate_id]
                            genome, crossover_rec = crossover(
                                p1.genome,
                                p2.genome,
                                cppn_runner._rng(seeds["crossover"]),
                                preference=pref,
                                max_hidden=structural.max_hidden,
                                max_enabled_connections=structural.max_connections,
                            )
                            slot_genome, interp_crossover_rec = crossover_interpreter(
                                prev_slot_genomes[p1.candidate_id],
                                prev_slot_genomes[p2.candidate_id],
                                cppn_runner._rng(seeds["interpreter"]),
                            )
                        else:
                            p1 = pool[int(mate_rng.integers(0, len(pool)))]
                            mate_mode = "asexual"
                            parent_ids = [p1.candidate_id]
                            genome = p1.genome.copy()
                            slot_genome = prev_slot_genomes[p1.candidate_id].copy()
                            crossover_rec = None
                            interp_crossover_rec = None

                        genome, mut_changes = genome.mutate(
                            mutation, cppn_runner._rng(seeds["mutation"])
                        )
                        genome, struct_rec = genome.mutate_structure(
                            structural,
                            cppn_runner._rng(seeds["structural"]),
                            tracker,
                        )
                        slot_genome, interp_mut_changes = slot_genome.mutate(
                            float(slot_mutation_prob),
                            cppn_runner._rng([*seeds["interpreter"], 1]),
                        )

                    eval_res = evaluate_candidate(genome, slot_genome, stage, deadline)
                    if generation < s2_start:
                        for s2_key in stage2_only_metric_names:
                            if s2_key in eval_res and eval_res[s2_key] is not None:
                                raise ValueError(
                                    f"Stage-2-only field '{s2_key}' must be None during Stage 1 "
                                    f"(got {eval_res[s2_key]!r} at {cid})"
                                )
                    c_int = int(eval_res["control_intervals"])  # type: ignore[arg-type]
                    if c_int < 0:
                        raise ValueError(f"control_intervals must be >= 0 (got {c_int})")
                    cumulative_control_intervals += c_int
                    if generation >= s2_start:
                        cumulative_stage2_evals += 1
                    all_eval_results.append(eval_res)

                    gen_genomes.append(genome)
                    gen_slots.append(slot_genome)
                    pending_records.append(
                        {
                            "candidate_id": cid,
                            "generation": generation,
                            "stage": stage,
                            "slot": slot,
                            "selection_used_species": speciated,
                            "mate_mode": mate_mode,
                            "parent_ids": parent_ids,
                            "rng_seeds": seeds,
                            "crossover": crossover_rec,
                            "mutations": [asdict(ch) for ch in mut_changes],
                            "structural_mutation": struct_rec,
                            "interpreter_crossover": interp_crossover_rec,
                            "interpreter_mutations": interp_mut_changes,
                            "genotype": genome.to_dict(),
                            "interpreter_genotype": slot_genome.to_dict(),
                            "evaluation": eval_res,
                        }
                    )
                    completed += 1
                    status["completed_evaluations"] = completed
                    status["cumulative_control_intervals"] = cumulative_control_intervals
                    status["cumulative_stage2_evals"] = cumulative_stage2_evals
                    cppn_runner._remaining(deadline)

                sp_result = speciate(
                    gen_genomes,
                    compatibility,
                    representatives=representatives,
                    next_species_id=next_species_id,
                )
                current: list[LocomotionCandidate] = []
                next_slot_map: dict[str, InterpreterGenome] = {}
                for slot, rec in enumerate(pending_records):
                    sid = sp_result.assignments[slot]
                    ev = rec["evaluation"]  # type: ignore[assignment]
                    ordered_rec = {
                        "candidate_id": rec["candidate_id"],
                        "generation": rec["generation"],
                        "stage": rec["stage"],
                        "slot": rec["slot"],
                        "species_id": sid,
                        "selection_used_species": rec["selection_used_species"],
                        "mate_mode": rec["mate_mode"],
                        "parent_ids": rec["parent_ids"],
                        "rng_seeds": rec["rng_seeds"],
                        "crossover": rec["crossover"],
                        "mutations": rec["mutations"],
                        "structural_mutation": rec["structural_mutation"],
                        "interpreter_crossover": rec["interpreter_crossover"],
                        "interpreter_mutations": rec["interpreter_mutations"],
                        "genotype": rec["genotype"],
                        "interpreter_genotype": rec["interpreter_genotype"],
                        **ev,
                    }
                    stream.write(json.dumps(ordered_rec, allow_nan=False) + "\n")
                    cid_str = str(rec["candidate_id"])
                    next_slot_map[cid_str] = gen_slots[slot]
                    cand_obj = LocomotionCandidate(
                        cid_str,
                        slot,
                        gen_genomes[slot],
                        ev["status"],
                        ev["reason"],
                        ev["training_score"],
                        sid,
                    )
                    current.append(cand_obj)
                    # Champion selection strictly restricted to Stage 2 (generation >= stage2_start_gen).
                    if generation >= s2_start and cand_obj.status == "eligible":
                        assert cand_obj.displacement is not None
                        cand_key = (-float(cand_obj.displacement), generation, slot)
                        if best_s2_key is None or cand_key < best_s2_key:
                            best_s2_key = cand_key
                            best_s2_genome = gen_genomes[slot]
                            best_s2_slots = gen_slots[slot]
                            best_s2_info = dict(ordered_rec)
                stream.flush()

                elig_scores = [
                    float(c.displacement)
                    for c in current
                    if c.status == "eligible" and c.displacement is not None
                ]
                if not elig_scores:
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
                            "stage": stage,
                            "species_id": sp.species_id,
                            "size": len(sp_members),
                            "eligible_count": len(sp_elig),
                            "max_training_score": max(sp_elig) if sp_elig else "",
                            "median_training_score": (
                                float(np.median(sp_elig)) if sp_elig else ""
                            ),
                        }
                    )

                gen_summary = dict(
                    summarize_generation(
                        generation,
                        stage,
                        completed,
                        cumulative_control_intervals,
                        cumulative_stage2_evals,
                        pending_records,
                        current,
                        len(sp_result.species),
                    )
                )
                if generation < s2_start:
                    for s2_key in stage2_only_metric_names:
                        if gen_summary.get(s2_key) is not None:
                            raise ValueError(
                                f"Stage-2-only summary metric '{s2_key}' must be None during Stage 1"
                            )
                metric_rows.append(gen_summary)
                generation_timings.append(
                    {
                        "generation": generation,
                        "stage": stage,
                        "elapsed_seconds": time.perf_counter() - gen_t0,
                        "cumulative_control_intervals": cumulative_control_intervals,
                        "cumulative_stage2_evals": cumulative_stage2_evals,
                        "eligible_count": len(elig_scores),
                        "max_training_score": float(max(elig_scores)),
                    }
                )
                _write_arena_metrics(
                    out,
                    metric_rows,
                    metric_names=metric_names,
                    int_metric_names=int_metric_names,
                    stage2_only_metric_names=stage2_only_metric_names,
                )
                _write_csv(out / "species_summary.csv", species_rows)
                cppn_runner._write_json(out / "tracker.json", tracker.to_dict())
                cppn_runner._write_json(
                    out / "generation_timings.json", generation_timings
                )
                previous = current
                prev_slot_genomes = next_slot_map
                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)

        if verify_observed is not None:
            obs_meta = dict(verify_observed(all_eval_results))
            mutable_config_doc.update(obs_meta)
            status.update(obs_meta)

        if (
            best_s2_genome is None
            or best_s2_slots is None
            or best_s2_info is None
        ):
            raise LocomotionSelectionFailure("no_eligible_stage2_champion")

        champion_doc: dict[str, object] = {
            "schema_version": 1,
            "champion_id": best_s2_info["candidate_id"],
            "champion_generation": int(best_s2_info["generation"]),  # type: ignore[arg-type]
            "champion_stage": str(best_s2_info["stage"]),
            "champion_slot": int(best_s2_info["slot"]),  # type: ignore[arg-type]
            "champion_training_score": float(best_s2_info["training_score"]),  # type: ignore[arg-type]
            "champion_genotype": best_s2_genome.to_dict(),
            "interpreter_genotype": best_s2_slots.to_dict(),
        }
        cppn_runner._write_json(out / "champion.json", champion_doc)

        ab_elapsed = 0.0
        if run_champion_battery is not None:
            status["active_candidate"] = {"phase": "champion_battery"}
            cppn_runner._write_json(out / "status.json", status)
            ab_t0 = time.perf_counter()
            battery = run_champion_battery(
                best_s2_genome, best_s2_slots, best_s2_info, deadline
            )
            ab_elapsed = time.perf_counter() - ab_t0
            cppn_runner._write_json(out / "champion_battery.json", battery)

        cppn_runner._write_json(out / "config.json", mutable_config_doc)
        status["status"] = "completed"
        status["active_candidate"] = None
        status["completed_evaluations"] = planned
        status["elapsed_seconds"] = time.perf_counter() - started
        status["ablation_elapsed_seconds"] = ab_elapsed
        cppn_runner._write_json(out / "status.json", status)
    except _SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {
            "exception": failure_exception_name(exc),
            "message": str(exc),
        }
        cppn_runner._write_json(out / "status.json", status)
        raise
    return out


# ---------------------------------------------------------------------------
# Generic Split Pilot -> Production Orchestration (Delegates to run_suite_trials)
# ---------------------------------------------------------------------------


def execute_arena_suite(
    suite_dir: str | Path,
    *,
    tasks: Sequence[SuiteTrialTask],
    worker_module: str,
    worker_func: str,
    template_dict: Mapping[str, object],
    seeds: Sequence[int],
    conditions: Sequence[str],
    replicates: Sequence[str],
    suite_role: Literal["pilot", "production"],
    approved_budget: bool,
    suite_timeout_seconds: float,
    max_workers: int,
    extra_source_paths: Sequence[str | Path] = (),
    require_physics_backend: str | None = None,
    inline_callable: Callable[[object, Path], object] | None = None,
) -> Path:
    """Execute one fresh pilot or production suite via ``parallel_trials.run_suite_trials``."""
    workers = _validate_max_workers(max_workers)
    seeds_t = _seeds_tuple(seeds)
    current_bp = get_backend_provenance()
    check_required_physics_backend(current_bp, require_physics_backend)

    root = Path(suite_dir)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + float(suite_timeout_seconds)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "suite_role": suite_role,
        "status": "running",
        "template": dict(template_dict),
        "seeds": list(seeds_t),
        "conditions": list(conditions),
        "replicates": list(replicates),
        "suite_timeout_seconds": float(suite_timeout_seconds),
        "max_workers": workers,
        "cpu_count": os.cpu_count(),
        "power_status": get_power_status(),
        "approved_budget": bool(approved_budget),
        "completed_trials": 0,
        "total_trials": len(tasks),
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
    }
    cppn_runner._write_json(root / "suite.json", manifest)

    try:
        prov = build_arena_provenance(
            suite_deadline, extra_source_paths=extra_source_paths
        )
        manifest["provenance"] = prov
        manifest["backend_provenance"] = prov["backend_provenance"]
        cppn_runner._write_json(root / "suite.json", manifest)

        run_suite_trials(
            tasks=tasks,
            worker_module=worker_module,
            worker_func=worker_func,
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=float(suite_timeout_seconds),
            max_workers=workers,
            inline_callable=inline_callable,
        )

        # Verify backend_provenance recorded by run_suite_trials matches suite provenance.
        verify_backend_provenance_match(
            manifest["backend_provenance"],  # type: ignore[arg-type]
            prov["backend_provenance"],  # type: ignore[arg-type]
            label_left="suite_manifest",
            label_right="suite_provenance",
        )
        check_required_physics_backend(
            manifest["backend_provenance"],  # type: ignore[arg-type]
            require_physics_backend,
        )

        manifest["active_trial"] = None
        manifest["active_trials"] = []
        manifest["status"] = "trials_completed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        cppn_runner._write_json(root / "suite.json", manifest)
    except _SUITE_ERRORS as exc:
        manifest["active_trial"] = None
        manifest["active_trials"] = []
        manifest["status"] = "failed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        manifest["failure"] = {
            "exception": failure_exception_name(exc),
            "message": str(exc),
        }
        cppn_runner._write_json(root / "suite.json", manifest)
        raise
    return root


def verify_arena_pilot_gate(
    run_root: Path,
    *,
    expected_pilot_seeds: Sequence[int],
    expected_conditions: Sequence[str],
    expected_template_key: object,
    template_key_from_dict: Callable[[Mapping[str, object]], object],
    extra_source_paths: Sequence[str | Path] = (),
    deadline: float,
    require_physics_backend: str | None = None,
    verify_part_a_if_present: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    """Strictly verify pilot_gate.json, pilot_suite SHA-256, full provenance, and 4-key backend."""
    gate_path = run_root / "pilot_gate.json"
    pilot_suite_dir = run_root / "pilot_suite"
    _require(gate_path.exists(), f"missing {gate_path}; run --pilot first")
    _require(pilot_suite_dir.exists(), f"missing {pilot_suite_dir}; run --pilot first")

    gate = _read_json(gate_path)
    _require(
        gate.get("schema_version") == 1 and gate.get("passed") is True,
        "pilot_gate.json did not pass; production run refused",
    )
    pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
    expected_n = len(expected_pilot_seeds) * len(expected_conditions)
    _require(
        pilot_manifest["schema_version"] == 1
        and pilot_manifest["suite_role"] == "pilot"
        and pilot_manifest["status"] == "trials_completed"
        and _seeds_tuple(pilot_manifest["seeds"]) == _seeds_tuple(expected_pilot_seeds)
        and int(pilot_manifest["completed_trials"]) == expected_n
        and int(pilot_manifest["total_trials"]) == expected_n
        and pilot_manifest["failure"] is None,
        "pilot_suite/suite.json incomplete or invalid",
    )

    current_prov = build_arena_provenance(
        deadline, extra_source_paths=extra_source_paths
    )
    check_required_physics_backend(
        current_prov["backend_provenance"],  # type: ignore[arg-type]
        require_physics_backend,
    )
    verify_arena_provenance_match(
        gate["provenance"],
        pilot_manifest["provenance"],
        label_left="pilot_gate",
        label_right="pilot_suite",
    )
    verify_arena_provenance_match(
        pilot_manifest["provenance"],
        current_prov,
        label_left="pilot_suite",
        label_right="current_repo",
    )
    if "backend_provenance" not in pilot_manifest:
        raise ValueError("pilot_suite/suite.json missing backend_provenance")
    verify_backend_provenance_match(
        pilot_manifest["backend_provenance"],
        current_prov["backend_provenance"],  # type: ignore[arg-type]
        label_left="pilot_suite.backend_provenance",
        label_right="current_backend",
    )

    part_a_summary_path = run_root / "part_a" / "part_a_summary.json"
    if verify_part_a_if_present and part_a_summary_path.exists():
        part_a = _read_json(part_a_summary_path)
        _require(
            part_a.get("all_passed") is True,
            "part_a_summary.json did not pass",
        )
        verify_arena_provenance_match(
            part_a["provenance"],
            pilot_manifest["provenance"],
            label_left="part_a_summary",
            label_right="pilot_suite",
        )

    gate_key = template_key_from_dict(gate["template"])
    pilot_key = template_key_from_dict(pilot_manifest["template"])
    _require(
        gate_key == pilot_key and pilot_key == expected_template_key,
        "template config mismatch between pilot_gate, pilot_suite, and production",
    )

    _verify_pilot_suite_file_hashes(
        pilot_suite_dir, gate["pilot_suite_file_sha256"]
    )
    return gate, pilot_manifest


def run_split_pilot_production(
    *,
    mode: Literal["pilot", "production", "analyze_only"],
    run_root: str | Path,
    analysis_out_dir: str | Path | None,
    worker_module: str,
    worker_func: str,
    template_dict: Mapping[str, object],
    template_key: object,
    template_key_from_dict: Callable[[Mapping[str, object]], object],
    pilot_seeds: Sequence[int],
    production_seeds: Sequence[int],
    conditions: Sequence[str],
    replicates: Sequence[str],
    build_tasks: Callable[[Path, Sequence[int]], list[SuiteTrialTask]],
    trial_timeout_seconds: float,
    suite_timeout_seconds: float,
    compare_timeout_seconds: float,
    max_workers: int,
    approved_budget_for_seeds: Callable[[Sequence[int]], bool],
    run_part_a: Callable[[Path], dict[str, object]],
    verify_pilot_analysis: Callable[[Path, Path, float], dict[str, object]],
    pilot_operational_checks: Callable[[Path, Mapping[str, object]], Mapping[str, bool]],
    pilot_descriptive_stats: Callable[[Mapping[str, object]], Mapping[str, object]],
    run_unified_analysis: Callable[[Path, Path, float], dict[str, object]],
    extra_source_paths: Sequence[str | Path] = (),
    require_physics_backend: str | None = None,
    inline_callable: Callable[[object, Path], object] | None = None,
) -> dict[str, object]:
    """Generic split Pilot (seed 0) -> Production (seeds 1..N) -> Unified Analysis orchestrator."""
    workers = _validate_max_workers(max_workers)
    current_bp = get_backend_provenance()
    check_required_physics_backend(current_bp, require_physics_backend)

    root = Path(run_root)
    pilot_suite_dir = root / "pilot_suite"
    pilot_analysis_dir = root / "pilot_analysis"
    prod_suite_dir = root / "prod_suite"
    gate_path = root / "pilot_gate.json"
    final_analysis_dir = (
        root / "analysis" if analysis_out_dir is None else Path(analysis_out_dir)
    )

    if mode == "pilot":
        root.mkdir(parents=True, exist_ok=True)
        if pilot_suite_dir.exists() or pilot_analysis_dir.exists() or gate_path.exists():
            raise FileExistsError(
                f"pilot artifacts already exist under {root}; choose a fresh run_root"
            )

        part_a_dir = root / "part_a"
        part_a_summary_path = part_a_dir / "part_a_summary.json"
        if part_a_summary_path.exists():
            part_a = _read_json(part_a_summary_path)
            current_prov = build_arena_provenance(
                time.perf_counter() + 120.0, extra_source_paths=extra_source_paths
            )
            verify_arena_provenance_match(
                part_a["provenance"],
                current_prov,
                label_left="part_a_summary",
                label_right="current_repo",
            )
            _require(
                template_key_from_dict(part_a["template"]) == template_key,
                "existing part_a template does not match pilot template",
            )
        else:
            part_a = run_part_a(part_a_dir)

        if not part_a.get("all_passed"):
            halted_report: dict[str, object] = {
                "schema_version": 1,
                "passed": False,
                "halted_at": "part_a",
                "gates": {"part_a_passed": False},
                "part_a_passed": False,
                "template": dict(template_dict),
                "backend_provenance": current_bp,
                "power_status": get_power_status(),
            }
            cppn_runner._write_json(gate_path, halted_report)
            return halted_report

        pilot_tasks = build_tasks(pilot_suite_dir, pilot_seeds)
        execute_arena_suite(
            pilot_suite_dir,
            tasks=pilot_tasks,
            worker_module=worker_module,
            worker_func=worker_func,
            template_dict=template_dict,
            seeds=pilot_seeds,
            conditions=conditions,
            replicates=replicates,
            suite_role="pilot",
            approved_budget=approved_budget_for_seeds(pilot_seeds),
            suite_timeout_seconds=suite_timeout_seconds,
            max_workers=workers,
            extra_source_paths=extra_source_paths,
            require_physics_backend=require_physics_backend,
            inline_callable=inline_callable,
        )

        # Write pilot analysis strictly into separate pilot_analysis/ (never into pilot_suite/).
        pilot_ver = verify_pilot_analysis(
            pilot_suite_dir, pilot_analysis_dir, float(compare_timeout_seconds)
        )
        pilot_manifest = _read_json(pilot_suite_dir / "suite.json")

        trial_timings: list[dict[str, object]] = []
        for task in pilot_tasks:
            st = _read_json(task.out_dir / "status.json")
            trial_timings.append(
                {
                    "label": task.label,
                    "elapsed_seconds": float(st["elapsed_seconds"]),
                    "ablation_elapsed_seconds": float(
                        st.get("ablation_elapsed_seconds", 0.0)
                    ),
                }
            )
        max_pilot_trial_s = max(float(t["elapsed_seconds"]) for t in trial_timings)
        pilot_compare_s = float(pilot_ver["pilot_compare_elapsed_seconds"])  # type: ignore[arg-type]

        pessimistic_1wave_s = max_pilot_trial_s * CONTENTION_FACTOR
        trial_margin_ok = pessimistic_1wave_s * 3.0 <= float(trial_timeout_seconds)
        compare_margin_ok = (
            pilot_compare_s * 3.0 * 1.5 <= float(compare_timeout_seconds)
        )

        extra_gates = dict(pilot_operational_checks(pilot_suite_dir, pilot_ver))
        gates: dict[str, bool] = {
            "part_a_passed": bool(part_a["all_passed"]),
            "all_pilot_trials_completed": bool(
                int(pilot_ver["trials"]) == len(pilot_tasks)
            ),
            "initial_populations_match": bool(pilot_ver["initial_populations_match"]),
            "all_pilot_champion_replays_bit_exact": bool(
                int(pilot_ver["champion_replays_verified"]) == len(pilot_tasks)
                and pilot_ver["champion_replay_matches"] is True
            ),
            **extra_gates,
            "trial_timeout_margin_pessimistic_3x": bool(trial_margin_ok),
            "compare_timeout_margin_3x_1_5x": bool(compare_margin_ok),
        }
        file_hashes = _hash_directory_files(pilot_suite_dir)
        pilot_report: dict[str, object] = {
            "schema_version": 1,
            "passed": all(gates.values()),
            "operational_only_note": "ZERO fitness gating; gates verify operational & integrity contracts only.",
            "gates": gates,
            "cpu_count": os.cpu_count(),
            "workers": workers,
            "power_status": get_power_status(),
            "contention_factor_assumption": CONTENTION_FACTOR,
            "max_pilot_trial_seconds": float(max_pilot_trial_s),
            "pessimistic_prod_1wave_seconds": float(pessimistic_1wave_s),
            "pessimistic_prod_3x_seconds": float(pessimistic_1wave_s * 3.0),
            "trial_timeout_seconds": float(trial_timeout_seconds),
            "pilot_compare_seconds": float(pilot_compare_s),
            "projected_9trial_compare_1_5x_seconds": float(pilot_compare_s * 3.0 * 1.5),
            "compare_timeout_seconds": float(compare_timeout_seconds),
            "trial_timings": trial_timings,
            "template": dict(template_dict),
            "provenance": pilot_manifest["provenance"],
            "backend_provenance": pilot_manifest["backend_provenance"],
            "pilot_suite_file_count": len(file_hashes),
            "pilot_suite_file_sha256": file_hashes,
            "seed0_descriptive_stats": dict(pilot_descriptive_stats(pilot_ver)),
        }
        cppn_runner._write_json(gate_path, pilot_report)
        return pilot_report

    if mode == "production":
        if prod_suite_dir.exists():
            raise FileExistsError(f"prod_suite already exists: {prod_suite_dir}")
        if final_analysis_dir.exists():
            raise FileExistsError(
                f"analysis output dir already exists: {final_analysis_dir}"
            )
        verify_arena_pilot_gate(
            root,
            expected_pilot_seeds=pilot_seeds,
            expected_conditions=conditions,
            expected_template_key=template_key,
            template_key_from_dict=template_key_from_dict,
            extra_source_paths=extra_source_paths,
            deadline=time.perf_counter() + float(suite_timeout_seconds),
            require_physics_backend=require_physics_backend,
        )
        prod_tasks = build_tasks(prod_suite_dir, production_seeds)
        execute_arena_suite(
            prod_suite_dir,
            tasks=prod_tasks,
            worker_module=worker_module,
            worker_func=worker_func,
            template_dict=template_dict,
            seeds=production_seeds,
            conditions=conditions,
            replicates=replicates,
            suite_role="production",
            approved_budget=approved_budget_for_seeds(production_seeds),
            suite_timeout_seconds=suite_timeout_seconds,
            max_workers=workers,
            extra_source_paths=extra_source_paths,
            require_physics_backend=require_physics_backend,
            inline_callable=inline_callable,
        )
        return run_unified_analysis(
            root, final_analysis_dir, float(compare_timeout_seconds)
        )

    if mode == "analyze_only":
        if final_analysis_dir.exists():
            raise FileExistsError(
                f"analysis output dir already exists: {final_analysis_dir}"
            )
        return run_unified_analysis(
            root, final_analysis_dir, float(compare_timeout_seconds)
        )

    raise ValueError(f"unsupported mode: {mode!r}")


__all__ = [
    "ARENA_PROVENANCE_SOURCE_PATHS",
    "CONTENTION_FACTOR",
    "INELIGIBLE_PHYSICS_REASONS",
    "REQUIRED_BACKEND_PROVENANCE_KEYS",
    "ArenaWorld",
    "LocomotionCandidate",
    "LocomotionSelectionFailure",
    "SuiteTrialTask",
    "_SUITE_ERRORS",
    "_hash_directory_files",
    "_initial_uniform_genome",
    "_opt_float",
    "_profile0_active_differing_loci",
    "_read_csv",
    "_read_json",
    "_require",
    "_seed_uniform_scaffold",
    "_seeds_tuple",
    "_verify_pilot_suite_file_hashes",
    "_write_csv",
    "arena_provenance_identity",
    "build_arena_provenance",
    "check_required_physics_backend",
    "clone_adult_at_rest",
    "execute_arena_suite",
    "extract_backend_identity",
    "failure_exception_name",
    "get_backend_provenance",
    "get_power_status",
    "run_neat_curriculum_trial",
    "run_split_pilot_production",
    "run_suite_trials",
    "select_locomotion_parent_pool",
    "update_locomotion_representatives",
    "verify_arena_pilot_gate",
    "verify_arena_provenance_match",
    "verify_backend_provenance_match",
    "warmup_numba_kernels",
    "write_metrics_csv_npz",
]
