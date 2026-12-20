"""Step 2-A differentiated 3-tissue (stem/muscle/skeleton) 2D locomotion evolution suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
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
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation.neat_locomotion import (
    INELIGIBLE_PHYSICS_REASONS,
    LocomotionCandidate,
    LocomotionSelectionFailure,
    _provenance_identity,
    _read_csv,
    _read_json,
    _require,
    _write_csv,
    compute_trajectory_metrics,
    select_locomotion_parent_pool,
    update_locomotion_representatives,
)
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
    StructuralMutationConfig,
    crossover,
    speciate,
)
from simulation.differentiated_organism import (
    HOMOGENEOUS_PRESET,
    TISSUE_PRESETS,
    DifferentiatedOrganismWorld,
)
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

Condition = Literal["diff_neat_full", "homo_neat_full", "diff_neat_asexual"]
CONDITIONS: tuple[Condition, ...] = (
    "diff_neat_full",
    "homo_neat_full",
    "diff_neat_asexual",
)
SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first", "repeat")

_INPUT_SIZE = 18
_OUTPUT_SIZE = 11
_OUTPUT_IDS: tuple[int, ...] = tuple(range(18, 29))
_INITIAL_EDGE_COUNT = 33
_PROFILE_COLORS: dict[int, str] = {
    0: "#2ca02c",  # stem (green)
    1: "#d62728",  # muscle (crimson)
    2: "#1f4e79",  # skeleton (slate navy)
}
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
    "mean_stem_cells",
    "mean_muscle_cells",
    "mean_skeleton_cells",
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


@dataclass(frozen=True)
class DifferentiationArenaConfig:
    seed: int = 0
    condition: Condition = "diff_neat_full"
    population_size: int = 16
    generations: int = 10
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    control_steps: int = 185
    growth_until_interval: int = 35
    measure_start_interval: int = 65
    clamp_settling_contraction: bool = True
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = 2
    weight_init_scale: float = 1.0
    bias_init_scale: float = 1.0
    max_cells: int = 16
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 20.0
    trial_timeout_seconds: float = 540.0
    bond_normal_drag: float = 4.0
    quadratic_drag: float = 2.0
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 72, 1.0)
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
            ("initial_edge_count", 1),
            ("min_edges_per_output", 0),
            ("max_cells", 2),
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if not isinstance(self.clamp_settling_contraction, bool):
            raise ValueError("clamp_settling_contraction must be a bool")
        if self.min_edges_per_output > _INPUT_SIZE:
            raise ValueError(f"min_edges_per_output must be <= {_INPUT_SIZE}")
        if not (
            self.min_edges_per_output * _OUTPUT_SIZE
            <= self.initial_edge_count
            <= _INPUT_SIZE * _OUTPUT_SIZE
        ):
            raise ValueError(
                "initial_edge_count must be in "
                "[min_edges_per_output * output_size, input_size * output_size]"
            )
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
        eff_cross = (
            0.0 if self.condition == "diff_neat_asexual" else self.crossover_prob
        )
        if eff_cross > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for t_name in (
            "rollout_timeout_seconds",
            "trial_timeout_seconds",
            "weight_init_scale",
        ):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)
        for d_name in ("bond_normal_drag", "quadratic_drag", "bias_init_scale"):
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
        if self.structural.max_connections < self.initial_edge_count:
            raise ValueError(
                f"structural.max_connections must be >= {self.initial_edge_count}"
            )


def step2a_prime_template() -> DifferentiationArenaConfig:
    """Return the approved Step 2-A' unclamped sustained-locomotion arena configuration."""
    return DifferentiationArenaConfig(
        population_size=16,
        generations=15,
        selected_parents=6,
        control_steps=215,
        growth_until_interval=35,
        measure_start_interval=95,
        clamp_settling_contraction=False,
        initial_edge_count=66,
        min_edges_per_output=6,
        weight_init_scale=1.5,
        bias_init_scale=0.5,
        rollout_timeout_seconds=25.0,
        trial_timeout_seconds=720.0,
        structural=StructuralMutationConfig(0.12, 0.18, 12, 96, 1.5),
    )


def build_base_physics_config(
    config: DifferentiationArenaConfig,
) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=0.01,
        drag=1.0,
        spring_stiffness=HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=100.0,
        max_strain=HOMOGENEOUS_PRESET.max_strain,
        max_cells=config.max_cells,
        max_speed=10.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=config.bond_normal_drag,
        quadratic_drag=config.quadratic_drag,
    )


class _DifferentiatedArenaWorld(DifferentiatedOrganismWorld):
    """Experiment-scoped world enforcing growth_until_interval, optional clamp, and adult frozen drive."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        drive_off: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = False,
        growth_until_interval: int = 35,
        measure_start_interval: int = 65,
        clamp_settling_contraction: bool = True,
        frozen_commands: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(clamp_settling_contraction, bool):
            raise ValueError("clamp_settling_contraction must be a bool")
        if drive_off and frozen_commands is not None:
            raise ValueError("cannot combine drive_off=True with frozen_commands")
        self._growth_until_interval = int(growth_until_interval)
        self._measure_start_interval = int(measure_start_interval)
        self._clamp_settling_contraction = clamp_settling_contraction
        if frozen_commands is None:
            self._frozen_commands: dict[str, float] | None = None
        else:
            parsed_frozen: dict[str, float] = {}
            for cid, raw_v in frozen_commands.items():
                if (
                    not isinstance(raw_v, Real)
                    or isinstance(raw_v, bool)
                    or not math.isfinite(float(raw_v))
                ):
                    raise ValueError(f"frozen command for {cid} must be a finite real")
                parsed_frozen[str(cid)] = float(raw_v)
            self._frozen_commands = parsed_frozen
        super().__init__(
            genome,
            seed=seed,
            physics_dt=0.01,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
        )

    def _pre_birth_rejection(self, parent) -> str | None:
        if self.time >= self._growth_until_interval:
            return "growth_window_closed"
        return super()._pre_birth_rejection(parent)

    def _control_commands(self) -> dict[str, float]:
        cmds = super()._control_commands()
        if self._frozen_commands is not None:
            out: dict[str, float] = {}
            for c in self.cells:
                frozen_val = self._frozen_commands[c.id]
                out[c.id] = frozen_val if self.preset_for(c).can_contract else 0.0
            return out
        if (
            self._clamp_settling_contraction
            and self._growth_until_interval <= self.time < self._measure_start_interval
        ):
            return dict.fromkeys(cmds, 0.0)
        return cmds


def _morphology_and_tissue_metrics(world: DifferentiatedOrganismWorld) -> dict[str, object]:
    n_cells = len(world.cells)
    bonds = world.physics_solver.bonds
    degrees: Counter[str] = Counter()
    for bond in bonds:
        degrees[bond.first] += 1
        degrees[bond.second] += 1
    deg_vals = [degrees[c.id] for c in world.cells]
    max_deg = max(deg_vals) if deg_vals else 0
    branch_cells = sum(1 for d in deg_vals if d >= 3)
    prof_counts = Counter(int(c.profile) for c in world.cells)
    positions = np.array([c.position for c in world.cells], dtype=np.float64)
    com = np.mean(positions, axis=0)
    rg = float(np.sqrt(np.mean(np.sum(np.square(positions - com), axis=1))))
    return {
        "final_cells": n_cells,
        "bonds": len(bonds),
        "max_degree": int(max_deg),
        "branch_cells": int(branch_cells),
        "body_radius_gyration": rg,
        "stem_cells": int(prof_counts[0]),
        "muscle_cells": int(prof_counts[1]),
        "skeleton_cells": int(prof_counts[2]),
    }


def _command_waveform_metrics(
    cmd_history: Sequence[Sequence[float]], *, deadband: float = 1e-6
) -> tuple[int, float]:
    """Passive post-hoc observation metrics (sign flips & max peak-to-peak); never used in fitness."""
    if len(cmd_history) < 2:
        return 0, 0.0
    arr = np.asarray(cmd_history, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
        return 0, 0.0
    max_ptp = float(np.max(np.ptp(arr, axis=0)))
    total_flips = 0
    for col_idx in range(arr.shape[1]):
        col = arr[:, col_idx]
        sig = col[np.abs(col) > deadband]
        if sig.size >= 2:
            signs = np.sign(sig)
            total_flips += int(np.sum(signs[1:] != signs[:-1]))
    return total_flips, max_ptp


def _has_oscillating_cell(
    cmd_history: Sequence[Sequence[float]],
    *,
    deadband: float = 1e-6,
    min_flips: int = 2,
    min_ptp: float = 0.05,
) -> bool:
    """Return True iff at least one individual cell satisfies both flip and amplitude thresholds."""
    if len(cmd_history) < 2:
        return False
    arr = np.asarray(cmd_history, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
        return False
    for col_idx in range(arr.shape[1]):
        col = arr[:, col_idx]
        if float(np.ptp(col)) < min_ptp:
            continue
        sig = col[np.abs(col) > deadband]
        if sig.size >= 2:
            signs = np.sign(sig)
            if int(np.sum(signs[1:] != signs[:-1])) >= min_flips:
                return True
    return False


def evaluate_differentiated_candidate(
    genome: NEATGenome,
    config: DifferentiationArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
    world_factory: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Run one single continuous arena rollout; classify physical vs numerical/operational failures."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    phys = (
        build_base_physics_config(config)
        if physics_override is None
        else physics_override
    )
    is_homo = config.condition == "homo_neat_full"
    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    factory = _DifferentiatedArenaWorld if world_factory is None else world_factory
    extra_kw: dict[str, object] = {}
    if world_factory is None or not config.clamp_settling_contraction:
        extra_kw["clamp_settling_contraction"] = config.clamp_settling_contraction
    world = factory(
        genome.to_cppn(),
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=phys,
        homogeneous_mode=is_homo,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
        **extra_kw,
    )

    steady_start = (
        config.measure_start_interval + 5
        if config.control_steps - config.measure_start_interval >= 6
        else config.measure_start_interval
    )
    cmd_history: list[list[float]] = []
    com_history: list[np.ndarray] = [
        np.mean([c.position for c in world.cells], axis=0)
        if world.cells
        else np.zeros(2, dtype=np.float64)
    ]
    completed_steps = 0
    try:
        for step_idx in range(config.control_steps):
            world.step(deadline=mono_deadline)
            completed_steps += 1
            com_history.append(np.mean([c.position for c in world.cells], axis=0))
            if step_idx >= steady_start:
                snap = getattr(world, "last_completed_snapshot", None)
                if snap is not None:
                    cmd_history.append(
                        [float(c["applied_contraction"]) for c in snap["cells"]]
                    )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            prof_counts = Counter(int(c.profile) for c in world.cells)
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "completed_intervals": completed_steps,
                "displacement": None,
                "com_path_length": None,
                "straightness": None,
                "origin_com_shift": None,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "has_oscillating_cell": None,
                "final_cells": len(world.cells),
                "bonds": 0,
                "max_degree": 0,
                "branch_cells": 0,
                "body_radius_gyration": 0.0,
                "stem_cells": int(prof_counts[0]),
                "muscle_cells": int(prof_counts[1]),
                "skeleton_cells": int(prof_counts[2]),
            }
        raise

    traj = compute_trajectory_metrics(
        com_history, config.measure_start_interval, config.control_steps
    )
    morph = _morphology_and_tissue_metrics(world)  # type: ignore[arg-type]
    sign_flips, max_ptp = _command_waveform_metrics(cmd_history)
    has_osc = _has_oscillating_cell(cmd_history)
    return {
        "status": "eligible",
        "reason": None,
        "completed_intervals": completed_steps,
        **traj,
        "command_sign_flips": int(sign_flips),
        "command_max_ptp": float(max_ptp),
        "has_oscillating_cell": bool(has_osc),
        **morph,
    }


def _clone_differentiated_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: dict[str, object],
    config: DifferentiationArenaConfig,
    *,
    drive_off: bool,
    physics_config: InertialPhysicsConfig,
    homogeneous_mode: bool,
    frozen_commands: Mapping[str, float] | None = None,
) -> _DifferentiatedArenaWorld:
    adult = _DifferentiatedArenaWorld(
        cppn,
        seed=config.rollout_seed,
        drive_off=drive_off,
        max_cells=config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=homogeneous_mode,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
        clamp_settling_contraction=config.clamp_settling_contraction,
        frozen_commands=frozen_commands,
    )
    adult._recorded_cell_profiles.clear()
    cloned_cells = []
    max_order = -1
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        b_order = int(cell_rec["birth_order"])
        max_order = max(max_order, b_order)
        target_profile = 0 if homogeneous_mode else int(cell_rec["profile"])
        c_obj = adult._new_cell(
            b_order,
            cell_rec["position"],
            cell_rec["development_position"],
            float(cell_rec["energy"]),
            (0.0, 0.0),
            profile=target_profile,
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


def run_differentiated_ablation_assay(
    genome: NEATGenome,
    config: DifferentiationArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Replay champion to interval `measure_start_interval` and run 5 zero-velocity adult arms."""
    cppn = genome.to_cppn()
    base_phys = build_base_physics_config(config)
    iso_phys = replace(base_phys, bond_normal_drag=0.0, quadratic_drag=0.0)
    origin_homo = config.condition == "homo_neat_full"

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    dev_world = _DifferentiatedArenaWorld(
        cppn,
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=base_phys,
        homogeneous_mode=origin_homo,
        growth_until_interval=config.growth_until_interval,
        measure_start_interval=config.measure_start_interval,
        clamp_settling_contraction=config.clamp_settling_contraction,
    )
    dl = _mono_dl()
    for _ in range(config.measure_start_interval):
        dev_world.step(deadline=dl)
    adult_snap = dev_world.snapshot()
    frozen_map = {
        str(c["id"]): float(c["applied_contraction"])
        for c in adult_snap["cells"]  # type: ignore[index]
    }
    com_start_cont = np.mean([c.position for c in dev_world.cells], axis=0)

    dl = _mono_dl()
    for _ in range(config.control_steps - config.measure_start_interval):
        dev_world.step(deadline=dl)
    com_end_cont = np.mean([c.position for c in dev_world.cells], axis=0)
    continuous_disp = float(np.hypot(*(com_end_cont - com_start_cont)))

    baseline_arm = (
        "adult_drive_off"
        if config.clamp_settling_contraction
        else "adult_frozen_drive"
    )
    arms = (
        ("adult_propulsion_on", False, base_phys, origin_homo, None),
        ("adult_homogenized", False, base_phys, True, None),
        ("adult_frozen_drive", False, base_phys, origin_homo, frozen_map),
        ("adult_drive_off", True, base_phys, origin_homo, None),
        ("adult_isotropic", False, iso_phys, origin_homo, None),
    )
    measure_len = config.control_steps - config.measure_start_interval
    results: dict[str, object] = {
        "note": (
            "Adult arms branch from the exact developed body at measure_start_interval "
            "with zero initial cell velocities; adult_frozen_drive holds pre-measurement "
            "applied_contraction constant; adult_homogenized replaces all tissue presets "
            "and constraints with HOMOGENEOUS_PRESET."
        ),
        "baseline_arm": baseline_arm,
        "clamp_settling_contraction": config.clamp_settling_contraction,
        "continuous_displacement": continuous_disp,
        "measure_start_interval": config.measure_start_interval,
        "control_steps": config.control_steps,
        "cell_ids": [c["id"] for c in adult_snap["cells"]],
        "profiles": [int(c["profile"]) for c in adult_snap["cells"]],
        "bonds": adult_snap["bonds"],
        "final_cells": len(adult_snap["cells"]),
    }

    for arm_name, is_drive_off, arm_phys, arm_homo, arm_frozen in arms:
        arm_world = _clone_differentiated_adult_at_rest(
            cppn,
            adult_snap,
            config,
            drive_off=is_drive_off,
            physics_config=arm_phys,
            homogeneous_mode=arm_homo,
            frozen_commands=arm_frozen,
        )
        dl = _mono_dl()
        com_seq: list[np.ndarray] = [
            np.mean([c.position for c in arm_world.cells], axis=0)
        ]
        if is_drive_off:
            init_cmds = [0.0 for _ in adult_snap["cells"]]  # type: ignore[union-attr]
        else:
            init_cmds = [
                frozen_map[str(c["id"])] for c in adult_snap["cells"]  # type: ignore[index]
            ]
        command_series: list[list[float]] = [init_cmds]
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
                command_series.append(
                    [
                        float(c["applied_contraction"])
                        for c in arm_world.last_completed_snapshot["cells"]
                    ]
                )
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
                "command_series": command_series,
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
                "command_series": command_series,
            }
    return results


def _seed_sparse_scaffold(
    seed: int,
    *,
    initial_edge_count: int = _INITIAL_EDGE_COUNT,
    min_edges_per_output: int = 2,
) -> tuple[tuple[int, int], ...]:
    """Deterministically draw uniform input->output edges per seed."""
    rng = cppn_runner._rng([seed, 0, 0, 99])
    chosen: set[tuple[int, int]] = set()
    if min_edges_per_output > 0:
        for out_id in _OUTPUT_IDS:
            inputs = rng.choice(_INPUT_SIZE, size=min_edges_per_output, replace=False)
            for inp in inputs:
                chosen.add((int(inp), out_id))
    extra_needed = initial_edge_count - len(chosen)
    if extra_needed > 0:
        remaining = [
            (inp, out_id)
            for out_id in _OUTPUT_IDS
            for inp in range(_INPUT_SIZE)
            if (inp, out_id) not in chosen
        ]
        extra_indices = rng.choice(
            len(remaining), size=extra_needed, replace=False
        )
        for idx in extra_indices:
            chosen.add(remaining[int(idx)])
    return tuple(sorted(chosen))


def _initial_sparse_genome(
    rng: np.random.Generator,
    scaffold: Sequence[tuple[int, int]],
    tracker: InnovationTracker,
    *,
    weight_init_scale: float = 1.0,
    bias_init_scale: float = 1.0,
) -> NEATGenome:
    nodes = [
        NodeGene(
            out_id,
            "tanh" if out_id < 22 else "identity",
            float(rng.uniform(-bias_init_scale, bias_init_scale)),
        )
        for out_id in _OUTPUT_IDS
    ]
    connections = [
        ConnectionGene(
            src, dst, float(rng.uniform(-weight_init_scale, weight_init_scale))
        )
        for src, dst in scaffold
    ]
    cppn = CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, connections, _OUTPUT_IDS)
    return NEATGenome.from_cppn(cppn, tracker)


def _provenance(deadline: float) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        Path("experiments") / "body_observation" / "neat_differentiation.py",
        Path("experiments") / "body_observation" / "neat_locomotion.py",
        Path("simulation") / "differentiated_organism.py",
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


def _config_from_dict(data: dict[str, object]) -> DifferentiationArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))
    structural = StructuralMutationConfig(**raw.pop("structural"))
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))
    return DifferentiationArenaConfig(
        **raw,
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def _write_metrics(
    out_dir: Path,
    rows: list[tuple[int, int, int, int, float, float, int, float, int, float, float, float]],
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


def run_differentiation_trial(
    config: DifferentiationArenaConfig, out_dir: str | Path
) -> Path:
    """Run one bounded 3-tissue differentiation evolution trial + 4-arm ablation assay."""
    if not isinstance(config, DifferentiationArenaConfig):
        raise ValueError("config must be a DifferentiationArenaConfig")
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

    # All 3 conditions in Step 2-A use speciation=True; only diff_neat_asexual sets crossover_prob=0.0.
    speciated = True
    eff_crossover_prob = (
        0.0 if config.condition == "diff_neat_asexual" else config.crossover_prob
    )
    planned = config.population_size * (config.generations + 1)

    try:
        cppn_runner._remaining(deadline)
        scaffold = _seed_sparse_scaffold(
            config.seed,
            initial_edge_count=config.initial_edge_count,
            min_edges_per_output=config.min_edges_per_output,
        )
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_differentiated_3tissue_2d_locomotion",
                "config": asdict(config),
                "effective_crossover_prob": eff_crossover_prob,
                "selection_uses_species": speciated,
                "homogeneous_mode": config.condition == "homo_neat_full",
                "tissue_presets": {
                    str(pid): asdict(preset) for pid, preset in TISSUE_PRESETS.items()
                },
                "homogeneous_preset": asdict(HOMOGENEOUS_PRESET),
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
        metrics: list[
            tuple[int, int, int, int, float, float, int, float, int, float, float, float]
        ] = []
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
                            cppn_runner._rng([*words, 0]),
                            scaffold,
                            tracker,
                            weight_init_scale=config.weight_init_scale,
                            bias_init_scale=config.bias_init_scale,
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
                            same_sp = [
                                p for p in others if p.species_id == p1.species_id
                            ]
                            diff_sp = [
                                p for p in others if p.species_id != p1.species_id
                            ]
                            if same_sp and diff_sp:
                                if rng_sel.random() < config.interspecies_mate_prob:
                                    p2 = diff_sp[int(rng_sel.integers(len(diff_sp)))]
                                    mate_mode = "interspecies"
                                else:
                                    p2 = same_sp[int(rng_sel.integers(len(same_sp)))]
                                    mate_mode = "intraspecies"
                            elif not same_sp:
                                p2 = diff_sp[int(rng_sel.integers(len(diff_sp)))]
                                mate_mode = "interspecies_fallback"
                            else:
                                p2 = same_sp[int(rng_sel.integers(len(same_sp)))]
                                mate_mode = "intraspecies_only"
                            parent_ids = [p1.candidate_id, p2.candidate_id]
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

                    eval_res = evaluate_differentiated_candidate(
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
                stem_counts = [
                    int(r["evaluation"]["stem_cells"])  # type: ignore[index]
                    for r in pending_records
                ]
                musc_counts = [
                    int(r["evaluation"]["muscle_cells"])  # type: ignore[index]
                    for r in pending_records
                ]
                skel_counts = [
                    int(r["evaluation"]["skeleton_cells"])  # type: ignore[index]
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
                        float(np.mean(stem_counts)),
                        float(np.mean(musc_counts)),
                        float(np.mean(skel_counts)),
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

        cppn_runner._remaining(deadline)
        _write_metrics(out, metrics)
        _write_csv(out / "species_summary.csv", species_rows)
        cppn_runner._write_json(out / "parent_pools.json", parent_pools)
        cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

        assert best_overall_genome is not None and best_overall_info is not None
        ab_t0 = time.perf_counter()
        ablation = run_differentiated_ablation_assay(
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
            "champion_command_sign_flips": best_overall_info["command_sign_flips"],
            "champion_command_max_ptp": best_overall_info["command_max_ptp"],
            "final_cells": best_overall_info["final_cells"],
            "bond_count": best_overall_info["bonds"],
            "max_degree": best_overall_info["max_degree"],
            "branch_cells": best_overall_info["branch_cells"],
            "stem_cells": best_overall_info["stem_cells"],
            "muscle_cells": best_overall_info["muscle_cells"],
            "skeleton_cells": best_overall_info["skeleton_cells"],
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
    result = tuple(DifferentiationArenaConfig(seed=v).seed for v in values)
    _require(
        1 <= len(result) <= 5 and len(set(result)) == len(result),
        "seed plan must contain 1 to 5 distinct nonnegative integer seeds",
    )
    return result


def execute_differentiation_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    conditions: Sequence[Condition] = CONDITIONS,
    template: DifferentiationArenaConfig | None = None,
    suite_timeout_seconds: float = 14400.0,
) -> Path:
    """Execute primary and independent repeat trials sequentially under explicit deadlines."""
    seeds = _seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(CONDITIONS) and len(cond_tuple) == len(CONDITIONS),
        "conditions must be a permutation of CONDITIONS",
    )
    template = DifferentiationArenaConfig() if template is None else template
    if not isinstance(template, DifferentiationArenaConfig):
        raise ValueError("template must be a DifferentiationArenaConfig")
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
    preset_name = (
        "step2a_prime"
        if template == step2a_prime_template()
        else ("step2a" if template == DifferentiationArenaConfig() else "custom")
    )

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "preset": preset_name,
        "status": "running",
        "template": asdict(template),
        "seeds": seeds,
        "conditions": list(CONDITIONS),
        "execution_condition_order": list(cond_tuple),
        "replicates": list(REPLICATES),
        "suite_timeout_seconds": suite_timeout,
        "approved_budget": seeds == SEEDS
        and template in (DifferentiationArenaConfig(), step2a_prime_template()),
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
                    run_differentiation_trial(trial_cfg, out)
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


@dataclass(frozen=True)
class _LoadedDiffTrial:
    rows: list[dict[str, object]]
    initial_genotypes: list[dict[str, object]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    ablation: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: DifferentiationArenaConfig, suite_prov: dict[str, object]
) -> _LoadedDiffTrial:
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
        and cfg_doc["experiment"] == "neat_differentiated_3tissue_2d_locomotion"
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
    if expected_cfg.condition == "homo_neat_full":
        _require(
            ablation["adult_homogenized"] == ablation["adult_propulsion_on"],
            f"{path}: homo_neat_full adult_homogenized must match adult_propulsion_on",
        )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    mate_counts: Counter[str] = Counter()
    inelig_reasons: Counter[str] = Counter()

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

    initial_genotypes = [r["genotype"] for r in rows[: expected_cfg.population_size]]
    best_disp_overall = float(np.max(metrics["max_displacement"]))

    def _opt_float(v) -> float | None:
        return None if v is None else float(v)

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
        "final_mean_stem_cells": float(metrics["mean_stem_cells"][-1]),
        "final_mean_muscle_cells": float(metrics["mean_muscle_cells"][-1]),
        "final_mean_skeleton_cells": float(metrics["mean_skeleton_cells"][-1]),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "total_innovations": int(tracker_dict["next_innovation"]),
        "champion_id": ablation["champion_id"],
        "champion_cells": int(ablation["final_cells"]),
        "champion_stem_cells": int(ablation["stem_cells"]),
        "champion_muscle_cells": int(ablation["muscle_cells"]),
        "champion_skeleton_cells": int(ablation["skeleton_cells"]),
        "champion_bonds": int(ablation["bond_count"]),
        "champion_max_degree": int(ablation["max_degree"]),
        "champion_branch_cells": int(ablation["branch_cells"]),
        "champion_continuous_displacement": float(ablation["continuous_displacement"]),
        "champion_command_sign_flips": ablation.get("champion_command_sign_flips"),
        "champion_command_max_ptp": _opt_float(ablation.get("champion_command_max_ptp")),
        "oscillating_candidates": int(
            sum(
                1
                for r in rows
                if (
                    bool(r["has_oscillating_cell"])
                    if "has_oscillating_cell" in r
                    and r["has_oscillating_cell"] is not None
                    else (
                        (r.get("command_sign_flips") or 0) >= 2
                        and float(r.get("command_max_ptp") or 0.0) >= 0.05
                    )
                )
            )
        ),
        "champion_adult_propulsion_on": _opt_float(
            ablation["adult_propulsion_on"]["displacement"]
        ),
        "champion_adult_homogenized": _opt_float(
            ablation["adult_homogenized"]["displacement"]
        ),
        "champion_adult_frozen_drive": (
            _opt_float(ablation["adult_frozen_drive"]["displacement"])
            if "adult_frozen_drive" in ablation
            else None
        ),
        "champion_adult_drive_off": _opt_float(
            ablation["adult_drive_off"]["displacement"]
        ),
        "champion_adult_isotropic": _opt_float(
            ablation["adult_isotropic"]["displacement"]
        ),
        "mate_counts": dict(mate_counts),
    }
    return _LoadedDiffTrial(
        rows=rows,
        initial_genotypes=initial_genotypes,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        ablation=ablation,
        metrics=metrics,
        summary=trial_summary,
    )


def _select_gif_representative(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    """Prioritize differentiated conditions (diff_*) with positive active gain over baseline_arm."""
    if not entries:
        raise ValueError("entries must be nonempty")
    diff_active: list[tuple[float, float, str, int, str, dict[str, object]]] = []
    any_active: list[tuple[float, float, str, int, str, dict[str, object]]] = []
    fallback: list[tuple[float, str, int, str, dict[str, object]]] = []

    for cond, seed, ab in entries:
        baseline_key = str(ab.get("baseline_arm", "adult_drive_off"))
        if baseline_key not in ab:
            baseline_key = "adult_drive_off"
        p_raw = ab["adult_propulsion_on"]["displacement"]  # type: ignore[index]
        d_raw = ab[baseline_key]["displacement"]  # type: ignore[index]
        p_val = -1.0 if p_raw is None else float(p_raw)
        fallback.append((p_val, cond, seed, baseline_key, ab))
        if p_raw is not None and d_raw is not None:
            gain = float(p_raw) - float(d_raw)
            if gain > 1e-9:
                any_active.append((gain, float(p_raw), cond, seed, baseline_key, ab))
                if cond != "homo_neat_full":
                    diff_active.append((gain, float(p_raw), cond, seed, baseline_key, ab))

    if diff_active:
        gain, p_val, cond, seed, b_key, chosen = max(
            diff_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best differentiated active swimmer: {cond} seed {seed} "
            f"({chosen['champion_id']}, {chosen['final_cells']} cells, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_differentiated_active_gain",
                "baseline_arm": b_key,
                "active_gain": gain,
                "adult_propulsion_on": p_val,
            },
        )
    if any_active:
        gain, p_val, cond, seed, b_key, chosen = max(
            any_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best homogeneous active swimmer: {cond} seed {seed} "
            f"({chosen['champion_id']}, {chosen['final_cells']} cells, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_homogeneous_active_gain_fallback",
                "baseline_arm": b_key,
                "active_gain": gain,
                "adult_propulsion_on": p_val,
            },
        )
    p_val, cond, seed, b_key, chosen = max(fallback, key=lambda item: item[0])
    title = (
        f"Top adult-displacement candidate (non-active): {cond} seed {seed} "
        f"({chosen['champion_id']}, {chosen['final_cells']} cells)"
    )
    return (
        chosen,
        title,
        {
            "condition": cond,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "selection_basis": "passive_or_zero_gain_fallback",
            "baseline_arm": b_key,
            "active_gain": None,
            "adult_propulsion_on": None if p_val < 0 else p_val,
        },
    )


def _plot_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: dict[tuple[str, int], dict[str, np.ndarray]],
    ablations: dict[tuple[str, int], dict[str, object]],
    template: DifferentiationArenaConfig,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    colors = {
        "diff_neat_full": "tab:blue",
        "homo_neat_full": "tab:green",
        "diff_neat_asexual": "tab:orange",
    }
    labels = {
        "diff_neat_full": "diff_neat_full (3-tissue + crossover)",
        "homo_neat_full": "homo_neat_full (homogeneous + crossover)",
        "diff_neat_asexual": "diff_neat_asexual (3-tissue, asexual)",
    }
    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_max, ax_tiss, ax_sp, ax_ab = axes.flat

    for cond in CONDITIONS:
        max_stack = np.vstack([curves[(cond, s)]["max_displacement"] for s in seeds])
        sp_stack = np.vstack([curves[(cond, s)]["species_count"] for s in seeds])
        for idx in range(len(seeds)):
            ax_max.plot(
                generations, max_stack[idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )
            ax_sp.plot(
                generations, sp_stack[idx], color=colors[cond], alpha=0.2, linewidth=1.0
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

    win_str = f"{template.measure_start_interval}..{template.control_steps}"
    step_tag = (
        "Step 2-A' (Unclamped)"
        if not template.clamp_settling_contraction
        else "Step 2-A"
    )
    ax_max.set(
        title=f"Generation max displacement ||Δx_COM|| ({win_str})",
        xlabel="Generation",
        ylabel="Displacement",
    )
    ax_max.legend(fontsize=8)
    ax_max.grid(alpha=0.3)

    # Panel 2: Tissue composition trajectory in diff_neat_full
    stem_stack = np.vstack([curves[("diff_neat_full", s)]["mean_stem_cells"] for s in seeds])
    musc_stack = np.vstack([curves[("diff_neat_full", s)]["mean_muscle_cells"] for s in seeds])
    skel_stack = np.vstack([curves[("diff_neat_full", s)]["mean_skeleton_cells"] for s in seeds])
    ax_tiss.plot(
        generations,
        np.mean(stem_stack, axis=0),
        color=_PROFILE_COLORS[0],
        linewidth=2.2,
        label="Stem [P0: k=10, s=0.15, buds]",
    )
    ax_tiss.plot(
        generations,
        np.mean(musc_stack, axis=0),
        color=_PROFILE_COLORS[1],
        linewidth=2.2,
        label="Muscle [P1: k=10, s=0.35, no-bud]",
    )
    ax_tiss.plot(
        generations,
        np.mean(skel_stack, axis=0),
        color=_PROFILE_COLORS[2],
        linewidth=2.2,
        label="Skeleton [P2: k=30, s=0.0, rigid]",
    )
    ax_tiss.set(
        title="Mean tissue counts per body in diff_neat_full",
        xlabel="Generation",
        ylabel="Cells per organism",
    )
    ax_tiss.legend(fontsize=8)
    ax_tiss.grid(alpha=0.3)

    ax_sp.set(
        title="Active species count across generations",
        xlabel="Generation",
        ylabel="Species count",
    )
    ax_sp.legend(fontsize=8)
    ax_sp.grid(alpha=0.3)

    # Panel 4: 4-arm ablation on diff_neat_full champions
    ref_ab = ablations[("diff_neat_full", seeds[0])]
    baseline_key = str(ref_ab.get("baseline_arm", "adult_drive_off"))
    if baseline_key not in ref_ab:
        baseline_key = "adult_drive_off"
    baseline_label = (
        "Frozen-Drive" if baseline_key == "adult_frozen_drive" else "Drive OFF"
    )
    x_pos = np.arange(len(seeds))
    width = 0.20
    p_vals = [
        float(ablations[("diff_neat_full", s)]["adult_propulsion_on"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    h_vals = [
        float(ablations[("diff_neat_full", s)]["adult_homogenized"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    d_vals = [
        float(ablations[("diff_neat_full", s)][baseline_key]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    i_vals = [
        float(ablations[("diff_neat_full", s)]["adult_isotropic"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    ax_ab.bar(x_pos - 1.5 * width, p_vals, width, label="Propulsion ON (3-tissue)", color="tab:blue")
    ax_ab.bar(x_pos - 0.5 * width, h_vals, width, label="Homogenized (k=10, s=0.20)", color="tab:olive")
    ax_ab.bar(x_pos + 0.5 * width, d_vals, width, label=baseline_label, color="tab:gray")
    ax_ab.bar(x_pos + 1.5 * width, i_vals, width, label="Isotropic", color="tab:red")
    ax_ab.set_xticks(x_pos, [f"seed {s}" for s in seeds])
    ax_ab.set(
        title="Adult causal ablation on diff_neat_full champions",
        ylabel=f"Adult displacement (t={win_str})",
    )
    ax_ab.legend(fontsize=7.5)
    ax_ab.grid(alpha=0.3, axis="y")

    fig.suptitle(f"{step_tag} Differentiated 3-Tissue (Stem / Muscle / Skeleton) 2D Locomotion Evolution")
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=130)
    finally:
        plt.close(fig)


def _plot_anatomy_gallery(
    path: Path,
    seeds: tuple[int, ...],
    ablations: dict[tuple[str, int], dict[str, object]],
) -> None:
    nrows = len(CONDITIONS)
    ncols = len(seeds)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 4.0 * nrows), squeeze=False
    )

    for r_idx, cond in enumerate(CONDITIONS):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            ab = ablations[(cond, seed)]
            cell_ids: list[str] = ab["cell_ids"]  # type: ignore[assignment]
            profiles: list[int] = ab["profiles"]  # type: ignore[assignment]
            bonds: list[list[str]] = ab["bonds"]  # type: ignore[assignment]
            idx_map = {cid: i for i, cid in enumerate(cell_ids)}
            prof_map = {cid: p for cid, p in zip(cell_ids, profiles)}

            arm_frames = ab["adult_propulsion_on"]["frames"]  # type: ignore[index]
            end_pts = np.asarray(arm_frames[-1]["positions"], dtype=np.float64)
            com_pts = np.asarray([f["com"] for f in arm_frames], dtype=np.float64)

            pad = 0.9
            x_lo, x_hi = float(np.min(end_pts[:, 0])) - pad, float(np.max(end_pts[:, 0])) + pad
            y_lo, y_hi = float(np.min(end_pts[:, 1])) - pad, float(np.max(end_pts[:, 1])) + pad
            span = max(x_hi - x_lo, y_hi - y_lo, 2.6)
            xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
            ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
            ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.25)

            for u, v in bonds:
                pu, pv = end_pts[idx_map[u]], end_pts[idx_map[v]]
                has_skel = prof_map[u] == 2 or prof_map[v] == 2
                ax.plot(
                    [pu[0], pv[0]],
                    [pu[1], pv[1]],
                    color="#10253f" if has_skel else "#333333",
                    linewidth=3.2 if has_skel else 2.0,
                    zorder=3,
                )
            for pt, prof in zip(end_pts, profiles):
                col = "#7b8a8b" if cond == "homo_neat_full" else _PROFILE_COLORS[prof]
                circ = patches.Circle(
                    (float(pt[0]), float(pt[1])),
                    radius=0.5,
                    facecolor=col,
                    edgecolor="black",
                    linewidth=1.0,
                    alpha=0.68,
                    zorder=4,
                )
                ax.add_patch(circ)

            ax.plot(com_pts[:, 0], com_pts[:, 1], color="gold", linewidth=2.0, zorder=5)
            ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=40, zorder=6)
            b_key = str(ab.get("baseline_arm", "adult_drive_off"))
            if b_key not in ab:
                b_key = "adult_drive_off"
            b_tag = "fr" if b_key == "adult_frozen_drive" else "off"
            p_disp = ab["adult_propulsion_on"]["displacement"]  # type: ignore[index]
            h_disp = ab["adult_homogenized"]["displacement"]  # type: ignore[index]
            d_disp = ab[b_key]["displacement"]  # type: ignore[index]
            p_str = "inelig" if p_disp is None else f"{float(p_disp):.4f}"
            h_str = "inelig" if h_disp is None else f"{float(h_disp):.4f}"
            d_str = "inelig" if d_disp is None else f"{float(d_disp):.4f}"
            flips = ab.get("champion_command_sign_flips", 0)
            p_counts = Counter(profiles)
            ax.set_title(
                f"{cond} | seed {seed} ({ab['champion_id']}, flips={flips})\n"
                f"S:{p_counts[0]} M:{p_counts[1]} K:{p_counts[2]} | "
                f"on={p_str}, homo={h_str}, {b_tag}={d_str}",
                fontsize=8.2,
            )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Stem [P0]", markerfacecolor=_PROFILE_COLORS[0], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Muscle [P1]", markerfacecolor=_PROFILE_COLORS[1], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Skeleton [P2]", markerfacecolor=_PROFILE_COLORS[2], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Homogeneous", markerfacecolor="#7b8a8b", markersize=9),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("Step 2-A Champion Anatomy Gallery (Tissue Differentiation & COM Trails)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def _save_best_gaits_gif(
    path: Path,
    champion_ablation: dict[str, object],
    *,
    label_prefix: str,
    fps: int = 12,
) -> None:
    baseline_key = str(champion_ablation.get("baseline_arm", "adult_drive_off"))
    if baseline_key not in champion_ablation:
        baseline_key = "adult_drive_off"
    baseline_title = (
        "Frozen-Drive Control"
        if baseline_key == "adult_frozen_drive"
        else "Drive OFF Control"
    )
    arms = (
        ("adult_propulsion_on", "3-Tissue Propulsion ON", False),
        ("adult_homogenized", "Homogenized (k=10, s=0.20)", True),
        (baseline_key, baseline_title, False),
        ("adult_isotropic", "Isotropic Drag Control", False),
    )
    cell_ids: list[str] = champion_ablation["cell_ids"]  # type: ignore[assignment]
    profiles: list[int] = champion_ablation["profiles"]  # type: ignore[assignment]
    bonds: list[list[str]] = champion_ablation["bonds"]  # type: ignore[assignment]
    idx_map = {cid: i for i, cid in enumerate(cell_ids)}
    prof_map = {cid: p for cid, p in zip(cell_ids, profiles)}
    n_frames = max(
        len(champion_ablation[arm_key]["frames"]) for arm_key, _, _ in arms  # type: ignore[index]
    )

    fig = plt.figure(figsize=(10.6, 10.2))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 0.72])
    spatial_axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    ax_wave = fig.add_subplot(gs[2, :])
    panel_artists = []

    for ax, (arm_key, title, force_gray) in zip(spatial_axes, arms):
        arm_frames = champion_ablation[arm_key]["frames"]  # type: ignore[index]
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        start_pts = all_pts[0]
        com_pts = np.array([f["com"] for f in arm_frames], dtype=np.float64)
        pad = 0.9
        x_lo, x_hi = float(np.min(all_pts[:, :, 0])) - pad, float(np.max(all_pts[:, :, 0])) + pad
        y_lo, y_hi = float(np.min(all_pts[:, :, 1])) - pad, float(np.max(all_pts[:, :, 1])) + pad
        span = max(x_hi - x_lo, y_hi - y_lo, 2.6)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        # Static t=start dashed ghost silhouette for honest scale & movement comparison
        for u, v in bonds:
            pu, pv = start_pts[idx_map[u]], start_pts[idx_map[v]]
            ax.plot(
                [pu[0], pv[0]],
                [pu[1], pv[1]],
                color="#888888",
                linewidth=1.1,
                linestyle="--",
                alpha=0.35,
                zorder=1,
            )
        for pt in start_pts:
            ghost = patches.Circle(
                (float(pt[0]), float(pt[1])),
                radius=0.5,
                facecolor="none",
                edgecolor="#666666",
                linewidth=0.9,
                linestyle="--",
                alpha=0.35,
                zorder=1,
            )
            ax.add_patch(ghost)

        # 1 cell-diameter (1.0) reference scale bar in lower-left corner
        sb_x = xm - 0.5 * span + 0.35
        sb_y = ym - 0.5 * span + 0.30
        ax.plot([sb_x, sb_x + 1.0], [sb_y, sb_y], color="black", linewidth=2.2, zorder=6)
        ax.text(sb_x + 0.5, sb_y + 0.12, "1 cell (1.0)", fontsize=7.0, ha="center", zorder=6)
        ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=45, zorder=2)

        b_lines = []
        for u, v in bonds:
            has_skel = (not force_gray) and (prof_map[u] == 2 or prof_map[v] == 2)
            line = ax.plot(
                [],
                [],
                color="#10253f" if has_skel else "#333333",
                linewidth=3.2 if has_skel else 2.0,
                zorder=3,
            )[0]
            b_lines.append(line)

        circles = []
        for prof in profiles:
            col = "#7b8a8b" if force_gray else _PROFILE_COLORS[prof]
            circ = patches.Circle(
                (0.0, 0.0),
                radius=0.5,
                facecolor=col,
                edgecolor="black",
                linewidth=1.0,
                alpha=0.65,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)

        com_line = ax.plot([], [], color="gold", linewidth=2.0, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=9.2)
        panel_artists.append(
            (arm_frames, com_pts, title, b_lines, circles, com_line, com_dot, title_obj)
        )

    # Bottom full-resolution waveform + ||ΔCOM(t)|| panel (artists created once, cursor reused)
    on_data = champion_ablation["adult_propulsion_on"]  # type: ignore[index]
    base_data = champion_ablation[baseline_key]  # type: ignore[index]
    t_start = int(champion_ablation.get("measure_start_interval", 0))  # type: ignore[arg-type]
    cmd_arr = np.asarray(on_data.get("command_series", []), dtype=np.float64)
    t_end = int(
        champion_ablation.get(
            "control_steps", t_start + max(1, cmd_arr.shape[0] - 1)
        )  # type: ignore[arg-type]
    )
    if cmd_arr.ndim == 2 and cmd_arr.shape[0] > 0:
        t_full = t_start + np.arange(cmd_arr.shape[0], dtype=np.float64)
        for c_i, prof in enumerate(profiles):
            ax_wave.plot(
                t_full,
                cmd_arr[:, c_i],
                color=_PROFILE_COLORS[prof],
                linewidth=1.2,
                alpha=0.72,
            )
    ax_wave.set_xlim(float(t_start), float(max(t_start + 1, t_end)))
    ax_wave.axhline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    ax_wave.set_ylim(-1.08, 1.08)
    ax_wave.set_xlabel("Control interval", fontsize=8.5)
    ax_wave.set_ylabel("applied_contraction", fontsize=8.5)
    ax_wave.grid(True, alpha=0.25)

    ax_disp = ax_wave.twinx()
    on_frames = on_data["frames"]
    on_t = np.asarray([f["interval"] for f in on_frames], dtype=np.float64)
    on_coms = np.asarray([f["com"] for f in on_frames], dtype=np.float64)
    on_disp_curve = np.hypot(*(on_coms - on_coms[0]).T)
    base_frames = base_data["frames"]
    base_t = np.asarray([f["interval"] for f in base_frames], dtype=np.float64)
    base_coms = np.asarray([f["com"] for f in base_frames], dtype=np.float64)
    base_disp_curve = np.hypot(*(base_coms - base_coms[0]).T)
    ax_disp.plot(on_t, on_disp_curve, color="darkgoldenrod", linewidth=2.0, label="||ΔCOM|| ON")
    ax_disp.plot(base_t, base_disp_curve, color="#555555", linewidth=1.4, linestyle="--", label=f"||ΔCOM|| {baseline_title}")
    ax_disp.set_ylabel("||ΔCOM||", color="darkgoldenrod", fontsize=8.5)
    ax_disp.legend(loc="upper left", fontsize=7.5)
    flips_val = champion_ablation.get("champion_command_sign_flips", 0)
    ptp_val = float(champion_ablation.get("champion_command_max_ptp") or 0.0)
    ax_wave.set_title(
        f"Adult propulsion ON cell contractions & ||ΔCOM|| "
        f"(continuous steady sign_flips={flips_val}, max_ptp={ptp_val:.3f})",
        fontsize=8.6,
    )
    time_cursor = ax_wave.axvline(float(t_start), color="crimson", linewidth=1.6, zorder=7)

    suptitle = fig.suptitle(f"{label_prefix} (interval = {t_start})", fontsize=10.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        interval_num = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        time_cursor.set_xdata([float(interval_num), float(interval_num)])
        suptitle.set_text(
            f"{label_prefix} (interval = {interval_num} | Dashed=t0 ghost, Green=Stem, Red=Muscle, Navy=Skeleton)"
        )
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


def compare_differentiation_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float = 240.0,
    expected_preset: str | None = None,
) -> dict[str, object]:
    """Read-only semantic comparator and 3-artifact PNG/GIF renderer."""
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
        preset_name = (
            "step2a_prime"
            if template == step2a_prime_template()
            else ("step2a" if template == DifferentiationArenaConfig() else "custom")
        )
        if "preset" in manifest:
            _require(
                manifest["preset"] == preset_name,
                f"manifest preset {manifest['preset']} disagrees with template ({preset_name})",
            )
        if expected_preset is not None:
            _require(
                preset_name == expected_preset,
                f"suite preset mismatch: expected {expected_preset}, got {preset_name}",
            )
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
        self_rel = str(Path("experiments") / "body_observation" / "neat_differentiation.py")
        current_prov = _provenance_identity(_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in suite_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(
            current_core == suite_core,
            "comparison requires unchanged core sources",
        )
        runner_source_matches = current_prov["sources"] == suite_prov["sources"]

        curves: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        ablations: dict[tuple[str, int], dict[str, object]] = {}
        ablation_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        restored_genotypes = 0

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

                seed_best[condition] = float(
                    first.summary["best_overall_displacement"]  # type: ignore[arg-type]
                )
                seed_sp[condition] = int(
                    first.summary["final_species_count"]  # type: ignore[arg-type]
                )
                del first, repeat

            paired.append(
                {
                    "seed": seed,
                    "best_diff_neat_full": seed_best["diff_neat_full"],
                    "best_homo_neat_full": seed_best["homo_neat_full"],
                    "best_diff_neat_asexual": seed_best["diff_neat_asexual"],
                    "species_diff_neat_full": seed_sp["diff_neat_full"],
                    "species_homo_neat_full": seed_sp["homo_neat_full"],
                    "species_diff_neat_asexual": seed_sp["diff_neat_asexual"],
                    "diff_minus_homo_best": seed_best["diff_neat_full"]
                    - seed_best["homo_neat_full"],
                    "diff_full_minus_asexual_best": seed_best["diff_neat_full"]
                    - seed_best["diff_neat_asexual"],
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_comparison(out / "comparison.png", seeds, curves, ablations, template)
        cppn_runner._remaining(deadline)
        _plot_anatomy_gallery(out / "anatomy_gallery.png", seeds, ablations)
        cppn_runner._remaining(deadline)
        gif_ablation, gif_label, gif_meta = _select_gif_representative(ablation_entries)
        _save_best_gaits_gif(
            out / "best_gaits.gif",
            gif_ablation,
            label_prefix=gif_label,
        )
        cppn_runner._remaining(deadline)

        condition_aggregates: dict[str, dict[str, float | None]] = {}
        for cond in CONDITIONS:
            cond_rows = [r for r in per_trial if r["condition"] == cond]
            p_list = [
                float(r["champion_adult_propulsion_on"])
                for r in cond_rows
                if r["champion_adult_propulsion_on"] is not None
            ]
            h_list = [
                float(r["champion_adult_homogenized"])
                for r in cond_rows
                if r["champion_adult_homogenized"] is not None
            ]
            f_list = [
                float(r["champion_adult_frozen_drive"])
                for r in cond_rows
                if r.get("champion_adult_frozen_drive") is not None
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
                "mean_final_stem_cells": float(
                    np.mean([r["final_mean_stem_cells"] for r in cond_rows])
                ),
                "mean_final_muscle_cells": float(
                    np.mean([r["final_mean_muscle_cells"] for r in cond_rows])
                ),
                "mean_final_skeleton_cells": float(
                    np.mean([r["final_mean_skeleton_cells"] for r in cond_rows])
                ),
                "max_developed_cells": int(
                    max(int(r["final_max_cells"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_ineligible": int(
                    sum(int(r["total_ineligible"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "total_oscillating_candidates": int(
                    sum(int(r["oscillating_candidates"]) for r in cond_rows)  # type: ignore[arg-type]
                ),
                "mean_champion_sign_flips": float(
                    np.mean([float(r["champion_command_sign_flips"] or 0) for r in cond_rows])
                ),
                "mean_champion_adult_propulsion_on": (
                    float(np.mean(p_list)) if p_list else None
                ),
                "mean_champion_adult_homogenized": (
                    float(np.mean(h_list)) if h_list else None
                ),
                "mean_champion_adult_frozen_drive": (
                    float(np.mean(f_list)) if f_list else None
                ),
                "mean_champion_adult_drive_off": (
                    float(np.mean(d_list)) if d_list else None
                ),
                "max_champion_adult_isotropic": (
                    float(np.max(i_list)) if i_list else None
                ),
            }

        planned = template.population_size * (template.generations + 1)
        approved = seeds == SEEDS and template in (
            DifferentiationArenaConfig(),
            step2a_prime_template(),
        )
        summary: dict[str, object] = {
            "status": "completed",
            "preset": preset_name,
            "approved_budget": approved,
            "runner_source_matches_current": runner_source_matches,
            "comparison_scope": (
                "two single-factor pairs pivoted on diff_neat_full: "
                "diff_neat_full vs homo_neat_full (3-tissue preset system package vs homogeneous soft tissue), "
                "diff_neat_full vs diff_neat_asexual (crossover effect under 3-tissue differentiation)"
            ),
            "trials": expected_trials,
            "repeat_pairs": len(seeds) * len(CONDITIONS),
            "candidate_rollouts": expected_trials * planned,
            "ablation_rollouts": expected_trials * 6,
            "restored_genotypes": restored_genotypes,
            "repeat_matches": True,
            "initial_populations_match": True,
            "matplotlib_version": version("matplotlib"),
            "pillow_version": version("pillow"),
            "suite_elapsed_seconds": float(manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "gif_representative": gif_meta,
            "diff_beats_homo_seeds": int(
                sum(r["diff_minus_homo_best"] > 0 for r in paired)  # type: ignore[misc]
            ),
            "diff_full_beats_asexual_seeds": int(
                sum(r["diff_full_minus_asexual_best"] > 0 for r in paired)  # type: ignore[misc]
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
        "--preset",
        choices=("step2a", "step2a_prime"),
        default=None,
        help="Experiment configuration preset (default: step2a when --execute is set).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the 18-trial differentiation suite before comparison.",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=14400.0,
        help="Cooperative suite-wide deadline in seconds (default: 14400.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=240.0,
        help="Cooperative comparison/plotting deadline in seconds (default: 240.0).",
    )
    args = parser.parse_args(argv)
    if args.execute:
        eff_preset = args.preset or "step2a"
        chosen_template = (
            step2a_prime_template()
            if eff_preset == "step2a_prime"
            else DifferentiationArenaConfig()
        )
        execute_differentiation_suite(
            args.run_root,
            template=chosen_template,
            suite_timeout_seconds=args.suite_timeout,
        )
    summary = compare_differentiation_suite(
        args.run_root,
        args.out_dir,
        compare_timeout_seconds=args.compare_timeout,
        expected_preset=args.preset,
    )
    print(
        f"Differentiation comparison completed: {summary['trials']} trials verified, "
        f"repeat_matches={summary['repeat_matches']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
