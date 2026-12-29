"""Strategy D Isolated-Arena Track Slice 8: 360-deg omnidirectional steering & moving-beacon orbit pursuit."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Integral, Real
from operator import attrgetter
import os
from pathlib import Path
import platform
import sys
import time
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation import neat_taxis_evolution as nt
from experiments.body_observation.neat_differentiation import (
    _command_waveform_metrics,
    _has_oscillating_cell,
)
from experiments.body_observation.neat_locomotion import (
    INELIGIBLE_PHYSICS_REASONS,
    LocomotionCandidate,
    LocomotionSelectionFailure,
    _provenance_identity,
    _read_csv,
    _read_json,
    _require,
    _write_csv,
    select_locomotion_parent_pool,
    update_locomotion_representatives,
)
from experiments.body_observation.parallel_trials import (
    SuiteTrialTask,
    failure_exception_name,
    run_suite_trials,
)
from experiments.common.metrics import write_metrics_csv_npz
from experiments.cppn_diagnostic import runner as cppn_runner
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
    BendingOrganismWorld,
)
from simulation.cppn import (
    CompatibilityConfig,
    ConnectionGene,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    NEATGenome,
    StructuralMutationConfig,
    crossover,
    speciate,
)
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

OmniCondition = Literal[
    "homo_balanced_3dir",
    "homo_orbit_chase",
    "diff_balanced_3dir",
    "diff_orbit_chase",
    "homo_mean_only_control",
]
OMNI_CONDITIONS: tuple[OmniCondition, ...] = (
    "homo_balanced_3dir",
    "homo_orbit_chase",
    "diff_balanced_3dir",
    "diff_orbit_chase",
    "homo_mean_only_control",
)
PRODUCTION_SEEDS: tuple[int, ...] = (0, 1, 2)
PILOT_REPLICATES: tuple[str, ...] = ("first", "repeat")
PRODUCTION_REPLICATES: tuple[str, ...] = ("first",)
PRODUCTION_TRIALS: tuple[tuple[str, OmniCondition, int], ...] = tuple(
    (rep, arm, seed)
    for rep in PRODUCTION_REPLICATES
    for arm in OMNI_CONDITIONS
    for seed in PRODUCTION_SEEDS
)

_ORBIT_360_STEPS = 480
_ORBIT_4QUAD_SWEEP_DEG = 90.0
_ORBIT_360_SWEEP_DEG = 360.0
_ORBIT_STEP_RATE_DEG = 0.75

ORBIT_4QUAD_EPISODES: tuple[tuple[str, float, int], ...] = (
    ("ep0_0_ccw", 0.0, 1),
    ("ep1_180_ccw", 180.0, 1),
    ("ep2_0_cw", 0.0, -1),
    ("ep3_180_cw", 180.0, -1),
)

SHARED_STATIC_ARMS: tuple[str, ...] = (
    "static_train_3dir",
    "static_heldout_3dir",
    "static_gradient_inverted",
    "static_field_ablated",
    "static_adult_iso",
)
SHARED_ORBIT_ARMS: tuple[str, ...] = (
    "orbit_4quad_live",
    "orbit_4quad_fixed_start",
    "orbit_4quad_fixed_mid",
    "orbit_4quad_gradient_inverted",
    "orbit_4quad_field_ablated",
)

SLICE7_PARITY_EXPECTED: dict[int, tuple[str, float]] = {
    0: ("g17:i19", 0.35746082836770593),
    1: ("g25:i6", 0.9470820670000922),
    2: ("g22:i3", 0.39318045973700677),
}

STATIC_MULTI_THETA = 0.25
STATIC_PARTIAL_THETA = 0.10
ORBIT_MIN_THETA = 0.10
ORBIT_TRACK_GAIN_THETA = 0.02
ORBIT_PARTIAL_THETA = 0.05

_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_STEM_COLOR = "#1f77b4"
_MUSCLE_COLOR = "#d62728"
_SKELETON_COLOR = "#7f7f7f"
_BOND_COLOR = "#222222"
_BEACON_COLOR = "#e63946"
_ARC_COLOR = "#9b5de5"

_METRIC_NAMES = (
    "generation",
    "evaluations",
    "eligible_count",
    "ineligible_count",
    "max_training_score",
    "median_training_score",
    "species_count",
    "mean_final_cells",
    "max_final_cells",
    "mean_hinges",
    "mean_episode_displacement",
    "mean_differing_slot_loci",
    "mean_stem_cells",
    "mean_muscle_cells",
    "mean_skeleton_cells",
)


@dataclass(frozen=True)
class ArmSpec:
    homogeneous_mode: bool
    task_kind: Literal["static_3dir", "orbit_4quad"]
    metric_kind: Literal["endpoint", "time_avg"]
    aggregation: Literal["mean_only", "balanced_mean_min"]


ARM_SPECS: dict[OmniCondition, ArmSpec] = {
    "homo_balanced_3dir": ArmSpec(True, "static_3dir", "endpoint", "balanced_mean_min"),
    "homo_orbit_chase": ArmSpec(True, "orbit_4quad", "time_avg", "balanced_mean_min"),
    "diff_balanced_3dir": ArmSpec(False, "static_3dir", "endpoint", "balanced_mean_min"),
    "diff_orbit_chase": ArmSpec(False, "orbit_4quad", "time_avg", "balanced_mean_min"),
    "homo_mean_only_control": ArmSpec(True, "static_3dir", "endpoint", "mean_only"),
}


@dataclass(frozen=True)
class OmniTaxisArenaConfig(nt.TaxisArenaConfig):
    arm: OmniCondition = "homo_balanced_3dir"
    trial_timeout_seconds: float = 7200.0
    suite_timeout_seconds: float = 14400.0
    compare_timeout_seconds: float = 1800.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.condition != "field_plus_signaling":
            raise ValueError(
                "OmniTaxisArenaConfig requires condition == 'field_plus_signaling'; "
                "select the experimental arm via `arm`"
            )
        if not isinstance(self.arm, str) or self.arm not in ARM_SPECS:
            raise ValueError(f"arm must be one of {OMNI_CONDITIONS}")
        for t_name in ("suite_timeout_seconds", "compare_timeout_seconds"):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)

    def arm_spec(self) -> ArmSpec:
        return ARM_SPECS[self.arm]


def aggregate_scores(
    scores: Sequence[float],
    aggregation: Literal["mean_only", "balanced_mean_min"],
) -> float:
    """Aggregate per-episode scores with exact Slice 7 mean_only parity or balanced 0.5*mean + 0.5*min."""
    if not scores:
        raise ValueError("scores must be nonempty")
    vals = [float(s) for s in scores]
    mean_val = sum(vals) / float(len(vals))
    if aggregation == "mean_only":
        return float(mean_val)
    if aggregation == "balanced_mean_min":
        return float(0.5 * mean_val + 0.5 * min(vals))
    raise ValueError(f"unsupported aggregation: {aggregation!r}")


def orbit_angle_deg(
    start_deg: float,
    dir_sign: int,
    step_idx: int,
    *,
    total_steps: int = 120,
    sweep_deg: float = _ORBIT_4QUAD_SWEEP_DEG,
) -> float:
    """0-based step_idx (0..total_steps-1) -> moving beacon angle along orbit."""
    if dir_sign not in (-1, 1):
        raise ValueError("dir_sign must be -1 or +1")
    if step_idx < 0 or step_idx >= total_steps:
        raise ValueError(f"step_idx {step_idx} out of range [0, {total_steps - 1}]")
    return float(start_deg) + float(dir_sign) * float(sweep_deg) * (
        float(step_idx + 1) / float(total_steps)
    )


def orbit_beacon_position(
    com_origin: np.ndarray,
    start_deg: float,
    dir_sign: int,
    step_idx: int,
    *,
    distance: float = 8.0,
    total_steps: int = 120,
    sweep_deg: float = _ORBIT_4QUAD_SWEEP_DEG,
) -> np.ndarray:
    ang = orbit_angle_deg(
        start_deg, dir_sign, step_idx, total_steps=total_steps, sweep_deg=sweep_deg
    )
    return nt._beacon_position(com_origin, ang, distance)


def tissue_composition_label(
    homogeneous_mode: bool,
    stem_cells: int,
    muscle_cells: int,
    skeleton_cells: int,
) -> str:
    """Honest tissue label: single-profile diff_* bodies are 'monomorphic_stem', never 'differentiated'."""
    if homogeneous_mode:
        return "homogeneous"
    if muscle_cells == 0 and skeleton_cells == 0:
        return "monomorphic_stem"
    if muscle_cells > 0 and skeleton_cells > 0:
        return "three_tissue"
    if muscle_cells > 0:
        return "stem_plus_muscle"
    return "stem_plus_skeleton"


def _omni_morphology_metrics(
    world: BendingOrganismWorld, *, homogeneous_mode: bool
) -> dict[str, object]:
    base = nt._morphology_metrics(world)
    stem = sum(1 for c in world.cells if int(c.profile) == 0)
    muscle = sum(1 for c in world.cells if int(c.profile) == 1)
    skeleton = sum(1 for c in world.cells if int(c.profile) == 2)
    return {
        **base,
        "stem_cells": int(stem),
        "muscle_cells": int(muscle),
        "skeleton_cells": int(skeleton),
        "tissue_composition": tissue_composition_label(
            homogeneous_mode, stem, muscle, skeleton
        ),
    }


def _clone_omni_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    config: OmniTaxisArenaConfig,
    *,
    homogeneous_mode: bool,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    beacon_pos: Sequence[float] | None = None,
    drive_off: bool = False,
    axial_only: bool = False,
    field_sensing: bool = True,
    field_sigma: float | None = None,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    bond_signaling: bool = True,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
) -> nt._TaxisArenaWorld:
    """Profile-preserving adult clone at rest; homogeneous_mode=True performs adult homogenization."""
    eff_sigma = config.field_sigma if field_sigma is None else float(field_sigma)
    adult = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=drive_off,
        max_cells=physics_config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=homogeneous_mode,
        axial_only=axial_only,
        field_sensing=field_sensing,
        field_sigma=eff_sigma,
        field_source=None,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        bond_signaling=bond_signaling,
        zero_bond_signals=zero_bond_signals,
        growth_until_interval=config.growth_until_interval,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    adult._recorded_cell_profiles.clear()
    cloned_cells = []
    max_order = -1
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        b_order = int(cell_rec["birth_order"])
        max_order = max(max_order, b_order)
        restored_profile = 0 if homogeneous_mode else int(cell_rec["profile"])
        c_obj = adult._new_cell(
            b_order,
            cell_rec["position"],
            cell_rec["development_position"],
            float(cell_rec["energy"]),
            (0.0, 0.0),
            profile=restored_profile,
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
        PhysicalBond(str(u), str(v)) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    hinges = (
        ()
        if axial_only
        else tuple(
            AngularHinge(str(f), str(p), str(s), float(ang))
            for f, p, s, ang in source_snapshot.get("hinges", ())  # type: ignore[union-attr]
        )
    )
    adult.physics_solver = InertialPhysicsSolver(
        bonds, config=physics_config, hinges=hinges
    )
    if field_sensing:
        adult.set_field_source(beacon_pos)
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def _run_omni_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    *,
    episode_id: str,
    steps: int,
    sense_at: Callable[[int], np.ndarray],
    score_at: Callable[[int], np.ndarray],
    metric_kind: Literal["endpoint", "time_avg", "cum_dir_progress"],
    config: OmniTaxisArenaConfig,
    homogeneous_mode: bool,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 3,
    record_com_trace: bool = False,
    record_waveforms: bool = False,
) -> dict[str, object]:
    """Unified 0-based step_idx (0..steps-1) episode runner supporting arbitrary sense_at / score_at."""
    world = _clone_omni_adult_at_rest(
        cppn,
        adult_snap,
        config,
        homogeneous_mode=homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=physics_config,
        beacon_pos=sense_at(0),
        drive_off=drive_off,
        axial_only=axial_only,
        field_sensing=True,
        field_sigma=config.field_sigma,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        bond_signaling=True,
        zero_bond_signals=zero_bond_signals,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    cloned_profiles = [int(c.profile) for c in world.cells]
    com_start = np.mean([c.position for c in world.cells], axis=0)
    score_0 = np.asarray(score_at(0), dtype=np.float64)
    sense_0 = np.asarray(sense_at(0), dtype=np.float64)
    dist_start = float(np.linalg.norm(com_start - score_0))
    prev_com = com_start.copy()
    path_len = 0.0
    max_bond_len = 0.0
    closeness_sum = 0.0
    cum_dir_progress = 0.0
    mid_idx = max(0, (steps // 2) - 1)
    com_mid: np.ndarray | None = None
    last_score_pos = score_0
    last_com = com_start
    last_dist = dist_start

    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": com_start.tolist(),
                "beacon": score_0.tolist(),
                "sense_beacon": sense_0.tolist(),
                "score_beacon": score_0.tolist(),
                "step_closeness": float(config.beacon_distance) - dist_start,
            }
        )
    com_trace: list[list[float]] = [com_start.tolist()] if record_com_trace else []
    cmd_hist: list[list[float]] = []
    bend_hist: list[list[float]] = []
    steady_offset = 5 if steps >= 6 else 0

    completed = 0
    try:
        for step_idx in range(steps):
            sense_pos = np.asarray(sense_at(step_idx), dtype=np.float64)
            score_pos = np.asarray(score_at(step_idx), dtype=np.float64)
            world.set_field_source(sense_pos)
            world.step(deadline=mono_deadline)
            completed = step_idx + 1
            com_now = np.mean([c.position for c in world.cells], axis=0)
            dist_now = float(np.linalg.norm(com_now - score_pos))
            step_closeness = float(config.beacon_distance) - dist_now
            closeness_sum += step_closeness
            d_origin = score_pos - com_start
            d_origin_norm = float(np.linalg.norm(d_origin))
            if d_origin_norm > 0.0:
                cum_dir_progress += float(
                    np.dot(com_now - prev_com, d_origin / d_origin_norm)
                )
            path_len += float(np.hypot(*(com_now - prev_com)))
            prev_com = com_now
            last_com = com_now
            last_dist = dist_now
            last_score_pos = score_pos
            if step_idx == mid_idx:
                com_mid = com_now.copy()
            snap_now = world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
            if record_com_trace:
                com_trace.append(com_now.tolist())
            if record_waveforms and (step_idx + 1) > steady_offset:
                cmd_hist.append(
                    [float(c["applied_contraction"]) for c in snap_now["cells"]]
                )
                bend_hist.append([float(c["applied_bend"]) for c in snap_now["cells"]])
            if record_frames and (
                (step_idx + 1) % max(1, frame_stride) == 0 or step_idx == steps - 1
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": com_now.tolist(),
                        "beacon": score_pos.tolist(),
                        "sense_beacon": sense_pos.tolist(),
                        "score_beacon": score_pos.tolist(),
                        "step_closeness": float(step_closeness),
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            rec: dict[str, object] = {
                "episode_id": episode_id,
                "status": "ineligible",
                "reason": exc.reason,
                "completed_steps": int(completed),
                "score": None,
                "progress": None,
                "time_avg_score": None,
                "cumulative_directional_progress": None,
                "com_displacement": None,
                "com_path_length": None,
                "second_half_heading_alignment": None,
                "max_bond_length": float(max_bond_len),
                "cell_profiles": cloned_profiles,
            }
            if record_frames:
                rec["frames"] = frames
            if record_com_trace:
                rec["com_trace"] = com_trace
            return rec
        raise

    endpoint_progress = dist_start - last_dist
    time_avg_score = closeness_sum / float(steps)
    if metric_kind == "endpoint":
        score = endpoint_progress
    elif metric_kind == "time_avg":
        score = time_avg_score
    elif metric_kind == "cum_dir_progress":
        score = cum_dir_progress
    else:
        raise ValueError(f"unsupported metric_kind: {metric_kind!r}")
    com_disp = float(np.hypot(*(last_com - com_start)))

    if com_mid is None:
        com_mid = com_start
    v_move = last_com - com_mid
    v_target = last_score_pos - com_mid
    n_move = float(np.linalg.norm(v_move))
    n_target = float(np.linalg.norm(v_target))
    if n_move < 1e-12 or n_target < 1e-12:
        heading_align = 0.0
    else:
        heading_align = float(np.dot(v_move / n_move, v_target / n_target))

    rec = {
        "episode_id": episode_id,
        "status": "eligible",
        "reason": None,
        "completed_steps": int(completed),
        "score": float(score),
        "progress": float(endpoint_progress),
        "time_avg_score": float(time_avg_score),
        "cumulative_directional_progress": float(cum_dir_progress),
        "com_displacement": float(com_disp),
        "com_path_length": float(path_len),
        "final_com_delta": (last_com - com_start).tolist(),
        "second_half_heading_alignment": float(heading_align),
        "max_bond_length": float(max_bond_len),
        "beacon": last_score_pos.tolist(),
        "cell_profiles": cloned_profiles,
    }
    if record_frames:
        rec["frames"] = frames
    if record_com_trace:
        rec["com_trace"] = com_trace
    if record_waveforms:
        rec["cmd_hist"] = cmd_hist
        rec["bend_hist"] = bend_hist
    return rec


def _run_static_multi_angle_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    angles_deg: Sequence[float],
    config: OmniTaxisArenaConfig,
    *,
    homogeneous_mode: bool,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 3,
    record_com_trace: bool = False,
    record_waveforms_first: bool = False,
) -> dict[str, object]:
    ordered_angles = tuple(sorted(float(a) for a in angles_deg))
    episodes: dict[str, dict[str, object]] = {}
    failed_angles: list[float] = []
    failed_reasons: list[str] = []
    homogenized_profiles: list[int] | None = None

    for idx, ang in enumerate(ordered_angles):
        b_pos = nt._beacon_position(com_origin, ang, config.beacon_distance)
        key = f"{int(round(ang))}"
        ep = _run_omni_episode(
            cppn,
            adult_snap,
            episode_id=key,
            steps=config.episode_steps,
            sense_at=lambda _i, p=b_pos: p,
            score_at=lambda _i, p=b_pos: p,
            metric_kind="endpoint",
            config=config,
            homogeneous_mode=homogeneous_mode,
            slot_genome=slot_genome,
            physics_config=physics_config,
            mono_deadline=mono_deadline,
            drive_off=drive_off,
            axial_only=axial_only,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            zero_bond_signals=zero_bond_signals,
            frozen_contraction_commands=frozen_contraction_commands,
            frozen_bend_commands=frozen_bend_commands,
            record_frames=record_frames,
            frame_stride=frame_stride,
            record_com_trace=record_com_trace,
            record_waveforms=(record_waveforms_first and idx == 0),
        )
        ep["angle_deg"] = float(ang)
        if homogenized_profiles is None:
            homogenized_profiles = list(ep["cell_profiles"])  # type: ignore[arg-type]
        episodes[key] = ep
        if ep["status"] != "eligible":
            failed_angles.append(ang)
            failed_reasons.append(str(ep["reason"]))

    if failed_angles:
        return {
            "status": "ineligible",
            "reason": failed_reasons[0],
            "failed_angles_deg": failed_angles,
            "failed_reasons": failed_reasons,
            "mean_progress": None,
            "min_progress": None,
            "balanced_progress": None,
            "max_com_displacement": None,
            "mean_com_displacement": None,
            "homogenized_profiles": homogenized_profiles,
            "episodes": episodes,
        }

    progs = [float(episodes[f"{int(round(a))}"]["progress"]) for a in ordered_angles]  # type: ignore[arg-type]
    disps = [
        float(episodes[f"{int(round(a))}"]["com_displacement"])  # type: ignore[arg-type]
        for a in ordered_angles
    ]
    out: dict[str, object] = {
        "status": "eligible",
        "reason": None,
        "failed_angles_deg": [],
        "failed_reasons": [],
        "mean_progress": aggregate_scores(progs, "mean_only"),
        "min_progress": float(min(progs)),
        "balanced_progress": aggregate_scores(progs, "balanced_mean_min"),
        "max_com_displacement": float(max(disps)),
        "mean_com_displacement": float(np.mean(disps)),
        "homogenized_profiles": homogenized_profiles,
        "episodes": episodes,
    }
    if record_com_trace:
        traces = [episodes[f"{int(round(a))}"]["com_trace"] for a in ordered_angles]
        out["trajectories_bit_identical"] = all(t == traces[0] for t in traces[1:])
    return out


def _run_orbit_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    config: OmniTaxisArenaConfig,
    *,
    homogeneous_mode: bool,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    sense_mode: Literal["live", "fixed_start", "fixed_mid"] = "live",
    metric_kind: Literal["time_avg", "cum_dir_progress"] = "time_avg",
    steps: int | None = None,
    sweep_deg: float = _ORBIT_4QUAD_SWEEP_DEG,
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    record_frames: bool = False,
    frame_stride: int = 3,
    record_com_trace: bool = False,
    record_waveforms_first: bool = False,
) -> dict[str, object]:
    """Run the 4-episode antipodal moving-beacon orbit arm (live or counterfactual fixed_start/mid)."""
    eff_steps = config.episode_steps if steps is None else int(steps)
    episodes: dict[str, dict[str, object]] = {}
    failed_episodes: list[str] = []
    failed_reasons: list[str] = []

    for idx, (ep_name, start_deg, dir_sign) in enumerate(ORBIT_4QUAD_EPISODES):

        def _score_fn(
            i: int,
            sd: float = start_deg,
            ds: int = dir_sign,
            st: int = eff_steps,
            sw: float = sweep_deg,
        ) -> np.ndarray:
            return orbit_beacon_position(
                com_origin,
                sd,
                ds,
                i,
                distance=config.beacon_distance,
                total_steps=st,
                sweep_deg=sw,
            )

        if sense_mode == "live":
            sense_fn = _score_fn
        elif sense_mode == "fixed_start":
            p_fixed = nt._beacon_position(com_origin, start_deg, config.beacon_distance)
            sense_fn = lambda _i, p=p_fixed: p  # noqa: E731
        elif sense_mode == "fixed_mid":
            mid_ang = start_deg + dir_sign * (0.5 * sweep_deg)
            p_fixed = nt._beacon_position(com_origin, mid_ang, config.beacon_distance)
            sense_fn = lambda _i, p=p_fixed: p  # noqa: E731
        else:
            raise ValueError(f"unsupported sense_mode: {sense_mode!r}")

        ep = _run_omni_episode(
            cppn,
            adult_snap,
            episode_id=ep_name,
            steps=eff_steps,
            sense_at=sense_fn,
            score_at=_score_fn,
            metric_kind=metric_kind,
            config=config,
            homogeneous_mode=homogeneous_mode,
            slot_genome=slot_genome,
            physics_config=physics_config,
            mono_deadline=mono_deadline,
            drive_off=drive_off,
            axial_only=axial_only,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            zero_bond_signals=zero_bond_signals,
            record_frames=record_frames,
            frame_stride=frame_stride,
            record_com_trace=record_com_trace,
            record_waveforms=(record_waveforms_first and idx == 0),
        )
        ep["start_deg"] = float(start_deg)
        ep["dir_sign"] = int(dir_sign)
        ep["sweep_deg"] = float(sweep_deg)
        episodes[ep_name] = ep
        if ep["status"] != "eligible":
            failed_episodes.append(ep_name)
            failed_reasons.append(str(ep["reason"]))

    if failed_episodes:
        return {
            "status": "ineligible",
            "reason": failed_reasons[0],
            "sense_mode": sense_mode,
            "metric_kind": metric_kind,
            "steps": eff_steps,
            "sweep_deg": float(sweep_deg),
            "failed_episodes": failed_episodes,
            "failed_reasons": failed_reasons,
            "mean_score": None,
            "min_score": None,
            "balanced_score": None,
            "mean_time_avg_closeness": None,
            "mean_cumulative_directional_progress": None,
            "second_half_heading_alignment": None,
            "max_com_displacement": None,
            "mean_com_displacement": None,
            "episodes": episodes,
        }

    scores = [float(episodes[name]["score"]) for name, _, _ in ORBIT_4QUAD_EPISODES]  # type: ignore[arg-type]
    closeness_vals = [
        float(episodes[name]["time_avg_score"])  # type: ignore[arg-type]
        for name, _, _ in ORBIT_4QUAD_EPISODES
    ]
    dir_prog_vals = [
        float(episodes[name]["cumulative_directional_progress"])  # type: ignore[arg-type]
        for name, _, _ in ORBIT_4QUAD_EPISODES
    ]
    disps = [
        float(episodes[name]["com_displacement"])  # type: ignore[arg-type]
        for name, _, _ in ORBIT_4QUAD_EPISODES
    ]
    aligns = [
        float(episodes[name]["second_half_heading_alignment"])  # type: ignore[arg-type]
        for name, _, _ in ORBIT_4QUAD_EPISODES
    ]
    out: dict[str, object] = {
        "status": "eligible",
        "reason": None,
        "sense_mode": sense_mode,
        "metric_kind": metric_kind,
        "steps": eff_steps,
        "sweep_deg": float(sweep_deg),
        "failed_episodes": [],
        "failed_reasons": [],
        "mean_score": aggregate_scores(scores, "mean_only"),
        "min_score": float(min(scores)),
        "balanced_score": aggregate_scores(scores, "balanced_mean_min"),
        "mean_time_avg_closeness": aggregate_scores(closeness_vals, "mean_only"),
        "mean_cumulative_directional_progress": aggregate_scores(
            dir_prog_vals, "mean_only"
        ),
        "second_half_heading_alignment": float(np.mean(aligns)),
        "max_com_displacement": float(max(disps)),
        "mean_com_displacement": float(np.mean(disps)),
        "episodes": episodes,
    }
    if record_com_trace:
        traces = [episodes[name]["com_trace"] for name, _, _ in ORBIT_4QUAD_EPISODES]
        out["trajectories_bit_identical"] = all(t == traces[0] for t in traces[1:])
    return out


def _run_omni_switch_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    config: OmniTaxisArenaConfig,
    *,
    homogeneous_mode: bool,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    switch_to_120: bool,
    zero_field_inputs: bool = False,
    zero_bond_signals: bool = False,
    record_frames: bool = False,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Profile-preserving mid-flight 0->120 deg switch arm (never calls nt._clone_taxis_adult_at_rest)."""
    b0 = nt._beacon_position(com_origin, 0.0, config.beacon_distance)
    b120 = nt._beacon_position(com_origin, 120.0, config.beacon_distance)
    world = _clone_omni_adult_at_rest(
        cppn,
        adult_snap,
        config,
        homogeneous_mode=homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=physics_config,
        beacon_pos=b0,
        field_sensing=True,
        field_sigma=config.field_sigma,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=zero_bond_signals,
    )
    com_start = np.mean([c.position for c in world.cells], axis=0)
    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": com_start.tolist(),
                "beacon": b0.tolist(),
                "phase": "leg1_0deg",
            }
        )
    max_bond_len = 0.0
    completed = 0
    inputs_changed = False
    com_mid: np.ndarray | None = None
    try:
        for step_idx in range(1, config.episode_steps + 1):
            world.step(deadline=mono_deadline)
            completed += 1
            snap_now = world.last_completed_snapshot
            max_bond_len = max(
                max_bond_len,
                float(snap_now.get("physics_diagnostics", {}).get("max_bond_length", 0.0)),
            )
            if record_frames and (
                step_idx % max(1, frame_stride) == 0 or step_idx == config.episode_steps
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": np.mean([c.position for c in world.cells], axis=0).tolist(),
                        "beacon": b0.tolist(),
                        "phase": "leg1_0deg",
                    }
                )
        com_mid = np.mean([c.position for c in world.cells], axis=0)
        if switch_to_120:
            before_inps = [world.inputs_for(c.id).copy() for c in world.cells]
            world.set_field_source(b120)
            after_inps = [world.inputs_for(c.id).copy() for c in world.cells]
            inputs_changed = any(
                not np.array_equal(a, b) for a, b in zip(before_inps, after_inps)
            )
        active_b = b120 if switch_to_120 else b0
        phase_tag = "leg2_120deg" if switch_to_120 else "leg2_0deg"
        for step_idx in range(1, config.episode_steps + 1):
            world.step(deadline=mono_deadline)
            completed += 1
            snap_now = world.last_completed_snapshot
            max_bond_len = max(
                max_bond_len,
                float(snap_now.get("physics_diagnostics", {}).get("max_bond_length", 0.0)),
            )
            if record_frames and (
                step_idx % max(1, frame_stride) == 0 or step_idx == config.episode_steps
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": np.mean([c.position for c in world.cells], axis=0).tolist(),
                        "beacon": active_b.tolist(),
                        "phase": phase_tag,
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            rec: dict[str, object] = {
                "status": "ineligible",
                "reason": exc.reason,
                "completed_steps": int(completed),
                "leg1_progress_0deg": None,
                "leg2_approach_120deg": None,
                "inputs_changed_at_switch": bool(inputs_changed),
                "max_bond_length": float(max_bond_len),
                "beacon_0": b0.tolist(),
                "beacon_120": b120.tolist(),
            }
            if record_frames:
                rec["frames"] = frames
            return rec
        raise

    assert com_mid is not None
    com_end = np.mean([c.position for c in world.cells], axis=0)
    leg1_prog = float(np.linalg.norm(com_start - b0) - np.linalg.norm(com_mid - b0))
    leg2_app_120 = float(np.linalg.norm(com_mid - b120) - np.linalg.norm(com_end - b120))
    rec = {
        "status": "eligible",
        "reason": None,
        "completed_steps": int(completed),
        "leg1_progress_0deg": leg1_prog,
        "leg2_approach_120deg": leg2_app_120,
        "leg2_com_delta": (com_end - com_mid).tolist(),
        "inputs_changed_at_switch": bool(inputs_changed),
        "max_bond_length": float(max_bond_len),
        "beacon_0": b0.tolist(),
        "beacon_120": b120.tolist(),
    }
    if record_frames:
        rec["frames"] = frames
    return rec


def evaluate_omni_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: OmniTaxisArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
) -> dict[str, object]:
    """Evaluate one Slice 8 candidate according to config.arm_spec()."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    if not isinstance(config, OmniTaxisArenaConfig):
        raise ValueError("config must be an OmniTaxisArenaConfig")

    spec = config.arm_spec()
    phys = (
        nt.build_taxis_physics_config(config)
        if physics_override is None
        else physics_override
    )
    flags = config.sensing_flags()
    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    cppn = genome.to_cppn()
    dev_world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=spec.homogeneous_mode,
        axial_only=False,
        field_sensing=flags["field_sensing"],
        field_sigma=config.field_sigma,
        field_source=None,
        zero_field_inputs=flags["zero_field_inputs"],
        invert_field_gradient=False,
        bond_signaling=flags["bond_signaling"],
        zero_bond_signals=flags["zero_bond_signals"],
        growth_until_interval=config.growth_until_interval,
    )

    diff_loci = int(slot_genome.differing_loci_from_default())
    prefix_steps = 0
    max_bond_len = 0.0
    try:
        for _ in range(config.settle_until_interval):
            dev_world.step(deadline=mono_deadline)
            prefix_steps += 1
            snap_p = dev_world.last_completed_snapshot
            max_bond_len = max(
                max_bond_len,
                float(snap_p.get("physics_diagnostics", {}).get("max_bond_length", 0.0)),
            )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            morph_inelig = _omni_morphology_metrics(
                dev_world, homogeneous_mode=spec.homogeneous_mode
            )
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "training_score": None,
                "mean_episode_score": None,
                "min_episode_score": None,
                "episode_scores": {},
                "mean_episode_displacement": None,
                "second_half_heading_alignment": None,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": diff_loci,
                "max_bond_length": float(max_bond_len),
                **morph_inelig,
            }
        raise

    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _omni_morphology_metrics(dev_world, homogeneous_mode=spec.homogeneous_mode)

    if spec.task_kind == "static_3dir":
        arm_res = _run_static_multi_angle_arm(
            cppn,
            adult_snap,
            com55,
            nt.TRAIN_ANGLES_DEG,
            config,
            homogeneous_mode=spec.homogeneous_mode,
            slot_genome=slot_genome,
            physics_config=phys,
            mono_deadline=mono_deadline,
            zero_field_inputs=flags["zero_field_inputs"],
            zero_bond_signals=flags["zero_bond_signals"],
            record_waveforms_first=True,
        )
        ep_map: Mapping[str, Mapping[str, object]] = arm_res["episodes"]  # type: ignore[assignment]
        ep_order = [f"{int(round(a))}" for a in nt.TRAIN_ANGLES_DEG]
        first_key = ep_order[0]
        failed_eps = [f"{int(round(a))}" for a in arm_res["failed_angles_deg"]]  # type: ignore[index]
    else:
        arm_res = _run_orbit_arm(
            cppn,
            adult_snap,
            com55,
            config,
            homogeneous_mode=spec.homogeneous_mode,
            slot_genome=slot_genome,
            physics_config=phys,
            mono_deadline=mono_deadline,
            sense_mode="live",
            steps=config.episode_steps,
            sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
            zero_field_inputs=flags["zero_field_inputs"],
            zero_bond_signals=flags["zero_bond_signals"],
            record_waveforms_first=True,
        )
        ep_map = arm_res["episodes"]  # type: ignore[assignment]
        ep_order = [name for name, _, _ in ORBIT_4QUAD_EPISODES]
        first_key = ep_order[0]
        failed_eps = list(arm_res["failed_episodes"])  # type: ignore[arg-type]

    for key in ep_order:
        max_bond_len = max(max_bond_len, float(ep_map[key]["max_bond_length"]))  # type: ignore[arg-type]
    ep_scores_dict = {key: ep_map[key]["score"] for key in ep_order}

    if arm_res["status"] != "eligible":
        return {
            "status": "ineligible",
            "reason": str(arm_res["reason"]),
            "failed_stage": "episode",
            "failed_episodes": failed_eps,
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "completed_prefix_intervals": int(prefix_steps),
            "training_score": None,
            "mean_episode_score": None,
            "min_episode_score": None,
            "episode_scores": ep_scores_dict,
            "mean_episode_displacement": None,
            "second_half_heading_alignment": None,
            "command_sign_flips": None,
            "command_max_ptp": None,
            "bend_sign_flips": None,
            "bend_max_ptp": None,
            "has_oscillating_cell": None,
            "differing_slot_loci": diff_loci,
            "max_bond_length": float(max_bond_len),
            **morph,
        }

    score_list = [float(ep_map[key]["score"]) for key in ep_order]  # type: ignore[arg-type]
    training_score = aggregate_scores(score_list, spec.aggregation)
    mean_ep_score = aggregate_scores(score_list, "mean_only")
    min_ep_score = float(min(score_list))
    mean_disp = float(arm_res["mean_com_displacement"])  # type: ignore[arg-type]
    heading_align = (
        float(arm_res["second_half_heading_alignment"])  # type: ignore[arg-type]
        if spec.task_kind == "orbit_4quad"
        else float(
            np.mean(
                [float(ep_map[key]["second_half_heading_alignment"]) for key in ep_order]  # type: ignore[arg-type]
            )
        )
    )
    cmd_hist = ep_map[first_key].get("cmd_hist", [])
    bend_hist = ep_map[first_key].get("bend_hist", [])
    c_flips, c_ptp = _command_waveform_metrics(cmd_hist)  # type: ignore[arg-type]
    b_flips, b_ptp = _command_waveform_metrics(bend_hist)  # type: ignore[arg-type]
    has_osc = _has_oscillating_cell(cmd_hist) or _has_oscillating_cell(bend_hist)  # type: ignore[arg-type]

    return {
        "status": "eligible",
        "reason": None,
        "failed_stage": None,
        "failed_episodes": [],
        "failed_reasons": [],
        "completed_prefix_intervals": int(prefix_steps),
        "training_score": float(training_score),
        "mean_episode_score": float(mean_ep_score),
        "min_episode_score": float(min_ep_score),
        "episode_scores": ep_scores_dict,
        "mean_episode_displacement": mean_disp,
        "second_half_heading_alignment": heading_align,
        "command_sign_flips": int(c_flips),
        "command_max_ptp": float(c_ptp),
        "bend_sign_flips": int(b_flips),
        "bend_max_ptp": float(b_ptp),
        "has_oscillating_cell": bool(has_osc),
        "differing_slot_loci": diff_loci,
        "max_bond_length": float(max_bond_len),
        **morph,
    }


def classify_static_taxis_champion(
    battery: Mapping[str, object],
    *,
    theta: float = STATIC_MULTI_THETA,
    partial_theta: float = STATIC_PARTIAL_THETA,
) -> tuple[str, int]:
    """Pre-declared static classification using ONLY shared static arms (never static_adult_homogenized)."""
    shared_fails = 0
    for key in SHARED_STATIC_ARMS:
        arm = battery[key]
        assert isinstance(arm, Mapping)
        if arm.get("status") == "ineligible":
            shared_fails += 1

    train = battery["static_train_3dir"]
    heldout = battery["static_heldout_3dir"]
    inv = battery["static_gradient_inverted"]
    assert isinstance(train, Mapping) and isinstance(heldout, Mapping) and isinstance(inv, Mapping)

    train_mean = train.get("mean_progress")
    if (
        shared_fails == 0
        and train.get("status") == "eligible"
        and heldout.get("status") == "eligible"
        and inv.get("status") == "eligible"
        and train_mean is not None
        and inv.get("mean_progress") is not None
        and float(train["min_progress"]) > theta  # type: ignore[arg-type]
        and float(heldout["min_progress"]) > theta  # type: ignore[arg-type]
        and float(inv["mean_progress"]) < float(train_mean)  # type: ignore[arg-type]
    ):
        return "multi_direction_taxis", shared_fails
    if train_mean is not None and float(train_mean) > partial_theta:  # type: ignore[arg-type]
        return "partial_or_gated_taxis", shared_fails
    return "non_tactic", shared_fails


def classify_orbit_tracker_champion(
    battery: Mapping[str, object],
    *,
    min_theta: float = ORBIT_MIN_THETA,
    gain_theta: float = ORBIT_TRACK_GAIN_THETA,
    partial_theta: float = ORBIT_PARTIAL_THETA,
) -> tuple[str, int]:
    """Pre-declared orbit tracker classification using ONLY the 5 shared orbit arms."""
    shared_fails = 0
    for key in SHARED_ORBIT_ARMS:
        arm = battery[key]
        assert isinstance(arm, Mapping)
        if arm.get("status") == "ineligible":
            shared_fails += 1

    live = battery["orbit_4quad_live"]
    fixed_start = battery["orbit_4quad_fixed_start"]
    inv = battery["orbit_4quad_gradient_inverted"]
    assert (
        isinstance(live, Mapping)
        and isinstance(fixed_start, Mapping)
        and isinstance(inv, Mapping)
    )

    live_mean = live.get("mean_score")
    fs_mean = fixed_start.get("mean_score")
    inv_mean = inv.get("mean_score")
    track_gain = (
        None
        if (live_mean is None or fs_mean is None)
        else float(live_mean) - float(fs_mean)  # type: ignore[arg-type]
    )
    if (
        shared_fails == 0
        and live.get("status") == "eligible"
        and fixed_start.get("status") == "eligible"
        and inv.get("status") == "eligible"
        and track_gain is not None
        and inv_mean is not None
        and float(live["min_score"]) > min_theta  # type: ignore[arg-type]
        and track_gain > gain_theta
        and float(inv_mean) < 0.0  # type: ignore[arg-type]
    ):
        return "active_orbit_tracker", shared_fails
    if live_mean is not None and float(live_mean) > partial_theta:  # type: ignore[arg-type]
        return "partial_orbit_responder", shared_fails
    return "non_tracker", shared_fails


def run_omni_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: OmniTaxisArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
    orbit_360_steps: int = _ORBIT_360_STEPS,
) -> dict[str, object]:
    """Run the unified Slice 8 champion battery (12/13 static + 7 moving arms) identically across all 5 arms."""
    spec = config.arm_spec()
    cppn = genome.to_cppn()
    base_phys = nt.build_taxis_physics_config(config)
    iso_phys = nt.build_taxis_physics_config(
        config, bond_normal_drag=0.0, quadratic_drag=0.0
    )
    flags = config.sensing_flags()
    z_field = flags["zero_field_inputs"]
    z_sig = flags["zero_bond_signals"]

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    # Develop settled adult ONCE (t=0..settle_until_interval, field_source=None).
    dev_world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=base_phys.dt,
        drive_off=False,
        max_cells=base_phys.max_cells,
        physics_config=base_phys,
        homogeneous_mode=spec.homogeneous_mode,
        axial_only=False,
        field_sensing=True,
        field_sigma=config.field_sigma,
        field_source=None,
        zero_field_inputs=z_field,
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=z_sig,
        growth_until_interval=config.growth_until_interval,
    )
    dl_dev = _mono_dl()
    for _ in range(config.settle_until_interval):
        dev_world.step(deadline=dl_dev)
    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _omni_morphology_metrics(dev_world, homogeneous_mode=spec.homogeneous_mode)
    cell_profiles = [int(c["profile"]) for c in adult_snap["cells"]]
    frozen_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]
    }
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]}
    has_hinges = len(adult_snap.get("hinges", ())) > 0

    # ---- Static R=8 arms (12 shared + 13th static_adult_homogenized on diff_*) ----
    arm_static_train = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        record_frames=True,
        frame_stride=frame_stride,
    )
    arm_static_heldout = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.HELDOUT_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        record_frames=True,
        frame_stride=frame_stride,
    )
    arm_static_inv = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        invert_field_gradient=True,
        zero_bond_signals=z_sig,
    )
    arm_switch = _run_omni_switch_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        switch_to_120=True,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_no_switch = _run_omni_switch_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        switch_to_120=False,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    extra_switch: float | None = None
    if arm_switch["status"] == "eligible" and arm_no_switch["status"] == "eligible":
        extra_switch = float(arm_switch["leg2_approach_120deg"]) - float(  # type: ignore[arg-type]
            arm_no_switch["leg2_approach_120deg"]  # type: ignore[arg-type]
        )
    arm_switch["extra_approach_over_no_switch"] = extra_switch

    arm_static_sig_abl = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=True,
    )
    arm_static_field_abl = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=True,
        zero_bond_signals=z_sig,
        record_com_trace=True,
    )
    arm_static_iso = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=iso_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_static_drive_off = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        drive_off=True,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_static_frozen = _run_static_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        nt.TRAIN_ANGLES_DEG,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        frozen_contraction_commands=frozen_c,
        frozen_bend_commands=frozen_b,
    )
    if not has_hinges:
        arm_static_axial: dict[str, object] = {
            "status": "not_applicable",
            "reason": "zero_hinges",
            "mean_progress": None,
            "min_progress": None,
        }
    else:
        arm_static_axial = _run_static_multi_angle_arm(
            cppn,
            adult_snap,
            com55,
            nt.TRAIN_ANGLES_DEG,
            config,
            homogeneous_mode=spec.homogeneous_mode,
            slot_genome=slot_genome,
            physics_config=base_phys,
            mono_deadline=_mono_dl(),
            axial_only=True,
            zero_field_inputs=z_field,
            zero_bond_signals=z_sig,
        )

    if spec.homogeneous_mode:
        arm_static_homog: dict[str, object] = {
            "status": "not_applicable",
            "reason": "arm_already_homogeneous",
            "mean_progress": None,
            "min_progress": None,
            "homogenized_profiles": None,
        }
    else:
        arm_static_homog = _run_static_multi_angle_arm(
            cppn,
            adult_snap,
            com55,
            nt.TRAIN_ANGLES_DEG,
            config,
            homogeneous_mode=True,
            slot_genome=slot_genome,
            physics_config=base_phys,
            mono_deadline=_mono_dl(),
            zero_field_inputs=z_field,
            zero_bond_signals=z_sig,
        )

    # static_dev_default_interpreter: t=0 redevelopment with InterpreterGenome.default() on static 3-dir.
    static_eval_arm: OmniCondition = (
        "homo_balanced_3dir" if spec.homogeneous_mode else "diff_balanced_3dir"
    )
    arm_static_dev_default = evaluate_omni_candidate(
        genome,
        InterpreterGenome.default(),
        replace(config, arm=static_eval_arm),
        deadline=deadline,
    )

    # ---- Moving R=8 arms (7 shared arms) ----
    arm_orbit_live = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="live",
        steps=config.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        record_frames=True,
        frame_stride=frame_stride,
    )
    arm_orbit_fixed_start = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="fixed_start",
        steps=config.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_orbit_fixed_mid = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="fixed_mid",
        steps=config.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_orbit_inv = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="live",
        steps=config.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=z_field,
        invert_field_gradient=True,
        zero_bond_signals=z_sig,
    )
    arm_orbit_field_abl = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="live",
        steps=config.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=True,
        zero_bond_signals=z_sig,
        record_com_trace=True,
    )
    arm_orbit_360 = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=orbit_360_steps,
        sweep_deg=_ORBIT_360_SWEEP_DEG,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    arm_orbit_360_field_abl = _run_orbit_arm(
        cppn,
        adult_snap,
        com55,
        config,
        homogeneous_mode=spec.homogeneous_mode,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=orbit_360_steps,
        sweep_deg=_ORBIT_360_SWEEP_DEG,
        zero_field_inputs=True,
        zero_bond_signals=z_sig,
        record_com_trace=True,
    )

    static_6dir_min: float | None = None
    static_6dir_mean: float | None = None
    if (
        arm_static_train["status"] == "eligible"
        and arm_static_heldout["status"] == "eligible"
    ):
        static_6dir_min = float(
            min(
                float(arm_static_train["min_progress"]),  # type: ignore[arg-type]
                float(arm_static_heldout["min_progress"]),  # type: ignore[arg-type]
            )
        )
        static_6dir_mean = float(
            0.5
            * (
                float(arm_static_train["mean_progress"])  # type: ignore[arg-type]
                + float(arm_static_heldout["mean_progress"])  # type: ignore[arg-type]
            )
        )

    track_gain_start: float | None = None
    if (
        arm_orbit_live["status"] == "eligible"
        and arm_orbit_fixed_start["status"] == "eligible"
    ):
        track_gain_start = float(arm_orbit_live["mean_score"]) - float(  # type: ignore[arg-type]
            arm_orbit_fixed_start["mean_score"]  # type: ignore[arg-type]
        )
    track_gain_mid: float | None = None
    if (
        arm_orbit_live["status"] == "eligible"
        and arm_orbit_fixed_mid["status"] == "eligible"
    ):
        track_gain_mid = float(arm_orbit_live["mean_score"]) - float(  # type: ignore[arg-type]
            arm_orbit_fixed_mid["mean_score"]  # type: ignore[arg-type]
        )

    battery: dict[str, object] = {
        "schema_version": 1,
        "arm": config.arm,
        "arm_spec": asdict(spec),
        "condition": config.condition,
        "sensing_flags": flags,
        "homogeneous_mode": spec.homogeneous_mode,
        "settle_until_interval": config.settle_until_interval,
        "episode_steps": config.episode_steps,
        "orbit_360_steps": int(orbit_360_steps),
        "beacon_distance": config.beacon_distance,
        "field_sigma": config.field_sigma,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "cell_profiles": cell_profiles,
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "hinges": adult_snap["hinges"],
        "static_train_3dir": arm_static_train,
        "static_heldout_3dir": arm_static_heldout,
        "static_gradient_inverted": arm_static_inv,
        "mid_flight_switch": arm_switch,
        "no_switch_control": arm_no_switch,
        "static_signaling_ablated": arm_static_sig_abl,
        "static_field_ablated": arm_static_field_abl,
        "static_adult_iso": arm_static_iso,
        "static_drive_off": arm_static_drive_off,
        "static_frozen_drive": arm_static_frozen,
        "static_axial_only": arm_static_axial,
        "static_adult_homogenized": arm_static_homog,
        "static_dev_default_interpreter": arm_static_dev_default,
        "orbit_4quad_live": arm_orbit_live,
        "orbit_4quad_fixed_start": arm_orbit_fixed_start,
        "orbit_4quad_fixed_mid": arm_orbit_fixed_mid,
        "orbit_4quad_gradient_inverted": arm_orbit_inv,
        "orbit_4quad_field_ablated": arm_orbit_field_abl,
        "orbit_360_antipodal_4ep": arm_orbit_360,
        "orbit_360_field_ablated": arm_orbit_360_field_abl,
        "static_6dir_min": static_6dir_min,
        "static_6dir_mean": static_6dir_mean,
        "orbit_4quad_mean": arm_orbit_live["mean_score"],
        "orbit_4quad_min": arm_orbit_live["min_score"],
        "orbit_4quad_balanced": arm_orbit_live["balanced_score"],
        "tracking_gain_over_fixed_start": track_gain_start,
        "tracking_gain_over_fixed_mid": track_gain_mid,
        "orbit_4quad_second_half_heading_alignment": arm_orbit_live[
            "second_half_heading_alignment"
        ],
        "orbit_360_mean": arm_orbit_360["mean_score"],
        "orbit_360_min": arm_orbit_360["min_score"],
        "orbit_360_time_avg_closeness": arm_orbit_360["mean_time_avg_closeness"],
    }

    static_cls, shared_static_fails = classify_static_taxis_champion(battery)
    orbit_cls, shared_orbit_fails = classify_orbit_tracker_champion(battery)
    all_arm_keys = (
        "static_train_3dir",
        "static_heldout_3dir",
        "static_gradient_inverted",
        "mid_flight_switch",
        "no_switch_control",
        "static_signaling_ablated",
        "static_field_ablated",
        "static_adult_iso",
        "static_drive_off",
        "static_frozen_drive",
        "static_axial_only",
        "static_adult_homogenized",
        "static_dev_default_interpreter",
        "orbit_4quad_live",
        "orbit_4quad_fixed_start",
        "orbit_4quad_fixed_mid",
        "orbit_4quad_gradient_inverted",
        "orbit_4quad_field_ablated",
        "orbit_360_antipodal_4ep",
        "orbit_360_field_ablated",
    )
    total_fails = sum(
        1
        for k in all_arm_keys
        if isinstance(battery[k], Mapping) and battery[k].get("status") == "ineligible"  # type: ignore[union-attr]
    )
    battery["static_classification"] = static_cls
    battery["shared_static_physics_failures"] = int(shared_static_fails)
    battery["orbit_classification"] = orbit_cls
    battery["shared_orbit_physics_failures"] = int(shared_orbit_fails)
    battery["total_battery_physics_failures"] = int(total_fails)
    return battery


# ---------------------------------------------------------------------------
# Visualization Helpers (ASCII labels, tissue-aware coloring, moving-beacon GIFs)
# ---------------------------------------------------------------------------


def _cell_face_color(cell_idx: int, profile: int, homogeneous_mode: bool) -> str:
    if homogeneous_mode:
        return _HEAD_COLOR if cell_idx == 0 else _CELL_COLOR
    if profile == 1:
        return _MUSCLE_COLOR
    if profile == 2:
        return _SKELETON_COLOR
    return _STEM_COLOR


def _legend_handles(homogeneous_mode: bool, *, include_arc: bool) -> list[Line2D]:
    if homogeneous_mode:
        handles = [
            Line2D([0], [0], marker="o", color="w", label="Seed cell (c0)", markerfacecolor=_HEAD_COLOR, markeredgecolor="black", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Body cell (homo)", markerfacecolor=_CELL_COLOR, markeredgecolor="black", markersize=8),
        ]
    else:
        handles = [
            Line2D([0], [0], marker="o", color="w", label="Stem (P0)", markerfacecolor=_STEM_COLOR, markeredgecolor="black", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Muscle (P1)", markerfacecolor=_MUSCLE_COLOR, markeredgecolor="black", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Skeleton (P2)", markerfacecolor=_SKELETON_COLOR, markeredgecolor="black", markersize=8),
        ]
    handles.append(Line2D([0], [0], color="gold", lw=2.4, label="COM trail"))
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            label="Active beacon",
            markerfacecolor=_BEACON_COLOR,
            markeredgecolor="black",
            markersize=11,
        )
    )
    if include_arc:
        handles.append(
            Line2D([0], [0], color=_ARC_COLOR, lw=1.6, linestyle="--", label="Beacon orbit path")
        )
    return handles


def _save_orbit_4panel_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    cell_profiles: Sequence[int],
    homogeneous_mode: bool,
    bonds: Sequence[Sequence[str]],
    orbit_arm: Mapping[str, object],
    com_origin: Sequence[float],
    beacon_distance: float,
    label_prefix: str,
    fps: int = 12,
    keyframe_png_path: Path | None = None,
) -> None:
    """Render 4-panel CCW/CW moving-beacon orbit chase GIF with glowing star + COM trail."""
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    ep_map = orbit_arm["episodes"]
    assert isinstance(ep_map, Mapping)
    origin = np.asarray(com_origin, dtype=np.float64)

    panel_specs = (
        ("ep0: 0->+90 deg CCW", "ep0_0_ccw", 0.0, 1),
        ("ep1: 180->+270 deg CCW", "ep1_180_ccw", 180.0, 1),
        ("ep2: 0->-90 deg CW", "ep2_0_cw", 0.0, -1),
        ("ep3: 180->+90 deg CW", "ep3_180_cw", 180.0, -1),
    )
    n_frames = max(len(ep_map[k]["frames"]) for _, k, _, _ in panel_specs)  # type: ignore[index]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.0))
    panel_artists = []

    for ax, (title, ep_key, start_deg, dir_sign) in zip(axes.flat, panel_specs):
        ep_doc = ep_map[ep_key]
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        beacons = np.asarray([f["score_beacon"] for f in frames_list], dtype=np.float64)
        sweep = float(ep_doc.get("sweep_deg", 90.0))  # type: ignore[union-attr]

        arc_angles = np.linspace(
            math.radians(start_deg),
            math.radians(start_deg + dir_sign * sweep),
            65,
        )
        arc_x = origin[0] + beacon_distance * np.cos(arc_angles)
        arc_y = origin[1] + beacon_distance * np.sin(arc_angles)

        pad = 1.6
        x_lo = min(float(np.min(all_pts[:, :, 0])), float(np.min(arc_x))) - pad
        x_hi = max(float(np.max(all_pts[:, :, 0])), float(np.max(arc_x))) + pad
        y_lo = min(float(np.min(all_pts[:, :, 1])), float(np.min(arc_y))) - pad
        y_hi = max(float(np.max(all_pts[:, :, 1])), float(np.max(arc_y))) + pad
        span = max(x_hi - x_lo, y_hi - y_lo, 4.0)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        ax.plot(arc_x, arc_y, color=_ARC_COLOR, linestyle="--", linewidth=1.4, alpha=0.65, zorder=1)
        ax.scatter([arc_x[0]], [arc_y[0]], color=_ARC_COLOR, marker="o", s=24, alpha=0.65, zorder=2)

        for pt in all_pts[0]:
            ax.add_patch(
                patches.Circle(
                    (float(pt[0]), float(pt[1])),
                    0.5,
                    facecolor="none",
                    edgecolor="#888888",
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.40,
                    zorder=1,
                )
            )
        ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=40, zorder=5)

        glow_outer = patches.Circle(
            (float(beacons[0, 0]), float(beacons[0, 1])),
            1.7,
            facecolor=_BEACON_COLOR,
            edgecolor="none",
            alpha=0.14,
            zorder=1,
        )
        glow_inner = patches.Circle(
            (float(beacons[0, 0]), float(beacons[0, 1])),
            0.9,
            facecolor=_BEACON_COLOR,
            edgecolor="none",
            alpha=0.28,
            zorder=2,
        )
        ax.add_patch(glow_outer)
        ax.add_patch(glow_inner)
        beacon_star = ax.plot(
            [beacons[0, 0]],
            [beacons[0, 1]],
            marker="*",
            markersize=14,
            color=_BEACON_COLOR,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=7,
        )[0]

        b_lines = []
        for u, v in bonds:
            line = ax.plot([], [], color=_BOND_COLOR, linewidth=2.1, zorder=3)[0]
            b_lines.append((line, str(u), str(v)))
        circles = []
        for c_i in range(len(cell_ids)):
            prof = int(cell_profiles[c_i]) if c_i < len(cell_profiles) else 0
            circ = patches.Circle(
                (0.0, 0.0),
                0.5,
                facecolor=_cell_face_color(c_i, prof, homogeneous_mode),
                edgecolor="black",
                linewidth=1.0,
                alpha=0.76,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="gold", linewidth=2.4, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=5, zorder=6)[0]
        ep_score = ep_doc.get("score")  # type: ignore[union-attr]
        ep_score_s = "n/a" if ep_score is None else f"{float(ep_score):+.3f}"
        title_obj = ax.set_title(f"{title} (s={ep_score_s})", fontsize=8.8)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                beacons,
                title,
                ep_score_s,
                b_lines,
                circles,
                com_line,
                com_dot,
                glow_outer,
                glow_inner,
                beacon_star,
                title_obj,
            )
        )

    fig.legend(
        handles=_legend_handles(homogeneous_mode, include_arc=True),
        loc="lower center",
        ncol=3,
        fontsize=8.0,
    )
    suptitle = fig.suptitle(label_prefix, fontsize=9.6)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        t_ref = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        suptitle.set_text(f"{label_prefix} | t={t_ref}")
        for (
            frames_list,
            com_pts,
            beacons,
            title,
            ep_score_s,
            b_lines,
            circles,
            com_line,
            com_dot,
            glow_outer,
            glow_inner,
            beacon_star,
            title_obj,
        ) in panel_artists:
            eff_idx = min(f_idx, len(frames_list) - 1)
            fr = frames_list[eff_idx]
            pts = np.asarray(fr["positions"], dtype=np.float64)
            b_now = beacons[eff_idx]
            glow_outer.center = (float(b_now[0]), float(b_now[1]))
            glow_inner.center = (float(b_now[0]), float(b_now[1]))
            beacon_star.set_data([b_now[0]], [b_now[1]])

            for line, u, v in b_lines:
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                line.set_data([pu[0], pv[0]], [pu[1], pv[1]])
            for circ, pt in zip(circles, pts):
                circ.center = (float(pt[0]), float(pt[1]))
            com_line.set_data(com_pts[: eff_idx + 1, 0], com_pts[: eff_idx + 1, 1])
            com_dot.set_data([com_pts[eff_idx, 0]], [com_pts[eff_idx, 1]])

            dcom = float(np.hypot(*(com_pts[eff_idx] - com_pts[0])))
            cl = float(fr.get("step_closeness", 0.0))  # type: ignore[arg-type]
            title_obj.set_text(
                f"{title} (avg={ep_score_s})\n"
                f"t={fr['interval']} | ||dCOM||={dcom:.3f}, close={cl:+.3f}"
            )
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=max(1, int(1000 / fps)), blit=False
    )
    try:
        anim.save(path, writer=animation.PillowWriter(fps=fps))
        if keyframe_png_path is not None:
            update(max(0, n_frames - 1))
            fig.savefig(keyframe_png_path, dpi=130)
    finally:
        plt.close(fig)


def _save_static_6dir_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    cell_profiles: Sequence[int],
    homogeneous_mode: bool,
    bonds: Sequence[Sequence[str]],
    train_arm: Mapping[str, object],
    heldout_arm: Mapping[str, object],
    label_prefix: str,
    fps: int = 12,
    keyframe_png_path: Path | None = None,
) -> None:
    """Render 6-panel (2x3) omnidirectional static beacon GIF (train 0/120/240 + heldout 60/180/300)."""
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    tr_eps = train_arm["episodes"]
    ho_eps = heldout_arm["episodes"]
    assert isinstance(tr_eps, Mapping) and isinstance(ho_eps, Mapping)

    panel_specs = (
        ("Train 0 deg", tr_eps["0"]),
        ("Train 120 deg", tr_eps["120"]),
        ("Train 240 deg", tr_eps["240"]),
        ("Heldout 60 deg", ho_eps["60"]),
        ("Heldout 180 deg", ho_eps["180"]),
        ("Heldout 300 deg", ho_eps["300"]),
    )
    n_frames = max(len(ep["frames"]) for _, ep in panel_specs)  # type: ignore[index]

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 9.2))
    panel_artists = []

    for ax, (title, ep_doc) in zip(axes.flat, panel_specs):
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        beacons = np.asarray([f["beacon"] for f in frames_list], dtype=np.float64)

        pad = 1.6
        x_lo = min(float(np.min(all_pts[:, :, 0])), float(np.min(beacons[:, 0]))) - pad
        x_hi = max(float(np.max(all_pts[:, :, 0])), float(np.max(beacons[:, 0]))) + pad
        y_lo = min(float(np.min(all_pts[:, :, 1])), float(np.min(beacons[:, 1]))) - pad
        y_hi = max(float(np.max(all_pts[:, :, 1])), float(np.max(beacons[:, 1]))) + pad
        span = max(x_hi - x_lo, y_hi - y_lo, 4.0)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        for pt in all_pts[0]:
            ax.add_patch(
                patches.Circle(
                    (float(pt[0]), float(pt[1])),
                    0.5,
                    facecolor="none",
                    edgecolor="#888888",
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.40,
                    zorder=1,
                )
            )
        ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=38, zorder=5)

        ax.add_patch(
            patches.Circle(
                (float(beacons[0, 0]), float(beacons[0, 1])),
                1.6,
                facecolor=_BEACON_COLOR,
                edgecolor="none",
                alpha=0.14,
                zorder=1,
            )
        )
        ax.add_patch(
            patches.Circle(
                (float(beacons[0, 0]), float(beacons[0, 1])),
                0.85,
                facecolor=_BEACON_COLOR,
                edgecolor="none",
                alpha=0.28,
                zorder=2,
            )
        )
        ax.plot(
            [beacons[0, 0]],
            [beacons[0, 1]],
            marker="*",
            markersize=13,
            color=_BEACON_COLOR,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=7,
        )

        b_lines = []
        for u, v in bonds:
            line = ax.plot([], [], color=_BOND_COLOR, linewidth=2.0, zorder=3)[0]
            b_lines.append((line, str(u), str(v)))
        circles = []
        for c_i in range(len(cell_ids)):
            prof = int(cell_profiles[c_i]) if c_i < len(cell_profiles) else 0
            circ = patches.Circle(
                (0.0, 0.0),
                0.5,
                facecolor=_cell_face_color(c_i, prof, homogeneous_mode),
                edgecolor="black",
                linewidth=0.95,
                alpha=0.76,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="gold", linewidth=2.3, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=4.5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=8.8)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                beacons[0],
                title,
                b_lines,
                circles,
                com_line,
                com_dot,
                title_obj,
            )
        )

    fig.legend(
        handles=_legend_handles(homogeneous_mode, include_arc=False),
        loc="lower center",
        ncol=4,
        fontsize=8.0,
    )
    suptitle = fig.suptitle(label_prefix, fontsize=9.8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        t_ref = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        suptitle.set_text(f"{label_prefix} | t={t_ref}")
        for (
            frames_list,
            com_pts,
            b_pos,
            title,
            b_lines,
            circles,
            com_line,
            com_dot,
            title_obj,
        ) in panel_artists:
            eff_idx = min(f_idx, len(frames_list) - 1)
            fr = frames_list[eff_idx]
            pts = np.asarray(fr["positions"], dtype=np.float64)
            for line, u, v in b_lines:
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                line.set_data([pu[0], pv[0]], [pu[1], pv[1]])
            for circ, pt in zip(circles, pts):
                circ.center = (float(pt[0]), float(pt[1]))
            com_line.set_data(com_pts[: eff_idx + 1, 0], com_pts[: eff_idx + 1, 1])
            com_dot.set_data([com_pts[eff_idx, 0]], [com_pts[eff_idx, 1]])

            dcom = float(np.hypot(*(com_pts[eff_idx] - com_pts[0])))
            d0 = float(np.linalg.norm(com_pts[0] - b_pos))
            d_now = float(np.linalg.norm(com_pts[eff_idx] - b_pos))
            prog = d0 - d_now
            title_obj.set_text(f"{title}\nt={fr['interval']} | ||dCOM||={dcom:.3f}, prog={prog:+.3f}")
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=max(1, int(1000 / fps)), blit=False
    )
    try:
        anim.save(path, writer=animation.PillowWriter(fps=fps))
        if keyframe_png_path is not None:
            update(max(0, n_frames - 1))
            fig.savefig(keyframe_png_path, dpi=130)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Part A: Pre-Declared Mechanism Gate (Static 3-Dir + 4-Quad Orbit + 360-deg)
# ---------------------------------------------------------------------------


def _part_a_omni_steering_cppn() -> CPPNGenome:
    """Slice 8 local Part A swimmer: node 65 -> 36/66/67 removes tail-first (+x) node-55 sign flip;
    68 -> 32 scaled 0.95 -> 0.65 to compensate unattenuated +/-90-deg amplitude under undamped adult_iso."""
    base = nt._part_a_steering_cppn()
    conns = []
    for conn in base.connections:
        if (conn.source, conn.target) in ((73, 36), (73, 66), (73, 67)):
            conns.append(ConnectionGene(65, conn.target, conn.weight))
        elif (conn.source, conn.target) == (68, 32):
            conns.append(ConnectionGene(68, 32, 0.65))
        else:
            conns.append(conn)
    return CPPNGenome(
        base.input_size,
        base.output_size,
        base.nodes,
        tuple(conns),
        base.output_ids,
    )


def _plot_part_a_omni_mechanism(path: Path, part_a: Mapping[str, object]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    ax_q, ax_360, ax_bar = axes
    origin = np.asarray(part_a["com_origin"], dtype=np.float64)
    radius = float(part_a["beacon_distance"])  # type: ignore[arg-type]

    # Panel 1: 4-quadrant moving-beacon COM trails + zoomed inset
    ep_colors = {
        "ep0_0_ccw": "tab:blue",
        "ep1_180_ccw": "tab:green",
        "ep2_0_cw": "tab:orange",
        "ep3_180_cw": "tab:purple",
    }
    orbit_live = part_a["orbit_4quad_live"]
    assert isinstance(orbit_live, Mapping)
    for ep_name, start_deg, dir_sign in ORBIT_4QUAD_EPISODES:
        ep = orbit_live["episodes"][ep_name]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        col = ep_colors[ep_name]
        ax_q.plot(
            coms[:, 0],
            coms[:, 1],
            color=col,
            linewidth=2.2,
            label=f"{ep_name} (s={ep['score']:+.3f})",
        )
        ang_arr = np.linspace(
            math.radians(start_deg), math.radians(start_deg + dir_sign * 90.0), 40
        )
        ax_q.plot(
            origin[0] + radius * np.cos(ang_arr),
            origin[1] + radius * np.sin(ang_arr),
            color=col,
            linestyle=":",
            alpha=0.55,
            linewidth=1.3,
        )
    ax_q.scatter([origin[0]], [origin[1]], color="black", marker="x", s=65, zorder=6)
    ax_q.set_aspect("equal")
    ax_q.grid(True, alpha=0.25)
    ax_q.set_xlabel("x (cell diameters)")
    ax_q.set_ylabel("y (cell diameters)")
    ax_q.set_title("4-Quad Orbit Chase (R=8, sigma=8, 90 deg @ 0.75/step)", fontsize=9.2)
    ax_q.legend(fontsize=7.1, loc="upper right")

    inset = ax_q.inset_axes([0.55, 0.05, 0.42, 0.40])
    for ep_name, _, _ in ORBIT_4QUAD_EPISODES:
        ep = orbit_live["episodes"][ep_name]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        inset.plot(coms[:, 0], coms[:, 1], color=ep_colors[ep_name], linewidth=1.9)
    inset.scatter([origin[0]], [origin[1]], color="black", marker="x", s=40, zorder=6)
    inset.set_aspect("equal")
    inset.grid(True, alpha=0.25)
    inset.tick_params(labelsize=6.5)
    inset.set_title("Zoomed COM trails", fontsize=7.2)

    # Panel 2: 360-deg antipodal positive control COM trails
    orbit_360 = part_a["orbit_360_antipodal"]
    assert isinstance(orbit_360, Mapping)
    circ_ang = np.linspace(0.0, 2.0 * math.pi, 120)
    ax_360.plot(
        origin[0] + radius * np.cos(circ_ang),
        origin[1] + radius * np.sin(circ_ang),
        color="#bbbbbb",
        linestyle="--",
        linewidth=1.1,
        label="R=8 orbit circle",
    )
    for ep_name, _, _ in ORBIT_4QUAD_EPISODES:
        ep = orbit_360["episodes"][ep_name]  # type: ignore[index]
        coms = np.asarray(ep["com_trace"], dtype=np.float64)
        ax_360.plot(
            coms[:, 0],
            coms[:, 1],
            color=ep_colors[ep_name],
            linewidth=2.0,
            label=f"{ep_name} (s={ep['score']:+.3f})",
        )
    ax_360.scatter([origin[0]], [origin[1]], color="black", marker="x", s=65, zorder=6)
    ax_360.set_aspect("equal")
    ax_360.grid(True, alpha=0.25)
    ax_360.set_xlabel("x (cell diameters)")
    ax_360.set_ylabel("y (cell diameters)")
    ax_360.set_title("360-deg Antipodal Positive Control (4x480 steps)", fontsize=9.2)
    ax_360.legend(fontsize=7.1, loc="upper right")

    # Panel 3: Pre-declared Part A gate bars
    bar_labels = [
        "Static\nmean\n(>=0.30)",
        "Static\nmin\n(>=0.15)",
        "4Q\nmean\n(>=0.12)",
        "4Q\nmin\n(>=0.08)",
        "Track\ngain\n(>=0.01)",
        "4Q inv\nmean\n(<=-0.05)",
        "360 dir\nmean\n(>=0.50)",
        "360 inv\nmean\n(<=-0.50)",
        "360 abl\nmean\n(<=1e-12)",
        "Iso\n||dCOM||\n(<=1e-12)",
    ]
    raw_bar_vals = [
        part_a["static_3dir"]["mean_progress"],  # type: ignore[index]
        part_a["static_3dir"]["min_progress"],  # type: ignore[index]
        part_a["orbit_4quad_live"]["mean_score"],  # type: ignore[index]
        part_a["orbit_4quad_live"]["min_score"],  # type: ignore[index]
        part_a["tracking_gain_over_fixed_start"],
        part_a["orbit_4quad_gradient_inverted"]["mean_score"],  # type: ignore[index]
        part_a["orbit_360_antipodal"]["mean_score"],  # type: ignore[index]
        part_a["orbit_360_gradient_inverted"]["mean_score"],  # type: ignore[index]
        part_a["orbit_360_field_ablated"]["mean_score"],  # type: ignore[index]
        part_a["orbit_4quad_adult_iso"]["max_com_displacement"],  # type: ignore[index]
    ]
    bar_vals = [0.0 if v is None else float(v) for v in raw_bar_vals]  # type: ignore[arg-type]
    bar_cols = [
        "tab:blue",
        "steelblue",
        "tab:green",
        "mediumseagreen",
        "tab:purple",
        "crimson",
        "darkcyan",
        "firebrick",
        "tab:gray",
        "olive",
    ]
    xi = np.arange(len(bar_labels))
    ax_bar.bar(xi, bar_vals, color=bar_cols, width=0.62)
    y_span = max(max(abs(v) for v in bar_vals), 0.5)
    for x_pos, raw_v, val in zip(xi, raw_bar_vals, bar_vals):
        lbl = "FAIL" if raw_v is None else (f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.3f}")
        va = "bottom" if val >= 0.0 else "top"
        dy = 0.025 * y_span if val >= 0.0 else -0.025 * y_span
        ax_bar.text(float(x_pos), val + dy, lbl, ha="center", va=va, fontsize=6.4)
    ax_bar.axhline(0.0, color="black", linewidth=0.9)
    ax_bar.set_ylim(-1.18 * y_span, 1.18 * y_span)
    ax_bar.set_xticks(xi, bar_labels, fontsize=6.5)
    ax_bar.set_ylabel("Score / ||dCOM|| (cell diameters)")
    ax_bar.set_title(f"Part A Gate: all_passed={part_a['all_passed']}", fontsize=9.4)
    ax_bar.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 8 Part A: Omnidirectional Steering & Moving-Beacon Orbit Gate",
        fontsize=11.0,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def run_part_a_diagnostics(
    out_dir: str | Path,
    *,
    config: OmniTaxisArenaConfig | None = None,
) -> dict[str, object]:
    """Run Slice 8 Part A gate (homogeneous_mode=True, using local _part_a_omni_steering_cppn())."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = OmniTaxisArenaConfig() if config is None else config
    base_phys = nt.build_taxis_physics_config(cfg)
    iso_phys = nt.build_taxis_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_omni_steering_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + 240.0

    dev_world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=default_slots,
        seed=cfg.rollout_seed,
        physics_dt=base_phys.dt,
        max_cells=base_phys.max_cells,
        physics_config=base_phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        field_source=None,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=dl)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _omni_morphology_metrics(dev_world, homogeneous_mode=True)
    cell_profiles = [int(c["profile"]) for c in snap55["cells"]]

    # 1. Static 3-dir (R=8, sigma=8, endpoint): mean >= 0.30, min >= 0.15
    static_arm = _run_static_multi_angle_arm(
        cppn,
        snap55,
        com55,
        nt.TRAIN_ANGLES_DEG,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
    )
    static_passed = (
        static_arm["status"] == "eligible"
        and float(static_arm["mean_progress"]) >= 0.30  # type: ignore[arg-type]
        and float(static_arm["min_progress"]) >= 0.15  # type: ignore[arg-type]
    )
    static_arm["passed"] = bool(static_passed)

    # 2. 4-quadrant orbit_chase (R=8, sigma=8, time-averaged, 90 deg @ 0.75 deg/step)
    orbit_live = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        record_frames=True,
        frame_stride=3,
    )
    orbit_fixed_start = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_start",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
    )
    orbit_fixed_mid = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_mid",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
    )
    track_gain_start = (
        None
        if (orbit_live["mean_score"] is None or orbit_fixed_start["mean_score"] is None)
        else float(orbit_live["mean_score"]) - float(orbit_fixed_start["mean_score"])  # type: ignore[arg-type]
    )
    track_gain_mid = (
        None
        if (orbit_live["mean_score"] is None or orbit_fixed_mid["mean_score"] is None)
        else float(orbit_live["mean_score"]) - float(orbit_fixed_mid["mean_score"])  # type: ignore[arg-type]
    )
    orbit_live_passed = (
        orbit_live["status"] == "eligible"
        and orbit_fixed_start["status"] == "eligible"
        and float(orbit_live["mean_score"]) >= 0.12  # type: ignore[arg-type]
        and float(orbit_live["min_score"]) >= 0.08  # type: ignore[arg-type]
        and track_gain_start is not None
        and track_gain_start >= 0.01
    )
    orbit_live["passed"] = bool(orbit_live_passed)

    orbit_inv = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        invert_field_gradient=True,
    )
    orbit_inv_passed = (
        orbit_inv["status"] == "eligible"
        and float(orbit_inv["mean_score"]) <= -0.05  # type: ignore[arg-type]
    )
    orbit_inv["passed"] = bool(orbit_inv_passed)

    orbit_field_abl = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
        zero_field_inputs=True,
        record_com_trace=True,
    )
    orbit_field_abl_passed = (
        orbit_field_abl["status"] == "eligible"
        and bool(orbit_field_abl.get("trajectories_bit_identical"))
        and float(orbit_field_abl["mean_score"]) <= 1e-12  # type: ignore[arg-type]
    )
    orbit_field_abl["passed"] = bool(orbit_field_abl_passed)

    orbit_iso = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=iso_phys,
        mono_deadline=dl,
        sense_mode="live",
        steps=cfg.episode_steps,
        sweep_deg=_ORBIT_4QUAD_SWEEP_DEG,
    )
    orbit_iso_passed = (
        orbit_iso["status"] == "eligible"
        and float(orbit_iso["max_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
    )
    orbit_iso["passed"] = bool(orbit_iso_passed)

    # 3. 360-deg antipodal positive control (4 episodes x 480 steps @ 0.75 deg/step, cum_dir_progress)
    orbit_360 = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=_ORBIT_360_STEPS,
        sweep_deg=_ORBIT_360_SWEEP_DEG,
        record_com_trace=True,
    )
    orbit_360_passed = (
        orbit_360["status"] == "eligible"
        and float(orbit_360["mean_score"]) >= 0.50  # type: ignore[arg-type]
    )
    orbit_360["passed"] = bool(orbit_360_passed)

    orbit_360_inv = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=_ORBIT_360_STEPS,
        sweep_deg=_ORBIT_360_SWEEP_DEG,
        invert_field_gradient=True,
    )
    orbit_360_inv_passed = (
        orbit_360_inv["status"] == "eligible"
        and float(orbit_360_inv["mean_score"]) <= -0.50  # type: ignore[arg-type]
    )
    orbit_360_inv["passed"] = bool(orbit_360_inv_passed)

    orbit_360_field_abl = _run_orbit_arm(
        cppn,
        snap55,
        com55,
        cfg,
        homogeneous_mode=True,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="live",
        metric_kind="cum_dir_progress",
        steps=_ORBIT_360_STEPS,
        sweep_deg=_ORBIT_360_SWEEP_DEG,
        zero_field_inputs=True,
        record_com_trace=True,
    )
    orbit_360_field_abl_passed = (
        orbit_360_field_abl["status"] == "eligible"
        and bool(orbit_360_field_abl.get("trajectories_bit_identical"))
        and abs(float(orbit_360_field_abl["mean_score"])) <= 1e-12  # type: ignore[arg-type]
    )
    orbit_360_field_abl["passed"] = bool(orbit_360_field_abl_passed)

    all_passed = bool(
        static_passed
        and orbit_live_passed
        and orbit_inv_passed
        and orbit_field_abl_passed
        and orbit_iso_passed
        and orbit_360_passed
        and orbit_360_inv_passed
        and orbit_360_field_abl_passed
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "part_a_cppn": (
            "_part_a_omni_steering_cppn (node 65 -> 36/66/67 removes tail-first +x "
            "node-55 sign flip; 68 -> 32 = 0.65 for undamped adult_iso stability)"
        ),
        "beacon_distance": cfg.beacon_distance,
        "field_sigma": cfg.field_sigma,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in snap55["cells"]],
        "cell_profiles": cell_profiles,
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": snap55["bonds"],
        "hinges": snap55["hinges"],
        "static_3dir": static_arm,
        "orbit_4quad_live": orbit_live,
        "orbit_4quad_fixed_start": orbit_fixed_start,
        "orbit_4quad_fixed_mid": orbit_fixed_mid,
        "tracking_gain_over_fixed_start": track_gain_start,
        "tracking_gain_over_fixed_mid": track_gain_mid,
        "orbit_4quad_gradient_inverted": orbit_inv,
        "orbit_4quad_field_ablated": orbit_field_abl,
        "orbit_4quad_adult_iso": orbit_iso,
        "orbit_360_antipodal": orbit_360,
        "orbit_360_gradient_inverted": orbit_360_inv,
        "orbit_360_field_ablated": orbit_360_field_abl,
    }
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    _plot_part_a_omni_mechanism(out / "part_a_omni_mechanism.png", summary)
    _save_orbit_4panel_gif(
        out / "part_a_orbit_chase.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        cell_profiles=cell_profiles,
        homogeneous_mode=True,
        bonds=summary["bonds"],  # type: ignore[arg-type]
        orbit_arm=orbit_live,
        com_origin=com55.tolist(),
        beacon_distance=cfg.beacon_distance,
        label_prefix=(
            f"Slice 8 Part A Hand-Built Swimmer Orbit Chase "
            f"(4Q mean={orbit_live['mean_score'] or 0.0:+.3f}, "
            f"gain={track_gain_start or 0.0:+.3f}, "
            f"360={orbit_360['mean_score'] or 0.0:+.3f})"
        ),
        keyframe_png_path=out / "part_a_orbit_chase_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Part B: 5-Condition Omnidirectional & Orbit Pursuit Evolution Harness
# ---------------------------------------------------------------------------


def _omni_provenance(deadline: float) -> dict[str, object]:
    """Extend Slice 7 provenance with neat_omnidirectional_taxis.py content & SHA-256."""
    prov = nt._provenance(deadline)
    root = Path(__file__).resolve().parents[2]
    rel = Path("experiments") / "body_observation" / "neat_omnidirectional_taxis.py"
    content = (root / rel).read_text(encoding="utf-8")
    self_entry = {
        "path": str(rel),
        "content": content,
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    sources = [self_entry, *prov["sources"]]  # type: ignore[misc]
    return {**prov, "sources": sources}


def _omni_config_from_dict(data: Mapping[str, object]) -> OmniTaxisArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return OmniTaxisArenaConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def _write_omni_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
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


def _matches_default_evolution_budget(cfg: OmniTaxisArenaConfig) -> bool:
    ref = replace(
        OmniTaxisArenaConfig(),
        seed=cfg.seed,
        arm=cfg.arm,
        trial_timeout_seconds=cfg.trial_timeout_seconds,
        suite_timeout_seconds=cfg.suite_timeout_seconds,
        compare_timeout_seconds=cfg.compare_timeout_seconds,
    )
    return cfg == ref


def run_omni_trial(config: OmniTaxisArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded Slice 8 trial + unified 19/20-arm champion battery."""
    if not isinstance(config, OmniTaxisArenaConfig):
        raise ValueError("config must be an OmniTaxisArenaConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.trial_timeout_seconds
    spec = config.arm_spec()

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

    speciated = True
    planned = config.population_size * (config.generations + 1)

    try:
        cppn_runner._remaining(deadline)
        scaffold = nt._seed_uniform_scaffold(
            config.seed,
            input_size=nt._INPUT_SIZE,
            output_ids=nt._OUTPUT_IDS,
            initial_edge_count=config.initial_edge_count,
            min_edges_per_output=config.min_edges_per_output,
        )
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_omnidirectional_taxis_slice8",
                "config": asdict(config),
                "arm": config.arm,
                "arm_spec": asdict(spec),
                "sensing_flags": config.sensing_flags(),
                "homogeneous_mode": spec.homogeneous_mode,
                "adhesion_config": None,
                "evolves_interpreter": True,
                "selection_uses_species": speciated,
                "speciation_uses_interpreter": False,
                "input_size": nt._INPUT_SIZE,
                "output_size": nt._OUTPUT_SIZE,
                "output_ids": list(nt._OUTPUT_IDS),
                "train_angles_deg": list(nt.TRAIN_ANGLES_DEG),
                "heldout_angles_deg": list(nt.HELDOUT_ANGLES_DEG),
                "orbit_4quad_episodes": [list(e) for e in ORBIT_4QUAD_EPISODES],
                "orbit_360_steps": _ORBIT_360_STEPS,
                "bending_homogeneous_preset": asdict(BENDING_HOMOGENEOUS_PRESET),
                "bending_tissue_presets": {
                    str(pid): asdict(p) for pid, p in BENDING_TISSUE_PRESETS.items()
                },
                "max_connections_counts": "enabled",
                "ineligible_physics_reasons": list(INELIGIBLE_PHYSICS_REASONS),
                "initial_scaffold": [list(edge) for edge in scaffold],
                "planned_evaluations": planned,
            },
        )
        cppn_runner._write_json(out / "provenance.json", _omni_provenance(deadline))

        tracker = InnovationTracker(
            nt._INPUT_SIZE,
            nt._OUTPUT_SIZE,
            nt._OUTPUT_IDS,
            initial_node_ids=nt._OUTPUT_IDS,
        )
        representatives: tuple[tuple[int, NEATGenome], ...] = ()
        next_species_id = 0
        previous: list[LocomotionCandidate] = []
        prev_slot_genomes: dict[str, InterpreterGenome] = {}
        parent_pools: list[dict[str, object]] = []
        metrics: list[tuple[object, ...]] = []
        species_rows: list[dict[str, object]] = []
        generation_timings: list[dict[str, object]] = []
        completed = 0

        best_overall_key: tuple[float, int, int] | None = None
        best_overall_info: dict[str, object] | None = None
        best_overall_genome: NEATGenome | None = None
        best_overall_slots: InterpreterGenome | None = None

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
                gen_slots: list[InterpreterGenome] = []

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
                        "interpreter_crossover": None,
                        "interpreter_mutation": None,
                    }
                    crossover_rec: dict[str, object] | None = None
                    struct_rec: dict[str, object] | None = None
                    interp_crossover_rec: dict[str, object] | None = None
                    interp_mut_changes: list[dict[str, object]] = []

                    if generation == 0:
                        seeds["initialization"] = [*words, 0]
                        genome = nt._initial_uniform_genome(
                            cppn_runner._rng([*words, 0]),
                            scaffold,
                            tracker,
                            input_size=nt._INPUT_SIZE,
                            output_ids=nt._OUTPUT_IDS,
                            weight_init_scale=config.weight_init_scale,
                            bias_init_scale=config.bias_init_scale,
                        )
                        slot_genome = InterpreterGenome.default()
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
                            slot_genome = prev_slot_genomes[p1.candidate_id].copy()
                        elif (
                            config.crossover_prob > 0.0
                            and rng_sel.random() < config.crossover_prob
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
                            seeds["interpreter_crossover"] = [*words, 5]
                            slot_genome, interp_crossover_rec = crossover_interpreter(
                                prev_slot_genomes[p1.candidate_id],
                                prev_slot_genomes[p2.candidate_id],
                                cppn_runner._rng([*words, 5]),
                            )
                        else:
                            p1 = pool[int(rng_sel.integers(len(pool)))]
                            parent_ids = [p1.candidate_id]
                            mate_mode = "asexual"
                            genome = p1.genome.copy()
                            slot_genome = prev_slot_genomes[p1.candidate_id].copy()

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
                        seeds["interpreter_mutation"] = [*words, 6]
                        slot_genome, interp_mut_changes = slot_genome.mutate(
                            config.slot_mutation_prob,
                            cppn_runner._rng([*words, 6]),
                        )

                    eval_res = evaluate_omni_candidate(
                        genome, slot_genome, config, deadline=deadline
                    )
                    gen_genomes.append(genome)
                    gen_slots.append(slot_genome)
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
                            "interpreter_crossover": interp_crossover_rec,
                            "interpreter_mutations": interp_mut_changes,
                            "genotype": genome.to_dict(),
                            "interpreter_genotype": slot_genome.to_dict(),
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
                next_slot_map: dict[str, InterpreterGenome] = {}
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
                    if cand_obj.status == "eligible":
                        assert cand_obj.displacement is not None
                        cand_key = (-cand_obj.displacement, generation, slot)
                        if best_overall_key is None or cand_key < best_overall_key:
                            best_overall_key = cand_key
                            best_overall_genome = gen_genomes[slot]
                            best_overall_slots = gen_slots[slot]
                            best_overall_info = dict(ordered_rec)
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
                            "species_id": sp.species_id,
                            "size": len(sp_members),
                            "eligible_size": len(sp_elig),
                            "max_training_score": float(max(sp_elig)) if sp_elig else 0.0,
                            "median_training_score": (
                                float(np.median(sp_elig)) if sp_elig else 0.0
                            ),
                        }
                    )

                evals_gen = [r["evaluation"] for r in pending_records]
                cell_counts = [int(ev["final_cells"]) for ev in evals_gen]  # type: ignore[index]
                hinge_counts = [int(ev["hinges"]) for ev in evals_gen]  # type: ignore[index]
                disp_vals = [
                    float(ev["mean_episode_displacement"])  # type: ignore[index]
                    for ev in evals_gen
                    if ev["mean_episode_displacement"] is not None  # type: ignore[index]
                ]
                loci_counts = [int(ev["differing_slot_loci"]) for ev in evals_gen]  # type: ignore[index]
                stem_counts = [int(ev["stem_cells"]) for ev in evals_gen]  # type: ignore[index]
                muscle_counts = [int(ev["muscle_cells"]) for ev in evals_gen]  # type: ignore[index]
                skel_counts = [int(ev["skeleton_cells"]) for ev in evals_gen]  # type: ignore[index]
                elig_count = len(elig_scores)
                metrics.append(
                    (
                        generation,
                        completed,
                        elig_count,
                        config.population_size - elig_count,
                        float(max(elig_scores)),
                        float(np.median(elig_scores)),
                        len(sp_result.species),
                        float(np.mean(cell_counts)),
                        int(max(cell_counts)),
                        float(np.mean(hinge_counts)),
                        float(np.mean(disp_vals)) if disp_vals else 0.0,
                        float(np.mean(loci_counts)),
                        float(np.mean(stem_counts)),
                        float(np.mean(muscle_counts)),
                        float(np.mean(skel_counts)),
                    )
                )
                _write_omni_metrics(out, metrics)
                _write_csv(out / "species_summary.csv", species_rows)
                cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

                gen_elapsed = time.perf_counter() - gen_t0
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": gen_elapsed,
                        "max_training_score": float(max(elig_scores)),
                        "eligible_count": elig_count,
                    }
                )
                cppn_runner._write_json(out / "generation_timings.json", generation_timings)

                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)
                previous = current
                prev_slot_genomes = next_slot_map

        assert (
            best_overall_genome is not None
            and best_overall_slots is not None
            and best_overall_info is not None
        )
        ab_t0 = time.perf_counter()
        status["active_candidate"] = {
            "phase": "champion_battery",
            "champion_id": best_overall_info["candidate_id"],
        }
        cppn_runner._write_json(out / "status.json", status)
        battery = run_omni_champion_battery(
            best_overall_genome, best_overall_slots, config, deadline=deadline
        )
        battery["champion_id"] = best_overall_info["candidate_id"]
        battery["champion_generation"] = best_overall_info["generation"]
        battery["champion_slot"] = best_overall_info["slot"]
        battery["champion_training_score"] = best_overall_info["training_score"]
        battery["champion_genotype"] = best_overall_genome.to_dict()
        cppn_runner._write_json(out / "champion_battery.json", battery)

        ab_elapsed = time.perf_counter() - ab_t0
        status["status"] = "completed"
        status["active_candidate"] = None
        status["ablation_elapsed_seconds"] = ab_elapsed
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
    except nt._SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {
            "exception": failure_exception_name(exc),
            "message": str(exc),
        }
        cppn_runner._write_json(out / "status.json", status)
        raise
    return out


def execute_omni_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = PRODUCTION_SEEDS,
    arms: Sequence[OmniCondition] = OMNI_CONDITIONS,
    replicates: Sequence[str] = PRODUCTION_REPLICATES,
    template: OmniTaxisArenaConfig | None = None,
    suite_timeout_seconds: float | None = None,
    max_workers: int = 1,
) -> Path:
    """Execute Slice 8 trials in replicate-outer order so wave 1 saturates --workers 6 cleanly."""
    seeds_t = nt._seeds_tuple(seeds)
    arm_tuple = tuple(arms)
    _require(
        set(arm_tuple) == set(OMNI_CONDITIONS) and len(arm_tuple) == len(OMNI_CONDITIONS),
        "arms must be a permutation of OMNI_CONDITIONS",
    )
    rep_tuple = tuple(str(r) for r in replicates)
    _require(
        rep_tuple in (PRODUCTION_REPLICATES, PILOT_REPLICATES),
        f"replicates must be {PRODUCTION_REPLICATES} or {PILOT_REPLICATES}",
    )
    template = OmniTaxisArenaConfig() if template is None else template
    if not isinstance(template, OmniTaxisArenaConfig):
        raise ValueError("template must be an OmniTaxisArenaConfig")
    eff_suite_timeout = (
        template.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    if (
        not isinstance(eff_suite_timeout, Real)
        or isinstance(eff_suite_timeout, bool)
        or not math.isfinite(eff_suite_timeout)
        or eff_suite_timeout <= 0.0
    ):
        raise ValueError("suite_timeout_seconds must be positive and finite")
    if (
        not isinstance(max_workers, Integral)
        or isinstance(max_workers, bool)
        or int(max_workers) < 1
    ):
        raise ValueError("max_workers must be an integer >= 1")

    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + eff_suite_timeout
    total_trials = len(rep_tuple) * len(arm_tuple) * len(seeds_t)

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "template": asdict(template),
        "seeds": list(seeds_t),
        "arms": list(OMNI_CONDITIONS),
        "execution_arm_order": list(arm_tuple),
        "replicates": list(rep_tuple),
        "suite_timeout_seconds": eff_suite_timeout,
        "max_workers": int(max_workers),
        "cpu_count": os.cpu_count(),
        "approved_budget": (
            seeds_t == PRODUCTION_SEEDS
            and rep_tuple == PRODUCTION_REPLICATES
            and _matches_default_evolution_budget(template)
        ),
        "completed_trials": 0,
        "total_trials": total_trials,
        "active_trial": None,
        "active_trials": [],
        "elapsed_seconds": 0.0,
        "failure": None,
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    cppn_runner._write_json(root / "suite.json", manifest)

    try:
        manifest["provenance"] = _omni_provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        # Replicate-outer order: all 5 'first' arms run first, then 'repeat'.
        tasks: list[SuiteTrialTask] = []
        for replicate in rep_tuple:
            for seed in seeds_t:
                for arm in arm_tuple:
                    out = root / replicate / arm / f"seed_{seed}"
                    tasks.append(
                        SuiteTrialTask(
                            label=str(out.relative_to(root)),
                            out_dir=out,
                            config=replace(template, seed=seed, arm=arm),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_omnidirectional_taxis",
            worker_func="run_omni_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=eff_suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_omni_trial,  # type: ignore[arg-type]
        )

        manifest["active_trial"] = None
        manifest["active_trials"] = []
        manifest["status"] = "trials_completed"
        manifest["elapsed_seconds"] = time.perf_counter() - suite_started
        cppn_runner._write_json(root / "suite.json", manifest)
    except nt._SUITE_ERRORS as exc:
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


@dataclass(frozen=True)
class _LoadedOmniTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _opt_float(v: object) -> float | None:
    return None if v is None else float(v)  # type: ignore[arg-type]


def _load_and_verify_omni_trial(
    path: Path, expected_cfg: OmniTaxisArenaConfig, suite_prov: Mapping[str, object]
) -> _LoadedOmniTrial:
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
    saved_cfg = _omni_config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_omnidirectional_taxis_slice8"
        and cfg_doc["arm"] == expected_cfg.arm
        and cfg_doc["input_size"] == nt._INPUT_SIZE
        and cfg_doc["output_size"] == nt._OUTPUT_SIZE
        and cfg_doc["max_connections_counts"] == "enabled"
        and cfg_doc["speciation_uses_interpreter"] is False
        and replace(
            saved_cfg,
            trial_timeout_seconds=expected_cfg.trial_timeout_seconds,
            suite_timeout_seconds=expected_cfg.suite_timeout_seconds,
            compare_timeout_seconds=expected_cfg.compare_timeout_seconds,
        )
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
    battery = _read_json(path / "champion_battery.json")

    # Verify static & moving sanity invariants
    iso_arm = battery["static_adult_iso"]
    iso_max = iso_arm.get("max_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: static_adult_iso displacement exceeded 1e-12 invariance bound",
    )
    for abl_key, score_key, use_abs in (
        ("static_field_ablated", "mean_progress", False),
        ("orbit_4quad_field_ablated", "mean_score", False),
        ("orbit_360_field_ablated", "mean_score", True),
    ):
        abl = battery[abl_key]
        if abl["status"] == "eligible":
            val = float(abl[score_key])
            bound_ok = abs(val) <= 1e-12 if use_abs else val <= 1e-12
            _require(
                bound_ok and bool(abl.get("trajectories_bit_identical")),
                f"{path}: {abl_key} sanity check failed ({val})",
            )
    if expected_cfg.arm_spec().homogeneous_mode:
        _require(
            battery["static_adult_homogenized"]["status"] == "not_applicable",
            f"{path}: homo arm must have static_adult_homogenized=not_applicable",
        )
    else:
        _require(
            battery["static_adult_homogenized"]["status"] in ("eligible", "ineligible"),
            f"{path}: diff arm must execute static_adult_homogenized",
        )

    recomputed_static_cls, recomputed_static_fails = classify_static_taxis_champion(
        battery
    )
    recomputed_orbit_cls, recomputed_orbit_fails = classify_orbit_tracker_champion(
        battery
    )
    _require(
        recomputed_static_cls == battery["static_classification"]
        and recomputed_static_fails == int(battery["shared_static_physics_failures"])
        and recomputed_orbit_cls == battery["orbit_classification"]
        and recomputed_orbit_fails == int(battery["shared_orbit_physics_failures"]),
        f"{path}: champion classification mismatch",
    )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    inelig_reasons: Counter[str] = Counter()
    default_interp_dict = InterpreterGenome.default().to_dict()

    for line in lines:
        row = json.loads(line)
        restored_cppn = NEATGenome.from_dict(row["genotype"])
        restored_interp = InterpreterGenome.from_dict(row["interpreter_genotype"])
        _require(
            restored_cppn.to_dict() == row["genotype"]
            and restored_interp.to_dict() == row["interpreter_genotype"],
            f"{path}: genotype round-trip mismatch at {row['candidate_id']}",
        )
        if row["generation"] == 0:
            _require(
                row["interpreter_genotype"] == default_interp_dict,
                f"{path}: expected default InterpreterGenome at {row['candidate_id']}",
            )
        if row["status"] == "ineligible":
            _require(
                row["training_score"] is None,
                f"{path}: ineligible candidate must have training_score=None",
            )
            inelig_reasons[str(row["reason"])] += 1
        rows.append(row)

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    tr_ep = battery["static_train_3dir"]["episodes"]
    ho_ep = battery["static_heldout_3dir"]["episodes"]
    orb_ep = battery["orbit_4quad_live"]["episodes"]
    trial_summary: dict[str, object] = {
        "arm": expected_cfg.arm,
        "seed": expected_cfg.seed,
        "homogeneous_mode": expected_cfg.arm_spec().homogeneous_mode,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "champion_id": battery["champion_id"],
        "champion_training_score": float(battery["champion_training_score"]),
        "static_classification": battery["static_classification"],
        "shared_static_physics_failures": int(battery["shared_static_physics_failures"]),
        "orbit_classification": battery["orbit_classification"],
        "shared_orbit_physics_failures": int(battery["shared_orbit_physics_failures"]),
        "total_battery_physics_failures": int(battery["total_battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_stem_cells": int(battery["stem_cells"]),
        "champion_muscle_cells": int(battery["muscle_cells"]),
        "champion_skeleton_cells": int(battery["skeleton_cells"]),
        "champion_tissue_composition": str(battery["tissue_composition"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "static_train_mean": _opt_float(battery["static_train_3dir"]["mean_progress"]),
        "static_train_min": _opt_float(battery["static_train_3dir"]["min_progress"]),
        "static_0deg": _opt_float(tr_ep["0"]["progress"]),
        "static_120deg": _opt_float(tr_ep["120"]["progress"]),
        "static_240deg": _opt_float(tr_ep["240"]["progress"]),
        "static_heldout_mean": _opt_float(
            battery["static_heldout_3dir"]["mean_progress"]
        ),
        "static_heldout_min": _opt_float(
            battery["static_heldout_3dir"]["min_progress"]
        ),
        "static_60deg": _opt_float(ho_ep["60"]["progress"]),
        "static_180deg": _opt_float(ho_ep["180"]["progress"]),
        "static_300deg": _opt_float(ho_ep["300"]["progress"]),
        "static_6dir_min": _opt_float(battery["static_6dir_min"]),
        "static_6dir_mean": _opt_float(battery["static_6dir_mean"]),
        "static_gradient_inverted": _opt_float(
            battery["static_gradient_inverted"]["mean_progress"]
        ),
        "static_switch_approach": _opt_float(
            battery["mid_flight_switch"]["leg2_approach_120deg"]
        ),
        "static_switch_extra": _opt_float(
            battery["mid_flight_switch"]["extra_approach_over_no_switch"]
        ),
        "static_signaling_ablated": _opt_float(
            battery["static_signaling_ablated"]["mean_progress"]
        ),
        "static_field_ablated": _opt_float(
            battery["static_field_ablated"]["mean_progress"]
        ),
        "static_adult_iso_status": str(battery["static_adult_iso"]["status"]),
        "static_adult_iso_max_disp": _opt_float(
            battery["static_adult_iso"].get("max_com_displacement")
        ),
        "static_drive_off": _opt_float(battery["static_drive_off"]["mean_progress"]),
        "static_frozen_drive": _opt_float(
            battery["static_frozen_drive"]["mean_progress"]
        ),
        "static_axial_only": _opt_float(battery["static_axial_only"]["mean_progress"]),
        "static_adult_homogenized": _opt_float(
            battery["static_adult_homogenized"]["mean_progress"]
        ),
        "static_adult_homogenized_status": str(
            battery["static_adult_homogenized"]["status"]
        ),
        "static_dev_default_interpreter_mean": _opt_float(
            battery["static_dev_default_interpreter"]["mean_episode_score"]
        ),
        "orbit_4quad_mean": _opt_float(battery["orbit_4quad_mean"]),
        "orbit_4quad_min": _opt_float(battery["orbit_4quad_min"]),
        "orbit_4quad_balanced": _opt_float(battery["orbit_4quad_balanced"]),
        "orbit_ep0_0_ccw": _opt_float(orb_ep["ep0_0_ccw"]["score"]),
        "orbit_ep1_180_ccw": _opt_float(orb_ep["ep1_180_ccw"]["score"]),
        "orbit_ep2_0_cw": _opt_float(orb_ep["ep2_0_cw"]["score"]),
        "orbit_ep3_180_cw": _opt_float(orb_ep["ep3_180_cw"]["score"]),
        "orbit_4quad_fixed_start_mean": _opt_float(
            battery["orbit_4quad_fixed_start"]["mean_score"]
        ),
        "orbit_4quad_fixed_mid_mean": _opt_float(
            battery["orbit_4quad_fixed_mid"]["mean_score"]
        ),
        "tracking_gain_over_fixed_start": _opt_float(
            battery["tracking_gain_over_fixed_start"]
        ),
        "tracking_gain_over_fixed_mid": _opt_float(
            battery["tracking_gain_over_fixed_mid"]
        ),
        "orbit_4quad_second_half_heading_alignment": _opt_float(
            battery["orbit_4quad_second_half_heading_alignment"]
        ),
        "orbit_4quad_gradient_inverted": _opt_float(
            battery["orbit_4quad_gradient_inverted"]["mean_score"]
        ),
        "orbit_4quad_field_ablated": _opt_float(
            battery["orbit_4quad_field_ablated"]["mean_score"]
        ),
        "orbit_360_mean": _opt_float(battery["orbit_360_mean"]),
        "orbit_360_min": _opt_float(battery["orbit_360_min"]),
        "orbit_360_time_avg_closeness": _opt_float(
            battery.get("orbit_360_time_avg_closeness")
        ),
        "orbit_360_field_ablated": _opt_float(
            battery["orbit_360_field_ablated"]["mean_score"]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
    }
    return _LoadedOmniTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_omni_champion_replay(
    battery: Mapping[str, object],
    config: OmniTaxisArenaConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Independently reconstruct champion genotypes and verify deterministic bit-exact replay."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_omni_candidate(genome, slot_genome, config, deadline=deadline)
    _require(
        eval_res["status"] == "eligible"
        and eval_res["training_score"] == battery["champion_training_score"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_omni_champion_battery(
        genome,
        slot_genome,
        config,
        deadline=deadline,
        orbit_360_steps=int(battery.get("orbit_360_steps", _ORBIT_360_STEPS)),  # type: ignore[arg-type]
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_training_score"] = battery["champion_training_score"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion battery replay mismatch for {config.arm} seed {config.seed}",
    )
    return {
        "arm": config.arm,
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "static_classification": str(replayed["static_classification"]),
        "orbit_classification": str(replayed["orbit_classification"]),
        "matched": True,
    }


def _select_best_static_6dir(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    """Select best static omnidirectional swimmer strictly via unified battery metrics."""
    cls_rank = {"multi_direction_taxis": 2, "partial_or_gated_taxis": 1, "non_tactic": 0}

    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, float, int]:
        _, seed, bat = item
        s_min = bat.get("static_6dir_min")
        s_mean = bat.get("static_6dir_mean")
        return (
            cls_rank.get(str(bat["static_classification"]), 0),
            -1e9 if s_min is None else float(s_min),  # type: ignore[arg-type]
            -1e9 if s_mean is None else float(s_mean),  # type: ignore[arg-type]
            -int(seed),
        )

    arm, seed, chosen = max(entries, key=_key)
    s_min = chosen.get("static_6dir_min")
    s_mean = chosen.get("static_6dir_mean")
    s_min_s = "n/a" if s_min is None else f"{float(s_min):+.3f}"  # type: ignore[arg-type]
    s_mean_s = "n/a" if s_mean is None else f"{float(s_mean):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best static 6-dir: {arm} s{seed} ({chosen['champion_id']}, "
        f"{chosen['static_classification']}, {chosen['tissue_composition']}, "
        f"6dir min={s_min_s}, mean={s_mean_s})"
    )
    return (
        chosen,
        label,
        {
            "arm": arm,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "static_classification": chosen["static_classification"],
            "tissue_composition": chosen["tissue_composition"],
            "static_6dir_min": _opt_float(s_min),
            "static_6dir_mean": _opt_float(s_mean),
        },
    )


def _select_best_orbit_chaser(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    """Select best active orbit chaser strictly via unified battery metrics."""
    cls_rank = {"active_orbit_tracker": 2, "partial_orbit_responder": 1, "non_tracker": 0}

    def _key(
        item: tuple[str, int, dict[str, object]]
    ) -> tuple[int, float, float, float, int]:
        _, seed, bat = item
        bal = bat.get("orbit_4quad_balanced")
        gain = bat.get("tracking_gain_over_fixed_start")
        o360 = bat.get("orbit_360_mean")
        return (
            cls_rank.get(str(bat["orbit_classification"]), 0),
            -1e9 if bal is None else float(bal),  # type: ignore[arg-type]
            -1e9 if gain is None else float(gain),  # type: ignore[arg-type]
            -1e9 if o360 is None else float(o360),  # type: ignore[arg-type]
            -int(seed),
        )

    arm, seed, chosen = max(entries, key=_key)
    bal = chosen.get("orbit_4quad_balanced")
    gain = chosen.get("tracking_gain_over_fixed_start")
    o360 = chosen.get("orbit_360_mean")
    bal_s = "n/a" if bal is None else f"{float(bal):+.3f}"  # type: ignore[arg-type]
    gain_s = "n/a" if gain is None else f"{float(gain):+.3f}"  # type: ignore[arg-type]
    o360_s = "n/a" if o360 is None else f"{float(o360):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best orbit chaser: {arm} s{seed} ({chosen['champion_id']}, "
        f"{chosen['orbit_classification']}, {chosen['tissue_composition']}, "
        f"4Q bal={bal_s}, gain={gain_s}, 360={o360_s})"
    )
    return (
        chosen,
        label,
        {
            "arm": arm,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "orbit_classification": chosen["orbit_classification"],
            "tissue_composition": chosen["tissue_composition"],
            "orbit_4quad_balanced": _opt_float(bal),
            "tracking_gain_over_fixed_start": _opt_float(gain),
            "orbit_360_mean": _opt_float(o360),
        },
    )


def _plot_omni_evolution_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    """Compare all 5 conditions strictly on unified champion battery metrics (never training fitness)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2))
    ax_static, ax_orbit, ax_cls, ax_abl = axes.flat

    short_names = [
        "homo\nbal_3dir",
        "homo\norbit",
        "diff\nbal_3dir",
        "diff\norbit",
        "homo\nmean_ctrl",
    ]
    x_c = np.arange(len(OMNI_CONDITIONS))

    # Panel (0, 0): Unified static 6-dir omnidirectional generalization
    w = 0.20
    for offset, key, lbl, col in (
        (-1.5 * w, "static_6dir_min", "6-dir min", "tab:blue"),
        (-0.5 * w, "static_train_mean", "train 3-dir mean", "tab:green"),
        (0.5 * w, "static_heldout_mean", "heldout 3-dir mean", "darkcyan"),
        (1.5 * w, "static_gradient_inverted", "grad inverted", "crimson"),
    ):
        means = []
        for arm in OMNI_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["arm"] == arm and r[key] is not None
            ]
            means.append(float(np.mean(vals)) if vals else 0.0)
        ax_static.bar(x_c + offset, means, width=w, color=col, label=lbl)
    ax_static.axhline(0.0, color="black", linewidth=0.8)
    ax_static.axhline(STATIC_MULTI_THETA, color="tab:blue", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_static.set_xticks(x_c, short_names, fontsize=8.0)
    ax_static.set_ylabel("Progress (cell diameters)")
    ax_static.set_title("Unified Static 6-Dir Battery (R=8, sigma=8)")
    ax_static.legend(fontsize=7.4)
    ax_static.grid(alpha=0.3, axis="y")

    # Panel (0, 1): Unified moving-beacon orbit pursuit battery
    w2 = 0.16
    for offset, key, lbl, col in (
        (-2.0 * w2, "orbit_4quad_balanced", "4Q balanced", "tab:blue"),
        (-1.0 * w2, "orbit_4quad_min", "4Q min", "steelblue"),
        (0.0 * w2, "tracking_gain_over_fixed_start", "track gain vs start", "tab:purple"),
        (1.0 * w2, "orbit_360_mean", "360 cum dir_prog", "tab:green"),
        (2.0 * w2, "orbit_4quad_gradient_inverted", "4Q grad inv", "crimson"),
    ):
        means = []
        for arm in OMNI_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["arm"] == arm and r[key] is not None
            ]
            means.append(float(np.mean(vals)) if vals else 0.0)
        ax_orbit.bar(x_c + offset, means, width=w2, color=col, label=lbl)
    ax_orbit.axhline(0.0, color="black", linewidth=0.8)
    ax_orbit.axhline(ORBIT_MIN_THETA, color="steelblue", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_orbit.set_xticks(x_c, short_names, fontsize=8.0)
    ax_orbit.set_ylabel("Closeness / cum dir_prog (cell diameters)")
    ax_orbit.set_title("Unified Moving-Beacon Orbit Battery (R=8, 0.75 deg/step)")
    ax_orbit.legend(fontsize=7.2)
    ax_orbit.grid(alpha=0.3, axis="y")

    # Panel (1, 0): Pre-declared unified classification counts (static + orbit side-by-side)
    bw_c = 0.34
    multi_counts = [
        sum(
            1
            for r in per_trial
            if r["arm"] == arm and r["static_classification"] == "multi_direction_taxis"
        )
        for arm in OMNI_CONDITIONS
    ]
    partial_static = [
        sum(
            1
            for r in per_trial
            if r["arm"] == arm and r["static_classification"] == "partial_or_gated_taxis"
        )
        for arm in OMNI_CONDITIONS
    ]
    tracker_counts = [
        sum(
            1
            for r in per_trial
            if r["arm"] == arm and r["orbit_classification"] == "active_orbit_tracker"
        )
        for arm in OMNI_CONDITIONS
    ]
    partial_orbit = [
        sum(
            1
            for r in per_trial
            if r["arm"] == arm and r["orbit_classification"] == "partial_orbit_responder"
        )
        for arm in OMNI_CONDITIONS
    ]
    ax_cls.bar(
        x_c - 0.5 * bw_c, multi_counts, width=bw_c, color="tab:green", label="multi_direction_taxis"
    )
    ax_cls.bar(
        x_c - 0.5 * bw_c,
        partial_static,
        bottom=multi_counts,
        width=bw_c,
        color="#a6dba0",
        label="partial_or_gated_taxis",
    )
    ax_cls.bar(
        x_c + 0.5 * bw_c,
        tracker_counts,
        width=bw_c,
        color="tab:purple",
        label="active_orbit_tracker",
    )
    ax_cls.bar(
        x_c + 0.5 * bw_c,
        partial_orbit,
        bottom=tracker_counts,
        width=bw_c,
        color="#c2a5cf",
        label="partial_orbit_responder",
    )
    ax_cls.set_xticks(x_c, short_names, fontsize=8.0)
    ax_cls.set_ylim(0, max(1.0, float(len(seeds)) + 0.6))
    ax_cls.set_ylabel("Champions (count)")
    ax_cls.set_title(f"Pre-Declared Unified Classifications (n={len(seeds)} seeds/arm)")
    ax_cls.legend(fontsize=7.3, ncol=2)
    ax_cls.grid(alpha=0.3, axis="y")

    # Panel (1, 1): Causal ablations on static 3-dir across all 5 arms
    abl_specs = (
        ("static_train_mean", "train", "tab:blue"),
        ("static_signaling_ablated", "sig_abl", "tab:orange"),
        ("static_axial_only", "axial", "tab:red"),
        ("static_frozen_drive", "frozen", "tab:gray"),
        ("static_dev_default_interpreter_mean", "def_int", "tab:brown"),
        ("static_adult_homogenized", "homog(diff)", "tab:pink"),
    )
    w3 = 0.13
    for idx_a, (key, lbl, col) in enumerate(abl_specs):
        offset = (idx_a - 0.5 * (len(abl_specs) - 1)) * w3
        vals = []
        for arm in OMNI_CONDITIONS:
            vs = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["arm"] == arm and r[key] is not None
            ]
            vals.append(float(np.mean(vs)) if vs else 0.0)
        ax_abl.bar(x_c + offset, vals, width=w3, color=col, label=lbl)
    ax_abl.axhline(0.0, color="black", linewidth=0.8)
    ax_abl.set_xticks(x_c, short_names, fontsize=8.0)
    ax_abl.set_ylabel("Mean static 3-dir progress")
    ax_abl.set_title("Champion Causal Ablations (N/A omitted)")
    ax_abl.legend(fontsize=7.1, ncol=3)
    ax_abl.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Strategy D Slice 8: Unified Battery Comparison (Omnidirectional Steering & Orbit Pursuit)",
        fontsize=11.6,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def compare_omni_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Read-only semantic comparator, independent replay verifier, Slice 7 parity check, and PNG/GIF renderer."""
    root, out = Path(run_root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = _read_json(root / "suite.json")
    template = _omni_config_from_dict(manifest["template"])
    eff_timeout = (
        template.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    deadline = started + eff_timeout
    status: dict[str, object] = {"status": "running", "failure": None}
    cppn_runner._write_json(out / "status.json", status)

    try:
        seeds = nt._seeds_tuple(manifest["seeds"])
        replicates = tuple(str(r) for r in manifest["replicates"])
        _require(
            replicates in (PRODUCTION_REPLICATES, PILOT_REPLICATES),
            f"unsupported replicates in suite.json: {replicates}",
        )
        expected_trials = len(seeds) * len(OMNI_CONDITIONS) * len(replicates)
        _require(
            manifest["schema_version"] == 1
            and manifest["status"] == "trials_completed"
            and manifest["completed_trials"] == expected_trials
            and manifest["failure"] is None,
            "suite incomplete or plan mismatch",
        )
        suite_prov = _provenance_identity(manifest["provenance"])
        _require(
            suite_prov["python_version"] == sys.version
            and suite_prov["numpy_version"] == np.__version__
            and suite_prov["platform"] == platform.platform(),
            "comparison requires the recorded Python/NumPy/platform",
        )
        self_rel = str(
            Path("experiments") / "body_observation" / "neat_omnidirectional_taxis.py"
        )
        current_prov = _provenance_identity(_omni_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in suite_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(current_core == suite_core, "comparison requires unchanged core sources")

        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        slice7_parity: dict[str, dict[str, object]] = {}
        restored_genotypes = 0
        has_repeat = replicates == PILOT_REPLICATES
        check_slice7_parity = _matches_default_evolution_budget(template)

        for seed in seeds:
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_rows: dict[str, dict[str, object]] = {}

            for arm in OMNI_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(template, seed=seed, arm=arm)
                first = _load_and_verify_omni_trial(
                    root / "first" / arm / f"seed_{seed}", cfg, suite_prov
                )
                restored_genotypes += len(first.rows)

                if has_repeat:
                    repeat = _load_and_verify_omni_trial(
                        root / "repeat" / arm / f"seed_{seed}", cfg, suite_prov
                    )
                    restored_genotypes += len(repeat.rows)
                    _require(
                        first.tracker == repeat.tracker,
                        f"tracker mismatch: {arm}, seed {seed}",
                    )
                    _require(
                        first.parent_pools == repeat.parent_pools,
                        f"parent_pools mismatch: {arm}, seed {seed}",
                    )
                    _require(
                        first.species_csv == repeat.species_csv,
                        f"species_summary mismatch: {arm}, seed {seed}",
                    )
                    _require(
                        first.battery == repeat.battery,
                        f"champion_battery mismatch: {arm}, seed {seed}",
                    )
                    for key in _METRIC_NAMES:
                        _require(
                            np.array_equal(first.metrics[key], repeat.metrics[key]),
                            f"metrics.{key} mismatch: {arm}, seed {seed}",
                        )
                    for row_a, row_b in zip(first.rows, repeat.rows):
                        _require(
                            row_a == row_b,
                            f"repeat mismatch: {arm}, seed {seed}, candidate {row_a['candidate_id']}",
                        )
                    del repeat

                if seed_init_ref is None:
                    seed_init_ref = first.initial_pairs
                else:
                    _require(
                        first.initial_pairs == seed_init_ref,
                        f"initial population mismatch across arms: seed {seed}",
                    )

                if (
                    check_slice7_parity
                    and arm == "homo_mean_only_control"
                    and seed in SLICE7_PARITY_EXPECTED
                ):
                    exp_id, exp_score = SLICE7_PARITY_EXPECTED[seed]
                    got_id = str(first.battery["champion_id"])
                    got_score = float(first.battery["champion_training_score"])
                    matched = got_id == exp_id and got_score == exp_score
                    slice7_parity[f"seed_{seed}"] = {
                        "expected_champion_id": exp_id,
                        "got_champion_id": got_id,
                        "expected_score": exp_score,
                        "got_score": got_score,
                        "matched": matched,
                    }
                    _require(
                        matched,
                        f"Slice 7 parity mismatch on homo_mean_only_control seed {seed}: "
                        f"got ({got_id}, {got_score!r}) != expected ({exp_id}, {exp_score!r})",
                    )

                if verify_replays:
                    cppn_runner._remaining(deadline)
                    replay_records.append(
                        verify_omni_champion_replay(first.battery, cfg, deadline=deadline)
                    )

                battery_entries.append((arm, seed, first.battery))
                per_trial.append(first.summary)
                seed_rows[arm] = first.summary
                del first

            paired.append(
                {
                    "seed": seed,
                    **{
                        f"static_6dir_min_{arm}": seed_rows[arm]["static_6dir_min"]
                        for arm in OMNI_CONDITIONS
                    },
                    **{
                        f"orbit_4quad_bal_{arm}": seed_rows[arm]["orbit_4quad_balanced"]
                        for arm in OMNI_CONDITIONS
                    },
                    **{
                        f"track_gain_{arm}": seed_rows[arm][
                            "tracking_gain_over_fixed_start"
                        ]
                        for arm in OMNI_CONDITIONS
                    },
                    **{
                        f"orbit_360_{arm}": seed_rows[arm]["orbit_360_mean"]
                        for arm in OMNI_CONDITIONS
                    },
                    **{
                        f"static_cls_{arm}": seed_rows[arm]["static_classification"]
                        for arm in OMNI_CONDITIONS
                    },
                    **{
                        f"orbit_cls_{arm}": seed_rows[arm]["orbit_classification"]
                        for arm in OMNI_CONDITIONS
                    },
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_omni_evolution_comparison(
            out / "omni_taxis_comparison.png", seeds, per_trial
        )

        cppn_runner._remaining(deadline)
        s_bat, s_lbl, s_meta = _select_best_static_6dir(battery_entries)
        _save_static_6dir_gif(
            out / "best_omni_6dir.gif",
            cell_ids=s_bat["cell_ids"],  # type: ignore[arg-type]
            cell_profiles=s_bat["cell_profiles"],  # type: ignore[arg-type]
            homogeneous_mode=bool(s_bat["homogeneous_mode"]),
            bonds=s_bat["bonds"],  # type: ignore[arg-type]
            train_arm=s_bat["static_train_3dir"],  # type: ignore[arg-type]
            heldout_arm=s_bat["static_heldout_3dir"],  # type: ignore[arg-type]
            label_prefix=s_lbl,
            keyframe_png_path=out / "best_omni_6dir_keyframe.png",
        )

        cppn_runner._remaining(deadline)
        o_bat, o_lbl, o_meta = _select_best_orbit_chaser(battery_entries)
        _save_orbit_4panel_gif(
            out / "best_orbit_chase.gif",
            cell_ids=o_bat["cell_ids"],  # type: ignore[arg-type]
            cell_profiles=o_bat["cell_profiles"],  # type: ignore[arg-type]
            homogeneous_mode=bool(o_bat["homogeneous_mode"]),
            bonds=o_bat["bonds"],  # type: ignore[arg-type]
            orbit_arm=o_bat["orbit_4quad_live"],  # type: ignore[arg-type]
            com_origin=o_bat["com_origin"],  # type: ignore[arg-type]
            beacon_distance=float(o_bat["beacon_distance"]),  # type: ignore[arg-type]
            label_prefix=o_lbl,
            keyframe_png_path=out / "best_orbit_chase_keyframe.png",
        )

        arm_aggregates: dict[str, dict[str, object]] = {}
        for arm in OMNI_CONDITIONS:
            c_rows = [r for r in per_trial if r["arm"] == arm]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["static_adult_iso_max_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["static_adult_iso_max_disp"] is not None
            ]
            arm_aggregates[arm] = {
                "mean_static_6dir_min": _mean_opt("static_6dir_min"),
                "mean_static_6dir_mean": _mean_opt("static_6dir_mean"),
                "mean_static_train_mean": _mean_opt("static_train_mean"),
                "mean_static_heldout_mean": _mean_opt("static_heldout_mean"),
                "mean_static_gradient_inverted": _mean_opt("static_gradient_inverted"),
                "mean_static_switch_approach": _mean_opt("static_switch_approach"),
                "mean_static_switch_extra": _mean_opt("static_switch_extra"),
                "mean_static_signaling_ablated": _mean_opt("static_signaling_ablated"),
                "mean_static_axial_only": _mean_opt("static_axial_only"),
                "mean_static_frozen_drive": _mean_opt("static_frozen_drive"),
                "mean_static_adult_homogenized": _mean_opt("static_adult_homogenized"),
                "mean_static_dev_default_interpreter": _mean_opt(
                    "static_dev_default_interpreter_mean"
                ),
                "mean_orbit_4quad_mean": _mean_opt("orbit_4quad_mean"),
                "mean_orbit_4quad_min": _mean_opt("orbit_4quad_min"),
                "mean_orbit_4quad_balanced": _mean_opt("orbit_4quad_balanced"),
                "mean_tracking_gain_over_fixed_start": _mean_opt(
                    "tracking_gain_over_fixed_start"
                ),
                "mean_tracking_gain_over_fixed_mid": _mean_opt(
                    "tracking_gain_over_fixed_mid"
                ),
                "mean_orbit_second_half_heading_alignment": _mean_opt(
                    "orbit_4quad_second_half_heading_alignment"
                ),
                "mean_orbit_4quad_gradient_inverted": _mean_opt(
                    "orbit_4quad_gradient_inverted"
                ),
                "mean_orbit_360_mean": _mean_opt("orbit_360_mean"),
                "mean_orbit_360_time_avg_closeness": _mean_opt(
                    "orbit_360_time_avg_closeness"
                ),
                "max_static_adult_iso_disp": float(np.max(iso_vals)) if iso_vals else None,
                "adult_iso_eligible_count": int(
                    sum(1 for r in c_rows if r["static_adult_iso_status"] == "eligible")
                ),
                "static_classification_counts": dict(
                    Counter(str(r["static_classification"]) for r in c_rows)
                ),
                "orbit_classification_counts": dict(
                    Counter(str(r["orbit_classification"]) for r in c_rows)
                ),
                "tissue_composition_counts": dict(
                    Counter(str(r["champion_tissue_composition"]) for r in c_rows)
                ),
                "mean_champion_cells": _mean_opt("champion_cells"),
                "mean_champion_hinges": _mean_opt("champion_hinges"),
                "mean_champion_stem_cells": _mean_opt("champion_stem_cells"),
                "mean_champion_muscle_cells": _mean_opt("champion_muscle_cells"),
                "mean_champion_skeleton_cells": _mean_opt("champion_skeleton_cells"),
                "total_ineligible_first": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
            }

        planned = template.population_size * (template.generations + 1)
        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": bool(manifest.get("approved_budget", False)),
            "trials": expected_trials,
            "replicates": list(replicates),
            "repeat_matches": True if has_repeat else None,
            "initial_populations_match": True,
            "slice7_parity_checked": bool(slice7_parity),
            "slice7_parity_all_matched": (
                all(v["matched"] for v in slice7_parity.values())
                if slice7_parity
                else None
            ),
            "slice7_parity": slice7_parity,
            "champion_replays_verified": len(replay_records),
            "champion_replay_matches": (
                all(r["matched"] for r in replay_records) if verify_replays else None
            ),
            "champion_replays": replay_records,
            "candidate_rollouts": expected_trials * planned,
            "restored_genotypes": restored_genotypes,
            "cpu_count": manifest.get("cpu_count"),
            "max_workers": manifest.get("max_workers"),
            "suite_elapsed_seconds": float(manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "best_static_6dir_gif": s_meta,
            "best_orbit_chase_gif": o_meta,
            "arm_aggregates": arm_aggregates,
            "per_trial": per_trial,
            "paired": paired,
        }
        cppn_runner._write_json(out / "summary.json", summary)
        status["status"] = "completed"
        status["elapsed_seconds"] = time.perf_counter() - started
        cppn_runner._write_json(out / "status.json", status)
        return summary
    except nt._SUITE_ERRORS as exc:
        status["status"] = "failed"
        status["elapsed_seconds"] = time.perf_counter() - started
        status["failure"] = {"exception": type(exc).__name__, "message": str(exc)}
        cppn_runner._write_json(out / "status.json", status)
        raise


def run_stage0_pilot(
    pilot_root: str | Path,
    *,
    max_workers: int = 6,
    suite_timeout_seconds: float = 14400.0,
    compare_timeout_seconds: float = 1800.0,
) -> dict[str, object]:
    """Run Stage-0 Pilot (Part A + seed 0 x 5 arms x 2 reps = 10 trials) and evaluate all gates."""
    root = Path(pilot_root)
    root.mkdir(parents=True, exist_ok=False)
    template = OmniTaxisArenaConfig(
        suite_timeout_seconds=suite_timeout_seconds,
        compare_timeout_seconds=compare_timeout_seconds,
    )

    print("[Pilot] Running Part A (static 3-dir + 4-quad orbit + 360 antipodal)...", flush=True)
    part_a = run_part_a_diagnostics(root / "part_a", config=template)
    print(
        f"[Pilot] Part A done: all_passed={part_a['all_passed']}, "
        f"static_mean={part_a['static_3dir']['mean_progress']:.4f}, "
        f"4Q_mean={part_a['orbit_4quad_live']['mean_score']:.4f}, "
        f"4Q_min={part_a['orbit_4quad_live']['min_score']:.4f}, "
        f"gain={part_a['tracking_gain_over_fixed_start']:.4f}, "
        f"360_mean={part_a['orbit_360_antipodal']['mean_score']:.4f}",
        flush=True,
    )
    if not part_a["all_passed"]:
        report = {
            "passed": False,
            "halted_at": "part_a",
            "gates": {"part_a_all_passed": False},
            "part_a_all_passed": False,
        }
        cppn_runner._write_json(root / "pilot_gate.json", report)
        return report

    print(
        f"[Pilot] Running seed 0 x 5 arms x 2 reps = 10 trials (replicate-outer, workers={max_workers})...",
        flush=True,
    )
    execute_omni_suite(
        root / "runs",
        seeds=(0,),
        arms=OMNI_CONDITIONS,
        replicates=PILOT_REPLICATES,
        template=template,
        suite_timeout_seconds=suite_timeout_seconds,
        max_workers=max_workers,
    )
    summary = compare_omni_suite(
        root / "runs",
        root / "analysis",
        compare_timeout_seconds=compare_timeout_seconds,
        verify_replays=True,
    )

    all_trial_timings: list[dict[str, object]] = []
    for rep in PILOT_REPLICATES:
        for arm in OMNI_CONDITIONS:
            st = _read_json(root / "runs" / rep / arm / "seed_0" / "status.json")
            all_trial_timings.append(
                {
                    "replicate": rep,
                    "arm": arm,
                    "elapsed_seconds": float(st["elapsed_seconds"]),
                    "ablation_elapsed_seconds": float(st["ablation_elapsed_seconds"]),
                }
            )
    max_pilot_trial_seconds = max(
        float(t["elapsed_seconds"]) for t in all_trial_timings  # type: ignore[arg-type]
    )
    projected_production_seconds = (
        math.ceil(len(PRODUCTION_TRIALS) / max_workers) * max_pilot_trial_seconds
    )
    pilot_compare_elapsed = float(summary["compare_elapsed_seconds"])  # type: ignore[arg-type]

    per_trial_first = {
        str(r["arm"]): r for r in summary["per_trial"]  # type: ignore[union-attr]
    }
    all_iso_ok = all(
        per_trial_first[a]["static_adult_iso_status"] == "eligible"
        and per_trial_first[a]["static_adult_iso_max_disp"] is not None
        and float(per_trial_first[a]["static_adult_iso_max_disp"]) <= 1e-12
        for a in OMNI_CONDITIONS
    )
    s7_s0 = summary["slice7_parity"].get("seed_0", {})  # type: ignore[union-attr]
    s7_parity_ok = bool(s7_s0.get("matched", False))

    gates = {
        "part_a_all_passed": bool(part_a["all_passed"]),
        "all_10_trials_completed_and_parity": bool(
            summary["trials"] == 10
            and summary["repeat_matches"] is True
            and summary["initial_populations_match"] is True
            and summary["champion_replay_matches"] is True
        ),
        "slice7_parity_seed0_exact": s7_parity_ok,
        "all_champion_adult_iso_le_1e_12": bool(all_iso_ok),
        "trial_timeout_margin_3x": bool(
            max_pilot_trial_seconds * 3.0 <= template.trial_timeout_seconds
        ),
        "projected_production_wallclock_le_120m": bool(
            projected_production_seconds <= 120.0 * 60.0
        ),
        "compare_timeout_margin_6x": bool(
            pilot_compare_elapsed * 6.0 <= template.compare_timeout_seconds
        ),
    }
    pilot_report: dict[str, object] = {
        "passed": all(gates.values()),
        "gates": gates,
        "cpu_count": os.cpu_count(),
        "workers": int(max_workers),
        "production_trial_count": len(PRODUCTION_TRIALS),
        "max_pilot_trial_seconds": max_pilot_trial_seconds,
        "trial_timeout_seconds": template.trial_timeout_seconds,
        "projected_production_seconds": projected_production_seconds,
        "projected_production_minutes": projected_production_seconds / 60.0,
        "pilot_compare_elapsed_seconds": pilot_compare_elapsed,
        "compare_timeout_seconds": template.compare_timeout_seconds,
        "slice7_parity_seed0": s7_s0,
        "trial_timings": all_trial_timings,
        "first_replicate_stats": {
            arm: {
                "champion_id": per_trial_first[arm]["champion_id"],
                "champion_training_score": per_trial_first[arm]["champion_training_score"],
                "static_classification": per_trial_first[arm]["static_classification"],
                "orbit_classification": per_trial_first[arm]["orbit_classification"],
                "tissue_composition": per_trial_first[arm]["champion_tissue_composition"],
                "static_6dir_min": per_trial_first[arm]["static_6dir_min"],
                "static_6dir_mean": per_trial_first[arm]["static_6dir_mean"],
                "orbit_4quad_balanced": per_trial_first[arm]["orbit_4quad_balanced"],
                "orbit_4quad_min": per_trial_first[arm]["orbit_4quad_min"],
                "tracking_gain_over_fixed_start": per_trial_first[arm][
                    "tracking_gain_over_fixed_start"
                ],
                "orbit_360_mean": per_trial_first[arm]["orbit_360_mean"],
                "static_adult_iso_status": per_trial_first[arm]["static_adult_iso_status"],
                "static_adult_iso_max_disp": per_trial_first[arm][
                    "static_adult_iso_max_disp"
                ],
                "total_ineligible": int(per_trial_first[arm]["total_ineligible"]),
            }
            for arm in OMNI_CONDITIONS
        },
        "part_a_all_passed": bool(part_a["all_passed"]),
    }
    cppn_runner._write_json(root / "pilot_gate.json", pilot_report)
    return pilot_report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--part-a-only",
        action="store_true",
        help="Run ONLY Part A (static 3-dir + 4-quad orbit + 360 antipodal + PNG + GIF).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run Stage-0 Pilot (Part A + seed 0 x 5 arms x 2 reps = 10 trials) and check all gates.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute Part A + 15-trial Slice 8 production suite + independent champion replays.",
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
        default=1800.0,
        help="Cooperative comparison/replay/plotting deadline in seconds (default: 1800.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of trial worker processes (default: 1).",
    )
    args = parser.parse_args(argv)

    if args.part_a_only:
        part_a = run_part_a_diagnostics(args.run_root)
        print(
            json.dumps(
                {
                    "all_passed": part_a["all_passed"],
                    "static_3dir_mean": part_a["static_3dir"]["mean_progress"],
                    "static_3dir_min": part_a["static_3dir"]["min_progress"],
                    "static_3dir_passed": part_a["static_3dir"]["passed"],
                    "orbit_4quad_mean": part_a["orbit_4quad_live"]["mean_score"],
                    "orbit_4quad_min": part_a["orbit_4quad_live"]["min_score"],
                    "orbit_4quad_passed": part_a["orbit_4quad_live"]["passed"],
                    "tracking_gain_over_fixed_start": part_a[
                        "tracking_gain_over_fixed_start"
                    ],
                    "tracking_gain_over_fixed_mid": part_a[
                        "tracking_gain_over_fixed_mid"
                    ],
                    "orbit_4quad_inv_mean": part_a["orbit_4quad_gradient_inverted"][
                        "mean_score"
                    ],
                    "orbit_4quad_inv_passed": part_a["orbit_4quad_gradient_inverted"][
                        "passed"
                    ],
                    "orbit_4quad_field_abl_mean": part_a["orbit_4quad_field_ablated"][
                        "mean_score"
                    ],
                    "orbit_4quad_field_abl_identical": part_a[
                        "orbit_4quad_field_ablated"
                    ]["trajectories_bit_identical"],
                    "orbit_4quad_field_abl_passed": part_a["orbit_4quad_field_ablated"][
                        "passed"
                    ],
                    "orbit_4quad_iso_max_disp": part_a["orbit_4quad_adult_iso"][
                        "max_com_displacement"
                    ],
                    "orbit_4quad_iso_passed": part_a["orbit_4quad_adult_iso"]["passed"],
                    "orbit_360_mean": part_a["orbit_360_antipodal"]["mean_score"],
                    "orbit_360_min": part_a["orbit_360_antipodal"]["min_score"],
                    "orbit_360_time_avg_closeness": part_a["orbit_360_antipodal"][
                        "mean_time_avg_closeness"
                    ],
                    "orbit_360_passed": part_a["orbit_360_antipodal"]["passed"],
                    "orbit_360_inv_mean": part_a["orbit_360_gradient_inverted"][
                        "mean_score"
                    ],
                    "orbit_360_inv_passed": part_a["orbit_360_gradient_inverted"][
                        "passed"
                    ],
                    "orbit_360_field_abl_mean": part_a["orbit_360_field_ablated"][
                        "mean_score"
                    ],
                    "orbit_360_field_abl_passed": part_a["orbit_360_field_ablated"][
                        "passed"
                    ],
                },
                indent=2,
            ),
            flush=True,
        )
        if not part_a["all_passed"]:
            sys.exit(1)
        return

    if args.pilot:
        report = run_stage0_pilot(
            args.run_root,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            sys.exit(1)
        return

    if args.execute:
        root = Path(args.run_root)
        root.mkdir(parents=True, exist_ok=False)
        part_a = run_part_a_diagnostics(root / "part_a")
        print(
            f"[Production] Part A done: all_passed={part_a['all_passed']}",
            flush=True,
        )
        if not part_a["all_passed"]:
            raise RuntimeError("Part A verification failed; aborting production suite")
        template = OmniTaxisArenaConfig(
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
        execute_omni_suite(
            root / "runs",
            seeds=PRODUCTION_SEEDS,
            arms=OMNI_CONDITIONS,
            replicates=PRODUCTION_REPLICATES,
            template=template,
            suite_timeout_seconds=args.suite_timeout,
            max_workers=args.workers,
        )
        out_dir = root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_omni_suite(
            root / "runs",
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    else:
        out_dir = args.run_root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_omni_suite(
            args.run_root / "runs"
            if (args.run_root / "runs" / "suite.json").exists()
            else args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 8 omnidirectional suite completed: {summary['trials']} trials verified, "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"slice7_parity={summary['slice7_parity_all_matched']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
