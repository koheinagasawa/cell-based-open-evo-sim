"""Strategy D Isolated-Arena Track Slice 9: Long-horizon 360-interval stage-warp vs slow-orbit pursuit."""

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

from experiments.body_observation import neat_omnidirectional_taxis as nom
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
from simulation.bending_organism import BENDING_HOMOGENEOUS_PRESET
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
from simulation.physics.inertial import InertialPhysicsConfig, PhysicsFailure

ChaseCondition = Literal[
    "stage_warp_3leg",
    "slow_orbit_chase",
    "static_long_control",
]
CHASE_CONDITIONS: tuple[ChaseCondition, ...] = (
    "stage_warp_3leg",
    "slow_orbit_chase",
    "static_long_control",
)
PILOT_SEEDS: tuple[int, ...] = (0,)
PRODUCTION_REMAINING_SEEDS: tuple[int, ...] = (1, 2)
ALL_SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first",)

STATIC_8DIR_ANGLES_DEG: tuple[float, ...] = (
    0.0,
    60.0,
    90.0,
    120.0,
    180.0,
    240.0,
    270.0,
    300.0,
)
STATIC_HEX_6DIR_ANGLES_DEG: tuple[float, ...] = (
    0.0,
    60.0,
    120.0,
    180.0,
    240.0,
    300.0,
)
STATIC_TRAIN_3DIR_ANGLES_DEG: tuple[float, ...] = (0.0, 120.0, 240.0)
STATIC_HELDOUT_3DIR_ANGLES_DEG: tuple[float, ...] = (60.0, 180.0, 300.0)

_DEFAULT_WARP_SEGMENT_LEN = 120
_DEFAULT_STATIC_SEGMENT_LEN = 240
_DEFAULT_BEACON_DISTANCE = 4.5
_DEFAULT_FIELD_SIGMA = 5.0
_CONTENTION_FACTOR = 1.5
_CONTROL_INTERVAL_PHYSICS_SUBSTEPS = 10

_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_BOND_COLOR = "#222222"
_BEACON_COLOR = "#e63946"
_PATH_COLOR = "#9b5de5"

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
    "mean_profile0_active_loci",
)


# ---------------------------------------------------------------------------
# Single Source of Truth: Schedule Definitions & Config
# ---------------------------------------------------------------------------


def stage_warp_angle_deg(
    leg_angles: tuple[float, float, float],
    step_idx: int,
    total_steps: int = 360,
) -> float:
    """Piecewise-constant 3-leg stage-warp angle; switches simultaneously at 1/3 and 2/3."""
    if total_steps <= 0 or total_steps % 3 != 0:
        raise ValueError(f"total_steps must be a positive multiple of 3, got {total_steps}")
    if step_idx < 0 or step_idx >= total_steps:
        raise ValueError(f"step_idx {step_idx} out of range [0, {total_steps - 1}]")
    seg_len = total_steps // 3
    return float(leg_angles[step_idx // seg_len])


def slow_orbit_angle_deg(
    start_deg: float,
    sweep_deg: float,
    step_idx: int,
    total_steps: int = 360,
) -> float:
    """0-based step_idx slow-orbit angle: start_deg + sweep_deg * ((step_idx + 1) / total_steps)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if step_idx < 0 or step_idx >= total_steps:
        raise ValueError(f"step_idx {step_idx} out of range [0, {total_steps - 1}]")
    return float(start_deg) + float(sweep_deg) * (
        float(step_idx + 1) / float(total_steps)
    )


def static_angle_deg(angle_deg: float, step_idx: int, total_steps: int = 240) -> float:
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if step_idx < 0 or step_idx >= total_steps:
        raise ValueError(f"step_idx {step_idx} out of range [0, {total_steps - 1}]")
    return float(angle_deg)


@dataclass(frozen=True)
class EpisodeScheduleSpec:
    episode_id: str
    steps: int
    segment_len: int
    angle_fn: Callable[..., float]
    kind: Literal["stage_warp", "slow_orbit", "static"]
    leg_angles_deg: tuple[float, ...] = ()
    orbit_start_deg: float | None = None
    orbit_sweep_deg: float | None = None
    static_angle_deg: float | None = None
    display_label: str = ""

    @property
    def num_segments(self) -> int:
        return self.steps // self.segment_len


def _make_warp_spec(
    episode_id: str, legs: tuple[float, float, float], label: str
) -> EpisodeScheduleSpec:
    return EpisodeScheduleSpec(
        episode_id=episode_id,
        steps=3 * _DEFAULT_WARP_SEGMENT_LEN,
        segment_len=_DEFAULT_WARP_SEGMENT_LEN,
        angle_fn=lambda i, total=3 * _DEFAULT_WARP_SEGMENT_LEN, ls=legs: stage_warp_angle_deg(
            ls, i, total
        ),
        kind="stage_warp",
        leg_angles_deg=legs,
        display_label=label,
    )


def _make_orbit_spec(
    episode_id: str, start_deg: float, sweep_deg: float, label: str
) -> EpisodeScheduleSpec:
    return EpisodeScheduleSpec(
        episode_id=episode_id,
        steps=3 * _DEFAULT_WARP_SEGMENT_LEN,
        segment_len=_DEFAULT_WARP_SEGMENT_LEN,
        angle_fn=lambda i, total=3 * _DEFAULT_WARP_SEGMENT_LEN, sd=start_deg, sw=sweep_deg: slow_orbit_angle_deg(
            sd, sw, i, total
        ),
        kind="slow_orbit",
        orbit_start_deg=float(start_deg),
        orbit_sweep_deg=float(sweep_deg),
        display_label=label,
    )


def _make_static_spec(episode_id: str, angle_deg: float) -> EpisodeScheduleSpec:
    return EpisodeScheduleSpec(
        episode_id=episode_id,
        steps=_DEFAULT_STATIC_SEGMENT_LEN,
        segment_len=_DEFAULT_STATIC_SEGMENT_LEN,
        angle_fn=lambda i, total=_DEFAULT_STATIC_SEGMENT_LEN, a=angle_deg: static_angle_deg(
            a, i, total
        ),
        kind="static",
        static_angle_deg=float(angle_deg),
        display_label=f"Static {int(round(angle_deg))} deg",
    )


SCHEDULE_SPECS: dict[ChaseCondition, tuple[EpisodeScheduleSpec, ...]] = {
    "stage_warp_3leg": (
        _make_warp_spec("ep0_ccw", (0.0, 120.0, 240.0), "ep0 CCW: 0->120->240 deg"),
        _make_warp_spec("ep1_ccw", (180.0, 300.0, 60.0), "ep1 CCW: 180->300->60 deg"),
    ),
    "slow_orbit_chase": (
        _make_orbit_spec("ep0_ccw", -45.0, 90.0, "ep0 CCW: -45->+45 deg"),
        _make_orbit_spec("ep1_ccw", 135.0, 90.0, "ep1 CCW: 135->225 deg"),
    ),
    "static_long_control": (
        _make_static_spec("0", 0.0),
        _make_static_spec("120", 120.0),
        _make_static_spec("240", 240.0),
    ),
}

STAGE_WARP_CW_SPECS: tuple[EpisodeScheduleSpec, ...] = (
    _make_warp_spec("ep0_cw", (0.0, 240.0, 120.0), "ep0 CW: 0->240->120 deg"),
    _make_warp_spec("ep1_cw", (180.0, 60.0, 300.0), "ep1 CW: 180->60->300 deg"),
)

SLOW_ORBIT_CW_SPECS: tuple[EpisodeScheduleSpec, ...] = (
    _make_orbit_spec("ep0_cw", 45.0, -90.0, "ep0 CW: +45->-45 deg"),
    _make_orbit_spec("ep1_cw", 225.0, -90.0, "ep1 CW: 225->135 deg"),
)


def _derived_segment_len(
    spec: EpisodeScheduleSpec, override_segment_steps: int | None
) -> int:
    if override_segment_steps is None:
        return spec.segment_len
    if spec.kind == "static":
        return 2 * int(override_segment_steps)
    return int(override_segment_steps)


def _derived_episode_steps_for_arm(
    arm: ChaseCondition, override_segment_steps: int | None
) -> int:
    first = SCHEDULE_SPECS[arm][0]
    return first.num_segments * _derived_segment_len(first, override_segment_steps)


@dataclass(frozen=True)
class LongChaseArenaConfig(nt.TaxisArenaConfig):
    chase_arm: ChaseCondition = "stage_warp_3leg"
    episode_steps: int = 3 * _DEFAULT_WARP_SEGMENT_LEN
    beacon_distance: float = _DEFAULT_BEACON_DISTANCE
    field_sigma: float = _DEFAULT_FIELD_SIGMA
    rollout_timeout_seconds: float = 90.0
    trial_timeout_seconds: float = 5400.0
    suite_timeout_seconds: float = 7200.0
    compare_timeout_seconds: float = 900.0
    override_segment_steps: int | None = None

    def __post_init__(self) -> None:
        if self.condition != "field_plus_signaling":
            raise ValueError(
                "LongChaseArenaConfig requires condition == 'field_plus_signaling'; "
                "select the experimental condition via `chase_arm`"
            )
        if not isinstance(self.chase_arm, str) or self.chase_arm not in SCHEDULE_SPECS:
            raise ValueError(f"chase_arm must be one of {CHASE_CONDITIONS}")
        if self.override_segment_steps is not None:
            if (
                not isinstance(self.override_segment_steps, Integral)
                or isinstance(self.override_segment_steps, bool)
                or int(self.override_segment_steps) < 2
            ):
                raise ValueError("override_segment_steps must be None or an integer >= 2")
            object.__setattr__(
                self, "override_segment_steps", int(self.override_segment_steps)
            )

        derived_by_arm = {
            arm: _derived_episode_steps_for_arm(arm, self.override_segment_steps)
            for arm in CHASE_CONDITIONS
        }
        allowed_incoming = set(derived_by_arm.values()) | {3 * _DEFAULT_WARP_SEGMENT_LEN}
        if self.episode_steps not in allowed_incoming:
            raise ValueError(
                "episode_steps is derived strictly from SCHEDULE_SPECS; "
                "pass override_segment_steps only for tiny unit/smoke tests"
            )
        object.__setattr__(self, "episode_steps", derived_by_arm[self.chase_arm])

        super().__post_init__()

        for t_name in ("suite_timeout_seconds", "compare_timeout_seconds"):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)

    def schedule_spec(
        self, arm: ChaseCondition | None = None
    ) -> tuple[EpisodeScheduleSpec, ...]:
        return SCHEDULE_SPECS[self.chase_arm if arm is None else arm]

    def effective_segment_len(self, arm: ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        return _derived_segment_len(SCHEDULE_SPECS[target][0], self.override_segment_steps)

    def effective_episode_steps(self, arm: ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        return _derived_episode_steps_for_arm(target, self.override_segment_steps)

    def total_control_intervals(self, arm: ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        specs = SCHEDULE_SPECS[target]
        return self.settle_until_interval + sum(
            ep.num_segments * _derived_segment_len(ep, self.override_segment_steps)
            for ep in specs
        )

    @property
    def approved_budget(self) -> bool:
        return _matches_approved_evolution_budget(self)


def _matches_approved_evolution_budget(cfg: LongChaseArenaConfig) -> bool:
    if cfg.override_segment_steps is not None:
        return False
    ref = replace(
        LongChaseArenaConfig(),
        seed=cfg.seed,
        chase_arm=cfg.chase_arm,
        trial_timeout_seconds=cfg.trial_timeout_seconds,
        suite_timeout_seconds=cfg.suite_timeout_seconds,
        compare_timeout_seconds=cfg.compare_timeout_seconds,
    )
    return cfg == ref


def _template_parity_key(cfg: LongChaseArenaConfig) -> LongChaseArenaConfig:
    return replace(
        cfg,
        seed=0,
        chase_arm="stage_warp_3leg",
        trial_timeout_seconds=5400.0,
        suite_timeout_seconds=7200.0,
        compare_timeout_seconds=900.0,
    )


def _long_chase_config_from_dict(data: Mapping[str, object]) -> LongChaseArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return LongChaseArenaConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


# ---------------------------------------------------------------------------
# Pure Segment Scoring & Schedule Episode Execution (Direct nom Reuse)
# ---------------------------------------------------------------------------


def score_segments_from_com_trace(
    com_trace: Sequence[Sequence[float]] | np.ndarray,
    com55: Sequence[float] | np.ndarray,
    score_at: Callable[[int], np.ndarray],
    segment_len: int,
    *,
    beacon_distance: float | None = None,
    interval_seconds: float = 0.1,
) -> list[dict[str, object]]:
    """Pure segment scorer matching nom._run_omni_episode cum_dir_progress plus reach metrics."""
    if not isinstance(segment_len, Integral) or isinstance(segment_len, bool) or segment_len <= 0:
        raise ValueError(f"segment_len must be a positive integer, got {segment_len!r}")
    pts = np.asarray(com_trace, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f"com_trace must have shape (T+1, 2) with T >= 1, got {pts.shape}")
    total_steps = pts.shape[0] - 1
    if total_steps % int(segment_len) != 0:
        raise ValueError(
            f"truncated or misaligned com_trace: T={total_steps} not divisible by segment_len={segment_len}"
        )
    origin = np.asarray(com55, dtype=np.float64)
    if origin.shape != (2,):
        raise ValueError(f"com55 must have shape (2,), got {origin.shape}")
    if not np.allclose(pts[0], origin, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"com_trace[0] ({pts[0].tolist()}) does not match com55 ({origin.tolist()})"
        )

    seg_len_int = int(segment_len)
    n_segs = total_steps // seg_len_int
    seg_duration_s = float(seg_len_int) * float(interval_seconds)
    segments: list[dict[str, object]] = []

    for s_idx in range(n_segs):
        i0 = s_idx * seg_len_int
        i1 = (s_idx + 1) * seg_len_int
        p_start = np.asarray(score_at(i0), dtype=np.float64)
        p_end = np.asarray(score_at(i1 - 1), dtype=np.float64)
        start_dist = float(np.linalg.norm(pts[i0] - p_start))
        final_dist = float(np.linalg.norm(pts[i1] - p_end))
        min_dist = float("inf")
        seg_score = 0.0
        overshoot = False

        for i in range(i0, i1):
            p_i = np.asarray(score_at(i), dtype=np.float64)
            d_origin = p_i - origin
            d_norm = float(np.linalg.norm(d_origin))
            if d_norm > 0.0:
                u_i = d_origin / d_norm
                seg_score += float(np.dot(pts[i + 1] - pts[i], u_i))
                radius_i = d_norm if beacon_distance is None else float(beacon_distance)
                if float(np.dot(pts[i + 1] - origin, u_i)) > radius_i:
                    overshoot = True
            dist_i = float(np.linalg.norm(pts[i + 1] - p_i))
            if dist_i < min_dist:
                min_dist = dist_i

        dist_red = (start_dist - min_dist) / max(start_dist, 1e-12)
        segments.append(
            {
                "segment_index": int(s_idx),
                "start_step": int(i0),
                "end_step": int(i1),
                "score": float(seg_score),
                "start_dist": float(start_dist),
                "min_dist": float(min_dist),
                "final_dist": float(final_dist),
                "dist_reduction_frac": float(dist_red),
                "overshoot_occurred": bool(overshoot),
                "effective_dir_speed": float(seg_score / max(seg_duration_s, 1e-12)),
            }
        )
    return segments


def _sense_fn_for_spec(
    spec: EpisodeScheduleSpec,
    com_origin: np.ndarray,
    beacon_distance: float,
    eff_steps: int,
    sense_mode: Literal["live", "no_warp", "fixed_start", "fixed_mid"],
) -> tuple[Callable[[int], np.ndarray], Callable[[int], np.ndarray]]:
    score_fn: Callable[[int], np.ndarray] = (
        lambda i, ep=spec, st=eff_steps, orig=com_origin, r=beacon_distance: nt._beacon_position(
            orig, ep.angle_fn(i, st), r
        )
    )
    if sense_mode == "live":
        return score_fn, score_fn
    if sense_mode == "no_warp":
        if not spec.leg_angles_deg:
            raise ValueError(f"sense_mode='no_warp' requires stage_warp spec, got {spec.kind}")
        p0 = nt._beacon_position(com_origin, spec.leg_angles_deg[0], beacon_distance)
        return (lambda _i, p=p0: p), score_fn
    if sense_mode == "fixed_start":
        if spec.orbit_start_deg is None:
            raise ValueError(f"sense_mode='fixed_start' requires slow_orbit spec, got {spec.kind}")
        p0 = nt._beacon_position(com_origin, spec.orbit_start_deg, beacon_distance)
        return (lambda _i, p=p0: p), score_fn
    if sense_mode == "fixed_mid":
        if spec.orbit_start_deg is None or spec.orbit_sweep_deg is None:
            raise ValueError(f"sense_mode='fixed_mid' requires slow_orbit spec, got {spec.kind}")
        mid_ang = spec.orbit_start_deg + 0.5 * spec.orbit_sweep_deg
        p0 = nt._beacon_position(com_origin, mid_ang, beacon_distance)
        return (lambda _i, p=p0: p), score_fn
    raise ValueError(f"unsupported sense_mode: {sense_mode!r}")


def _run_schedule_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[EpisodeScheduleSpec],
    config: LongChaseArenaConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    sense_mode: Literal["live", "no_warp", "fixed_start", "fixed_mid"] = "live",
    drive_off: bool = False,
    axial_only: bool = False,
    zero_field_inputs: bool = False,
    invert_field_gradient: bool = False,
    zero_bond_signals: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
    record_frames: bool = False,
    frame_stride: int = 3,
    record_waveforms_first: bool = False,
    keep_com_trace: bool = False,
) -> dict[str, object]:
    """Run all episodes of a schedule arm via nom._run_omni_episode + score_segments_from_com_trace."""
    interval_s = float(_CONTROL_INTERVAL_PHYSICS_SUBSTEPS) * float(physics_config.dt)
    episodes: dict[str, dict[str, object]] = {}
    failed_episodes: list[str] = []
    failed_reasons: list[str] = []
    all_segments: list[dict[str, object]] = []
    all_seg_scores: list[float] = []
    ep_dist_reds: list[float] = []
    com_traces: list[object] = []

    for idx, ep_spec in enumerate(specs):
        eff_seg_len = _derived_segment_len(ep_spec, config.override_segment_steps)
        eff_steps = ep_spec.num_segments * eff_seg_len
        sense_fn, score_fn = _sense_fn_for_spec(
            ep_spec, com_origin, config.beacon_distance, eff_steps, sense_mode
        )
        ep = nom._run_omni_episode(
            cppn,
            adult_snap,
            episode_id=ep_spec.episode_id,
            steps=eff_steps,
            sense_at=sense_fn,
            score_at=score_fn,
            metric_kind="cum_dir_progress",
            config=config,  # type: ignore[arg-type]
            homogeneous_mode=True,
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
            record_com_trace=True,
            record_waveforms=(record_waveforms_first and idx == 0),
        )
        ep["kind"] = ep_spec.kind
        ep["display_label"] = ep_spec.display_label
        ep["eff_steps"] = int(eff_steps)
        ep["eff_segment_len"] = int(eff_seg_len)
        if ep_spec.leg_angles_deg:
            ep["leg_angles_deg"] = list(ep_spec.leg_angles_deg)
        if ep_spec.orbit_start_deg is not None:
            ep["orbit_start_deg"] = float(ep_spec.orbit_start_deg)
            ep["orbit_sweep_deg"] = float(ep_spec.orbit_sweep_deg or 0.0)
        if ep_spec.static_angle_deg is not None:
            ep["angle_deg"] = float(ep_spec.static_angle_deg)

        if ep["status"] != "eligible":
            # Never score truncated traces from ineligible episodes.
            ep["segments"] = None
            ep["episode_dist_reduction_frac"] = None
            ep["overshoot_occurred"] = None
            if not keep_com_trace:
                ep.pop("com_trace", None)
            episodes[ep_spec.episode_id] = ep
            failed_episodes.append(ep_spec.episode_id)
            failed_reasons.append(str(ep["reason"]))
            continue

        trace = ep["com_trace"]
        com_traces.append(trace)
        segs = score_segments_from_com_trace(
            trace,  # type: ignore[arg-type]
            com_origin,
            score_fn,
            eff_seg_len,
            beacon_distance=config.beacon_distance,
            interval_seconds=interval_s,
        )
        ep_start_d = float(
            np.linalg.norm(np.asarray(trace[0], dtype=np.float64) - score_fn(0))  # type: ignore[index]
        )
        ep_min_d = min(float(s["min_dist"]) for s in segs)
        ep_red = (ep_start_d - ep_min_d) / max(ep_start_d, 1e-12)
        ep_over = any(bool(s["overshoot_occurred"]) for s in segs)
        disp = float(ep["com_displacement"])  # type: ignore[arg-type]
        ep["segments"] = segs
        ep["segment_scores"] = [float(s["score"]) for s in segs]
        ep["episode_start_dist"] = float(ep_start_d)
        ep["episode_min_dist"] = float(ep_min_d)
        ep["episode_final_dist"] = float(segs[-1]["final_dist"])
        ep["episode_dist_reduction_frac"] = float(ep_red)
        ep["overshoot_occurred"] = bool(ep_over)
        ep["alignment"] = float(ep["score"]) / max(disp, 1e-12)  # type: ignore[arg-type]
        if not keep_com_trace:
            ep.pop("com_trace", None)

        all_segments.extend(segs)
        all_seg_scores.extend(float(s["score"]) for s in segs)
        ep_dist_reds.append(ep_red)
        episodes[ep_spec.episode_id] = ep

    if failed_episodes:
        return {
            "status": "ineligible",
            "reason": failed_reasons[0],
            "sense_mode": sense_mode,
            "failed_episodes": failed_episodes,
            "failed_reasons": failed_reasons,
            "mean_segment_score": None,
            "min_segment_score": None,
            "balanced_segment_score": None,
            "all_segment_scores": [],
            "mean_segment_dist_reduction_frac": None,
            "mean_episode_dist_reduction_frac": None,
            "overshoot_occurred": None,
            "mean_effective_dir_speed": None,
            "max_com_displacement": None,
            "mean_com_displacement": None,
            "trajectories_bit_identical": None,
            "episodes": episodes,
        }

    mean_seg = nom.aggregate_scores(all_seg_scores, "mean_only")
    min_seg = float(min(all_seg_scores))
    bal_seg = nom.aggregate_scores(all_seg_scores, "balanced_mean_min")
    disps = [float(episodes[s.episode_id]["com_displacement"]) for s in specs]  # type: ignore[arg-type]
    mean_seg_red = float(
        np.mean([float(s["dist_reduction_frac"]) for s in all_segments])
    )
    mean_ep_red = float(np.mean(ep_dist_reds))
    mean_speed = float(np.mean([float(s["effective_dir_speed"]) for s in all_segments]))
    over_any = any(bool(s["overshoot_occurred"]) for s in all_segments)
    bit_ident = (
        all(tr == com_traces[0] for tr in com_traces[1:]) if len(com_traces) >= 2 else True
    )
    return {
        "status": "eligible",
        "reason": None,
        "sense_mode": sense_mode,
        "failed_episodes": [],
        "failed_reasons": [],
        "mean_segment_score": float(mean_seg),
        "min_segment_score": float(min_seg),
        "balanced_segment_score": float(bal_seg),
        "all_segment_scores": all_seg_scores,
        "mean_segment_dist_reduction_frac": mean_seg_red,
        "mean_episode_dist_reduction_frac": mean_ep_red,
        "overshoot_occurred": bool(over_any),
        "mean_effective_dir_speed": mean_speed,
        "max_com_displacement": float(max(disps)),
        "mean_com_displacement": float(np.mean(disps)),
        "trajectories_bit_identical": bool(bit_ident),
        "episodes": episodes,
    }


def _run_static_8dir_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    config: LongChaseArenaConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
) -> dict[str, object]:
    """Run all 8 static angles (6 hex + 90/270 deg) for strict 2D alignment & 6-dir checks."""
    specs = tuple(
        _make_static_spec(f"{int(round(ang))}", ang) for ang in STATIC_8DIR_ANGLES_DEG
    )
    arm = _run_schedule_arm(
        cppn,
        adult_snap,
        com_origin,
        specs,
        config,
        slot_genome=slot_genome,
        physics_config=physics_config,
        mono_deadline=mono_deadline,
    )
    if arm["status"] != "eligible":
        arm.update(
            {
                "max_score": None,
                "hex_6dir_min": None,
                "hex_6dir_mean": None,
                "train_3dir_mean": None,
                "train_3dir_min": None,
                "heldout_3dir_mean": None,
                "heldout_3dir_min": None,
                "train_3dir_mean_dist_reduction_frac": None,
                "align_0deg": None,
                "align_90deg": None,
                "align_180deg": None,
                "align_270deg": None,
                "min_hex_align": None,
            }
        )
        return arm

    eps = arm["episodes"]
    assert isinstance(eps, Mapping)
    all_8 = [float(eps[f"{int(round(a))}"]["score"]) for a in STATIC_8DIR_ANGLES_DEG]  # type: ignore[index]
    hex_6 = [float(eps[f"{int(round(a))}"]["score"]) for a in STATIC_HEX_6DIR_ANGLES_DEG]  # type: ignore[index]
    hex_6_aligns = [
        float(eps[f"{int(round(a))}"]["alignment"])  # type: ignore[index]
        for a in STATIC_HEX_6DIR_ANGLES_DEG
    ]
    tr_3 = [float(eps[f"{int(round(a))}"]["score"]) for a in STATIC_TRAIN_3DIR_ANGLES_DEG]  # type: ignore[index]
    ho_3 = [float(eps[f"{int(round(a))}"]["score"]) for a in STATIC_HELDOUT_3DIR_ANGLES_DEG]  # type: ignore[index]
    tr_reds = [
        float(eps[f"{int(round(a))}"]["episode_dist_reduction_frac"])  # type: ignore[index]
        for a in STATIC_TRAIN_3DIR_ANGLES_DEG
    ]
    arm.update(
        {
            "max_score": float(max(all_8)),
            "hex_6dir_min": float(min(hex_6)),
            "hex_6dir_mean": float(np.mean(hex_6)),
            "train_3dir_mean": float(np.mean(tr_3)),
            "train_3dir_min": float(min(tr_3)),
            "heldout_3dir_mean": float(np.mean(ho_3)),
            "heldout_3dir_min": float(min(ho_3)),
            "train_3dir_mean_dist_reduction_frac": float(np.mean(tr_reds)),
            "align_0deg": float(eps["0"]["alignment"]),  # type: ignore[index]
            "align_90deg": float(eps["90"]["alignment"]),  # type: ignore[index]
            "align_180deg": float(eps["180"]["alignment"]),  # type: ignore[index]
            "align_270deg": float(eps["270"]["alignment"]),  # type: ignore[index]
            "min_hex_align": float(min(hex_6_aligns)),
        }
    )
    return arm


def evaluate_long_chase_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: LongChaseArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
) -> dict[str, object]:
    """Evaluate one Slice 9 candidate with 0.5*mean(segments) + 0.5*min(segments)."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    if not isinstance(config, LongChaseArenaConfig):
        raise ValueError("config must be a LongChaseArenaConfig")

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
        homogeneous_mode=True,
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
    p0_loci = int(nt._profile0_active_differing_loci(slot_genome))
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
            morph_inelig = nt._morphology_metrics(dev_world)
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "training_score": None,
                "mean_segment_score": None,
                "min_segment_score": None,
                "segment_scores": [],
                "episode_scores": {},
                "mean_episode_displacement": None,
                "mean_episode_dist_reduction_frac": None,
                "overshoot_occurred": None,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": diff_loci,
                "profile0_active_loci": p0_loci,
                "max_bond_length": float(max_bond_len),
                **morph_inelig,
            }
        raise

    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = nt._morphology_metrics(dev_world)
    specs = config.schedule_spec()

    arm_res = _run_schedule_arm(
        cppn,
        adult_snap,
        com55,
        specs,
        config,
        slot_genome=slot_genome,
        physics_config=phys,
        mono_deadline=mono_deadline,
        zero_field_inputs=flags["zero_field_inputs"],
        zero_bond_signals=flags["zero_bond_signals"],
        record_waveforms_first=True,
    )
    ep_map = arm_res["episodes"]
    assert isinstance(ep_map, Mapping)
    ep_order = [s.episode_id for s in specs]
    for key in ep_order:
        max_bond_len = max(max_bond_len, float(ep_map[key]["max_bond_length"]))  # type: ignore[arg-type]
    ep_scores = {key: ep_map[key]["score"] for key in ep_order}

    if arm_res["status"] != "eligible":
        return {
            "status": "ineligible",
            "reason": str(arm_res["reason"]),
            "failed_stage": "episode",
            "failed_episodes": list(arm_res["failed_episodes"]),  # type: ignore[arg-type]
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "completed_prefix_intervals": int(prefix_steps),
            "training_score": None,
            "mean_segment_score": None,
            "min_segment_score": None,
            "segment_scores": [],
            "episode_scores": ep_scores,
            "mean_episode_displacement": None,
            "mean_episode_dist_reduction_frac": None,
            "overshoot_occurred": None,
            "command_sign_flips": None,
            "command_max_ptp": None,
            "bend_sign_flips": None,
            "bend_max_ptp": None,
            "has_oscillating_cell": None,
            "differing_slot_loci": diff_loci,
            "profile0_active_loci": p0_loci,
            "max_bond_length": float(max_bond_len),
            **morph,
        }

    first_ep = ep_map[ep_order[0]]
    cmd_hist = first_ep.get("cmd_hist", [])
    bend_hist = first_ep.get("bend_hist", [])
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
        "training_score": float(arm_res["balanced_segment_score"]),  # type: ignore[arg-type]
        "mean_segment_score": float(arm_res["mean_segment_score"]),  # type: ignore[arg-type]
        "min_segment_score": float(arm_res["min_segment_score"]),  # type: ignore[arg-type]
        "segment_scores": list(arm_res["all_segment_scores"]),  # type: ignore[arg-type]
        "episode_scores": ep_scores,
        "mean_episode_displacement": float(arm_res["mean_com_displacement"]),  # type: ignore[arg-type]
        "mean_episode_dist_reduction_frac": float(
            arm_res["mean_episode_dist_reduction_frac"]  # type: ignore[arg-type]
        ),
        "overshoot_occurred": bool(arm_res["overshoot_occurred"]),
        "command_sign_flips": int(c_flips),
        "command_max_ptp": float(c_ptp),
        "bend_sign_flips": int(b_flips),
        "bend_max_ptp": float(b_ptp),
        "has_oscillating_cell": bool(has_osc),
        "differing_slot_loci": diff_loci,
        "profile0_active_loci": p0_loci,
        "max_bond_length": float(max_bond_len),
        **morph,
    }


# ---------------------------------------------------------------------------
# Declarative Unified Champion Battery & Pre-Declared Classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatteryArmSpec:
    name: str
    kind: Literal["schedule", "static_8dir", "dev_default_interpreter"]
    schedule_key: str | None = None
    sense_mode: Literal["live", "no_warp", "fixed_start", "fixed_mid"] = "live"
    invert_field_gradient: bool = False
    zero_field_inputs: bool = False
    zero_bond_signals: bool = False
    use_iso_physics: bool = False
    drive_off: bool = False
    use_frozen_drive: bool = False
    axial_only: bool = False
    record_frames: bool = False


_BATTERY_SCHEDULES: dict[str, tuple[EpisodeScheduleSpec, ...]] = {
    "stage_warp_ccw": SCHEDULE_SPECS["stage_warp_3leg"],
    "stage_warp_cw": STAGE_WARP_CW_SPECS,
    "slow_orbit_ccw": SCHEDULE_SPECS["slow_orbit_chase"],
    "slow_orbit_cw": SLOW_ORBIT_CW_SPECS,
    "static_train_3dir": SCHEDULE_SPECS["static_long_control"],
}

BATTERY_ARM_SPECS: tuple[BatteryArmSpec, ...] = (
    # Warp arms (360 steps x 2)
    BatteryArmSpec("stage_warp_ccw", "schedule", "stage_warp_ccw", record_frames=True),
    BatteryArmSpec("stage_warp_cw_heldout", "schedule", "stage_warp_cw"),
    BatteryArmSpec("stage_warp_no_warp", "schedule", "stage_warp_ccw", sense_mode="no_warp"),
    BatteryArmSpec("stage_warp_grad_inv", "schedule", "stage_warp_ccw", invert_field_gradient=True),
    BatteryArmSpec("stage_warp_field_ablated", "schedule", "stage_warp_ccw", zero_field_inputs=True),
    # Slow-orbit arms (360 steps x 2)
    BatteryArmSpec("slow_orbit_ccw", "schedule", "slow_orbit_ccw", record_frames=True),
    BatteryArmSpec("slow_orbit_cw_heldout", "schedule", "slow_orbit_cw"),
    BatteryArmSpec("slow_orbit_fixed_start", "schedule", "slow_orbit_ccw", sense_mode="fixed_start"),
    BatteryArmSpec("slow_orbit_fixed_mid", "schedule", "slow_orbit_ccw", sense_mode="fixed_mid"),
    BatteryArmSpec("slow_orbit_grad_inv", "schedule", "slow_orbit_ccw", invert_field_gradient=True),
    BatteryArmSpec("slow_orbit_field_ablated", "schedule", "slow_orbit_ccw", zero_field_inputs=True),
    # Static arms (240 steps)
    BatteryArmSpec("static_8dir_240", "static_8dir"),
    BatteryArmSpec("static_grad_inv", "schedule", "static_train_3dir", invert_field_gradient=True),
    BatteryArmSpec("static_signaling_ablated", "schedule", "static_train_3dir", zero_bond_signals=True),
    BatteryArmSpec("static_field_ablated", "schedule", "static_train_3dir", zero_field_inputs=True),
    BatteryArmSpec("static_adult_iso", "schedule", "static_train_3dir", use_iso_physics=True),
    BatteryArmSpec("static_drive_off", "schedule", "static_train_3dir", drive_off=True),
    BatteryArmSpec("static_frozen_drive", "schedule", "static_train_3dir", use_frozen_drive=True),
    BatteryArmSpec("static_axial_only", "schedule", "static_train_3dir", axial_only=True),
    BatteryArmSpec("dev_default_interpreter", "dev_default_interpreter"),
)

ALL_BATTERY_ARM_NAMES: tuple[str, ...] = tuple(sp.name for sp in BATTERY_ARM_SPECS)
SHARED_NON_ISO_BATTERY_ARMS: tuple[str, ...] = tuple(
    sp.name for sp in BATTERY_ARM_SPECS if sp.name != "static_adult_iso"
)


def classify_long_chase_champion(battery: Mapping[str, object]) -> dict[str, object]:
    """Pre-declared orthogonal boolean flags + single prioritized summary label."""
    shared_fails = 0
    for key in SHARED_NON_ISO_BATTERY_ARMS:
        arm = battery[key]
        assert isinstance(arm, Mapping)
        if arm.get("status") == "ineligible":
            shared_fails += 1

    total_fails = sum(
        1
        for key in ALL_BATTERY_ARM_NAMES
        if isinstance(battery[key], Mapping) and battery[key].get("status") == "ineligible"  # type: ignore[union-attr]
    )

    w_ccw = battery["stage_warp_ccw"]
    w_cw = battery["stage_warp_cw_heldout"]
    w_inv = battery["stage_warp_grad_inv"]
    o_ccw = battery["slow_orbit_ccw"]
    o_cw = battery["slow_orbit_cw_heldout"]
    o_inv = battery["slow_orbit_grad_inv"]
    st8 = battery["static_8dir_240"]
    st_inv = battery["static_grad_inv"]
    assert (
        isinstance(w_ccw, Mapping)
        and isinstance(w_cw, Mapping)
        and isinstance(w_inv, Mapping)
        and isinstance(o_ccw, Mapping)
        and isinstance(o_cw, Mapping)
        and isinstance(o_inv, Mapping)
        and isinstance(st8, Mapping)
        and isinstance(st_inv, Mapping)
    )

    warp_gain = battery.get("warp_gain_over_no_warp")
    gain_mid = battery.get("gain_over_fixed_mid_mean")

    st8_eps = st8.get("episodes") if isinstance(st8.get("episodes"), Mapping) else {}
    min_hex_align = st8.get("min_hex_align")
    if min_hex_align is None and isinstance(st8_eps, Mapping):
        hex_a_vals = [
            st8_eps.get(f"{int(round(a))}", {}).get("alignment")
            for a in STATIC_HEX_6DIR_ANGLES_DEG
            if isinstance(st8_eps.get(f"{int(round(a))}"), Mapping)
        ]
        if len(hex_a_vals) == len(STATIC_HEX_6DIR_ANGLES_DEG) and all(
            v is not None for v in hex_a_vals
        ):
            min_hex_align = float(min(float(v) for v in hex_a_vals))  # type: ignore[arg-type]

    # Exact geometric anti-1D bound: any 1D axis has min_{a in 6 hex} |cos(phi - a)| <= cos(60) = 0.50.
    is_active_stage_warper = bool(
        shared_fails == 0
        and w_ccw.get("status") == "eligible"
        and w_cw.get("status") == "eligible"
        and w_inv.get("status") == "eligible"
        and st8.get("status") == "eligible"
        and w_ccw.get("min_segment_score") is not None
        and w_cw.get("min_segment_score") is not None
        and warp_gain is not None
        and w_inv.get("mean_segment_score") is not None
        and min_hex_align is not None
        and float(w_ccw["min_segment_score"]) > 0.15  # type: ignore[arg-type]
        and float(w_cw["min_segment_score"]) > 0.15  # type: ignore[arg-type]
        and float(warp_gain) > 0.25  # type: ignore[arg-type]
        and float(w_inv["mean_segment_score"]) < 0.0  # type: ignore[arg-type]
        and float(min_hex_align) >= 0.51  # type: ignore[arg-type]
    )

    s_0 = st8_eps.get("0", {}).get("score") if isinstance(st8_eps, Mapping) else None
    s_180 = st8_eps.get("180", {}).get("score") if isinstance(st8_eps, Mapping) else None
    a_0 = st8.get("align_0deg")
    a_90 = st8.get("align_90deg")

    is_active_2d_slow_tracker = bool(
        shared_fails == 0
        and o_ccw.get("status") == "eligible"
        and o_cw.get("status") == "eligible"
        and o_inv.get("status") == "eligible"
        and st8.get("status") == "eligible"
        and o_ccw.get("min_segment_score") is not None
        and o_cw.get("min_segment_score") is not None
        and gain_mid is not None
        and s_0 is not None
        and s_180 is not None
        and a_0 is not None
        and a_90 is not None
        and o_inv.get("mean_segment_score") is not None
        and float(o_ccw["min_segment_score"]) > 0.25  # type: ignore[arg-type]
        and float(o_cw["min_segment_score"]) > 0.25  # type: ignore[arg-type]
        and float(gain_mid) > 0.03  # type: ignore[arg-type]
        and float(s_0) > 0.25  # type: ignore[arg-type]
        and float(s_180) > 0.25  # type: ignore[arg-type]
        and float(a_0) >= 0.80  # type: ignore[arg-type]
        and float(a_90) >= 0.80  # type: ignore[arg-type]
        and float(o_inv["mean_segment_score"]) < 0.0  # type: ignore[arg-type]
    )

    hex_min = st8.get("hex_6dir_min")
    st_train_mean = st8.get("train_3dir_mean")
    st_inv_mean = st_inv.get("mean_segment_score")
    is_multi_direction_taxis_240 = bool(
        shared_fails == 0
        and st8.get("status") == "eligible"
        and st_inv.get("status") == "eligible"
        and hex_min is not None
        and st_train_mean is not None
        and st_inv_mean is not None
        and min_hex_align is not None
        and float(hex_min) > 0.40  # type: ignore[arg-type]
        and float(st_inv_mean) < float(st_train_mean)  # type: ignore[arg-type]
        and float(min_hex_align) >= 0.51  # type: ignore[arg-type]
    )

    # Non-selection visual reach descriptor & overshoot / speed diagnostics
    reach_candidates = [
        float(v)
        for v in (
            w_ccw.get("mean_segment_dist_reduction_frac"),
            o_ccw.get("mean_episode_dist_reduction_frac"),
            st8.get("train_3dir_mean_dist_reduction_frac"),
        )
        if v is not None
    ]
    best_reach = float(max(reach_candidates)) if reach_candidates else None
    visual_approach_25pct = bool(best_reach is not None and best_reach >= 0.25)
    overshoot_any = bool(
        any(
            bool(arm_doc.get("overshoot_occurred"))
            for arm_doc in (w_ccw, w_cw, o_ccw, o_cw, st8)
            if arm_doc.get("status") == "eligible"
        )
    )

    # Prioritized single summary label
    if shared_fails > 0:
        label = "battery_failed"
    elif is_active_stage_warper and is_active_2d_slow_tracker:
        label = "multi_2d_tracker"
    elif is_active_stage_warper:
        label = "active_stage_warper"
    elif is_active_2d_slow_tracker:
        label = "active_2d_slow_tracker"
    elif is_multi_direction_taxis_240:
        label = "multi_direction_taxis_240"
    else:
        max_st8 = st8.get("max_score")
        w_mean = w_ccw.get("mean_segment_score")
        o_mean = o_ccw.get("mean_segment_score")
        is_axis_restricted = bool(
            (max_st8 is not None and float(max_st8) > 0.25)  # type: ignore[arg-type]
            or (w_mean is not None and float(w_mean) > 0.15)  # type: ignore[arg-type]
            or (o_mean is not None and float(o_mean) > 0.15)  # type: ignore[arg-type]
        )
        label = "axis_restricted_responder" if is_axis_restricted else "non_responder"

    return {
        "shared_battery_failures": int(shared_fails),
        "total_battery_physics_failures": int(total_fails),
        "is_active_stage_warper": is_active_stage_warper,
        "is_active_2d_slow_tracker": is_active_2d_slow_tracker,
        "is_multi_direction_taxis_240": is_multi_direction_taxis_240,
        "best_task_mean_dist_reduction_frac": best_reach,
        "visual_approach_25pct": visual_approach_25pct,
        "overshoot_any": overshoot_any,
        "effective_dir_speed_stage_warp": _opt_float(w_ccw.get("mean_effective_dir_speed")),
        "effective_dir_speed_slow_orbit": _opt_float(o_ccw.get("mean_effective_dir_speed")),
        "effective_dir_speed_static_train": _opt_float(st8.get("mean_effective_dir_speed")),
        "align_0deg": _opt_float(a_0),
        "align_90deg": _opt_float(a_90),
        "min_hex_align": _opt_float(min_hex_align),
        "summary_label": label,
    }


def run_long_chase_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: LongChaseArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Run the declarative 20-arm unified champion battery identically across all 9 champions."""
    cppn = genome.to_cppn()
    base_phys = nt.build_taxis_physics_config(config)
    iso_phys = nt.build_taxis_physics_config(
        config, bond_normal_drag=0.0, quadratic_drag=0.0
    )
    flags = config.sensing_flags()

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
        homogeneous_mode=True,
        axial_only=False,
        field_sensing=True,
        field_sigma=config.field_sigma,
        field_source=None,
        zero_field_inputs=flags["zero_field_inputs"],
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=flags["zero_bond_signals"],
        growth_until_interval=config.growth_until_interval,
    )
    dl_dev = _mono_dl()
    for _ in range(config.settle_until_interval):
        dev_world.step(deadline=dl_dev)
    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = nt._morphology_metrics(dev_world)
    frozen_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]
    }
    frozen_b = {str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]}
    has_hinges = len(adult_snap.get("hinges", ())) > 0

    arms_out: dict[str, dict[str, object]] = {}
    for arm_spec in BATTERY_ARM_SPECS:
        if arm_spec.kind == "static_8dir":
            arms_out[arm_spec.name] = _run_static_8dir_arm(
                cppn,
                adult_snap,
                com55,
                config,
                slot_genome=slot_genome,
                physics_config=base_phys,
                mono_deadline=_mono_dl(),
            )
        elif arm_spec.kind == "dev_default_interpreter":
            arms_out[arm_spec.name] = evaluate_long_chase_candidate(
                genome,
                InterpreterGenome.default(),
                replace(config, chase_arm="static_long_control"),
                deadline=deadline,
            )
        elif arm_spec.kind == "schedule":
            if arm_spec.axial_only and not has_hinges:
                arms_out[arm_spec.name] = {
                    "status": "not_applicable",
                    "reason": "zero_hinges",
                    "mean_segment_score": None,
                    "min_segment_score": None,
                }
                continue
            assert arm_spec.schedule_key is not None
            arms_out[arm_spec.name] = _run_schedule_arm(
                cppn,
                adult_snap,
                com55,
                _BATTERY_SCHEDULES[arm_spec.schedule_key],
                config,
                slot_genome=slot_genome,
                physics_config=iso_phys if arm_spec.use_iso_physics else base_phys,
                mono_deadline=_mono_dl(),
                sense_mode=arm_spec.sense_mode,
                drive_off=arm_spec.drive_off,
                axial_only=arm_spec.axial_only,
                zero_field_inputs=arm_spec.zero_field_inputs,
                invert_field_gradient=arm_spec.invert_field_gradient,
                zero_bond_signals=arm_spec.zero_bond_signals,
                frozen_contraction_commands=frozen_c if arm_spec.use_frozen_drive else None,
                frozen_bend_commands=frozen_b if arm_spec.use_frozen_drive else None,
                record_frames=arm_spec.record_frames,
                frame_stride=frame_stride,
            )
        else:
            raise ValueError(f"unsupported BatteryArmSpec.kind: {arm_spec.kind!r}")

    w_ccw = arms_out["stage_warp_ccw"]
    w_nw = arms_out["stage_warp_no_warp"]
    o_ccw = arms_out["slow_orbit_ccw"]
    o_fs = arms_out["slow_orbit_fixed_start"]
    o_fm = arms_out["slow_orbit_fixed_mid"]

    warp_gain = (
        None
        if (w_ccw["status"] != "eligible" or w_nw["status"] != "eligible")
        else float(w_ccw["mean_segment_score"]) - float(w_nw["mean_segment_score"])  # type: ignore[arg-type]
    )
    gain_fs = (
        None
        if (o_ccw["status"] != "eligible" or o_fs["status"] != "eligible")
        else float(o_ccw["mean_segment_score"]) - float(o_fs["mean_segment_score"])  # type: ignore[arg-type]
    )
    gain_fm = (
        None
        if (o_ccw["status"] != "eligible" or o_fm["status"] != "eligible")
        else float(o_ccw["mean_segment_score"]) - float(o_fm["mean_segment_score"])  # type: ignore[arg-type]
    )

    battery: dict[str, object] = {
        "schema_version": 1,
        "chase_arm": config.chase_arm,
        "condition": config.condition,
        "sensing_flags": flags,
        "homogeneous_mode": True,
        "settle_until_interval": config.settle_until_interval,
        "override_segment_steps": config.override_segment_steps,
        "beacon_distance": config.beacon_distance,
        "field_sigma": config.field_sigma,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        "profile0_active_loci": int(nt._profile0_active_differing_loci(slot_genome)),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "hinges": adult_snap["hinges"],
        **arms_out,
        "warp_gain_over_no_warp": warp_gain,
        "gain_over_fixed_start_mean": gain_fs,
        "gain_over_fixed_mid_mean": gain_fm,
    }
    cls_doc = classify_long_chase_champion(battery)
    battery["classification"] = cls_doc
    battery.update(cls_doc)
    return battery


# ---------------------------------------------------------------------------
# Fast-Path Proof & Single-Candidate Timing (Wraps Clone Helper, NOT World!)
# ---------------------------------------------------------------------------


def measure_fast_path_and_timing(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: LongChaseArenaConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Verify prefix (55) & episode (360) fast-path counters without monkeypatching any World method."""
    cfg = replace(config, chase_arm="stage_warp_3leg")
    phys = nt.build_taxis_physics_config(cfg)
    mono_dl = (
        time.monotonic() + cfg.rollout_timeout_seconds
        if deadline is None
        else time.monotonic() + min(cfg.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    t0 = time.perf_counter()
    dev_world = nt._TaxisArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=cfg.rollout_seed,
        physics_dt=phys.dt,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=True,
        field_sensing=True,
        field_sigma=cfg.field_sigma,
        field_source=None,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=mono_dl)
    prefix_fast = int(dev_world._fast_physics_intervals)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    final_cells = len(dev_world.cells)

    captured_worlds: list[nt._TaxisArenaWorld] = []
    orig_clone = nom._clone_omni_adult_at_rest

    def _capturing_clone(*args, **kwargs):
        w = orig_clone(*args, **kwargs)
        captured_worlds.append(w)
        return w

    nom._clone_omni_adult_at_rest = _capturing_clone
    try:
        arm_res = _run_schedule_arm(
            cppn,
            snap55,
            com55,
            SCHEDULE_SPECS["stage_warp_3leg"],
            cfg,
            slot_genome=slot_genome,
            physics_config=phys,
            mono_deadline=mono_dl,
        )
    finally:
        nom._clone_omni_adult_at_rest = orig_clone
    elapsed = time.perf_counter() - t0

    ep_fast = [int(w._fast_physics_intervals) for w in captured_worlds]
    expected_ep_steps = [cfg.effective_episode_steps("stage_warp_3leg")] * len(
        SCHEDULE_SPECS["stage_warp_3leg"]
    )
    total_intervals = cfg.total_control_intervals("stage_warp_3leg")
    sec_per_interval = elapsed / float(total_intervals)
    planned_evals = cfg.population_size * (cfg.generations + 1)
    optimistic_trial_s = elapsed * float(planned_evals)
    pessimistic_6w_trial_s = optimistic_trial_s * _CONTENTION_FACTOR
    all_fast = (
        arm_res["status"] == "eligible"
        and prefix_fast == cfg.settle_until_interval
        and ep_fast == expected_ep_steps
    )
    return {
        "status": str(arm_res["status"]),
        "final_cells": int(final_cells),
        "total_intervals": int(total_intervals),
        "prefix_fast_physics_intervals": prefix_fast,
        "expected_prefix_intervals": int(cfg.settle_until_interval),
        "episode_fast_physics_intervals": ep_fast,
        "expected_episode_intervals": expected_ep_steps,
        "all_intervals_fast_path": bool(all_fast),
        "single_candidate_elapsed_seconds": float(elapsed),
        "seconds_per_interval": float(sec_per_interval),
        "planned_evals_per_trial": int(planned_evals),
        "optimistic_trial_seconds": float(optimistic_trial_s),
        "contention_factor": _CONTENTION_FACTOR,
        "pessimistic_6worker_trial_seconds": float(pessimistic_6w_trial_s),
        "pessimistic_6worker_trial_minutes": float(pessimistic_6w_trial_s / 60.0),
    }


# ---------------------------------------------------------------------------
# Visualizations (Unified 2-Panel GIF Renderer + Part A & Comparison PNGs)
# ---------------------------------------------------------------------------


def _draw_beacon_path(
    ax: plt.Axes,
    origin: np.ndarray,
    radius: float,
    ep_doc: Mapping[str, object],
) -> None:
    kind = str(ep_doc.get("kind", ""))
    if kind == "stage_warp":
        legs = [float(a) for a in ep_doc.get("leg_angles_deg", ())]  # type: ignore[union-attr]
        if legs:
            pts = np.asarray(
                [nt._beacon_position(origin, a, radius) for a in legs], dtype=np.float64
            )
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=_PATH_COLOR,
                linestyle="--",
                linewidth=1.5,
                alpha=0.70,
                zorder=1,
            )
            for idx_l, (ang, pt) in enumerate(zip(legs, pts)):
                ax.scatter([pt[0]], [pt[1]], color=_PATH_COLOR, marker="o", s=34, alpha=0.75, zorder=2)
                ax.text(
                    float(pt[0]) + 0.18,
                    float(pt[1]) + 0.18,
                    f"L{idx_l + 1}:{int(round(ang))}d",
                    fontsize=7.2,
                    color=_PATH_COLOR,
                    zorder=6,
                )
    elif kind == "slow_orbit":
        sd = float(ep_doc.get("orbit_start_deg", 0.0))  # type: ignore[arg-type]
        sw = float(ep_doc.get("orbit_sweep_deg", 90.0))  # type: ignore[arg-type]
        angs = np.linspace(math.radians(sd), math.radians(sd + sw), 65)
        ax.plot(
            origin[0] + radius * np.cos(angs),
            origin[1] + radius * np.sin(angs),
            color=_PATH_COLOR,
            linestyle="--",
            linewidth=1.6,
            alpha=0.72,
            zorder=1,
        )
        ax.scatter(
            [origin[0] + radius * math.cos(math.radians(sd))],
            [origin[1] + radius * math.sin(math.radians(sd))],
            color=_PATH_COLOR,
            marker="o",
            s=30,
            alpha=0.75,
            zorder=2,
        )


def _save_2panel_chase_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    bonds: Sequence[Sequence[str]],
    panel_entries: Sequence[tuple[str, Mapping[str, object]]],
    com_origin: Sequence[float],
    beacon_distance: float,
    label_prefix: str,
    fps: int = 6,
    keyframe_png_path: Path | None = None,
) -> None:
    """Unified 2-panel GIF renderer (stride=3, 121 frames, fps=6, ASCII ||dCOM||, min_dist & dist_red%)."""
    if len(panel_entries) != 2:
        raise ValueError(f"expected exactly 2 panel entries, got {len(panel_entries)}")
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    origin = np.asarray(com_origin, dtype=np.float64)
    n_frames = max(len(ep["frames"]) for _, ep in panel_entries)  # type: ignore[index]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.0))
    panel_artists = []

    for ax, (panel_title, ep_doc) in zip(axes, panel_entries):
        frames_list: list[dict[str, object]] = list(ep_doc["frames"])  # type: ignore[index]
        all_pts = np.asarray([f["positions"] for f in frames_list], dtype=np.float64)
        com_pts = np.asarray([f["com"] for f in frames_list], dtype=np.float64)
        beacons = np.asarray([f["score_beacon"] for f in frames_list], dtype=np.float64)

        pad = 1.5
        x_lo = min(
            float(np.min(all_pts[:, :, 0])),
            float(np.min(beacons[:, 0])),
            float(origin[0] - beacon_distance),
        ) - pad
        x_hi = max(
            float(np.max(all_pts[:, :, 0])),
            float(np.max(beacons[:, 0])),
            float(origin[0] + beacon_distance),
        ) + pad
        y_lo = min(
            float(np.min(all_pts[:, :, 1])),
            float(np.min(beacons[:, 1])),
            float(origin[1] - beacon_distance),
        ) - pad
        y_hi = max(
            float(np.max(all_pts[:, :, 1])),
            float(np.max(beacons[:, 1])),
            float(origin[1] + beacon_distance),
        ) + pad
        span = max(x_hi - x_lo, y_hi - y_lo, 4.0)
        xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
        ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
        ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        _draw_beacon_path(ax, origin, beacon_distance, ep_doc)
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
        ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=45, zorder=5)

        glow_outer = patches.Circle(
            (float(beacons[0, 0]), float(beacons[0, 1])),
            1.4,
            facecolor=_BEACON_COLOR,
            edgecolor="none",
            alpha=0.14,
            zorder=1,
        )
        glow_inner = patches.Circle(
            (float(beacons[0, 0]), float(beacons[0, 1])),
            0.75,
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
            circ = patches.Circle(
                (0.0, 0.0),
                0.5,
                facecolor=_HEAD_COLOR if c_i == 0 else _CELL_COLOR,
                edgecolor="black",
                linewidth=1.0,
                alpha=0.78,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="gold", linewidth=2.4, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=5, zorder=6)[0]

        # Precompute running min_dist and dist_red% against active beacon along rendered frames.
        dists = np.linalg.norm(com_pts - beacons, axis=1)
        start_d0 = float(dists[0])
        running_min = np.minimum.accumulate(dists)
        running_red = 100.0 * (start_d0 - running_min) / max(start_d0, 1e-12)
        ep_min_d = ep_doc.get("episode_min_dist")
        ep_red_f = ep_doc.get("episode_dist_reduction_frac")
        ep_score = ep_doc.get("score")
        ep_score_s = "n/a" if ep_score is None else f"{float(ep_score):+.3f}"
        ep_reach_s = (
            ""
            if (ep_min_d is None or ep_red_f is None)
            else f"min_d={float(ep_min_d):.2f}, red={100.0 * float(ep_red_f):.1f}%"
        )
        title_obj = ax.set_title(panel_title, fontsize=8.8)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                beacons,
                dists,
                running_min,
                running_red,
                panel_title,
                ep_score_s,
                ep_reach_s,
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

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Seed cell (c0)", markerfacecolor=_HEAD_COLOR, markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Body cell (homo)", markerfacecolor=_CELL_COLOR, markeredgecolor="black", markersize=8),
        Line2D([0], [0], color="gold", lw=2.4, label="COM trail"),
        Line2D([0], [0], marker="*", color="w", label="Active beacon", markerfacecolor=_BEACON_COLOR, markeredgecolor="black", markersize=11),
        Line2D([0], [0], color=_PATH_COLOR, lw=1.6, linestyle="--", label="Beacon path"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.0)
    suptitle = fig.suptitle(label_prefix, fontsize=9.8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        t_ref = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        suptitle.set_text(f"{label_prefix} | t={t_ref}")
        for (
            frames_list,
            com_pts,
            beacons,
            dists,
            running_min,
            running_red,
            panel_title,
            ep_score_s,
            ep_reach_s,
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
            title_obj.set_text(
                f"{panel_title} (sum={ep_score_s}; {ep_reach_s})\n"
                f"t={fr['interval']} | ||dCOM||={dcom:.2f}, d={dists[eff_idx]:.2f}, "
                f"min_d={running_min[eff_idx]:.2f}, dist_red={running_red[eff_idx]:.1f}%"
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


def _plot_part_a_long_chase_mechanism(path: Path, part_a: Mapping[str, object]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.6))
    ax_w, ax_o, ax_bar = axes
    origin = np.asarray(part_a["com_origin"], dtype=np.float64)
    radius = float(part_a["beacon_distance"])  # type: ignore[arg-type]

    # Panel 1: Stage-warp 3-leg COM trails
    warp = part_a["stage_warp_3leg"]
    assert isinstance(warp, Mapping)
    w_cols = {"ep0_ccw": "tab:blue", "ep1_ccw": "tab:green"}
    for ep_spec in SCHEDULE_SPECS["stage_warp_3leg"]:
        ep = warp["episodes"][ep_spec.episode_id]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        col = w_cols[ep_spec.episode_id]
        ax_w.plot(
            coms[:, 0],
            coms[:, 1],
            color=col,
            linewidth=2.2,
            label=f"{ep_spec.display_label} (sum={ep['score']:+.2f})",
        )
        pts = np.asarray(
            [nt._beacon_position(origin, a, radius) for a in ep_spec.leg_angles_deg],
            dtype=np.float64,
        )
        ax_w.plot(pts[:, 0], pts[:, 1], color=col, linestyle=":", alpha=0.55, linewidth=1.3)
        ax_w.scatter(pts[:, 0], pts[:, 1], color=col, marker="*", s=70, alpha=0.75)
    ax_w.scatter([origin[0]], [origin[1]], color="black", marker="x", s=65, zorder=6)
    ax_w.set_aspect("equal")
    ax_w.grid(True, alpha=0.25)
    ax_w.set_xlabel("x (cell diameters)")
    ax_w.set_ylabel("y (cell diameters)")
    ax_w.set_title("Stage-Warp 3-Leg (360 steps, R=4.5, sigma=5.0)", fontsize=9.2)
    ax_w.legend(fontsize=7.2, loc="upper right")

    # Panel 2: Slow-orbit COM trails + arcs
    orb = part_a["slow_orbit_chase"]
    assert isinstance(orb, Mapping)
    o_cols = {"ep0_ccw": "tab:orange", "ep1_ccw": "tab:purple"}
    for ep_spec in SCHEDULE_SPECS["slow_orbit_chase"]:
        ep = orb["episodes"][ep_spec.episode_id]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        col = o_cols[ep_spec.episode_id]
        red_pct = 100.0 * float(ep["episode_dist_reduction_frac"])
        ax_o.plot(
            coms[:, 0],
            coms[:, 1],
            color=col,
            linewidth=2.2,
            label=f"{ep_spec.display_label} (red={red_pct:.1f}%)",
        )
        angs = np.linspace(
            math.radians(float(ep_spec.orbit_start_deg or 0.0)),
            math.radians(float((ep_spec.orbit_start_deg or 0.0) + (ep_spec.orbit_sweep_deg or 0.0))),
            50,
        )
        ax_o.plot(
            origin[0] + radius * np.cos(angs),
            origin[1] + radius * np.sin(angs),
            color=col,
            linestyle=":",
            alpha=0.60,
            linewidth=1.5,
        )
    ax_o.scatter([origin[0]], [origin[1]], color="black", marker="x", s=65, zorder=6)
    ax_o.set_aspect("equal")
    ax_o.grid(True, alpha=0.25)
    ax_o.set_xlabel("x (cell diameters)")
    ax_o.set_ylabel("y (cell diameters)")
    ax_o.set_title("Slow-Orbit Chase (360 steps, 0.25 deg/step)", fontsize=9.2)
    ax_o.legend(fontsize=7.2, loc="upper right")

    # Panel 3: Part A gate bars
    bar_items = (
        ("Warp\nmean\n>=0.30", part_a["stage_warp_3leg"]["mean_segment_score"], "tab:blue"),  # type: ignore[index]
        ("Warp\nmin\n>=0.12", part_a["stage_warp_3leg"]["min_segment_score"], "steelblue"),  # type: ignore[index]
        ("Warp\ngain\n>=0.30", part_a["stage_warp_warp_gain_over_no_warp"], "tab:cyan"),
        ("Warp\ninv\n<=-0.2", part_a["stage_warp_grad_inv"]["mean_segment_score"], "crimson"),  # type: ignore[index]
        ("Orbit\nmean\n>=0.60", part_a["slow_orbit_chase"]["mean_segment_score"], "tab:orange"),  # type: ignore[index]
        ("Orbit\nmin\n>=0.45", part_a["slow_orbit_chase"]["min_segment_score"], "darkorange"),  # type: ignore[index]
        ("Orbit\ng_mid\n>=0.05", part_a["slow_orbit_gain_over_fixed_mid"], "tab:purple"),
        ("Orbit\nred\n>=0.25", part_a["slow_orbit_chase"]["mean_episode_dist_reduction_frac"], "tab:green"),  # type: ignore[index]
        ("Orbit\ninv\n<=-0.4", part_a["slow_orbit_grad_inv"]["mean_segment_score"], "firebrick"),  # type: ignore[index]
        ("Static\nmean\n>=0.70", part_a["static_long_control"]["mean_segment_score"], "teal"),  # type: ignore[index]
        ("W-Iso\n||d||\n<=1e-12", part_a["stage_warp_adult_iso"]["max_com_displacement"], "olive"),  # type: ignore[index]
        ("O-Iso\n||d||\n<=1e-12", part_a["slow_orbit_adult_iso"]["max_com_displacement"], "gray"),  # type: ignore[index]
    )
    labels = [x[0] for x in bar_items]
    raw_vals = [x[1] for x in bar_items]
    vals = [0.0 if v is None else float(v) for v in raw_vals]  # type: ignore[arg-type]
    cols = [x[2] for x in bar_items]
    xi = np.arange(len(labels))
    ax_bar.bar(xi, vals, color=cols, width=0.64)
    y_span = max(max(abs(v) for v in vals), 0.6)
    for x_p, raw_v, val in zip(xi, raw_vals, vals):
        lbl = "FAIL" if raw_v is None else (f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.2f}")
        va = "bottom" if val >= 0.0 else "top"
        dy = 0.03 * y_span if val >= 0.0 else -0.03 * y_span
        ax_bar.text(float(x_p), val + dy, lbl, ha="center", va=va, fontsize=6.0)
    ax_bar.axhline(0.0, color="black", linewidth=0.9)
    ax_bar.set_ylim(-1.22 * y_span, 1.22 * y_span)
    ax_bar.set_xticks(xi, labels, fontsize=6.0)
    ax_bar.set_ylabel("Segment score / frac / ||dCOM||")
    ax_bar.set_title(f"Part A Gate: all_passed={part_a['all_passed']}", fontsize=9.4)
    ax_bar.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 9 Part A: Long-Horizon Stage-Warp vs Slow-Orbit Mechanism Gate",
        fontsize=11.0,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Part A: Early Gate (Local _part_a_long_chase_cppn, Approved Option 1A)
# ---------------------------------------------------------------------------


def _part_a_long_chase_cppn() -> CPPNGenome:
    """Slice 9 local Part A swimmer: attenuates 60->36 (2.5->2.0) and 65->36 (0.9->0.8)
    from nom._part_a_omni_steering_cppn() (68->32=0.65 unchanged) to prevent undamped
    adult_iso bond_limit resonance over 360 steps at R=4.5, sigma=5.0."""
    base = nom._part_a_omni_steering_cppn()
    conns = []
    for conn in base.connections:
        if (conn.source, conn.target) == (60, 36):
            conns.append(ConnectionGene(60, 36, 2.0))
        elif (conn.source, conn.target) == (65, 36):
            conns.append(ConnectionGene(65, 36, 0.8))
        else:
            conns.append(conn)
    return CPPNGenome(
        base.input_size,
        base.output_size,
        base.nodes,
        tuple(conns),
        base.output_ids,
    )


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def run_part_a_diagnostics(
    out_dir: str | Path,
    *,
    config: LongChaseArenaConfig | None = None,
) -> dict[str, object]:
    """Run Slice 9 Early Part A Gate using local _part_a_long_chase_cppn()."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = LongChaseArenaConfig() if config is None else config
    base_phys = nt.build_taxis_physics_config(cfg)
    iso_phys = nt.build_taxis_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_long_chase_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + 300.0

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
    morph = nt._morphology_metrics(dev_world)

    # 1. stage_warp_3leg
    warp_live = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=3,
    )
    warp_no_warp = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="no_warp",
    )
    warp_inv = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    warp_abl = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    warp_iso = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        slot_genome=default_slots,
        physics_config=iso_phys,
        mono_deadline=dl,
    )
    warp_gain = (
        None
        if (warp_live["status"] != "eligible" or warp_no_warp["status"] != "eligible")
        else float(warp_live["mean_segment_score"]) - float(warp_no_warp["mean_segment_score"])  # type: ignore[arg-type]
    )
    warp_checks = {
        "mean_ge_0_30": bool(
            warp_live["status"] == "eligible"
            and float(warp_live["mean_segment_score"]) >= 0.30  # type: ignore[arg-type]
        ),
        "min_ge_0_12": bool(
            warp_live["status"] == "eligible"
            and float(warp_live["min_segment_score"]) >= 0.12  # type: ignore[arg-type]
        ),
        "warp_gain_ge_0_30": bool(warp_gain is not None and warp_gain >= 0.30),
        "grad_inv_le_neg_0_20": bool(
            warp_inv["status"] == "eligible"
            and float(warp_inv["mean_segment_score"]) <= -0.20  # type: ignore[arg-type]
        ),
        "field_ablated_zero_and_bit_identical": bool(
            warp_abl["status"] == "eligible"
            and bool(warp_abl.get("trajectories_bit_identical"))
            and abs(float(warp_abl["mean_segment_score"])) <= 1e-12  # type: ignore[arg-type]
        ),
        "adult_iso_le_1e_12": bool(
            warp_iso["status"] == "eligible"
            and float(warp_iso["max_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
        ),
    }
    warp_live["checks"] = warp_checks
    warp_live["passed"] = all(warp_checks.values())

    # 2. slow_orbit_chase
    orbit_live = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=3,
    )
    orbit_fs = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_start",
    )
    orbit_fm = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_mid",
    )
    orbit_inv = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    orbit_abl = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    orbit_iso = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        slot_genome=default_slots,
        physics_config=iso_phys,
        mono_deadline=dl,
    )
    orbit_gain_fs = (
        None
        if (orbit_live["status"] != "eligible" or orbit_fs["status"] != "eligible")
        else float(orbit_live["mean_segment_score"]) - float(orbit_fs["mean_segment_score"])  # type: ignore[arg-type]
    )
    orbit_gain_fm = (
        None
        if (orbit_live["status"] != "eligible" or orbit_fm["status"] != "eligible")
        else float(orbit_live["mean_segment_score"]) - float(orbit_fm["mean_segment_score"])  # type: ignore[arg-type]
    )
    orbit_checks = {
        "mean_ge_0_60": bool(
            orbit_live["status"] == "eligible"
            and float(orbit_live["mean_segment_score"]) >= 0.60  # type: ignore[arg-type]
        ),
        "min_ge_0_45": bool(
            orbit_live["status"] == "eligible"
            and float(orbit_live["min_segment_score"]) >= 0.45  # type: ignore[arg-type]
        ),
        "gain_over_fixed_start_ge_0_10": bool(
            orbit_gain_fs is not None and orbit_gain_fs >= 0.10
        ),
        "gain_over_fixed_mid_ge_0_05": bool(
            orbit_gain_fm is not None and orbit_gain_fm >= 0.05
        ),
        "mean_dist_reduction_frac_ge_0_25": bool(
            orbit_live["status"] == "eligible"
            and float(orbit_live["mean_episode_dist_reduction_frac"]) >= 0.25  # type: ignore[arg-type]
        ),
        "grad_inv_le_neg_0_40": bool(
            orbit_inv["status"] == "eligible"
            and float(orbit_inv["mean_segment_score"]) <= -0.40  # type: ignore[arg-type]
        ),
        "field_ablated_zero_and_bit_identical": bool(
            orbit_abl["status"] == "eligible"
            and bool(orbit_abl.get("trajectories_bit_identical"))
            and abs(float(orbit_abl["mean_segment_score"])) <= 1e-12  # type: ignore[arg-type]
        ),
        "adult_iso_le_1e_12": bool(
            orbit_iso["status"] == "eligible"
            and float(orbit_iso["max_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
        ),
    }
    orbit_live["checks"] = orbit_checks
    orbit_live["passed"] = all(orbit_checks.values())

    # 3. static_long_control (240 steps)
    static_live = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["static_long_control"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
    )
    static_abl = _run_schedule_arm(
        cppn,
        snap55,
        com55,
        SCHEDULE_SPECS["static_long_control"],
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    static_checks = {
        "mean_ge_0_70": bool(
            static_live["status"] == "eligible"
            and float(static_live["mean_segment_score"]) >= 0.70  # type: ignore[arg-type]
        ),
        "min_ge_0_30": bool(
            static_live["status"] == "eligible"
            and float(static_live["min_segment_score"]) >= 0.30  # type: ignore[arg-type]
        ),
        "field_ablated_zero_and_bit_identical": bool(
            static_abl["status"] == "eligible"
            and bool(static_abl.get("trajectories_bit_identical"))
            and abs(float(static_abl["mean_segment_score"])) <= 1e-12  # type: ignore[arg-type]
        ),
    }
    static_live["checks"] = static_checks
    static_live["passed"] = all(static_checks.values())

    # 4. Single-candidate timing & fast-path proof
    fast_timing = measure_fast_path_and_timing(cppn, default_slots, cfg, deadline=dl)

    # 5. Positive-control unified champion battery & classification
    pos_battery = run_long_chase_champion_battery(
        _neat_from_cppn(cppn), default_slots, cfg, deadline=dl, frame_stride=3
    )

    all_passed = bool(
        warp_live["passed"]
        and orbit_live["passed"]
        and static_live["passed"]
        and fast_timing["all_intervals_fast_path"]
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "part_a_cppn": (
            "_part_a_long_chase_cppn (60->36: 2.5->2.0, 65->36: 0.9->0.8 from "
            "nom._part_a_omni_steering_cppn; 68->32=0.65 unchanged)"
        ),
        "beacon_distance": cfg.beacon_distance,
        "field_sigma": cfg.field_sigma,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in snap55["cells"]],
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": snap55["bonds"],
        "hinges": snap55["hinges"],
        "stage_warp_3leg": warp_live,
        "stage_warp_no_warp": warp_no_warp,
        "stage_warp_warp_gain_over_no_warp": warp_gain,
        "stage_warp_grad_inv": warp_inv,
        "stage_warp_field_ablated": warp_abl,
        "stage_warp_adult_iso": warp_iso,
        "slow_orbit_chase": orbit_live,
        "slow_orbit_fixed_start": orbit_fs,
        "slow_orbit_fixed_mid": orbit_fm,
        "slow_orbit_gain_over_fixed_start": orbit_gain_fs,
        "slow_orbit_gain_over_fixed_mid": orbit_gain_fm,
        "slow_orbit_grad_inv": orbit_inv,
        "slow_orbit_field_ablated": orbit_abl,
        "slow_orbit_adult_iso": orbit_iso,
        "static_long_control": static_live,
        "static_field_ablated": static_abl,
        "fast_path_timing": fast_timing,
        "positive_control_classification": pos_battery["classification"],
        "positive_control_static_adult_iso_status": pos_battery["static_adult_iso"]["status"],  # type: ignore[index]
        "positive_control_static_adult_iso_reason": pos_battery["static_adult_iso"].get("reason"),  # type: ignore[union-attr]
        "positive_control_static_adult_iso_max_disp": pos_battery["static_adult_iso"].get("max_com_displacement"),  # type: ignore[union-attr]
        "positive_control_align_0deg": pos_battery["static_8dir_240"].get("align_0deg"),  # type: ignore[union-attr]
        "positive_control_align_90deg": pos_battery["static_8dir_240"].get("align_90deg"),  # type: ignore[union-attr]
        "positive_control_min_hex_align": pos_battery["static_8dir_240"].get("min_hex_align"),  # type: ignore[union-attr]
    }
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    _plot_part_a_long_chase_mechanism(out / "part_a_long_chase_mechanism.png", summary)
    _save_2panel_chase_gif(
        out / "part_a_long_chase.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        panel_entries=(
            ("Stage-Warp ep0 (0->120->240 deg)", warp_live["episodes"]["ep0_ccw"]),  # type: ignore[index]
            ("Slow-Orbit ep0 (-45->+45 deg)", orbit_live["episodes"]["ep0_ccw"]),  # type: ignore[index]
        ),
        com_origin=com55.tolist(),
        beacon_distance=cfg.beacon_distance,
        label_prefix=(
            f"Slice 9 Part A Swimmer "
            f"(warp={warp_live['mean_segment_score'] or 0.0:+.2f}, "
            f"orbit={orbit_live['mean_segment_score'] or 0.0:+.2f}, "
            f"passed={all_passed})"
        ),
        fps=6,
        keyframe_png_path=out / "part_a_long_chase_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Extended Provenance & File SHA-256 Integrity Helpers
# ---------------------------------------------------------------------------


_EXTRA_PROVENANCE_PATHS: tuple[Path, ...] = (
    Path("experiments") / "body_observation" / "neat_long_horizon_chase.py",
    Path("experiments") / "body_observation" / "neat_omnidirectional_taxis.py",
    Path("experiments") / "cppn_diagnostic" / "runner.py",
    Path("simulation") / "world.py",
    Path("simulation") / "agent.py",
    Path("simulation") / "cell.py",
    Path("simulation") / "policies.py",
)


def _long_chase_provenance(deadline: float) -> dict[str, object]:
    """Extend nt._provenance() with world/agent/cell/policies/runner/omni/self SHA-256 snapshots."""
    prov = nt._provenance(deadline)
    root = Path(__file__).resolve().parents[2]
    existing_paths = {str(s["path"]) for s in prov["sources"]}  # type: ignore[index]
    extra_entries = []
    for rel in _EXTRA_PROVENANCE_PATHS:
        if str(rel) in existing_paths:
            continue
        content = (root / rel).read_text(encoding="utf-8")
        extra_entries.append(
            {
                "path": str(rel),
                "content": content,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    sources = [*extra_entries, *prov["sources"]]  # type: ignore[misc]
    return {**prov, "sources": sources}


def _hash_directory_files(directory: Path) -> dict[str, str]:
    """Return sorted POSIX-relative path -> SHA-256 map of every file under directory."""
    result: dict[str, str] = {}
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel_posix = file_path.relative_to(directory).as_posix()
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        result[rel_posix] = digest
    return result


def _verify_pilot_suite_file_hashes(
    pilot_suite_dir: Path, expected_hashes: Mapping[str, str]
) -> None:
    _require(
        isinstance(expected_hashes, Mapping) and len(expected_hashes) > 0,
        "pilot_gate.json missing non-empty pilot_suite_file_sha256 map",
    )
    actual_hashes = _hash_directory_files(pilot_suite_dir)
    _require(
        set(actual_hashes.keys()) == set(expected_hashes.keys()),
        "pilot_suite file set changed since pilot_gate.json was recorded",
    )
    for rel, exp_sha in sorted(expected_hashes.items()):
        _require(
            actual_hashes[rel] == str(exp_sha),
            f"pilot_suite SHA-256 mismatch for {rel}: got {actual_hashes[rel]} != expected {exp_sha}",
        )


def _write_long_chase_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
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


def _opt_float(v: object) -> float | None:
    return None if v is None else float(v)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Bounded Trial Runner & Separate-Suite Executor
# ---------------------------------------------------------------------------


def run_long_chase_trial(config: LongChaseArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded Slice 9 trial + unified 20-arm champion battery."""
    if not isinstance(config, LongChaseArenaConfig):
        raise ValueError("config must be a LongChaseArenaConfig")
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
        specs = config.schedule_spec()
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_long_horizon_chase_slice9",
                "config": asdict(config),
                "chase_arm": config.chase_arm,
                "approved_budget": config.approved_budget,
                "total_control_intervals": config.total_control_intervals(),
                "effective_episode_steps": config.effective_episode_steps(),
                "effective_segment_len": config.effective_segment_len(),
                "schedule_episodes": [
                    {
                        "episode_id": ep.episode_id,
                        "kind": ep.kind,
                        "num_segments": ep.num_segments,
                        "eff_steps": ep.num_segments
                        * _derived_segment_len(ep, config.override_segment_steps),
                        "eff_segment_len": _derived_segment_len(
                            ep, config.override_segment_steps
                        ),
                    }
                    for ep in specs
                ],
                "sensing_flags": config.sensing_flags(),
                "homogeneous_mode": True,
                "adhesion_config": None,
                "evolves_interpreter": True,
                "selection_uses_species": speciated,
                "speciation_uses_interpreter": False,
                "input_size": nt._INPUT_SIZE,
                "output_size": nt._OUTPUT_SIZE,
                "output_ids": list(nt._OUTPUT_IDS),
                "bending_homogeneous_preset": asdict(BENDING_HOMOGENEOUS_PRESET),
                "max_connections_counts": "enabled",
                "ineligible_physics_reasons": list(INELIGIBLE_PHYSICS_REASONS),
                "initial_scaffold": [list(edge) for edge in scaffold],
                "planned_evaluations": planned,
            },
        )
        cppn_runner._write_json(out / "provenance.json", _long_chase_provenance(deadline))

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

                    eval_res = evaluate_long_chase_candidate(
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
                p0_counts = [int(ev["profile0_active_loci"]) for ev in evals_gen]  # type: ignore[index]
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
                        float(np.mean(p0_counts)),
                    )
                )
                _write_long_chase_metrics(out, metrics)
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
        battery = run_long_chase_champion_battery(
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


def execute_long_chase_suite(
    suite_dir: str | Path,
    *,
    seeds: Sequence[int],
    arms: Sequence[ChaseCondition] = CHASE_CONDITIONS,
    template: LongChaseArenaConfig | None = None,
    suite_timeout_seconds: float | None = None,
    max_workers: int = 1,
    suite_role: Literal["pilot", "production"] = "pilot",
) -> Path:
    """Execute trials into a fresh suite directory with completed_trials=0 manifest."""
    seeds_t = nt._seeds_tuple(seeds)
    arm_tuple = tuple(arms)
    _require(
        set(arm_tuple) == set(CHASE_CONDITIONS) and len(arm_tuple) == len(CHASE_CONDITIONS),
        "arms must be a permutation of CHASE_CONDITIONS",
    )
    template = LongChaseArenaConfig() if template is None else template
    if not isinstance(template, LongChaseArenaConfig):
        raise ValueError("template must be a LongChaseArenaConfig")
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

    root = Path(suite_dir)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + eff_suite_timeout
    total_trials = len(REPLICATES) * len(arm_tuple) * len(seeds_t)
    expected_role_seeds = PILOT_SEEDS if suite_role == "pilot" else PRODUCTION_REMAINING_SEEDS

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "suite_role": suite_role,
        "status": "running",
        "template": asdict(template),
        "seeds": list(seeds_t),
        "arms": list(CHASE_CONDITIONS),
        "execution_arm_order": list(arm_tuple),
        "replicates": list(REPLICATES),
        "suite_timeout_seconds": eff_suite_timeout,
        "max_workers": int(max_workers),
        "cpu_count": os.cpu_count(),
        "approved_budget": (
            seeds_t == expected_role_seeds and template.approved_budget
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
        manifest["provenance"] = _long_chase_provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        tasks: list[SuiteTrialTask] = []
        for replicate in REPLICATES:
            for seed in seeds_t:
                for arm in arm_tuple:
                    out = root / replicate / arm / f"seed_{seed}"
                    tasks.append(
                        SuiteTrialTask(
                            label=str(out.relative_to(root)),
                            out_dir=out,
                            config=replace(template, seed=seed, chase_arm=arm),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_long_horizon_chase",
            worker_func="run_long_chase_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=eff_suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_long_chase_trial,  # type: ignore[arg-type]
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


# ---------------------------------------------------------------------------
# Trial Loader, Replay Verifier, Pilot Gate, Production & Analyze-Only
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoadedLongChaseTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: LongChaseArenaConfig, suite_prov: Mapping[str, object]
) -> _LoadedLongChaseTrial:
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
    saved_cfg = _long_chase_config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_long_horizon_chase_slice9"
        and cfg_doc["chase_arm"] == expected_cfg.chase_arm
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

    iso_arm = battery["static_adult_iso"]
    iso_max = iso_arm.get("max_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: static_adult_iso displacement exceeded 1e-12 invariance bound",
    )
    for abl_key in (
        "stage_warp_field_ablated",
        "slow_orbit_field_ablated",
        "static_field_ablated",
    ):
        abl = battery[abl_key]
        if abl["status"] == "eligible":
            val = float(abl["mean_segment_score"])
            _require(
                abs(val) <= 1e-12 and bool(abl.get("trajectories_bit_identical")),
                f"{path}: {abl_key} blind cancellation failed ({val})",
            )

    recomputed_cls = classify_long_chase_champion(battery)
    _require(
        recomputed_cls == battery["classification"],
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
    st8 = battery["static_8dir_240"]
    st8_eps = st8.get("episodes", {})
    cls = battery["classification"]
    trial_summary: dict[str, object] = {
        "chase_arm": expected_cfg.chase_arm,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "champion_id": battery["champion_id"],
        "champion_training_score": float(battery["champion_training_score"]),
        "summary_label": str(cls["summary_label"]),
        "is_active_stage_warper": bool(cls["is_active_stage_warper"]),
        "is_active_2d_slow_tracker": bool(cls["is_active_2d_slow_tracker"]),
        "is_multi_direction_taxis_240": bool(cls["is_multi_direction_taxis_240"]),
        "visual_approach_25pct": bool(cls["visual_approach_25pct"]),
        "best_task_mean_dist_reduction_frac": _opt_float(
            cls["best_task_mean_dist_reduction_frac"]
        ),
        "overshoot_any": bool(cls["overshoot_any"]),
        "effective_dir_speed_stage_warp": _opt_float(cls["effective_dir_speed_stage_warp"]),
        "effective_dir_speed_slow_orbit": _opt_float(cls["effective_dir_speed_slow_orbit"]),
        "effective_dir_speed_static_train": _opt_float(
            cls["effective_dir_speed_static_train"]
        ),
        "shared_battery_failures": int(cls["shared_battery_failures"]),
        "total_battery_physics_failures": int(cls["total_battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "champion_profile0_active_loci": int(battery["profile0_active_loci"]),
        # Unified Warp battery
        "stage_warp_ccw_mean": _opt_float(battery["stage_warp_ccw"]["mean_segment_score"]),
        "stage_warp_ccw_min": _opt_float(battery["stage_warp_ccw"]["min_segment_score"]),
        "stage_warp_ccw_bal": _opt_float(
            battery["stage_warp_ccw"]["balanced_segment_score"]
        ),
        "stage_warp_cw_mean": _opt_float(
            battery["stage_warp_cw_heldout"]["mean_segment_score"]
        ),
        "stage_warp_cw_min": _opt_float(
            battery["stage_warp_cw_heldout"]["min_segment_score"]
        ),
        "stage_warp_no_warp_mean": _opt_float(
            battery["stage_warp_no_warp"]["mean_segment_score"]
        ),
        "warp_gain_over_no_warp": _opt_float(battery["warp_gain_over_no_warp"]),
        "stage_warp_grad_inv_mean": _opt_float(
            battery["stage_warp_grad_inv"]["mean_segment_score"]
        ),
        "stage_warp_field_ablated_mean": _opt_float(
            battery["stage_warp_field_ablated"]["mean_segment_score"]
        ),
        "stage_warp_seg_dist_red": _opt_float(
            battery["stage_warp_ccw"]["mean_segment_dist_reduction_frac"]
        ),
        # Unified Slow-Orbit battery
        "slow_orbit_ccw_mean": _opt_float(battery["slow_orbit_ccw"]["mean_segment_score"]),
        "slow_orbit_ccw_min": _opt_float(battery["slow_orbit_ccw"]["min_segment_score"]),
        "slow_orbit_ccw_bal": _opt_float(
            battery["slow_orbit_ccw"]["balanced_segment_score"]
        ),
        "slow_orbit_cw_mean": _opt_float(
            battery["slow_orbit_cw_heldout"]["mean_segment_score"]
        ),
        "slow_orbit_cw_min": _opt_float(
            battery["slow_orbit_cw_heldout"]["min_segment_score"]
        ),
        "slow_orbit_fixed_start_mean": _opt_float(
            battery["slow_orbit_fixed_start"]["mean_segment_score"]
        ),
        "slow_orbit_fixed_mid_mean": _opt_float(
            battery["slow_orbit_fixed_mid"]["mean_segment_score"]
        ),
        "gain_over_fixed_start_mean": _opt_float(battery["gain_over_fixed_start_mean"]),
        "gain_over_fixed_mid_mean": _opt_float(battery["gain_over_fixed_mid_mean"]),
        "slow_orbit_grad_inv_mean": _opt_float(
            battery["slow_orbit_grad_inv"]["mean_segment_score"]
        ),
        "slow_orbit_field_ablated_mean": _opt_float(
            battery["slow_orbit_field_ablated"]["mean_segment_score"]
        ),
        "slow_orbit_ep_dist_red": _opt_float(
            battery["slow_orbit_ccw"]["mean_episode_dist_reduction_frac"]
        ),
        # Unified Static 8-Dir & Ablations
        "static_hex_6dir_min": _opt_float(st8["hex_6dir_min"]),
        "static_hex_6dir_mean": _opt_float(st8["hex_6dir_mean"]),
        "static_train_3dir_mean": _opt_float(st8["train_3dir_mean"]),
        "static_heldout_3dir_mean": _opt_float(st8["heldout_3dir_mean"]),
        "static_0deg": _opt_float(st8_eps.get("0", {}).get("score")),
        "static_60deg": _opt_float(st8_eps.get("60", {}).get("score")),
        "static_90deg": _opt_float(st8_eps.get("90", {}).get("score")),
        "static_120deg": _opt_float(st8_eps.get("120", {}).get("score")),
        "static_180deg": _opt_float(st8_eps.get("180", {}).get("score")),
        "static_240deg": _opt_float(st8_eps.get("240", {}).get("score")),
        "static_270deg": _opt_float(st8_eps.get("270", {}).get("score")),
        "static_300deg": _opt_float(st8_eps.get("300", {}).get("score")),
        "align_0deg": _opt_float(st8["align_0deg"]),
        "align_90deg": _opt_float(st8["align_90deg"]),
        "min_hex_align": _opt_float(st8["min_hex_align"]),
        "static_grad_inv_mean": _opt_float(battery["static_grad_inv"]["mean_segment_score"]),
        "static_signaling_ablated_mean": _opt_float(
            battery["static_signaling_ablated"]["mean_segment_score"]
        ),
        "static_field_ablated_mean": _opt_float(
            battery["static_field_ablated"]["mean_segment_score"]
        ),
        "static_adult_iso_status": str(battery["static_adult_iso"]["status"]),
        "static_adult_iso_max_disp": _opt_float(
            battery["static_adult_iso"].get("max_com_displacement")
        ),
        "static_drive_off_mean": _opt_float(battery["static_drive_off"]["mean_segment_score"]),
        "static_frozen_drive_mean": _opt_float(
            battery["static_frozen_drive"]["mean_segment_score"]
        ),
        "static_axial_only_mean": _opt_float(battery["static_axial_only"]["mean_segment_score"]),
        "dev_default_interpreter_mean": _opt_float(
            battery["dev_default_interpreter"]["mean_segment_score"]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
    }
    return _LoadedLongChaseTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_long_chase_champion_replay(
    battery: Mapping[str, object],
    config: LongChaseArenaConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Independently reconstruct champion genotypes and verify deterministic bit-exact replay."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_long_chase_candidate(genome, slot_genome, config, deadline=deadline)
    _require(
        eval_res["status"] == "eligible"
        and eval_res["training_score"] == battery["champion_training_score"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_long_chase_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_training_score"] = battery["champion_training_score"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion battery replay mismatch for {config.chase_arm} seed {config.seed}",
    )
    return {
        "chase_arm": config.chase_arm,
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "summary_label": str(replayed["summary_label"]),
        "matched": True,
    }


def _select_best_stage_warper(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, float, float, int]:
        _, seed, bat = item
        is_w = 1 if bat.get("is_active_stage_warper") else 0
        bal = bat["stage_warp_ccw"].get("balanced_segment_score")  # type: ignore[union-attr]
        gain = bat.get("warp_gain_over_no_warp")
        cw_min = bat["stage_warp_cw_heldout"].get("min_segment_score")  # type: ignore[union-attr]
        return (
            is_w,
            -1e9 if bal is None else float(bal),  # type: ignore[arg-type]
            -1e9 if gain is None else float(gain),  # type: ignore[arg-type]
            -1e9 if cw_min is None else float(cw_min),  # type: ignore[arg-type]
            -int(seed),
        )

    arm, seed, chosen = max(entries, key=_key)
    bal = chosen["stage_warp_ccw"].get("balanced_segment_score")  # type: ignore[union-attr]
    gain = chosen.get("warp_gain_over_no_warp")
    bal_s = "n/a" if bal is None else f"{float(bal):+.3f}"  # type: ignore[arg-type]
    gain_s = "n/a" if gain is None else f"{float(gain):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best stage-warp: {arm} s{seed} ({chosen['champion_id']}, "
        f"{chosen['summary_label']}, warp_bal={bal_s}, gain_nw={gain_s})"
    )
    return (
        chosen,
        label,
        {
            "chase_arm": arm,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "summary_label": chosen["summary_label"],
            "stage_warp_ccw_bal": _opt_float(bal),
            "warp_gain_over_no_warp": _opt_float(gain),
        },
    )


def _select_best_slow_orbit_chaser(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, float, float, int]:
        _, seed, bat = item
        is_t = 1 if bat.get("is_active_2d_slow_tracker") else 0
        bal = bat["slow_orbit_ccw"].get("balanced_segment_score")  # type: ignore[union-attr]
        g_mid = bat.get("gain_over_fixed_mid_mean")
        cw_min = bat["slow_orbit_cw_heldout"].get("min_segment_score")  # type: ignore[union-attr]
        return (
            is_t,
            -1e9 if bal is None else float(bal),  # type: ignore[arg-type]
            -1e9 if g_mid is None else float(g_mid),  # type: ignore[arg-type]
            -1e9 if cw_min is None else float(cw_min),  # type: ignore[arg-type]
            -int(seed),
        )

    arm, seed, chosen = max(entries, key=_key)
    bal = chosen["slow_orbit_ccw"].get("balanced_segment_score")  # type: ignore[union-attr]
    g_mid = chosen.get("gain_over_fixed_mid_mean")
    bal_s = "n/a" if bal is None else f"{float(bal):+.3f}"  # type: ignore[arg-type]
    gm_s = "n/a" if g_mid is None else f"{float(g_mid):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best slow-orbit: {arm} s{seed} ({chosen['champion_id']}, "
        f"{chosen['summary_label']}, orbit_bal={bal_s}, gain_mid={gm_s})"
    )
    return (
        chosen,
        label,
        {
            "chase_arm": arm,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "summary_label": chosen["summary_label"],
            "slow_orbit_ccw_bal": _opt_float(bal),
            "gain_over_fixed_mid_mean": _opt_float(g_mid),
        },
    )


def _plot_long_chase_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    """Compare all 3 conditions strictly on unified champion battery metrics (never training fitness)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))
    ax_w, ax_o, ax_st, ax_abl = axes.flat

    short_names = ["stage_warp\n3leg", "slow_orbit\nchase", "static_long\ncontrol"]
    x_c = np.arange(len(CHASE_CONDITIONS))

    def _means(key: str) -> list[float]:
        out = []
        for arm in CHASE_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["chase_arm"] == arm and r[key] is not None
            ]
            out.append(float(np.mean(vals)) if vals else 0.0)
        return out

    # Panel (0, 0): Unified Stage-Warp 360-step battery
    w1 = 0.16
    for off, key, lbl, col in (
        (-2.0 * w1, "stage_warp_ccw_mean", "CCW mean", "tab:blue"),
        (-1.0 * w1, "stage_warp_ccw_min", "CCW min (>0.15)", "steelblue"),
        (0.0 * w1, "stage_warp_cw_min", "CW heldout min", "darkcyan"),
        (1.0 * w1, "warp_gain_over_no_warp", "gain vs no_warp (>0.25)", "tab:purple"),
        (2.0 * w1, "stage_warp_grad_inv_mean", "grad inv (<0)", "crimson"),
    ):
        ax_w.bar(x_c + off, _means(key), width=w1, color=col, label=lbl)
    ax_w.axhline(0.0, color="black", linewidth=0.8)
    ax_w.axhline(0.15, color="steelblue", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_w.set_xticks(x_c, short_names, fontsize=8.5)
    ax_w.set_ylabel("Segment directional progress (cells)")
    ax_w.set_title("Unified Stage-Warp Battery (360 steps x 2, R=4.5, sigma=5.0)")
    ax_w.legend(fontsize=7.3)
    ax_w.grid(alpha=0.3, axis="y")

    # Panel (0, 1): Unified Slow-Orbit 360-step battery
    for off, key, lbl, col in (
        (-2.0 * w1, "slow_orbit_ccw_mean", "CCW mean", "tab:orange"),
        (-1.0 * w1, "slow_orbit_ccw_min", "CCW min (>0.25)", "darkorange"),
        (0.0 * w1, "slow_orbit_cw_min", "CW heldout min", "goldenrod"),
        (1.0 * w1, "gain_over_fixed_mid_mean", "gain vs fixed_mid (>0.03)", "tab:purple"),
        (2.0 * w1, "slow_orbit_grad_inv_mean", "grad inv (<0)", "crimson"),
    ):
        ax_o.bar(x_c + off, _means(key), width=w1, color=col, label=lbl)
    ax_o.axhline(0.0, color="black", linewidth=0.8)
    ax_o.axhline(0.25, color="darkorange", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_o.set_xticks(x_c, short_names, fontsize=8.5)
    ax_o.set_ylabel("Segment directional progress (cells)")
    ax_o.set_title("Unified Slow-Orbit Battery (360 steps x 2, 0.25 deg/step)")
    ax_o.legend(fontsize=7.3)
    ax_o.grid(alpha=0.3, axis="y")

    # Panel (1, 0): Unified Static 8-Dir + 2D Alignment + Classification Counts
    w2 = 0.18
    for off, key, lbl, col in (
        (-1.5 * w2, "static_hex_6dir_min", "6-dir min (>0.40)", "tab:green"),
        (-0.5 * w2, "static_train_3dir_mean", "train 3-dir mean", "mediumseagreen"),
        (0.5 * w2, "align_0deg", "align_0deg (>=0.80)", "tab:blue"),
        (1.5 * w2, "align_90deg", "align_90deg (>=0.80)", "tab:cyan"),
    ):
        ax_st.bar(x_c + off, _means(key), width=w2, color=col, label=lbl)
    ax_st.axhline(0.0, color="black", linewidth=0.8)
    ax_st.axhline(0.80, color="tab:blue", linestyle=":", linewidth=0.9, alpha=0.7)
    for i_a, arm in enumerate(CHASE_CONDITIONS):
        counts = Counter(
            str(r["summary_label"]) for r in per_trial if r["chase_arm"] == arm
        )
        cls_txt = "\n".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        ax_st.text(
            float(i_a),
            0.03,
            cls_txt,
            transform=ax_st.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85},
        )
    ax_st.set_xticks(x_c, short_names, fontsize=8.5)
    ax_st.set_ylabel("Progress (cells) / cos alignment")
    ax_st.set_title(f"Unified Static 8-Dir (240 steps) & Classifications (n={len(seeds)}/arm)")
    ax_st.legend(fontsize=7.3, loc="upper right")
    ax_st.grid(alpha=0.3, axis="y")

    # Panel (1, 1): Causal Ablations on Static 3-Dir (240 steps)
    abl_specs = (
        ("static_train_3dir_mean", "train", "tab:blue"),
        ("static_signaling_ablated_mean", "sig_abl", "tab:orange"),
        ("static_axial_only_mean", "axial", "tab:red"),
        ("static_frozen_drive_mean", "frozen", "tab:gray"),
        ("dev_default_interpreter_mean", "def_int", "tab:brown"),
        ("static_field_ablated_mean", "field_abl", "black"),
    )
    w3 = 0.13
    for idx_a, (key, lbl, col) in enumerate(abl_specs):
        off = (idx_a - 0.5 * (len(abl_specs) - 1)) * w3
        ax_abl.bar(x_c + off, _means(key), width=w3, color=col, label=lbl)
    ax_abl.axhline(0.0, color="black", linewidth=0.8)
    ax_abl.set_xticks(x_c, short_names, fontsize=8.5)
    ax_abl.set_ylabel("Mean static 3-dir progress (240 steps)")
    ax_abl.set_title("Champion Causal Ablations (N/A omitted)")
    ax_abl.legend(fontsize=7.2, ncol=3)
    ax_abl.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Strategy D Slice 9: Unified Battery Comparison (Long-Horizon Stage-Warp vs Slow-Orbit)",
        fontsize=11.4,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def _verify_pilot_only_analysis(
    pilot_suite_dir: Path,
    pilot_analysis_dir: Path,
    *,
    compare_timeout_seconds: float,
) -> dict[str, object]:
    """Verify the 3 seed-0 pilot trials + independent replays and return operational summary."""
    pilot_analysis_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = _read_json(pilot_suite_dir / "suite.json")
    template = _long_chase_config_from_dict(manifest["template"])
    deadline = started + compare_timeout_seconds
    seeds = nt._seeds_tuple(manifest["seeds"])
    _require(
        manifest["schema_version"] == 1
        and manifest["suite_role"] == "pilot"
        and manifest["status"] == "trials_completed"
        and seeds == PILOT_SEEDS
        and manifest["completed_trials"] == len(CHASE_CONDITIONS)
        and manifest["total_trials"] == len(CHASE_CONDITIONS)
        and manifest["failure"] is None,
        "pilot_suite incomplete or plan mismatch",
    )
    suite_prov = _provenance_identity(manifest["provenance"])
    _require(
        suite_prov == _provenance_identity(_long_chase_provenance(deadline)),
        "pilot provenance drifted before pilot verification",
    )

    seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
    per_trial: list[dict[str, object]] = []
    replay_records: list[dict[str, object]] = []
    for arm in CHASE_CONDITIONS:
        cppn_runner._remaining(deadline)
        cfg = replace(template, seed=0, chase_arm=arm)
        loaded = _load_and_verify_trial(
            pilot_suite_dir / "first" / arm / "seed_0", cfg, suite_prov
        )
        if seed_init_ref is None:
            seed_init_ref = loaded.initial_pairs
        else:
            _require(
                loaded.initial_pairs == seed_init_ref,
                "initial population mismatch across conditions on seed 0",
            )
        replay_records.append(
            verify_long_chase_champion_replay(loaded.battery, cfg, deadline=deadline)
        )
        per_trial.append(loaded.summary)

    elapsed = time.perf_counter() - started
    out_summary: dict[str, object] = {
        "status": "completed",
        "trials": len(per_trial),
        "initial_populations_match": True,
        "champion_replays_verified": len(replay_records),
        "champion_replay_matches": all(bool(r["matched"]) for r in replay_records),
        "champion_replays": replay_records,
        "pilot_compare_elapsed_seconds": float(elapsed),
        "per_trial": per_trial,
    }
    cppn_runner._write_json(pilot_analysis_dir / "pilot_verification.json", out_summary)
    return out_summary


def run_pilot_suite(
    run_root: str | Path,
    *,
    template: LongChaseArenaConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Run --pilot: Part A + seed 0 x 3 conditions into pilot_suite/ + operational-only pilot_gate.json."""
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    cfg_t = LongChaseArenaConfig() if template is None else template
    eff_suite_to = (
        cfg_t.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    eff_cmp_to = (
        cfg_t.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    cfg_t = replace(
        cfg_t,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
    )

    print("[Pilot] Running Part A (stage_warp + slow_orbit + static_240 + fast-path)...", flush=True)
    part_a = run_part_a_diagnostics(root / "part_a", config=cfg_t)
    print(f"[Pilot] Part A done: all_passed={part_a['all_passed']}", flush=True)
    if not part_a["all_passed"]:
        report: dict[str, object] = {
            "schema_version": 1,
            "passed": False,
            "halted_at": "part_a",
            "gates": {"part_a_passed": False},
            "part_a_passed": False,
            "template": asdict(cfg_t),
        }
        cppn_runner._write_json(root / "pilot_gate.json", report)
        return report

    print(
        f"[Pilot] Running seed 0 x 3 conditions into pilot_suite/ (workers={max_workers})...",
        flush=True,
    )
    pilot_suite_dir = root / "pilot_suite"
    execute_long_chase_suite(
        pilot_suite_dir,
        seeds=PILOT_SEEDS,
        arms=CHASE_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="pilot",
    )
    pilot_ver = _verify_pilot_only_analysis(
        pilot_suite_dir,
        root / "pilot_analysis",
        compare_timeout_seconds=eff_cmp_to,
    )

    pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
    trial_timings = []
    for arm in CHASE_CONDITIONS:
        st = _read_json(pilot_suite_dir / "first" / arm / "seed_0" / "status.json")
        trial_timings.append(
            {
                "chase_arm": arm,
                "seed": 0,
                "elapsed_seconds": float(st["elapsed_seconds"]),
                "ablation_elapsed_seconds": float(st["ablation_elapsed_seconds"]),
            }
        )
    max_pilot_trial_s = max(float(t["elapsed_seconds"]) for t in trial_timings)
    pilot_compare_s = float(pilot_ver["pilot_compare_elapsed_seconds"])  # type: ignore[arg-type]
    per_arm = {str(r["chase_arm"]): r for r in pilot_ver["per_trial"]}  # type: ignore[union-attr]

    all_iso_ok = all(
        per_arm[arm]["static_adult_iso_status"] == "eligible"
        and per_arm[arm]["static_adult_iso_max_disp"] is not None
        and float(per_arm[arm]["static_adult_iso_max_disp"]) <= 1e-12
        for arm in CHASE_CONDITIONS
    )
    pessimistic_1wave_s = max_pilot_trial_s * _CONTENTION_FACTOR
    trial_margin_ok = pessimistic_1wave_s * 3.0 <= cfg_t.trial_timeout_seconds
    compare_margin_ok = pilot_compare_s * 3.0 * _CONTENTION_FACTOR <= cfg_t.compare_timeout_seconds

    gates = {
        "part_a_passed": bool(part_a["all_passed"]),
        "all_3_seed0_trials_completed": bool(pilot_ver["trials"] == len(CHASE_CONDITIONS)),
        "initial_populations_match": bool(pilot_ver["initial_populations_match"]),
        "all_3_seed0_champion_replays_bit_exact": bool(
            pilot_ver["champion_replays_verified"] == len(CHASE_CONDITIONS)
            and pilot_ver["champion_replay_matches"] is True
        ),
        "all_3_seed0_adult_iso_le_1e_12": bool(all_iso_ok),
        "trial_timeout_margin_pessimistic_3x": bool(trial_margin_ok),
        "compare_timeout_margin_pessimistic_3x": bool(compare_margin_ok),
    }
    file_hashes = _hash_directory_files(pilot_suite_dir)
    pilot_report: dict[str, object] = {
        "schema_version": 1,
        "passed": all(gates.values()),
        "operational_only_note": "ZERO fitness gating; gates verify operational & integrity contracts only.",
        "gates": gates,
        "cpu_count": os.cpu_count(),
        "workers": int(max_workers),
        "contention_factor_assumption": _CONTENTION_FACTOR,
        "contention_factor_note": (
            "Unmeasured 1.5x 6-worker contention assumption (pilot runs 3 trials; "
            "production runs 6 trials in 1 wave on 6 workers)."
        ),
        "max_pilot_trial_seconds": float(max_pilot_trial_s),
        "pessimistic_prod_1wave_seconds": float(pessimistic_1wave_s),
        "pessimistic_prod_1wave_minutes": float(pessimistic_1wave_s / 60.0),
        "pessimistic_prod_1wave_ceiling_minutes": float(
            (cfg_t.trial_timeout_seconds / 3.0) / 60.0
        ),
        "trial_timeout_seconds": float(cfg_t.trial_timeout_seconds),
        "pilot_compare_seconds": float(pilot_compare_s),
        "pessimistic_prod_compare_3x_seconds": float(
            pilot_compare_s * 3.0 * _CONTENTION_FACTOR
        ),
        "compare_timeout_seconds": float(cfg_t.compare_timeout_seconds),
        "trial_timings": trial_timings,
        "template": asdict(cfg_t),
        "provenance": pilot_manifest["provenance"],
        "pilot_suite_file_count": len(file_hashes),
        "pilot_suite_file_sha256": file_hashes,
        "seed0_descriptive_stats": {
            arm: {
                "champion_id": per_arm[arm]["champion_id"],
                "summary_label": per_arm[arm]["summary_label"],
                "static_adult_iso_status": per_arm[arm]["static_adult_iso_status"],
                "static_adult_iso_max_disp": per_arm[arm]["static_adult_iso_max_disp"],
                "total_ineligible": int(per_arm[arm]["total_ineligible"]),
                "shared_battery_failures": int(per_arm[arm]["shared_battery_failures"]),
            }
            for arm in CHASE_CONDITIONS
        },
    }
    cppn_runner._write_json(root / "pilot_gate.json", pilot_report)
    return pilot_report


def verify_pilot_gate_for_production(
    run_root: Path,
    expected_template: LongChaseArenaConfig,
    *,
    deadline: float,
) -> tuple[dict[str, object], dict[str, object]]:
    """Verify pilot_gate.passed, exact provenance & template parity, and all seed-0 SHA-256s."""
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
    _require(
        pilot_manifest["schema_version"] == 1
        and pilot_manifest["suite_role"] == "pilot"
        and pilot_manifest["status"] == "trials_completed"
        and nt._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
        and pilot_manifest["completed_trials"] == len(CHASE_CONDITIONS)
        and pilot_manifest["total_trials"] == len(CHASE_CONDITIONS)
        and pilot_manifest["failure"] is None,
        "pilot_suite/suite.json incomplete or invalid",
    )

    # Exact provenance parity: pilot_gate == pilot_suite == current (zero edits/commits allowed!).
    gate_prov = _provenance_identity(gate["provenance"])
    pilot_prov = _provenance_identity(pilot_manifest["provenance"])
    current_prov = _provenance_identity(_long_chase_provenance(deadline))
    _require(gate_prov == pilot_prov, "pilot_gate.json provenance != pilot_suite provenance")
    _require(
        pilot_prov == current_prov,
        "current repo provenance != pilot provenance (edits or commits occurred after --pilot)",
    )

    # Exact template parity
    gate_tpl = _long_chase_config_from_dict(gate["template"])
    pilot_tpl = _long_chase_config_from_dict(pilot_manifest["template"])
    _require(
        _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
        and _template_parity_key(pilot_tpl) == _template_parity_key(expected_template),
        "template config mismatch between pilot_gate, pilot_suite, and production",
    )

    # Exact SHA-256 of EVERY file under pilot_suite/
    _verify_pilot_suite_file_hashes(pilot_suite_dir, gate["pilot_suite_file_sha256"])
    return gate, pilot_manifest


def run_production_suite(
    run_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    template: LongChaseArenaConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Verify seed-0 pilot gate & hashes BEFORE spawning any worker, then run seeds 1,2 + analyze."""
    root = Path(run_root)
    prod_suite_dir = root / "prod_suite"
    analysis_dir = root / "analysis" if out_dir is None else Path(out_dir)

    cfg_t = LongChaseArenaConfig() if template is None else template
    eff_suite_to = (
        cfg_t.suite_timeout_seconds
        if suite_timeout_seconds is None
        else float(suite_timeout_seconds)
    )
    eff_cmp_to = (
        cfg_t.compare_timeout_seconds
        if compare_timeout_seconds is None
        else float(compare_timeout_seconds)
    )
    cfg_t = replace(
        cfg_t,
        suite_timeout_seconds=eff_suite_to,
        compare_timeout_seconds=eff_cmp_to,
    )

    if prod_suite_dir.exists():
        raise FileExistsError(f"prod_suite already exists: {prod_suite_dir}")
    if analysis_dir.exists():
        raise FileExistsError(f"analysis output dir already exists: {analysis_dir}")

    # Mandatory pre-flight integrity verification BEFORE creating prod_suite/ or spawning workers!
    verify_pilot_gate_for_production(
        root, cfg_t, deadline=time.perf_counter() + eff_suite_to
    )

    print(
        f"[Production] Seed-0 pilot gate & SHA-256 verified! Running seeds 1,2 (6 trials, workers={max_workers})...",
        flush=True,
    )
    execute_long_chase_suite(
        prod_suite_dir,
        seeds=PRODUCTION_REMAINING_SEEDS,
        arms=CHASE_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="production",
    )
    return compare_long_chase_suite(
        root,
        analysis_dir,
        compare_timeout_seconds=eff_cmp_to,
        verify_replays=True,
    )


def compare_long_chase_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Independent comparator loading 0->pilot_suite and 1,2->prod_suite with full integrity checks."""
    root = Path(run_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status: dict[str, object] = {"status": "running", "failure": None}
    cppn_runner._write_json(out / "status.json", status)

    try:
        gate = _read_json(root / "pilot_gate.json")
        pilot_suite_dir = root / "pilot_suite"
        prod_suite_dir = root / "prod_suite"
        pilot_manifest = _read_json(pilot_suite_dir / "suite.json")
        prod_manifest = _read_json(prod_suite_dir / "suite.json")

        pilot_tpl = _long_chase_config_from_dict(pilot_manifest["template"])
        prod_tpl = _long_chase_config_from_dict(prod_manifest["template"])
        gate_tpl = _long_chase_config_from_dict(gate["template"])
        eff_timeout = (
            prod_tpl.compare_timeout_seconds
            if compare_timeout_seconds is None
            else float(compare_timeout_seconds)
        )
        deadline = started + eff_timeout

        # 1. Re-verify pilot_gate.passed + seed-0 SHA-256s
        _require(
            gate.get("schema_version") == 1 and gate.get("passed") is True,
            "pilot_gate.json did not pass",
        )
        _verify_pilot_suite_file_hashes(pilot_suite_dir, gate["pilot_suite_file_sha256"])

        # 2. Verify pilot_suite and prod_suite manifest completeness
        _require(
            pilot_manifest["schema_version"] == 1
            and pilot_manifest["suite_role"] == "pilot"
            and pilot_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
            and pilot_manifest["completed_trials"] == len(CHASE_CONDITIONS)
            and pilot_manifest["total_trials"] == len(CHASE_CONDITIONS)
            and pilot_manifest["failure"] is None,
            "pilot_suite incomplete or plan mismatch",
        )
        _require(
            prod_manifest["schema_version"] == 1
            and prod_manifest["suite_role"] == "production"
            and prod_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(prod_manifest["seeds"]) == PRODUCTION_REMAINING_SEEDS
            and prod_manifest["completed_trials"] == 2 * len(CHASE_CONDITIONS)
            and prod_manifest["total_trials"] == 2 * len(CHASE_CONDITIONS)
            and prod_manifest["failure"] is None,
            "prod_suite incomplete or plan mismatch",
        )

        # 3. Exact pilot <-> prod provenance & template parity
        gate_prov = _provenance_identity(gate["provenance"])
        pilot_prov = _provenance_identity(pilot_manifest["provenance"])
        prod_prov = _provenance_identity(prod_manifest["provenance"])
        _require(
            gate_prov == pilot_prov and pilot_prov == prod_prov,
            "pilot and production provenance mismatch",
        )
        _require(
            _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
            and _template_parity_key(pilot_tpl) == _template_parity_key(prod_tpl),
            "pilot and production template config mismatch",
        )

        # 4. Current runtime & core-source parity (allows later doc commits & plot re-renders!)
        _require(
            pilot_prov["python_version"] == sys.version
            and pilot_prov["numpy_version"] == np.__version__
            and pilot_prov["platform"] == platform.platform(),
            "comparison requires the recorded Python/NumPy/platform",
        )
        self_rel = str(
            Path("experiments") / "body_observation" / "neat_long_horizon_chase.py"
        )
        current_prov = _provenance_identity(_long_chase_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in pilot_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(current_core == suite_core, "comparison requires unchanged core sources")

        # 5. Load all 9 trials (0 -> pilot_suite, 1,2 -> prod_suite) & verify replays
        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in ALL_SEEDS:
            seed_suite_dir = pilot_suite_dir if seed == 0 else prod_suite_dir
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_rows: dict[str, dict[str, object]] = {}

            for arm in CHASE_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(prod_tpl, seed=seed, chase_arm=arm)
                loaded = _load_and_verify_trial(
                    seed_suite_dir / "first" / arm / f"seed_{seed}", cfg, pilot_prov
                )
                restored_genotypes += len(loaded.rows)
                if seed_init_ref is None:
                    seed_init_ref = loaded.initial_pairs
                else:
                    _require(
                        loaded.initial_pairs == seed_init_ref,
                        f"initial population mismatch across conditions: seed {seed}",
                    )
                if verify_replays:
                    cppn_runner._remaining(deadline)
                    replay_records.append(
                        verify_long_chase_champion_replay(
                            loaded.battery, cfg, deadline=deadline
                        )
                    )
                battery_entries.append((arm, seed, loaded.battery))
                per_trial.append(loaded.summary)
                seed_rows[arm] = loaded.summary
                del loaded

            paired.append(
                {
                    "seed": seed,
                    **{
                        f"label_{arm}": seed_rows[arm]["summary_label"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"warp_min_{arm}": seed_rows[arm]["stage_warp_ccw_min"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"warp_gain_{arm}": seed_rows[arm]["warp_gain_over_no_warp"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"orbit_min_{arm}": seed_rows[arm]["slow_orbit_ccw_min"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"orbit_gmid_{arm}": seed_rows[arm]["gain_over_fixed_mid_mean"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"st6_min_{arm}": seed_rows[arm]["static_hex_6dir_min"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"align0_{arm}": seed_rows[arm]["align_0deg"]
                        for arm in CHASE_CONDITIONS
                    },
                    **{
                        f"align90_{arm}": seed_rows[arm]["align_90deg"]
                        for arm in CHASE_CONDITIONS
                    },
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_long_chase_comparison(out / "long_chase_comparison.png", ALL_SEEDS, per_trial)

        cppn_runner._remaining(deadline)
        w_bat, w_lbl, w_meta = _select_best_stage_warper(battery_entries)
        w_eps = w_bat["stage_warp_ccw"]["episodes"]  # type: ignore[index]
        _save_2panel_chase_gif(
            out / "best_stage_warp.gif",
            cell_ids=w_bat["cell_ids"],  # type: ignore[arg-type]
            bonds=w_bat["bonds"],  # type: ignore[arg-type]
            panel_entries=(
                ("ep0 CCW (0->120->240 deg)", w_eps["ep0_ccw"]),
                ("ep1 CCW (180->300->60 deg)", w_eps["ep1_ccw"]),
            ),
            com_origin=w_bat["com_origin"],  # type: ignore[arg-type]
            beacon_distance=float(w_bat["beacon_distance"]),  # type: ignore[arg-type]
            label_prefix=w_lbl,
            fps=6,
            keyframe_png_path=out / "best_stage_warp_keyframe.png",
        )

        cppn_runner._remaining(deadline)
        o_bat, o_lbl, o_meta = _select_best_slow_orbit_chaser(battery_entries)
        o_eps = o_bat["slow_orbit_ccw"]["episodes"]  # type: ignore[index]
        _save_2panel_chase_gif(
            out / "best_slow_orbit.gif",
            cell_ids=o_bat["cell_ids"],  # type: ignore[arg-type]
            bonds=o_bat["bonds"],  # type: ignore[arg-type]
            panel_entries=(
                ("ep0 CCW (-45->+45 deg)", o_eps["ep0_ccw"]),
                ("ep1 CCW (135->225 deg)", o_eps["ep1_ccw"]),
            ),
            com_origin=o_bat["com_origin"],  # type: ignore[arg-type]
            beacon_distance=float(o_bat["beacon_distance"]),  # type: ignore[arg-type]
            label_prefix=o_lbl,
            fps=6,
            keyframe_png_path=out / "best_slow_orbit_keyframe.png",
        )

        arm_aggregates: dict[str, dict[str, object]] = {}
        for arm in CHASE_CONDITIONS:
            c_rows = [r for r in per_trial if r["chase_arm"] == arm]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["static_adult_iso_max_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["static_adult_iso_max_disp"] is not None
            ]
            arm_aggregates[arm] = {
                "mean_stage_warp_ccw_mean": _mean_opt("stage_warp_ccw_mean"),
                "mean_stage_warp_ccw_min": _mean_opt("stage_warp_ccw_min"),
                "mean_stage_warp_cw_min": _mean_opt("stage_warp_cw_min"),
                "mean_warp_gain_over_no_warp": _mean_opt("warp_gain_over_no_warp"),
                "mean_stage_warp_grad_inv": _mean_opt("stage_warp_grad_inv_mean"),
                "mean_stage_warp_seg_dist_red": _mean_opt("stage_warp_seg_dist_red"),
                "mean_slow_orbit_ccw_mean": _mean_opt("slow_orbit_ccw_mean"),
                "mean_slow_orbit_ccw_min": _mean_opt("slow_orbit_ccw_min"),
                "mean_slow_orbit_cw_min": _mean_opt("slow_orbit_cw_min"),
                "mean_gain_over_fixed_start": _mean_opt("gain_over_fixed_start_mean"),
                "mean_gain_over_fixed_mid": _mean_opt("gain_over_fixed_mid_mean"),
                "mean_slow_orbit_grad_inv": _mean_opt("slow_orbit_grad_inv_mean"),
                "mean_slow_orbit_ep_dist_red": _mean_opt("slow_orbit_ep_dist_red"),
                "mean_static_hex_6dir_min": _mean_opt("static_hex_6dir_min"),
                "mean_static_hex_6dir_mean": _mean_opt("static_hex_6dir_mean"),
                "mean_static_train_3dir_mean": _mean_opt("static_train_3dir_mean"),
                "mean_static_heldout_3dir_mean": _mean_opt("static_heldout_3dir_mean"),
                "mean_align_0deg": _mean_opt("align_0deg"),
                "mean_align_90deg": _mean_opt("align_90deg"),
                "mean_min_hex_align": _mean_opt("min_hex_align"),
                "mean_static_grad_inv": _mean_opt("static_grad_inv_mean"),
                "mean_static_signaling_ablated": _mean_opt("static_signaling_ablated_mean"),
                "mean_static_axial_only": _mean_opt("static_axial_only_mean"),
                "mean_static_frozen_drive": _mean_opt("static_frozen_drive_mean"),
                "mean_dev_default_interpreter": _mean_opt("dev_default_interpreter_mean"),
                "max_static_adult_iso_disp": float(np.max(iso_vals)) if iso_vals else None,
                "adult_iso_eligible_count": int(
                    sum(1 for r in c_rows if r["static_adult_iso_status"] == "eligible")
                ),
                "active_stage_warper_count": int(
                    sum(1 for r in c_rows if r["is_active_stage_warper"])
                ),
                "active_2d_slow_tracker_count": int(
                    sum(1 for r in c_rows if r["is_active_2d_slow_tracker"])
                ),
                "multi_direction_taxis_240_count": int(
                    sum(1 for r in c_rows if r["is_multi_direction_taxis_240"])
                ),
                "visual_approach_25pct_count": int(
                    sum(1 for r in c_rows if r["visual_approach_25pct"])
                ),
                "overshoot_any_count": int(
                    sum(1 for r in c_rows if r["overshoot_any"])
                ),
                "summary_label_counts": dict(
                    Counter(str(r["summary_label"]) for r in c_rows)
                ),
                "mean_champion_cells": _mean_opt("champion_cells"),
                "mean_champion_hinges": _mean_opt("champion_hinges"),
                "total_ineligible": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
            }

        planned = prod_tpl.population_size * (prod_tpl.generations + 1)
        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": bool(
                prod_tpl.approved_budget
                and pilot_manifest.get("approved_budget")
                and prod_manifest.get("approved_budget")
            ),
            "trials": len(per_trial),
            "pilot_trials": int(pilot_manifest["completed_trials"]),
            "production_trials": int(prod_manifest["completed_trials"]),
            "seeds": list(ALL_SEEDS),
            "pilot_gate_verified": True,
            "pilot_suite_sha256_verified": True,
            "pilot_prod_provenance_matched": True,
            "core_sources_unchanged": True,
            "initial_populations_match": True,
            "champion_replays_verified": len(replay_records),
            "champion_replay_matches": (
                all(bool(r["matched"]) for r in replay_records) if verify_replays else None
            ),
            "champion_replays": replay_records,
            "candidate_rollouts": len(per_trial) * planned,
            "restored_genotypes": restored_genotypes,
            "pilot_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"]),
            "prod_suite_elapsed_seconds": float(prod_manifest["elapsed_seconds"]),
            "total_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"])
            + float(prod_manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "best_stage_warp_gif": w_meta,
            "best_slow_orbit_gif": o_meta,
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--part-a-only",
        action="store_true",
        help="Run ONLY Part A early gate + PNG + 2-panel GIF into --run-root.",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Run Part A + seed 0 x 3 conditions into pilot_suite/ and write operational pilot_gate.json.",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Verify pilot_gate + seed-0 SHA-256s, run seeds 1..2 into prod_suite/, and run unified analysis.",
    )
    mode.add_argument(
        "--analyze-only",
        action="store_true",
        help="Load 0->pilot_suite and 1,2->prod_suite, verify integrity & replays, and render plots/GIFs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of trial worker processes (default: 6).",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=7200.0,
        help="Cooperative suite-wide deadline in seconds (default: 7200.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=900.0,
        help="Cooperative comparison/replay/plotting deadline in seconds (default: 900.0).",
    )
    args = parser.parse_args(argv)

    if args.part_a_only:
        part_a = run_part_a_diagnostics(args.run_root)
        print(
            json.dumps(
                {
                    "all_passed": part_a["all_passed"],
                    "stage_warp_passed": part_a["stage_warp_3leg"]["passed"],
                    "stage_warp_checks": part_a["stage_warp_3leg"]["checks"],
                    "stage_warp_mean": part_a["stage_warp_3leg"]["mean_segment_score"],
                    "stage_warp_min": part_a["stage_warp_3leg"]["min_segment_score"],
                    "stage_warp_gain_nw": part_a["stage_warp_warp_gain_over_no_warp"],
                    "stage_warp_inv": part_a["stage_warp_grad_inv"]["mean_segment_score"],
                    "stage_warp_abl": part_a["stage_warp_field_ablated"]["mean_segment_score"],
                    "stage_warp_iso_status": part_a["stage_warp_adult_iso"]["status"],
                    "stage_warp_iso_reason": part_a["stage_warp_adult_iso"]["reason"],
                    "stage_warp_iso_max_disp": part_a["stage_warp_adult_iso"]["max_com_displacement"],
                    "slow_orbit_passed": part_a["slow_orbit_chase"]["passed"],
                    "slow_orbit_checks": part_a["slow_orbit_chase"]["checks"],
                    "slow_orbit_mean": part_a["slow_orbit_chase"]["mean_segment_score"],
                    "slow_orbit_min": part_a["slow_orbit_chase"]["min_segment_score"],
                    "slow_orbit_gain_fs": part_a["slow_orbit_gain_over_fixed_start"],
                    "slow_orbit_gain_fm": part_a["slow_orbit_gain_over_fixed_mid"],
                    "slow_orbit_ep_red": part_a["slow_orbit_chase"]["mean_episode_dist_reduction_frac"],
                    "slow_orbit_inv": part_a["slow_orbit_grad_inv"]["mean_segment_score"],
                    "slow_orbit_abl": part_a["slow_orbit_field_ablated"]["mean_segment_score"],
                    "slow_orbit_iso_max_disp": part_a["slow_orbit_adult_iso"]["max_com_displacement"],
                    "static_passed": part_a["static_long_control"]["passed"],
                    "static_checks": part_a["static_long_control"]["checks"],
                    "static_mean": part_a["static_long_control"]["mean_segment_score"],
                    "static_min": part_a["static_long_control"]["min_segment_score"],
                    "static_abl": part_a["static_field_ablated"]["mean_segment_score"],
                    "fast_path_timing": part_a["fast_path_timing"],
                    "positive_control_classification": part_a["positive_control_classification"],
                    "positive_control_static_adult_iso_status": part_a[
                        "positive_control_static_adult_iso_status"
                    ],
                    "positive_control_static_adult_iso_reason": part_a[
                        "positive_control_static_adult_iso_reason"
                    ],
                    "positive_control_min_hex_align": part_a[
                        "positive_control_min_hex_align"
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
        report = run_pilot_suite(
            args.run_root,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            sys.exit(1)
        return

    if args.production:
        summary = run_production_suite(
            args.run_root,
            out_dir=args.out_dir,
            max_workers=args.workers,
            suite_timeout_seconds=args.suite_timeout,
            compare_timeout_seconds=args.compare_timeout,
        )
    else:
        out_dir = args.run_root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_long_chase_suite(
            args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 9 long-horizon chase completed: {summary['trials']} trials "
        f"(pilot={summary['pilot_trials']}, prod={summary['production_trials']}), "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"total_suite_elapsed={summary['total_suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
