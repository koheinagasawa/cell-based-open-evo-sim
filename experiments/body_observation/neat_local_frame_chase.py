"""Strategy D Isolated-Arena Track Slice 10: Per-cell slot-0 body-local field gradient sensing & mean-fitness chase."""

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
import matplotlib.pyplot as plt  # noqa: E402

from experiments.body_observation import neat_long_horizon_chase as nlc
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
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BendingOrganismWorld,
)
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
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.physics.inertial import (
    AngularHinge,
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
)

FieldFrame = Literal["world", "body_local"]
LocalFrameCondition = Literal[
    "local_stage_warp",
    "local_slow_orbit",
    "world_stage_warp_control",
]
LOCAL_CONDITIONS: tuple[LocalFrameCondition, ...] = (
    "local_stage_warp",
    "local_slow_orbit",
    "world_stage_warp_control",
)
LOCAL_CONDITION_SPECS: dict[LocalFrameCondition, tuple[nlc.ChaseCondition, FieldFrame]] = {
    "local_stage_warp": ("stage_warp_3leg", "body_local"),
    "local_slow_orbit": ("slow_orbit_chase", "body_local"),
    "world_stage_warp_control": ("stage_warp_3leg", "world"),
}
PILOT_SEEDS: tuple[int, ...] = (0,)
PRODUCTION_REMAINING_SEEDS: tuple[int, ...] = (1, 2)
ALL_SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first",)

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
# Cooperative-Mixin Arena World (Preserves _TaxisArenaWorld & step_many Fast-Path)
# ---------------------------------------------------------------------------


class _ForwardFieldFrame(BendingOrganismWorld):
    """Cooperative mixin injecting field_frame into BendingOrganismWorld.__init__."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, field_frame=self._requested_field_frame, **kwargs)


class _LocalFrameArenaWorld(nt._TaxisArenaWorld, _ForwardFieldFrame):
    """Isolated-arena taxis world forwarding opt-in field_frame without overriding solver hooks."""

    def __init__(
        self,
        *args,
        field_frame: FieldFrame = "world",
        **kwargs,
    ) -> None:
        self._requested_field_frame: FieldFrame = field_frame
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalFrameChaseConfig(nt.TaxisArenaConfig):
    local_condition: LocalFrameCondition = "local_stage_warp"
    episode_steps: int = 3 * nlc._DEFAULT_WARP_SEGMENT_LEN
    beacon_distance: float = nlc._DEFAULT_BEACON_DISTANCE
    field_sigma: float = nlc._DEFAULT_FIELD_SIGMA
    rollout_timeout_seconds: float = 90.0
    trial_timeout_seconds: float = 5400.0
    suite_timeout_seconds: float = 7200.0
    compare_timeout_seconds: float = 900.0
    override_segment_steps: int | None = None

    def __post_init__(self) -> None:
        if self.condition != "field_plus_signaling":
            raise ValueError(
                "LocalFrameChaseConfig requires condition == 'field_plus_signaling'; "
                "select the experimental condition via `local_condition`"
            )
        if (
            not isinstance(self.local_condition, str)
            or self.local_condition not in LOCAL_CONDITION_SPECS
        ):
            raise ValueError(f"local_condition must be one of {LOCAL_CONDITIONS}")
        if self.override_segment_steps is not None:
            if (
                not isinstance(self.override_segment_steps, Integral)
                or isinstance(self.override_segment_steps, bool)
                or int(self.override_segment_steps) < 2
            ):
                raise ValueError(
                    "override_segment_steps must be None or an integer >= 2"
                )
            object.__setattr__(
                self, "override_segment_steps", int(self.override_segment_steps)
            )

        derived_by_arm = {
            arm: nlc._derived_episode_steps_for_arm(arm, self.override_segment_steps)
            for arm in nlc.CHASE_CONDITIONS
        }
        allowed_incoming = set(derived_by_arm.values()) | {
            3 * nlc._DEFAULT_WARP_SEGMENT_LEN
        }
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

    @property
    def chase_arm(self) -> nlc.ChaseCondition:
        return LOCAL_CONDITION_SPECS[self.local_condition][0]

    @property
    def field_frame(self) -> FieldFrame:
        return LOCAL_CONDITION_SPECS[self.local_condition][1]

    def schedule_spec(
        self, arm: nlc.ChaseCondition | None = None
    ) -> tuple[nlc.EpisodeScheduleSpec, ...]:
        return nlc.SCHEDULE_SPECS[self.chase_arm if arm is None else arm]

    def effective_segment_len(self, arm: nlc.ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        return nlc._derived_segment_len(
            nlc.SCHEDULE_SPECS[target][0], self.override_segment_steps
        )

    def effective_episode_steps(self, arm: nlc.ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        return nlc._derived_episode_steps_for_arm(target, self.override_segment_steps)

    def total_control_intervals(self, arm: nlc.ChaseCondition | None = None) -> int:
        target = self.chase_arm if arm is None else arm
        specs = nlc.SCHEDULE_SPECS[target]
        return self.settle_until_interval + sum(
            ep.num_segments * nlc._derived_segment_len(ep, self.override_segment_steps)
            for ep in specs
        )

    @property
    def approved_budget(self) -> bool:
        return _matches_approved_evolution_budget(self)


def _matches_approved_evolution_budget(cfg: LocalFrameChaseConfig) -> bool:
    if cfg.override_segment_steps is not None:
        return False
    ref = replace(
        LocalFrameChaseConfig(),
        seed=cfg.seed,
        local_condition=cfg.local_condition,
        trial_timeout_seconds=cfg.trial_timeout_seconds,
        suite_timeout_seconds=cfg.suite_timeout_seconds,
        compare_timeout_seconds=cfg.compare_timeout_seconds,
    )
    return cfg == ref


def _template_parity_key(cfg: LocalFrameChaseConfig) -> LocalFrameChaseConfig:
    return replace(
        cfg,
        seed=0,
        local_condition="local_stage_warp",
        trial_timeout_seconds=5400.0,
        suite_timeout_seconds=7200.0,
        compare_timeout_seconds=900.0,
    )


def _local_frame_config_from_dict(
    data: Mapping[str, object]
) -> LocalFrameChaseConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return LocalFrameChaseConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


# ---------------------------------------------------------------------------
# Owned Local-Frame Adult Clone, Episode Runner, Schedule & Static-8Dir Arms
# ---------------------------------------------------------------------------


def _rot90_vec(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    return np.array([-float(arr[1]), float(arr[0])], dtype=np.float64)


def _rotate_adult_snapshot_90deg(
    source_snapshot: Mapping[str, object]
) -> dict[str, object]:
    """Rotate ONLY physical cell positions +90 deg; keep development_position & state unchanged."""
    rotated = dict(source_snapshot)
    rot_cells = []
    for cell_rec in source_snapshot["cells"]:  # type: ignore[index]
        c_copy = dict(cell_rec)
        pos = cell_rec["position"]
        c_copy["position"] = [-float(pos[1]), float(pos[0])]
        rot_cells.append(c_copy)
    rotated["cells"] = rot_cells
    return rotated


def _clone_local_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    config: LocalFrameChaseConfig,
    *,
    field_frame: FieldFrame,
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
) -> _LocalFrameArenaWorld:
    """Clone settled homogeneous adult at zero velocity while strictly forwarding field_frame."""
    eff_sigma = config.field_sigma if field_sigma is None else float(field_sigma)
    adult = _LocalFrameArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=drive_off,
        max_cells=physics_config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=True,
        axial_only=axial_only,
        field_sensing=field_sensing,
        field_sigma=eff_sigma,
        field_source=None,
        zero_field_inputs=zero_field_inputs,
        invert_field_gradient=invert_field_gradient,
        field_frame=field_frame,
        bond_signaling=bond_signaling,
        zero_bond_signals=zero_bond_signals,
        growth_until_interval=config.growth_until_interval,
        frozen_contraction_commands=frozen_contraction_commands,
        frozen_bend_commands=frozen_bend_commands,
    )
    if adult.field_frame != field_frame:
        raise RuntimeError(
            f"cloned adult field_frame mismatch: {adult.field_frame!r} != {field_frame!r}"
        )
    adult._recorded_cell_profiles.clear()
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
            profile=0,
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


def _run_local_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    *,
    episode_id: str,
    steps: int,
    sense_at: Callable[[int], np.ndarray],
    score_at: Callable[[int], np.ndarray],
    metric_kind: Literal["endpoint", "time_avg", "cum_dir_progress"],
    config: LocalFrameChaseConfig,
    field_frame: FieldFrame,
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
    on_world_created: Callable[[_LocalFrameArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run one 0-based episode on _LocalFrameArenaWorld with runtime field_frame verification."""
    world = _clone_local_adult_at_rest(
        cppn,
        adult_snap,
        config,
        field_frame=field_frame,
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
    if world.field_frame != field_frame:
        raise RuntimeError(
            f"episode world field_frame mismatch: {world.field_frame!r} != {field_frame!r}"
        )
    if on_world_created is not None:
        on_world_created(world)

    observed_frame = world.field_frame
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
                "observed_field_frame": observed_frame,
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
        "observed_field_frame": observed_frame,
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


def _run_local_schedule_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    specs: Sequence[nlc.EpisodeScheduleSpec],
    config: LocalFrameChaseConfig,
    *,
    field_frame: FieldFrame,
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
    rotate_90deg: bool = False,
    on_world_created: Callable[[_LocalFrameArenaWorld], None] | None = None,
) -> dict[str, object]:
    """Run all episodes of a schedule arm strictly on _LocalFrameArenaWorld(field_frame=...)."""
    interval_s = float(nlc._CONTROL_INTERVAL_PHYSICS_SUBSTEPS) * float(physics_config.dt)
    eff_snap = _rotate_adult_snapshot_90deg(adult_snap) if rotate_90deg else adult_snap
    eff_origin = _rot90_vec(com_origin) if rotate_90deg else np.asarray(com_origin, dtype=np.float64)

    episodes: dict[str, dict[str, object]] = {}
    failed_episodes: list[str] = []
    failed_reasons: list[str] = []
    all_segments: list[dict[str, object]] = []
    all_seg_scores: list[float] = []
    ep_dist_reds: list[float] = []
    com_traces: list[object] = []
    observed_frames: set[str] = set()

    for idx, ep_spec in enumerate(specs):
        eff_seg_len = nlc._derived_segment_len(ep_spec, config.override_segment_steps)
        eff_steps = ep_spec.num_segments * eff_seg_len
        base_sense_fn, base_score_fn = nlc._sense_fn_for_spec(
            ep_spec, com_origin, config.beacon_distance, eff_steps, sense_mode
        )
        if rotate_90deg:
            sense_fn = lambda i, fn=base_sense_fn: _rot90_vec(fn(i))
            score_fn = lambda i, fn=base_score_fn: _rot90_vec(fn(i))
        else:
            sense_fn, score_fn = base_sense_fn, base_score_fn

        ep = _run_local_episode(
            cppn,
            eff_snap,
            episode_id=ep_spec.episode_id,
            steps=eff_steps,
            sense_at=sense_fn,
            score_at=score_fn,
            metric_kind="cum_dir_progress",
            config=config,
            field_frame=field_frame,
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
            on_world_created=on_world_created,
        )
        observed_frames.add(str(ep["observed_field_frame"]))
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
        segs = nlc.score_segments_from_com_trace(
            trace,  # type: ignore[arg-type]
            eff_origin,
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

    if observed_frames != {field_frame}:
        raise RuntimeError(
            f"schedule arm observed_field_frames {observed_frames!r} != {{{field_frame!r}}}"
        )

    if failed_episodes:
        return {
            "status": "ineligible",
            "reason": failed_reasons[0],
            "observed_field_frame": field_frame,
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
        all(tr == com_traces[0] for tr in com_traces[1:])
        if len(com_traces) >= 2
        else True
    )
    return {
        "status": "eligible",
        "reason": None,
        "observed_field_frame": field_frame,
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


def _run_local_static_8dir_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    config: LocalFrameChaseConfig,
    *,
    field_frame: FieldFrame,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
) -> dict[str, object]:
    """Run all 8 static angles (6 hex + 90/270 deg) under the specified field_frame."""
    specs = tuple(
        nlc._make_static_spec(f"{int(round(ang))}", ang)
        for ang in nlc.STATIC_8DIR_ANGLES_DEG
    )
    arm = _run_local_schedule_arm(
        cppn,
        adult_snap,
        com_origin,
        specs,
        config,
        field_frame=field_frame,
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
    all_8 = [float(eps[f"{int(round(a))}"]["score"]) for a in nlc.STATIC_8DIR_ANGLES_DEG]  # type: ignore[index]
    hex_6 = [float(eps[f"{int(round(a))}"]["score"]) for a in nlc.STATIC_HEX_6DIR_ANGLES_DEG]  # type: ignore[index]
    hex_6_aligns = [
        float(eps[f"{int(round(a))}"]["alignment"])  # type: ignore[index]
        for a in nlc.STATIC_HEX_6DIR_ANGLES_DEG
    ]
    tr_3 = [float(eps[f"{int(round(a))}"]["score"]) for a in nlc.STATIC_TRAIN_3DIR_ANGLES_DEG]  # type: ignore[index]
    ho_3 = [float(eps[f"{int(round(a))}"]["score"]) for a in nlc.STATIC_HELDOUT_3DIR_ANGLES_DEG]  # type: ignore[index]
    tr_reds = [
        float(eps[f"{int(round(a))}"]["episode_dist_reduction_frac"])  # type: ignore[index]
        for a in nlc.STATIC_TRAIN_3DIR_ANGLES_DEG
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


def evaluate_local_frame_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: LocalFrameChaseConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
    schedule_override: nlc.ChaseCondition | None = None,
) -> dict[str, object]:
    """Evaluate one Slice 10 candidate strictly using training_score = mean(segment_scores)."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    if not isinstance(config, LocalFrameChaseConfig):
        raise ValueError("config must be a LocalFrameChaseConfig")
    if schedule_override is not None and schedule_override not in nlc.SCHEDULE_SPECS:
        raise ValueError(f"unsupported schedule_override: {schedule_override!r}")

    eff_schedule_arm = (
        config.chase_arm if schedule_override is None else schedule_override
    )
    eff_frame = config.field_frame
    eff_ep_steps = config.effective_episode_steps(eff_schedule_arm)
    specs = nlc.SCHEDULE_SPECS[eff_schedule_arm]
    ep_order = [s.episode_id for s in specs]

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
    dev_world = _LocalFrameArenaWorld(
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
        field_frame=eff_frame,
        bond_signaling=flags["bond_signaling"],
        zero_bond_signals=flags["zero_bond_signals"],
        growth_until_interval=config.growth_until_interval,
    )
    if dev_world.field_frame != eff_frame:
        raise RuntimeError(
            f"prefix dev_world field_frame mismatch: {dev_world.field_frame!r} != {eff_frame!r}"
        )
    observed_frame = dev_world.field_frame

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
                "observed_field_frame": observed_frame,
                "schedule_arm": eff_schedule_arm,
                "episode_ids": ep_order,
                "episode_steps": int(eff_ep_steps),
                "failed_stage": "prefix",
                "failed_episodes": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "training_score": None,
                "mean_segment_score": None,
                "min_segment_score": None,
                "balanced_segment_score": None,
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

    arm_res = _run_local_schedule_arm(
        cppn,
        adult_snap,
        com55,
        specs,
        config,
        field_frame=eff_frame,
        slot_genome=slot_genome,
        physics_config=phys,
        mono_deadline=mono_deadline,
        zero_field_inputs=flags["zero_field_inputs"],
        zero_bond_signals=flags["zero_bond_signals"],
        record_waveforms_first=True,
    )
    if arm_res["observed_field_frame"] != observed_frame:
        raise RuntimeError(
            f"arm observed_field_frame mismatch: {arm_res['observed_field_frame']!r} != {observed_frame!r}"
        )

    ep_map = arm_res["episodes"]
    assert isinstance(ep_map, Mapping)
    for key in ep_order:
        max_bond_len = max(max_bond_len, float(ep_map[key]["max_bond_length"]))  # type: ignore[arg-type]
    ep_scores = {key: ep_map[key]["score"] for key in ep_order}

    if arm_res["status"] != "eligible":
        return {
            "status": "ineligible",
            "reason": str(arm_res["reason"]),
            "observed_field_frame": observed_frame,
            "schedule_arm": eff_schedule_arm,
            "episode_ids": ep_order,
            "episode_steps": int(eff_ep_steps),
            "failed_stage": "episode",
            "failed_episodes": list(arm_res["failed_episodes"]),  # type: ignore[arg-type]
            "failed_reasons": list(arm_res["failed_reasons"]),  # type: ignore[arg-type]
            "completed_prefix_intervals": int(prefix_steps),
            "training_score": None,
            "mean_segment_score": None,
            "min_segment_score": None,
            "balanced_segment_score": None,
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

    # Slice 10 approved fitness: strictly mean(segment_scores), NO min penalty!
    mean_score = float(arm_res["mean_segment_score"])  # type: ignore[arg-type]
    return {
        "status": "eligible",
        "reason": None,
        "observed_field_frame": observed_frame,
        "schedule_arm": eff_schedule_arm,
        "episode_ids": ep_order,
        "episode_steps": int(eff_ep_steps),
        "failed_stage": None,
        "failed_episodes": [],
        "failed_reasons": [],
        "completed_prefix_intervals": int(prefix_steps),
        "training_score": mean_score,
        "mean_segment_score": mean_score,
        "min_segment_score": float(arm_res["min_segment_score"]),  # type: ignore[arg-type]
        "balanced_segment_score": float(arm_res["balanced_segment_score"]),  # type: ignore[arg-type]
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


def run_local_frame_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: LocalFrameChaseConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Run the Slice 9 declarative 20-arm unified champion battery under config.field_frame."""
    cppn = genome.to_cppn()
    eff_frame = config.field_frame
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

    dev_world = _LocalFrameArenaWorld(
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
        field_frame=eff_frame,
        bond_signaling=True,
        zero_bond_signals=flags["zero_bond_signals"],
        growth_until_interval=config.growth_until_interval,
    )
    if dev_world.field_frame != eff_frame:
        raise RuntimeError(
            f"battery dev_world field_frame mismatch: {dev_world.field_frame!r} != {eff_frame!r}"
        )
    observed_frame = dev_world.field_frame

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
    for arm_spec in nlc.BATTERY_ARM_SPECS:
        if arm_spec.kind == "static_8dir":
            arms_out[arm_spec.name] = _run_local_static_8dir_arm(
                cppn,
                adult_snap,
                com55,
                config,
                field_frame=eff_frame,
                slot_genome=slot_genome,
                physics_config=base_phys,
                mono_deadline=_mono_dl(),
            )
        elif arm_spec.kind == "dev_default_interpreter":
            arms_out[arm_spec.name] = evaluate_local_frame_candidate(
                genome,
                InterpreterGenome.default(),
                config,
                deadline=deadline,
                schedule_override="static_long_control",
            )
        elif arm_spec.kind == "schedule":
            if arm_spec.axial_only and not has_hinges:
                arms_out[arm_spec.name] = {
                    "status": "not_applicable",
                    "reason": "zero_hinges",
                    "observed_field_frame": observed_frame,
                    "mean_segment_score": None,
                    "min_segment_score": None,
                }
                continue
            assert arm_spec.schedule_key is not None
            arms_out[arm_spec.name] = _run_local_schedule_arm(
                cppn,
                adult_snap,
                com55,
                nlc._BATTERY_SCHEDULES[arm_spec.schedule_key],
                config,
                field_frame=eff_frame,
                slot_genome=slot_genome,
                physics_config=iso_phys if arm_spec.use_iso_physics else base_phys,
                mono_deadline=_mono_dl(),
                sense_mode=arm_spec.sense_mode,
                drive_off=arm_spec.drive_off,
                axial_only=arm_spec.axial_only,
                zero_field_inputs=arm_spec.zero_field_inputs,
                invert_field_gradient=arm_spec.invert_field_gradient,
                zero_bond_signals=arm_spec.zero_bond_signals,
                frozen_contraction_commands=(
                    frozen_c if arm_spec.use_frozen_drive else None
                ),
                frozen_bend_commands=frozen_b if arm_spec.use_frozen_drive else None,
                record_frames=arm_spec.record_frames,
                frame_stride=frame_stride,
            )
        else:
            raise ValueError(f"unsupported BatteryArmSpec.kind: {arm_spec.kind!r}")

        arm_obs = arms_out[arm_spec.name].get("observed_field_frame")
        if arm_obs != observed_frame:
            raise RuntimeError(
                f"battery arm {arm_spec.name} observed_field_frame {arm_obs!r} != {observed_frame!r}"
            )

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
        "local_condition": config.local_condition,
        "chase_arm": config.chase_arm,
        "field_frame": eff_frame,
        "observed_field_frame": observed_frame,
        "training_score_formula": "mean_segment_score",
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
    cls_doc = nlc.classify_long_chase_champion(battery)
    battery["classification"] = cls_doc
    battery.update(cls_doc)
    return battery


# ---------------------------------------------------------------------------
# Fast-Path Timing Probe (BOTH body_local and world; ZERO monkeypatching!)
# ---------------------------------------------------------------------------


def _measure_single_frame_fast_path(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: LocalFrameChaseConfig,
    *,
    field_frame: FieldFrame,
    deadline: float | None = None,
) -> dict[str, object]:
    cond: LocalFrameCondition = (
        "local_stage_warp" if field_frame == "body_local" else "world_stage_warp_control"
    )
    cfg = replace(config, local_condition=cond)
    phys = nt.build_taxis_physics_config(cfg)
    mono_dl = (
        time.monotonic() + cfg.rollout_timeout_seconds
        if deadline is None
        else time.monotonic()
        + min(cfg.rollout_timeout_seconds, cppn_runner._remaining(deadline))
    )

    t0 = time.perf_counter()
    dev_world = _LocalFrameArenaWorld(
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
        field_frame=field_frame,
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=mono_dl)
    prefix_fast = int(dev_world._fast_physics_intervals)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    final_cells = len(dev_world.cells)

    captured_worlds: list[_LocalFrameArenaWorld] = []
    arm_res = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame=field_frame,
        slot_genome=slot_genome,
        physics_config=phys,
        mono_deadline=mono_dl,
        on_world_created=captured_worlds.append,
    )
    elapsed = time.perf_counter() - t0

    ep_fast = [int(w._fast_physics_intervals) for w in captured_worlds]
    ep_frames = [w.field_frame for w in captured_worlds]
    expected_ep_steps = [cfg.effective_episode_steps("stage_warp_3leg")] * len(
        nlc.SCHEDULE_SPECS["stage_warp_3leg"]
    )
    total_intervals = cfg.total_control_intervals("stage_warp_3leg")
    sec_per_interval = elapsed / float(total_intervals)
    planned_evals = cfg.population_size * (cfg.generations + 1)
    optimistic_trial_s = elapsed * float(planned_evals)
    pessimistic_6w_trial_s = optimistic_trial_s * nlc._CONTENTION_FACTOR
    all_fast = (
        arm_res["status"] == "eligible"
        and dev_world.field_frame == field_frame
        and all(f == field_frame for f in ep_frames)
        and prefix_fast == cfg.settle_until_interval
        and ep_fast == expected_ep_steps
    )
    return {
        "field_frame": field_frame,
        "observed_field_frame": dev_world.field_frame,
        "episode_observed_field_frames": ep_frames,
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
        "contention_factor": nlc._CONTENTION_FACTOR,
        "pessimistic_6worker_trial_seconds": float(pessimistic_6w_trial_s),
        "pessimistic_6worker_trial_minutes": float(pessimistic_6w_trial_s / 60.0),
    }


def measure_local_fast_path_and_timing(
    cppn: CPPNGenome,
    slot_genome: InterpreterGenome,
    config: LocalFrameChaseConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Measure step_many fast-path counters and sec/cand for BOTH body_local and world."""
    local_res = _measure_single_frame_fast_path(
        cppn, slot_genome, config, field_frame="body_local", deadline=deadline
    )
    world_res = _measure_single_frame_fast_path(
        cppn, slot_genome, config, field_frame="world", deadline=deadline
    )
    return {
        "body_local": local_res,
        "world": world_res,
        "local_to_world_elapsed_ratio": float(
            local_res["single_candidate_elapsed_seconds"]  # type: ignore[arg-type]
        )
        / max(float(world_res["single_candidate_elapsed_seconds"]), 1e-12),  # type: ignore[arg-type]
        "all_intervals_fast_path": bool(
            local_res["all_intervals_fast_path"] and world_res["all_intervals_fast_path"]
        ),
    }


# ---------------------------------------------------------------------------
# Part A: Fixed Body-Local Swimmer CPPN (ZERO inputs 6..13 edges, ZERO cross/dot gaussians)
# ---------------------------------------------------------------------------


def _part_a_body_local_swimmer_cppn() -> CPPNGenome:
    """5-cell body-local swimmer: ZERO edges from inputs 6..13, ZERO cross/dot gaussian nodes.

    Wires input 19 (g_par) directly to the bidirectional wave-direction gate (node 55),
    input 20 (g_perp) directly to bend output 36, and input 20 x active wave to contraction 32.
    """
    n_cells = 5
    theta = 0.65
    r = 1.25
    ct, st = math.cos(theta), math.sin(theta)
    nodes = (
        NodeGene(25, "tanh", 0.10),       # state[0] oscillator
        NodeGene(26, "tanh", 0.0),        # state[1] oscillator
        NodeGene(27, "tanh", 0.0),        # state[2] bonded-neighbor traveling-wave relay
        NodeGene(28, "tanh", 5.0),        # state[3] age >= 1 flag (prevents re-budding)
        NodeGene(29, "identity", 0.0),    # bud_gate
        NodeGene(30, "identity", 1.0),    # bud_dx (+x)
        NodeGene(31, "identity", 0.0),    # bud_dy
        NodeGene(32, "identity", 0.0),    # contraction (lateral steering coupling)
        NodeGene(33, "identity", 1.0),    # logit P0
        NodeGene(34, "identity", 0.0),    # logit P1
        NodeGene(35, "identity", 0.0),    # logit P2
        NodeGene(36, "tanh", 0.0),        # bend (relayed wave + direct g_perp steering)
        # Growth length stop & endpoint indicators
        NodeGene(37, "tanh", 6.0 * (n_cells - 1.5)),
        NodeGene(38, "gaussian", 0.0),                  # head (dev_x == 0)
        NodeGene(49, "gaussian", -4.0 * (n_cells - 1)), # tail (dev_x == n_cells - 1)
        # Bidirectional wave-direction gate driven directly by input 19 (g_par)
        NodeGene(55, "tanh", 0.0),
        NodeGene(56, "tanh", -6.0),
        NodeGene(57, "tanh", 6.0),
        NodeGene(58, "tanh", -6.0),
        NodeGene(59, "tanh", 6.0),
        NodeGene(60, "identity", 0.0),    # active upstream neighbor signal (sig0 or sig1)
        # Endpoint pacemaker injection vs interior cell relay into state[2]
        NodeGene(61, "tanh", -6.0),
        NodeGene(62, "tanh", 6.0),
        NodeGene(63, "tanh", 0.0),
        NodeGene(64, "tanh", 0.0),
        # Lateral steering contraction coupling: (-g_perp) * active_sig -> output 32
        NodeGene(66, "gaussian", 0.0),
        NodeGene(67, "gaussian", 0.0),
        NodeGene(68, "tanh", 0.0),
    )
    conns = (
        # 2D rotation oscillator
        ConnectionGene(2, 25, r * ct),
        ConnectionGene(3, 25, -r * st),
        ConnectionGene(2, 26, r * st),
        ConnectionGene(3, 26, r * ct),
        # 5-cell linear chain development
        ConnectionGene(0, 37, -6.0),
        ConnectionGene(37, 29, 1.0),
        ConnectionGene(5, 29, -2.0),
        # Head/tail indicators
        ConnectionGene(0, 38, 4.0),
        ConnectionGene(0, 49, 4.0),
        # Direct body-local g_par (input 19) -> wave-direction gate (node 55)
        ConnectionGene(19, 55, 25.0),
        # Upstream neighbor signal selection (sig0 = input 21, sig1 = input 22)
        ConnectionGene(21, 56, 2.5),
        ConnectionGene(55, 56, 6.0),
        ConnectionGene(21, 57, 2.5),
        ConnectionGene(55, 57, -6.0),
        ConnectionGene(22, 58, 2.5),
        ConnectionGene(55, 58, -6.0),
        ConnectionGene(22, 59, 2.5),
        ConnectionGene(55, 59, 6.0),
        ConnectionGene(56, 60, 0.5),
        ConnectionGene(57, 60, 0.5),
        ConnectionGene(58, 60, 0.5),
        ConnectionGene(59, 60, 0.5),
        # Endpoints inject oscillator; interior cells relay active_sig into state[2]
        ConnectionGene(2, 61, 4.0),
        ConnectionGene(38, 61, 6.0),
        ConnectionGene(49, 61, 6.0),
        ConnectionGene(2, 62, 4.0),
        ConnectionGene(38, 62, -6.0),
        ConnectionGene(49, 62, -6.0),
        ConnectionGene(61, 27, 2.5),
        ConnectionGene(62, 27, 2.5),
        ConnectionGene(60, 63, 2.5),
        ConnectionGene(38, 63, 6.0),
        ConnectionGene(49, 63, 6.0),
        ConnectionGene(60, 64, 2.5),
        ConnectionGene(38, 64, -6.0),
        ConnectionGene(49, 64, -6.0),
        ConnectionGene(63, 27, 1.5),
        ConnectionGene(64, 27, 1.5),
        # Direct body-local g_perp (input 20) -> bend output 36 + non-saturated wave (Option A1)
        ConnectionGene(60, 36, 1.30),
        ConnectionGene(20, 36, -0.85),
        # Lateral steering contraction coupling: (-0.90 * g_perp) * (0.65 * active_sig) -> output 32
        ConnectionGene(20, 66, -0.90),
        ConnectionGene(60, 66, -0.65),
        ConnectionGene(20, 67, -0.90),
        ConnectionGene(60, 67, 0.65),
        ConnectionGene(66, 68, 4.0),
        ConnectionGene(67, 68, -4.0),
        ConnectionGene(68, 32, 0.45),
    )
    return CPPNGenome(nt._INPUT_SIZE, nt._OUTPUT_SIZE, nodes, conns, nt._OUTPUT_IDS)


def _neat_from_cppn(cppn: CPPNGenome) -> NEATGenome:
    tracker = InnovationTracker(
        cppn.input_size,
        cppn.output_size,
        cppn.output_ids,
        initial_node_ids=[n.id for n in cppn.nodes],
    )
    return NEATGenome.from_cppn(cppn, tracker)


def _plot_part_a_local_chase_mechanism(
    path: Path, part_a: Mapping[str, object]
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8))
    ax_w, ax_o, ax_bar = axes
    origin = np.asarray(part_a["com_origin"], dtype=np.float64)
    radius = float(part_a["beacon_distance"])  # type: ignore[arg-type]

    # Panel 1: Stage-warp 3-leg COM trails (body_local)
    warp = part_a["stage_warp_3leg"]
    assert isinstance(warp, Mapping)
    w_cols = {"ep0_ccw": "tab:blue", "ep1_ccw": "tab:green"}
    for ep_spec in nlc.SCHEDULE_SPECS["stage_warp_3leg"]:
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
    ax_w.set_title("Body-Local Stage-Warp 3-Leg (360 steps, R=4.5, sigma=5.0)", fontsize=9.0)
    ax_w.legend(fontsize=7.2, loc="upper right")

    # Panel 2: Slow-orbit COM trails + arcs (body_local)
    orb = part_a["slow_orbit_chase"]
    assert isinstance(orb, Mapping)
    o_cols = {"ep0_ccw": "tab:orange", "ep1_ccw": "tab:purple"}
    for ep_spec in nlc.SCHEDULE_SPECS["slow_orbit_chase"]:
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
            math.radians(
                float((ep_spec.orbit_start_deg or 0.0) + (ep_spec.orbit_sweep_deg or 0.0))
            ),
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
    ax_o.set_title("Body-Local Slow-Orbit Chase (360 steps, 0.25 deg/step)", fontsize=9.0)
    ax_o.legend(fontsize=7.2, loc="upper right")

    # Panel 3: Part A gate bars including 90-deg rotation invariance contrast
    rot90 = part_a["rotation_90deg_invariance"]
    assert isinstance(rot90, Mapping)
    bar_items = (
        ("Warp\nmean\n>=0.30", part_a["stage_warp_3leg"]["mean_segment_score"], "tab:blue"),  # type: ignore[index]
        ("Warp\nmin\n>=0.10", part_a["stage_warp_3leg"]["min_segment_score"], "steelblue"),  # type: ignore[index]
        ("Warp\ngain\n>=0.30", part_a["stage_warp_warp_gain_over_no_warp"], "tab:cyan"),
        ("Warp\ninv\n<=-0.2", part_a["stage_warp_grad_inv"]["mean_segment_score"], "crimson"),  # type: ignore[index]
        ("Orbit\nmean\n>=0.60", part_a["slow_orbit_chase"]["mean_segment_score"], "tab:orange"),  # type: ignore[index]
        ("Orbit\nmin\n>=0.45", part_a["slow_orbit_chase"]["min_segment_score"], "darkorange"),  # type: ignore[index]
        ("Orbit\ng_fs\n>=0.10", part_a["slow_orbit_gain_over_fixed_start"], "tab:purple"),
        ("Orbit\ng_mid\n(desc)", part_a["slow_orbit_gain_over_fixed_mid"], "mediumpurple"),
        ("Orbit\nred\n>=0.25", part_a["slow_orbit_chase"]["mean_episode_dist_reduction_frac"], "tab:green"),  # type: ignore[index]
        ("Orbit\ninv\n<=-0.4", part_a["slow_orbit_grad_inv"]["mean_segment_score"], "firebrick"),  # type: ignore[index]
        ("Static\nmean\n>=0.70", part_a["static_long_control"]["mean_segment_score"], "teal"),  # type: ignore[index]
        ("Rot90\nlocal\n<=1e-6", rot90["body_local_max_abs_score_diff"], "seagreen"),
        ("Rot90\nworld\n>=0.15", rot90["world_max_abs_score_diff"], "darkmagenta"),
    )
    labels = [x[0] for x in bar_items]
    raw_vals = [x[1] for x in bar_items]
    vals = [0.0 if v is None else float(v) for v in raw_vals]  # type: ignore[arg-type]
    cols = [x[2] for x in bar_items]
    xi = np.arange(len(labels))
    ax_bar.bar(xi, vals, color=cols, width=0.64)
    y_span = max(max(abs(v) for v in vals), 0.6)
    for x_p, raw_v, val in zip(xi, raw_vals, vals):
        lbl = (
            "FAIL"
            if raw_v is None
            else (f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.2f}")
        )
        va = "bottom" if val >= 0.0 else "top"
        dy = 0.03 * y_span if val >= 0.0 else -0.03 * y_span
        ax_bar.text(float(x_p), val + dy, lbl, ha="center", va=va, fontsize=6.0)
    ax_bar.axhline(0.0, color="black", linewidth=0.9)
    ax_bar.set_ylim(-1.22 * y_span, 1.22 * y_span)
    ax_bar.set_xticks(xi, labels, fontsize=6.0)
    ax_bar.set_ylabel("Segment score / frac / |rot diff|")
    ax_bar.set_title(
        f"Part A Body-Local Gate (0 relpos edges): all_passed={part_a['all_passed']}",
        fontsize=9.0,
    )
    ax_bar.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 10 Part A: Body-Local Gradient Sensing Mechanism & 90-deg Rotation Gate",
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
    config: LocalFrameChaseConfig | None = None,
) -> dict[str, object]:
    """Run Slice 10 Early Part A Gate (ZERO edges from inputs 6..13 + 90-deg rotation test)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = LocalFrameChaseConfig(local_condition="local_stage_warp") if config is None else replace(
        config, local_condition="local_stage_warp"
    )
    base_phys = nt.build_taxis_physics_config(cfg)
    iso_phys = nt.build_taxis_physics_config(
        cfg, bond_normal_drag=0.0, quadratic_drag=0.0
    )
    cppn = _part_a_body_local_swimmer_cppn()
    relpos_edges = [c for c in cppn.connections if 6 <= c.source <= 13]
    if relpos_edges:
        raise ValueError(
            f"Part A CPPN must have ZERO edges from inputs 6..13, found {relpos_edges}"
        )

    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + 300.0

    dev_world = _LocalFrameArenaWorld(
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
        field_frame="body_local",
        bond_signaling=True,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(cfg.settle_until_interval):
        dev_world.step(deadline=dl)
    snap55 = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = nt._morphology_metrics(dev_world)

    # 1. stage_warp_3leg (body_local)
    warp_live = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=3,
    )
    warp_no_warp = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="no_warp",
    )
    warp_inv = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    warp_abl = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    warp_iso = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["stage_warp_3leg"],
        cfg,
        field_frame="body_local",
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
        "min_ge_0_10": bool(
            warp_live["status"] == "eligible"
            and float(warp_live["min_segment_score"]) >= 0.10  # type: ignore[arg-type]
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

    # 2. slow_orbit_chase (body_local)
    orbit_live = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=3,
    )
    orbit_fs = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_start",
    )
    orbit_fm = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        sense_mode="fixed_mid",
    )
    orbit_inv = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    orbit_abl = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
    )
    orbit_iso = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["slow_orbit_chase"],
        cfg,
        field_frame="body_local",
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

    # 3. static_long_control (240 steps, body_local)
    static_live = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["static_long_control"],
        cfg,
        field_frame="body_local",
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
    )
    static_abl = _run_local_schedule_arm(
        cppn,
        snap55,
        com55,
        nlc.SCHEDULE_SPECS["static_long_control"],
        cfg,
        field_frame="body_local",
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

    # 4. 90-deg physical rotation invariance test (scoped STRICTLY to Part A zero-relpos CPPN):
    # Rotate ONLY physical positions & beacons +90 deg (development_position unchanged).
    # Compare orig vs rot across stage_warp, slow_orbit, and static_long_control.
    rot_local_diffs: list[float] = []
    rot_world_diffs: list[float] = []
    rot_details: dict[str, object] = {}
    rot_local_ok = True
    rot_world_ok = True
    orig_local_arms = {
        "stage_warp_3leg": warp_live,
        "slow_orbit_chase": orbit_live,
        "static_long_control": static_live,
    }
    for arm_name, orig_loc in orig_local_arms.items():
        arm_specs = nlc.SCHEDULE_SPECS[arm_name]  # type: ignore[index]
        rot_loc = _run_local_schedule_arm(
            cppn,
            snap55,
            com55,
            arm_specs,
            cfg,
            field_frame="body_local",
            slot_genome=default_slots,
            physics_config=base_phys,
            mono_deadline=dl,
            rotate_90deg=True,
        )
        orig_wld = _run_local_schedule_arm(
            cppn,
            snap55,
            com55,
            arm_specs,
            cfg,
            field_frame="world",
            slot_genome=default_slots,
            physics_config=base_phys,
            mono_deadline=dl,
            rotate_90deg=False,
        )
        rot_wld = _run_local_schedule_arm(
            cppn,
            snap55,
            com55,
            arm_specs,
            cfg,
            field_frame="world",
            slot_genome=default_slots,
            physics_config=base_phys,
            mono_deadline=dl,
            rotate_90deg=True,
        )
        loc_diff: float | None = None
        if orig_loc["status"] == "eligible" and rot_loc["status"] == "eligible":
            loc_diff = float(
                max(
                    abs(float(a) - float(b))
                    for a, b in zip(
                        orig_loc["all_segment_scores"],  # type: ignore[arg-type]
                        rot_loc["all_segment_scores"],  # type: ignore[arg-type]
                    )
                )
            )
            rot_local_diffs.append(loc_diff)
        else:
            rot_local_ok = False

        wld_diff: float | None = None
        if orig_wld["status"] == "eligible" and rot_wld["status"] == "eligible":
            wld_diff = float(
                max(
                    abs(float(a) - float(b))
                    for a, b in zip(
                        orig_wld["all_segment_scores"],  # type: ignore[arg-type]
                        rot_wld["all_segment_scores"],  # type: ignore[arg-type]
                    )
                )
            )
            rot_world_diffs.append(wld_diff)
        else:
            rot_world_ok = False

        rot_details[arm_name] = {
            "body_local_orig_scores": orig_loc["all_segment_scores"],
            "body_local_rot90_scores": rot_loc["all_segment_scores"],
            "body_local_max_abs_diff": loc_diff,
            "world_orig_status": orig_wld["status"],
            "world_rot90_status": rot_wld["status"],
            "world_orig_scores": orig_wld["all_segment_scores"],
            "world_rot90_scores": rot_wld["all_segment_scores"],
            "world_max_abs_diff": wld_diff,
        }

    max_local_rot_diff = max(rot_local_diffs) if (rot_local_ok and rot_local_diffs) else None
    max_world_rot_diff = max(rot_world_diffs) if (rot_world_ok and rot_world_diffs) else None
    rot90_checks = {
        "body_local_rot90_max_diff_le_1e_6": bool(
            max_local_rot_diff is not None and max_local_rot_diff <= 1e-6
        ),
        "world_rot90_breaks_invariance_ge_0_15": bool(
            max_world_rot_diff is not None and max_world_rot_diff >= 0.15
        ),
    }
    rotation_90deg = {
        "scope_note": (
            "90-deg rotation invariance holds STRICTLY for Part A (ZERO edges from world-frame "
            "inputs 6..13); NEVER claimed for evolved champions whose inputs 6..13 remain world-frame."
        ),
        "body_local_max_abs_score_diff": max_local_rot_diff,
        "world_max_abs_score_diff": max_world_rot_diff,
        "checks": rot90_checks,
        "passed": all(rot90_checks.values()),
        "per_arm": rot_details,
    }

    # 5. Fast-path timing probe for BOTH body_local and world
    fast_timing = measure_local_fast_path_and_timing(
        cppn, default_slots, cfg, deadline=dl
    )

    # 6. Positive-control unified 20-arm champion battery & classification (under body_local)
    pos_battery = run_local_frame_champion_battery(
        _neat_from_cppn(cppn), default_slots, cfg, deadline=dl, frame_stride=3
    )

    five_cells_ok = int(morph["final_cells"]) == 5
    all_passed = bool(
        five_cells_ok
        and warp_live["passed"]
        and orbit_live["passed"]
        and static_live["passed"]
        and rotation_90deg["passed"]
        and fast_timing["all_intervals_fast_path"]
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "five_cells_grown": five_cells_ok,
        "relpos_input_edges_count": len(relpos_edges),
        "part_a_cppn": (
            "_part_a_body_local_swimmer_cppn (Option A1 approved: ZERO edges from inputs 6..13; "
            "ZERO cross/dot gaussian nodes; direct 19->55=25.0, non-saturated 60->36=1.30, "
            "20->36=-0.85, contraction coupling 20->66/67=-0.90 -> 68->32=0.45; Part A stage_warp "
            "min >= 0.10 and slow_orbit_gain_over_fixed_mid descriptive while Part B unified "
            "classifier >0.15 / >0.03 remains 100% unchanged)"
        ),
        "field_frame": "body_local",
        "observed_field_frame": dev_world.field_frame,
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
        "rotation_90deg_invariance": rotation_90deg,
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
    _plot_part_a_local_chase_mechanism(out / "part_a_local_chase_mechanism.png", summary)
    nlc._save_2panel_chase_gif(
        out / "part_a_local_chase.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        panel_entries=(
            ("Stage-Warp ep0 (0->120->240 deg)", warp_live["episodes"]["ep0_ccw"]),  # type: ignore[index]
            ("Slow-Orbit ep0 (-45->+45 deg)", orbit_live["episodes"]["ep0_ccw"]),  # type: ignore[index]
        ),
        com_origin=com55.tolist(),
        beacon_distance=cfg.beacon_distance,
        label_prefix=(
            f"Slice 10 Part A Body-Local Swimmer "
            f"(warp={warp_live['mean_segment_score'] or 0.0:+.2f}, "
            f"orbit={orbit_live['mean_segment_score'] or 0.0:+.2f}, "
            f"passed={all_passed})"
        ),
        fps=6,
        keyframe_png_path=out / "part_a_local_chase_keyframe.png",
    )
    return summary


# ---------------------------------------------------------------------------
# Full Provenance & Metrics Writer
# ---------------------------------------------------------------------------


_EXTRA_PROVENANCE_PATHS: tuple[Path, ...] = (
    Path("experiments") / "body_observation" / "neat_local_frame_chase.py",
    Path("experiments") / "body_observation" / "neat_long_horizon_chase.py",
    Path("experiments") / "body_observation" / "neat_omnidirectional_taxis.py",
    Path("experiments") / "cppn_diagnostic" / "runner.py",
    Path("simulation") / "world.py",
    Path("simulation") / "agent.py",
    Path("simulation") / "cell.py",
    Path("simulation") / "policies.py",
)


def _local_frame_provenance(deadline: float) -> dict[str, object]:
    """Extend nt._provenance() with world/agent/cell/policies/runner/omni/long_chase/self."""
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


def _write_local_frame_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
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


# ---------------------------------------------------------------------------
# Bounded Trial Runner & Separate-Suite Executor
# ---------------------------------------------------------------------------


def run_local_frame_trial(
    config: LocalFrameChaseConfig, out_dir: str | Path
) -> Path:
    """Run one bounded Slice 10 trial (mean fitness) + unified 20-arm champion battery."""
    if not isinstance(config, LocalFrameChaseConfig):
        raise ValueError("config must be a LocalFrameChaseConfig")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + config.trial_timeout_seconds

    status: dict[str, object] = {
        "status": "running",
        "observed_field_frame": None,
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
    observed_frames: set[str] = set()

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
        config_doc: dict[str, object] = {
            "schema_version": 1,
            "definition_version": 1,
            "experiment": "neat_local_frame_chase_slice10",
            "config": asdict(config),
            "local_condition": config.local_condition,
            "chase_arm": config.chase_arm,
            "field_frame": config.field_frame,
            "observed_field_frame": None,
            "training_score_formula": "mean_segment_score",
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
                    * nlc._derived_segment_len(ep, config.override_segment_steps),
                    "eff_segment_len": nlc._derived_segment_len(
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
        }
        cppn_runner._write_json(out / "config.json", config_doc)
        cppn_runner._write_json(
            out / "provenance.json", _local_frame_provenance(deadline)
        )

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

                    eval_res = evaluate_local_frame_candidate(
                        genome, slot_genome, config, deadline=deadline
                    )
                    obs_f = str(eval_res["observed_field_frame"])
                    if obs_f != config.field_frame:
                        raise RuntimeError(
                            f"candidate {cid} observed_field_frame {obs_f!r} != {config.field_frame!r}"
                        )
                    observed_frames.add(obs_f)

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
                _write_local_frame_metrics(out, metrics)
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
                cppn_runner._write_json(
                    out / "generation_timings.json", generation_timings
                )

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
        battery = run_local_frame_champion_battery(
            best_overall_genome, best_overall_slots, config, deadline=deadline
        )
        observed_frames.add(str(battery["observed_field_frame"]))
        if observed_frames != {config.field_frame}:
            raise RuntimeError(
                f"trial observed_field_frames {observed_frames!r} != {{{config.field_frame!r}}}"
            )
        final_observed_frame = next(iter(observed_frames))

        battery["champion_id"] = best_overall_info["candidate_id"]
        battery["champion_generation"] = best_overall_info["generation"]
        battery["champion_slot"] = best_overall_info["slot"]
        battery["champion_training_score"] = best_overall_info["training_score"]
        battery["champion_genotype"] = best_overall_genome.to_dict()
        cppn_runner._write_json(out / "champion_battery.json", battery)

        # Persist verified runtime world.field_frame into config.json & status.json.
        config_doc["observed_field_frame"] = final_observed_frame
        cppn_runner._write_json(out / "config.json", config_doc)

        ab_elapsed = time.perf_counter() - ab_t0
        status["status"] = "completed"
        status["observed_field_frame"] = final_observed_frame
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


def execute_local_frame_suite(
    suite_dir: str | Path,
    *,
    seeds: Sequence[int],
    conditions: Sequence[LocalFrameCondition] = LOCAL_CONDITIONS,
    template: LocalFrameChaseConfig | None = None,
    suite_timeout_seconds: float | None = None,
    max_workers: int = 1,
    suite_role: Literal["pilot", "production"] = "pilot",
) -> Path:
    """Execute trials into a fresh suite directory with completed_trials=0 manifest."""
    seeds_t = nt._seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(LOCAL_CONDITIONS)
        and len(cond_tuple) == len(LOCAL_CONDITIONS),
        "conditions must be a permutation of LOCAL_CONDITIONS",
    )
    template = LocalFrameChaseConfig() if template is None else template
    if not isinstance(template, LocalFrameChaseConfig):
        raise ValueError("template must be a LocalFrameChaseConfig")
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
    total_trials = len(REPLICATES) * len(cond_tuple) * len(seeds_t)
    expected_role_seeds = (
        PILOT_SEEDS if suite_role == "pilot" else PRODUCTION_REMAINING_SEEDS
    )

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "suite_role": suite_role,
        "status": "running",
        "template": asdict(template),
        "seeds": list(seeds_t),
        "conditions": list(LOCAL_CONDITIONS),
        "execution_condition_order": list(cond_tuple),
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
        manifest["provenance"] = _local_frame_provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        tasks: list[SuiteTrialTask] = []
        for replicate in REPLICATES:
            for seed in seeds_t:
                for cond in cond_tuple:
                    out = root / replicate / cond / f"seed_{seed}"
                    tasks.append(
                        SuiteTrialTask(
                            label=str(out.relative_to(root)),
                            out_dir=out,
                            config=replace(template, seed=seed, local_condition=cond),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_local_frame_chase",
            worker_func="run_local_frame_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=eff_suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_local_frame_trial,  # type: ignore[arg-type]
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
# Loader, Replay Verifier, Pilot Gate, Production & Unified Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoadedLocalFrameTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path,
    expected_cfg: LocalFrameChaseConfig,
    suite_prov: Mapping[str, object],
) -> _LoadedLocalFrameTrial:
    status = _read_json(path / "status.json")
    planned = expected_cfg.population_size * (expected_cfg.generations + 1)
    _require(
        status["status"] == "completed"
        and status["observed_field_frame"] == expected_cfg.field_frame
        and status["failure"] is None
        and status["active_candidate"] is None
        and status["completed_evaluations"] == planned
        and status["last_completed_generation"] == expected_cfg.generations,
        f"{path}: incomplete trial, budget mismatch, or observed_field_frame mismatch",
    )
    cfg_doc = _read_json(path / "config.json")
    saved_cfg = _local_frame_config_from_dict(cfg_doc["config"])
    _require(
        cfg_doc["schema_version"] == 1
        and cfg_doc["experiment"] == "neat_local_frame_chase_slice10"
        and cfg_doc["local_condition"] == expected_cfg.local_condition
        and cfg_doc["chase_arm"] == expected_cfg.chase_arm
        and cfg_doc["field_frame"] == expected_cfg.field_frame
        and cfg_doc["observed_field_frame"] == expected_cfg.field_frame
        and cfg_doc["training_score_formula"] == "mean_segment_score"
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

    _require(
        battery.get("local_condition") == expected_cfg.local_condition
        and battery.get("chase_arm") == expected_cfg.chase_arm
        and battery.get("field_frame") == expected_cfg.field_frame
        and battery.get("observed_field_frame") == expected_cfg.field_frame
        and battery.get("training_score_formula") == "mean_segment_score",
        f"{path}: champion_battery field_frame / condition metadata mismatch",
    )
    for arm_name in nlc.ALL_BATTERY_ARM_NAMES:
        arm_doc = battery[arm_name]
        _require(
            arm_doc.get("observed_field_frame") == expected_cfg.field_frame,
            f"{path}: battery arm {arm_name} observed_field_frame mismatch",
        )
    dev_def = battery["dev_default_interpreter"]
    _require(
        dev_def.get("schedule_arm") == "static_long_control"
        and dev_def.get("episode_ids") == ["0", "120", "240"]
        and dev_def.get("episode_steps")
        == expected_cfg.effective_episode_steps("static_long_control"),
        f"{path}: dev_default_interpreter schedule contract mismatch",
    )

    iso_arm = battery["static_adult_iso"]
    iso_max = iso_arm.get("max_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: static_adult_iso displacement exceeded 1e-12 invariance bound",
    )
    for ep_k, ep_v in iso_arm.get("episodes", {}).items():
        if isinstance(ep_v, Mapping) and ep_v.get("status") == "eligible":
            ep_d = ep_v.get("com_displacement")
            _require(
                ep_d is not None and float(ep_d) <= 1e-12,
                f"{path}: static_adult_iso episode {ep_k} displacement exceeded 1e-12",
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

    recomputed_cls = nlc.classify_long_chase_champion(battery)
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
        _require(
            row.get("observed_field_frame") == expected_cfg.field_frame,
            f"{path}: candidate {row['candidate_id']} observed_field_frame mismatch",
        )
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
        else:
            _require(
                abs(float(row["training_score"]) - float(row["mean_segment_score"]))
                <= 1e-12,
                f"{path}: candidate {row['candidate_id']} training_score != mean_segment_score",
            )
        rows.append(row)

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    st8 = battery["static_8dir_240"]
    st8_eps = st8.get("episodes", {})
    cls = battery["classification"]
    trial_summary: dict[str, object] = {
        "local_condition": expected_cfg.local_condition,
        "chase_arm": expected_cfg.chase_arm,
        "field_frame": expected_cfg.field_frame,
        "observed_field_frame": str(battery["observed_field_frame"]),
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
        "best_task_mean_dist_reduction_frac": nlc._opt_float(
            cls["best_task_mean_dist_reduction_frac"]
        ),
        "overshoot_any": bool(cls["overshoot_any"]),
        "effective_dir_speed_stage_warp": nlc._opt_float(
            cls["effective_dir_speed_stage_warp"]
        ),
        "effective_dir_speed_slow_orbit": nlc._opt_float(
            cls["effective_dir_speed_slow_orbit"]
        ),
        "effective_dir_speed_static_train": nlc._opt_float(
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
        "stage_warp_ccw_mean": nlc._opt_float(
            battery["stage_warp_ccw"]["mean_segment_score"]
        ),
        "stage_warp_ccw_min": nlc._opt_float(
            battery["stage_warp_ccw"]["min_segment_score"]
        ),
        "stage_warp_ccw_bal": nlc._opt_float(
            battery["stage_warp_ccw"]["balanced_segment_score"]
        ),
        "stage_warp_cw_mean": nlc._opt_float(
            battery["stage_warp_cw_heldout"]["mean_segment_score"]
        ),
        "stage_warp_cw_min": nlc._opt_float(
            battery["stage_warp_cw_heldout"]["min_segment_score"]
        ),
        "stage_warp_no_warp_mean": nlc._opt_float(
            battery["stage_warp_no_warp"]["mean_segment_score"]
        ),
        "warp_gain_over_no_warp": nlc._opt_float(battery["warp_gain_over_no_warp"]),
        "stage_warp_grad_inv_mean": nlc._opt_float(
            battery["stage_warp_grad_inv"]["mean_segment_score"]
        ),
        "stage_warp_field_ablated_mean": nlc._opt_float(
            battery["stage_warp_field_ablated"]["mean_segment_score"]
        ),
        "stage_warp_seg_dist_red": nlc._opt_float(
            battery["stage_warp_ccw"]["mean_segment_dist_reduction_frac"]
        ),
        # Unified Slow-Orbit battery
        "slow_orbit_ccw_mean": nlc._opt_float(
            battery["slow_orbit_ccw"]["mean_segment_score"]
        ),
        "slow_orbit_ccw_min": nlc._opt_float(
            battery["slow_orbit_ccw"]["min_segment_score"]
        ),
        "slow_orbit_ccw_bal": nlc._opt_float(
            battery["slow_orbit_ccw"]["balanced_segment_score"]
        ),
        "slow_orbit_cw_mean": nlc._opt_float(
            battery["slow_orbit_cw_heldout"]["mean_segment_score"]
        ),
        "slow_orbit_cw_min": nlc._opt_float(
            battery["slow_orbit_cw_heldout"]["min_segment_score"]
        ),
        "slow_orbit_fixed_start_mean": nlc._opt_float(
            battery["slow_orbit_fixed_start"]["mean_segment_score"]
        ),
        "slow_orbit_fixed_mid_mean": nlc._opt_float(
            battery["slow_orbit_fixed_mid"]["mean_segment_score"]
        ),
        "gain_over_fixed_start_mean": nlc._opt_float(
            battery["gain_over_fixed_start_mean"]
        ),
        "gain_over_fixed_mid_mean": nlc._opt_float(battery["gain_over_fixed_mid_mean"]),
        "slow_orbit_grad_inv_mean": nlc._opt_float(
            battery["slow_orbit_grad_inv"]["mean_segment_score"]
        ),
        "slow_orbit_field_ablated_mean": nlc._opt_float(
            battery["slow_orbit_field_ablated"]["mean_segment_score"]
        ),
        "slow_orbit_ep_dist_red": nlc._opt_float(
            battery["slow_orbit_ccw"]["mean_episode_dist_reduction_frac"]
        ),
        # Unified Static 8-Dir & Ablations
        "static_hex_6dir_min": nlc._opt_float(st8["hex_6dir_min"]),
        "static_hex_6dir_mean": nlc._opt_float(st8["hex_6dir_mean"]),
        "static_train_3dir_mean": nlc._opt_float(st8["train_3dir_mean"]),
        "static_heldout_3dir_mean": nlc._opt_float(st8["heldout_3dir_mean"]),
        "static_0deg": nlc._opt_float(st8_eps.get("0", {}).get("score")),
        "static_60deg": nlc._opt_float(st8_eps.get("60", {}).get("score")),
        "static_90deg": nlc._opt_float(st8_eps.get("90", {}).get("score")),
        "static_120deg": nlc._opt_float(st8_eps.get("120", {}).get("score")),
        "static_180deg": nlc._opt_float(st8_eps.get("180", {}).get("score")),
        "static_240deg": nlc._opt_float(st8_eps.get("240", {}).get("score")),
        "static_270deg": nlc._opt_float(st8_eps.get("270", {}).get("score")),
        "static_300deg": nlc._opt_float(st8_eps.get("300", {}).get("score")),
        "align_0deg": nlc._opt_float(st8["align_0deg"]),
        "align_90deg": nlc._opt_float(st8["align_90deg"]),
        "min_hex_align": nlc._opt_float(st8["min_hex_align"]),
        "static_grad_inv_mean": nlc._opt_float(
            battery["static_grad_inv"]["mean_segment_score"]
        ),
        "static_signaling_ablated_mean": nlc._opt_float(
            battery["static_signaling_ablated"]["mean_segment_score"]
        ),
        "static_field_ablated_mean": nlc._opt_float(
            battery["static_field_ablated"]["mean_segment_score"]
        ),
        "static_adult_iso_status": str(battery["static_adult_iso"]["status"]),
        "static_adult_iso_max_disp": nlc._opt_float(
            battery["static_adult_iso"].get("max_com_displacement")
        ),
        "static_drive_off_mean": nlc._opt_float(
            battery["static_drive_off"]["mean_segment_score"]
        ),
        "static_frozen_drive_mean": nlc._opt_float(
            battery["static_frozen_drive"]["mean_segment_score"]
        ),
        "static_axial_only_mean": nlc._opt_float(
            battery["static_axial_only"]["mean_segment_score"]
        ),
        "dev_default_interpreter_mean": nlc._opt_float(
            battery["dev_default_interpreter"]["mean_segment_score"]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
    }
    return _LoadedLocalFrameTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_local_frame_champion_replay(
    battery: Mapping[str, object],
    config: LocalFrameChaseConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Independently reconstruct champion genotypes and verify deterministic bit-exact replay."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_local_frame_candidate(
        genome, slot_genome, config, deadline=deadline
    )
    _require(
        eval_res["status"] == "eligible"
        and eval_res["observed_field_frame"] == config.field_frame
        and eval_res["training_score"] == battery["champion_training_score"],
        f"champion evaluate replay mismatch: {eval_res['training_score']} != {battery['champion_training_score']}",
    )
    replayed = run_local_frame_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_training_score"] = battery["champion_training_score"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion battery replay mismatch for {config.local_condition} seed {config.seed}",
    )
    return {
        "local_condition": config.local_condition,
        "field_frame": config.field_frame,
        "observed_field_frame": str(replayed["observed_field_frame"]),
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "training_score": float(eval_res["training_score"]),  # type: ignore[arg-type]
        "summary_label": str(replayed["summary_label"]),
        "matched": True,
    }


def _select_best_local_stage_warper(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    local_only = [e for e in entries if e[2].get("field_frame") == "body_local"]
    pool = local_only if local_only else list(entries)

    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, float, float, int]:
        _, seed, bat = item
        is_w = 1 if bat.get("is_active_stage_warper") else 0
        mean_v = bat["stage_warp_ccw"].get("mean_segment_score")  # type: ignore[union-attr]
        gain = bat.get("warp_gain_over_no_warp")
        cw_min = bat["stage_warp_cw_heldout"].get("min_segment_score")  # type: ignore[union-attr]
        return (
            is_w,
            -1e9 if mean_v is None else float(mean_v),  # type: ignore[arg-type]
            -1e9 if gain is None else float(gain),  # type: ignore[arg-type]
            -1e9 if cw_min is None else float(cw_min),  # type: ignore[arg-type]
            -int(seed),
        )

    cond, seed, chosen = max(pool, key=_key)
    mean_v = chosen["stage_warp_ccw"].get("mean_segment_score")  # type: ignore[union-attr]
    gain = chosen.get("warp_gain_over_no_warp")
    mean_s = "n/a" if mean_v is None else f"{float(mean_v):+.3f}"  # type: ignore[arg-type]
    gain_s = "n/a" if gain is None else f"{float(gain):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best local stage-warp: {cond} s{seed} ({chosen['champion_id']}, "
        f"{chosen['summary_label']}, warp_mean={mean_s}, gain_nw={gain_s})"
    )
    return (
        chosen,
        label,
        {
            "local_condition": cond,
            "field_frame": chosen["field_frame"],
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "summary_label": chosen["summary_label"],
            "stage_warp_ccw_mean": nlc._opt_float(mean_v),
            "warp_gain_over_no_warp": nlc._opt_float(gain),
        },
    )


def _select_best_local_slow_orbit_chaser(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    local_only = [e for e in entries if e[2].get("field_frame") == "body_local"]
    pool = local_only if local_only else list(entries)

    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, float, float, int]:
        _, seed, bat = item
        is_t = 1 if bat.get("is_active_2d_slow_tracker") else 0
        mean_v = bat["slow_orbit_ccw"].get("mean_segment_score")  # type: ignore[union-attr]
        g_mid = bat.get("gain_over_fixed_mid_mean")
        cw_min = bat["slow_orbit_cw_heldout"].get("min_segment_score")  # type: ignore[union-attr]
        return (
            is_t,
            -1e9 if mean_v is None else float(mean_v),  # type: ignore[arg-type]
            -1e9 if g_mid is None else float(g_mid),  # type: ignore[arg-type]
            -1e9 if cw_min is None else float(cw_min),  # type: ignore[arg-type]
            -int(seed),
        )

    cond, seed, chosen = max(pool, key=_key)
    mean_v = chosen["slow_orbit_ccw"].get("mean_segment_score")  # type: ignore[union-attr]
    g_mid = chosen.get("gain_over_fixed_mid_mean")
    mean_s = "n/a" if mean_v is None else f"{float(mean_v):+.3f}"  # type: ignore[arg-type]
    gm_s = "n/a" if g_mid is None else f"{float(g_mid):+.3f}"  # type: ignore[arg-type]
    label = (
        f"Best local slow-orbit: {cond} s{seed} ({chosen['champion_id']}, "
        f"{chosen['summary_label']}, orbit_mean={mean_s}, gain_mid={gm_s})"
    )
    return (
        chosen,
        label,
        {
            "local_condition": cond,
            "field_frame": chosen["field_frame"],
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "summary_label": chosen["summary_label"],
            "slow_orbit_ccw_mean": nlc._opt_float(mean_v),
            "gain_over_fixed_mid_mean": nlc._opt_float(g_mid),
        },
    )


def _plot_local_vs_world_comparison(
    path: Path,
    seeds: tuple[int, ...],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    """Compare all 3 conditions on unified champion battery metrics, marking causal vs observational."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2))
    ax_w, ax_o, ax_st, ax_abl = axes.flat

    short_names = [
        "local_stage_warp\n(causal: body_local)",
        "local_slow_orbit\n(observational: local)",
        "world_stage_warp\n(causal ctrl: world)",
    ]
    x_c = np.arange(len(LOCAL_CONDITIONS))

    def _means(key: str) -> list[float]:
        out = []
        for cond in LOCAL_CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["local_condition"] == cond and r[key] is not None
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
    ax_w.set_xticks(x_c, short_names, fontsize=8.0)
    ax_w.set_ylabel("Segment directional progress (cells)")
    ax_w.set_title("Unified Stage-Warp Battery (Causal Pair: Col 1 vs Col 3)")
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
    ax_o.set_xticks(x_c, short_names, fontsize=8.0)
    ax_o.set_ylabel("Segment directional progress (cells)")
    ax_o.set_title("Unified Slow-Orbit Battery (360 steps x 2, 0.25 deg/step)")
    ax_o.legend(fontsize=7.3)
    ax_o.grid(alpha=0.3, axis="y")

    # Panel (1, 0): Unified Static 8-Dir + Strict 2D Alignment + Classification Counts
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
    for i_a, cond in enumerate(LOCAL_CONDITIONS):
        counts = Counter(
            str(r["summary_label"])
            for r in per_trial
            if r["local_condition"] == cond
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
    ax_st.set_xticks(x_c, short_names, fontsize=8.0)
    ax_st.set_ylabel("Progress (cells) / cos alignment")
    ax_st.set_title(
        f"Unified Static 8-Dir (240 steps) & Strict 2D Labels (n={len(seeds)}/arm)"
    )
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
    ax_abl.set_xticks(x_c, short_names, fontsize=8.0)
    ax_abl.set_ylabel("Mean static 3-dir progress (240 steps)")
    ax_abl.set_title("Champion Causal Ablations (under each champion's field_frame)")
    ax_abl.legend(fontsize=7.2, ncol=3)
    ax_abl.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Strategy D Slice 10: Body-Local vs World Field Frame (mean fitness, R=4.5, sigma=5.0)",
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
    template = _local_frame_config_from_dict(manifest["template"])
    deadline = started + compare_timeout_seconds
    seeds = nt._seeds_tuple(manifest["seeds"])
    _require(
        manifest["schema_version"] == 1
        and manifest["suite_role"] == "pilot"
        and manifest["status"] == "trials_completed"
        and seeds == PILOT_SEEDS
        and manifest["completed_trials"] == len(LOCAL_CONDITIONS)
        and manifest["total_trials"] == len(LOCAL_CONDITIONS)
        and manifest["failure"] is None,
        "pilot_suite incomplete or plan mismatch",
    )
    suite_prov = _provenance_identity(manifest["provenance"])
    _require(
        suite_prov == _provenance_identity(_local_frame_provenance(deadline)),
        "pilot provenance drifted before pilot verification",
    )

    seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
    per_trial: list[dict[str, object]] = []
    replay_records: list[dict[str, object]] = []
    for cond in LOCAL_CONDITIONS:
        cppn_runner._remaining(deadline)
        cfg = replace(template, seed=0, local_condition=cond)
        loaded = _load_and_verify_trial(
            pilot_suite_dir / "first" / cond / "seed_0", cfg, suite_prov
        )
        if seed_init_ref is None:
            seed_init_ref = loaded.initial_pairs
        else:
            _require(
                loaded.initial_pairs == seed_init_ref,
                "initial population mismatch across conditions on seed 0",
            )
        replay_records.append(
            verify_local_frame_champion_replay(loaded.battery, cfg, deadline=deadline)
        )
        per_trial.append(loaded.summary)

    elapsed = time.perf_counter() - started
    out_summary: dict[str, object] = {
        "status": "completed",
        "trials": len(per_trial),
        "initial_populations_match": True,
        "observed_field_frames_match": all(
            r["observed_field_frame"] == LOCAL_CONDITION_SPECS[r["local_condition"]][1]
            for r in per_trial
        ),
        "champion_replays_verified": len(replay_records),
        "champion_replay_matches": all(bool(r["matched"]) for r in replay_records),
        "champion_replays": replay_records,
        "pilot_compare_elapsed_seconds": float(elapsed),
        "per_trial": per_trial,
    }
    cppn_runner._write_json(pilot_analysis_dir / "pilot_verification.json", out_summary)
    return out_summary


def _pilot_seed0_adult_iso_ok(battery: Mapping[str, object]) -> bool:
    """Verify momentum conservation across eligible static_adult_iso episodes & zero shared failures.

    Aligns with SHARED_NON_ISO_BATTERY_ARMS and _load_and_verify_trial: an evolved champion
    may experience undamped bond_normal_drag=0 resonance on an episode, provided it has
    zero shared non-iso battery failures, at least one eligible static_adult_iso episode,
    and every eligible static_adult_iso episode satisfies ||dCOM|| <= 1e-12.
    """
    if int(battery.get("shared_battery_failures", 1)) != 0:
        return False
    iso_arm = battery.get("static_adult_iso")
    if not isinstance(iso_arm, Mapping):
        return False
    iso_max = iso_arm.get("max_com_displacement")
    if iso_max is not None:
        m_val = float(iso_max)
        if not math.isfinite(m_val) or m_val > 1e-12:
            return False
    episodes = iso_arm.get("episodes")
    if not isinstance(episodes, Mapping) or not episodes:
        return False
    eligible_disps: list[float] = []
    for ep in episodes.values():
        if not isinstance(ep, Mapping):
            return False
        if ep.get("status") == "eligible":
            disp = ep.get("com_displacement")
            if disp is None:
                return False
            d_val = float(disp)
            if not math.isfinite(d_val) or d_val > 1e-12:
                return False
            eligible_disps.append(d_val)
    return len(eligible_disps) >= 1


def _eligible_iso_stats(battery: Mapping[str, object]) -> tuple[int, float | None]:
    iso_arm = battery.get("static_adult_iso")
    if not isinstance(iso_arm, Mapping):
        return 0, None
    episodes = iso_arm.get("episodes")
    if not isinstance(episodes, Mapping):
        return 0, None
    disps = [
        float(ep["com_displacement"])
        for ep in episodes.values()
        if isinstance(ep, Mapping)
        and ep.get("status") == "eligible"
        and ep.get("com_displacement") is not None
    ]
    return len(disps), (max(disps) if disps else None)


def run_pilot_suite(
    run_root: str | Path,
    *,
    template: LocalFrameChaseConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Run --pilot: Part A + seed 0 x 3 conditions into pilot_suite/ + operational pilot_gate.json."""
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    cfg_t = LocalFrameChaseConfig() if template is None else template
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

    print(
        "[Pilot] Running Part A (body_local stage_warp + slow_orbit + static_240 + rot90 + fast-path)...",
        flush=True,
    )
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
    execute_local_frame_suite(
        pilot_suite_dir,
        seeds=PILOT_SEEDS,
        conditions=LOCAL_CONDITIONS,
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
    for cond in LOCAL_CONDITIONS:
        st = _read_json(pilot_suite_dir / "first" / cond / "seed_0" / "status.json")
        trial_timings.append(
            {
                "local_condition": cond,
                "observed_field_frame": st["observed_field_frame"],
                "seed": 0,
                "elapsed_seconds": float(st["elapsed_seconds"]),
                "ablation_elapsed_seconds": float(st["ablation_elapsed_seconds"]),
            }
        )
    max_pilot_trial_s = max(float(t["elapsed_seconds"]) for t in trial_timings)
    pilot_compare_s = float(pilot_ver["pilot_compare_elapsed_seconds"])  # type: ignore[arg-type]
    per_cond = {str(r["local_condition"]): r for r in pilot_ver["per_trial"]}  # type: ignore[union-attr]
    seed0_batteries = {
        c: _read_json(pilot_suite_dir / "first" / c / "seed_0" / "champion_battery.json")
        for c in LOCAL_CONDITIONS
    }
    seed0_iso_stats = {
        c: _eligible_iso_stats(seed0_batteries[c]) for c in LOCAL_CONDITIONS
    }

    all_iso_ok = all(
        _pilot_seed0_adult_iso_ok(seed0_batteries[c]) for c in LOCAL_CONDITIONS
    )
    pessimistic_1wave_s = max_pilot_trial_s * nlc._CONTENTION_FACTOR
    trial_margin_ok = pessimistic_1wave_s * 3.0 <= cfg_t.trial_timeout_seconds
    compare_margin_ok = (
        pilot_compare_s * 3.0 * nlc._CONTENTION_FACTOR <= cfg_t.compare_timeout_seconds
    )

    gates = {
        "part_a_passed": bool(part_a["all_passed"]),
        "all_3_seed0_trials_completed": bool(
            pilot_ver["trials"] == len(LOCAL_CONDITIONS)
        ),
        "initial_populations_match": bool(pilot_ver["initial_populations_match"]),
        "observed_field_frames_match": bool(pilot_ver["observed_field_frames_match"]),
        "all_3_seed0_champion_replays_bit_exact": bool(
            pilot_ver["champion_replays_verified"] == len(LOCAL_CONDITIONS)
            and pilot_ver["champion_replay_matches"] is True
        ),
        "all_3_seed0_adult_iso_le_1e_12": bool(all_iso_ok),
        "trial_timeout_margin_pessimistic_3x": bool(trial_margin_ok),
        "compare_timeout_margin_pessimistic_3x": bool(compare_margin_ok),
    }
    file_hashes = nlc._hash_directory_files(pilot_suite_dir)
    pilot_report: dict[str, object] = {
        "schema_version": 1,
        "passed": all(gates.values()),
        "operational_only_note": "ZERO fitness gating; gates verify operational & integrity contracts only.",
        "gates": gates,
        "cpu_count": os.cpu_count(),
        "workers": int(max_workers),
        "contention_factor_assumption": nlc._CONTENTION_FACTOR,
        "max_pilot_trial_seconds": float(max_pilot_trial_s),
        "pessimistic_prod_1wave_seconds": float(pessimistic_1wave_s),
        "pessimistic_prod_1wave_minutes": float(pessimistic_1wave_s / 60.0),
        "pessimistic_prod_1wave_ceiling_minutes": float(
            (cfg_t.trial_timeout_seconds / 3.0) / 60.0
        ),
        "trial_timeout_seconds": float(cfg_t.trial_timeout_seconds),
        "pilot_compare_seconds": float(pilot_compare_s),
        "pessimistic_prod_compare_3x_seconds": float(
            pilot_compare_s * 3.0 * nlc._CONTENTION_FACTOR
        ),
        "compare_timeout_seconds": float(cfg_t.compare_timeout_seconds),
        "trial_timings": trial_timings,
        "template": asdict(cfg_t),
        "provenance": pilot_manifest["provenance"],
        "pilot_suite_file_count": len(file_hashes),
        "pilot_suite_file_sha256": file_hashes,
        "seed0_descriptive_stats": {
            cond: {
                "field_frame": per_cond[cond]["field_frame"],
                "observed_field_frame": per_cond[cond]["observed_field_frame"],
                "champion_id": per_cond[cond]["champion_id"],
                "champion_training_score": per_cond[cond]["champion_training_score"],
                "summary_label": per_cond[cond]["summary_label"],
                "static_adult_iso_status": per_cond[cond]["static_adult_iso_status"],
                "static_adult_iso_max_disp": per_cond[cond]["static_adult_iso_max_disp"],
                "static_adult_iso_eligible_episodes": seed0_iso_stats[cond][0],
                "static_adult_iso_eligible_max_disp": seed0_iso_stats[cond][1],
                "total_ineligible": int(per_cond[cond]["total_ineligible"]),
                "shared_battery_failures": int(per_cond[cond]["shared_battery_failures"]),
            }
            for cond in LOCAL_CONDITIONS
        },
    }
    cppn_runner._write_json(root / "pilot_gate.json", pilot_report)
    return pilot_report


def verify_pilot_gate_for_production(
    run_root: Path,
    expected_template: LocalFrameChaseConfig,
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
        and pilot_manifest["completed_trials"] == len(LOCAL_CONDITIONS)
        and pilot_manifest["total_trials"] == len(LOCAL_CONDITIONS)
        and pilot_manifest["failure"] is None,
        "pilot_suite/suite.json incomplete or invalid",
    )

    gate_prov = _provenance_identity(gate["provenance"])
    pilot_prov = _provenance_identity(pilot_manifest["provenance"])
    current_prov = _provenance_identity(_local_frame_provenance(deadline))
    _require(
        gate_prov == pilot_prov,
        "pilot_gate.json provenance != pilot_suite provenance",
    )
    _require(
        pilot_prov == current_prov,
        "current repo provenance != pilot provenance (edits or commits occurred after --pilot)",
    )

    gate_tpl = _local_frame_config_from_dict(gate["template"])
    pilot_tpl = _local_frame_config_from_dict(pilot_manifest["template"])
    _require(
        _template_parity_key(gate_tpl) == _template_parity_key(pilot_tpl)
        and _template_parity_key(pilot_tpl) == _template_parity_key(expected_template),
        "template config mismatch between pilot_gate, pilot_suite, and production",
    )

    nlc._verify_pilot_suite_file_hashes(
        pilot_suite_dir, gate["pilot_suite_file_sha256"]
    )
    return gate, pilot_manifest


def run_production_suite(
    run_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    template: LocalFrameChaseConfig | None = None,
    max_workers: int = 6,
    suite_timeout_seconds: float | None = None,
    compare_timeout_seconds: float | None = None,
) -> dict[str, object]:
    """Verify seed-0 pilot gate & hashes BEFORE spawning any worker, then run seeds 1,2 + ONE unified analysis."""
    root = Path(run_root)
    prod_suite_dir = root / "prod_suite"
    analysis_dir = root / "analysis" if out_dir is None else Path(out_dir)

    cfg_t = LocalFrameChaseConfig() if template is None else template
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

    verify_pilot_gate_for_production(
        root, cfg_t, deadline=time.perf_counter() + eff_suite_to
    )

    print(
        f"[Production] Seed-0 pilot gate & SHA-256 verified! Running seeds 1,2 (6 trials, workers={max_workers})...",
        flush=True,
    )
    execute_local_frame_suite(
        prod_suite_dir,
        seeds=PRODUCTION_REMAINING_SEEDS,
        conditions=LOCAL_CONDITIONS,
        template=cfg_t,
        suite_timeout_seconds=eff_suite_to,
        max_workers=max_workers,
        suite_role="production",
    )
    return compare_local_frame_suite(
        root,
        analysis_dir,
        compare_timeout_seconds=eff_cmp_to,
        verify_replays=True,
    )


def compare_local_frame_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float | None = None,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Unified comparator loading 0->pilot_suite and 1,2->prod_suite with full integrity & causal scope."""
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

        pilot_tpl = _local_frame_config_from_dict(pilot_manifest["template"])
        prod_tpl = _local_frame_config_from_dict(prod_manifest["template"])
        gate_tpl = _local_frame_config_from_dict(gate["template"])
        eff_timeout = (
            prod_tpl.compare_timeout_seconds
            if compare_timeout_seconds is None
            else float(compare_timeout_seconds)
        )
        deadline = started + eff_timeout

        _require(
            gate.get("schema_version") == 1 and gate.get("passed") is True,
            "pilot_gate.json did not pass",
        )
        nlc._verify_pilot_suite_file_hashes(
            pilot_suite_dir, gate["pilot_suite_file_sha256"]
        )

        _require(
            pilot_manifest["schema_version"] == 1
            and pilot_manifest["suite_role"] == "pilot"
            and pilot_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(pilot_manifest["seeds"]) == PILOT_SEEDS
            and pilot_manifest["completed_trials"] == len(LOCAL_CONDITIONS)
            and pilot_manifest["total_trials"] == len(LOCAL_CONDITIONS)
            and pilot_manifest["failure"] is None,
            "pilot_suite incomplete or plan mismatch",
        )
        _require(
            prod_manifest["schema_version"] == 1
            and prod_manifest["suite_role"] == "production"
            and prod_manifest["status"] == "trials_completed"
            and nt._seeds_tuple(prod_manifest["seeds"]) == PRODUCTION_REMAINING_SEEDS
            and prod_manifest["completed_trials"] == 2 * len(LOCAL_CONDITIONS)
            and prod_manifest["total_trials"] == 2 * len(LOCAL_CONDITIONS)
            and prod_manifest["failure"] is None,
            "prod_suite incomplete or plan mismatch",
        )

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

        _require(
            pilot_prov["python_version"] == sys.version
            and pilot_prov["numpy_version"] == np.__version__
            and pilot_prov["platform"] == platform.platform(),
            "comparison requires the recorded Python/NumPy/platform",
        )
        self_rel = str(
            Path("experiments") / "body_observation" / "neat_local_frame_chase.py"
        )
        current_prov = _provenance_identity(_local_frame_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in pilot_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(
            current_core == suite_core, "comparison requires unchanged core sources"
        )

        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        causal_seed_deltas: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in ALL_SEEDS:
            seed_suite_dir = pilot_suite_dir if seed == 0 else prod_suite_dir
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_rows: dict[str, dict[str, object]] = {}

            for cond in LOCAL_CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(prod_tpl, seed=seed, local_condition=cond)
                loaded = _load_and_verify_trial(
                    seed_suite_dir / "first" / cond / f"seed_{seed}", cfg, pilot_prov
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
                        verify_local_frame_champion_replay(
                            loaded.battery, cfg, deadline=deadline
                        )
                    )
                battery_entries.append((cond, seed, loaded.battery))
                per_trial.append(loaded.summary)
                seed_rows[cond] = loaded.summary
                del loaded

            paired.append(
                {
                    "seed": seed,
                    **{
                        f"label_{c}": seed_rows[c]["summary_label"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"warp_mean_{c}": seed_rows[c]["stage_warp_ccw_mean"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"warp_min_{c}": seed_rows[c]["stage_warp_ccw_min"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"warp_gain_{c}": seed_rows[c]["warp_gain_over_no_warp"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"orbit_mean_{c}": seed_rows[c]["slow_orbit_ccw_mean"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"orbit_min_{c}": seed_rows[c]["slow_orbit_ccw_min"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"st6_min_{c}": seed_rows[c]["static_hex_6dir_min"]
                        for c in LOCAL_CONDITIONS
                    },
                    **{
                        f"min_hex_align_{c}": seed_rows[c]["min_hex_align"]
                        for c in LOCAL_CONDITIONS
                    },
                }
            )

            loc_r = seed_rows["local_stage_warp"]
            wld_r = seed_rows["world_stage_warp_control"]

            def _diff_opt(key: str) -> float | None:
                a, b = loc_r.get(key), wld_r.get(key)
                if a is None or b is None:
                    return None
                return float(a) - float(b)  # type: ignore[arg-type]

            causal_seed_deltas.append(
                {
                    "seed": seed,
                    "local_label": loc_r["summary_label"],
                    "world_label": wld_r["summary_label"],
                    "delta_stage_warp_ccw_mean": _diff_opt("stage_warp_ccw_mean"),
                    "delta_stage_warp_ccw_min": _diff_opt("stage_warp_ccw_min"),
                    "delta_warp_gain_over_no_warp": _diff_opt("warp_gain_over_no_warp"),
                    "delta_slow_orbit_ccw_mean": _diff_opt("slow_orbit_ccw_mean"),
                    "delta_static_hex_6dir_min": _diff_opt("static_hex_6dir_min"),
                    "delta_min_hex_align": _diff_opt("min_hex_align"),
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_local_vs_world_comparison(
            out / "local_vs_world_comparison.png", ALL_SEEDS, per_trial
        )

        cppn_runner._remaining(deadline)
        w_bat, w_lbl, w_meta = _select_best_local_stage_warper(battery_entries)
        w_eps = w_bat["stage_warp_ccw"]["episodes"]  # type: ignore[index]
        nlc._save_2panel_chase_gif(
            out / "best_local_warp.gif",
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
            keyframe_png_path=out / "best_local_warp_keyframe.png",
        )

        cppn_runner._remaining(deadline)
        o_bat, o_lbl, o_meta = _select_best_local_slow_orbit_chaser(battery_entries)
        o_eps = o_bat["slow_orbit_ccw"]["episodes"]  # type: ignore[index]
        nlc._save_2panel_chase_gif(
            out / "best_local_orbit.gif",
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
            keyframe_png_path=out / "best_local_orbit_keyframe.png",
        )

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in LOCAL_CONDITIONS:
            c_rows = [r for r in per_trial if r["local_condition"] == cond]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["static_adult_iso_max_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["static_adult_iso_max_disp"] is not None
            ]
            condition_aggregates[cond] = {
                "chase_arm": LOCAL_CONDITION_SPECS[cond][0],
                "field_frame": LOCAL_CONDITION_SPECS[cond][1],
                "observed_field_frames": sorted(
                    {str(r["observed_field_frame"]) for r in c_rows}
                ),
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
                "mean_static_signaling_ablated": _mean_opt(
                    "static_signaling_ablated_mean"
                ),
                "mean_static_axial_only": _mean_opt("static_axial_only_mean"),
                "mean_static_frozen_drive": _mean_opt("static_frozen_drive_mean"),
                "mean_dev_default_interpreter": _mean_opt(
                    "dev_default_interpreter_mean"
                ),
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

        def _delta_mean(key: str) -> float | None:
            vals = [float(d[key]) for d in causal_seed_deltas if d[key] is not None]  # type: ignore[arg-type]
            return float(np.mean(vals)) if vals else None

        causal_frame_comparison = {
            "scope_note": (
                "Strict causal frame contrast is ONLY local_stage_warp (body_local) vs "
                "world_stage_warp_control (world) under matched stage_warp_3leg mean fitness."
            ),
            "treatment": "local_stage_warp",
            "control": "world_stage_warp_control",
            "per_seed_deltas": causal_seed_deltas,
            "mean_delta_stage_warp_ccw_mean": _delta_mean("delta_stage_warp_ccw_mean"),
            "mean_delta_stage_warp_ccw_min": _delta_mean("delta_stage_warp_ccw_min"),
            "mean_delta_warp_gain_over_no_warp": _delta_mean(
                "delta_warp_gain_over_no_warp"
            ),
            "mean_delta_slow_orbit_ccw_mean": _delta_mean("delta_slow_orbit_ccw_mean"),
            "mean_delta_static_hex_6dir_min": _delta_mean("delta_static_hex_6dir_min"),
            "mean_delta_min_hex_align": _delta_mean("delta_min_hex_align"),
        }

        planned = prod_tpl.population_size * (prod_tpl.generations + 1)
        summary: dict[str, object] = {
            "status": "completed",
            "experiment": "neat_local_frame_chase_slice10",
            "training_score_formula": "mean_segment_score",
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
            "observed_field_frames_by_condition": {
                cond: condition_aggregates[cond]["observed_field_frames"]
                for cond in LOCAL_CONDITIONS
            },
            "causal_frame_comparison": causal_frame_comparison,
            "observational_arms": ["local_slow_orbit"],
            "observational_scope_note": (
                "local_slow_orbit is observational under the same mean-fitness budget and is "
                "NOT part of the local vs world causal frame comparison."
            ),
            "rotation_invariance_scope": (
                "90-deg rotation invariance is established ONLY for Part A (zero edges from "
                "inputs 6..13) and is NEVER claimed for evolved champions because inputs 6..13 "
                "(physical neighbor relative positions) remain in world coordinates."
            ),
            "champion_replays_verified": len(replay_records),
            "champion_replay_matches": (
                all(bool(r["matched"]) for r in replay_records)
                if verify_replays
                else None
            ),
            "champion_replays": replay_records,
            "candidate_rollouts": len(per_trial) * planned,
            "restored_genotypes": restored_genotypes,
            "pilot_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"]),
            "prod_suite_elapsed_seconds": float(prod_manifest["elapsed_seconds"]),
            "total_suite_elapsed_seconds": float(pilot_manifest["elapsed_seconds"])
            + float(prod_manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "best_local_warp_gif": w_meta,
            "best_local_orbit_gif": o_meta,
            "condition_aggregates": condition_aggregates,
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
        help="Run ONLY Part A early gate (body_local + rot90 + fast-path) into --run-root.",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Run Part A + seed 0 x 3 conditions into pilot_suite/ and write operational pilot_gate.json.",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Verify pilot_gate + seed-0 SHA-256s, run seeds 1..2 into prod_suite/, and run ONE unified analysis.",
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
                    "five_cells_grown": part_a["five_cells_grown"],
                    "final_cells": part_a["final_cells"],
                    "relpos_input_edges_count": part_a["relpos_input_edges_count"],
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
                    "rotation_90deg_invariance": {
                        "passed": part_a["rotation_90deg_invariance"]["passed"],
                        "checks": part_a["rotation_90deg_invariance"]["checks"],
                        "body_local_max_abs_score_diff": part_a["rotation_90deg_invariance"][
                            "body_local_max_abs_score_diff"
                        ],
                        "world_max_abs_score_diff": part_a["rotation_90deg_invariance"][
                            "world_max_abs_score_diff"
                        ],
                    },
                    "fast_path_timing": part_a["fast_path_timing"],
                    "positive_control_classification": part_a[
                        "positive_control_classification"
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
        summary = compare_local_frame_suite(
            args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 10 local-frame chase completed: {summary['trials']} trials "
        f"(pilot={summary['pilot_trials']}, prod={summary['production_trials']}), "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"total_suite_elapsed={summary['total_suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
