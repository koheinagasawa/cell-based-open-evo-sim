"""Strategy D Isolated-Arena Track Slice 7: FieldChannel sensing + bonded-neighbor State signaling."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import hashlib
from importlib.metadata import version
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

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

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

Condition = Literal[
    "field_plus_signaling",
    "field_only",
    "blind_control",
]
CONDITIONS: tuple[Condition, ...] = (
    "field_plus_signaling",
    "field_only",
    "blind_control",
)
PRODUCTION_SEEDS: tuple[int, ...] = (0, 1, 2, 3)
PILOT_REPLICATES: tuple[str, ...] = ("first", "repeat")
PRODUCTION_REPLICATES: tuple[str, ...] = ("first",)
PRODUCTION_TRIALS: tuple[tuple[str, Condition, int], ...] = tuple(
    (rep, cond, seed)
    for rep in PRODUCTION_REPLICATES
    for cond in CONDITIONS
    for seed in PRODUCTION_SEEDS
)

_INPUT_SIZE = 25
_OUTPUT_SIZE = 12
_OUTPUT_IDS: tuple[int, ...] = tuple(range(_INPUT_SIZE, _INPUT_SIZE + _OUTPUT_SIZE))
_INITIAL_EDGE_COUNT = 84
_MIN_EDGES_PER_OUTPUT = 7

TRAIN_ANGLES_DEG: tuple[float, ...] = (0.0, 120.0, 240.0)
HELDOUT_ANGLES_DEG: tuple[float, ...] = (60.0, 180.0, 300.0)
TAXIS_CLASSIFICATION_THETA = 0.25
PARTIAL_TAXIS_THETA = 0.10

_CELL_COLOR = "#2ca02c"
_HEAD_COLOR = "#1f77b4"
_BOND_COLOR = "#222222"
_BEACON_COLOR = "#e63946"
_NEW_BEACON_COLOR = "#9b5de5"

_METRIC_NAMES = (
    "generation",
    "evaluations",
    "eligible_count",
    "ineligible_count",
    "max_taxis_score",
    "median_taxis_score",
    "species_count",
    "mean_final_cells",
    "max_final_cells",
    "mean_hinges",
    "mean_episode_displacement",
    "mean_differing_slot_loci",
    "mean_profile0_active_loci",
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


def condition_sensing_flags(condition: Condition) -> dict[str, bool]:
    """Return the matched 25-input World sensing/signaling flags for a condition."""
    if condition == "field_plus_signaling":
        return {
            "field_sensing": True,
            "zero_field_inputs": False,
            "bond_signaling": True,
            "zero_bond_signals": False,
        }
    if condition == "field_only":
        return {
            "field_sensing": True,
            "zero_field_inputs": False,
            "bond_signaling": True,
            "zero_bond_signals": True,
        }
    if condition == "blind_control":
        return {
            "field_sensing": True,
            "zero_field_inputs": True,
            "bond_signaling": True,
            "zero_bond_signals": False,
        }
    raise ValueError(f"unsupported condition: {condition!r}")


def _seed_uniform_scaffold(
    seed: int,
    *,
    input_size: int = _INPUT_SIZE,
    output_ids: Sequence[int] = _OUTPUT_IDS,
    initial_edge_count: int = _INITIAL_EDGE_COUNT,
    min_edges_per_output: int = _MIN_EDGES_PER_OUTPUT,
) -> tuple[tuple[int, int], ...]:
    rng = cppn_runner._rng([seed, 0, 0, 99])
    out_tuple = tuple(int(oid) for oid in output_ids)
    chosen: set[tuple[int, int]] = set()
    if min_edges_per_output > 0:
        for out_id in out_tuple:
            inputs = rng.choice(input_size, size=min_edges_per_output, replace=False)
            for inp in inputs:
                chosen.add((int(inp), out_id))
    extra_needed = initial_edge_count - len(chosen)
    if extra_needed > 0:
        remaining = [
            (inp, out_id)
            for out_id in out_tuple
            for inp in range(input_size)
            if (inp, out_id) not in chosen
        ]
        extra_indices = rng.choice(len(remaining), size=extra_needed, replace=False)
        for idx in extra_indices:
            chosen.add(remaining[int(idx)])
    return tuple(sorted(chosen))


def _initial_uniform_genome(
    rng: np.random.Generator,
    scaffold: Sequence[tuple[int, int]],
    tracker: InnovationTracker,
    *,
    input_size: int = _INPUT_SIZE,
    output_ids: Sequence[int] = _OUTPUT_IDS,
    weight_init_scale: float = 1.5,
    bias_init_scale: float = 1.0,
) -> NEATGenome:
    out_tuple = tuple(int(oid) for oid in output_ids)
    nodes = [
        NodeGene(
            out_id,
            # Relative index keeps the 4 state outputs on tanh regardless of input_size.
            "tanh" if (out_id - input_size) < 4 else "identity",
            float(rng.uniform(-bias_init_scale, bias_init_scale)),
        )
        for out_id in out_tuple
    ]
    connections = [
        ConnectionGene(
            src, dst, float(rng.uniform(-weight_init_scale, weight_init_scale))
        )
        for src, dst in scaffold
    ]
    cppn = CPPNGenome(input_size, len(out_tuple), nodes, connections, out_tuple)
    return NEATGenome.from_cppn(cppn, tracker)


def _profile0_active_differing_loci(slot_genome: InterpreterGenome) -> int:
    """Count differing Profile-0 loci excluding the 3 child_profile_logits neutral in homogeneous_mode."""
    default_p0 = InterpreterGenome.default().profiles[0]
    actual_p0 = slot_genome.profiles[0]
    count = 0
    for key in ("bud", "contraction", "bend"):
        cur = actual_p0[key]
        ref = default_p0[key]
        if isinstance(cur, tuple):
            count += sum(1 for a, b in zip(cur, ref) if a != b)  # type: ignore[arg-type]
        elif cur != ref:
            count += 1
    return int(count)


@dataclass(frozen=True)
class TaxisArenaConfig:
    seed: int = 0
    condition: Condition = "field_plus_signaling"
    population_size: int = 20
    generations: int = 25
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    slot_mutation_prob: float = 0.05
    growth_until_interval: int = 35
    settle_until_interval: int = 55
    episode_steps: int = 120
    beacon_distance: float = 8.0
    field_sigma: float = 8.0
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = _MIN_EDGES_PER_OUTPUT
    weight_init_scale: float = 1.5
    bias_init_scale: float = 1.0
    max_cells: int = 16
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 60.0
    trial_timeout_seconds: float = 4500.0
    physics_dt: float = 0.01
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    repulsion_stiffness: float = 100.0
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 120, 1.5)
    )
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)

    def __post_init__(self) -> None:
        for name, minimum in (
            ("seed", 0),
            ("population_size", 1),
            ("generations", 0),
            ("selected_parents", 1),
            ("growth_until_interval", 1),
            ("settle_until_interval", 1),
            ("episode_steps", 2),
            ("initial_edge_count", 1),
            ("min_edges_per_output", 0),
            ("max_cells", 2),
            ("rollout_seed", 0),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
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
            <= self.settle_until_interval
            and self.settle_until_interval + 2 * self.episode_steps <= 1000
        ):
            raise ValueError(
                "require growth_until_interval <= settle_until_interval and "
                "settle_until_interval + 2 * episode_steps <= 1000"
            )
        if not isinstance(self.condition, str) or self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if (
            not isinstance(self.physics_dt, Real)
            or isinstance(self.physics_dt, bool)
            or float(self.physics_dt) not in (0.01, 0.005)
        ):
            raise ValueError("physics_dt must be 0.01 or 0.005")
        object.__setattr__(self, "physics_dt", float(self.physics_dt))
        for p_name in ("crossover_prob", "interspecies_mate_prob", "slot_mutation_prob"):
            raw_p = getattr(self, p_name)
            if not isinstance(raw_p, Real) or isinstance(raw_p, bool):
                raise ValueError(f"{p_name} must be a real number in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{p_name} must be in [0, 1]")
            object.__setattr__(self, p_name, p_val)
        if self.crossover_prob > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for t_name in (
            "beacon_distance",
            "field_sigma",
            "rollout_timeout_seconds",
            "trial_timeout_seconds",
            "weight_init_scale",
            "drag",
            "repulsion_stiffness",
            "max_overlap",
            "max_bond_ratio",
        ):
            raw_t = getattr(self, t_name)
            if not isinstance(raw_t, Real) or isinstance(raw_t, bool):
                raise ValueError(f"{t_name} must be a positive finite real number")
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"{t_name} must be positive and finite")
            object.__setattr__(self, t_name, t_val)
        if self.max_overlap >= 1.0:
            raise ValueError("max_overlap must be < 1.0")
        if self.max_bond_ratio <= 1.0:
            raise ValueError("max_bond_ratio must be > 1.0")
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

    def sensing_flags(self) -> dict[str, bool]:
        return condition_sensing_flags(self.condition)


def build_taxis_physics_config(
    config: TaxisArenaConfig,
    *,
    bond_normal_drag: float | None = None,
    quadratic_drag: float | None = None,
) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=config.physics_dt,
        drag=config.drag,
        spring_stiffness=BENDING_HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=config.repulsion_stiffness,
        max_strain=BENDING_HOMOGENEOUS_PRESET.max_strain,
        max_cells=config.max_cells,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=config.max_overlap,
        max_bond_ratio=config.max_bond_ratio,
        bond_normal_drag=(
            config.bond_normal_drag
            if bond_normal_drag is None
            else float(bond_normal_drag)
        ),
        quadratic_drag=(
            config.quadratic_drag
            if quadratic_drag is None
            else float(quadratic_drag)
        ),
    )


class _TaxisArenaWorld(BendingOrganismWorld):
    """Isolated-arena taxis world enforcing growth cutoff and forwarding field/signaling flags."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        slot_genome: InterpreterGenome | None = None,
        seed: int = 0,
        physics_dt: float = 0.01,
        drive_off: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = True,
        axial_only: bool = False,
        field_sensing: bool = True,
        field_sigma: float = 8.0,
        field_source: Sequence[float] | None = None,
        zero_field_inputs: bool = False,
        invert_field_gradient: bool = False,
        bond_signaling: bool = True,
        zero_bond_signals: bool = False,
        growth_until_interval: int = 35,
        frozen_contraction_commands: Mapping[str, float] | None = None,
        frozen_bend_commands: Mapping[str, float] | None = None,
    ) -> None:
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
            self._frozen_contraction: dict[str, float] | None = None
            self._frozen_bend: dict[str, float] | None = None
        else:
            assert frozen_bend_commands is not None
            self._frozen_contraction = {
                str(cid): float(val) for cid, val in frozen_contraction_commands.items()
            }
            self._frozen_bend = {
                str(cid): float(val) for cid, val in frozen_bend_commands.items()
            }
        super().__init__(
            genome,
            seed=seed,
            physics_dt=physics_dt,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
            axial_only=axial_only,
            slot_genome=slot_genome,
            adhesion_config=None,
            field_sensing=field_sensing,
            field_sigma=field_sigma,
            field_source=field_source,
            zero_field_inputs=zero_field_inputs,
            invert_field_gradient=invert_field_gradient,
            bond_signaling=bond_signaling,
            zero_bond_signals=zero_bond_signals,
        )

    def _pre_birth_rejection(self, parent) -> str | None:
        if self.time >= self._growth_until_interval:
            return "growth_window_closed"
        return super()._pre_birth_rejection(parent)

    def _control_commands(self) -> dict[str, float]:
        cmds = super()._control_commands()
        if self._frozen_contraction is not None:
            out: dict[str, float] = {}
            for c in self.cells:
                val = self._frozen_contraction[c.id]
                out[c.id] = val if self.preset_for(c).can_contract else 0.0
            return out
        return cmds

    def _bend_commands(self) -> dict[str, float]:
        cmds = super()._bend_commands()
        if (
            self._frozen_bend is not None
            and not self.axial_only
            and bool(self.physics_solver.hinges)
        ):
            out: dict[str, float] = {}
            for c in self.cells:
                val = self._frozen_bend[c.id]
                out[c.id] = val if self.preset_for(c).can_contract else 0.0
            return out
        return cmds


def _clone_taxis_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: Mapping[str, object],
    config: TaxisArenaConfig,
    *,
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
) -> _TaxisArenaWorld:
    """Clone a settled adult snapshot at zero velocity, preserving full state and condition flags."""
    eff_sigma = config.field_sigma if field_sigma is None else float(field_sigma)
    adult = _TaxisArenaWorld(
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


def _beacon_position(
    com_origin: np.ndarray, angle_deg: float, distance: float
) -> np.ndarray:
    rad = math.radians(float(angle_deg))
    return np.asarray(com_origin, dtype=np.float64) + float(distance) * np.array(
        [math.cos(rad), math.sin(rad)], dtype=np.float64
    )


def _morphology_metrics(world: BendingOrganismWorld) -> dict[str, object]:
    n_cells = len(world.cells)
    bonds = world.physics_solver.bonds
    hinges = world.physics_solver.hinges
    degrees: Counter[str] = Counter()
    for bond in bonds:
        degrees[bond.first] += 1
        degrees[bond.second] += 1
    deg_vals = [degrees[c.id] for c in world.cells]
    max_deg = max(deg_vals) if deg_vals else 0
    branch_cells = sum(1 for d in deg_vals if d >= 3)
    if n_cells == 0:
        rg = 0.0
    else:
        positions = np.array([c.position for c in world.cells], dtype=np.float64)
        com = np.mean(positions, axis=0)
        rg = float(np.sqrt(np.mean(np.sum(np.square(positions - com), axis=1))))
    gw_closed_rej = sum(
        1
        for ev in world.events
        if ev.get("event") == "birth"
        and ev.get("status") == "rejected"
        and ev.get("reason") == "growth_window_closed"
    )
    return {
        "final_cells": int(n_cells),
        "bonds": int(len(bonds)),
        "hinges": int(len(hinges)),
        "max_degree": int(max_deg),
        "branch_cells": int(branch_cells),
        "body_radius_gyration": float(rg),
        "growth_window_closed_rejections": int(gw_closed_rej),
    }


def _run_beacon_episode(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    angle_deg: float,
    config: TaxisArenaConfig,
    *,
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
    beacon_pos = _beacon_position(com_origin, angle_deg, config.beacon_distance)
    world = _clone_taxis_adult_at_rest(
        cppn,
        adult_snap,
        config,
        slot_genome=slot_genome,
        physics_config=physics_config,
        beacon_pos=beacon_pos,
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
    com_start = np.mean([c.position for c in world.cells], axis=0)
    dist_start = float(np.linalg.norm(com_start - beacon_pos))
    prev_com = com_start.copy()
    path_len = 0.0
    max_bond_len = 0.0
    frames: list[dict[str, object]] = []
    if record_frames:
        frames.append(
            {
                "interval": int(world.time),
                "positions": [c.position.tolist() for c in world.cells],
                "com": com_start.tolist(),
                "beacon": beacon_pos.tolist(),
            }
        )
    com_trace: list[list[float]] = [com_start.tolist()] if record_com_trace else []
    cmd_hist: list[list[float]] = []
    bend_hist: list[list[float]] = []
    steady_offset = 5 if config.episode_steps >= 6 else 0

    completed = 0
    try:
        for step_idx in range(1, config.episode_steps + 1):
            world.step(deadline=mono_deadline)
            completed = step_idx
            com_now = np.mean([c.position for c in world.cells], axis=0)
            path_len += float(np.hypot(*(com_now - prev_com)))
            prev_com = com_now
            snap_now = world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
            if record_com_trace:
                com_trace.append(com_now.tolist())
            if record_waveforms and step_idx > steady_offset:
                cmd_hist.append(
                    [float(c["applied_contraction"]) for c in snap_now["cells"]]
                )
                bend_hist.append([float(c["applied_bend"]) for c in snap_now["cells"]])
            if record_frames and (
                step_idx % max(1, frame_stride) == 0 or step_idx == config.episode_steps
            ):
                frames.append(
                    {
                        "interval": int(world.time),
                        "positions": [c.position.tolist() for c in world.cells],
                        "com": com_now.tolist(),
                        "beacon": beacon_pos.tolist(),
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            rec: dict[str, object] = {
                "angle_deg": float(angle_deg),
                "beacon": beacon_pos.tolist(),
                "status": "ineligible",
                "reason": exc.reason,
                "completed_steps": int(completed),
                "progress": None,
                "com_displacement": None,
                "com_path_length": None,
                "max_bond_length": float(max_bond_len),
            }
            if record_frames:
                rec["frames"] = frames
            if record_com_trace:
                rec["com_trace"] = com_trace
            return rec
        raise

    com_end = np.mean([c.position for c in world.cells], axis=0)
    dist_end = float(np.linalg.norm(com_end - beacon_pos))
    progress = dist_start - dist_end
    com_disp = float(np.hypot(*(com_end - com_start)))
    rec = {
        "angle_deg": float(angle_deg),
        "beacon": beacon_pos.tolist(),
        "status": "eligible",
        "reason": None,
        "completed_steps": int(completed),
        "progress": float(progress),
        "com_displacement": float(com_disp),
        "com_path_length": float(path_len),
        "final_com_delta": (com_end - com_start).tolist(),
        "max_bond_length": float(max_bond_len),
    }
    if record_frames:
        rec["frames"] = frames
    if record_com_trace:
        rec["com_trace"] = com_trace
    if record_waveforms:
        rec["cmd_hist"] = cmd_hist
        rec["bend_hist"] = bend_hist
    return rec


def _run_multi_angle_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    angles_deg: Sequence[float],
    config: TaxisArenaConfig,
    *,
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
) -> dict[str, object]:
    ordered_angles = tuple(sorted(float(a) for a in angles_deg))
    episodes: dict[str, dict[str, object]] = {}
    failed_angles: list[float] = []
    failed_reasons: list[str] = []
    for ang in ordered_angles:
        ep = _run_beacon_episode(
            cppn,
            adult_snap,
            com_origin,
            ang,
            config,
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
        )
        episodes[f"{int(round(ang))}"] = ep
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
            "max_com_displacement": None,
            "mean_com_displacement": None,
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
        "mean_progress": float(np.mean(progs)),
        "min_progress": float(min(progs)),
        "max_com_displacement": float(max(disps)),
        "mean_com_displacement": float(np.mean(disps)),
        "episodes": episodes,
    }
    if record_com_trace:
        traces = [episodes[f"{int(round(a))}"]["com_trace"] for a in ordered_angles]
        out["trajectories_bit_identical"] = all(t == traces[0] for t in traces[1:])
    return out


def _run_switch_arm(
    cppn: CPPNGenome,
    adult_snap: Mapping[str, object],
    com_origin: np.ndarray,
    config: TaxisArenaConfig,
    *,
    slot_genome: InterpreterGenome,
    physics_config: InertialPhysicsConfig,
    mono_deadline: float,
    switch_to_120: bool,
    zero_field_inputs: bool = False,
    zero_bond_signals: bool = False,
    record_frames: bool = False,
    frame_stride: int = 3,
) -> dict[str, object]:
    b0 = _beacon_position(com_origin, 0.0, config.beacon_distance)
    b120 = _beacon_position(com_origin, 120.0, config.beacon_distance)
    world = _clone_taxis_adult_at_rest(
        cppn,
        adult_snap,
        config,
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
    leg1_prog = float(
        np.linalg.norm(com_start - b0) - np.linalg.norm(com_mid - b0)
    )
    leg2_app_120 = float(
        np.linalg.norm(com_mid - b120) - np.linalg.norm(com_end - b120)
    )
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


def evaluate_taxis_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: TaxisArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
) -> dict[str, object]:
    """Evaluate one candidate: 0..35 growth, 35..55 settle (Field OFF), 3x 120-step beacon clones."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    phys = (
        build_taxis_physics_config(config)
        if physics_override is None
        else physics_override
    )
    flags = config.sensing_flags()
    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    cppn = genome.to_cppn()
    dev_world = _TaxisArenaWorld(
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

    diff_loci = slot_genome.differing_loci_from_default()
    p0_active_loci = _profile0_active_differing_loci(slot_genome)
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
            morph_inelig = _morphology_metrics(dev_world)
            return {
                "status": "ineligible",
                "reason": exc.reason,
                "failed_stage": "prefix",
                "failed_angles_deg": [],
                "failed_reasons": [exc.reason],
                "completed_prefix_intervals": int(prefix_steps),
                "taxis_score": None,
                "min_train_progress": None,
                "progress_0deg": None,
                "progress_120deg": None,
                "progress_240deg": None,
                "mean_episode_displacement": None,
                "command_sign_flips": None,
                "command_max_ptp": None,
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": int(diff_loci),
                "profile0_active_loci": int(p0_active_loci),
                "max_bond_length": float(max_bond_len),
                **morph_inelig,
            }
        raise

    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _morphology_metrics(dev_world)

    ep_results: dict[float, dict[str, object]] = {}
    failed_angles: list[float] = []
    failed_reasons: list[str] = []
    for ang in TRAIN_ANGLES_DEG:
        ep = _run_beacon_episode(
            cppn,
            adult_snap,
            com55,
            ang,
            config,
            slot_genome=slot_genome,
            physics_config=phys,
            mono_deadline=mono_deadline,
            zero_field_inputs=flags["zero_field_inputs"],
            invert_field_gradient=False,
            zero_bond_signals=flags["zero_bond_signals"],
            record_waveforms=(ang == TRAIN_ANGLES_DEG[0]),
        )
        ep_results[ang] = ep
        max_bond_len = max(max_bond_len, float(ep["max_bond_length"]))
        if ep["status"] != "eligible":
            failed_angles.append(ang)
            failed_reasons.append(str(ep["reason"]))

    if failed_angles:
        return {
            "status": "ineligible",
            "reason": failed_reasons[0],
            "failed_stage": "episode",
            "failed_angles_deg": failed_angles,
            "failed_reasons": failed_reasons,
            "completed_prefix_intervals": int(prefix_steps),
            "taxis_score": None,
            "min_train_progress": None,
            "progress_0deg": ep_results[0.0]["progress"],
            "progress_120deg": ep_results[120.0]["progress"],
            "progress_240deg": ep_results[240.0]["progress"],
            "mean_episode_displacement": None,
            "command_sign_flips": None,
            "command_max_ptp": None,
            "bend_sign_flips": None,
            "bend_max_ptp": None,
            "has_oscillating_cell": None,
            "differing_slot_loci": int(diff_loci),
            "profile0_active_loci": int(p0_active_loci),
            "max_bond_length": float(max_bond_len),
            **morph,
        }

    p0 = float(ep_results[0.0]["progress"])  # type: ignore[arg-type]
    p120 = float(ep_results[120.0]["progress"])  # type: ignore[arg-type]
    p240 = float(ep_results[240.0]["progress"])  # type: ignore[arg-type]
    taxis_score = (p0 + p120 + p240) / 3.0
    mean_disp = float(
        np.mean([float(ep_results[a]["com_displacement"]) for a in TRAIN_ANGLES_DEG])  # type: ignore[arg-type]
    )
    cmd_hist = ep_results[0.0].get("cmd_hist", [])
    bend_hist = ep_results[0.0].get("bend_hist", [])
    c_flips, c_ptp = _command_waveform_metrics(cmd_hist)  # type: ignore[arg-type]
    b_flips, b_ptp = _command_waveform_metrics(bend_hist)  # type: ignore[arg-type]
    has_osc = _has_oscillating_cell(cmd_hist) or _has_oscillating_cell(bend_hist)  # type: ignore[arg-type]

    return {
        "status": "eligible",
        "reason": None,
        "failed_stage": None,
        "failed_angles_deg": [],
        "failed_reasons": [],
        "completed_prefix_intervals": int(prefix_steps),
        "taxis_score": float(taxis_score),
        "min_train_progress": float(min(p0, p120, p240)),
        "progress_0deg": p0,
        "progress_120deg": p120,
        "progress_240deg": p240,
        "mean_episode_displacement": mean_disp,
        "command_sign_flips": int(c_flips),
        "command_max_ptp": float(c_ptp),
        "bend_sign_flips": int(b_flips),
        "bend_max_ptp": float(b_ptp),
        "has_oscillating_cell": bool(has_osc),
        "differing_slot_loci": int(diff_loci),
        "profile0_active_loci": int(p0_active_loci),
        "max_bond_length": float(max_bond_len),
        **morph,
    }


def classify_taxis_champion(
    battery: Mapping[str, object],
    *,
    theta: float = TAXIS_CLASSIFICATION_THETA,
    partial_theta: float = PARTIAL_TAXIS_THETA,
) -> tuple[str, int]:
    """Apply pre-declared Slice 7 champion classification and return (class_name, physics_failures)."""
    arm_keys = (
        "train_3dir",
        "heldout_3dir",
        "gradient_inverted",
        "mid_flight_switch",
        "no_switch_control",
        "signaling_ablated_adult",
        "field_ablated",
        "adult_iso",
        "adult_drive_off",
        "adult_frozen_drive",
        "adult_axial_only",
        "dev_default_interpreter",
    )
    physics_failures = 0
    for key in arm_keys:
        arm = battery[key]
        assert isinstance(arm, Mapping)
        if arm.get("status") == "ineligible":
            physics_failures += 1

    train = battery["train_3dir"]
    heldout = battery["heldout_3dir"]
    inv = battery["gradient_inverted"]
    assert isinstance(train, Mapping) and isinstance(heldout, Mapping) and isinstance(inv, Mapping)

    train_mean = train.get("mean_progress")
    if (
        physics_failures == 0
        and train.get("status") == "eligible"
        and heldout.get("status") == "eligible"
        and inv.get("status") == "eligible"
        and train_mean is not None
        and inv.get("mean_progress") is not None
        and float(train["min_progress"]) > theta  # type: ignore[arg-type]
        and float(heldout["min_progress"]) > theta  # type: ignore[arg-type]
        and float(inv["mean_progress"]) < float(train_mean)  # type: ignore[arg-type]
    ):
        return "multi_direction_taxis", physics_failures
    if train_mean is not None and float(train_mean) > partial_theta:  # type: ignore[arg-type]
        return "partial_or_gated_taxis", physics_failures
    return "non_tactic", physics_failures


def run_taxis_champion_battery(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: TaxisArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Run the exact 12-arm Slice 7 champion battery inheriting the champion's condition flags."""
    cppn = genome.to_cppn()
    base_phys = build_taxis_physics_config(config)
    iso_phys = build_taxis_physics_config(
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

    # Develop prefix once (t=0..settle_until_interval) with field_source=None.
    dev_world = _TaxisArenaWorld(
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
        zero_field_inputs=z_field,
        invert_field_gradient=False,
        bond_signaling=True,
        zero_bond_signals=z_sig,
        growth_until_interval=config.growth_until_interval,
    )
    dl = _mono_dl()
    for _ in range(config.settle_until_interval):
        dev_world.step(deadline=dl)
    adult_snap = dev_world.snapshot()
    com55 = np.mean([c.position for c in dev_world.cells], axis=0)
    morph = _morphology_metrics(dev_world)
    frozen_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in adult_snap["cells"]
    }
    frozen_b = {
        str(c["id"]): float(c["applied_bend"]) for c in adult_snap["cells"]
    }
    has_hinges = len(adult_snap.get("hinges", ())) > 0

    # 1. train_3dir (0/120/240, t=55..175, with frames for GIF)
    arm_train = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        record_frames=True,
        frame_stride=frame_stride,
    )
    # 2. heldout_3dir (60/180/300, t=55..175)
    arm_heldout = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        HELDOUT_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    # 3. gradient_inverted (invert_field_gradient=True at t=55 on 0/120/240)
    arm_inv = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        invert_field_gradient=True,
        zero_bond_signals=z_sig,
    )
    # 4. mid_flight_switch (0 [55..175] -> 120 [175..295], with frames for GIF)
    arm_switch = _run_switch_arm(
        cppn,
        adult_snap,
        com55,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        switch_to_120=True,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        record_frames=True,
        frame_stride=frame_stride,
    )
    # 5. no_switch_control (0 [55..295])
    arm_no_switch = _run_switch_arm(
        cppn,
        adult_snap,
        com55,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        switch_to_120=False,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    extra_switch: float | None = None
    if (
        arm_switch["status"] == "eligible"
        and arm_no_switch["status"] == "eligible"
    ):
        extra_switch = float(arm_switch["leg2_approach_120deg"]) - float(  # type: ignore[arg-type]
            arm_no_switch["leg2_approach_120deg"]  # type: ignore[arg-type]
        )
    arm_switch["extra_approach_over_no_switch"] = extra_switch

    # 6. signaling_ablated_adult (zero_bond_signals=True at t=55 ONLY; N/A on field_only)
    if config.condition == "field_only":
        arm_sig_abl: dict[str, object] = {
            "status": "not_applicable",
            "reason": "condition_already_field_only",
            "mean_progress": None,
            "min_progress": None,
        }
    else:
        arm_sig_abl = _run_multi_angle_arm(
            cppn,
            adult_snap,
            com55,
            TRAIN_ANGLES_DEG,
            config,
            slot_genome=slot_genome,
            physics_config=base_phys,
            mono_deadline=_mono_dl(),
            zero_field_inputs=z_field,
            zero_bond_signals=True,
        )

    # 7. field_ablated (zero_field_inputs=True at t=55)
    arm_field_abl = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=True,
        zero_bond_signals=z_sig,
        record_com_trace=True,
    )
    # 8. adult_iso (bond_normal_drag=0.0 at t=55)
    arm_iso = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=iso_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    # 9. adult_drive_off (drive_off=True at t=55)
    arm_drive_off = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        drive_off=True,
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
    )
    # 10. adult_frozen_drive (frozen t=55 commands)
    arm_frozen = _run_multi_angle_arm(
        cppn,
        adult_snap,
        com55,
        TRAIN_ANGLES_DEG,
        config,
        slot_genome=slot_genome,
        physics_config=base_phys,
        mono_deadline=_mono_dl(),
        zero_field_inputs=z_field,
        zero_bond_signals=z_sig,
        frozen_contraction_commands=frozen_c,
        frozen_bend_commands=frozen_b,
    )
    # 11. adult_axial_only (hinges=() at t=55)
    if not has_hinges:
        arm_axial: dict[str, object] = {
            "status": "not_applicable",
            "reason": "zero_hinges",
            "mean_progress": None,
            "min_progress": None,
        }
    else:
        arm_axial = _run_multi_angle_arm(
            cppn,
            adult_snap,
            com55,
            TRAIN_ANGLES_DEG,
            config,
            slot_genome=slot_genome,
            physics_config=base_phys,
            mono_deadline=_mono_dl(),
            axial_only=True,
            zero_field_inputs=z_field,
            zero_bond_signals=z_sig,
        )
    # 12. dev_default_interpreter (t=0 redevelopment with InterpreterGenome.default())
    arm_dev_default = evaluate_taxis_candidate(
        genome, InterpreterGenome.default(), config, deadline=deadline
    )

    battery: dict[str, object] = {
        "schema_version": 1,
        "condition": config.condition,
        "sensing_flags": flags,
        "settle_until_interval": config.settle_until_interval,
        "episode_steps": config.episode_steps,
        "beacon_distance": config.beacon_distance,
        "field_sigma": config.field_sigma,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in adult_snap["cells"]],
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": int(slot_genome.differing_loci_from_default()),
        "profile0_active_loci": int(_profile0_active_differing_loci(slot_genome)),
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": adult_snap["bonds"],
        "hinges": adult_snap["hinges"],
        "train_3dir": arm_train,
        "heldout_3dir": arm_heldout,
        "gradient_inverted": arm_inv,
        "mid_flight_switch": arm_switch,
        "no_switch_control": arm_no_switch,
        "signaling_ablated_adult": arm_sig_abl,
        "field_ablated": arm_field_abl,
        "adult_iso": arm_iso,
        "adult_drive_off": arm_drive_off,
        "adult_frozen_drive": arm_frozen,
        "adult_axial_only": arm_axial,
        "dev_default_interpreter": arm_dev_default,
    }
    cls_name, fail_count = classify_taxis_champion(battery)
    battery["classification"] = cls_name
    battery["battery_physics_failures"] = int(fail_count)
    return battery


# ---------------------------------------------------------------------------
# Part A: Hand-Built 25-Input Steering Swimmer (6 Pre-Declared Numeric Checks)
# ---------------------------------------------------------------------------


def _part_a_steering_cppn() -> CPPNGenome:
    """5-cell homogeneous 25->12 steering swimmer with 4-gaussian cross product & state[2] relay."""
    n_cells = 5
    theta = 0.65
    r = 1.25
    a = 0.65
    tx_w = 0.5 * a
    wave_w = 2.5
    steer_bb = 0.9
    steer_cq = 0.95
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
        NodeGene(36, "tanh", 0.0),        # bend (relayed wave + steering bias)
        # Growth length stop & endpoint indicators
        NodeGene(37, "tanh", 6.0 * (n_cells - 1.5)),
        NodeGene(38, "gaussian", 0.0),                  # head (dev_x == 0)
        NodeGene(49, "gaussian", -4.0 * (n_cells - 1)), # tail (dev_x == n_cells - 1)
        # 4 gaussian hidden nodes for smooth 2D cross product C = tx*gy - ty*gx
        NodeGene(41, "gaussian", 0.0),
        NodeGene(42, "gaussian", 0.0),
        NodeGene(43, "gaussian", 0.0),
        NodeGene(44, "gaussian", 0.0),
        # 4 gaussian hidden nodes for smooth 2D dot product D = tx*gx + ty*gy
        NodeGene(51, "gaussian", 0.0),
        NodeGene(52, "gaussian", 0.0),
        NodeGene(53, "gaussian", 0.0),
        NodeGene(54, "gaussian", 0.0),
        # Wave direction selector: +1 head-first (sig0), -1 tail-first (sig1), 0 when field OFF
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
        # Smooth steering bias from cross product C and travel direction
        NodeGene(65, "tanh", 0.0),
        NodeGene(71, "gaussian", 0.0),
        NodeGene(72, "gaussian", 0.0),
        NodeGene(73, "tanh", 0.0),
        # Lateral steering contraction product: s_dir * active_sig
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
        # Head/tail position indicators
        ConnectionGene(0, 38, 4.0),
        ConnectionGene(0, 49, 4.0),
        # Smooth 2D cross product C = tx*gy - ty*gx using local body tangent t = 0.5*(rel0 - rel1)
        ConnectionGene(6, 41, tx_w),
        ConnectionGene(8, 41, -tx_w),
        ConnectionGene(20, 41, -a),
        ConnectionGene(6, 42, tx_w),
        ConnectionGene(8, 42, -tx_w),
        ConnectionGene(20, 42, a),
        ConnectionGene(7, 43, tx_w),
        ConnectionGene(9, 43, -tx_w),
        ConnectionGene(19, 43, -a),
        ConnectionGene(7, 44, tx_w),
        ConnectionGene(9, 44, -tx_w),
        ConnectionGene(19, 44, a),
        # Smooth 2D dot product D = tx*gx + ty*gy
        ConnectionGene(6, 51, tx_w),
        ConnectionGene(8, 51, -tx_w),
        ConnectionGene(19, 51, -a),
        ConnectionGene(6, 52, tx_w),
        ConnectionGene(8, 52, -tx_w),
        ConnectionGene(19, 52, a),
        ConnectionGene(7, 53, tx_w),
        ConnectionGene(9, 53, -tx_w),
        ConnectionGene(20, 53, -a),
        ConnectionGene(7, 54, tx_w),
        ConnectionGene(9, 54, -tx_w),
        ConnectionGene(20, 54, a),
        # Direction gate
        ConnectionGene(51, 55, 25.0),
        ConnectionGene(52, 55, -25.0),
        ConnectionGene(53, 55, 25.0),
        ConnectionGene(54, 55, -25.0),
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
        # Cross-product steering bias
        ConnectionGene(41, 65, -4.0),
        ConnectionGene(42, 65, 4.0),
        ConnectionGene(43, 65, 4.0),
        ConnectionGene(44, 65, -4.0),
        ConnectionGene(65, 71, 0.6),
        ConnectionGene(55, 71, -0.6),
        ConnectionGene(65, 72, 0.6),
        ConnectionGene(55, 72, 0.6),
        ConnectionGene(71, 73, 3.5),
        ConnectionGene(72, 73, -3.5),
        # Bend & contraction actuation
        ConnectionGene(60, 36, wave_w),
        ConnectionGene(73, 36, steer_bb),
        ConnectionGene(73, 66, 0.65),
        ConnectionGene(60, 66, -0.65),
        ConnectionGene(73, 67, 0.65),
        ConnectionGene(60, 67, 0.65),
        ConnectionGene(66, 68, 4.0),
        ConnectionGene(67, 68, -4.0),
        ConnectionGene(68, 32, steer_cq),
    )
    return CPPNGenome(_INPUT_SIZE, _OUTPUT_SIZE, nodes, conns, _OUTPUT_IDS)


def _save_steering_4panel_gif(
    path: Path,
    *,
    cell_ids: Sequence[str],
    bonds: Sequence[Sequence[str]],
    train_arm: Mapping[str, object],
    switch_arm: Mapping[str, object],
    label_prefix: str,
    fps: int = 12,
    keyframe_png_path: Path | None = None,
) -> None:
    """Render 4-panel steering GIF (0 deg, 120 deg, 240 deg, mid-flight 0->120 deg switch)."""
    idx_map = {str(cid): i for i, cid in enumerate(cell_ids)}
    ep_map = train_arm["episodes"]
    assert isinstance(ep_map, Mapping)
    panel_specs = (
        ("Beacon 0 deg (t=55..175)", ep_map["0"]["frames"], False),  # type: ignore[index]
        ("Beacon 120 deg (t=55..175)", ep_map["120"]["frames"], False),  # type: ignore[index]
        ("Beacon 240 deg (t=55..175)", ep_map["240"]["frames"], False),  # type: ignore[index]
        ("Mid-flight switch 0->120 deg (t=55..295)", switch_arm["frames"], True),
    )
    n_frames = max(len(spec[1]) for spec in panel_specs)  # type: ignore[arg-type]

    # Compute square per-panel bounds including body trajectory + beacon direction indicator.
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.8))
    panel_artists = []

    for ax, (title, raw_frames, is_switch) in zip(axes.flat, panel_specs):
        frames_list: list[dict[str, object]] = list(raw_frames)  # type: ignore[arg-type]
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

        # Ghost initial body at t=55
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
        ax.scatter(
            [com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=40, zorder=5
        )

        # Glowing beacon halo + star marker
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
        if is_switch:
            # Show faint reference marker for the inactive beacon on switch panel
            b0_ref = switch_arm["beacon_0"]
            b120_ref = switch_arm["beacon_120"]
            ax.scatter(
                [b0_ref[0], b120_ref[0]],  # type: ignore[index]
                [b0_ref[1], b120_ref[1]],  # type: ignore[index]
                marker="*",
                s=75,
                color="#cccccc",
                edgecolors="#777777",
                zorder=2,
            )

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
                alpha=0.72,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="gold", linewidth=2.4, zorder=5)[0]
        com_dot = ax.plot(
            [], [], color="darkorange", marker="o", markersize=5, zorder=6
        )[0]
        title_obj = ax.set_title(title, fontsize=8.8)
        panel_artists.append(
            (
                frames_list,
                com_pts,
                beacons,
                title,
                is_switch,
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

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Seed cell (c0)", markerfacecolor=_HEAD_COLOR, markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Body cell", markerfacecolor=_CELL_COLOR, markeredgecolor="black", markersize=8),
        Line2D([0], [0], color="gold", lw=2.4, label="COM trail"),
        Line2D([0], [0], marker="*", color="w", label="Active beacon (0/120/240)", markerfacecolor=_BEACON_COLOR, markeredgecolor="black", markersize=11),
        Line2D([0], [0], marker="*", color="w", label="Switched beacon (120 deg)", markerfacecolor=_NEW_BEACON_COLOR, markeredgecolor="black", markersize=11),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.0)
    suptitle = fig.suptitle(label_prefix, fontsize=9.8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        t_ref = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        suptitle.set_text(f"{label_prefix} | frame interval t={t_ref}")
        for (
            frames_list,
            com_pts,
            beacons,
            title,
            is_switch,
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
            is_leg2 = is_switch and fr.get("phase") == "leg2_120deg"
            b_col = _NEW_BEACON_COLOR if is_leg2 else _BEACON_COLOR
            glow_outer.center = (float(b_now[0]), float(b_now[1]))
            glow_inner.center = (float(b_now[0]), float(b_now[1]))
            glow_outer.set_facecolor(b_col)
            glow_inner.set_facecolor(b_col)
            beacon_star.set_data([b_now[0]], [b_now[1]])
            beacon_star.set_color(b_col)

            for line, u, v in b_lines:
                pu, pv = pts[idx_map[u]], pts[idx_map[v]]
                line.set_data([pu[0], pv[0]], [pu[1], pv[1]])
            for circ, pt in zip(circles, pts):
                circ.center = (float(pt[0]), float(pt[1]))
            com_line.set_data(com_pts[: eff_idx + 1, 0], com_pts[: eff_idx + 1, 1])
            com_dot.set_data([com_pts[eff_idx, 0]], [com_pts[eff_idx, 1]])

            dcom = float(np.hypot(*(com_pts[eff_idx] - com_pts[0])))
            d0 = float(np.linalg.norm(com_pts[0] - b_now))
            d_now = float(np.linalg.norm(com_pts[eff_idx] - b_now))
            if is_switch and is_leg2:
                # Mid-flight leg 2 progress relative to switch point (midpoint frame)
                mid_idx = next(
                    (i for i, x in enumerate(frames_list) if x.get("phase") == "leg2_120deg"),
                    0,
                )
                ref_idx = max(0, mid_idx - 1)
                prog = float(
                    np.linalg.norm(com_pts[ref_idx] - b_now) - d_now
                )
                title_obj.set_text(
                    f"{title}\nt={fr['interval']} | ||dCOM||={dcom:.3f}, leg2_app={prog:+.3f}"
                )
            else:
                prog = d0 - d_now
                title_obj.set_text(
                    f"{title}\nt={fr['interval']} | ||dCOM||={dcom:.3f}, prog={prog:+.3f}"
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


def _plot_part_a_mechanism(path: Path, part_a: Mapping[str, object]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8))
    ax_traj, ax_bars = axes

    c1 = part_a["check_1_train_3dir"]
    c2 = part_a["check_2_gradient_inverted"]
    c3 = part_a["check_3_zero_field"]
    c4 = part_a["check_4_adult_iso"]
    c5 = part_a["check_5_signaling_ablated_adult"]
    c6 = part_a["check_6_mid_flight_switch"]
    assert isinstance(c1, Mapping) and isinstance(c2, Mapping) and isinstance(c3, Mapping)
    assert isinstance(c4, Mapping) and isinstance(c5, Mapping) and isinstance(c6, Mapping)

    # Panel 1: COM trajectories for 0, 120, 240 deg + mid-flight switch 0->120 deg
    ep_colors = {"0": "tab:blue", "120": "tab:green", "240": "tab:orange"}
    for ang_key in ("0", "120", "240"):
        ep = c1["episodes"][ang_key]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        bpos = np.asarray(ep["beacon"], dtype=np.float64)
        ax_traj.plot(
            coms[:, 0],
            coms[:, 1],
            color=ep_colors[ang_key],
            linewidth=2.3,
            label=f"Beacon {ang_key} deg (prog={ep['progress']:+.3f})",
        )
        ax_traj.scatter(
            [bpos[0]], [bpos[1]], color=ep_colors[ang_key], marker="*", s=160, edgecolors="black", zorder=5
        )
    sw_coms = np.asarray([f["com"] for f in c6["switch"]["frames"]], dtype=np.float64)  # type: ignore[index]
    ax_traj.plot(
        sw_coms[:, 0],
        sw_coms[:, 1],
        color=_NEW_BEACON_COLOR,
        linestyle="--",
        linewidth=2.2,
        label=f"Switch 0->120 deg (leg2={c6['switch_approach']:+.3f})",
    )
    origin = np.asarray(part_a["com_origin"], dtype=np.float64)
    ax_traj.scatter([origin[0]], [origin[1]], color="black", marker="x", s=70, zorder=6, label="COM(55)")
    ax_traj.set_aspect("equal")
    ax_traj.grid(True, alpha=0.25)
    ax_traj.set_xlabel("x (cell diameters)")
    ax_traj.set_ylabel("y (cell diameters)")
    ax_traj.set_title("Part A: 25-Input Steering Swimmer COM Trails (R=8.0, sigma=8.0)", fontsize=9.5)
    ax_traj.legend(fontsize=7.5, loc="upper right")

    # Zoomed inset near COM(55) so the curved 2D steering trails are clearly readable.
    inset = ax_traj.inset_axes([0.55, 0.06, 0.42, 0.40])
    for ang_key in ("0", "120", "240"):
        ep = c1["episodes"][ang_key]  # type: ignore[index]
        coms = np.asarray([f["com"] for f in ep["frames"]], dtype=np.float64)
        inset.plot(coms[:, 0], coms[:, 1], color=ep_colors[ang_key], linewidth=2.0)
    inset.plot(
        sw_coms[:, 0], sw_coms[:, 1], color=_NEW_BEACON_COLOR, linestyle="--", linewidth=1.9
    )
    inset.scatter([origin[0]], [origin[1]], color="black", marker="x", s=45, zorder=6)
    inset.set_xlim(float(origin[0]) - 1.15, float(origin[0]) + 0.85)
    inset.set_ylim(float(origin[1]) - 0.55, float(origin[1]) + 0.55)
    inset.set_aspect("equal")
    inset.grid(True, alpha=0.25)
    inset.tick_params(labelsize=6.8)
    inset.set_title("Zoomed COM trails", fontsize=7.4)

    # Panel 2: Pre-declared 6-check bar summary
    bar_labels = [
        "Train\nmean\n(>=0.30)",
        "Train\nmin\n(>=0.15)",
        "Grad inv\nmean\n(<=-0.10)",
        "Sig abl\nmean\n(<=0.8x)",
        "Switch\napp\n(>=0.25)",
        "Switch\nextra\n(>=0.25)",
        "Zero\nfield\n(<=1e-12)",
        "Adult\niso\n||dCOM||",
    ]
    bar_vals = [
        float(c1["mean_progress"]),  # type: ignore[arg-type]
        float(c1["min_progress"]),  # type: ignore[arg-type]
        float(c2["mean_progress"]),  # type: ignore[arg-type]
        float(c5["mean_progress"]),  # type: ignore[arg-type]
        float(c6["switch_approach"]),  # type: ignore[arg-type]
        float(c6["extra_approach"]),  # type: ignore[arg-type]
        float(c3["mean_progress"]),  # type: ignore[arg-type]
        float(c4["max_com_displacement"]),  # type: ignore[arg-type]
    ]
    bar_cols = [
        "tab:blue",
        "steelblue",
        "crimson",
        "tab:orange",
        _NEW_BEACON_COLOR,
        "mediumpurple",
        "tab:gray",
        "tab:green",
    ]
    x_i = np.arange(len(bar_labels))
    ax_bars.bar(x_i, bar_vals, color=bar_cols, width=0.60)
    for xi, val in zip(x_i, bar_vals):
        lbl_v = f"{val:.1e}" if abs(val) < 1e-3 else f"{val:+.3f}"
        va = "bottom" if val >= 0.0 else "top"
        dy = 0.02 if val >= 0.0 else -0.025
        ax_bars.text(float(xi), val + dy, lbl_v, ha="center", va=va, fontsize=7.2)
    ax_bars.axhline(0.0, color="black", linewidth=0.9)
    ax_bars.axhline(0.30, color="tab:blue", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_bars.axhline(-0.10, color="crimson", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_bars.set_xticks(x_i, bar_labels, fontsize=7.4)
    ax_bars.set_ylim(-0.56, 1.02)
    ax_bars.set_ylabel("Progress / ||dCOM|| (cell diameters)")
    ax_bars.set_title(
        f"Part A 6-Check Gate: all_passed={part_a['all_passed']} "
        f"(cells={part_a['final_cells']}, hinges={part_a['hinge_count']})",
        fontsize=9.6,
    )
    ax_bars.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 7 Part A: Local FieldChannel + Bond-Signaling Steering Mechanism",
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
    config: TaxisArenaConfig | None = None,
) -> dict[str, object]:
    """Run all 6 pre-declared Part A checks and save JSON, PNG, and 4-panel steering GIF."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = TaxisArenaConfig() if config is None else config
    base_phys = build_taxis_physics_config(cfg)
    iso_phys = build_taxis_physics_config(cfg, bond_normal_drag=0.0, quadratic_drag=0.0)
    cppn = _part_a_steering_cppn()
    default_slots = InterpreterGenome.default()
    dl = time.monotonic() + 120.0

    # Develop t=0..55 with field_source=None.
    dev_world = _TaxisArenaWorld(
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
    morph = _morphology_metrics(dev_world)

    # Check 1: 3 training beacons (0, 120, 240)
    c1_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        record_frames=True,
        frame_stride=3,
    )
    c1_passed = (
        c1_arm["status"] == "eligible"
        and float(c1_arm["mean_progress"]) >= 0.30  # type: ignore[arg-type]
        and float(c1_arm["min_progress"]) >= 0.15  # type: ignore[arg-type]
    )
    c1_arm["passed"] = bool(c1_passed)

    # Bonus diagnostic: held-out 3 beacons (60, 180, 300)
    heldout_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        HELDOUT_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
    )

    # Check 2: gradient_inverted
    c2_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        invert_field_gradient=True,
    )
    c2_passed = (
        c2_arm["status"] == "eligible"
        and float(c2_arm["mean_progress"]) <= -0.10  # type: ignore[arg-type]
    )
    c2_arm["passed"] = bool(c2_passed)

    # Check 3: zero_field_inputs=True
    c3_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_field_inputs=True,
        record_com_trace=True,
    )
    c3_passed = (
        c3_arm["status"] == "eligible"
        and float(c3_arm["mean_progress"]) <= 1e-12  # type: ignore[arg-type]
        and bool(c3_arm.get("trajectories_bit_identical"))
    )
    c3_arm["passed"] = bool(c3_passed)

    # Check 4: adult_iso (bond_normal_drag=0.0)
    c4_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=iso_phys,
        mono_deadline=dl,
    )
    c4_passed = (
        c4_arm["status"] == "eligible"
        and float(c4_arm["max_com_displacement"]) <= 1e-12  # type: ignore[arg-type]
    )
    c4_arm["passed"] = bool(c4_passed)

    # Check 5: signaling_ablated_adult (zero_bond_signals=True applied at t=55 ONLY)
    c5_arm = _run_multi_angle_arm(
        cppn,
        snap55,
        com55,
        TRAIN_ANGLES_DEG,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        zero_bond_signals=True,
    )
    base_mean = (
        float(c1_arm["mean_progress"])  # type: ignore[arg-type]
        if c1_arm["mean_progress"] is not None
        else 0.0
    )
    c5_ratio = (
        None
        if c5_arm["mean_progress"] is None or base_mean <= 0.0
        else float(c5_arm["mean_progress"]) / base_mean  # type: ignore[arg-type]
    )
    c5_passed = (
        c5_arm["status"] == "eligible"
        and c1_arm["status"] == "eligible"
        and float(c5_arm["mean_progress"]) <= 0.80 * base_mean  # type: ignore[arg-type]
    )
    c5_arm["ratio_to_baseline"] = c5_ratio
    c5_arm["passed"] = bool(c5_passed)

    # Check 6: mid_flight_switch (0 -> 120) vs no_switch_control (0 -> 0)
    sw_arm = _run_switch_arm(
        cppn,
        snap55,
        com55,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        switch_to_120=True,
        record_frames=True,
        frame_stride=3,
    )
    ns_arm = _run_switch_arm(
        cppn,
        snap55,
        com55,
        cfg,
        slot_genome=default_slots,
        physics_config=base_phys,
        mono_deadline=dl,
        switch_to_120=False,
    )
    sw_app = (
        None if sw_arm["leg2_approach_120deg"] is None else float(sw_arm["leg2_approach_120deg"])  # type: ignore[arg-type]
    )
    ns_app = (
        None if ns_arm["leg2_approach_120deg"] is None else float(ns_arm["leg2_approach_120deg"])  # type: ignore[arg-type]
    )
    extra_app = None if (sw_app is None or ns_app is None) else (sw_app - ns_app)
    c6_passed = (
        sw_arm["status"] == "eligible"
        and ns_arm["status"] == "eligible"
        and bool(sw_arm["inputs_changed_at_switch"])
        and sw_app is not None
        and extra_app is not None
        and sw_app >= 0.25
        and extra_app >= 0.25
    )
    c6_summary: dict[str, object] = {
        "switch": sw_arm,
        "no_switch_control": ns_arm,
        "switch_approach": sw_app,
        "no_switch_approach": ns_app,
        "extra_approach": extra_app,
        "inputs_changed_at_switch": bool(sw_arm["inputs_changed_at_switch"]),
        "passed": bool(c6_passed),
    }

    all_passed = bool(
        c1_passed and c2_passed and c3_passed and c4_passed and c5_passed and c6_passed
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "all_passed": all_passed,
        "com_origin": com55.tolist(),
        "cell_ids": [str(c["id"]) for c in snap55["cells"]],
        **morph,
        "bond_count": int(morph["bonds"]),
        "hinge_count": int(morph["hinges"]),
        "bonds": snap55["bonds"],
        "hinges": snap55["hinges"],
        "check_1_train_3dir": c1_arm,
        "heldout_3dir_bonus": heldout_arm,
        "check_2_gradient_inverted": c2_arm,
        "check_3_zero_field": c3_arm,
        "check_4_adult_iso": c4_arm,
        "check_5_signaling_ablated_adult": c5_arm,
        "check_6_mid_flight_switch": c6_summary,
    }
    _plot_part_a_mechanism(out / "part_a_taxis_mechanism.png", summary)
    _save_steering_4panel_gif(
        out / "part_a_steering.gif",
        cell_ids=summary["cell_ids"],  # type: ignore[arg-type]
        bonds=summary["bonds"],  # type: ignore[arg-type]
        train_arm=c1_arm,
        switch_arm=sw_arm,
        label_prefix=(
            f"Slice 7 Part A Hand-Built 25-Input Swimmer "
            f"(3dir mean={base_mean:+.3f}, sw={sw_app or 0.0:+.3f})"
        ),
        keyframe_png_path=out / "part_a_steering_keyframe.png",
    )
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Part B: 3-Condition Matched 25-Input Taxis Evolution Harness & Comparator
# ---------------------------------------------------------------------------


def _provenance(deadline: float) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        Path("experiments") / "body_observation" / "neat_taxis_evolution.py",
        Path("experiments") / "body_observation" / "parallel_trials.py",
        Path("experiments") / "body_observation" / "neat_differentiation.py",
        Path("experiments") / "body_observation" / "neat_locomotion.py",
        Path("simulation") / "interpreter_genome.py",
        Path("simulation") / "bending_organism.py",
        Path("simulation") / "differentiated_organism.py",
        Path("simulation") / "minimal_organism.py",
        Path("simulation") / "fields.py",
        Path("simulation") / "interpreter.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("simulation") / "physics" / "repulsion.py",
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


def _config_from_dict(data: Mapping[str, object]) -> TaxisArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return TaxisArenaConfig(
        **raw,  # type: ignore[arg-type]
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def _write_metrics(out_dir: Path, rows: list[tuple[object, ...]]) -> None:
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


def _seeds_tuple(seeds: Sequence[int]) -> tuple[int, ...]:
    if not seeds:
        raise ValueError("seeds must be nonempty")
    out: list[int] = []
    for s in seeds:
        if not isinstance(s, Integral) or isinstance(s, bool) or int(s) < 0:
            raise ValueError(f"invalid seed: {s!r}")
        out.append(int(s))
    if len(set(out)) != len(out):
        raise ValueError("seeds must be unique")
    return tuple(out)


def run_taxis_trial(config: TaxisArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded 25-input Slice 7 taxis evolution trial + 12-arm champion battery."""
    if not isinstance(config, TaxisArenaConfig):
        raise ValueError("config must be a TaxisArenaConfig")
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
        scaffold = _seed_uniform_scaffold(
            config.seed,
            input_size=_INPUT_SIZE,
            output_ids=_OUTPUT_IDS,
            initial_edge_count=config.initial_edge_count,
            min_edges_per_output=config.min_edges_per_output,
        )
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_taxis_field_signaling_slice7",
                "config": asdict(config),
                "sensing_flags": config.sensing_flags(),
                "homogeneous_mode": True,
                "adhesion_config": None,
                "evolves_interpreter": True,
                "selection_uses_species": speciated,
                "speciation_uses_interpreter": False,
                "input_size": _INPUT_SIZE,
                "output_size": _OUTPUT_SIZE,
                "output_ids": list(_OUTPUT_IDS),
                "train_angles_deg": list(TRAIN_ANGLES_DEG),
                "heldout_angles_deg": list(HELDOUT_ANGLES_DEG),
                "classification_theta": TAXIS_CLASSIFICATION_THETA,
                "bending_homogeneous_preset": asdict(BENDING_HOMOGENEOUS_PRESET),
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
                        genome = _initial_uniform_genome(
                            cppn_runner._rng([*words, 0]),
                            scaffold,
                            tracker,
                            input_size=_INPUT_SIZE,
                            output_ids=_OUTPUT_IDS,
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
                            # p1/p2.displacement holds the adapted taxis_score.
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

                    eval_res = evaluate_taxis_candidate(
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
                    # Single selection adapter: pass taxis_score as LocomotionCandidate.displacement
                    # to reuse select_locomotion_parent_pool without modifying neat_locomotion.py.
                    cand_obj = LocomotionCandidate(
                        cid_str,
                        slot,
                        gen_genomes[slot],
                        ev["status"],
                        ev["reason"],
                        ev["taxis_score"],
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
                            "max_taxis_score": float(max(sp_elig)) if sp_elig else 0.0,
                            "median_taxis_score": (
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
                p0_loci_counts = [int(ev["profile0_active_loci"]) for ev in evals_gen]  # type: ignore[index]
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
                        float(np.mean(p0_loci_counts)),
                    )
                )
                _write_metrics(out, metrics)
                _write_csv(out / "species_summary.csv", species_rows)
                cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

                gen_elapsed = time.perf_counter() - gen_t0
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": gen_elapsed,
                        "max_taxis_score": float(max(elig_scores)),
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
        battery = run_taxis_champion_battery(
            best_overall_genome, best_overall_slots, config, deadline=deadline
        )
        battery["champion_id"] = best_overall_info["candidate_id"]
        battery["champion_generation"] = best_overall_info["generation"]
        battery["champion_slot"] = best_overall_info["slot"]
        battery["champion_taxis_score"] = best_overall_info["taxis_score"]
        battery["champion_genotype"] = best_overall_genome.to_dict()
        cppn_runner._write_json(out / "champion_battery.json", battery)

        ab_elapsed = time.perf_counter() - ab_t0
        status["status"] = "completed"
        status["active_candidate"] = None
        status["ablation_elapsed_seconds"] = ab_elapsed
        status["elapsed_seconds"] = time.perf_counter() - started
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


def execute_taxis_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = PRODUCTION_SEEDS,
    conditions: Sequence[Condition] = CONDITIONS,
    replicates: Sequence[str] = PRODUCTION_REPLICATES,
    template: TaxisArenaConfig | None = None,
    suite_timeout_seconds: float = 9000.0,
    max_workers: int = 1,
) -> Path:
    """Execute Slice 7 taxis trials sequentially or in parallel via parallel_trials.py."""
    seeds_t = _seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(CONDITIONS) and len(cond_tuple) == len(CONDITIONS),
        "conditions must be a permutation of CONDITIONS",
    )
    rep_tuple = tuple(str(r) for r in replicates)
    _require(
        rep_tuple in (PRODUCTION_REPLICATES, PILOT_REPLICATES),
        f"replicates must be {PRODUCTION_REPLICATES} or {PILOT_REPLICATES}",
    )
    template = TaxisArenaConfig() if template is None else template
    if not isinstance(template, TaxisArenaConfig):
        raise ValueError("template must be a TaxisArenaConfig")
    if (
        not isinstance(suite_timeout_seconds, Real)
        or isinstance(suite_timeout_seconds, bool)
        or not math.isfinite(float(suite_timeout_seconds))
        or float(suite_timeout_seconds) <= 0.0
    ):
        raise ValueError("suite_timeout_seconds must be positive and finite")
    if (
        not isinstance(max_workers, Integral)
        or isinstance(max_workers, bool)
        or int(max_workers) < 1
    ):
        raise ValueError("max_workers must be an integer >= 1")
    suite_timeout = float(suite_timeout_seconds)

    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=False)
    suite_started = time.perf_counter()
    suite_deadline = suite_started + suite_timeout
    total_trials = len(rep_tuple) * len(cond_tuple) * len(seeds_t)

    content = Path(__file__).read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "template": asdict(template),
        "seeds": list(seeds_t),
        "conditions": list(CONDITIONS),
        "execution_condition_order": list(cond_tuple),
        "replicates": list(rep_tuple),
        "suite_timeout_seconds": suite_timeout,
        "max_workers": int(max_workers),
        "cpu_count": os.cpu_count(),
        "approved_budget": (
            seeds_t == PRODUCTION_SEEDS
            and rep_tuple == PRODUCTION_REPLICATES
            and template == TaxisArenaConfig()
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
        manifest["provenance"] = _provenance(suite_deadline)
        cppn_runner._write_json(root / "suite.json", manifest)

        tasks: list[SuiteTrialTask] = []
        for replicate in rep_tuple:
            for condition in cond_tuple:
                for seed in seeds_t:
                    out = root / replicate / condition / f"seed_{seed}"
                    tasks.append(
                        SuiteTrialTask(
                            label=str(out.relative_to(root)),
                            out_dir=out,
                            config=replace(template, seed=seed, condition=condition),
                            template_trial_timeout=template.trial_timeout_seconds,
                        )
                    )

        run_suite_trials(
            tasks=tasks,
            worker_module="experiments.body_observation.neat_taxis_evolution",
            worker_func="run_taxis_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_taxis_trial,  # type: ignore[arg-type]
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


@dataclass(frozen=True)
class _LoadedTaxisTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    battery: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: TaxisArenaConfig, suite_prov: Mapping[str, object]
) -> _LoadedTaxisTrial:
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
        and cfg_doc["experiment"] == "neat_taxis_field_signaling_slice7"
        and cfg_doc["input_size"] == _INPUT_SIZE
        and cfg_doc["output_size"] == _OUTPUT_SIZE
        and cfg_doc["max_connections_counts"] == "enabled"
        and cfg_doc["speciation_uses_interpreter"] is False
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
    battery = _read_json(path / "champion_battery.json")

    iso_arm = battery["adult_iso"]
    iso_max = iso_arm.get("max_com_displacement")
    _require(
        iso_max is None or float(iso_max) <= 1e-12,
        f"{path}: adult_iso displacement exceeded 1e-12 invariance bound",
    )
    field_abl = battery["field_ablated"]
    if field_abl["status"] == "eligible":
        _require(
            float(field_abl["mean_progress"]) <= 1e-12
            and bool(field_abl.get("trajectories_bit_identical")),
            f"{path}: field_ablated sanity failed",
        )
    if expected_cfg.condition == "field_only":
        _require(
            battery["signaling_ablated_adult"]["status"] == "not_applicable",
            f"{path}: field_only signaling_ablated_adult must be not_applicable",
        )
    recomputed_cls, recomputed_fails = classify_taxis_champion(battery)
    _require(
        recomputed_cls == battery["classification"]
        and recomputed_fails == int(battery["battery_physics_failures"]),
        f"{path}: champion classification mismatch",
    )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    inelig_reasons: Counter[str] = Counter()
    default_interp_dict = InterpreterGenome.default().to_dict()
    max_blind_score: float | None = None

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
                row["taxis_score"] is None,
                f"{path}: ineligible candidate must have taxis_score=None",
            )
            inelig_reasons[str(row["reason"])] += 1
        elif expected_cfg.condition == "blind_control":
            sc = float(row["taxis_score"])
            max_blind_score = sc if max_blind_score is None else max(max_blind_score, sc)
            _require(
                sc <= 1e-12,
                f"{path}: blind_control candidate {row['candidate_id']} exceeded 1e-12 ({sc})",
            )
        rows.append(row)

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    best_score_overall = float(np.max(metrics["max_taxis_score"]))

    def _opt_float(v: object) -> float | None:
        return None if v is None else float(v)  # type: ignore[arg-type]

    tr_ep = battery["train_3dir"]["episodes"]
    ho_ep = battery["heldout_3dir"]["episodes"]
    trial_summary: dict[str, object] = {
        "condition": expected_cfg.condition,
        "seed": expected_cfg.seed,
        "elapsed_seconds": float(status["elapsed_seconds"]),
        "ablation_elapsed_seconds": float(status["ablation_elapsed_seconds"]),
        "initial_max_taxis_score": float(metrics["max_taxis_score"][0]),
        "final_max_taxis_score": float(metrics["max_taxis_score"][-1]),
        "best_overall_taxis_score": best_score_overall,
        "final_median_taxis_score": float(metrics["median_taxis_score"][-1]),
        "final_species_count": int(metrics["species_count"][-1]),
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_mean_episode_displacement": float(
            metrics["mean_episode_displacement"][-1]
        ),
        "final_mean_differing_slot_loci": float(
            metrics["mean_differing_slot_loci"][-1]
        ),
        "final_mean_profile0_active_loci": float(
            metrics["mean_profile0_active_loci"][-1]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "max_blind_eligible_score": max_blind_score,
        "champion_id": battery["champion_id"],
        "champion_classification": battery["classification"],
        "champion_battery_physics_failures": int(battery["battery_physics_failures"]),
        "champion_cells": int(battery["final_cells"]),
        "champion_bonds": int(battery["bond_count"]),
        "champion_hinges": int(battery["hinge_count"]),
        "champion_differing_slot_loci": int(battery["differing_slot_loci"]),
        "champion_profile0_active_loci": int(battery["profile0_active_loci"]),
        "champion_train_mean": _opt_float(battery["train_3dir"]["mean_progress"]),
        "champion_train_min": _opt_float(battery["train_3dir"]["min_progress"]),
        "champion_train_0deg": _opt_float(tr_ep["0"]["progress"]),
        "champion_train_120deg": _opt_float(tr_ep["120"]["progress"]),
        "champion_train_240deg": _opt_float(tr_ep["240"]["progress"]),
        "champion_heldout_mean": _opt_float(battery["heldout_3dir"]["mean_progress"]),
        "champion_heldout_min": _opt_float(battery["heldout_3dir"]["min_progress"]),
        "champion_heldout_60deg": _opt_float(ho_ep["60"]["progress"]),
        "champion_heldout_180deg": _opt_float(ho_ep["180"]["progress"]),
        "champion_heldout_300deg": _opt_float(ho_ep["300"]["progress"]),
        "champion_gradient_inverted": _opt_float(
            battery["gradient_inverted"]["mean_progress"]
        ),
        "champion_switch_approach": _opt_float(
            battery["mid_flight_switch"]["leg2_approach_120deg"]
        ),
        "champion_no_switch_approach": _opt_float(
            battery["no_switch_control"]["leg2_approach_120deg"]
        ),
        "champion_switch_extra": _opt_float(
            battery["mid_flight_switch"]["extra_approach_over_no_switch"]
        ),
        "champion_signaling_ablated": _opt_float(
            battery["signaling_ablated_adult"]["mean_progress"]
        ),
        "champion_signaling_ablated_status": str(
            battery["signaling_ablated_adult"]["status"]
        ),
        "champion_field_ablated": _opt_float(
            battery["field_ablated"]["mean_progress"]
        ),
        "champion_adult_iso_status": str(battery["adult_iso"]["status"]),
        "champion_adult_iso_max_disp": _opt_float(
            battery["adult_iso"].get("max_com_displacement")
        ),
        "champion_adult_drive_off": _opt_float(
            battery["adult_drive_off"]["mean_progress"]
        ),
        "champion_adult_frozen_drive": _opt_float(
            battery["adult_frozen_drive"]["mean_progress"]
        ),
        "champion_adult_axial_only": _opt_float(
            battery["adult_axial_only"]["mean_progress"]
        ),
        "champion_adult_axial_only_status": str(
            battery["adult_axial_only"]["status"]
        ),
        "champion_dev_default_interpreter": _opt_float(
            battery["dev_default_interpreter"]["taxis_score"]
        ),
    }
    return _LoadedTaxisTrial(
        rows=rows,
        initial_pairs=initial_pairs,
        tracker=tracker_dict,
        parent_pools=parent_pools,
        species_csv=species_csv,
        battery=battery,
        metrics=metrics,
        summary=trial_summary,
    )


def verify_champion_replay(
    battery: Mapping[str, object],
    config: TaxisArenaConfig,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Independently reconstruct champion genotypes and verify deterministic replay equality."""
    genome = NEATGenome.from_dict(battery["champion_genotype"])  # type: ignore[arg-type]
    slot_genome = InterpreterGenome.from_dict(battery["interpreter_genotype"])  # type: ignore[arg-type]
    eval_res = evaluate_taxis_candidate(genome, slot_genome, config, deadline=deadline)
    _require(
        eval_res["status"] == "eligible"
        and eval_res["taxis_score"] == battery["champion_taxis_score"],
        f"champion evaluate replay mismatch: {eval_res['taxis_score']} != {battery['champion_taxis_score']}",
    )
    replayed = run_taxis_champion_battery(
        genome, slot_genome, config, deadline=deadline
    )
    replayed["champion_id"] = battery["champion_id"]
    replayed["champion_generation"] = battery["champion_generation"]
    replayed["champion_slot"] = battery["champion_slot"]
    replayed["champion_taxis_score"] = battery["champion_taxis_score"]
    replayed["champion_genotype"] = battery["champion_genotype"]
    _require(
        replayed == battery,
        f"champion 12-arm battery replay mismatch for {config.condition} seed {config.seed}",
    )
    return {
        "condition": config.condition,
        "seed": config.seed,
        "champion_id": battery["champion_id"],
        "taxis_score": float(eval_res["taxis_score"]),  # type: ignore[arg-type]
        "classification": str(replayed["classification"]),
        "matched": True,
    }


def _select_gif_representative(
    entries: Sequence[tuple[str, int, dict[str, object]]]
) -> tuple[dict[str, object], str, dict[str, object]]:
    """Select the highest-scoring champion (preferring multi_direction_taxis, then non-blind)."""
    if not entries:
        raise ValueError("entries must be nonempty")
    cls_rank = {
        "multi_direction_taxis": 2,
        "partial_or_gated_taxis": 1,
        "non_tactic": 0,
    }
    cond_rank = {
        "field_plus_signaling": 2,
        "field_only": 1,
        "blind_control": 0,
    }

    def _key(item: tuple[str, int, dict[str, object]]) -> tuple[int, float, int, int]:
        cond, seed, bat = item
        sc = bat["train_3dir"]["mean_progress"]
        sc_f = -1e9 if sc is None else float(sc)
        return (
            cls_rank.get(str(bat["classification"]), 0),
            sc_f,
            cond_rank.get(cond, 0),
            -int(seed),
        )

    cond, seed, chosen = max(entries, key=_key)
    sc = chosen["train_3dir"]["mean_progress"]
    sc_s = "n/a" if sc is None else f"{float(sc):+.3f}"
    label = (
        f"Best Slice 7 champion: {cond} s{seed} ({chosen['champion_id']}, "
        f"{chosen['classification']}, c={chosen['final_cells']}, h={chosen['hinge_count']}, "
        f"3dir={sc_s})"
    )
    return (
        chosen,
        label,
        {
            "condition": cond,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "classification": chosen["classification"],
            "train_mean": None if sc is None else float(sc),
        },
    )


def _plot_evolution_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: Mapping[tuple[str, int], Mapping[str, np.ndarray]],
    per_trial: Sequence[Mapping[str, object]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    colors = {
        "field_plus_signaling": "tab:blue",
        "field_only": "tab:orange",
        "blind_control": "tab:gray",
    }
    labels = {
        "field_plus_signaling": "field_plus_signaling (Field + Bond Signal)",
        "field_only": "field_only (Field ON, Signal=0)",
        "blind_control": "blind_control (Field=0, Signal ON)",
    }
    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_curve, ax_gen, ax_abl, ax_cls = axes.flat

    # Panel (0, 0): Generation max taxis_score curves
    for cond in CONDITIONS:
        stack = np.vstack([curves[(cond, s)]["max_taxis_score"] for s in seeds])
        for idx in range(len(seeds)):
            ax_curve.plot(
                generations, stack[idx], color=colors[cond], alpha=0.25, linewidth=1.0
            )
        ax_curve.plot(
            generations,
            np.mean(stack, axis=0),
            color=colors[cond],
            linewidth=2.4,
            label=labels[cond],
        )
    ax_curve.axhline(0.0, color="black", linewidth=0.8)
    ax_curve.axhline(TAXIS_CLASSIFICATION_THETA, color="crimson", linestyle="--", linewidth=1.1, label="theta=0.25")
    ax_curve.set(
        title="Generation max taxis_score (mean progress over 0/120/240 deg)",
        xlabel="Generation",
        ylabel="taxis_score (cell diameters)",
    )
    ax_curve.legend(fontsize=7.6)
    ax_curve.grid(alpha=0.3)

    # Panel (0, 1): Champion train vs held-out vs inverted mean progress per condition
    x_c = np.arange(len(CONDITIONS))
    w = 0.25
    for offset, key, lbl, col in (
        (-w, "champion_train_mean", "train 3-dir (0/120/240)", "tab:blue"),
        (0.0, "champion_heldout_mean", "held-out 3-dir (60/180/300)", "tab:green"),
        (w, "champion_gradient_inverted", "gradient inverted", "crimson"),
    ):
        means = []
        for cond in CONDITIONS:
            vals = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["condition"] == cond and r[key] is not None
            ]
            means.append(float(np.mean(vals)) if vals else 0.0)
        ax_gen.bar(x_c + offset, means, width=w, color=col, label=lbl)
    ax_gen.axhline(0.0, color="black", linewidth=0.8)
    ax_gen.axhline(TAXIS_CLASSIFICATION_THETA, color="crimson", linestyle=":", linewidth=1.0)
    ax_gen.set_xticks(x_c, list(CONDITIONS), fontsize=8.0)
    ax_gen.set_ylabel("Mean progress (cell diameters)")
    ax_gen.set_title("Champion generalization: train vs held-out vs inverted")
    ax_gen.legend(fontsize=7.6)
    ax_gen.grid(alpha=0.3, axis="y")

    # Panel (1, 0): Champion causal ablations (field_plus_signaling & field_only)
    abl_keys = (
        ("champion_train_mean", "train\n3-dir"),
        ("champion_signaling_ablated", "sig\nabl"),
        ("champion_adult_axial_only", "axial\nonly"),
        ("champion_adult_frozen_drive", "frozen\ndrive"),
        ("champion_field_ablated", "field\nabl"),
        ("champion_dev_default_interpreter", "default\ninterp"),
        ("champion_switch_extra", "switch\nextra"),
    )
    x_a = np.arange(len(abl_keys))
    bw = 0.36
    for idx_c, cond in enumerate(("field_plus_signaling", "field_only")):
        vals = []
        for key, _ in abl_keys:
            vs = [
                float(r[key])  # type: ignore[arg-type]
                for r in per_trial
                if r["condition"] == cond and r[key] is not None
            ]
            vals.append(float(np.mean(vs)) if vs else 0.0)
        ax_abl.bar(
            x_a + (idx_c - 0.5) * bw,
            vals,
            width=bw,
            color=colors[cond],
            label=cond,
        )
    ax_abl.axhline(0.0, color="black", linewidth=0.8)
    ax_abl.set_xticks(x_a, [lbl for _, lbl in abl_keys], fontsize=7.6)
    ax_abl.set_ylabel("Mean progress / extra approach")
    ax_abl.set_title("Champion causal ablations (mean across seeds; N/A omitted)")
    ax_abl.legend(fontsize=7.8)
    ax_abl.grid(alpha=0.3, axis="y")

    # Panel (1, 1): Classification counts per condition
    cls_order = ("multi_direction_taxis", "partial_or_gated_taxis", "non_tactic")
    cls_colors = {
        "multi_direction_taxis": "tab:green",
        "partial_or_gated_taxis": "tab:orange",
        "non_tactic": "tab:gray",
    }
    bottoms = np.zeros(len(CONDITIONS), dtype=np.float64)
    for cls_name in cls_order:
        counts = np.array(
            [
                sum(
                    1
                    for r in per_trial
                    if r["condition"] == cond and r["champion_classification"] == cls_name
                )
                for cond in CONDITIONS
            ],
            dtype=np.float64,
        )
        ax_cls.bar(
            x_c, counts, bottom=bottoms, color=cls_colors[cls_name], width=0.55, label=cls_name
        )
        bottoms += counts
    ax_cls.set_xticks(x_c, list(CONDITIONS), fontsize=8.0)
    ax_cls.set_ylabel("Trial champions (count)")
    ax_cls.set_ylim(0, max(1.0, float(len(seeds)) + 0.5))
    ax_cls.set_title("Pre-declared champion classification counts (theta=0.25)")
    ax_cls.legend(fontsize=7.8)
    ax_cls.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Strategy D Slice 7: FieldChannel Sensing + Bond-Signaling Taxis Evolution",
        fontsize=11.5,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def compare_taxis_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float = 600.0,
    verify_replays: bool = True,
) -> dict[str, object]:
    """Read-only semantic comparator, independent champion replay verifier, and PNG/GIF renderer."""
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
        replicates = tuple(str(r) for r in manifest["replicates"])
        _require(
            replicates in (PRODUCTION_REPLICATES, PILOT_REPLICATES),
            f"unsupported replicates in suite.json: {replicates}",
        )
        expected_trials = len(seeds) * len(CONDITIONS) * len(replicates)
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
            Path("experiments") / "body_observation" / "neat_taxis_evolution.py"
        )
        current_prov = _provenance_identity(_provenance(deadline))
        current_core = [
            s for s in current_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        suite_core = [
            s for s in suite_prov["sources"] if s["path"] != self_rel  # type: ignore[index]
        ]
        _require(current_core == suite_core, "comparison requires unchanged core sources")

        curves: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        battery_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        replay_records: list[dict[str, object]] = []
        restored_genotypes = 0
        has_repeat = replicates == PILOT_REPLICATES

        for seed in seeds:
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_best: dict[str, float] = {}
            seed_heldout: dict[str, float | None] = {}
            seed_cls: dict[str, str] = {}

            for condition in CONDITIONS:
                cppn_runner._remaining(deadline)
                cfg = replace(template, seed=seed, condition=condition)
                first = _load_and_verify_trial(
                    root / "first" / condition / f"seed_{seed}", cfg, suite_prov
                )
                restored_genotypes += len(first.rows)

                if has_repeat:
                    repeat = _load_and_verify_trial(
                        root / "repeat" / condition / f"seed_{seed}", cfg, suite_prov
                    )
                    restored_genotypes += len(repeat.rows)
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
                        first.battery == repeat.battery,
                        f"champion_battery mismatch: {condition}, seed {seed}",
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
                    del repeat

                if seed_init_ref is None:
                    seed_init_ref = first.initial_pairs
                else:
                    _require(
                        first.initial_pairs == seed_init_ref,
                        f"initial population mismatch across conditions: seed {seed}",
                    )

                if verify_replays:
                    cppn_runner._remaining(deadline)
                    replay_records.append(
                        verify_champion_replay(first.battery, cfg, deadline=deadline)
                    )

                curves[(condition, seed)] = first.metrics
                battery_entries.append((condition, seed, first.battery))
                per_trial.append(first.summary)
                seed_best[condition] = float(
                    first.summary["best_overall_taxis_score"]  # type: ignore[arg-type]
                )
                seed_heldout[condition] = (
                    None
                    if first.summary["champion_heldout_mean"] is None
                    else float(first.summary["champion_heldout_mean"])  # type: ignore[arg-type]
                )
                seed_cls[condition] = str(first.summary["champion_classification"])
                del first

            paired.append(
                {
                    "seed": seed,
                    "best_field_plus_signaling": seed_best["field_plus_signaling"],
                    "best_field_only": seed_best["field_only"],
                    "best_blind_control": seed_best["blind_control"],
                    "fps_minus_field_only": seed_best["field_plus_signaling"]
                    - seed_best["field_only"],
                    "fps_minus_blind": seed_best["field_plus_signaling"]
                    - seed_best["blind_control"],
                    "field_only_minus_blind": seed_best["field_only"]
                    - seed_best["blind_control"],
                    "heldout_field_plus_signaling": seed_heldout["field_plus_signaling"],
                    "heldout_field_only": seed_heldout["field_only"],
                    "class_field_plus_signaling": seed_cls["field_plus_signaling"],
                    "class_field_only": seed_cls["field_only"],
                    "class_blind_control": seed_cls["blind_control"],
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_evolution_comparison(
            out / "taxis_evolution_comparison.png", seeds, curves, per_trial
        )
        cppn_runner._remaining(deadline)
        gif_bat, gif_label, gif_meta = _select_gif_representative(battery_entries)
        _save_steering_4panel_gif(
            out / "best_taxis_3dir.gif",
            cell_ids=gif_bat["cell_ids"],  # type: ignore[arg-type]
            bonds=gif_bat["bonds"],  # type: ignore[arg-type]
            train_arm=gif_bat["train_3dir"],  # type: ignore[arg-type]
            switch_arm=gif_bat["mid_flight_switch"],  # type: ignore[arg-type]
            label_prefix=gif_label,
            keyframe_png_path=out / "best_taxis_3dir_keyframe.png",
        )
        cppn_runner._remaining(deadline)

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in CONDITIONS:
            c_rows = [r for r in per_trial if r["condition"] == cond]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["champion_adult_iso_max_disp"])  # type: ignore[arg-type]
                for r in c_rows
                if r["champion_adult_iso_max_disp"] is not None
            ]
            cls_counts = Counter(str(r["champion_classification"]) for r in c_rows)
            condition_aggregates[cond] = {
                "mean_best_taxis_score": float(
                    np.mean([r["best_overall_taxis_score"] for r in c_rows])
                ),
                "max_best_taxis_score": float(
                    np.max([r["best_overall_taxis_score"] for r in c_rows])
                ),
                "mean_champion_train_mean": _mean_opt("champion_train_mean"),
                "mean_champion_heldout_mean": _mean_opt("champion_heldout_mean"),
                "mean_champion_gradient_inverted": _mean_opt(
                    "champion_gradient_inverted"
                ),
                "mean_champion_switch_approach": _mean_opt("champion_switch_approach"),
                "mean_champion_switch_extra": _mean_opt("champion_switch_extra"),
                "mean_champion_signaling_ablated": _mean_opt(
                    "champion_signaling_ablated"
                ),
                "mean_champion_adult_axial_only": _mean_opt(
                    "champion_adult_axial_only"
                ),
                "mean_champion_adult_frozen_drive": _mean_opt(
                    "champion_adult_frozen_drive"
                ),
                "mean_champion_dev_default_interpreter": _mean_opt(
                    "champion_dev_default_interpreter"
                ),
                "max_champion_adult_iso_disp": (
                    float(np.max(iso_vals)) if iso_vals else None
                ),
                "adult_iso_eligible_count": int(
                    sum(1 for r in c_rows if r["champion_adult_iso_status"] == "eligible")
                ),
                "classification_counts": dict(cls_counts),
                "total_ineligible_first": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "mean_final_cells": float(
                    np.mean([r["final_mean_cells"] for r in c_rows])
                ),
                "mean_final_hinges": float(
                    np.mean([r["final_mean_hinges"] for r in c_rows])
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
            "gif_representative": gif_meta,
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


def run_stage0_pilot(
    pilot_root: str | Path,
    *,
    max_workers: int = 6,
    suite_timeout_seconds: float = 9000.0,
) -> dict[str, object]:
    """Run Stage-0 Pilot (Part A + seed 0 x 3 conditions x 2 reps = 6 trials) and evaluate gates."""
    root = Path(pilot_root)
    root.mkdir(parents=True, exist_ok=False)
    template = TaxisArenaConfig()

    print("[Pilot] Running Part A (6 deterministic checks + GIF)...", flush=True)
    part_a = run_part_a_diagnostics(root / "part_a", config=template)
    print(
        f"[Pilot] Part A done: all_passed={part_a['all_passed']}, "
        f"c1_mean={part_a['check_1_train_3dir']['mean_progress']:.4f}, "
        f"c1_min={part_a['check_1_train_3dir']['min_progress']:.4f}, "
        f"c2_inv={part_a['check_2_gradient_inverted']['mean_progress']:.4f}, "
        f"c5_sig={part_a['check_5_signaling_ablated_adult']['mean_progress']:.4f}, "
        f"c6_sw={part_a['check_6_mid_flight_switch']['switch_approach']:.4f}, "
        f"c6_ex={part_a['check_6_mid_flight_switch']['extra_approach']:.4f}",
        flush=True,
    )

    print(
        f"[Pilot] Running seed 0 x 3 conditions x 2 reps = 6 trials (workers={max_workers})...",
        flush=True,
    )
    execute_taxis_suite(
        root / "runs",
        seeds=(0,),
        conditions=CONDITIONS,
        replicates=PILOT_REPLICATES,
        template=template,
        suite_timeout_seconds=suite_timeout_seconds,
        max_workers=max_workers,
    )
    summary = compare_taxis_suite(
        root / "runs",
        root / "analysis",
        compare_timeout_seconds=600.0,
        verify_replays=True,
    )

    all_trial_timings: list[dict[str, object]] = []
    for rep in PILOT_REPLICATES:
        for cond in CONDITIONS:
            st = _read_json(root / "runs" / rep / cond / "seed_0" / "status.json")
            all_trial_timings.append(
                {
                    "replicate": rep,
                    "condition": cond,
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

    per_trial_first = {
        str(r["condition"]): r for r in summary["per_trial"]  # type: ignore[union-attr]
    }
    blind_max = per_trial_first["blind_control"]["max_blind_eligible_score"]
    blind_ok = blind_max is not None and float(blind_max) <= 1e-12
    all_iso_ok = all(
        per_trial_first[c]["champion_adult_iso_status"] == "eligible"
        and per_trial_first[c]["champion_adult_iso_max_disp"] is not None
        and float(per_trial_first[c]["champion_adult_iso_max_disp"]) <= 1e-12
        for c in CONDITIONS
    )

    gates = {
        "part_a_all_passed": bool(part_a["all_passed"]),
        "all_6_trials_completed_and_parity": bool(
            summary["trials"] == 6
            and summary["repeat_matches"] is True
            and summary["initial_populations_match"] is True
            and summary["champion_replay_matches"] is True
        ),
        "blind_control_all_eligible_le_1e_12": bool(blind_ok),
        "all_champion_adult_iso_le_1e_12": bool(all_iso_ok),
        "trial_timeout_margin_3x": bool(
            max_pilot_trial_seconds * 3.0 <= template.trial_timeout_seconds
        ),
        "projected_production_wallclock_le_55m": bool(
            projected_production_seconds <= 55.0 * 60.0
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
        "trial_timings": all_trial_timings,
        "first_replicate_stats": {
            cond: {
                "best_overall_taxis_score": float(
                    per_trial_first[cond]["best_overall_taxis_score"]
                ),
                "champion_classification": str(
                    per_trial_first[cond]["champion_classification"]
                ),
                "champion_train_mean": per_trial_first[cond]["champion_train_mean"],
                "champion_heldout_mean": per_trial_first[cond]["champion_heldout_mean"],
                "champion_gradient_inverted": per_trial_first[cond][
                    "champion_gradient_inverted"
                ],
                "champion_switch_approach": per_trial_first[cond][
                    "champion_switch_approach"
                ],
                "champion_switch_extra": per_trial_first[cond]["champion_switch_extra"],
                "champion_signaling_ablated": per_trial_first[cond][
                    "champion_signaling_ablated"
                ],
                "champion_adult_iso_status": per_trial_first[cond][
                    "champion_adult_iso_status"
                ],
                "champion_adult_iso_max_disp": per_trial_first[cond][
                    "champion_adult_iso_max_disp"
                ],
                "champion_battery_physics_failures": int(
                    per_trial_first[cond]["champion_battery_physics_failures"]
                ),
                "total_ineligible": int(per_trial_first[cond]["total_ineligible"]),
            }
            for cond in CONDITIONS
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
        help="Run ONLY Part A (6 deterministic checks + PNG + 4-panel steering GIF).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run Stage-0 Pilot (Part A + seed 0 x 3 conditions x 2 reps = 6 trials) and evaluate gates.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute Part A + 12-trial Slice 7 production suite + independent champion replays.",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=9000.0,
        help="Cooperative suite-wide deadline in seconds (default: 9000.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=600.0,
        help="Cooperative comparison/replay/plotting deadline in seconds (default: 600.0).",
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
                    "check_1_mean": part_a["check_1_train_3dir"]["mean_progress"],
                    "check_1_min": part_a["check_1_train_3dir"]["min_progress"],
                    "heldout_mean": part_a["heldout_3dir_bonus"]["mean_progress"],
                    "heldout_min": part_a["heldout_3dir_bonus"]["min_progress"],
                    "check_2_inv_mean": part_a["check_2_gradient_inverted"]["mean_progress"],
                    "check_3_zero_field": part_a["check_3_zero_field"]["mean_progress"],
                    "check_3_bit_identical": part_a["check_3_zero_field"][
                        "trajectories_bit_identical"
                    ],
                    "check_4_adult_iso_max": part_a["check_4_adult_iso"][
                        "max_com_displacement"
                    ],
                    "check_5_sig_abl_mean": part_a["check_5_signaling_ablated_adult"][
                        "mean_progress"
                    ],
                    "check_5_ratio": part_a["check_5_signaling_ablated_adult"][
                        "ratio_to_baseline"
                    ],
                    "check_6_sw_app": part_a["check_6_mid_flight_switch"][
                        "switch_approach"
                    ],
                    "check_6_extra": part_a["check_6_mid_flight_switch"][
                        "extra_approach"
                    ],
                    "check_6_inputs_changed": part_a["check_6_mid_flight_switch"][
                        "inputs_changed_at_switch"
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
        execute_taxis_suite(
            root / "runs",
            seeds=PRODUCTION_SEEDS,
            conditions=CONDITIONS,
            replicates=PRODUCTION_REPLICATES,
            suite_timeout_seconds=args.suite_timeout,
            max_workers=args.workers,
        )
        out_dir = root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_taxis_suite(
            root / "runs",
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    else:
        out_dir = (
            args.run_root / "analysis" if args.out_dir is None else args.out_dir
        )
        summary = compare_taxis_suite(
            args.run_root / "runs"
            if (args.run_root / "runs" / "suite.json").exists()
            else args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
            verify_replays=True,
        )
    print(
        f"Slice 7 taxis suite completed: {summary['trials']} trials verified, "
        f"replays={summary['champion_replays_verified']} "
        f"(matched={summary['champion_replay_matches']}), "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
