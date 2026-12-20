"""Step 2-B ProfiledInterpreter slot-assignment evolution & exaptation suite."""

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
    compute_trajectory_metrics,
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
    "interp_diff_full",
    "fixed_diff_full",
    "interp_homo_full",
    "interp_diff_asexual",
]
CONDITIONS: tuple[Condition, ...] = (
    "interp_diff_full",
    "fixed_diff_full",
    "interp_homo_full",
    "interp_diff_asexual",
)
SEEDS: tuple[int, ...] = (0, 1, 2)
REPLICATES: tuple[str, ...] = ("first", "repeat")

_INPUT_SIZE = 18
_OUTPUT_SIZE = 12
_OUTPUT_IDS: tuple[int, ...] = tuple(range(18, 30))
_INITIAL_EDGE_COUNT = 72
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
    "mean_hinges",
    "mean_stem_cells",
    "mean_muscle_cells",
    "mean_skeleton_cells",
    "mean_differing_slot_loci",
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
class InterpreterArenaConfig:
    seed: int = 0
    condition: Condition = "interp_diff_full"
    population_size: int = 16
    generations: int = 15
    selected_parents: int = 6
    crossover_prob: float = 0.75
    interspecies_mate_prob: float = 0.10
    slot_mutation_prob: float = 0.05
    control_steps: int = 265
    growth_until_interval: int = 35
    measure_start_interval: int = 145
    initial_edge_count: int = _INITIAL_EDGE_COUNT
    min_edges_per_output: int = 6
    weight_init_scale: float = 1.5
    bias_init_scale: float = 1.0
    max_cells: int = 16
    rollout_seed: int = 0
    rollout_timeout_seconds: float = 30.0
    trial_timeout_seconds: float = 900.0
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    mutation: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.08, 0.15, 0.15)
    )
    structural: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(0.12, 0.18, 12, 108, 1.5)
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
        for p_name in ("crossover_prob", "interspecies_mate_prob", "slot_mutation_prob"):
            raw_p = getattr(self, p_name)
            if not isinstance(raw_p, Real) or isinstance(raw_p, bool):
                raise ValueError(f"{p_name} must be a real number in [0, 1]")
            p_val = float(raw_p)
            if not math.isfinite(p_val) or not 0.0 <= p_val <= 1.0:
                raise ValueError(f"{p_name} must be in [0, 1]")
            object.__setattr__(self, p_name, p_val)
        eff_cross = (
            0.0 if self.condition == "interp_diff_asexual" else self.crossover_prob
        )
        if eff_cross > 0.0 and self.selected_parents < 2:
            raise ValueError("crossover requires selected_parents >= 2")
        for t_name in (
            "rollout_timeout_seconds",
            "trial_timeout_seconds",
            "weight_init_scale",
            "drag",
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


def build_interpreter_physics_config(
    config: InterpreterArenaConfig,
) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=0.01,
        drag=config.drag,
        spring_stiffness=BENDING_HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=100.0,
        max_strain=BENDING_HOMOGENEOUS_PRESET.max_strain,
        max_cells=config.max_cells,
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=0.35,
        max_bond_ratio=2.2,
        bond_normal_drag=config.bond_normal_drag,
        quadratic_drag=config.quadratic_drag,
    )


class _InterpreterArenaWorld(BendingOrganismWorld):
    """Unclamped arena world supporting custom InterpreterGenome and adult frozen commands."""

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        slot_genome: InterpreterGenome | None = None,
        seed: int = 0,
        drive_off: bool = False,
        max_cells: int = 16,
        physics_config: InertialPhysicsConfig | None = None,
        homogeneous_mode: bool = False,
        axial_only: bool = False,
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
            physics_dt=0.01,
            drive_off=drive_off,
            max_cells=max_cells,
            physics_config=physics_config,
            homogeneous_mode=homogeneous_mode,
            axial_only=axial_only,
            slot_genome=slot_genome,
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


def _morphology_and_tissue_metrics(world: BendingOrganismWorld) -> dict[str, object]:
    n_cells = len(world.cells)
    if n_cells == 0:
        return {
            "final_cells": 0,
            "bonds": 0,
            "hinges": 0,
            "max_degree": 0,
            "branch_cells": 0,
            "body_radius_gyration": 0.0,
            "stem_cells": 0,
            "muscle_cells": 0,
            "skeleton_cells": 0,
        }
    bonds = world.physics_solver.bonds
    hinges = world.physics_solver.hinges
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
        "hinges": len(hinges),
        "max_degree": int(max_deg),
        "branch_cells": int(branch_cells),
        "body_radius_gyration": rg,
        "stem_cells": int(prof_counts[0]),
        "muscle_cells": int(prof_counts[1]),
        "skeleton_cells": int(prof_counts[2]),
    }


def evaluate_interpreter_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: InterpreterArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
    world_factory: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Run one single continuous unclamped 265-step rollout; pure displacement fitness."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    phys = (
        build_interpreter_physics_config(config)
        if physics_override is None
        else physics_override
    )
    is_homo = config.condition == "interp_homo_full"
    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    factory = _InterpreterArenaWorld if world_factory is None else world_factory
    world = factory(
        genome.to_cppn(),
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=phys,
        homogeneous_mode=is_homo,
        axial_only=False,
        growth_until_interval=config.growth_until_interval,
    )

    steady_start = (
        config.measure_start_interval + 5
        if config.control_steps - config.measure_start_interval >= 6
        else config.measure_start_interval
    )
    cmd_history: list[list[float]] = []
    bend_history: list[list[float]] = []
    com_history: list[np.ndarray] = [
        np.mean([c.position for c in world.cells], axis=0)
        if world.cells
        else np.zeros(2, dtype=np.float64)
    ]
    completed_steps = 0
    diff_loci = slot_genome.differing_loci_from_default()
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
                    bend_history.append(
                        [float(c["applied_bend"]) for c in snap["cells"]]
                    )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            morph_inelig = _morphology_and_tissue_metrics(world)  # type: ignore[arg-type]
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
                "bend_sign_flips": None,
                "bend_max_ptp": None,
                "has_oscillating_cell": None,
                "differing_slot_loci": diff_loci,
                **morph_inelig,
            }
        raise

    traj = compute_trajectory_metrics(
        com_history, config.measure_start_interval, config.control_steps
    )
    morph = _morphology_and_tissue_metrics(world)  # type: ignore[arg-type]
    c_flips, c_ptp = _command_waveform_metrics(cmd_history)
    b_flips, b_ptp = _command_waveform_metrics(bend_history)
    has_osc = _has_oscillating_cell(cmd_history) or _has_oscillating_cell(bend_history)
    return {
        "status": "eligible",
        "reason": None,
        "completed_intervals": completed_steps,
        **traj,
        "command_sign_flips": int(c_flips),
        "command_max_ptp": float(c_ptp),
        "bend_sign_flips": int(b_flips),
        "bend_max_ptp": float(b_ptp),
        "has_oscillating_cell": bool(has_osc),
        "differing_slot_loci": diff_loci,
        **morph,
    }


def _clone_interpreter_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: dict[str, object],
    config: InterpreterArenaConfig,
    *,
    slot_genome: InterpreterGenome,
    drive_off: bool,
    physics_config: InertialPhysicsConfig,
    homogeneous_mode: bool,
    axial_only: bool,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
) -> _InterpreterArenaWorld:
    adult = _InterpreterArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        drive_off=drive_off,
        max_cells=config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=homogeneous_mode,
        axial_only=axial_only,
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
    hinges = (
        ()
        if axial_only
        else tuple(
            AngularHinge(str(f), str(p), str(s), float(ang))
            for f, p, s, ang in source_snapshot.get("hinges", [])  # type: ignore[union-attr]
        )
    )
    adult.physics_solver = InertialPhysicsSolver(
        bonds, config=physics_config, hinges=hinges
    )
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def run_interpreter_ablation_assay(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: InterpreterArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Run t=0 default-interpreter redevelopment + 7 zero-velocity adult arms at measure_start."""
    default_slots = InterpreterGenome.default()
    redev_default = evaluate_interpreter_candidate(
        genome, default_slots, config, deadline=deadline
    )

    cppn = genome.to_cppn()
    base_phys = build_interpreter_physics_config(config)
    iso_phys = replace(base_phys, bond_normal_drag=0.0, quadratic_drag=0.0)
    origin_homo = config.condition == "interp_homo_full"

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    dev_world = _InterpreterArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        drive_off=False,
        max_cells=config.max_cells,
        physics_config=base_phys,
        homogeneous_mode=origin_homo,
        axial_only=False,
        growth_until_interval=config.growth_until_interval,
    )
    dl = _mono_dl()
    for _ in range(config.measure_start_interval):
        dev_world.step(deadline=dl)
    adult_snap = dev_world.snapshot()
    frozen_contraction_map = {
        str(c["id"]): float(c["applied_contraction"])
        for c in adult_snap["cells"]  # type: ignore[index]
    }
    frozen_bend_map = {
        str(c["id"]): float(c["applied_bend"])
        for c in adult_snap["cells"]  # type: ignore[index]
    }
    com_start_cont = np.mean([c.position for c in dev_world.cells], axis=0)

    dl = _mono_dl()
    for _ in range(config.control_steps - config.measure_start_interval):
        dev_world.step(deadline=dl)
    com_end_cont = np.mean([c.position for c in dev_world.cells], axis=0)
    continuous_disp = float(np.hypot(*(com_end_cont - com_start_cont)))

    arms = (
        ("adult_propulsion_on", slot_genome, False, base_phys, origin_homo, False, None, None),
        ("adult_default_interpreter", default_slots, False, base_phys, origin_homo, False, None, None),
        ("adult_axial_only", slot_genome, False, base_phys, origin_homo, True, None, None),
        ("adult_homogenized", slot_genome, False, base_phys, True, False, None, None),
        (
            "adult_frozen_drive",
            slot_genome,
            False,
            base_phys,
            origin_homo,
            False,
            frozen_contraction_map,
            frozen_bend_map,
        ),
        ("adult_drive_off", slot_genome, True, base_phys, origin_homo, False, None, None),
        ("adult_isotropic", slot_genome, False, iso_phys, origin_homo, False, None, None),
    )
    measure_len = config.control_steps - config.measure_start_interval
    results: dict[str, object] = {
        "note": (
            "redev_default_interpreter re-runs t=0..control_steps from seed cell with "
            "InterpreterGenome.default(); adult arms branch from the developed body at "
            "measure_start_interval with zero initial velocities."
        ),
        "baseline_arm": "adult_frozen_drive",
        "continuous_displacement": continuous_disp,
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": slot_genome.differing_loci_from_default(),
        "redev_default_interpreter": redev_default,
        "measure_start_interval": config.measure_start_interval,
        "control_steps": config.control_steps,
        "cell_ids": [c["id"] for c in adult_snap["cells"]],
        "profiles": [int(c["profile"]) for c in adult_snap["cells"]],
        "bonds": adult_snap["bonds"],
        "hinges": adult_snap["hinges"],
        "final_cells": len(adult_snap["cells"]),
    }

    for (
        arm_name,
        arm_slots,
        is_drive_off,
        arm_phys,
        arm_homo,
        arm_axial,
        arm_fr_c,
        arm_fr_b,
    ) in arms:
        arm_world = _clone_interpreter_adult_at_rest(
            cppn,
            adult_snap,
            config,
            slot_genome=arm_slots,
            drive_off=is_drive_off,
            physics_config=arm_phys,
            homogeneous_mode=arm_homo,
            axial_only=arm_axial,
            frozen_contraction_commands=arm_fr_c,
            frozen_bend_commands=arm_fr_b,
        )
        dl = _mono_dl()
        com_seq: list[np.ndarray] = [
            np.mean([c.position for c in arm_world.cells], axis=0)
        ]
        if is_drive_off:
            init_c = [0.0 for _ in adult_snap["cells"]]  # type: ignore[union-attr]
        else:
            init_c = [
                frozen_contraction_map[str(c["id"])]
                for c in adult_snap["cells"]  # type: ignore[index]
            ]
        if is_drive_off or not arm_world.physics_solver.hinges:
            init_b = [0.0 for _ in adult_snap["cells"]]  # type: ignore[union-attr]
        else:
            init_b = [
                frozen_bend_map[str(c["id"])]
                for c in adult_snap["cells"]  # type: ignore[index]
            ]
        command_series: list[list[float]] = [init_c]
        bend_series: list[list[float]] = [init_b]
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
                snap_now = arm_world.last_completed_snapshot
                command_series.append(
                    [float(c["applied_contraction"]) for c in snap_now["cells"]]
                )
                bend_series.append(
                    [float(c["applied_bend"]) for c in snap_now["cells"]]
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
                "hinge_count": len(arm_world.physics_solver.hinges),
                "frames": frames,
                "command_series": command_series,
                "bend_series": bend_series,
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
                "hinge_count": len(arm_world.physics_solver.hinges),
                "frames": frames,
                "command_series": command_series,
                "bend_series": bend_series,
            }
    return results


def _seed_uniform_scaffold(
    seed: int,
    *,
    initial_edge_count: int = _INITIAL_EDGE_COUNT,
    min_edges_per_output: int = 6,
) -> tuple[tuple[int, int], ...]:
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
        extra_indices = rng.choice(len(remaining), size=extra_needed, replace=False)
        for idx in extra_indices:
            chosen.add(remaining[int(idx)])
    return tuple(sorted(chosen))


def _initial_uniform_genome(
    rng: np.random.Generator,
    scaffold: Sequence[tuple[int, int]],
    tracker: InnovationTracker,
    *,
    weight_init_scale: float = 1.5,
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
        Path("experiments") / "body_observation" / "neat_interpreter_evolution.py",
        Path("experiments") / "body_observation" / "parallel_trials.py",
        Path("experiments") / "body_observation" / "neat_differentiation.py",
        Path("experiments") / "body_observation" / "neat_locomotion.py",
        Path("simulation") / "interpreter_genome.py",
        Path("simulation") / "bending_organism.py",
        Path("simulation") / "differentiated_organism.py",
        Path("simulation") / "minimal_organism.py",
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


def _config_from_dict(data: dict[str, object]) -> InterpreterArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))
    structural = StructuralMutationConfig(**raw.pop("structural"))
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))
    return InterpreterArenaConfig(
        **raw,
        mutation=mutation,
        structural=structural,
        compatibility=compatibility,
    )


def _write_metrics(
    out_dir: Path,
    rows: list[
        tuple[
            int,
            int,
            int,
            int,
            float,
            float,
            int,
            float,
            int,
            float,
            float,
            float,
            float,
            float,
        ]
    ],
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


def run_interpreter_trial(config: InterpreterArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded 4-condition Interpreter evolution trial + t=0 & 7-arm adult ablations."""
    if not isinstance(config, InterpreterArenaConfig):
        raise ValueError("config must be an InterpreterArenaConfig")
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
    evolves_interpreter = config.condition != "fixed_diff_full"
    eff_crossover_prob = (
        0.0 if config.condition == "interp_diff_asexual" else config.crossover_prob
    )
    planned = config.population_size * (config.generations + 1)

    try:
        cppn_runner._remaining(deadline)
        scaffold = _seed_uniform_scaffold(
            config.seed,
            initial_edge_count=config.initial_edge_count,
            min_edges_per_output=config.min_edges_per_output,
        )
        cppn_runner._write_json(
            out / "config.json",
            {
                "schema_version": 1,
                "definition_version": 1,
                "experiment": "neat_profiled_interpreter_slot_evolution",
                "config": asdict(config),
                "evolves_interpreter": evolves_interpreter,
                "effective_crossover_prob": eff_crossover_prob,
                "selection_uses_species": speciated,
                "speciation_uses_interpreter": False,
                "homogeneous_mode": config.condition == "interp_homo_full",
                "bending_tissue_presets": {
                    str(pid): asdict(preset)
                    for pid, preset in BENDING_TISSUE_PRESETS.items()
                },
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
        metrics: list[
            tuple[
                int,
                int,
                int,
                int,
                float,
                float,
                int,
                float,
                int,
                float,
                float,
                float,
                float,
                float,
            ]
        ] = []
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
                            slot_genome = (
                                prev_slot_genomes[p1.candidate_id].copy()
                                if evolves_interpreter
                                else InterpreterGenome.default()
                            )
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
                            if evolves_interpreter:
                                seeds["interpreter_crossover"] = [*words, 5]
                                slot_genome, interp_crossover_rec = (
                                    crossover_interpreter(
                                        prev_slot_genomes[p1.candidate_id],
                                        prev_slot_genomes[p2.candidate_id],
                                        cppn_runner._rng([*words, 5]),
                                    )
                                )
                            else:
                                slot_genome = InterpreterGenome.default()
                        else:
                            p1 = pool[int(rng_sel.integers(len(pool)))]
                            parent_ids = [p1.candidate_id]
                            mate_mode = "asexual"
                            genome = p1.genome.copy()
                            slot_genome = (
                                prev_slot_genomes[p1.candidate_id].copy()
                                if evolves_interpreter
                                else InterpreterGenome.default()
                            )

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
                        if evolves_interpreter:
                            seeds["interpreter_mutation"] = [*words, 6]
                            slot_genome, interp_mut_changes = slot_genome.mutate(
                                config.slot_mutation_prob,
                                cppn_runner._rng([*words, 6]),
                            )

                    eval_res = evaluate_interpreter_candidate(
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

                # Speciation uses ONLY NEATGenome (pure Grand Design separation).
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
                            best_overall_slots = gen_slots[slot]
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
                hinge_counts = [
                    int(r["evaluation"]["hinges"])  # type: ignore[index]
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
                loci_counts = [
                    int(r["evaluation"]["differing_slot_loci"])  # type: ignore[index]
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
                        float(np.mean(hinge_counts)),
                        float(np.mean(stem_counts)),
                        float(np.mean(musc_counts)),
                        float(np.mean(skel_counts)),
                        float(np.mean(loci_counts)),
                    )
                )
                gen_elapsed = time.perf_counter() - gen_t0
                generation_timings.append(
                    {
                        "generation": generation,
                        "elapsed_seconds": gen_elapsed,
                        "mean_final_cells": float(np.mean(cell_counts)),
                        "max_final_cells": int(max(cell_counts)),
                        "mean_hinges": float(np.mean(hinge_counts)),
                        "mean_differing_slot_loci": float(np.mean(loci_counts)),
                        "ineligible_count": inelig_count,
                    }
                )
                status["active_candidate"] = None
                status["last_completed_generation"] = generation
                status["elapsed_seconds"] = time.perf_counter() - started
                cppn_runner._write_json(out / "status.json", status)
                previous = current
                prev_slot_genomes = next_slot_map

        cppn_runner._remaining(deadline)
        _write_metrics(out, metrics)
        _write_csv(out / "species_summary.csv", species_rows)
        cppn_runner._write_json(out / "parent_pools.json", parent_pools)
        cppn_runner._write_json(out / "tracker.json", tracker.to_dict())

        assert (
            best_overall_genome is not None
            and best_overall_slots is not None
            and best_overall_info is not None
        )
        ab_t0 = time.perf_counter()
        ablation = run_interpreter_ablation_assay(
            best_overall_genome, best_overall_slots, config, deadline=deadline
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
            "champion_bend_sign_flips": best_overall_info["bend_sign_flips"],
            "champion_bend_max_ptp": best_overall_info["bend_max_ptp"],
            "final_cells": best_overall_info["final_cells"],
            "bond_count": best_overall_info["bonds"],
            "hinge_count": best_overall_info["hinges"],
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
            "degenerate_hinge",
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
    result = tuple(InterpreterArenaConfig(seed=v).seed for v in values)
    _require(
        1 <= len(result) <= 5 and len(set(result)) == len(result),
        "seed plan must contain 1 to 5 distinct nonnegative integer seeds",
    )
    return result


def execute_interpreter_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    conditions: Sequence[Condition] = CONDITIONS,
    template: InterpreterArenaConfig | None = None,
    suite_timeout_seconds: float = 25200.0,
    max_workers: int = 1,
) -> Path:
    """Execute primary and repeat trials sequentially (``max_workers=1``) or in parallel."""
    seeds = _seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(CONDITIONS) and len(cond_tuple) == len(CONDITIONS),
        "conditions must be a permutation of CONDITIONS",
    )
    template = InterpreterArenaConfig() if template is None else template
    if not isinstance(template, InterpreterArenaConfig):
        raise ValueError("template must be an InterpreterArenaConfig")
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
        "max_workers": int(max_workers),
        "approved_budget": seeds == SEEDS and template == InterpreterArenaConfig(),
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
        for replicate in REPLICATES:
            for condition in cond_tuple:
                for seed in seeds:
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
            worker_module="experiments.body_observation.neat_interpreter_evolution",
            worker_func="run_interpreter_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_interpreter_trial,  # type: ignore[arg-type]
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
class _LoadedInterpTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    ablation: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: InterpreterArenaConfig, suite_prov: dict[str, object]
) -> _LoadedInterpTrial:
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
        and cfg_doc["experiment"] == "neat_profiled_interpreter_slot_evolution"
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
    ablation = _read_json(path / "champion_ablation.json")
    iso_disp = ablation["adult_isotropic"]["displacement"]
    _require(
        iso_disp is None or float(iso_disp) <= 1e-10,
        f"{path}: adult_isotropic displacement exceeded physical invariance bound",
    )
    if expected_cfg.condition == "interp_homo_full":
        _require(
            ablation["adult_homogenized"] == ablation["adult_propulsion_on"],
            f"{path}: interp_homo_full adult_homogenized must match adult_propulsion_on",
        )
    if expected_cfg.condition == "fixed_diff_full":
        _require(
            ablation["adult_default_interpreter"] == ablation["adult_propulsion_on"]
            and ablation["redev_default_interpreter"]["displacement"]
            == ablation["continuous_displacement"]
            and ablation["differing_slot_loci"] == 0,
            f"{path}: fixed_diff_full must match default interpreter identically",
        )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    mate_counts: Counter[str] = Counter()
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
        if row["generation"] == 0 or expected_cfg.condition == "fixed_diff_full":
            _require(
                row["interpreter_genotype"] == default_interp_dict,
                f"{path}: expected default InterpreterGenome at {row['candidate_id']}",
            )
        rows.append(row)
        if row["generation"] > 0:
            mate_counts[row["mate_mode"]] += 1
        if row["status"] == "ineligible":
            inelig_reasons[str(row["reason"])] += 1

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    best_disp_overall = float(np.max(metrics["max_displacement"]))

    def _opt_float(v) -> float | None:
        return None if v is None else float(v)

    redev_rec = ablation["redev_default_interpreter"]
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
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_mean_stem_cells": float(metrics["mean_stem_cells"][-1]),
        "final_mean_muscle_cells": float(metrics["mean_muscle_cells"][-1]),
        "final_mean_skeleton_cells": float(metrics["mean_skeleton_cells"][-1]),
        "final_mean_differing_slot_loci": float(
            metrics["mean_differing_slot_loci"][-1]
        ),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "total_innovations": int(tracker_dict["next_innovation"]),
        "oscillating_candidates": int(
            sum(1 for r in rows if bool(r.get("has_oscillating_cell")))
        ),
        "champion_id": ablation["champion_id"],
        "champion_cells": int(ablation["final_cells"]),
        "champion_hinges": int(ablation["hinge_count"]),
        "champion_stem_cells": int(ablation["stem_cells"]),
        "champion_muscle_cells": int(ablation["muscle_cells"]),
        "champion_skeleton_cells": int(ablation["skeleton_cells"]),
        "champion_differing_slot_loci": int(ablation["differing_slot_loci"]),
        "champion_continuous_displacement": float(ablation["continuous_displacement"]),
        "champion_redev_default_displacement": _opt_float(redev_rec["displacement"]),
        "champion_redev_default_cells": int(redev_rec["final_cells"]),
        "champion_redev_default_muscle_cells": int(redev_rec["muscle_cells"]),
        "champion_command_sign_flips": ablation["champion_command_sign_flips"],
        "champion_bend_sign_flips": ablation["champion_bend_sign_flips"],
        "champion_bend_max_ptp": _opt_float(ablation["champion_bend_max_ptp"]),
        "champion_adult_propulsion_on": _opt_float(
            ablation["adult_propulsion_on"]["displacement"]
        ),
        "champion_adult_default_interpreter": _opt_float(
            ablation["adult_default_interpreter"]["displacement"]
        ),
        "champion_adult_axial_only": _opt_float(
            ablation["adult_axial_only"]["displacement"]
        ),
        "champion_adult_homogenized": _opt_float(
            ablation["adult_homogenized"]["displacement"]
        ),
        "champion_adult_frozen_drive": _opt_float(
            ablation["adult_frozen_drive"]["displacement"]
        ),
        "champion_adult_drive_off": _opt_float(
            ablation["adult_drive_off"]["displacement"]
        ),
        "champion_adult_isotropic": _opt_float(
            ablation["adult_isotropic"]["displacement"]
        ),
        "mate_counts": dict(mate_counts),
    }
    return _LoadedInterpTrial(
        rows=rows,
        initial_pairs=initial_pairs,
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
    """Prioritize interp_diff_* swimmers with positive active gain over frozen drive."""
    if not entries:
        raise ValueError("entries must be nonempty")
    interp_diff_active: list[tuple[float, float, str, int, dict[str, object]]] = []
    any_active: list[tuple[float, float, str, int, dict[str, object]]] = []
    fallback: list[tuple[float, str, int, dict[str, object]]] = []

    for cond, seed, ab in entries:
        p_raw = ab["adult_propulsion_on"]["displacement"]  # type: ignore[index]
        f_raw = ab["adult_frozen_drive"]["displacement"]  # type: ignore[index]
        p_val = -1.0 if p_raw is None else float(p_raw)
        fallback.append((p_val, cond, seed, ab))
        if p_raw is not None and f_raw is not None:
            gain = float(p_raw) - float(f_raw)
            if gain > 1e-9:
                any_active.append((gain, float(p_raw), cond, seed, ab))
                if cond in ("interp_diff_full", "interp_diff_asexual"):
                    interp_diff_active.append((gain, float(p_raw), cond, seed, ab))

    if interp_diff_active:
        gain, p_val, cond, seed, chosen = max(
            interp_diff_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best 3-tissue evolved-interpreter swimmer: {cond} seed {seed} "
            f"({chosen['champion_id']}, {chosen['final_cells']} cells, remapped={chosen['differing_slot_loci']}/24, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_interp_diff_active_gain",
                "baseline_arm": "adult_frozen_drive",
                "active_gain": gain,
                "adult_propulsion_on": p_val,
            },
        )
    if any_active:
        gain, p_val, cond, seed, chosen = max(
            any_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best active swimmer: {cond} seed {seed} "
            f"({chosen['champion_id']}, {chosen['final_cells']} cells, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_any_active_gain_fallback",
                "baseline_arm": "adult_frozen_drive",
                "active_gain": gain,
                "adult_propulsion_on": p_val,
            },
        )
    p_val, cond, seed, chosen = max(fallback, key=lambda item: item[0])
    title = (
        f"Top adult-displacement candidate: {cond} seed {seed} "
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
            "baseline_arm": "adult_frozen_drive",
            "active_gain": None,
            "adult_propulsion_on": None if p_val < 0 else p_val,
        },
    )


def _plot_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: dict[tuple[str, int], dict[str, np.ndarray]],
    ablations: dict[tuple[str, int], dict[str, object]],
    template: InterpreterArenaConfig,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    colors = {
        "interp_diff_full": "tab:blue",
        "fixed_diff_full": "tab:purple",
        "interp_homo_full": "tab:green",
        "interp_diff_asexual": "tab:orange",
    }
    labels = {
        "interp_diff_full": "interp_diff_full (Interpreter evo + 3-tissue + crossover)",
        "fixed_diff_full": "fixed_diff_full (Fixed interpreter + 3-tissue + crossover)",
        "interp_homo_full": "interp_homo_full (Interpreter evo + homogeneous + crossover)",
        "interp_diff_asexual": "interp_diff_asexual (Interpreter evo + 3-tissue, asexual)",
    }
    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_max, ax_tiss, ax_loci, ax_ab = axes.flat

    for cond in CONDITIONS:
        max_stack = np.vstack([curves[(cond, s)]["max_displacement"] for s in seeds])
        loci_stack = np.vstack(
            [curves[(cond, s)]["mean_differing_slot_loci"] for s in seeds]
        )
        for idx in range(len(seeds)):
            ax_max.plot(
                generations, max_stack[idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )
            ax_loci.plot(
                generations, loci_stack[idx], color=colors[cond], alpha=0.2, linewidth=1.0
            )
        ax_max.plot(
            generations,
            np.mean(max_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )
        ax_loci.plot(
            generations,
            np.mean(loci_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            label=labels[cond],
        )

    win_str = f"{template.measure_start_interval}..{template.control_steps}"
    ax_max.set(
        title=f"Generation max displacement ||Δx_COM|| ({win_str})",
        xlabel="Generation",
        ylabel="Displacement (cell diameters)",
    )
    ax_max.legend(fontsize=7.3)
    ax_max.grid(alpha=0.3)

    for cond, ls in (("interp_diff_full", "-"), ("fixed_diff_full", "--")):
        musc_stack = np.vstack([curves[(cond, s)]["mean_muscle_cells"] for s in seeds])
        skel_stack = np.vstack([curves[(cond, s)]["mean_skeleton_cells"] for s in seeds])
        stem_stack = np.vstack([curves[(cond, s)]["mean_stem_cells"] for s in seeds])
        tag = "Interp-Evo" if cond == "interp_diff_full" else "Fixed-Interp"
        ax_tiss.plot(
            generations,
            np.mean(stem_stack, axis=0),
            color=_PROFILE_COLORS[0],
            linestyle=ls,
            linewidth=2.0,
            label=f"Stem ({tag})",
        )
        ax_tiss.plot(
            generations,
            np.mean(musc_stack, axis=0),
            color=_PROFILE_COLORS[1],
            linestyle=ls,
            linewidth=2.0,
            label=f"Muscle ({tag})",
        )
        ax_tiss.plot(
            generations,
            np.mean(skel_stack, axis=0),
            color=_PROFILE_COLORS[2],
            linestyle=ls,
            linewidth=2.0,
            label=f"Skeleton ({tag})",
        )
    ax_tiss.set(
        title="Mean tissue counts: Interp-Evo (solid) vs Fixed-Interp (dashed)",
        xlabel="Generation",
        ylabel="Cells per organism",
    )
    ax_tiss.legend(fontsize=7.2, ncol=2)
    ax_tiss.grid(alpha=0.3)

    ax_loci.set(
        title="Mean remapped Interpreter loci per individual (out of 24)",
        xlabel="Generation",
        ylabel="Differing slot loci",
    )
    ax_loci.legend(fontsize=7.3)
    ax_loci.grid(alpha=0.3)

    x_pos = np.arange(len(seeds))
    width = 0.15
    c_vals = [
        float(ablations[("interp_diff_full", s)]["continuous_displacement"] or 0.0)  # type: ignore[arg-type]
        for s in seeds
    ]
    r_vals = [
        float(ablations[("interp_diff_full", s)]["redev_default_interpreter"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    p_vals = [
        float(ablations[("interp_diff_full", s)]["adult_propulsion_on"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    d_vals = [
        float(ablations[("interp_diff_full", s)]["adult_default_interpreter"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    f_vals = [
        float(ablations[("interp_diff_full", s)]["adult_frozen_drive"]["displacement"] or 0.0)  # type: ignore[index]
        for s in seeds
    ]
    ax_ab.bar(x_pos - 2.0 * width, c_vals, width, label="Continuous (Evolved Interp)", color="tab:cyan")
    ax_ab.bar(x_pos - 1.0 * width, r_vals, width, label="t=0 Redev Default Interp", color="tab:brown")
    ax_ab.bar(x_pos, p_vals, width, label="Adult ON (Evolved Interp)", color="tab:blue")
    ax_ab.bar(x_pos + 1.0 * width, d_vals, width, label="Adult Default Interp", color="tab:purple")
    ax_ab.bar(x_pos + 2.0 * width, f_vals, width, label="Adult Frozen-Drive", color="tab:gray")
    ax_ab.set_xticks(x_pos, [f"seed {s}" for s in seeds])
    ax_ab.set(
        title="Developmental & adult Interpreter ablations (interp_diff_full)",
        ylabel=f"Displacement (t={win_str})",
    )
    ax_ab.legend(fontsize=7.0)
    ax_ab.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Step 2-B ProfiledInterpreter Slot-Assignment Evolution & Exaptation Comparison"
    )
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
        nrows, ncols, figsize=(4.6 * ncols, 3.9 * nrows), squeeze=False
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
            all_pts = np.asarray([f["positions"] for f in arm_frames], dtype=np.float64)
            start_pts = all_pts[0]
            end_pts = all_pts[-1]
            com_pts = np.asarray([f["com"] for f in arm_frames], dtype=np.float64)

            pad = 0.9
            x_lo, x_hi = float(np.min(all_pts[:, :, 0])) - pad, float(np.max(all_pts[:, :, 0])) + pad
            y_lo, y_hi = float(np.min(all_pts[:, :, 1])) - pad, float(np.max(all_pts[:, :, 1])) + pad
            span = max(x_hi - x_lo, y_hi - y_lo, 2.8)
            xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
            ax.set_xlim(xm - 0.5 * span, xm + 0.5 * span)
            ax.set_ylim(ym - 0.5 * span, ym + 0.5 * span)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.25)

            for u, v in bonds:
                pu, pv = start_pts[idx_map[u]], start_pts[idx_map[v]]
                ax.plot(
                    [pu[0], pv[0]],
                    [pu[1], pv[1]],
                    color="#888888",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.35,
                    zorder=1,
                )
            for pt in start_pts:
                ghost = patches.Circle(
                    (float(pt[0]), float(pt[1])),
                    radius=0.5,
                    facecolor="none",
                    edgecolor="#777777",
                    linewidth=0.9,
                    linestyle="--",
                    alpha=0.35,
                    zorder=1,
                )
                ax.add_patch(ghost)

            for u, v in bonds:
                pu, pv = end_pts[idx_map[u]], end_pts[idx_map[v]]
                has_skel = (cond != "interp_homo_full") and (
                    prof_map[u] == 2 or prof_map[v] == 2
                )
                ax.plot(
                    [pu[0], pv[0]],
                    [pu[1], pv[1]],
                    color="#10253f" if has_skel else "#333333",
                    linewidth=3.2 if has_skel else 2.0,
                    zorder=3,
                )
            for pt, prof in zip(end_pts, profiles):
                col = "#7b8a8b" if cond == "interp_homo_full" else _PROFILE_COLORS[prof]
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

            ax.plot(com_pts[:, 0], com_pts[:, 1], color="gold", linewidth=2.2, zorder=5)
            ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=40, zorder=6)
            p_disp = ab["adult_propulsion_on"]["displacement"]  # type: ignore[index]
            d_disp = ab["adult_default_interpreter"]["displacement"]  # type: ignore[index]
            r_disp = ab["redev_default_interpreter"]["displacement"]  # type: ignore[index]
            f_disp = ab["adult_frozen_drive"]["displacement"]  # type: ignore[index]
            p_s = "inelig" if p_disp is None else f"{float(p_disp):.3f}"
            d_s = "inelig" if d_disp is None else f"{float(d_disp):.3f}"
            r_s = "inelig" if r_disp is None else f"{float(r_disp):.3f}"
            f_s = "inelig" if f_disp is None else f"{float(f_disp):.3f}"
            p_counts = Counter(profiles)
            ax.set_title(
                f"{cond} | s{seed} ({ab['champion_id']}, remap={ab['differing_slot_loci']}/24)\n"
                f"S:{p_counts[0]} M:{p_counts[1]} K:{p_counts[2]} | "
                f"on={p_s}, adDef={d_s}, redev={r_s}, fr={f_s}",
                fontsize=7.6,
            )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Stem [P0]", markerfacecolor=_PROFILE_COLORS[0], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Muscle [P1]", markerfacecolor=_PROFILE_COLORS[1], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Skeleton [P2]", markerfacecolor=_PROFILE_COLORS[2], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Homogeneous", markerfacecolor="#7b8a8b", markersize=9),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(
        "Step 2-B Champion Anatomy & Interpreter Ablations (Dashed = Start Ghost, Solid = End Body)",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def _save_best_gaits_gif(
    path: Path,
    champion_ablation: dict[str, object],
    *,
    label_prefix: str,
    condition: Condition = "interp_diff_full",
    fps: int = 12,
) -> None:
    is_homo_origin = condition == "interp_homo_full"
    is_fixed_origin = condition == "fixed_diff_full"
    if is_homo_origin:
        on_title = "Homogeneous Evolved Interp ON"
        on_curve_lbl = "||ΔCOM|| Evolved Interp"
        wave_kind = "evolved-interpreter"
    elif is_fixed_origin:
        on_title = "3-Tissue Fixed Interp ON"
        on_curve_lbl = "||ΔCOM|| Fixed Interp"
        wave_kind = "fixed-interpreter"
    else:
        on_title = "3-Tissue Evolved Interp ON"
        on_curve_lbl = "||ΔCOM|| Evolved Interp"
        wave_kind = "evolved-interpreter"
    arms = (
        ("adult_propulsion_on", on_title, is_homo_origin),
        ("adult_default_interpreter", "Adult Default Interp Control", is_homo_origin),
        ("adult_homogenized", "Homogenized (P0 Interp)", True),
        ("adult_frozen_drive", "Frozen-Drive Control", is_homo_origin),
    )
    cell_ids: list[str] = champion_ablation["cell_ids"]  # type: ignore[assignment]
    profiles: list[int] = champion_ablation["profiles"]  # type: ignore[assignment]
    bonds: list[list[str]] = champion_ablation["bonds"]  # type: ignore[assignment]
    idx_map = {cid: i for i, cid in enumerate(cell_ids)}
    prof_map = {cid: p for cid, p in zip(cell_ids, profiles)}
    n_frames = max(
        len(champion_ablation[arm_key]["frames"]) for arm_key, _, _ in arms  # type: ignore[index]
    )

    global_span = 2.8
    panel_bounds = []
    for arm_key, _, _ in arms:
        arm_frames = champion_ablation[arm_key]["frames"]  # type: ignore[index]
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        pad = 0.95
        x_lo, x_hi = float(np.min(all_pts[:, :, 0])) - pad, float(np.max(all_pts[:, :, 0])) + pad
        y_lo, y_hi = float(np.min(all_pts[:, :, 1])) - pad, float(np.max(all_pts[:, :, 1])) + pad
        global_span = max(global_span, x_hi - x_lo, y_hi - y_lo)
        panel_bounds.append((0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)))

    fig = plt.figure(figsize=(10.8, 10.4))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 0.72])
    spatial_axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    ax_wave = fig.add_subplot(gs[2, :])
    panel_artists = []

    for ax, (xm, ym), (arm_key, title, force_gray) in zip(
        spatial_axes, panel_bounds, arms
    ):
        arm_frames = champion_ablation[arm_key]["frames"]  # type: ignore[index]
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        start_pts = all_pts[0]
        com_pts = np.array([f["com"] for f in arm_frames], dtype=np.float64)
        ax.set_xlim(xm - 0.5 * global_span, xm + 0.5 * global_span)
        ax.set_ylim(ym - 0.5 * global_span, ym + 0.5 * global_span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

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

        sb_x = xm - 0.5 * global_span + 0.35
        sb_y = ym - 0.5 * global_span + 0.30
        ax.plot([sb_x, sb_x + 1.0], [sb_y, sb_y], color="black", linewidth=2.2, zorder=6)
        ax.text(sb_x + 0.5, sb_y + 0.14, "1 cell (1.0)", fontsize=7.0, ha="center", zorder=6)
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

        com_line = ax.plot([], [], color="gold", linewidth=2.2, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=9.2)
        panel_artists.append(
            (arm_frames, com_pts, title, b_lines, circles, com_line, com_dot, title_obj)
        )

    on_data = champion_ablation["adult_propulsion_on"]  # type: ignore[index]
    def_data = champion_ablation["adult_default_interpreter"]  # type: ignore[index]
    fr_data = champion_ablation["adult_frozen_drive"]  # type: ignore[index]
    t_start = int(champion_ablation.get("measure_start_interval", 0))  # type: ignore[arg-type]
    bend_arr = np.asarray(on_data.get("bend_series", []), dtype=np.float64)
    t_end = int(
        champion_ablation.get(
            "control_steps", t_start + max(1, bend_arr.shape[0] - 1)
        )  # type: ignore[arg-type]
    )
    if bend_arr.ndim == 2 and bend_arr.shape[0] > 0:
        t_full = t_start + np.arange(bend_arr.shape[0], dtype=np.float64)
        for c_i, prof in enumerate(profiles):
            w_col = "#7b8a8b" if is_homo_origin else _PROFILE_COLORS[prof]
            ax_wave.plot(
                t_full,
                bend_arr[:, c_i],
                color=w_col,
                linewidth=1.25,
                alpha=0.75,
            )
    ax_wave.set_xlim(float(t_start), float(max(t_start + 1, t_end)))
    ax_wave.axhline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    ax_wave.set_ylim(-1.08, 1.08)
    ax_wave.set_xlabel("Control interval", fontsize=8.5)
    ax_wave.set_ylabel("applied_bend", fontsize=8.5)
    ax_wave.grid(True, alpha=0.25)

    ax_disp = ax_wave.twinx()
    for d_rec, col, ls, lbl in (
        (on_data, "darkgoldenrod", "-", on_curve_lbl),
        (def_data, "tab:purple", "-.", "||ΔCOM|| Adult Default Interp"),
        (fr_data, "#555555", "--", "||ΔCOM|| Frozen-Drive"),
    ):
        d_frames = d_rec["frames"]
        d_t = np.asarray([f["interval"] for f in d_frames], dtype=np.float64)
        d_coms = np.asarray([f["com"] for f in d_frames], dtype=np.float64)
        d_curve = np.hypot(*(d_coms - d_coms[0]).T)
        ax_disp.plot(d_t, d_curve, color=col, linewidth=1.8, linestyle=ls, label=lbl)
    ax_disp.set_ylabel("||ΔCOM|| (cells)", color="darkgoldenrod", fontsize=8.5)
    ax_disp.legend(loc="upper left", fontsize=7.3)
    b_flips = champion_ablation.get("champion_bend_sign_flips", 0)
    b_ptp = float(champion_ablation.get("champion_bend_max_ptp") or 0.0)
    ax_wave.set_title(
        f"Adult {wave_kind} joint-bend commands & ||ΔCOM|| "
        f"(continuous steady bend_sign_flips={b_flips}, bend_max_ptp={b_ptp:.3f})",
        fontsize=8.6,
    )
    time_cursor = ax_wave.axvline(float(t_start), color="crimson", linewidth=1.6, zorder=7)

    suptitle = fig.suptitle(f"{label_prefix} (interval = {t_start})", fontsize=10.0)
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
            title_obj.set_text(f"{title}\n||ΔCOM|| = {disp_now:.4f} cells")
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=max(1, int(1000 / fps)), blit=False
    )
    try:
        anim.save(path, writer=animation.PillowWriter(fps=fps))
    finally:
        plt.close(fig)


def compare_interpreter_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float = 360.0,
) -> dict[str, object]:
    """Read-only semantic comparator and 3-artifact PNG/GIF renderer for Step 2-B."""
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
        self_rel = str(
            Path("experiments") / "body_observation" / "neat_interpreter_evolution.py"
        )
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
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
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
                    seed_init_ref = first.initial_pairs
                else:
                    _require(
                        first.initial_pairs == seed_init_ref,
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
                    "best_interp_diff_full": seed_best["interp_diff_full"],
                    "best_fixed_diff_full": seed_best["fixed_diff_full"],
                    "best_interp_homo_full": seed_best["interp_homo_full"],
                    "best_interp_diff_asexual": seed_best["interp_diff_asexual"],
                    "species_interp_diff_full": seed_sp["interp_diff_full"],
                    "species_fixed_diff_full": seed_sp["fixed_diff_full"],
                    "species_interp_homo_full": seed_sp["interp_homo_full"],
                    "species_interp_diff_asexual": seed_sp["interp_diff_asexual"],
                    "interp_minus_fixed_best": seed_best["interp_diff_full"]
                    - seed_best["fixed_diff_full"],
                    "interp_diff_minus_homo_best": seed_best["interp_diff_full"]
                    - seed_best["interp_homo_full"],
                    "interp_full_minus_asexual_best": seed_best["interp_diff_full"]
                    - seed_best["interp_diff_asexual"],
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
            condition=gif_meta["condition"],  # type: ignore[arg-type]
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
            ad_list = [
                float(r["champion_adult_default_interpreter"])
                for r in cond_rows
                if r["champion_adult_default_interpreter"] is not None
            ]
            rd_list = [
                float(r["champion_redev_default_displacement"])
                for r in cond_rows
                if r["champion_redev_default_displacement"] is not None
            ]
            a_list = [
                float(r["champion_adult_axial_only"])
                for r in cond_rows
                if r["champion_adult_axial_only"] is not None
            ]
            h_list = [
                float(r["champion_adult_homogenized"])
                for r in cond_rows
                if r["champion_adult_homogenized"] is not None
            ]
            f_list = [
                float(r["champion_adult_frozen_drive"])
                for r in cond_rows
                if r["champion_adult_frozen_drive"] is not None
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
                "mean_final_hinges": float(
                    np.mean([r["final_mean_hinges"] for r in cond_rows])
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
                "mean_final_differing_slot_loci": float(
                    np.mean([r["final_mean_differing_slot_loci"] for r in cond_rows])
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
                "mean_champion_bend_sign_flips": float(
                    np.mean([float(r["champion_bend_sign_flips"] or 0) for r in cond_rows])
                ),
                "mean_champion_redev_default_displacement": (
                    float(np.mean(rd_list)) if rd_list else None
                ),
                "mean_champion_adult_propulsion_on": (
                    float(np.mean(p_list)) if p_list else None
                ),
                "mean_champion_adult_default_interpreter": (
                    float(np.mean(ad_list)) if ad_list else None
                ),
                "mean_champion_adult_axial_only": (
                    float(np.mean(a_list)) if a_list else None
                ),
                "mean_champion_adult_homogenized": (
                    float(np.mean(h_list)) if h_list else None
                ),
                "mean_champion_adult_frozen_drive": (
                    float(np.mean(f_list)) if f_list else None
                ),
                "max_champion_adult_isotropic": (
                    float(np.max(i_list)) if i_list else None
                ),
            }

        planned = template.population_size * (template.generations + 1)
        approved = seeds == SEEDS and template == InterpreterArenaConfig()
        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": approved,
            "runner_source_matches_current": runner_source_matches,
            "comparison_scope": (
                "three single-factor pairs pivoted on interp_diff_full: "
                "interp_diff_full vs fixed_diff_full (ProfiledInterpreter slot evolution vs fixed default interpreter), "
                "interp_diff_full vs interp_homo_full (3-tissue context switching vs homogeneous single-profile interpreter), "
                "interp_diff_full vs interp_diff_asexual (sexual recombination vs asexual under Genome + Interpreter co-evolution)"
            ),
            "trials": expected_trials,
            "repeat_pairs": len(seeds) * len(CONDITIONS),
            "candidate_rollouts": expected_trials * planned,
            "ablation_rollouts": expected_trials * 9,
            "restored_genotypes": restored_genotypes,
            "repeat_matches": True,
            "initial_populations_match": True,
            "matplotlib_version": version("matplotlib"),
            "pillow_version": version("pillow"),
            "suite_elapsed_seconds": float(manifest["elapsed_seconds"]),
            "compare_elapsed_seconds": time.perf_counter() - started,
            "gif_representative": gif_meta,
            "interp_beats_fixed_seeds": int(
                sum(r["interp_minus_fixed_best"] > 0 for r in paired)  # type: ignore[misc]
            ),
            "interp_diff_beats_homo_seeds": int(
                sum(r["interp_diff_minus_homo_best"] > 0 for r in paired)  # type: ignore[misc]
            ),
            "interp_full_beats_asexual_seeds": int(
                sum(r["interp_full_minus_asexual_best"] > 0 for r in paired)  # type: ignore[misc]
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
        help="Execute the 24-trial ProfiledInterpreter evolution suite before comparison.",
    )
    parser.add_argument(
        "--suite-timeout",
        type=float,
        default=25200.0,
        help="Cooperative suite-wide deadline in seconds (default: 25200.0).",
    )
    parser.add_argument(
        "--compare-timeout",
        type=float,
        default=360.0,
        help="Cooperative comparison/plotting deadline in seconds (default: 360.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of trial worker processes when --execute is set (default: 1).",
    )
    args = parser.parse_args(argv)
    if args.execute:
        execute_interpreter_suite(
            args.run_root,
            suite_timeout_seconds=args.suite_timeout,
            max_workers=args.workers,
        )
    summary = compare_interpreter_suite(
        args.run_root, args.out_dir, compare_timeout_seconds=args.compare_timeout
    )
    print(
        f"Interpreter evolution comparison completed: {summary['trials']} trials verified, "
        f"repeat_matches={summary['repeat_matches']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()
