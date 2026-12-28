"""Strategy D Slice 6: Isolated-arena 2D birth-time local adhesion topology & bend coexistence."""

from __future__ import annotations

import argparse
from collections import Counter, deque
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
from experiments.body_observation.neat_interpreter_evolution import (
    _INITIAL_EDGE_COUNT,
    _INPUT_SIZE,
    _OUTPUT_IDS,
    _OUTPUT_SIZE,
    _PROFILE_COLORS,
    _initial_uniform_genome,
    _seed_uniform_scaffold,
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
    AdhesionConfig,
    BendingOrganismWorld,
    adhesion_bonds_for_new_birth,
    hinges_for_new_birth,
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
    "adhesion_bend_full",
    "tree_bend_control",
    "adhesion_axial_only",
]
CONDITIONS: tuple[Condition, ...] = (
    "adhesion_bend_full",
    "tree_bend_control",
    "adhesion_axial_only",
)
SEEDS: tuple[int, ...] = (0, 1, 2, 3)
REPLICATES: tuple[str, ...] = ("first", "repeat")

_ADHESION_COLOR = "#e67e22"
_LINEAGE_COLOR = "#222222"
_SKELETON_LINEAGE_COLOR = "#10253f"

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
    "mean_adhesion_bonds",
    "mean_triangles",
    "mean_cycle_rank",
    "mean_stem_cells",
    "mean_muscle_cells",
    "mean_skeleton_cells",
    "mean_differing_slot_loci",
    "total_degree_limit_rejections",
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


def _normalize_bond(bond: PhysicalBond | Sequence[str]) -> PhysicalBond:
    if isinstance(bond, PhysicalBond):
        return bond
    if len(bond) != 2:
        raise ValueError(f"expected 2-element bond pair, got {bond!r}")
    return PhysicalBond(str(bond[0]), str(bond[1]))


def body_topology_metrics(
    cell_ids: Sequence[str],
    bonds: Sequence[PhysicalBond | Sequence[str]],
    adhesion_bonds: Sequence[PhysicalBond | Sequence[str]] = (),
) -> dict[str, object]:
    """Compute graph-topological summary for one developed body (never called inside snapshot())."""
    id_set = {str(cid) for cid in cell_ids}
    v_count = len(id_set)
    bond_set = {_normalize_bond(b) for b in bonds}
    adh_set = {_normalize_bond(b) for b in adhesion_bonds}
    if not adh_set.issubset(bond_set):
        raise ValueError("adhesion_bonds must be a subset of bonds")
    for b in bond_set:
        if b.first not in id_set or b.second not in id_set:
            raise ValueError(f"bond references unknown cell id: {b}")

    e_count = len(bond_set)
    adj: dict[str, set[str]] = {cid: set() for cid in id_set}
    for b in bond_set:
        adj[b.first].add(b.second)
        adj[b.second].add(b.first)

    visited: set[str] = set()
    components = 0
    for cid in sorted(id_set):
        if cid in visited:
            continue
        components += 1
        queue: deque[str] = deque([cid])
        visited.add(cid)
        while queue:
            cur = queue.popleft()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    cycle_rank = 0 if v_count == 0 else (e_count - v_count + components)
    tri_sum = sum(len(adj[b.first] & adj[b.second]) for b in bond_set)
    triangle_count = tri_sum // 3
    adh_count = len(adh_set)
    lin_count = e_count - adh_count
    degrees = [len(adj[cid]) for cid in id_set]
    max_degree = max(degrees) if degrees else 0
    branch_cells = sum(1 for d in degrees if d >= 3)

    if v_count <= 1:
        topo_class = "single_cell"
    elif triangle_count >= 1:
        topo_class = "triangulated_truss"
    elif cycle_rank >= 1:
        topo_class = "cyclic_non_triangle"
    elif branch_cells >= 1:
        topo_class = "branching_tree"
    else:
        topo_class = "chain"

    return {
        "cells": v_count,
        "bonds": e_count,
        "connected_components": components,
        "cycle_rank": int(cycle_rank),
        "triangle_count": int(triangle_count),
        "adhesion_bond_count": int(adh_count),
        "lineage_bond_count": int(lin_count),
        "max_degree": int(max_degree),
        "branch_cells": int(branch_cells),
        "topology_class": topo_class,
    }


@dataclass(frozen=True)
class AdhesionArenaConfig:
    seed: int = 0
    condition: Condition = "adhesion_bend_full"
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
    trial_timeout_seconds: float = 1200.0
    physics_dt: float = 0.01
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    repulsion_stiffness: float = 100.0
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    adhesion_radius: float = 1.25
    max_bond_degree: int = 4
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
            ("max_bond_degree", 2),
        ):
            val = getattr(self, name)
            if not isinstance(val, Integral) or isinstance(val, bool) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(val))
        if self.max_bond_degree > 4:
            raise ValueError("max_bond_degree must be <= 4 for the 4-slot input layout")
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
            "rollout_timeout_seconds",
            "trial_timeout_seconds",
            "weight_init_scale",
            "drag",
            "repulsion_stiffness",
            "max_overlap",
            "max_bond_ratio",
            "adhesion_radius",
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

    def adhesion_config_for_condition(self) -> AdhesionConfig | None:
        if self.condition == "tree_bend_control":
            return None
        return AdhesionConfig(
            adhesion_radius=self.adhesion_radius,
            max_bond_degree=self.max_bond_degree,
        )

    def is_axial_only(self) -> bool:
        return self.condition == "adhesion_axial_only"


def build_adhesion_physics_config(
    config: AdhesionArenaConfig,
    *,
    dt: float | None = None,
    repulsion_stiffness: float | None = None,
    max_overlap: float | None = None,
    max_cells: int | None = None,
) -> InertialPhysicsConfig:
    return InertialPhysicsConfig(
        dt=config.physics_dt if dt is None else float(dt),
        drag=config.drag,
        spring_stiffness=BENDING_HOMOGENEOUS_PRESET.stiffness,
        repulsion_stiffness=(
            config.repulsion_stiffness
            if repulsion_stiffness is None
            else float(repulsion_stiffness)
        ),
        max_strain=BENDING_HOMOGENEOUS_PRESET.max_strain,
        max_cells=config.max_cells if max_cells is None else int(max_cells),
        max_speed=15.0,
        max_distance=100.0,
        max_overlap=config.max_overlap if max_overlap is None else float(max_overlap),
        max_bond_ratio=config.max_bond_ratio,
        bond_normal_drag=config.bond_normal_drag,
        quadratic_drag=config.quadratic_drag,
    )


class _AdhesionArenaWorld(BendingOrganismWorld):
    """Unclamped isolated arena world forwarding AdhesionConfig, dt, and frozen adult commands."""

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
        homogeneous_mode: bool = False,
        axial_only: bool = False,
        adhesion_config: AdhesionConfig | None = None,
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
            adhesion_config=adhesion_config,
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


def _morphology_topology_and_tissue_metrics(
    world: BendingOrganismWorld,
) -> dict[str, object]:
    cell_ids = [c.id for c in world.cells]
    bonds = world.physics_solver.bonds
    adh_bonds = tuple(sorted(world._adhesion_bonds, key=lambda b: (b.first, b.second)))
    topo = body_topology_metrics(cell_ids, bonds, adh_bonds)
    n_cells = len(world.cells)
    prof_counts = Counter(int(c.profile) for c in world.cells)
    if n_cells == 0:
        rg = 0.0
    else:
        positions = np.array([c.position for c in world.cells], dtype=np.float64)
        com = np.mean(positions, axis=0)
        rg = float(np.sqrt(np.mean(np.sum(np.square(positions - com), axis=1))))

    deg_rej = 0
    finish_deg_rej = 0
    for ev in world.events:
        if (
            ev.get("event") == "birth"
            and ev.get("status") == "rejected"
            and ev.get("reason") == "degree_limit"
        ):
            deg_rej += 1
            if "reserved_cost" in ev:
                finish_deg_rej += 1

    return {
        "final_cells": n_cells,
        "bonds": int(topo["bonds"]),
        "hinges": len(world.physics_solver.hinges),
        "max_degree": int(topo["max_degree"]),
        "branch_cells": int(topo["branch_cells"]),
        "body_radius_gyration": rg,
        "stem_cells": int(prof_counts[0]),
        "muscle_cells": int(prof_counts[1]),
        "skeleton_cells": int(prof_counts[2]),
        "connected_components": int(topo["connected_components"]),
        "cycle_rank": int(topo["cycle_rank"]),
        "triangle_count": int(topo["triangle_count"]),
        "adhesion_bond_count": int(topo["adhesion_bond_count"]),
        "lineage_bond_count": int(topo["lineage_bond_count"]),
        "topology_class": str(topo["topology_class"]),
        "degree_limit_rejections": int(deg_rej),
        "finish_degree_limit_rejections": int(finish_deg_rej),
    }


def _reconstruct_tree_hinges(
    cloned_cells: Sequence[object],
    lineage_bonds: Sequence[PhysicalBond],
) -> tuple[AngularHinge, ...]:
    """Reconstruct full tree AngularHinges in birth_order on lineage bonds."""
    ordered = sorted(cloned_cells, key=lambda c: int(c.birth_order))  # type: ignore[attr-defined]
    if len(ordered) <= 2:
        return ()
    lineage_set = set(lineage_bonds)
    active_bonds: list[PhysicalBond] = []
    active_cells: dict[str, object] = {str(ordered[0].id): ordered[0]}  # type: ignore[attr-defined]
    hinges: list[AngularHinge] = []
    for child in ordered[1:]:
        child_id = str(child.id)  # type: ignore[attr-defined]
        parents = [
            pid
            for pid in sorted(active_cells)
            if PhysicalBond(pid, child_id) in lineage_set
        ]
        if len(parents) != 1:
            raise ValueError(
                f"expected exactly 1 earlier lineage parent for {child_id}, found {parents}"
            )
        parent_id = parents[0]
        cell_map = dict(active_cells)
        cell_map[child_id] = child
        hinges.extend(
            hinges_for_new_birth(
                active_bonds, cell_map, parent_id, child  # type: ignore[arg-type]
            )
        )
        active_bonds.append(PhysicalBond(parent_id, child_id))
        active_cells[child_id] = child
    return tuple(hinges)


def _clone_adhesion_adult_at_rest(
    cppn: CPPNGenome,
    source_snapshot: dict[str, object],
    config: AdhesionArenaConfig,
    *,
    slot_genome: InterpreterGenome,
    drive_off: bool,
    physics_config: InertialPhysicsConfig,
    homogeneous_mode: bool,
    axial_only: bool,
    adhesion_config: AdhesionConfig | None,
    strip_adhesion: bool = False,
    reconstruct_tree_hinges: bool = False,
    frozen_contraction_commands: Mapping[str, float] | None = None,
    frozen_bend_commands: Mapping[str, float] | None = None,
) -> _AdhesionArenaWorld:
    effective_adh_cfg = None if strip_adhesion else adhesion_config
    adult = _AdhesionArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=physics_config.dt,
        drive_off=drive_off,
        max_cells=physics_config.max_cells,
        physics_config=physics_config,
        homogeneous_mode=homogeneous_mode,
        axial_only=axial_only,
        adhesion_config=effective_adh_cfg,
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

    all_bonds = tuple(
        PhysicalBond(str(u), str(v)) for u, v in source_snapshot["bonds"]  # type: ignore[index]
    )
    src_adhesion = frozenset(
        PhysicalBond(str(u), str(v))
        for u, v in source_snapshot.get("adhesion_bonds", ())  # type: ignore[union-attr]
    )

    if strip_adhesion:
        bonds = tuple(b for b in all_bonds if b not in src_adhesion)
        adult._adhesion_bonds = frozenset()
        adult._max_bond_degree = (
            4 if adhesion_config is None else adhesion_config.max_bond_degree
        )
        if axial_only:
            hinges: tuple[AngularHinge, ...] = ()
        elif reconstruct_tree_hinges:
            hinges = _reconstruct_tree_hinges(cloned_cells, bonds)
        else:
            hinges = tuple(
                AngularHinge(str(f), str(p), str(s), float(ang))
                for f, p, s, ang in source_snapshot.get("hinges", ())  # type: ignore[union-attr]
            )
    else:
        bonds = all_bonds
        adult._adhesion_bonds = src_adhesion
        adult._max_bond_degree = (
            4 if adhesion_config is None else adhesion_config.max_bond_degree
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
        bonds,
        config=physics_config,
        hinges=hinges,
        max_bond_degree=adult._max_bond_degree,
    )
    adult.last_completed_snapshot = adult.snapshot()
    adult._validate_body()
    return adult


def evaluate_adhesion_candidate(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: AdhesionArenaConfig,
    *,
    deadline: float | None = None,
    physics_override: InertialPhysicsConfig | None = None,
    adhesion_override: AdhesionConfig | None = None,
    use_adhesion_override: bool = False,
    axial_override: bool | None = None,
    world_factory: Callable[..., object] | None = None,
) -> dict[str, object]:
    """Run one continuous unclamped rollout with pure displacement fitness."""
    if not isinstance(genome, NEATGenome):
        raise ValueError("genome must be a NEATGenome")
    if not isinstance(slot_genome, InterpreterGenome):
        raise ValueError("slot_genome must be an InterpreterGenome")
    phys = (
        build_adhesion_physics_config(config)
        if physics_override is None
        else physics_override
    )
    adh_cfg = (
        adhesion_override
        if use_adhesion_override
        else config.adhesion_config_for_condition()
    )
    axial = config.is_axial_only() if axial_override is None else bool(axial_override)

    mono_deadline = time.monotonic() + config.rollout_timeout_seconds
    if deadline is not None:
        rem = cppn_runner._remaining(deadline)
        mono_deadline = time.monotonic() + min(config.rollout_timeout_seconds, rem)

    factory = _AdhesionArenaWorld if world_factory is None else world_factory
    world = factory(
        genome.to_cppn(),
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=phys.max_cells,
        physics_config=phys,
        homogeneous_mode=False,
        axial_only=axial,
        adhesion_config=adh_cfg,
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
    max_bond_len = 0.0
    diff_loci = slot_genome.differing_loci_from_default()
    try:
        for step_idx in range(config.control_steps):
            world.step(deadline=mono_deadline)
            completed_steps += 1
            com_history.append(np.mean([c.position for c in world.cells], axis=0))
            snap = getattr(world, "last_completed_snapshot", None)
            if snap is not None:
                diag = snap.get("physics_diagnostics", {})
                max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
                if step_idx >= steady_start:
                    cmd_history.append(
                        [float(c["applied_contraction"]) for c in snap["cells"]]
                    )
                    bend_history.append(
                        [float(c["applied_bend"]) for c in snap["cells"]]
                    )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            morph_inelig = _morphology_topology_and_tissue_metrics(world)  # type: ignore[arg-type]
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
                "max_bond_length": float(max_bond_len),
                **morph_inelig,
            }
        raise

    traj = compute_trajectory_metrics(
        com_history, config.measure_start_interval, config.control_steps
    )
    morph = _morphology_topology_and_tissue_metrics(world)  # type: ignore[arg-type]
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
        "max_bond_length": float(max_bond_len),
        **morph,
    }


def _run_adult_arm(
    arm_world: _AdhesionArenaWorld,
    adult_snap: dict[str, object],
    frozen_contraction_map: Mapping[str, float],
    frozen_bend_map: Mapping[str, float],
    *,
    measure_start: int,
    measure_len: int,
    is_drive_off: bool,
    frame_stride: int,
    mono_deadline: float,
) -> dict[str, object]:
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
            "interval": measure_start,
            "positions": [c.position.tolist() for c in arm_world.cells],
            "com": com_seq[0].tolist(),
        }
    ]
    in_inelig: str | None = None
    max_bond_len = 0.0
    try:
        for offset in range(1, measure_len + 1):
            arm_world.step(deadline=mono_deadline)
            com_now = np.mean([c.position for c in arm_world.cells], axis=0)
            com_seq.append(com_now)
            snap_now = arm_world.last_completed_snapshot
            diag = snap_now.get("physics_diagnostics", {})
            max_bond_len = max(max_bond_len, float(diag.get("max_bond_length", 0.0)))
            command_series.append(
                [float(c["applied_contraction"]) for c in snap_now["cells"]]
            )
            bend_series.append([float(c["applied_bend"]) for c in snap_now["cells"]])
            if offset % max(1, frame_stride) == 0 or offset == measure_len:
                frames.append(
                    {
                        "interval": measure_start + offset,
                        "positions": [c.position.tolist() for c in arm_world.cells],
                        "com": com_now.tolist(),
                    }
                )
    except PhysicsFailure as exc:
        if exc.reason in INELIGIBLE_PHYSICS_REASONS:
            in_inelig = exc.reason
        else:
            raise

    bonds_list = [[b.first, b.second] for b in arm_world.physics_solver.bonds]
    adh_list = [
        [b.first, b.second]
        for b in arm_world.physics_solver.bonds
        if b in arm_world._adhesion_bonds
    ]
    if in_inelig is not None:
        return {
            "status": "ineligible",
            "reason": in_inelig,
            "displacement": None,
            "com_path_length": None,
            "hinge_count": len(arm_world.physics_solver.hinges),
            "adhesion_bond_count": len(adh_list),
            "max_bond_length": float(max_bond_len),
            "bonds": bonds_list,
            "adhesion_bonds": adh_list,
            "frames": frames,
            "command_series": command_series,
            "bend_series": bend_series,
        }
    arm_disp = float(np.hypot(*(com_seq[-1] - com_seq[0])))
    arm_path = sum(
        float(np.hypot(*(com_seq[i + 1] - com_seq[i])))
        for i in range(len(com_seq) - 1)
    )
    return {
        "status": "eligible",
        "reason": None,
        "displacement": arm_disp,
        "com_path_length": arm_path,
        "hinge_count": len(arm_world.physics_solver.hinges),
        "adhesion_bond_count": len(adh_list),
        "max_bond_length": float(max_bond_len),
        "bonds": bonds_list,
        "adhesion_bonds": adh_list,
        "frames": frames,
        "command_series": command_series,
        "bend_series": bend_series,
    }


def run_adhesion_ablation_assay(
    genome: NEATGenome,
    slot_genome: InterpreterGenome,
    config: AdhesionArenaConfig,
    *,
    deadline: float | None = None,
    frame_stride: int = 3,
) -> dict[str, object]:
    """Run champion developmental, adult, and Slice 7 ecosystem-physics transfer ablations."""
    cppn = genome.to_cppn()
    base_phys = build_adhesion_physics_config(config)
    iso_phys = replace(base_phys, bond_normal_drag=0.0, quadratic_drag=0.0)
    eco_phys = build_adhesion_physics_config(
        config, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45
    )
    adh_cfg = config.adhesion_config_for_condition()
    origin_axial = config.is_axial_only()
    measure_len = config.control_steps - config.measure_start_interval

    def _mono_dl() -> float:
        if deadline is None:
            return time.monotonic() + config.rollout_timeout_seconds
        rem = cppn_runner._remaining(deadline)
        return time.monotonic() + min(config.rollout_timeout_seconds, rem)

    # 1. Develop intact body up to measure_start_interval, capture snapshot, finish continuous rollout.
    dev_world = _AdhesionArenaWorld(
        cppn,
        slot_genome=slot_genome,
        seed=config.rollout_seed,
        physics_dt=base_phys.dt,
        drive_off=False,
        max_cells=base_phys.max_cells,
        physics_config=base_phys,
        homogeneous_mode=False,
        axial_only=origin_axial,
        adhesion_config=adh_cfg,
        growth_until_interval=config.growth_until_interval,
    )
    dl = _mono_dl()
    for _ in range(config.measure_start_interval):
        dev_world.step(deadline=dl)
    adult_snap = dev_world.snapshot()
    adult_topo = body_topology_metrics(
        [c["id"] for c in adult_snap["cells"]],
        adult_snap["bonds"],
        adult_snap.get("adhesion_bonds", ()),
    )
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
    for _ in range(measure_len):
        dev_world.step(deadline=dl)
    com_end_cont = np.mean([c.position for c in dev_world.cells], axis=0)
    continuous_disp = float(np.hypot(*(com_end_cont - com_start_cont)))

    # 2. Developmental ablations + Slice 7 ecosystem physics transfer check.
    dev_default_interpreter = evaluate_adhesion_candidate(
        genome, InterpreterGenome.default(), config, deadline=deadline
    )
    has_adhesion = int(adult_topo["adhesion_bond_count"]) > 0
    has_hinges = len(adult_snap.get("hinges", ())) > 0

    if not has_adhesion:
        dev_tree_only: dict[str, object] = {
            "status": "not_applicable",
            "reason": "zero_adhesion_bonds",
            "displacement": None,
            "adult_on_displacement": None,
        }
    else:
        dev_tree_eval = evaluate_adhesion_candidate(
            genome,
            slot_genome,
            config,
            deadline=deadline,
            adhesion_override=None,
            use_adhesion_override=True,
        )
        # Also measure zero-velocity adult_on of the tree-developed organism over [measure_start..control_steps].
        tree_adult_disp: float | None = None
        if dev_tree_eval["status"] == "eligible":
            tree_w = _AdhesionArenaWorld(
                cppn,
                slot_genome=slot_genome,
                seed=config.rollout_seed,
                physics_dt=base_phys.dt,
                drive_off=False,
                max_cells=base_phys.max_cells,
                physics_config=base_phys,
                homogeneous_mode=False,
                axial_only=origin_axial,
                adhesion_config=None,
                growth_until_interval=config.growth_until_interval,
            )
            dl = _mono_dl()
            for _ in range(config.measure_start_interval):
                tree_w.step(deadline=dl)
            tree_snap = tree_w.snapshot()
            tree_fr_c = {
                str(c["id"]): float(c["applied_contraction"])
                for c in tree_snap["cells"]
            }
            tree_fr_b = {
                str(c["id"]): float(c["applied_bend"])
                for c in tree_snap["cells"]
            }
            tree_clone = _clone_adhesion_adult_at_rest(
                cppn,
                tree_snap,
                config,
                slot_genome=slot_genome,
                drive_off=False,
                physics_config=base_phys,
                homogeneous_mode=False,
                axial_only=origin_axial,
                adhesion_config=None,
            )
            tree_arm = _run_adult_arm(
                tree_clone,
                tree_snap,
                tree_fr_c,
                tree_fr_b,
                measure_start=config.measure_start_interval,
                measure_len=measure_len,
                is_drive_off=False,
                frame_stride=frame_stride,
                mono_deadline=_mono_dl(),
            )
            tree_adult_disp = (
                None
                if tree_arm["displacement"] is None
                else float(tree_arm["displacement"])
            )
        dev_tree_only = {
            **dev_tree_eval,
            "adult_on_displacement": tree_adult_disp,
        }

    eco_transfer = evaluate_adhesion_candidate(
        genome,
        slot_genome,
        config,
        deadline=deadline,
        physics_override=eco_phys,
    )
    eco_transfer["max_bond_ratio_observed"] = float(eco_transfer["max_bond_length"])

    results: dict[str, object] = {
        "note": (
            "dev_tree_only re-runs t=0..control_steps with adhesion_config=None; "
            "dev_default_interpreter re-runs t=0..control_steps with InterpreterGenome.default(); "
            "adult arms branch from the developed body at measure_start_interval with zero initial velocities."
        ),
        "baseline_arm": "adult_frozen_drive",
        "continuous_displacement": continuous_disp,
        "interpreter_genotype": slot_genome.to_dict(),
        "differing_slot_loci": slot_genome.differing_loci_from_default(),
        "dev_default_interpreter": dev_default_interpreter,
        "dev_tree_only": dev_tree_only,
        "ecosystem_transfer_check": eco_transfer,
        "measure_start_interval": config.measure_start_interval,
        "control_steps": config.control_steps,
        "cell_ids": [c["id"] for c in adult_snap["cells"]],
        "profiles": [int(c["profile"]) for c in adult_snap["cells"]],
        "bonds": adult_snap["bonds"],
        "adhesion_bonds": adult_snap.get("adhesion_bonds", []),
        "hinges": adult_snap["hinges"],
        "final_cells": len(adult_snap["cells"]),
        "topology": adult_topo,
    }

    # 3. Adult zero-velocity arms.
    adult_arm_specs = (
        ("adult_on", False, base_phys, False, origin_axial, False, False, None, None),
        ("adult_iso", False, iso_phys, False, origin_axial, False, False, None, None),
        ("adult_drive_off", True, base_phys, False, origin_axial, False, False, None, None),
        (
            "adult_frozen_drive",
            False,
            base_phys,
            False,
            origin_axial,
            False,
            False,
            frozen_contraction_map,
            frozen_bend_map,
        ),
        ("adult_homogenized", False, base_phys, True, origin_axial, False, False, None, None),
    )
    for (
        arm_name,
        is_drive_off,
        arm_phys,
        arm_homo,
        arm_axial,
        strip_adh,
        rehinge,
        fr_c,
        fr_b,
    ) in adult_arm_specs:
        arm_w = _clone_adhesion_adult_at_rest(
            cppn,
            adult_snap,
            config,
            slot_genome=slot_genome,
            drive_off=is_drive_off,
            physics_config=arm_phys,
            homogeneous_mode=arm_homo,
            axial_only=arm_axial,
            adhesion_config=adh_cfg,
            strip_adhesion=strip_adh,
            reconstruct_tree_hinges=rehinge,
            frozen_contraction_commands=fr_c,
            frozen_bend_commands=fr_b,
        )
        results[arm_name] = _run_adult_arm(
            arm_w,
            adult_snap,
            frozen_contraction_map,
            frozen_bend_map,
            measure_start=config.measure_start_interval,
            measure_len=measure_len,
            is_drive_off=is_drive_off,
            frame_stride=frame_stride,
            mono_deadline=_mono_dl(),
        )

    # Conditional arms with explicit "not_applicable" status when target feature is absent.
    if not has_hinges:
        results["adult_axial_only"] = {
            "status": "not_applicable",
            "reason": "zero_hinges",
            "displacement": None,
            "com_path_length": None,
            "hinge_count": 0,
            "adhesion_bond_count": int(adult_topo["adhesion_bond_count"]),
        }
    else:
        ax_w = _clone_adhesion_adult_at_rest(
            cppn,
            adult_snap,
            config,
            slot_genome=slot_genome,
            drive_off=False,
            physics_config=base_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=adh_cfg,
        )
        results["adult_axial_only"] = _run_adult_arm(
            ax_w,
            adult_snap,
            frozen_contraction_map,
            frozen_bend_map,
            measure_start=config.measure_start_interval,
            measure_len=measure_len,
            is_drive_off=False,
            frame_stride=frame_stride,
            mono_deadline=_mono_dl(),
        )

    if not has_adhesion:
        results["adult_tree_rehinged"] = {
            "status": "not_applicable",
            "reason": "zero_adhesion_bonds",
            "displacement": None,
            "com_path_length": None,
            "hinge_count": len(adult_snap["hinges"]),
            "adhesion_bond_count": 0,
        }
    else:
        rh_w = _clone_adhesion_adult_at_rest(
            cppn,
            adult_snap,
            config,
            slot_genome=slot_genome,
            drive_off=False,
            physics_config=base_phys,
            homogeneous_mode=False,
            axial_only=origin_axial,
            adhesion_config=adh_cfg,
            strip_adhesion=True,
            reconstruct_tree_hinges=not origin_axial,
        )
        results["adult_tree_rehinged"] = _run_adult_arm(
            rh_w,
            adult_snap,
            frozen_contraction_map,
            frozen_bend_map,
            measure_start=config.measure_start_interval,
            measure_len=measure_len,
            is_drive_off=False,
            frame_stride=frame_stride,
            mono_deadline=_mono_dl(),
        )

    return results


# ---------------------------------------------------------------------------
# Part A: 5 Pre-Declared Deterministic Mechanism & Stress Checks
# ---------------------------------------------------------------------------


def _part_a_check1_truss_cppn() -> CPPNGenome:
    """8-cell 2-row triangulated Warren truss (6 P0 + dorsal/ventral P1) with opposite-phase axial wave."""
    theta = 0.30
    gain = 4.0
    r = 1.20
    ct, st = math.cos(theta), math.sin(theta)
    s32 = math.sqrt(3.0) / 2.0
    nodes = (
        NodeGene(18, "tanh", 0.05),      # state[0]
        NodeGene(19, "tanh", 0.0),       # state[1]
        NodeGene(20, "tanh", 5.0),       # state[2] (step >= 1)
        NodeGene(21, "tanh", -2.5),      # state[3] (step >= 2)
        NodeGene(22, "identity", 2.0),   # bud_gate
        NodeGene(23, "identity", 0.0),   # bud_dx
        NodeGene(24, "identity", s32),   # bud_dy
        NodeGene(25, "identity", 0.0),   # contraction
        NodeGene(26, "identity", 1.0),   # logit P0 (stem)
        NodeGene(27, "identity", 1.5),   # logit P1 (muscle)
        NodeGene(28, "identity", -2.0),  # logit P2 (skeleton)
        NodeGene(29, "identity", 0.0),   # bend (unused under axial_only=True)
        NodeGene(34, "tanh", 6.0),       # dorsal +wave
        NodeGene(35, "tanh", -6.0),      # dorsal +wave
        NodeGene(36, "tanh", 0.0),       # ventral -wave
        NodeGene(37, "tanh", 0.0),       # ventral -wave
        NodeGene(39, "gaussian", 0.0),   # seed indicator at dev_x == 0
        NodeGene(38, "tanh", -11.5),     # seed step-2 dorsal P1 bud gate
        NodeGene(40, "tanh", -6.0 * 2.2),  # tail tip ventral P1 gate
    )
    conns = (
        ConnectionGene(2, 18, r * ct),
        ConnectionGene(3, 18, -r * st),
        ConnectionGene(2, 19, r * st),
        ConnectionGene(3, 19, r * ct),
        ConnectionGene(4, 21, 5.0),
        ConnectionGene(4, 22, -2.0),
        ConnectionGene(1, 24, -2.0),
        ConnectionGene(2, 34, -gain),
        ConnectionGene(1, 34, -6.92820323),
        ConnectionGene(2, 35, -gain),
        ConnectionGene(1, 35, 6.92820323),
        ConnectionGene(2, 36, gain),
        ConnectionGene(1, 36, 6.92820323),
        ConnectionGene(2, 37, gain),
        ConnectionGene(1, 37, -6.92820323),
        ConnectionGene(34, 25, 0.5),
        ConnectionGene(35, 25, 0.5),
        ConnectionGene(36, 25, 0.5),
        ConnectionGene(37, 25, 0.5),
        ConnectionGene(0, 39, 4.0),
        ConnectionGene(4, 38, 6.0),
        ConnectionGene(5, 38, -3.0),
        ConnectionGene(39, 38, 6.0),
        ConnectionGene(0, 40, 6.0),
        ConnectionGene(38, 22, 1.0),
        ConnectionGene(38, 23, -0.5),
        ConnectionGene(38, 27, 2.0),
        ConnectionGene(40, 27, 2.0),
    )
    return CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))


def _part_a_check2_hybrid_cppn() -> CPPNGenome:
    """8-cell hybrid 2D triangulated trunk (3 triangles, P0+P1) + hinged 1D bending tail."""
    theta = 0.75
    gain = 1.5
    r = 1.08
    ct, st = math.cos(theta), math.sin(theta)
    c_adv, s_adv = math.cos(1.5 * theta), math.sin(1.5 * theta)
    s32 = math.sqrt(3.0) / 2.0
    max_stem_x = 4.5
    dorsal_until_x = 1.5
    nodes = (
        NodeGene(18, "tanh", 0.05),
        NodeGene(19, "tanh", 0.0),
        NodeGene(20, "tanh", 5.0),
        NodeGene(21, "tanh", -2.5),
        NodeGene(22, "identity", 1.0),
        NodeGene(23, "identity", 1.0),
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity", 0.0),
        NodeGene(26, "identity", 1.0),
        NodeGene(27, "identity", -1.0),
        NodeGene(28, "identity", -2.0),
        NodeGene(29, "tanh", 0.0),
        NodeGene(30, "tanh", 6.0 * max_stem_x),
        NodeGene(31, "tanh", -1.5),
        NodeGene(32, "tanh", 6.0 * dorsal_until_x),
        NodeGene(33, "tanh", -9.5),
        NodeGene(34, "tanh", 6.0),
        NodeGene(35, "tanh", -6.0),
        NodeGene(36, "tanh", 0.0),
        NodeGene(37, "tanh", 0.0),
    )
    conns = (
        ConnectionGene(2, 18, r * ct),
        ConnectionGene(3, 18, -r * st),
        ConnectionGene(2, 19, r * st),
        ConnectionGene(3, 19, r * ct),
        ConnectionGene(4, 21, 5.0),
        ConnectionGene(0, 30, -6.0),
        ConnectionGene(4, 31, -6.0),
        ConnectionGene(30, 31, 4.0),
        ConnectionGene(0, 32, -6.0),
        ConnectionGene(4, 33, 6.0),
        ConnectionGene(5, 33, -3.0),
        ConnectionGene(32, 33, 4.0),
        ConnectionGene(31, 22, 0.5),
        ConnectionGene(33, 22, 0.5),
        ConnectionGene(4, 23, -0.5),
        ConnectionGene(4, 24, s32),
        ConnectionGene(4, 26, -2.0),
        ConnectionGene(4, 27, 2.0),
        ConnectionGene(2, 34, -gain * c_adv),
        ConnectionGene(3, 34, gain * s_adv),
        ConnectionGene(1, 34, -6.92820323),
        ConnectionGene(2, 35, -gain * c_adv),
        ConnectionGene(3, 35, gain * s_adv),
        ConnectionGene(1, 35, 6.92820323),
        ConnectionGene(2, 36, gain),
        ConnectionGene(1, 36, 6.92820323),
        ConnectionGene(2, 37, gain),
        ConnectionGene(1, 37, -6.92820323),
        ConnectionGene(34, 25, 0.5),
        ConnectionGene(35, 25, 0.5),
        ConnectionGene(36, 25, 0.5),
        ConnectionGene(37, 25, 0.5),
        ConnectionGene(2, 29, 2.0),
    )
    return CPPNGenome(18, 12, nodes, conns, tuple(range(18, 30)))


def _part_a_check3_chain_cppn() -> CPPNGenome:
    """Pure 18->12 CPPN growing a straight +x 4-cell chain."""
    return CPPNGenome(
        18,
        12,
        (
            NodeGene(18, "identity", 0.0),
            NodeGene(19, "identity", 0.0),
            NodeGene(20, "tanh", 5.0),
            NodeGene(21, "identity", 0.0),
            NodeGene(22, "identity", 0.0),
            NodeGene(23, "identity", 1.0),
            NodeGene(24, "identity", 0.0),
            NodeGene(25, "identity", 0.0),
            NodeGene(26, "identity", 1.0),
            NodeGene(27, "identity", 0.0),
            NodeGene(28, "identity", 0.0),
            NodeGene(29, "identity", 0.0),
            NodeGene(30, "tanh", 6.0 * 2.5),
        ),
        (
            ConnectionGene(0, 30, -6.0),
            ConnectionGene(30, 22, 1.0),
            ConnectionGene(4, 22, -2.0),
        ),
        tuple(range(18, 30)),
    )


def _part_a_check3_sheet_cppn() -> CPPNGenome:
    """Pure 18->12 CPPN growing a closed 2x2 sheet c0->c1(+x)->c2(+y)->c3(-x) with adhesion c0-c3."""
    return CPPNGenome(
        18,
        12,
        (
            NodeGene(18, "identity", 0.0),
            NodeGene(19, "identity", 0.0),
            NodeGene(20, "tanh", 5.0),
            NodeGene(21, "identity", 0.0),
            NodeGene(22, "identity", 0.0),
            NodeGene(23, "identity", 1.0),
            NodeGene(24, "identity", 0.0),
            NodeGene(25, "identity", 0.0),
            NodeGene(26, "identity", 1.0),
            NodeGene(27, "identity", 0.0),
            NodeGene(28, "identity", 0.0),
            NodeGene(29, "identity", 0.0),
            NodeGene(30, "tanh", 3.0),
        ),
        (
            ConnectionGene(0, 30, 6.0),
            ConnectionGene(1, 30, -6.0),
            ConnectionGene(30, 22, 1.0),
            ConnectionGene(4, 22, -2.0),
            ConnectionGene(0, 23, -1.0),
            ConnectionGene(1, 23, -1.0),
            ConnectionGene(0, 24, 1.0),
            ConnectionGene(1, 24, -1.0),
        ),
        tuple(range(18, 30)),
    )


def _part_a_oscillator_drive_cppn(
    theta: float,
    *,
    gain: float = 1.5,
    amp_scale: float = 1.08,
    opposite_by_y: bool = True,
    bend_weight: float = 0.0,
) -> CPPNGenome:
    """Silent-budding active-drive 18->12 CPPN for hand-built stress & timing bodies."""
    r = amp_scale
    ct, st = math.cos(theta), math.sin(theta)
    nodes: list[NodeGene] = [
        NodeGene(18, "tanh", 0.08),
        NodeGene(19, "tanh", 0.0),
        NodeGene(20, "identity", 0.0),
        NodeGene(21, "identity", 0.0),
        NodeGene(22, "identity", -2.0),  # bud_gate always off
        NodeGene(23, "identity", 1.0),
        NodeGene(24, "identity", 0.0),
        NodeGene(25, "identity" if opposite_by_y else "tanh", 0.0),
        NodeGene(26, "identity", 1.0),
        NodeGene(27, "identity", 0.0),
        NodeGene(28, "identity", 0.0),
        NodeGene(29, "tanh", 0.0),
    ]
    conns: list[ConnectionGene] = [
        ConnectionGene(2, 18, r * ct),
        ConnectionGene(3, 18, -r * st),
        ConnectionGene(2, 19, r * st),
        ConnectionGene(3, 19, r * ct),
    ]
    if opposite_by_y:
        nodes.extend(
            [
                NodeGene(34, "tanh", 6.0),
                NodeGene(35, "tanh", -6.0),
                NodeGene(36, "tanh", 0.0),
                NodeGene(37, "tanh", 0.0),
            ]
        )
        conns.extend(
            [
                ConnectionGene(2, 34, -gain),
                ConnectionGene(1, 34, -6.92820323),
                ConnectionGene(2, 35, -gain),
                ConnectionGene(1, 35, 6.92820323),
                ConnectionGene(2, 36, gain),
                ConnectionGene(1, 36, 6.92820323),
                ConnectionGene(2, 37, gain),
                ConnectionGene(1, 37, -6.92820323),
                ConnectionGene(34, 25, 0.5),
                ConnectionGene(35, 25, 0.5),
                ConnectionGene(36, 25, 0.5),
                ConnectionGene(37, 25, 0.5),
            ]
        )
    else:
        conns.append(ConnectionGene(2, 25, gain))
    if bend_weight != 0.0:
        conns.append(ConnectionGene(2, 29, bend_weight))
    return CPPNGenome(18, 12, tuple(nodes), tuple(conns), tuple(range(18, 30)))


def _build_handbuilt_warren_truss(
    n_pairs: int,
    cppn: CPPNGenome,
    phys: InertialPhysicsConfig,
    adh_cfg: AdhesionConfig,
) -> _AdhesionArenaWorld:
    """Construct a (2 * n_pairs)-cell 2-row Warren truss (P0 ventral, P1 dorsal) using exact birth rules."""
    world = _AdhesionArenaWorld(
        cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=phys.max_cells,
        physics_config=phys,
        axial_only=True,
        adhesion_config=adh_cfg,
        growth_until_interval=1,
    )
    world._recorded_cell_profiles.clear()
    s32 = math.sqrt(3.0) / 2.0
    cells = []
    bonds: list[PhysicalBond] = []
    adh_set: set[PhysicalBond] = set()
    bo = 0
    for k in range(n_pairs):
        c_bot = world._new_cell(
            bo, (float(k), 0.0), (float(k), 0.0), 1.0, (0.0, 0.0), profile=0
        )
        if k > 0:
            parent_id = f"cell-{2 * (k - 1):06d}"
            added = adhesion_bonds_for_new_birth(
                bonds, cells, parent_id, c_bot, adh_cfg
            )
            bonds.append(PhysicalBond(parent_id, c_bot.id))
            bonds.extend(added)
            adh_set.update(added)
        cells.append(c_bot)
        bo += 1

        c_top = world._new_cell(
            bo, (k + 0.5, s32), (k + 0.5, s32), 1.0, (0.0, 0.0), profile=1
        )
        added = adhesion_bonds_for_new_birth(bonds, cells, c_bot.id, c_top, adh_cfg)
        bonds.append(PhysicalBond(c_bot.id, c_top.id))
        bonds.extend(added)
        adh_set.update(added)
        cells.append(c_top)
        bo += 1

    world.cells = list(cells)
    world.agent.cells = list(cells)
    world._next_birth_order = bo
    world._adhesion_bonds = frozenset(adh_set)
    world.physics_solver = InertialPhysicsSolver(
        bonds, config=phys, hinges=(), max_bond_degree=adh_cfg.max_bond_degree
    )
    world.last_completed_snapshot = world.snapshot()
    world._validate_body()
    return world


def _build_handbuilt_chain(
    n_cells: int,
    cppn: CPPNGenome,
    phys: InertialPhysicsConfig,
    adh_cfg: AdhesionConfig,
) -> _AdhesionArenaWorld:
    """Construct an n_cells straight +x hinged chain (all P0) using exact birth hinge rules."""
    world = _AdhesionArenaWorld(
        cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=phys.dt,
        drive_off=False,
        max_cells=phys.max_cells,
        physics_config=phys,
        axial_only=False,
        adhesion_config=adh_cfg,
        growth_until_interval=1,
    )
    world._recorded_cell_profiles.clear()
    cells = []
    bonds: list[PhysicalBond] = []
    hinges: list[AngularHinge] = []
    for k in range(n_cells):
        c_obj = world._new_cell(
            k, (float(k), 0.0), (float(k), 0.0), 1.0, (0.0, 0.0), profile=0
        )
        if k > 0:
            parent_id = f"cell-{k - 1:06d}"
            cell_map = {c.id: c for c in cells}
            cell_map[c_obj.id] = c_obj
            hinges.extend(hinges_for_new_birth(bonds, cell_map, parent_id, c_obj))
            bonds.append(PhysicalBond(parent_id, c_obj.id))
        cells.append(c_obj)

    world.cells = list(cells)
    world.agent.cells = list(cells)
    world._next_birth_order = n_cells
    world._adhesion_bonds = frozenset()
    world.physics_solver = InertialPhysicsSolver(
        bonds, config=phys, hinges=hinges, max_bond_degree=adh_cfg.max_bond_degree
    )
    world.last_completed_snapshot = world.snapshot()
    world._validate_body()
    return world


def _plot_part_a_mechanism(path: Path, part_a: dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    ax_c1_body, ax_c1_bar, ax_c2_body, ax_c5_stress = axes.flat

    # Panel (0, 0): Check 1 8-cell P0+P1 axial truss body + COM path
    c1 = part_a["check_1_axial_truss"]  # type: ignore[assignment]
    c1_ids: list[str] = c1["cell_ids"]  # type: ignore[index]
    c1_profs: list[int] = c1["profiles"]  # type: ignore[index]
    c1_bonds: list[list[str]] = c1["bonds"]  # type: ignore[index]
    c1_adh = {
        PhysicalBond(u, v) for u, v in c1["adhesion_bonds"]  # type: ignore[index]
    }
    c1_idx = {cid: i for i, cid in enumerate(c1_ids)}
    on_frames = c1["adult_on_frames"]  # type: ignore[index]
    pts0 = np.asarray(on_frames[0]["positions"], dtype=np.float64)
    pts1 = np.asarray(on_frames[-1]["positions"], dtype=np.float64)
    coms = np.asarray([f["com"] for f in on_frames], dtype=np.float64)

    for u, v in c1_bonds:
        pu, pv = pts1[c1_idx[u]], pts1[c1_idx[v]]
        is_adh = PhysicalBond(u, v) in c1_adh
        ax_c1_body.plot(
            [pu[0], pv[0]],
            [pu[1], pv[1]],
            color=_ADHESION_COLOR if is_adh else _LINEAGE_COLOR,
            linestyle="--" if is_adh else "-",
            linewidth=2.3,
            zorder=3,
        )
    for pt in pts0:
        ax_c1_body.add_patch(
            patches.Circle(
                (float(pt[0]), float(pt[1])),
                0.5,
                facecolor="none",
                edgecolor="#888888",
                linestyle=":",
                linewidth=0.9,
                alpha=0.45,
                zorder=1,
            )
        )
    for pt, prof in zip(pts1, c1_profs):
        ax_c1_body.add_patch(
            patches.Circle(
                (float(pt[0]), float(pt[1])),
                0.5,
                facecolor=_PROFILE_COLORS[prof],
                edgecolor="black",
                linewidth=1.0,
                alpha=0.72,
                zorder=4,
            )
        )
    ax_c1_body.plot(coms[:, 0], coms[:, 1], color="gold", linewidth=2.4, zorder=5)
    ax_c1_body.set_aspect("equal")
    ax_c1_body.grid(True, alpha=0.25)
    ax_c1_body.set_title(
        f"Check 1: 2D Axial Truss (c={c1['cells']}, tri={c1['triangle_count']}, "
        f"adh={c1['adhesion_bond_count']}, hinges={c1['hinges']})\n"
        f"Solid=Lineage, Dashed Orange=Adhesion | Green=P0, Red=P1",
        fontsize=8.8,
    )

    # Panel (0, 1): Check 1 adult ablation bars
    bar_labels = [
        "adult_on\n(adhesion)",
        "dev_tree_only\n(adult_on)",
        "adult_tree\n(stripped)",
        "adult_frozen\n_drive",
        "adult_drive\n_off",
        "adult_iso",
    ]
    bar_vals = [
        float(c1["adult_on_rft_disp"]),
        float(c1["dev_tree_only_adult_on_rft_disp"]),
        float(c1["adult_tree_rehinged_disp"]),
        float(c1["adult_frozen_drive_disp"]),
        float(c1["adult_drive_off_disp"]),
        float(c1["adult_iso_disp"]),
    ]
    bar_cols = ["tab:blue", "tab:purple", "tab:orange", "tab:gray", "#888888", "tab:green"]
    x_i = np.arange(len(bar_labels))
    ax_c1_bar.bar(x_i, bar_vals, color=bar_cols, width=0.62)
    ax_c1_bar.axhline(0.02, color="crimson", linestyle="--", linewidth=1.2, label="Threshold 0.02")
    ax_c1_bar.axhline(
        2.0 * float(c1["dev_tree_only_adult_on_rft_disp"]),
        color="darkviolet",
        linestyle=":",
        linewidth=1.3,
        label=f"2× dev_tree ({2.0 * float(c1['dev_tree_only_adult_on_rft_disp']):.4f})",
    )
    ax_c1_bar.set_xticks(x_i, bar_labels, fontsize=7.6)
    ax_c1_bar.set_ylabel("||ΔCOM|| (cell diameters, t=145..265)")
    ax_c1_bar.set_title(
        f"Check 1 Pre-Declared Claim: claim_met={c1['claim_met']} "
        f"(ratio={c1['adhesion_over_dev_tree_ratio']:.2f}×, next_win={c1['steady_next_window_disp']:.4f})",
        fontsize=8.6,
    )
    ax_c1_bar.legend(fontsize=7.5)
    ax_c1_bar.grid(True, alpha=0.25, axis="y")

    # Panel (1, 0): Check 2 Hybrid 2D truss trunk + hinged bending tail
    c2 = part_a["check_2_hybrid_trunk_tail"]  # type: ignore[assignment]
    c2_ids: list[str] = c2["cell_ids"]  # type: ignore[index]
    c2_profs: list[int] = c2["profiles"]  # type: ignore[index]
    c2_bonds: list[list[str]] = c2["bonds"]  # type: ignore[index]
    c2_adh = {
        PhysicalBond(u, v) for u, v in c2["adhesion_bonds"]  # type: ignore[index]
    }
    c2_hinges: list[list[object]] = c2["hinges"]  # type: ignore[index]
    c2_idx = {cid: i for i, cid in enumerate(c2_ids)}
    c2_pts = np.asarray(c2["final_positions"], dtype=np.float64)
    for u, v in c2_bonds:
        pu, pv = c2_pts[c2_idx[u]], c2_pts[c2_idx[v]]
        is_adh = PhysicalBond(u, v) in c2_adh
        ax_c2_body.plot(
            [pu[0], pv[0]],
            [pu[1], pv[1]],
            color=_ADHESION_COLOR if is_adh else _LINEAGE_COLOR,
            linestyle="--" if is_adh else "-",
            linewidth=2.3,
            zorder=3,
        )
    hinge_pivots = {str(h[1]) for h in c2_hinges}
    for cid, pt, prof in zip(c2_ids, c2_pts, c2_profs):
        ax_c2_body.add_patch(
            patches.Circle(
                (float(pt[0]), float(pt[1])),
                0.5,
                facecolor=_PROFILE_COLORS[prof],
                edgecolor="gold" if cid in hinge_pivots else "black",
                linewidth=2.4 if cid in hinge_pivots else 1.0,
                alpha=0.72,
                zorder=4,
            )
        )
    ax_c2_body.set_aspect("equal")
    ax_c2_body.grid(True, alpha=0.25)
    ax_c2_body.set_title(
        f"Check 2: Hybrid 2D Trunk + Hinged Tail (c={c2['cells']}, tri={c2['triangle_count']}, "
        f"adh={c2['adhesion_bond_count']}, hinges={c2['hinge_count']})\n"
        f"Gold ring=Hinge pivot | Arena & Slice 7 eco failures=0",
        fontsize=8.6,
    )

    # Panel (1, 1): Check 5 Slice 7 ecosystem physics bond_limit stress comparison
    c5 = part_a["check_5_bond_limit_stress"]  # type: ignore[assignment]
    s_labels = [
        f"32-cell 2D truss\n(tri={c5['truss_32']['triangle_count']}, ok)",
        f"3-cell P0-P1-P2\ntriangle ({c5['triangle_p0_p1_p2']['status']})",
        f"2-cell P0-P1\nresonant dimer\n({c5['dimer_p0_p1']['failure_reason'] or 'ok'})",
    ]
    s_vals = [
        float(c5["truss_32"]["max_bond_ratio_observed"]),
        float(c5["triangle_p0_p1_p2"]["max_bond_ratio_observed"]),
        float(c5["dimer_p0_p1"]["max_bond_ratio_observed"]),
    ]
    s_cols = [
        "tab:green",
        "tab:blue",
        "crimson" if c5["dimer_p0_p1"]["failure_reason"] is not None else "tab:orange",
    ]
    sx = np.arange(len(s_labels))
    ax_c5_stress.bar(sx, s_vals, color=s_cols, width=0.55)
    ax_c5_stress.axhline(
        2.2, color="black", linestyle="--", linewidth=1.3, label="max_bond_ratio limit (2.2)"
    )
    ax_c5_stress.set_xticks(sx, s_labels, fontsize=8.0)
    ax_c5_stress.set_ylabel("Max observed bond ratio (L / 1.0)")
    ax_c5_stress.set_ylim(0.0, 2.55)
    ax_c5_stress.set_title(
        "Check 5: Slice 7 Ecosystem Physics (dt=0.005, k_rep=200, max_overlap=0.45)\n"
        "32-cell Truss Stability & Resonant P0-P1 Dimer Diagnostic",
        fontsize=8.6,
    )
    ax_c5_stress.legend(fontsize=7.8)
    ax_c5_stress.grid(True, alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 6 Part A: Birth-Time Local Adhesion Mechanism & Stability Verification",
        fontsize=11.5,
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def run_part_a_diagnostics(
    out_dir: str | Path,
    *,
    config: AdhesionArenaConfig | None = None,
) -> dict[str, object]:
    """Run all 5 pre-declared Part A checks and save summary JSON + PNG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = AdhesionArenaConfig() if config is None else config
    adh_cfg = AdhesionConfig(
        adhesion_radius=cfg.adhesion_radius, max_bond_degree=cfg.max_bond_degree
    )
    arena_phys = build_adhesion_physics_config(cfg)
    iso_phys = replace(arena_phys, bond_normal_drag=0.0, quadratic_drag=0.0)
    eco_phys_16 = build_adhesion_physics_config(
        cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=16
    )
    eco_phys_32 = build_adhesion_physics_config(
        cfg, dt=0.005, repulsion_stiffness=200.0, max_overlap=0.45, max_cells=32
    )
    measure_len = cfg.control_steps - cfg.measure_start_interval

    # ------------------------------------------------------------------
    # Check 1: 2-row Triangulated Axial Truss (axial_only=True, P0+P1 opposite-phase)
    # ------------------------------------------------------------------
    c1_cppn = _part_a_check1_truss_cppn()
    c1_failures = 0
    w1_on = _AdhesionArenaWorld(
        c1_cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=arena_phys.dt,
        max_cells=arena_phys.max_cells,
        physics_config=arena_phys,
        axial_only=True,
        adhesion_config=adh_cfg,
        growth_until_interval=cfg.growth_until_interval,
    )
    w1_tree = _AdhesionArenaWorld(
        c1_cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=arena_phys.dt,
        max_cells=arena_phys.max_cells,
        physics_config=arena_phys,
        axial_only=True,
        adhesion_config=None,
        growth_until_interval=cfg.growth_until_interval,
    )
    try:
        for _ in range(cfg.measure_start_interval):
            w1_on.step()
            w1_tree.step()
    except PhysicsFailure:
        c1_failures += 1

    snap1_on = w1_on.snapshot()
    snap1_tree = w1_tree.snapshot()
    topo1 = body_topology_metrics(
        [c["id"] for c in snap1_on["cells"]],
        snap1_on["bonds"],
        snap1_on.get("adhesion_bonds", ()),
    )
    fr1_c = {str(c["id"]): float(c["applied_contraction"]) for c in snap1_on["cells"]}
    fr1_b = {str(c["id"]): float(c["applied_bend"]) for c in snap1_on["cells"]}
    fr1_tr_c = {
        str(c["id"]): float(c["applied_contraction"]) for c in snap1_tree["cells"]
    }
    fr1_tr_b = {str(c["id"]): float(c["applied_bend"]) for c in snap1_tree["cells"]}

    arm1_on_w = _clone_adhesion_adult_at_rest(
        c1_cppn,
        snap1_on,
        cfg,
        slot_genome=InterpreterGenome.default(),
        drive_off=False,
        physics_config=arena_phys,
        homogeneous_mode=False,
        axial_only=True,
        adhesion_config=adh_cfg,
    )
    arm1_on = _run_adult_arm(
        arm1_on_w,
        snap1_on,
        fr1_c,
        fr1_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=False,
        frame_stride=3,
        mono_deadline=time.monotonic() + 30.0,
    )
    # Continue 120 more intervals to verify sustained steady-state swimming (no single-shot artifact)
    com_265 = np.mean([c.position for c in arm1_on_w.cells], axis=0)
    for _ in range(measure_len):
        arm1_on_w.step()
    com_385 = np.mean([c.position for c in arm1_on_w.cells], axis=0)
    steady_next_disp = float(np.hypot(*(com_385 - com_265)))

    arm1_tree = _run_adult_arm(
        _clone_adhesion_adult_at_rest(
            c1_cppn,
            snap1_tree,
            cfg,
            slot_genome=InterpreterGenome.default(),
            drive_off=False,
            physics_config=arena_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=None,
        ),
        snap1_tree,
        fr1_tr_c,
        fr1_tr_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=False,
        frame_stride=6,
        mono_deadline=time.monotonic() + 30.0,
    )
    arm1_strip = _run_adult_arm(
        _clone_adhesion_adult_at_rest(
            c1_cppn,
            snap1_on,
            cfg,
            slot_genome=InterpreterGenome.default(),
            drive_off=False,
            physics_config=arena_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=adh_cfg,
            strip_adhesion=True,
            reconstruct_tree_hinges=False,
        ),
        snap1_on,
        fr1_c,
        fr1_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=False,
        frame_stride=6,
        mono_deadline=time.monotonic() + 30.0,
    )
    arm1_frozen = _run_adult_arm(
        _clone_adhesion_adult_at_rest(
            c1_cppn,
            snap1_on,
            cfg,
            slot_genome=InterpreterGenome.default(),
            drive_off=False,
            physics_config=arena_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=adh_cfg,
            frozen_contraction_commands=fr1_c,
            frozen_bend_commands=fr1_b,
        ),
        snap1_on,
        fr1_c,
        fr1_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=False,
        frame_stride=6,
        mono_deadline=time.monotonic() + 30.0,
    )
    arm1_off = _run_adult_arm(
        _clone_adhesion_adult_at_rest(
            c1_cppn,
            snap1_on,
            cfg,
            slot_genome=InterpreterGenome.default(),
            drive_off=True,
            physics_config=arena_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=adh_cfg,
        ),
        snap1_on,
        fr1_c,
        fr1_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=True,
        frame_stride=6,
        mono_deadline=time.monotonic() + 30.0,
    )
    arm1_iso = _run_adult_arm(
        _clone_adhesion_adult_at_rest(
            c1_cppn,
            snap1_on,
            cfg,
            slot_genome=InterpreterGenome.default(),
            drive_off=False,
            physics_config=iso_phys,
            homogeneous_mode=False,
            axial_only=True,
            adhesion_config=adh_cfg,
        ),
        snap1_on,
        fr1_c,
        fr1_b,
        measure_start=cfg.measure_start_interval,
        measure_len=measure_len,
        is_drive_off=False,
        frame_stride=6,
        mono_deadline=time.monotonic() + 30.0,
    )

    for arm_rec in (arm1_on, arm1_tree, arm1_strip, arm1_frozen, arm1_off, arm1_iso):
        if arm_rec["status"] != "eligible":
            c1_failures += 1

    on_disp = float(arm1_on["displacement"]) if arm1_on["displacement"] is not None else 0.0
    tree_disp = (
        float(arm1_tree["displacement"]) if arm1_tree["displacement"] is not None else 0.0
    )
    iso_disp = (
        float(arm1_iso["displacement"]) if arm1_iso["displacement"] is not None else 1e9
    )
    c1_hard = (
        int(topo1["cells"]) >= 6
        and int(topo1["triangle_count"]) >= 3
        and int(topo1["cycle_rank"]) >= 3
        and len(snap1_on["hinges"]) == 0
        and int(topo1["max_degree"]) <= 4
        and c1_failures == 0
        and iso_disp <= 1e-12
    )
    c1_claim = (on_disp >= 0.02) and (on_disp > 2.0 * tree_disp)
    c1_profs = [int(c["profile"]) for c in snap1_on["cells"]]
    check_1 = {
        **topo1,
        "hinges": len(snap1_on["hinges"]),
        "p0_cells": c1_profs.count(0),
        "p1_cells": c1_profs.count(1),
        "p2_cells": c1_profs.count(2),
        "physics_failures": c1_failures,
        "adult_on_rft_disp": on_disp,
        "dev_tree_only_adult_on_rft_disp": tree_disp,
        "adhesion_over_dev_tree_ratio": on_disp / max(tree_disp, 1e-15),
        "adult_tree_rehinged_disp": float(arm1_strip["displacement"] or 0.0),
        "adult_frozen_drive_disp": float(arm1_frozen["displacement"] or 0.0),
        "adult_drive_off_disp": float(arm1_off["displacement"] or 0.0),
        "adult_iso_disp": iso_disp,
        "steady_next_window_disp": steady_next_disp,
        "hard_gate_passed": bool(c1_hard),
        "claim_met": bool(c1_claim),
        "cell_ids": [c["id"] for c in snap1_on["cells"]],
        "profiles": c1_profs,
        "bonds": snap1_on["bonds"],
        "adhesion_bonds": snap1_on.get("adhesion_bonds", []),
        "adult_on_frames": arm1_on["frames"],
    }

    # ------------------------------------------------------------------
    # Check 2: Hybrid 2D Truss Trunk + Hinged Bending Tail (arena + Slice 7 eco)
    # ------------------------------------------------------------------
    c2_cppn = _part_a_check2_hybrid_cppn()
    c2_runs: dict[str, dict[str, object]] = {}
    c2_snap_arena: dict[str, object] = {}
    for tag, p_cfg in (("arena", arena_phys), ("slice7_eco", eco_phys_16)):
        w2 = _AdhesionArenaWorld(
            c2_cppn,
            slot_genome=InterpreterGenome.default(),
            seed=0,
            physics_dt=p_cfg.dt,
            max_cells=p_cfg.max_cells,
            physics_config=p_cfg,
            axial_only=False,
            adhesion_config=adh_cfg,
            growth_until_interval=cfg.growth_until_interval,
        )
        fail_reason: str | None = None
        max_bl = 0.0
        try:
            for _ in range(cfg.control_steps):
                w2.step()
                max_bl = max(
                    max_bl,
                    float(
                        w2.last_completed_snapshot["physics_diagnostics"][
                            "max_bond_length"
                        ]
                    ),
                )
        except PhysicsFailure as exc:
            fail_reason = exc.reason
        snap2 = w2.snapshot()
        if tag == "arena":
            c2_snap_arena = snap2
        topo2 = body_topology_metrics(
            [c["id"] for c in snap2["cells"]],
            snap2["bonds"],
            snap2.get("adhesion_bonds", ()),
        )
        adh2 = w2._adhesion_bonds
        all_lineage = all(
            PhysicalBond(h.first, h.pivot) not in adh2
            and PhysicalBond(h.pivot, h.second) not in adh2
            for h in w2.physics_solver.hinges
        )
        bond_set2 = set(w2.physics_solver.bonds)
        tri_hinges = sum(
            1
            for h in w2.physics_solver.hinges
            if PhysicalBond(h.first, h.second) in bond_set2
        )
        c2_runs[tag] = {
            **topo2,
            "hinge_count": len(w2.physics_solver.hinges),
            "all_hinge_arms_lineage": bool(all_lineage),
            "triangle_internal_hinges": int(tri_hinges),
            "physics_failures": 0 if fail_reason is None else 1,
            "failure_reason": fail_reason,
            "max_bond_length": float(max_bl),
        }

    c2_arena = c2_runs["arena"]
    c2_eco = c2_runs["slice7_eco"]
    c2_hard = (
        int(c2_arena["triangle_count"]) >= 1
        and int(c2_arena["adhesion_bond_count"]) >= 1
        and int(c2_arena["hinge_count"]) >= 1
        and bool(c2_arena["all_hinge_arms_lineage"])
        and int(c2_arena["triangle_internal_hinges"]) == 0
        and int(c2_arena["physics_failures"]) == 0
        and int(c2_eco["physics_failures"]) == 0
        and bool(c2_eco["all_hinge_arms_lineage"])
        and int(c2_eco["triangle_internal_hinges"]) == 0
    )
    check_2 = {
        **c2_arena,
        "arena": c2_arena,
        "slice7_eco": c2_eco,
        "hard_gate_passed": bool(c2_hard),
        "cell_ids": [c["id"] for c in c2_snap_arena["cells"]],
        "profiles": [int(c["profile"]) for c in c2_snap_arena["cells"]],
        "bonds": c2_snap_arena["bonds"],
        "adhesion_bonds": c2_snap_arena.get("adhesion_bonds", []),
        "hinges": c2_snap_arena["hinges"],
        "final_positions": [c["position"] for c in c2_snap_arena["cells"]],
    }

    # ------------------------------------------------------------------
    # Check 3: 2x2 Closed Sheet & Straight +x 4-Cell Chain
    # ------------------------------------------------------------------
    w3_sheet = _AdhesionArenaWorld(
        _part_a_check3_sheet_cppn(),
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=arena_phys.dt,
        drive_off=True,
        max_cells=arena_phys.max_cells,
        physics_config=arena_phys,
        axial_only=False,
        adhesion_config=adh_cfg,
        growth_until_interval=cfg.growth_until_interval,
    )
    w3_chain = _AdhesionArenaWorld(
        _part_a_check3_chain_cppn(),
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=arena_phys.dt,
        drive_off=True,
        max_cells=arena_phys.max_cells,
        physics_config=arena_phys,
        axial_only=False,
        adhesion_config=adh_cfg,
        growth_until_interval=cfg.growth_until_interval,
    )
    for _ in range(20):
        w3_sheet.step()
        w3_chain.step()
    snap_sh = w3_sheet.snapshot()
    snap_ch = w3_chain.snapshot()
    topo_sh = body_topology_metrics(
        [c["id"] for c in snap_sh["cells"]],
        snap_sh["bonds"],
        snap_sh.get("adhesion_bonds", ()),
    )
    topo_ch = body_topology_metrics(
        [c["id"] for c in snap_ch["cells"]],
        snap_ch["bonds"],
        snap_ch.get("adhesion_bonds", ()),
    )
    sheet_rec = {**topo_sh, "hinges": len(snap_sh["hinges"])}
    chain_rec = {**topo_ch, "hinges": len(snap_ch["hinges"])}
    c3_hard = (
        sheet_rec["cells"] == 4
        and sheet_rec["bonds"] == 4
        and sheet_rec["adhesion_bond_count"] == 1
        and sheet_rec["cycle_rank"] == 1
        and sheet_rec["triangle_count"] == 0
        and sheet_rec["hinges"] == 2
        and chain_rec["cells"] == 4
        and chain_rec["bonds"] == 3
        and chain_rec["adhesion_bond_count"] == 0
        and chain_rec["cycle_rank"] == 0
        and chain_rec["triangle_count"] == 0
        and chain_rec["hinges"] == 2
    )
    check_3 = {
        "sheet_2x2": sheet_rec,
        "chain_4cell": chain_rec,
        "hard_gate_passed": bool(c3_hard),
    }

    # ------------------------------------------------------------------
    # Check 4: Dense 16-Cell 2D Body vs 16-Cell 1D Chain Timing Benchmark
    # ------------------------------------------------------------------
    drive_16_truss = _part_a_oscillator_drive_cppn(
        0.55, gain=1.5, amp_scale=1.08, opposite_by_y=True
    )
    drive_16_chain = _part_a_oscillator_drive_cppn(
        0.55, gain=0.0, amp_scale=1.08, opposite_by_y=False, bend_weight=1.5
    )
    w4_2d = _build_handbuilt_warren_truss(8, drive_16_truss, arena_phys, adh_cfg)
    w4_1d = _build_handbuilt_chain(16, drive_16_chain, arena_phys, adh_cfg)

    t0 = time.perf_counter()
    f4_2d = None
    try:
        for _ in range(cfg.control_steps):
            w4_2d.step()
    except PhysicsFailure as exc:
        f4_2d = exc.reason
    el_2d = time.perf_counter() - t0

    t0 = time.perf_counter()
    f4_1d = None
    try:
        for _ in range(cfg.control_steps):
            w4_1d.step()
    except PhysicsFailure as exc:
        f4_1d = exc.reason
    el_1d = time.perf_counter() - t0

    topo_4_2d = body_topology_metrics(
        [c.id for c in w4_2d.cells], w4_2d.physics_solver.bonds, w4_2d._adhesion_bonds
    )
    topo_4_1d = body_topology_metrics(
        [c.id for c in w4_1d.cells], w4_1d.physics_solver.bonds, w4_1d._adhesion_bonds
    )
    check_4 = {
        "dense_16cell_2d": {
            **topo_4_2d,
            "hinges": len(w4_2d.physics_solver.hinges),
            "elapsed_seconds": el_2d,
            "ms_per_interval": 1000.0 * el_2d / cfg.control_steps,
            "physics_failures": 0 if f4_2d is None else 1,
            "failure_reason": f4_2d,
        },
        "chain_16cell_1d": {
            **topo_4_1d,
            "hinges": len(w4_1d.physics_solver.hinges),
            "elapsed_seconds": el_1d,
            "ms_per_interval": 1000.0 * el_1d / cfg.control_steps,
            "physics_failures": 0 if f4_1d is None else 1,
            "failure_reason": f4_1d,
        },
        "ratio_2d_over_1d": el_2d / max(el_1d, 1e-12),
        "hard_gate_passed": bool(f4_2d is None and f4_1d is None),
    }

    # ------------------------------------------------------------------
    # Check 5: Large-Body bond_limit Stress Check (max_cells=32, Slice 7 eco physics)
    # ------------------------------------------------------------------
    drive_32 = _part_a_oscillator_drive_cppn(
        0.75, gain=1.5, amp_scale=1.08, opposite_by_y=True
    )
    w5_32 = _build_handbuilt_warren_truss(16, drive_32, eco_phys_32, adh_cfg)
    max_bl_32 = 0.0
    f5_32: str | None = None
    t0 = time.perf_counter()
    try:
        for _ in range(cfg.control_steps):
            w5_32.step()
            max_bl_32 = max(
                max_bl_32,
                float(
                    w5_32.last_completed_snapshot["physics_diagnostics"][
                        "max_bond_length"
                    ]
                ),
            )
    except PhysicsFailure as exc:
        f5_32 = exc.reason
    el_32 = time.perf_counter() - t0
    topo_32 = body_topology_metrics(
        [c.id for c in w5_32.cells], w5_32.physics_solver.bonds, w5_32._adhesion_bonds
    )
    truss_32_rec = {
        **topo_32,
        "hinges": len(w5_32.physics_solver.hinges),
        "elapsed_seconds": el_32,
        "ms_per_interval": 1000.0 * el_32 / cfg.control_steps,
        "max_bond_length": float(max_bl_32),
        "max_bond_ratio_observed": float(max_bl_32),
        "physics_failures": 0 if f5_32 is None else 1,
        "failure_reason": f5_32,
    }

    # Diagnostic observation: resonant P0-P1 dimer vs 3-cell triangulated P0-P1-P2 unit.
    res_cppn = _part_a_oscillator_drive_cppn(
        0.80, gain=12.0, amp_scale=1.20, opposite_by_y=False
    )
    w_dimer = _AdhesionArenaWorld(
        res_cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=eco_phys_32.dt,
        max_cells=32,
        physics_config=eco_phys_32,
        axial_only=True,
        adhesion_config=adh_cfg,
        growth_until_interval=1,
    )
    c_p1 = w_dimer._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=1)
    w_dimer.cells.append(c_p1)
    w_dimer.agent.cells.append(c_p1)
    w_dimer._next_birth_order = 2
    w_dimer.physics_solver = InertialPhysicsSolver(
        [PhysicalBond("cell-000000", "cell-000001")], config=eco_phys_32
    )
    dimer_max_bl = 0.0
    dimer_fail: str | None = None
    dimer_fail_step: int | None = None
    try:
        for step_i in range(cfg.control_steps):
            w_dimer.step()
            dimer_max_bl = max(
                dimer_max_bl,
                float(
                    w_dimer.last_completed_snapshot["physics_diagnostics"][
                        "max_bond_length"
                    ]
                ),
            )
    except PhysicsFailure as exc:
        dimer_fail = exc.reason
        dimer_fail_step = step_i
        # Compute peak bond length from the rejected state so the plot reflects the exceedance.
        dimer_max_bl = max(
            dimer_max_bl,
            float(np.linalg.norm(exc.positions[1] - exc.positions[0])),
        )

    w_tri = _AdhesionArenaWorld(
        res_cppn,
        slot_genome=InterpreterGenome.default(),
        seed=0,
        physics_dt=eco_phys_32.dt,
        max_cells=32,
        physics_config=eco_phys_32,
        axial_only=True,
        adhesion_config=adh_cfg,
        growth_until_interval=1,
    )
    s32 = math.sqrt(3.0) / 2.0
    t_p1 = w_tri._new_cell(1, (1.0, 0.0), (1.0, 0.0), 30.0, (0.0, 0.0), profile=1)
    t_p2 = w_tri._new_cell(2, (0.5, s32), (0.5, s32), 30.0, (0.0, 0.0), profile=2)
    w_tri.cells.extend([t_p1, t_p2])
    w_tri.agent.cells.extend([t_p1, t_p2])
    w_tri._next_birth_order = 3
    w_tri._adhesion_bonds = frozenset({PhysicalBond("cell-000001", "cell-000002")})
    w_tri.physics_solver = InertialPhysicsSolver(
        [
            PhysicalBond("cell-000000", "cell-000001"),
            PhysicalBond("cell-000000", "cell-000002"),
            PhysicalBond("cell-000001", "cell-000002"),
        ],
        config=eco_phys_32,
    )
    tri_max_bl = 0.0
    tri_fail: str | None = None
    tri_fail_step: int | None = None
    try:
        for step_i in range(cfg.control_steps):
            w_tri.step()
            tri_max_bl = max(
                tri_max_bl,
                float(
                    w_tri.last_completed_snapshot["physics_diagnostics"][
                        "max_bond_length"
                    ]
                ),
            )
    except PhysicsFailure as exc:
        tri_fail = exc.reason
        tri_fail_step = step_i

    c5_hard = (
        truss_32_rec["cells"] == 32
        and truss_32_rec["triangle_count"] >= 20
        and truss_32_rec["max_degree"] <= 4
        and truss_32_rec["physics_failures"] == 0
    )
    check_5 = {
        "physics_config": asdict(eco_phys_32),
        "truss_32": truss_32_rec,
        "dimer_p0_p1": {
            "status": "failed" if dimer_fail is not None else "completed",
            "failure_reason": dimer_fail,
            "failure_interval": dimer_fail_step,
            "max_bond_length": float(dimer_max_bl),
            "max_bond_ratio_observed": float(dimer_max_bl),
            "diagnostic_only": True,
        },
        "triangle_p0_p1_p2": {
            "status": "failed" if tri_fail is not None else "completed",
            "failure_reason": tri_fail,
            "failure_interval": tri_fail_step,
            "max_bond_length": float(tri_max_bl),
            "max_bond_ratio_observed": float(tri_max_bl),
            "diagnostic_only": True,
        },
        "hard_gate_passed": bool(c5_hard),
    }

    hard_gates_passed = bool(
        check_1["hard_gate_passed"]
        and check_2["hard_gate_passed"]
        and check_3["hard_gate_passed"]
        and check_4["hard_gate_passed"]
        and check_5["hard_gate_passed"]
    )
    claim_met = bool(check_1["claim_met"])

    summary: dict[str, object] = {
        "schema_version": 1,
        "hard_gates_passed": hard_gates_passed,
        "claim_met": claim_met,
        "all_passed": bool(hard_gates_passed and claim_met),
        "adhesion_config": asdict(adh_cfg),
        "arena_physics": asdict(arena_phys),
        "slice7_eco_physics": asdict(eco_phys_32),
        "check_1_axial_truss": check_1,
        "check_2_hybrid_trunk_tail": check_2,
        "check_3_sheet_and_chain": check_3,
        "check_4_timing_benchmark": check_4,
        "check_5_bond_limit_stress": check_5,
    }
    _plot_part_a_mechanism(out / "part_a_adhesion_mechanism.png", summary)
    # Write compact JSON (strip large frames list? Keep frames inside JSON so it's self-contained & auditable).
    cppn_runner._write_json(out / "part_a_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Part B: 3-Condition Isolated-Arena Evolution Harness & Comparator
# ---------------------------------------------------------------------------


def _provenance(deadline: float) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        Path("experiments") / "body_observation" / "neat_adhesion_evolution.py",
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


def _config_from_dict(data: dict[str, object]) -> AdhesionArenaConfig:
    raw = dict(data)
    mutation = MutationConfig(**raw.pop("mutation"))  # type: ignore[arg-type]
    structural = StructuralMutationConfig(**raw.pop("structural"))  # type: ignore[arg-type]
    compatibility = CompatibilityConfig(**raw.pop("compatibility"))  # type: ignore[arg-type]
    return AdhesionArenaConfig(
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
        "total_degree_limit_rejections",
    }
    arrays = {
        name: np.asarray(
            [row[idx] for row in rows],
            dtype=np.int64 if name in int_cols else np.float64,
        )
        for idx, name in enumerate(_METRIC_NAMES)
    }
    write_metrics_csv_npz(out_dir, arrays, header=_METRIC_NAMES)


def run_adhesion_trial(config: AdhesionArenaConfig, out_dir: str | Path) -> Path:
    """Run one bounded 3-condition adhesion evolution trial + champion ablations."""
    if not isinstance(config, AdhesionArenaConfig):
        raise ValueError("config must be an AdhesionArenaConfig")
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
    evolves_interpreter = True
    eff_crossover_prob = config.crossover_prob
    adh_cfg = config.adhesion_config_for_condition()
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
                "experiment": "neat_adhesion_topology_slice6",
                "config": asdict(config),
                "adhesion_config": None if adh_cfg is None else asdict(adh_cfg),
                "axial_only": config.is_axial_only(),
                "evolves_interpreter": evolves_interpreter,
                "effective_crossover_prob": eff_crossover_prob,
                "selection_uses_species": speciated,
                "speciation_uses_interpreter": False,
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

                    eval_res = evaluate_adhesion_candidate(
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

                evals_gen = [r["evaluation"] for r in pending_records]
                cell_counts = [int(ev["final_cells"]) for ev in evals_gen]  # type: ignore[index]
                hinge_counts = [int(ev["hinges"]) for ev in evals_gen]  # type: ignore[index]
                adh_counts = [int(ev["adhesion_bond_count"]) for ev in evals_gen]  # type: ignore[index]
                tri_counts = [int(ev["triangle_count"]) for ev in evals_gen]  # type: ignore[index]
                cyc_counts = [int(ev["cycle_rank"]) for ev in evals_gen]  # type: ignore[index]
                stem_counts = [int(ev["stem_cells"]) for ev in evals_gen]  # type: ignore[index]
                musc_counts = [int(ev["muscle_cells"]) for ev in evals_gen]  # type: ignore[index]
                skel_counts = [int(ev["skeleton_cells"]) for ev in evals_gen]  # type: ignore[index]
                loci_counts = [int(ev["differing_slot_loci"]) for ev in evals_gen]  # type: ignore[index]
                deg_rej_gen = sum(int(ev["degree_limit_rejections"]) for ev in evals_gen)  # type: ignore[index]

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
                        float(np.mean(adh_counts)),
                        float(np.mean(tri_counts)),
                        float(np.mean(cyc_counts)),
                        float(np.mean(stem_counts)),
                        float(np.mean(musc_counts)),
                        float(np.mean(skel_counts)),
                        float(np.mean(loci_counts)),
                        int(deg_rej_gen),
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
                        "mean_adhesion_bonds": float(np.mean(adh_counts)),
                        "mean_triangles": float(np.mean(tri_counts)),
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
        ablation = run_adhesion_ablation_assay(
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
            "adhesion_bond_count": best_overall_info["adhesion_bond_count"],
            "triangle_count": best_overall_info["triangle_count"],
            "cycle_rank": best_overall_info["cycle_rank"],
            "topology_class": best_overall_info["topology_class"],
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
    result = tuple(AdhesionArenaConfig(seed=v).seed for v in values)
    _require(
        1 <= len(result) <= 8 and len(set(result)) == len(result),
        "seed plan must contain 1 to 8 distinct nonnegative integer seeds",
    )
    return result


def execute_adhesion_suite(
    run_root: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    conditions: Sequence[Condition] = CONDITIONS,
    template: AdhesionArenaConfig | None = None,
    suite_timeout_seconds: float = 25200.0,
    max_workers: int = 1,
) -> Path:
    """Execute primary and repeat trials sequentially or in parallel via parallel_trials.py."""
    seeds = _seeds_tuple(seeds)
    cond_tuple = tuple(conditions)
    _require(
        set(cond_tuple) == set(CONDITIONS) and len(cond_tuple) == len(CONDITIONS),
        "conditions must be a permutation of CONDITIONS",
    )
    template = AdhesionArenaConfig() if template is None else template
    if not isinstance(template, AdhesionArenaConfig):
        raise ValueError("template must be an AdhesionArenaConfig")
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
        "cpu_count": os.cpu_count(),
        "approved_budget": seeds == SEEDS and template == AdhesionArenaConfig(),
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
            worker_module="experiments.body_observation.neat_adhesion_evolution",
            worker_func="run_adhesion_trial",
            manifest=manifest,
            manifest_path=root / "suite.json",
            suite_started_perf=suite_started,
            suite_timeout_seconds=suite_timeout,
            max_workers=int(max_workers),
            inline_callable=run_adhesion_trial,  # type: ignore[arg-type]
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
class _LoadedAdhesionTrial:
    rows: list[dict[str, object]]
    initial_pairs: list[tuple[dict[str, object], dict[str, object]]]
    tracker: dict[str, object]
    parent_pools: list[dict[str, object]]
    species_csv: list[dict[str, str]]
    ablation: dict[str, object]
    metrics: dict[str, np.ndarray]
    summary: dict[str, object]


def _load_and_verify_trial(
    path: Path, expected_cfg: AdhesionArenaConfig, suite_prov: dict[str, object]
) -> _LoadedAdhesionTrial:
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
        and cfg_doc["experiment"] == "neat_adhesion_topology_slice6"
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
    iso_disp = ablation["adult_iso"]["displacement"]
    _require(
        iso_disp is None or float(iso_disp) <= 1e-12,
        f"{path}: adult_iso displacement exceeded 1e-12 invariance bound",
    )
    if expected_cfg.condition == "adhesion_axial_only":
        _require(
            ablation["adult_axial_only"]["status"] == "not_applicable"
            and int(ablation["hinge_count"]) == 0,
            f"{path}: adhesion_axial_only must have zero hinges and not_applicable adult_axial_only",
        )
    if expected_cfg.condition == "tree_bend_control":
        _require(
            ablation["adult_tree_rehinged"]["status"] == "not_applicable"
            and ablation["dev_tree_only"]["status"] == "not_applicable"
            and int(ablation["adhesion_bond_count"]) == 0,
            f"{path}: tree_bend_control must have zero adhesion bonds",
        )

    with np.load(path / "metrics.npz") as npz_data:
        metrics = {name: np.array(npz_data[name], copy=True) for name in _METRIC_NAMES}

    lines = (path / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == planned, f"{path}: candidate count mismatch")
    rows: list[dict[str, object]] = []
    inelig_reasons: Counter[str] = Counter()
    topo_counts: Counter[str] = Counter()
    adhered_eligible = 0
    triangulated_eligible = 0
    coexistence_eligible = 0
    total_deg_rej = 0
    total_finish_deg_rej = 0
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
        if expected_cfg.condition == "adhesion_axial_only":
            _require(
                int(row["hinges"]) == 0,
                f"{path}: nonzero hinges in adhesion_axial_only at {row['candidate_id']}",
            )
        if expected_cfg.condition == "tree_bend_control":
            _require(
                int(row["adhesion_bond_count"]) == 0,
                f"{path}: nonzero adhesion bonds in tree_bend_control at {row['candidate_id']}",
            )
        rows.append(row)
        topo_counts[str(row["topology_class"])] += 1
        total_deg_rej += int(row["degree_limit_rejections"])
        total_finish_deg_rej += int(row["finish_degree_limit_rejections"])
        if row["status"] == "ineligible":
            inelig_reasons[str(row["reason"])] += 1
        elif row["status"] == "eligible":
            if int(row["adhesion_bond_count"]) >= 1:
                adhered_eligible += 1
                if int(row["hinges"]) >= 1:
                    coexistence_eligible += 1
            if int(row["triangle_count"]) >= 1:
                triangulated_eligible += 1

    initial_pairs = [
        (r["genotype"], r["interpreter_genotype"])
        for r in rows[: expected_cfg.population_size]
    ]
    best_disp_overall = float(np.max(metrics["max_displacement"]))

    def _opt_float(v: object) -> float | None:
        return None if v is None else float(v)  # type: ignore[arg-type]

    eco_rec = ablation["ecosystem_transfer_check"]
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
        "final_mean_cells": float(metrics["mean_final_cells"][-1]),
        "final_max_cells": int(metrics["max_final_cells"][-1]),
        "final_mean_hinges": float(metrics["mean_hinges"][-1]),
        "final_mean_adhesion_bonds": float(metrics["mean_adhesion_bonds"][-1]),
        "final_mean_triangles": float(metrics["mean_triangles"][-1]),
        "final_mean_cycle_rank": float(metrics["mean_cycle_rank"][-1]),
        "adhered_eligible_candidates": int(adhered_eligible),
        "triangulated_eligible_candidates": int(triangulated_eligible),
        "coexistence_eligible_candidates": int(coexistence_eligible),
        "total_degree_limit_rejections": int(total_deg_rej),
        "total_finish_degree_limit_rejections": int(total_finish_deg_rej),
        "topology_class_counts": dict(topo_counts),
        "total_ineligible": int(np.sum(metrics["ineligible_count"])),
        "ineligible_reasons": dict(inelig_reasons),
        "oscillating_candidates": int(
            sum(1 for r in rows if bool(r.get("has_oscillating_cell")))
        ),
        "champion_id": ablation["champion_id"],
        "champion_cells": int(ablation["final_cells"]),
        "champion_bonds": int(ablation["bond_count"]),
        "champion_adhesion_bonds": int(ablation["adhesion_bond_count"]),
        "champion_triangles": int(ablation["triangle_count"]),
        "champion_cycle_rank": int(ablation["cycle_rank"]),
        "champion_hinges": int(ablation["hinge_count"]),
        "champion_topology_class": str(ablation["topology_class"]),
        "champion_continuous_displacement": float(ablation["continuous_displacement"]),
        "champion_adult_on": _opt_float(ablation["adult_on"]["displacement"]),
        "champion_adult_iso": _opt_float(ablation["adult_iso"]["displacement"]),
        "champion_adult_drive_off": _opt_float(
            ablation["adult_drive_off"]["displacement"]
        ),
        "champion_adult_frozen_drive": _opt_float(
            ablation["adult_frozen_drive"]["displacement"]
        ),
        "champion_adult_axial_only": _opt_float(
            ablation["adult_axial_only"]["displacement"]
        ),
        "champion_adult_axial_only_status": str(
            ablation["adult_axial_only"]["status"]
        ),
        "champion_adult_homogenized": _opt_float(
            ablation["adult_homogenized"]["displacement"]
        ),
        "champion_adult_tree_rehinged": _opt_float(
            ablation["adult_tree_rehinged"]["displacement"]
        ),
        "champion_adult_tree_rehinged_status": str(
            ablation["adult_tree_rehinged"]["status"]
        ),
        "champion_dev_tree_only": _opt_float(ablation["dev_tree_only"]["displacement"]),
        "champion_dev_tree_only_adult_on": _opt_float(
            ablation["dev_tree_only"].get("adult_on_displacement")
        ),
        "champion_dev_tree_only_status": str(ablation["dev_tree_only"]["status"]),
        "champion_dev_default_interpreter": _opt_float(
            ablation["dev_default_interpreter"]["displacement"]
        ),
        "champion_eco_transfer_status": str(eco_rec["status"]),
        "champion_eco_transfer_reason": eco_rec["reason"],
        "champion_eco_transfer_max_bond_ratio": _opt_float(
            eco_rec.get("max_bond_ratio_observed")
        ),
    }
    return _LoadedAdhesionTrial(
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
    """Prioritize adhered organisms with positive active gain over frozen drive."""
    if not entries:
        raise ValueError("entries must be nonempty")
    adhered_active: list[tuple[float, float, str, int, dict[str, object]]] = []
    any_active: list[tuple[float, float, str, int, dict[str, object]]] = []
    fallback: list[tuple[float, str, int, dict[str, object]]] = []

    for cond, seed, ab in entries:
        p_raw = ab["adult_on"]["displacement"]  # type: ignore[index]
        f_raw = ab["adult_frozen_drive"]["displacement"]  # type: ignore[index]
        p_val = -1.0 if p_raw is None else float(p_raw)
        fallback.append((p_val, cond, seed, ab))
        if p_raw is not None and f_raw is not None:
            gain = float(p_raw) - float(f_raw)
            if gain > 1e-9:
                any_active.append((gain, float(p_raw), cond, seed, ab))
                if int(ab["adhesion_bond_count"]) >= 1:  # type: ignore[arg-type]
                    adhered_active.append((gain, float(p_raw), cond, seed, ab))

    if adhered_active:
        gain, p_val, cond, seed, chosen = max(
            adhered_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best adhered active swimmer: {cond} s{seed} ({chosen['champion_id']}, "
            f"c={chosen['final_cells']}, adh={chosen['adhesion_bond_count']}, "
            f"tri={chosen['triangle_count']}, h={chosen['hinge_count']}, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_adhered_active_gain",
                "active_gain": gain,
                "adult_on": p_val,
            },
        )
    if any_active:
        gain, p_val, cond, seed, chosen = max(
            any_active, key=lambda item: (item[0], item[1])
        )
        title = (
            f"Best active swimmer: {cond} s{seed} ({chosen['champion_id']}, "
            f"c={chosen['final_cells']}, active Δ={gain:+.4f})"
        )
        return (
            chosen,
            title,
            {
                "condition": cond,
                "seed": seed,
                "champion_id": chosen["champion_id"],
                "selection_basis": "max_any_active_gain_fallback",
                "active_gain": gain,
                "adult_on": p_val,
            },
        )
    p_val, cond, seed, chosen = max(fallback, key=lambda item: item[0])
    title = f"Top adult-displacement candidate: {cond} s{seed} ({chosen['champion_id']})"
    return (
        chosen,
        title,
        {
            "condition": cond,
            "seed": seed,
            "champion_id": chosen["champion_id"],
            "selection_basis": "passive_fallback",
            "active_gain": None,
            "adult_on": None if p_val < 0 else p_val,
        },
    )


def _plot_evolution_comparison(
    path: Path,
    seeds: tuple[int, ...],
    curves: dict[tuple[str, int], dict[str, np.ndarray]],
    per_trial: list[dict[str, object]],
    template: AdhesionArenaConfig,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    colors = {
        "adhesion_bend_full": "tab:blue",
        "tree_bend_control": "tab:purple",
        "adhesion_axial_only": "tab:orange",
    }
    labels = {
        "adhesion_bend_full": "adhesion_bend_full (Adhesion + Bend)",
        "tree_bend_control": "tree_bend_control (Tree + Bend, Step 2-B parity)",
        "adhesion_axial_only": "adhesion_axial_only (Adhesion + Axial only)",
    }
    generations = curves[(CONDITIONS[0], seeds[0])]["generation"]
    ax_disp, ax_topo, ax_cls, ax_ab = axes.flat

    for cond in CONDITIONS:
        max_stack = np.vstack([curves[(cond, s)]["max_displacement"] for s in seeds])
        adh_stack = np.vstack([curves[(cond, s)]["mean_adhesion_bonds"] for s in seeds])
        tri_stack = np.vstack([curves[(cond, s)]["mean_triangles"] for s in seeds])
        for idx in range(len(seeds)):
            ax_disp.plot(
                generations, max_stack[idx], color=colors[cond], alpha=0.22, linewidth=1.0
            )
        ax_disp.plot(
            generations,
            np.mean(max_stack, axis=0),
            color=colors[cond],
            linewidth=2.3,
            label=labels[cond],
        )
        ax_topo.plot(
            generations,
            np.mean(adh_stack, axis=0),
            color=colors[cond],
            linewidth=2.2,
            linestyle="-",
            label=f"{cond}: adhesion bonds",
        )
        ax_topo.plot(
            generations,
            np.mean(tri_stack, axis=0),
            color=colors[cond],
            linewidth=1.8,
            linestyle="--",
            label=f"{cond}: triangles",
        )

    win_str = f"{template.measure_start_interval}..{template.control_steps}"
    ax_disp.set(
        title=f"Generation max displacement ||Δx_COM|| ({win_str})",
        xlabel="Generation",
        ylabel="Displacement (cell diameters)",
    )
    ax_disp.legend(fontsize=7.6)
    ax_disp.grid(alpha=0.3)

    ax_topo.set(
        title="Mean adhesion bonds (solid) & triangles (dashed) per organism",
        xlabel="Generation",
        ylabel="Count per organism",
    )
    ax_topo.legend(fontsize=7.0, ncol=2)
    ax_topo.grid(alpha=0.3)

    # Panel (1, 0): Topology class fractions across all candidates (first replicate)
    topo_order = (
        "single_cell",
        "chain",
        "branching_tree",
        "cyclic_non_triangle",
        "triangulated_truss",
    )
    topo_colors = {
        "single_cell": "#cccccc",
        "chain": "#7f8c8d",
        "branching_tree": "#3498db",
        "cyclic_non_triangle": "#f39c12",
        "triangulated_truss": "#e74c3c",
    }
    x_c = np.arange(len(CONDITIONS))
    bottom = np.zeros(len(CONDITIONS), dtype=np.float64)
    for t_cls in topo_order:
        fracs = []
        for cond in CONDITIONS:
            c_rows = [r for r in per_trial if r["condition"] == cond]
            total = sum(
                sum(int(v) for v in r["topology_class_counts"].values())  # type: ignore[union-attr]
                for r in c_rows
            )
            cnt = sum(
                int(r["topology_class_counts"].get(t_cls, 0))  # type: ignore[union-attr]
                for r in c_rows
            )
            fracs.append(100.0 * cnt / max(total, 1))
        ax_cls.bar(
            x_c, fracs, bottom=bottom, width=0.55, color=topo_colors[t_cls], label=t_cls
        )
        bottom += np.asarray(fracs)
    ax_cls.set_xticks(x_c, list(CONDITIONS), fontsize=8.0)
    ax_cls.set_ylabel("Candidates (%)")
    ax_cls.set_ylim(0.0, 105.0)
    ax_cls.set_title("Body topology class distribution (all candidates, first replicate)")
    ax_cls.legend(fontsize=7.3, loc="upper right")
    ax_cls.grid(alpha=0.25, axis="y")

    # Panel (1, 1): Champion adult ablations (mean across seeds per condition)
    ab_metrics = (
        ("champion_adult_on", "Adult ON", "tab:blue"),
        ("champion_adult_tree_rehinged", "Tree Rehinged", "tab:orange"),
        ("champion_adult_axial_only", "Axial Only", "tab:red"),
        ("champion_adult_frozen_drive", "Frozen Drive", "tab:gray"),
        ("champion_dev_tree_only_adult_on", "Dev Tree ON", "tab:purple"),
    )
    width = 0.15
    for m_idx, (key, lbl, col) in enumerate(ab_metrics):
        vals = []
        for cond in CONDITIONS:
            c_rows = [
                float(r[key])
                for r in per_trial
                if r["condition"] == cond and r[key] is not None
            ]
            vals.append(float(np.mean(c_rows)) if c_rows else 0.0)
        ax_ab.bar(
            x_c + (m_idx - 2.0) * width, vals, width=width, color=col, label=lbl
        )
    ax_ab.set_xticks(x_c, list(CONDITIONS), fontsize=8.0)
    ax_ab.set_ylabel(f"Mean champion ||ΔCOM|| ({win_str})")
    ax_ab.set_title("Mean champion adult ablations (applicable trials only)")
    ax_ab.legend(fontsize=7.2)
    ax_ab.grid(alpha=0.25, axis="y")

    fig.suptitle(
        "Strategy D Slice 6: 2D Birth-Time Local Adhesion Evolution & Coexistence Comparison"
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def _plot_best_morphologies(
    path: Path,
    seeds: tuple[int, ...],
    ablations: dict[tuple[str, int], dict[str, object]],
) -> None:
    nrows = len(CONDITIONS)
    ncols = len(seeds)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 4.1 * nrows), squeeze=False
    )

    for r_idx, cond in enumerate(CONDITIONS):
        for c_idx, seed in enumerate(seeds):
            ax = axes[r_idx][c_idx]
            ab = ablations[(cond, seed)]
            cell_ids: list[str] = ab["cell_ids"]  # type: ignore[assignment]
            profiles: list[int] = ab["profiles"]  # type: ignore[assignment]
            bonds: list[list[str]] = ab["bonds"]  # type: ignore[assignment]
            adh_set = {
                PhysicalBond(u, v) for u, v in ab.get("adhesion_bonds", ())  # type: ignore[union-attr]
            }
            hinges: list[list[object]] = ab.get("hinges", [])  # type: ignore[assignment]
            hinge_pivots = {str(h[1]) for h in hinges}
            idx_map = {cid: i for i, cid in enumerate(cell_ids)}
            prof_map = {cid: p for cid, p in zip(cell_ids, profiles)}

            arm_frames = ab["adult_on"]["frames"]  # type: ignore[index]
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
                    color="#999999",
                    linewidth=0.9,
                    linestyle=":",
                    alpha=0.35,
                    zorder=1,
                )
            for pt in start_pts:
                ax.add_patch(
                    patches.Circle(
                        (float(pt[0]), float(pt[1])),
                        0.5,
                        facecolor="none",
                        edgecolor="#888888",
                        linewidth=0.8,
                        linestyle=":",
                        alpha=0.35,
                        zorder=1,
                    )
                )

            for u, v in bonds:
                pu, pv = end_pts[idx_map[u]], end_pts[idx_map[v]]
                is_adh = PhysicalBond(u, v) in adh_set
                has_skel = prof_map[u] == 2 or prof_map[v] == 2
                ax.plot(
                    [pu[0], pv[0]],
                    [pu[1], pv[1]],
                    color=(
                        _ADHESION_COLOR
                        if is_adh
                        else (_SKELETON_LINEAGE_COLOR if has_skel else _LINEAGE_COLOR)
                    ),
                    linestyle="--" if is_adh else "-",
                    linewidth=2.4 if is_adh else (3.1 if has_skel else 2.0),
                    zorder=3,
                )
            for cid, pt, prof in zip(cell_ids, end_pts, profiles):
                ax.add_patch(
                    patches.Circle(
                        (float(pt[0]), float(pt[1])),
                        0.5,
                        facecolor=_PROFILE_COLORS[prof],
                        edgecolor="gold" if cid in hinge_pivots else "black",
                        linewidth=2.2 if cid in hinge_pivots else 1.0,
                        alpha=0.70,
                        zorder=4,
                    )
                )

            ax.plot(com_pts[:, 0], com_pts[:, 1], color="gold", linewidth=2.1, zorder=5)
            ax.scatter([com_pts[0, 0]], [com_pts[0, 1]], color="black", marker="x", s=36, zorder=6)

            def _fmt(val: object) -> str:
                return "n/a" if val is None else f"{float(val):.3f}"  # type: ignore[arg-type]

            on_s = _fmt(ab["adult_on"]["displacement"])  # type: ignore[index]
            rh_s = _fmt(ab["adult_tree_rehinged"]["displacement"])  # type: ignore[index]
            fr_s = _fmt(ab["adult_frozen_drive"]["displacement"])  # type: ignore[index]
            ax.set_title(
                f"{cond} | s{seed} ({ab['champion_id']}, {ab['topology_class']})\n"
                f"c={ab['final_cells']} adh={ab['adhesion_bond_count']} tri={ab['triangle_count']} h={ab['hinge_count']} | "
                f"on={on_s}, rh={rh_s}, fr={fr_s}",
                fontsize=7.4,
            )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Stem [P0]", markerfacecolor=_PROFILE_COLORS[0], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Muscle [P1]", markerfacecolor=_PROFILE_COLORS[1], markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Skeleton [P2]", markerfacecolor=_PROFILE_COLORS[2], markersize=9),
        Line2D([0], [0], color=_LINEAGE_COLOR, lw=2.2, linestyle="-", label="Lineage bond"),
        Line2D([0], [0], color=_ADHESION_COLOR, lw=2.4, linestyle="--", label="Adhesion bond"),
        Line2D([0], [0], marker="o", color="w", label="Hinge pivot (gold rim)", markerfacecolor="#dddddd", markeredgecolor="gold", markeredgewidth=2.0, markersize=9),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle(
        "Slice 6 Champion Morphologies\nLineage (solid) vs Adhesion (dashed orange) & Hinges (gold rim)",
        fontsize=10.5 if ncols >= 2 else 9.0,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.945))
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
    keyframe_png_path: Path | None = None,
) -> None:
    # Choose the 2nd comparison panel dynamically among applicable arms.
    second_arm = (
        ("adult_tree_rehinged", "Adult Tree-Rehinged (Adhesion Stripped)")
        if champion_ablation["adult_tree_rehinged"]["status"] == "eligible"  # type: ignore[index]
        else (
            ("adult_axial_only", "Adult Axial-Only (Hinges Removed)")
            if champion_ablation["adult_axial_only"]["status"] == "eligible"  # type: ignore[index]
            else ("adult_homogenized", "Adult Homogenized")
        )
    )
    arms = (
        ("adult_on", "Adult ON"),
        second_arm,
        ("adult_frozen_drive", "Adult Frozen-Drive"),
        ("adult_drive_off", "Adult Drive-Off"),
    )
    cell_ids: list[str] = champion_ablation["cell_ids"]  # type: ignore[assignment]
    profiles: list[int] = champion_ablation["profiles"]  # type: ignore[assignment]
    idx_map = {cid: i for i, cid in enumerate(cell_ids)}
    prof_map = {cid: p for cid, p in zip(cell_ids, profiles)}
    n_frames = max(
        len(champion_ablation[arm_key]["frames"]) for arm_key, _ in arms  # type: ignore[index]
    )

    global_span = 2.8
    panel_bounds = []
    for arm_key, _ in arms:
        arm_frames = champion_ablation[arm_key]["frames"]  # type: ignore[index]
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        pad = 0.95
        x_lo, x_hi = float(np.min(all_pts[:, :, 0])) - pad, float(np.max(all_pts[:, :, 0])) + pad
        y_lo, y_hi = float(np.min(all_pts[:, :, 1])) - pad, float(np.max(all_pts[:, :, 1])) + pad
        global_span = max(global_span, x_hi - x_lo, y_hi - y_lo)
        panel_bounds.append((0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)))

    fig = plt.figure(figsize=(10.8, 10.2))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 0.72])
    spatial_axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    ax_wave = fig.add_subplot(gs[2, :])
    panel_artists = []

    for ax, (xm, ym), (arm_key, title) in zip(spatial_axes, panel_bounds, arms):
        arm_rec = champion_ablation[arm_key]  # type: ignore[index]
        arm_frames = arm_rec["frames"]
        arm_bonds: list[list[str]] = arm_rec.get("bonds", champion_ablation["bonds"])
        arm_adh_set = {
            PhysicalBond(u, v)
            for u, v in arm_rec.get(
                "adhesion_bonds", champion_ablation.get("adhesion_bonds", ())
            )
        }
        all_pts = np.array([f["positions"] for f in arm_frames], dtype=np.float64)
        start_pts = all_pts[0]
        com_pts = np.array([f["com"] for f in arm_frames], dtype=np.float64)
        ax.set_xlim(xm - 0.5 * global_span, xm + 0.5 * global_span)
        ax.set_ylim(ym - 0.5 * global_span, ym + 0.5 * global_span)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        for pt in start_pts:
            ax.add_patch(
                patches.Circle(
                    (float(pt[0]), float(pt[1])),
                    0.5,
                    facecolor="none",
                    edgecolor="#777777",
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.35,
                    zorder=1,
                )
            )
        b_lines = []
        for u, v in arm_bonds:
            is_adh = PhysicalBond(u, v) in arm_adh_set
            has_skel = prof_map[u] == 2 or prof_map[v] == 2
            line = ax.plot(
                [],
                [],
                color=(
                    _ADHESION_COLOR
                    if is_adh
                    else (_SKELETON_LINEAGE_COLOR if has_skel else _LINEAGE_COLOR)
                ),
                linestyle="--" if is_adh else "-",
                linewidth=2.4 if is_adh else (3.1 if has_skel else 2.0),
                zorder=3,
            )[0]
            b_lines.append((line, u, v))
        circles = []
        for prof in profiles:
            circ = patches.Circle(
                (0.0, 0.0),
                0.5,
                facecolor=_PROFILE_COLORS[prof],
                edgecolor="black",
                linewidth=1.0,
                alpha=0.68,
                zorder=4,
            )
            ax.add_patch(circ)
            circles.append(circ)
        com_line = ax.plot([], [], color="gold", linewidth=2.2, zorder=5)[0]
        com_dot = ax.plot([], [], color="darkorange", marker="o", markersize=5, zorder=6)[0]
        title_obj = ax.set_title(title, fontsize=9.0)
        panel_artists.append(
            (arm_frames, com_pts, title, b_lines, circles, com_line, com_dot, title_obj)
        )

    on_data = champion_ablation["adult_on"]  # type: ignore[index]
    sec_data = champion_ablation[second_arm[0]]  # type: ignore[index]
    fr_data = champion_ablation["adult_frozen_drive"]  # type: ignore[index]
    t_start = int(champion_ablation.get("measure_start_interval", 0))  # type: ignore[arg-type]
    use_bend = int(champion_ablation.get("hinge_count", 0)) > 0  # type: ignore[arg-type]
    sig_key = "bend_series" if use_bend else "command_series"
    sig_arr = np.asarray(on_data.get(sig_key, []), dtype=np.float64)
    t_end = int(
        champion_ablation.get("control_steps", t_start + max(1, sig_arr.shape[0] - 1))  # type: ignore[arg-type]
    )
    if sig_arr.ndim == 2 and sig_arr.shape[0] > 0:
        t_full = t_start + np.arange(sig_arr.shape[0], dtype=np.float64)
        for c_i, prof in enumerate(profiles):
            ax_wave.plot(
                t_full, sig_arr[:, c_i], color=_PROFILE_COLORS[prof], lw=1.2, alpha=0.72
            )
    ax_wave.set_xlim(float(t_start), float(max(t_start + 1, t_end)))
    ax_wave.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax_wave.set_ylim(-1.08, 1.08)
    ax_wave.set_xlabel("Control interval", fontsize=8.5)
    ax_wave.set_ylabel("applied_bend" if use_bend else "applied_contraction", fontsize=8.5)
    ax_wave.grid(True, alpha=0.25)

    ax_disp = ax_wave.twinx()
    for d_rec, col, ls, lbl in (
        (on_data, "darkgoldenrod", "-", "||ΔCOM|| Adult ON"),
        (sec_data, "tab:purple", "-.", f"||ΔCOM|| {second_arm[1]}"),
        (fr_data, "#555555", "--", "||ΔCOM|| Frozen-Drive"),
    ):
        d_frames = d_rec["frames"]
        d_t = np.asarray([f["interval"] for f in d_frames], dtype=np.float64)
        d_coms = np.asarray([f["com"] for f in d_frames], dtype=np.float64)
        d_curve = np.hypot(*(d_coms - d_coms[0]).T)
        ax_disp.plot(d_t, d_curve, color=col, lw=1.8, ls=ls, label=lbl)
    ax_disp.set_ylabel("||ΔCOM|| (cells)", color="darkgoldenrod", fontsize=8.5)
    ax_disp.legend(loc="upper left", fontsize=7.2)
    ax_wave.set_title(
        "Adult commands (Green=P0, Red=P1, Navy=P2) & ||ΔCOM|| trajectory", fontsize=8.6
    )
    time_cursor = ax_wave.axvline(float(t_start), color="crimson", lw=1.5, zorder=7)
    suptitle = fig.suptitle(f"{label_prefix} (interval = {t_start})", fontsize=9.6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(f_idx: int):
        ref_frames = max((p[0] for p in panel_artists), key=len)
        interval_num = ref_frames[min(f_idx, len(ref_frames) - 1)]["interval"]
        time_cursor.set_xdata([float(interval_num), float(interval_num)])
        suptitle.set_text(
            f"{label_prefix} (t={interval_num} | Solid=Lineage, Dashed Orange=Adhesion)"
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
            for line, u, v in b_lines:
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
        if keyframe_png_path is not None:
            update(max(0, n_frames - 1))
            fig.savefig(keyframe_png_path, dpi=125)
    finally:
        plt.close(fig)


def compare_adhesion_suite(
    run_root: str | Path,
    out_dir: str | Path,
    *,
    compare_timeout_seconds: float = 360.0,
) -> dict[str, object]:
    """Read-only semantic comparator and PNG/GIF renderer for Slice 6."""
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
            Path("experiments") / "body_observation" / "neat_adhesion_evolution.py"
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
        ablations: dict[tuple[str, int], dict[str, object]] = {}
        ablation_entries: list[tuple[str, int, dict[str, object]]] = []
        per_trial: list[dict[str, object]] = []
        paired: list[dict[str, object]] = []
        restored_genotypes = 0

        for seed in seeds:
            seed_init_ref: list[tuple[dict[str, object], dict[str, object]]] | None = None
            seed_best: dict[str, float] = {}
            seed_adh: dict[str, int] = {}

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
                seed_adh[condition] = int(
                    first.summary["adhered_eligible_candidates"]  # type: ignore[arg-type]
                )
                del first, repeat

            paired.append(
                {
                    "seed": seed,
                    "best_adhesion_bend_full": seed_best["adhesion_bend_full"],
                    "best_tree_bend_control": seed_best["tree_bend_control"],
                    "best_adhesion_axial_only": seed_best["adhesion_axial_only"],
                    "adhesion_bend_minus_tree_bend": seed_best["adhesion_bend_full"]
                    - seed_best["tree_bend_control"],
                    "adhesion_bend_minus_axial_only": seed_best["adhesion_bend_full"]
                    - seed_best["adhesion_axial_only"],
                    "adhered_eligible_bend_full": seed_adh["adhesion_bend_full"],
                    "adhered_eligible_axial_only": seed_adh["adhesion_axial_only"],
                }
            )

        cppn_runner._remaining(deadline)
        _write_csv(out / "summary.csv", per_trial)
        _write_csv(out / "paired.csv", paired)
        _plot_evolution_comparison(
            out / "adhesion_evolution_comparison.png", seeds, curves, per_trial, template
        )
        cppn_runner._remaining(deadline)
        _plot_best_morphologies(out / "best_morphologies.png", seeds, ablations)
        cppn_runner._remaining(deadline)
        gif_ablation, gif_label, gif_meta = _select_gif_representative(ablation_entries)
        _save_best_gaits_gif(
            out / "best_gaits.gif",
            gif_ablation,
            label_prefix=gif_label,
            keyframe_png_path=out / "best_gaits_keyframe.png",
        )
        cppn_runner._remaining(deadline)

        condition_aggregates: dict[str, dict[str, object]] = {}
        for cond in CONDITIONS:
            c_rows = [r for r in per_trial if r["condition"] == cond]

            def _mean_opt(key: str) -> float | None:
                vals = [float(r[key]) for r in c_rows if r[key] is not None]  # type: ignore[arg-type]
                return float(np.mean(vals)) if vals else None

            iso_vals = [
                float(r["champion_adult_iso"])  # type: ignore[arg-type]
                for r in c_rows
                if r["champion_adult_iso"] is not None
            ]
            condition_aggregates[cond] = {
                "mean_best_displacement": float(
                    np.mean([r["best_overall_displacement"] for r in c_rows])
                ),
                "max_best_displacement": float(
                    np.max([r["best_overall_displacement"] for r in c_rows])
                ),
                "mean_final_cells": float(
                    np.mean([r["final_mean_cells"] for r in c_rows])
                ),
                "mean_final_hinges": float(
                    np.mean([r["final_mean_hinges"] for r in c_rows])
                ),
                "mean_final_adhesion_bonds": float(
                    np.mean([r["final_mean_adhesion_bonds"] for r in c_rows])
                ),
                "mean_final_triangles": float(
                    np.mean([r["final_mean_triangles"] for r in c_rows])
                ),
                "total_adhered_eligible_first": int(
                    sum(int(r["adhered_eligible_candidates"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "total_triangulated_eligible_first": int(
                    sum(int(r["triangulated_eligible_candidates"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "total_coexistence_eligible_first": int(
                    sum(int(r["coexistence_eligible_candidates"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "total_degree_limit_rejections_first": int(
                    sum(int(r["total_degree_limit_rejections"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "total_finish_degree_limit_rejections_first": int(
                    sum(int(r["total_finish_degree_limit_rejections"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "total_ineligible_first": int(
                    sum(int(r["total_ineligible"]) for r in c_rows)  # type: ignore[arg-type]
                ),
                "mean_champion_adult_on": _mean_opt("champion_adult_on"),
                "mean_champion_adult_tree_rehinged": _mean_opt(
                    "champion_adult_tree_rehinged"
                ),
                "mean_champion_adult_axial_only": _mean_opt("champion_adult_axial_only"),
                "mean_champion_adult_frozen_drive": _mean_opt(
                    "champion_adult_frozen_drive"
                ),
                "mean_champion_dev_tree_only": _mean_opt("champion_dev_tree_only"),
                "mean_champion_dev_default_interpreter": _mean_opt(
                    "champion_dev_default_interpreter"
                ),
                "max_champion_adult_iso": float(np.max(iso_vals)) if iso_vals else None,
                "eco_transfer_eligible_count": int(
                    sum(
                        1
                        for r in c_rows
                        if r["champion_eco_transfer_status"] == "eligible"
                    )
                ),
            }

        planned = template.population_size * (template.generations + 1)
        summary: dict[str, object] = {
            "status": "completed",
            "approved_budget": seeds == SEEDS and template == AdhesionArenaConfig(),
            "trials": expected_trials,
            "repeat_pairs": len(seeds) * len(CONDITIONS),
            "candidate_rollouts": expected_trials * planned,
            "restored_genotypes": restored_genotypes,
            "repeat_matches": True,
            "initial_populations_match": True,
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
    suite_timeout_seconds: float = 3600.0,
) -> dict[str, object]:
    """Run Stage-0 Pilot (Part A + seed 0 x 3 conditions x 2 reps) and evaluate all gates."""
    root = Path(pilot_root)
    root.mkdir(parents=True, exist_ok=False)
    template = AdhesionArenaConfig()

    print("[Pilot] Running Part A (5 deterministic checks)...", flush=True)
    part_a = run_part_a_diagnostics(root / "part_a", config=template)
    print(
        f"[Pilot] Part A done: hard_gates_passed={part_a['hard_gates_passed']}, "
        f"claim_met={part_a['claim_met']}, "
        f"c1_on={part_a['check_1_axial_truss']['adult_on_rft_disp']:.5f}, "
        f"c1_tree={part_a['check_1_axial_truss']['dev_tree_only_adult_on_rft_disp']:.5f}",
        flush=True,
    )

    print(
        f"[Pilot] Running seed 0 x 3 conditions x 2 reps = 6 trials (workers={max_workers})...",
        flush=True,
    )
    execute_adhesion_suite(
        root / "runs",
        seeds=(0,),
        conditions=CONDITIONS,
        template=template,
        suite_timeout_seconds=suite_timeout_seconds,
        max_workers=max_workers,
    )
    summary = compare_adhesion_suite(
        root / "runs", root / "analysis", compare_timeout_seconds=360.0
    )

    # Collect per-trial wall-clock across all 6 completed trials (both first and repeat).
    all_trial_timings: list[dict[str, object]] = []
    for rep in REPLICATES:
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
    projected_production_seconds = math.ceil(24 / max_workers) * max_pilot_trial_seconds

    per_trial_first = {
        str(r["condition"]): r for r in summary["per_trial"]  # type: ignore[union-attr]
    }
    bend_adh_elig = int(
        per_trial_first["adhesion_bend_full"]["adhered_eligible_candidates"]
    )
    axial_adh_elig = int(
        per_trial_first["adhesion_axial_only"]["adhered_eligible_candidates"]
    )
    bend_coex_elig = int(
        per_trial_first["adhesion_bend_full"]["coexistence_eligible_candidates"]
    )
    iso_vals = [
        per_trial_first[c]["champion_adult_iso"] for c in CONDITIONS
    ]
    all_iso_ok = all(v is not None and float(v) <= 1e-12 for v in iso_vals)

    gates = {
        "part_a_hard_gates": bool(part_a["hard_gates_passed"]),
        "part_a_claim_met": bool(part_a["claim_met"]),
        "all_6_trials_completed_and_parity": bool(
            summary["trials"] == 6 and summary["repeat_matches"] is True
        ),
        "all_adult_iso_le_1e_12": bool(all_iso_ok),
        "adhesion_bend_full_adhered_eligible_ge_5": bool(bend_adh_elig >= 5),
        "adhesion_axial_only_adhered_eligible_ge_5": bool(axial_adh_elig >= 5),
        "adhesion_bend_full_coexistence_eligible_ge_1": bool(bend_coex_elig >= 1),
        "trial_timeout_margin_3x": bool(
            max_pilot_trial_seconds * 3.0 <= template.trial_timeout_seconds
        ),
        "projected_production_wallclock_le_45m": bool(
            projected_production_seconds <= 45.0 * 60.0
        ),
    }
    pilot_report: dict[str, object] = {
        "passed": all(gates.values()),
        "gates": gates,
        "cpu_count": os.cpu_count(),
        "workers": int(max_workers),
        "max_pilot_trial_seconds": max_pilot_trial_seconds,
        "trial_timeout_seconds": template.trial_timeout_seconds,
        "projected_production_seconds": projected_production_seconds,
        "projected_production_minutes": projected_production_seconds / 60.0,
        "trial_timings": all_trial_timings,
        "first_replicate_adhesion_stats": {
            cond: {
                "adhered_eligible_candidates": int(
                    per_trial_first[cond]["adhered_eligible_candidates"]
                ),
                "triangulated_eligible_candidates": int(
                    per_trial_first[cond]["triangulated_eligible_candidates"]
                ),
                "coexistence_eligible_candidates": int(
                    per_trial_first[cond]["coexistence_eligible_candidates"]
                ),
                "total_degree_limit_rejections": int(
                    per_trial_first[cond]["total_degree_limit_rejections"]
                ),
                "best_overall_displacement": float(
                    per_trial_first[cond]["best_overall_displacement"]
                ),
                "champion_adult_on": per_trial_first[cond]["champion_adult_on"],
                "champion_adult_iso": per_trial_first[cond]["champion_adult_iso"],
                "champion_topology_class": per_trial_first[cond][
                    "champion_topology_class"
                ],
                "champion_eco_transfer_status": per_trial_first[cond][
                    "champion_eco_transfer_status"
                ],
            }
            for cond in CONDITIONS
        },
        "part_a_hard_gates_passed": bool(part_a["hard_gates_passed"]),
        "part_a_claim_met": bool(part_a["claim_met"]),
    }
    cppn_runner._write_json(root / "pilot_gate.json", pilot_report)
    return pilot_report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run Stage-0 Pilot (Part A + seed 0 x 3 conditions x 2 reps = 6 trials) and evaluate gates.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute Part A + full 24-trial Slice 6 production suite before comparison.",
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
        help="Number of trial worker processes (default: 1).",
    )
    args = parser.parse_args(argv)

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
            f"[Production] Part A done: hard_gates={part_a['hard_gates_passed']}, "
            f"claim_met={part_a['claim_met']}",
            flush=True,
        )
        execute_adhesion_suite(
            root / "runs",
            suite_timeout_seconds=args.suite_timeout,
            max_workers=args.workers,
        )
        out_dir = root / "analysis" if args.out_dir is None else args.out_dir
        summary = compare_adhesion_suite(
            root / "runs", out_dir, compare_timeout_seconds=args.compare_timeout
        )
    else:
        out_dir = (
            args.run_root / "analysis" if args.out_dir is None else args.out_dir
        )
        summary = compare_adhesion_suite(
            args.run_root / "runs"
            if (args.run_root / "runs" / "suite.json").exists()
            else args.run_root,
            out_dir,
            compare_timeout_seconds=args.compare_timeout,
        )
    print(
        f"Slice 6 adhesion suite completed: {summary['trials']} trials verified, "
        f"repeat_matches={summary['repeat_matches']}, "
        f"suite_elapsed={summary['suite_elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
