"""Step 3-A: 3-tissue differentiation + AngularHinge + pure linear RFT in SharedLifecycleWorld.

Separates:
- Part A (hand-built mechanism demonstration, not evolved): single seed cell develops via
  normal bud into a 4-cell, 2-hinge, 3-tissue chain muscle(-2,0)-stem(-1,0)-stem(0,0)-skeleton(+1,0)
  and swims strictly by joint bending (contraction=0, reproduce=0) under pure linear RFT
  into a rich foraging patch, compared against half-dt, axial_only, isotropic (with exact
  analytical inertial-drift verification), homogeneous_tissue, and drive_off controls.
- Part B (descriptive autonomous evolution comparison, 5 seeds): flipping half-plane
  22-input sensing ecology (9x9 grid, equal maintenance cost 0.40) comparing
  tissue_bending vs axial_only vs homogeneous_tissue.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import platform
import sys
import time
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir, write_metrics_csv_npz
from experiments.shared_lifecycle.ecology import (
    _conservation_errors,
    _git_provenance,
    _source_hashes as _ecology_source_hashes,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.environment_sensing import (
    make_half_plane_regen_maps,
    minimal_multicellular_sensing_founder_genome,
)
from experiments.shared_lifecycle.propulsion_ecology import make_foraging_patch_map
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.physics.inertial import InertialPhysicsConfig, PhysicsFailure
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)

PartACondition = Literal[
    "bending_rft",
    "bending_rft_half_dt",
    "axial_only",
    "isotropic",
    "homogeneous_tissue",
    "drive_off",
]
PART_A_CONDITIONS: tuple[PartACondition, ...] = (
    "bending_rft",
    "bending_rft_half_dt",
    "axial_only",
    "isotropic",
    "homogeneous_tissue",
    "drive_off",
)

PartBCondition = Literal[
    "tissue_bending",
    "axial_only",
    "homogeneous_tissue",
]
PART_B_CONDITIONS: tuple[PartBCondition, ...] = (
    "tissue_bending",
    "axial_only",
    "homogeneous_tissue",
)

_PROFILE_COLORS: dict[int, str] = {
    0: "#2ca02c",  # stem (green)
    1: "#d62728",  # muscle (crimson)
    2: "#1f4e79",  # skeleton (slate navy)
}
_CONSERVATION_TOL = 1e-11


def analytical_isotropic_drift(
    v0_com_x: float,
    *,
    drag: float,
    dt: float,
    substeps: int,
) -> float:
    """Exact semi-implicit Euler COM drift under pure linear isotropic drag.

    Under zero net external force (all internal springs, hinges, and repulsions sum to 0),
    each substep updates v_{k+1} = (1 - c*dt) * v_k and x_{k+1} = x_k + dt * v_{k+1}.
    Summing over N substeps yields V0 * ((1 - c*dt) / c) * (1 - (1 - c*dt)^N).
    """
    for name, val in (("v0_com_x", v0_com_x), ("drag", drag), ("dt", dt)):
        if (
            not isinstance(val, Real)
            or isinstance(val, bool)
            or not math.isfinite(val)
        ):
            raise ValueError(f"{name} must be a finite real number")
    if float(drag) <= 0.0:
        raise ValueError("drag must be positive")
    if float(dt) <= 0.0:
        raise ValueError("dt must be positive")
    decay = 1.0 - float(drag) * float(dt)
    if decay <= 0.0:
        raise ValueError("1 - drag * dt must be positive")
    if not isinstance(substeps, Integral) or isinstance(substeps, bool) or substeps < 0:
        raise ValueError("substeps must be a nonnegative integer")
    return (
        float(v0_com_x)
        * (decay / float(drag))
        * (1.0 - decay ** int(substeps))
    )


def minimal_multicellular_bending_founder_genome() -> CPPNGenome:
    """22->15 extension of minimal_multicellular_sensing_founder_genome (10 connections).

    Preserves the exact 10-connection developmental & sensing baseline while adding
    4 initially unconnected tissue/bending outputs:
    - outputs 33..35 (child_profile_logits 0..2): identity, bias=0.0 (initial argmax = stem 0)
    - output 36 (bend): tanh, bias=0.0
    """
    base = minimal_multicellular_sensing_founder_genome()
    extra_nodes = (
        NodeGene(33, "identity", 0.0),
        NodeGene(34, "identity", 0.0),
        NodeGene(35, "identity", 0.0),
        NodeGene(36, "tanh", 0.0),
    )
    return CPPNGenome(
        input_size=22,
        output_size=15,
        nodes=base.nodes + extra_nodes,
        connections=base.connections,
        output_ids=tuple(range(22, 37)),
    )


def bending_swimmer_forager_genome() -> CPPNGenome:
    """Hand-built 22->15 pure CPPN bending swimmer (mechanism verification, not evolved).

    From a single stem seed cell at (0, 0), develops in 2 intervals via normal bud into
    the exact 4-cell, 2-hinge, 3-tissue chain:
      muscle(-2, 0) - stem(-1, 0) - stem(0, 0) - skeleton(+1, 0)
    with contraction=0.0 and reproduce_gate=0.0. Both internal stem pivots execute a
    phase-shifted traveling bending wave driven by a 2D state oscillator so propulsion
    comes exclusively from AngularHinge bending against pure linear RFT drag.
    """
    omega = 0.25
    gain = 1.6
    bend_gain = 5.0
    phi = math.radians(240.0)
    w1_s0 = math.cos(phi)
    w1_s1 = math.sin(phi)
    c = gain * math.cos(omega)
    s = gain * math.sin(omega)
    gate_m = 6.0

    nodes = (
        NodeGene(22, "tanh", 0.05),      # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 0.0),   # bud_gate = h_at_0 + h_at_m1 - mask[1]
        NodeGene(27, "identity", 0.0),   # bud_dx = +h_zero_m0 (-x then +x at 0; -x at -1)
        NodeGene(28, "identity", 0.0),   # bud_dy
        NodeGene(29, "identity", 0.0),   # contraction = 0 (pure bending isolation)
        NodeGene(30, "identity", 0.0),   # reproduce_gate = 0
        NodeGene(31, "identity", 1.0),   # reproduce_dx
        NodeGene(32, "identity", 0.0),   # reproduce_dy
        NodeGene(33, "identity", 0.5),   # profile_logit[0] stem
        NodeGene(34, "identity", 0.0),   # profile_logit[1] muscle (+2*h_at_m1)
        NodeGene(35, "identity", 0.0),   # profile_logit[2] skeleton (+2*h_zero_m0)
        NodeGene(36, "tanh", 0.0),       # bend
        NodeGene(37, "gaussian", 0.0),   # h_at_0 = exp(-(3*dev_x)^2)
        NodeGene(38, "gaussian", 3.0),   # h_at_m1 = exp(-(3*dev_x + 3)^2)
        NodeGene(39, "tanh", -7.5),      # h_zero_m0 = tanh(5*h_at_0 + 5*mask[0] - 7.5)
        NodeGene(40, "tanh", -gate_m),   # pivot 0 positive gate
        NodeGene(41, "tanh", gate_m),    # pivot 0 negative gate
        NodeGene(42, "tanh", -gate_m),   # pivot -1 positive gate
        NodeGene(43, "tanh", gate_m),    # pivot -1 negative gate
    )
    connections = (
        # 2D state oscillator on (state[0], state[1])
        ConnectionGene(2, 22, c),
        ConnectionGene(3, 22, -s),
        ConnectionGene(2, 23, s),
        ConnectionGene(3, 23, c),
        # Position detectors
        ConnectionGene(0, 37, 3.0),
        ConnectionGene(0, 38, 3.0),
        ConnectionGene(37, 39, 5.0),
        ConnectionGene(14, 39, 5.0),
        # Exact 4-cell 3-tissue chain budding (stops at 4 cells even in homogeneous_tissue)
        ConnectionGene(37, 26, 1.0),
        ConnectionGene(38, 26, 1.0),
        ConnectionGene(15, 26, -1.0),
        ConnectionGene(39, 27, 1.0),
        ConnectionGene(38, 34, 2.0),
        ConnectionGene(39, 35, 2.0),
        # Traveling bending wave on pivot dev_x=0 and pivot dev_x=-1
        ConnectionGene(2, 40, bend_gain),
        ConnectionGene(37, 40, gate_m),
        ConnectionGene(2, 41, bend_gain),
        ConnectionGene(37, 41, -gate_m),
        ConnectionGene(2, 42, bend_gain * w1_s0),
        ConnectionGene(3, 42, bend_gain * w1_s1),
        ConnectionGene(38, 42, gate_m),
        ConnectionGene(2, 43, bend_gain * w1_s0),
        ConnectionGene(3, 43, bend_gain * w1_s1),
        ConnectionGene(38, 43, -gate_m),
        ConnectionGene(40, 36, 2.0),
        ConnectionGene(41, 36, 2.0),
        ConnectionGene(42, 36, 2.0),
        ConnectionGene(43, 36, 2.0),
    )
    return CPPNGenome(22, 15, nodes, connections, tuple(range(22, 37)))


@dataclass(frozen=True)
class BendingEcologyConfig:
    """Fixed budgets and pure linear RFT parameters for Step 3-A."""

    # Common pure linear RFT physics
    dt: float = 0.01
    drag: float = 0.20
    bond_normal_drag: float = 6.0
    quadratic_drag: float = 0.0
    spring_stiffness: float = 10.0
    repulsion_stiffness: float = 100.0
    max_strain: float = 0.20
    max_overlap: float = 0.35
    max_bond_ratio: float = 2.2
    max_speed: float = 15.0
    max_cells: int = 64

    # Part A: hand-built foraging swim mechanism parameters
    mechanism_steps: int = 300
    check_interval: int = 200
    foraging_width: int = 9
    foraging_height: int = 9
    foraging_cell_size: float = 0.9
    foraging_rich_from_col: int = 7
    foraging_rich_regen: float = 0.6
    foraging_capacity: float = 2.0
    foraging_max_intake: float = 1.5
    foraging_initial_energy: float = 28.0
    foraging_energy_max: float = 28.0
    foraging_maintenance_cost: float = 0.025
    foraging_contraction_cost_rate: float = 0.01
    foraging_bend_cost_rate: float = 0.01
    foraging_bud_cost: float = 1.0
    foraging_bond_energy_transfer_rate: float = 0.2

    # Part B: 3-condition descriptive autonomous evolution parameters
    evolution_steps: int = 300
    timeout_seconds: float = 180.0
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    evo_width: int = 9
    evo_height: int = 9
    evo_cell_size: float = 1.0
    switch_interval: int = 40
    evo_rich_regen: float = 0.9
    evo_poor_regen: float = 0.0
    evo_capacity: float = 2.0
    evo_max_intake: float = 1.5
    evo_initial_fill: float = 1.0
    evo_diffusion_rate: float = 0.10
    evo_corpse_return_fraction: float = 0.8
    evo_max_age: int = 40
    evo_initial_energy: float = 6.0
    evo_energy_max: float = 6.0
    evo_bud_cost: float = 1.0
    evo_reproduce_cost: float = 2.0
    evo_reproduce_min_energy: float = 4.0
    evo_maintenance_cost: float = 0.40
    evo_contraction_cost_rate: float = 0.10
    evo_bend_cost_rate: float = 0.10
    evo_bond_energy_transfer_rate: float = 0.2
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.2)
    )
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(
            weight_probability=0.2,
            bias_probability=0.2,
            activation_probability=0.05,
            weight_std=0.1,
            bias_std=0.1,
        )
    )
    structural_mutation_config: StructuralMutationConfig = field(
        default_factory=lambda: StructuralMutationConfig(
            split_prob=0.10,
            add_prob=0.10,
            max_hidden=6,
            max_connections=36,
            add_weight_range=1.0,
        )
    )

    def __post_init__(self) -> None:
        for name in ("mechanism_steps", "evolution_steps", "check_interval"):
            val = getattr(self, name)
            if (
                not isinstance(val, Integral)
                or isinstance(val, bool)
                or not 1 <= val <= 1000
            ):
                raise ValueError(f"{name} must be an integer in [1, 1000]")
        if self.check_interval > self.mechanism_steps:
            raise ValueError("check_interval must be <= mechanism_steps")
        if self.check_interval < 3:
            raise ValueError("check_interval must be >= 3 (after 2-interval development)")
        if (
            not isinstance(self.timeout_seconds, Real)
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if (
            not isinstance(self.seeds, tuple)
            or not self.seeds
            or any(
                not isinstance(s, Integral) or isinstance(s, bool) or s < 0
                for s in self.seeds
            )
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError(
                "seeds must be a non-empty tuple of unique nonnegative ints"
            )

    @property
    def foraging_rich_boundary_x(self) -> float:
        origin_x = -0.5 * self.foraging_width * self.foraging_cell_size
        return origin_x + self.foraging_rich_from_col * self.foraging_cell_size

    def make_rft_physics_config(
        self, *, dt: float | None = None, max_cells: int | None = None
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=self.dt if dt is None else float(dt),
            drag=self.drag,
            bond_normal_drag=self.bond_normal_drag,
            quadratic_drag=self.quadratic_drag,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            max_speed=self.max_speed,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
        )

    def make_isotropic_physics_config(
        self, *, dt: float | None = None, max_cells: int | None = None
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=self.dt if dt is None else float(dt),
            drag=self.drag,
            bond_normal_drag=0.0,
            quadratic_drag=0.0,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            max_speed=self.max_speed,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
        )

    def make_foraging_resource_config(self) -> ResourceGridConfig:
        pmap = make_foraging_patch_map(
            self.foraging_width,
            self.foraging_height,
            rich_from_col=self.foraging_rich_from_col,
            rich=self.foraging_rich_regen,
            poor=0.0,
        )
        return ResourceGridConfig(
            width=self.foraging_width,
            height=self.foraging_height,
            cell_size=self.foraging_cell_size,
            capacity=self.foraging_capacity,
            regen_per_interval=self.foraging_rich_regen,
            max_intake_per_cell=self.foraging_max_intake,
            initial_fill=0.0,
            regen_map=pmap,
            diffusion_rate=0.0,
        )

    def make_foraging_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.foraging_maintenance_cost,
            contraction_cost_rate=self.foraging_contraction_cost_rate,
            bend_cost_rate=self.foraging_bend_cost_rate,
            bud_cost=self.foraging_bud_cost,
            reproduce_cost=self.evo_reproduce_cost,
            reproduce_min_energy=self.evo_reproduce_min_energy,
        )

    def make_evolution_resource_config(self) -> ResourceGridConfig:
        p0, p1 = make_half_plane_regen_maps(
            self.evo_width,
            self.evo_height,
            rich=self.evo_rich_regen,
            poor=self.evo_poor_regen,
        )
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=0.5 * (self.evo_rich_regen + self.evo_poor_regen),
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=self.evo_initial_fill,
            regen_maps=(p0, p1),
            regen_switch_interval=self.switch_interval,
            diffusion_rate=self.evo_diffusion_rate,
        )

    def make_evolution_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.evo_maintenance_cost,
            contraction_cost_rate=self.evo_contraction_cost_rate,
            bend_cost_rate=self.evo_bend_cost_rate,
            bud_cost=self.evo_bud_cost,
            reproduce_cost=self.evo_reproduce_cost,
            reproduce_min_energy=self.evo_reproduce_min_energy,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = _ecology_source_hashes(root)
    extra_paths = (
        Path("experiments") / "shared_lifecycle" / "environment_sensing.py",
        Path("experiments") / "shared_lifecycle" / "propulsion_ecology.py",
        Path("experiments") / "shared_lifecycle" / "bending_ecology.py",
    )
    for rel in extra_paths:
        hashes[str(rel)] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    return hashes


def _part_a_condition_params(
    config: BendingEcologyConfig, condition: PartACondition
) -> tuple[InertialPhysicsConfig, bool, bool, bool]:
    """Return (physics_config, homogeneous_tissue, axial_only, drive_off) for Part A."""
    if condition == "bending_rft":
        return config.make_rft_physics_config(dt=0.01), False, False, False
    if condition == "bending_rft_half_dt":
        return config.make_rft_physics_config(dt=0.005), False, False, False
    if condition == "axial_only":
        return config.make_rft_physics_config(dt=0.01), False, True, False
    if condition == "isotropic":
        return config.make_isotropic_physics_config(dt=0.01), False, False, False
    if condition == "homogeneous_tissue":
        return config.make_rft_physics_config(dt=0.01), True, False, False
    if condition == "drive_off":
        return config.make_rft_physics_config(dt=0.01), False, False, True
    raise ValueError(f"unsupported Part A condition: {condition!r}")


def _execute_part_a_world(
    config: BendingEcologyConfig,
    condition: PartACondition,
    *,
    genome: CPPNGenome,
    seed: int = 0,
) -> tuple[SharedLifecycleWorld, dict[str, list[float]], dict, str, str | None, float]:
    phys_cfg, homogeneous_tissue, axial_only, drive_off = _part_a_condition_params(
        config, condition
    )
    res_cfg = config.make_foraging_resource_config()
    cost_cfg = config.make_foraging_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=None,
        corpse_return_fraction=0.0,
    )
    world = SharedLifecycleWorld(
        genome.copy(),
        seed=seed,
        physics_dt=phys_cfg.dt,
        physics_config=phys_cfg,
        resource_config=res_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        initial_energy=config.foraging_initial_energy,
        energy_max=config.foraging_energy_max,
        max_cells=config.max_cells,
        bond_energy_transfer_rate=config.foraging_bond_energy_transfer_rate,
        environment_sensing=True,
        tissue_bending=True,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        drive_off=drive_off,
    )
    series: dict[str, list[float]] = {
        "control_interval": [],
        "cells": [],
        "mean_cell_x": [],
        "mean_cell_y": [],
        "max_cell_x": [],
        "cumulative_intake": [],
        "total_cell_energy": [],
        "hinge_count": [],
        "mean_abs_applied_bend": [],
        "bend_cost_paid": [],
        "profile0_cells": [],
        "profile1_cells": [],
        "profile2_cells": [],
    }
    probes: dict[str, object] = {
        "post_bud_interval": None,
        "com_x_post_bud": None,
        "v0_com_x_post_bud": None,
        "cells_at_check": 0,
        "profile_counts_at_check": {},
        "hinge_count_at_check": 0,
        "com_x_at_check": None,
        "delta_com_x_at_check": None,
        "check_substeps_after_bud": 0,
    }
    substeps_per_interval = 10 if phys_cfg.dt == 0.01 else 20
    start_mono = time.monotonic()
    status = "completed"
    failure_reason: str | None = None
    try:
        for _ in range(config.mechanism_steps):
            if time.monotonic() - start_mono > config.timeout_seconds:
                world.record_failure(
                    "timeout",
                    f"exceeded timeout_seconds={config.timeout_seconds}",
                )
                status = "failed"
                failure_reason = "timeout"
                break
            world.step()
            bal = world.balance_history[-1]
            series["control_interval"].append(float(world.time))
            series["cells"].append(float(len(world.cells)))
            if world.cells:
                xs = [float(c.position[0]) for c in world.cells]
                ys = [float(c.position[1]) for c in world.cells]
                mean_x = float(sum(xs) / len(xs))
                mean_y = float(sum(ys) / len(ys))
                max_x = float(max(xs))
            else:
                mean_x = 0.0
                mean_y = 0.0
                max_x = 0.0
            series["mean_cell_x"].append(mean_x)
            series["mean_cell_y"].append(mean_y)
            series["max_cell_x"].append(max_x)
            series["cumulative_intake"].append(float(world.cumulative_balance["intake"]))
            series["total_cell_energy"].append(float(bal["cell_energy_after"]))
            series["hinge_count"].append(float(world.last_physics_hinge_count))
            series["mean_abs_applied_bend"].append(
                float(world.last_physics_mean_abs_bend)
            )
            series["bend_cost_paid"].append(float(bal.get("bend_cost_paid", 0.0)))
            series["profile0_cells"].append(
                float(sum(1 for c in world.cells if c.profile == 0))
            )
            series["profile1_cells"].append(
                float(sum(1 for c in world.cells if c.profile == 1))
            )
            series["profile2_cells"].append(
                float(sum(1 for c in world.cells if c.profile == 2))
            )

            # Record post-bud reference right after the 2-interval developmental build completes.
            if world.time == 2 and world.cells:
                probes["post_bud_interval"] = int(world.time)
                probes["com_x_post_bud"] = mean_x
                probes["v0_com_x_post_bud"] = float(
                    sum(float(c.velocity[0]) for c in world.cells) / len(world.cells)
                )

            if world.time == config.check_interval:
                probes["cells_at_check"] = int(len(world.cells))
                profs: dict[int, int] = {}
                for c in world.cells:
                    profs[int(c.profile)] = profs.get(int(c.profile), 0) + 1
                probes["profile_counts_at_check"] = profs
                probes["hinge_count_at_check"] = int(world.last_physics_hinge_count)
                probes["com_x_at_check"] = mean_x if world.cells else None
                if probes["com_x_post_bud"] is not None and world.cells:
                    probes["delta_com_x_at_check"] = float(
                        mean_x - float(probes["com_x_post_bud"])
                    )
                    probes["check_substeps_after_bud"] = int(
                        (config.check_interval - int(probes["post_bud_interval"]))
                        * substeps_per_interval
                    )
    except (PhysicsFailure, TimeoutError, ValueError, FloatingPointError, TypeError) as exc:
        status = "failed"
        failure_reason = (
            world.failure["reason"] if world.failure is not None else type(exc).__name__
        )
    elapsed = time.monotonic() - start_mono
    return world, series, probes, status, failure_reason, elapsed


def run_part_a_single_condition(
    config: BendingEcologyConfig,
    condition: PartACondition,
    *,
    out_dir: Path | None = None,
    verify_replay: bool = False,
    seed: int = 0,
) -> dict:
    """Execute one Part A hand-built bending swimmer condition and optionally persist artifacts."""
    genome = bending_swimmer_forager_genome()
    phys_cfg, homogeneous_tissue, axial_only, drive_off = _part_a_condition_params(
        config, condition
    )
    world, series, probes, status, failure_reason, elapsed = _execute_part_a_world(
        config, condition, genome=genome, seed=seed
    )
    max_res_err, max_cell_err = _conservation_errors(world)

    replay_exact_match: bool | None = None
    if verify_replay and failure_reason != "timeout":
        r_world, _, r_probes, r_status, r_reason, _ = _execute_part_a_world(
            config, condition, genome=genome, seed=seed
        )
        if r_reason == "timeout":
            replay_exact_match = None
        else:
            replay_exact_match = (
                r_status == status
                and r_reason == failure_reason
                and r_probes == probes
                and r_world.events == world.events
                and r_world.balance_history == world.balance_history
                and r_world.agent_lineage == world.agent_lineage
                and r_world.snapshot() == world.snapshot()
            )
            if not replay_exact_match:
                raise RuntimeError(
                    f"independent replay mismatch for Part A condition={condition}"
                )

    out_path: Path | None = None
    if out_dir is not None:
        out_path = Path(out_dir)
        if out_path.exists() and any(out_path.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty run output directory: {out_path}"
            )
        ensure_dir(out_path)
        arrays = {col: np.asarray(vals, dtype=float) for col, vals in series.items()}
        write_metrics_csv_npz(out_path, arrays, header=tuple(series.keys()))
        _write_json(out_path / "events.json", world.events)
        _write_json(out_path / "lineage.json", world.agent_lineage)
        _write_json(out_path / "final_snapshot.json", world.snapshot())
        if world.failure is not None:
            _write_json(out_path / "failure.json", world.failure)
        root = Path(__file__).resolve().parents[2]
        metadata = {
            "part": "part_a_mechanism",
            "condition": condition,
            "seed": int(seed),
            "founder_kind": "bending_swimmer_forager_handbuilt_22_15",
            "founder_genome": genome.to_dict(),
            "resource_config": asdict(config.make_foraging_resource_config()),
            "cost_config": asdict(config.make_foraging_cost_config()),
            "physics_config": asdict(phys_cfg),
            "tissue_bending": True,
            "homogeneous_tissue": homogeneous_tissue,
            "axial_only": axial_only,
            "drive_off": drive_off,
            "profile_one_reproduce_enabled": False,
            "mechanism_steps": int(config.mechanism_steps),
            "check_interval": int(config.check_interval),
            "timeout_seconds": float(config.timeout_seconds),
            "git": _git_provenance(root),
            "source_hashes": _source_hashes(root),
            "command": sys.argv,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "purpose": (
                "Step 3-A Part A hand-built 3-tissue bending swimmer mechanism verification "
                "(not evolved); isolates AngularHinge + pure linear RFT propulsion and foraging"
            ),
        }
        _write_json(out_path / "metadata.json", metadata)

    ext_interval: int | None = None
    if world.extinct:
        for t_val, c_val in zip(series["control_interval"], series["cells"]):
            if c_val == 0.0:
                ext_interval = int(t_val)
                break

    cum = world.cumulative_balance
    return {
        "condition": condition,
        "seed": int(seed),
        "status": status,
        "failure_reason": failure_reason,
        "completed_intervals": int(world.time),
        "extinct": bool(world.extinct),
        "extinction_interval": ext_interval,
        "final_cells": int(len(world.cells)),
        "final_com_x": (
            float(sum(float(c.position[0]) for c in world.cells) / len(world.cells))
            if world.cells
            else 0.0
        ),
        "max_cell_x_observed": float(max(series["max_cell_x"], default=0.0)),
        "cumulative_intake": float(cum["intake"]),
        "total_bend_cost_paid": float(cum.get("bend_cost_paid", 0.0)),
        "post_bud_interval": probes["post_bud_interval"],
        "com_x_post_bud": probes["com_x_post_bud"],
        "v0_com_x_post_bud": probes["v0_com_x_post_bud"],
        "check_interval": int(config.check_interval),
        "cells_at_check": int(probes["cells_at_check"]),
        "profile_counts_at_check": probes["profile_counts_at_check"],
        "hinge_count_at_check": int(probes["hinge_count_at_check"]),
        "com_x_at_check": probes["com_x_at_check"],
        "delta_com_x_at_check": probes["delta_com_x_at_check"],
        "check_substeps_after_bud": int(probes["check_substeps_after_bud"]),
        "max_resource_conservation_error": float(max_res_err),
        "max_cell_energy_conservation_error": float(max_cell_err),
        "conservation_strict_ok": bool(
            math.isfinite(max_res_err)
            and math.isfinite(max_cell_err)
            and max_res_err <= _CONSERVATION_TOL
            and max_cell_err <= _CONSERVATION_TOL
        ),
        "replay_exact_match": replay_exact_match,
        "elapsed_seconds": float(elapsed),
        "out_dir": None if out_path is None else str(out_path),
    }


def _evaluate_part_a_gates(
    config: BendingEcologyConfig, records: list[dict]
) -> dict:
    by_cond = {r["condition"]: r for r in records}
    all_completed = all(r["status"] == "completed" for r in records)
    all_conservation_ok = all(r["conservation_strict_ok"] for r in records)
    all_replay_ok = all(r["replay_exact_match"] is True for r in records)
    all_four_at_check = all(r["cells_at_check"] == 4 for r in records)

    rft = by_cond.get("bending_rft")
    half = by_cond.get("bending_rft_half_dt")
    axial = by_cond.get("axial_only")
    iso = by_cond.get("isotropic")
    off = by_cond.get("drive_off")

    iso_expected = None
    iso_err = None
    iso_ok = False
    if iso is not None and iso["v0_com_x_post_bud"] is not None and iso["delta_com_x_at_check"] is not None:
        iso_expected = analytical_isotropic_drift(
            float(iso["v0_com_x_post_bud"]),
            drag=config.drag,
            dt=config.dt,
            substeps=int(iso["check_substeps_after_bud"]),
        )
        iso_err = abs(float(iso["delta_com_x_at_check"]) - iso_expected)
        iso_ok = iso_err <= 1e-9

    rft_dx = None if rft is None else rft["delta_com_x_at_check"]
    half_dx = None if half is None else half["delta_com_x_at_check"]
    half_rel_diff = None
    half_ok = False
    if rft_dx is not None and half_dx is not None and abs(float(rft_dx)) > 0.0:
        half_rel_diff = abs(float(rft_dx) - float(half_dx)) / abs(float(rft_dx))
        half_ok = half_rel_diff <= 0.05

    controls_margin_ok = False
    if (
        rft_dx is not None
        and axial is not None
        and axial["delta_com_x_at_check"] is not None
        and iso is not None
        and iso["delta_com_x_at_check"] is not None
        and off is not None
        and off["delta_com_x_at_check"] is not None
    ):
        controls_margin_ok = (
            float(rft_dx) >= 1.0
            and float(rft_dx) - float(axial["delta_com_x_at_check"]) >= 0.8
            and float(rft_dx) - float(iso["delta_com_x_at_check"]) >= 0.8
            and float(rft_dx) - float(off["delta_com_x_at_check"]) >= 0.8
        )

    foraging_ok = bool(
        rft is not None
        and not rft["extinct"]
        and rft["cumulative_intake"] > 0.0
        and axial is not None
        and axial["extinct"]
        and axial["cumulative_intake"] == 0.0
        and iso is not None
        and iso["extinct"]
        and iso["cumulative_intake"] == 0.0
        and off is not None
        and off["extinct"]
        and off["cumulative_intake"] == 0.0
    )

    return {
        "all_completed": all_completed,
        "all_conservation_strict_ok": all_conservation_ok,
        "all_replay_exact_match": all_replay_ok,
        "all_four_cells_at_check": all_four_at_check,
        "rft_delta_com_x_at_check": rft_dx,
        "half_dt_delta_com_x_at_check": half_dx,
        "half_dt_relative_diff": half_rel_diff,
        "half_dt_within_5pct": half_ok,
        "isotropic_analytical_expected_drift": iso_expected,
        "isotropic_analytical_abs_error": iso_err,
        "isotropic_analytical_ok": iso_ok,
        "controls_margin_ok": controls_margin_ok,
        "foraging_survival_separation_ok": foraging_ok,
        "all_gates_passed": bool(
            all_completed
            and all_conservation_ok
            and all_replay_ok
            and all_four_at_check
            and half_ok
            and iso_ok
            and controls_margin_ok
            and foraging_ok
        ),
    }


def _plot_part_a(
    out_dir: Path,
    records: list[dict],
    *,
    rich_boundary_x: float,
    check_interval: int,
) -> Path:
    styles = {
        "bending_rft": ("bending_rft (3-tissue, dt=0.01)", "#2ca02c", "-", 2.2),
        "bending_rft_half_dt": ("bending_rft_half_dt (dt=0.005)", "#17becf", "--", 1.8),
        "homogeneous_tissue": ("homogeneous_tissue (RFT)", "#9467bd", "-.", 1.9),
        "axial_only": ("axial_only (0 hinges)", "#d62728", "-", 1.8),
        "isotropic": ("isotropic (RFT=0)", "#ff7f0e", ":", 2.0),
        "drive_off": ("drive_off", "#7f7f7f", "--", 1.6),
    }
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 11.5), sharex=True)
    for rec in records:
        cond = rec["condition"]
        if cond not in styles or not rec.get("out_dir"):
            continue
        npz_path = Path(rec["out_dir"]) / "metrics.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        t = data["control_interval"]
        if len(t) == 0:
            continue
        label, color, ls, lw = styles[cond]
        cells = data["cells"]
        mean_x = np.where(cells > 0.0, data["mean_cell_x"], np.nan)
        axes[0].plot(t, mean_x, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(t, data["cumulative_intake"], color=color, linestyle=ls, linewidth=lw)
        axes[2].plot(t, cells, color=color, linestyle=ls, linewidth=lw)
        axes[3].plot(t, data["mean_abs_applied_bend"], color=color, linestyle=ls, linewidth=lw)

    axes[0].axhline(
        rich_boundary_x,
        color="darkgreen",
        linestyle=":",
        linewidth=1.1,
        label=f"rich patch boundary x={rich_boundary_x:.2f}",
    )
    for ax in axes:
        ax.axvline(check_interval, color="black", linestyle=":", linewidth=0.9, alpha=0.55)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("COM x (alive)")
    axes[0].set_title(
        f"Part A: Hand-Built 3-Tissue Bending Swimmer Mechanism (check T={check_interval}, not evolved)"
    )
    axes[0].legend(loc="best", fontsize=8.0, ncol=2)
    axes[1].set_ylabel("Cumulative Intake")
    axes[2].set_ylabel("Active Cells")
    axes[3].set_ylabel("Mean |applied bend| (rad)")
    axes[3].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "part_a_mechanism.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_part_a_swim_gif(
    out_path: str | Path,
    *,
    config: BendingEcologyConfig | None = None,
    frame_stride: int = 2,
    fps: int = 12,
) -> Path:
    """Render synchronized 3-panel GIF of Part A (bending_rft vs isotropic vs axial_only)."""
    if (
        not isinstance(frame_stride, Integral)
        or isinstance(frame_stride, bool)
        or frame_stride < 1
    ):
        raise ValueError("frame_stride must be a positive integer")
    if not isinstance(fps, Integral) or isinstance(fps, bool) or fps < 1:
        raise ValueError("fps must be a positive integer")

    cfg = BendingEcologyConfig() if config is None else config
    genome = bending_swimmer_forager_genome()
    panels: tuple[tuple[PartACondition, str], ...] = (
        ("bending_rft", "bending_rft (3-tissue, 2 hinges)"),
        ("isotropic", "isotropic (RFT=0, 2 hinges)"),
        ("axial_only", "axial_only (0 hinges)"),
    )
    res_cfg = cfg.make_foraging_resource_config()
    cost_cfg = cfg.make_foraging_cost_config()
    death_cfg = DeathConfig(kill_at_zero_energy=True, max_age=None, corpse_return_fraction=0.0)

    worlds: list[SharedLifecycleWorld] = []
    for cond, _ in panels:
        phys_cfg, homo, axial, doff = _part_a_condition_params(cfg, cond)
        worlds.append(
            SharedLifecycleWorld(
                genome.copy(),
                seed=0,
                physics_dt=phys_cfg.dt,
                physics_config=phys_cfg,
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                initial_energy=cfg.foraging_initial_energy,
                energy_max=cfg.foraging_energy_max,
                max_cells=cfg.max_cells,
                bond_energy_transfer_rate=cfg.foraging_bond_energy_transfer_rate,
                environment_sensing=True,
                tissue_bending=True,
                homogeneous_tissue=homo,
                axial_only=axial,
                drive_off=doff,
            )
        )

    def _capture(w: SharedLifecycleWorld) -> dict:
        pos_by_id = {c.id: (float(c.position[0]), float(c.position[1])) for c in w.cells}
        bonds = [
            (pos_by_id[b.first], pos_by_id[b.second])
            for b in w.physics_solver.bonds
            if b.first in pos_by_id and b.second in pos_by_id
        ]
        return {
            "time": int(w.time),
            "amounts": w.resource_grid.amounts.copy(),
            "xs": [float(c.position[0]) for c in w.cells],
            "ys": [float(c.position[1]) for c in w.cells],
            "profiles": [int(c.profile) for c in w.cells],
            "bonds": bonds,
            "intake": float(w.cumulative_balance["intake"]),
            "hinges": int(len(w.physics_solver.hinges)),
        }

    frames_by_panel: list[list[dict]] = [[_capture(w)] for w in worlds]
    for step_idx in range(1, cfg.mechanism_steps + 1):
        for w in worlds:
            w.step()
        if step_idx % frame_stride == 0 or step_idx == cfg.mechanism_steps:
            for p_idx, w in enumerate(worlds):
                frames_by_panel[p_idx].append(_capture(w))

    ox = -0.5 * cfg.foraging_width * cfg.foraging_cell_size
    oy = -0.5 * cfg.foraging_height * cfg.foraging_cell_size
    x_max = ox + cfg.foraging_width * cfg.foraging_cell_size
    y_max = oy + cfg.foraging_height * cfg.foraging_cell_size
    rich_x = cfg.foraging_rich_boundary_x

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    imgs = []
    bond_lcs = []
    scatters = []
    status_texts = []
    for ax, (_, title), panel_frames in zip(axes, panels, frames_by_panel):
        f0 = panel_frames[0]
        im = ax.imshow(
            f0["amounts"],
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlGn",
            vmin=0.0,
            vmax=cfg.foraging_capacity,
            aspect="equal",
        )
        ax.axvline(rich_x, color="darkgreen", linestyle="--", linewidth=1.1, alpha=0.8)
        lc = LineCollection(f0["bonds"], colors="black", linewidths=1.8, zorder=2)
        ax.add_collection(lc)
        colors = [_PROFILE_COLORS.get(p, "#333333") for p in f0["profiles"]]
        sc = ax.scatter(
            f0["xs"],
            f0["ys"],
            c=colors,
            s=80,
            edgecolors="black",
            linewidths=0.9,
            zorder=3,
        )
        txt = ax.text(
            0.03,
            0.96,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            bbox={"facecolor": "white", "alpha": 0.78, "pad": 2.0},
        )
        ax.set_xlim(ox, x_max)
        ax.set_ylim(oy, y_max)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        imgs.append(im)
        bond_lcs.append(lc)
        scatters.append(sc)
        status_texts.append(txt)

    suptitle = fig.suptitle(
        "Step 3-A Part A (Hand-Built 3-Tissue Bending Swimmer, green=stem red=muscle navy=skeleton) t=0",
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    n_frames = len(frames_by_panel[0])

    def _update(idx: int):
        t_cur = frames_by_panel[0][idx]["time"]
        suptitle.set_text(
            f"Step 3-A Part A (Hand-Built 3-Tissue Bending Swimmer, green=stem red=muscle navy=skeleton) t={t_cur}"
        )
        artists = [suptitle]
        for p_idx in range(len(panels)):
            fr = frames_by_panel[p_idx][idx]
            imgs[p_idx].set_data(fr["amounts"])
            bond_lcs[p_idx].set_segments(fr["bonds"])
            if fr["xs"]:
                offsets = np.column_stack([fr["xs"], fr["ys"]])
                scatters[p_idx].set_offsets(offsets)
                scatters[p_idx].set_facecolors(
                    [_PROFILE_COLORS.get(p, "#333333") for p in fr["profiles"]]
                )
            else:
                scatters[p_idx].set_offsets(np.empty((0, 2)))
            status_texts[p_idx].set_text(
                f"cells={len(fr['xs'])} hinges={fr['hinges']}\nintake={fr['intake']:.1f}"
            )
            artists.extend(
                [imgs[p_idx], bond_lcs[p_idx], scatters[p_idx], status_texts[p_idx]]
            )
        return artists

    ani = animation.FuncAnimation(
        fig, _update, frames=n_frames, interval=int(round(1000.0 / fps)), blit=False
    )
    dest = Path(out_path)
    ensure_dir(dest.parent)
    ani.save(str(dest), writer="pillow", fps=fps)
    plt.close(fig)
    return dest


def _aggregate_part_b(records: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)

    aggregates: dict[str, dict] = {}
    for cond, runs in grouped.items():
        n = len(runs)
        completed = [r for r in runs if r["status"] == "completed"]
        n_comp = len(completed)
        failed_runs = n - n_comp
        strict_conservation_ok = all(
            math.isfinite(r["max_resource_conservation_error"])
            and math.isfinite(r["max_cell_energy_conservation_error"])
            and r["max_resource_conservation_error"] <= _CONSERVATION_TOL
            and r["max_cell_energy_conservation_error"] <= _CONSERVATION_TOL
            for r in runs
        )
        all_replay_ok = all(r["replay_exact_match"] is True for r in runs)
        all_non_stem_births_zero = all(
            r.get("non_stem_agent_births", 0) == 0 for r in runs
        )
        condition_complete = bool(
            n > 0
            and failed_runs == 0
            and strict_conservation_ok
            and all_replay_ok
            and all_non_stem_births_zero
        )
        survived = [r for r in completed if not r["extinct"]]
        n_surv = len(survived)
        total_hinge_intervals = sum(int(r.get("hinge_intervals", 0)) for r in completed)
        seeds_with_hinges = sum(
            1 for r in completed if int(r.get("hinge_intervals", 0)) > 0
        )
        total_multicellular3_intervals = sum(
            int(r.get("multicellular3_intervals", 0)) for r in completed
        )
        total_non_stem_cell_intervals = sum(
            int(r.get("non_stem_cell_intervals", 0)) for r in completed
        )

        if not condition_complete:
            validity_note = (
                f"incomplete condition ({failed_runs}/{n} failed, "
                f"conservation_ok={strict_conservation_ok}, replay_ok={all_replay_ok})"
            )
        elif cond != "axial_only" and total_hinge_intervals == 0:
            validity_note = (
                "untested / comparison invalid (hinge_intervals == 0 across all seeds; "
                "bending mechanism was never exercised)"
            )
        else:
            validity_note = "complete"

        aggregates[cond] = {
            "complete": condition_complete,
            "validity_note": validity_note,
            "total_runs": n,
            "completed_runs": n_comp,
            "failed_runs": failed_runs,
            "strict_conservation_ok": strict_conservation_ok,
            "all_replay_exact_match": all_replay_ok,
            "all_non_stem_births_zero": all_non_stem_births_zero,
            "survived_runs": n_surv,
            "extinct_runs": n_comp - n_surv,
            "extinction_intervals": [
                r["extinction_interval"] for r in completed if r["extinct"]
            ],
            "mean_final_agents": (
                float(sum(r["final_active_agents"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_cells": (
                float(sum(r["final_cells"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_max_cells_observed": (
                float(sum(r["max_cells_observed"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_cumulative_intake": (
                float(sum(r["cumulative_intake"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_agent_births": (
                float(sum(r["agent_births"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_buds": (
                float(sum(r["buds"] for r in completed) / n_comp) if n_comp else 0.0
            ),
            "mean_max_generation": (
                float(sum(r["max_generation"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "max_generation_any_seed": max(
                (int(r["max_generation"]) for r in completed), default=0
            ),
            "mean_max_hinges": (
                float(sum(r.get("max_hinges", 0) for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "max_hinges_any_seed": max(
                (int(r.get("max_hinges", 0)) for r in completed), default=0
            ),
            "total_hinge_intervals": int(total_hinge_intervals),
            "mean_hinge_intervals": (
                float(total_hinge_intervals / n_comp) if n_comp else 0.0
            ),
            "seeds_with_hinges": int(seeds_with_hinges),
            "mean_abs_applied_bend": (
                float(
                    sum(r.get("mean_abs_applied_bend", 0.0) for r in completed) / n_comp
                )
                if n_comp
                else 0.0
            ),
            "mean_total_bend_cost_paid": (
                float(
                    sum(r.get("total_bend_cost_paid", 0.0) for r in completed) / n_comp
                )
                if n_comp
                else 0.0
            ),
            "mean_final_profile0_cells": (
                float(sum(r["final_profile0_cells"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_profile1_cells": (
                float(sum(r["final_profile1_cells"] for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_final_profile2_cells": (
                float(sum(r.get("final_profile2_cells", 0) for r in completed) / n_comp)
                if n_comp
                else 0.0
            ),
            "mean_multicellular3_intervals": (
                float(total_multicellular3_intervals / n_comp) if n_comp else 0.0
            ),
            "mean_non_stem_cell_intervals": (
                float(total_non_stem_cell_intervals / n_comp) if n_comp else 0.0
            ),
            "mean_elapsed_seconds": (
                float(sum(r["elapsed_seconds"] for r in runs) / n) if n else 0.0
            ),
            "max_elapsed_seconds": max(
                (float(r["elapsed_seconds"]) for r in runs), default=0.0
            ),
        }
    return aggregates


def _plot_part_b(
    out_dir: Path,
    records: list[dict],
    *,
    switch_interval: int,
    evolution_steps: int,
) -> Path:
    styles = {
        "tissue_bending": ("tissue_bending (3-tissue + hinges)", "#2ca02c", "-"),
        "homogeneous_tissue": ("homogeneous_tissue (+ hinges)", "#9467bd", "--"),
        "axial_only": ("axial_only (3-tissue, 0 hinges)", "#d62728", "-."),
    }
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(5, 1, figsize=(10.8, 13.5), sharex=True)
    for cond in PART_B_CONDITIONS:
        runs = grouped.get(cond, [])
        completed = [r for r in runs if r["status"] == "completed"]
        label, color, style = styles[cond]
        t_ref = None
        stacks: dict[str, list[np.ndarray]] = {
            k: [] for k in ("agents", "cells", "intake", "hinges", "non_stem")
        }
        for rec in completed:
            npz_path = Path(rec["out_dir"]) / "metrics.npz"
            if not npz_path.is_file():
                continue
            data = np.load(npz_path)
            t = data["control_interval"]
            if len(t) == 0:
                continue
            agents = data["active_agents"]
            cells = data["cells"]
            intake = data["cumulative_intake"]
            hinges = data["hinge_count"]
            non_stem = data["profile1_cells"] + data["profile2_cells"]
            if t_ref is None:
                t_ref = t
            if len(t) == len(t_ref):
                stacks["agents"].append(agents)
                stacks["cells"].append(cells)
                stacks["intake"].append(intake)
                stacks["hinges"].append(hinges)
                stacks["non_stem"].append(non_stem)
            for ax, arr in zip(axes, (agents, cells, intake, hinges, non_stem)):
                ax.plot(t, arr, color=color, linestyle=style, alpha=0.22, linewidth=0.9)
        if t_ref is not None and stacks["agents"]:
            surv = sum(1 for r in completed if not r["extinct"])
            failed = len(runs) - len(completed)
            suffix = (
                f"{surv}/{len(completed)} alive"
                if failed == 0
                else f"{surv}/{len(completed)} alive, {failed} failed"
            )
            for idx, key in enumerate(("agents", "cells", "intake", "hinges", "non_stem")):
                axes[idx].plot(
                    t_ref,
                    np.mean(stacks[key], axis=0),
                    label=f"{label} ({suffix})" if idx == 0 else None,
                    color=color,
                    linestyle=style,
                    linewidth=2.0,
                )

    for ax in axes:
        for flip_t in range(switch_interval, evolution_steps, switch_interval):
            ax.axvline(flip_t, color="gray", linestyle=":", linewidth=0.6, alpha=0.35)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Active Agents")
    axes[0].set_title(
        f"Part B: Descriptive 3-Condition Evolution Comparison (22->15, T_switch={switch_interval}, equal maint=0.40)"
    )
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=8.5)
    axes[1].set_ylabel("Active Cells")
    axes[2].set_ylabel("Cumulative Intake")
    axes[3].set_ylabel("Active Hinges")
    axes[4].set_ylabel("Non-Stem Cells\n(muscle + skeleton)")
    axes[4].set_xlabel("Control Interval")

    fig.tight_layout()
    plot_path = out_dir / "part_b_evolution.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_part_b_snapshots(out_dir: Path, records: list[dict]) -> Path:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["condition"], []).append(rec)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    for ax, cond in zip(axes, PART_B_CONDITIONS):
        runs = [r for r in grouped.get(cond, []) if r["status"] == "completed"]
        if not runs:
            ax.set_title(f"{cond}\n(no completed run)")
            ax.axis("off")
            continue
        # Pick surviving run with most hinges, else first surviving, else first completed.
        rec = max(
            runs,
            key=lambda r: (
                0 if r["extinct"] else 1,
                int(r.get("max_hinges", 0)),
                int(r["final_cells"]),
            ),
        )
        snap = json.loads(
            (Path(rec["out_dir"]) / "final_snapshot.json").read_text(encoding="utf-8")
        )
        res = snap["resources"]
        amounts = np.asarray(res["amounts"], dtype=float)
        ox, oy = float(res["origin"][0]), float(res["origin"][1])
        x_max = ox + res["width"] * res["cell_size"]
        y_max = oy + res["height"] * res["cell_size"]
        ax.imshow(
            amounts,
            origin="lower",
            extent=[ox, x_max, oy, y_max],
            cmap="YlGn",
            vmin=0.0,
            vmax=float(res["capacity"]),
            aspect="equal",
        )
        cells = snap["cells"]
        if cells:
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                if first in pos_by_id and second in pos_by_id:
                    p1, p2 = pos_by_id[first], pos_by_id[second]
                    ax.plot(
                        [p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.2, zorder=2
                    )
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            colors = [_PROFILE_COLORS.get(int(c["profile"]), "#333333") for c in cells]
            ax.scatter(
                xs,
                ys,
                c=colors,
                s=46,
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
        else:
            ax.text(
                0.5,
                0.5,
                f"EXTINCT (t={rec['extinction_interval']})",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="crimson",
            )
        ax.set_xlim(ox, x_max)
        ax.set_ylim(oy, y_max)
        ax.set_aspect("equal")
        ax.set_title(
            f"{cond} (seed={rec['seed']})\n"
            f"agents={rec['final_active_agents']}, cells={rec['final_cells']}, "
            f"hinges={rec.get('final_hinges', 0)} (max={rec.get('max_hinges', 0)})",
            fontsize=8.5,
        )

    fig.suptitle(
        "Part B Final Spatial Snapshots (green=stem, red=muscle, navy=skeleton)",
        fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "part_b_final_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_part_a_suite(
    config: BendingEcologyConfig,
    out_dir: Path,
    *,
    skip_gif: bool = False,
) -> dict:
    """Run all 6 Part A mechanism conditions sequentially with independent replay."""
    part_a_dir = out_dir / "part_a"
    ensure_dir(part_a_dir)
    records: list[dict] = []
    for cond in PART_A_CONDITIONS:
        rec = run_part_a_single_condition(
            config,
            cond,
            out_dir=part_a_dir / cond,
            verify_replay=True,
            seed=0,
        )
        records.append(rec)
    gates = _evaluate_part_a_gates(config, records)
    plot_path = _plot_part_a(
        part_a_dir,
        records,
        rich_boundary_x=config.foraging_rich_boundary_x,
        check_interval=config.check_interval,
    )
    gif_path = None
    if not skip_gif:
        gif_path = str(
            save_part_a_swim_gif(part_a_dir / "part_a_foraging_swim.gif", config=config)
        )
    summary = {
        "purpose": "Step 3-A Part A hand-built 3-tissue bending swimmer mechanism verification (not evolved)",
        "records": records,
        "gates": gates,
        "plot_path": str(plot_path),
        "gif_path": gif_path,
    }
    _write_json(part_a_dir / "part_a_summary.json", summary)
    return summary


def run_part_b_suite(
    config: BendingEcologyConfig,
    out_dir: Path,
) -> dict:
    """Run all 3 Part B evolution conditions x seeds sequentially with independent replay."""
    part_b_dir = out_dir / "part_b"
    ensure_dir(part_b_dir)
    founder = minimal_multicellular_bending_founder_genome()
    res_cfg = config.make_evolution_resource_config()
    cost_cfg = config.make_evolution_cost_config()
    death_cfg = DeathConfig(
        kill_at_zero_energy=True,
        max_age=config.evo_max_age,
        corpse_return_fraction=config.evo_corpse_return_fraction,
    )
    phys_cfg = config.make_rft_physics_config()

    condition_flags: dict[PartBCondition, tuple[bool, bool]] = {
        "tissue_bending": (False, False),
        "axial_only": (False, True),
        "homogeneous_tissue": (True, False),
    }

    records: list[dict] = []
    for cond in PART_B_CONDITIONS:
        homo, axial = condition_flags[cond]
        for seed in config.seeds:
            rec = run_single_ecology(
                condition=cond,
                seed=seed,
                genome=founder,
                founder_kind="minimal_multicellular_bending_15",
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=config.separation_config,
                mutation_config=config.mutation_config,
                structural_mutation_config=config.structural_mutation_config,
                initial_energy=config.evo_initial_energy,
                energy_max=config.evo_energy_max,
                max_cells=config.max_cells,
                control_steps=config.evolution_steps,
                timeout_seconds=config.timeout_seconds,
                out_dir=part_b_dir / f"{cond}_seed{seed}",
                verify_replay=True,
                bond_energy_transfer_rate=config.evo_bond_energy_transfer_rate,
                environment_sensing=True,
                physics_config=phys_cfg,
                tissue_bending=True,
                homogeneous_tissue=homo,
                axial_only=axial,
                purpose=(
                    "Step 3-A Part B descriptive autonomous evolution comparison "
                    "(tissue_bending vs axial_only vs homogeneous_tissue; not proof of OEE)"
                ),
            )
            records.append(rec)

    aggregates = _aggregate_part_b(records)
    plot_path = _plot_part_b(
        part_b_dir,
        records,
        switch_interval=config.switch_interval,
        evolution_steps=config.evolution_steps,
    )
    snap_path = _plot_part_b_snapshots(part_b_dir, records)
    summary = {
        "purpose": (
            "Step 3-A Part B descriptive autonomous evolution comparison across "
            "tissue_bending, axial_only, and homogeneous_tissue (equal maintenance cost 0.40)"
        ),
        "records": records,
        "aggregates": aggregates,
        "plot_path": str(plot_path),
        "snapshots_path": str(snap_path),
    }
    _write_json(part_b_dir / "part_b_summary.json", summary)
    return summary


def run_bending_ecology_suite(
    out_dir: str | Path = Path("outputs") / "bending_ecology_step3a_v1",
    *,
    config: BendingEcologyConfig | None = None,
    run_part_a: bool = True,
    run_part_b: bool = True,
    skip_gif: bool = False,
) -> dict:
    """Run Step 3-A Part A and/or Part B sequentially and write suite_summary.json."""
    cfg = BendingEcologyConfig() if config is None else config
    root = Path(__file__).resolve().parents[2]
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    t0 = time.monotonic()
    part_a_summary = run_part_a_suite(cfg, out_path, skip_gif=skip_gif) if run_part_a else None
    part_b_summary = run_part_b_suite(cfg, out_path) if run_part_b else None
    total_elapsed = time.monotonic() - t0

    suite = {
        "experiment": "step3a_bending_ecology",
        "config": asdict(cfg),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "command": sys.argv,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "part_a": part_a_summary,
        "part_b": part_b_summary,
        "total_elapsed_seconds": float(total_elapsed),
    }
    _write_json(out_path / "suite_summary.json", suite)
    return suite


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 3-A bending ecology Part A (mechanism) and Part B (evolution)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs") / "bending_ecology_step3a_v1",
        help="Non-existing or empty output directory.",
    )
    parser.add_argument("--part-a-only", action="store_true", help="Run Part A only.")
    parser.add_argument("--part-b-only", action="store_true", help="Run Part B only.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip Part A GIF rendering.")
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180.0,
        help="Per-run wall-clock timeout in seconds (default: 180.0).",
    )
    parser.add_argument(
        "--evolution-steps",
        type=int,
        default=300,
        help="Control intervals per Part B run (default: 300).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated Part B seeds (default: 0,1,2,3,4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.part_a_only and args.part_b_only:
        raise ValueError("cannot pass both --part-a-only and --part-b-only")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cfg = BendingEcologyConfig(
        timeout_seconds=float(args.timeout_seconds),
        evolution_steps=int(args.evolution_steps),
        seeds=seeds,
    )
    suite = run_bending_ecology_suite(
        args.out_dir,
        config=cfg,
        run_part_a=not args.part_b_only,
        run_part_b=not args.part_a_only,
        skip_gif=bool(args.skip_gif),
    )
    print(f"Suite completed in {suite['total_elapsed_seconds']:.1f}s -> {args.out_dir}")
    if suite["part_a"] is not None:
        print("Part A gates:", json.dumps(suite["part_a"]["gates"], indent=2))
    if suite["part_b"] is not None:
        for cond, agg in suite["part_b"]["aggregates"].items():
            print(
                f"Part B [{cond}]: complete={agg['complete']} "
                f"({agg['validity_note']}) surv={agg['survived_runs']}/{agg['total_runs']} "
                f"hinge_iv={agg['total_hinge_intervals']} max_h={agg['max_hinges_any_seed']} "
                f"intake={agg['mean_cumulative_intake']:.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
