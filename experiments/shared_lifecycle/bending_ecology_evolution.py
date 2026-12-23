"""Step 3-B: 3-cell hinged ecology baseline & 3-condition autonomous evolution comparison.

Builds on Step 3-A (`bending_ecology.py`) without modifying core `simulation/` code:
- Starts from `minimal_hinged_bending_founder_genome()`, a minimal 22->15 pure CPPN
  (1 hidden node, 11 connections) that develops an exact 3-cell, 1-hinge straight chain
  `(-1, 0) - (0, 0) - (+1, 0)` in 2 intervals and stops, while keeping `child_profile_logits`
  (outputs 33..35) and `bend` (output 36) completely unconnected with bias 0.0.
- Runs 3 controlled conditions (`tissue_bending`, `axial_only`, `homogeneous_tissue`) in a
  surviving 9x9 flipping half-plane pure linear RFT ecology (`rich=0.9, poor=0.20, T_switch=80,
  max_age=80, SeparationConfig(1.5, 0.8)`).
- Performs a post-hoc wiring audit and an isolated zero-kick RFT vs isotropic swim assay
  (`reproduce_min_energy=1e9`, post-development COM baseline with 2D `analytical_isotropic_drift`)
  on the founder and all unique surviving final genomes from `final_genomes.json`.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import platform
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.bending_ecology import (
    PART_B_CONDITIONS,
    PartBCondition,
    analytical_isotropic_drift,
)
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _source_hashes as _ecology_source_hashes,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.environment_sensing import make_half_plane_regen_maps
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

# Absolute conservation cutoff for 600-step high-turnover runs (~12,000 cumulative energy,
# where IEEE 754 float64 ULP accumulation reaches ~2.5e-11, ~400x below ecology.py's 1e-8).
_CONSERVATION_TOL = 1e-9
_BEND_NODE_ID = 36
_PROFILE_LOGIT_IDS: tuple[int, int, int] = (33, 34, 35)
_DYNAMIC_INPUT_IDS: frozenset[int] = frozenset(range(2, 22))
_ALL_INPUT_IDS: frozenset[int] = frozenset(range(0, 22))


def minimal_hinged_bending_founder_genome() -> CPPNGenome:
    """Minimal 22->15 pure CPPN founder that forms a 3-cell (1-hinge) chain without swimming.

    - 1 hidden node (`37: gaussian` on `2*dev_x`) and 11 connections.
    - `bud_gate = exp(-(2*dev_x)^2) - mask[1]`: seed (`dev_x=0`) buds twice then stops at
      degree 2; daughters at `|dev_x| == 1` have `exp(-4) ~= 0.018 <= 0.5` so they do not bud.
    - `bud_dx = 1 - 2*mask[0]`, `bud_dy = 0`: bud 1 at `(+1, 0)`, bud 2 at `(-1, 0)`.
    - `child_profile_logits` (33..35) and `bend` (36) have 0 connections and bias 0.0.
    """
    nodes = (
        NodeGene(22, "tanh", 0.5),       # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 0.0),   # bud_gate = h_seed - mask[1]
        NodeGene(27, "identity", 1.0),   # bud_dx = 1 - 2*mask[0]
        NodeGene(28, "identity", 0.0),   # bud_dy = 0
        NodeGene(29, "tanh", 0.0),       # contraction
        NodeGene(30, "identity", 1.0),   # reproduce_gate
        NodeGene(31, "identity", 0.05),  # reproduce_dx
        NodeGene(32, "identity", 0.05),  # reproduce_dy
        NodeGene(33, "identity", 0.0),   # profile_logit[0] (unconnected)
        NodeGene(34, "identity", 0.0),   # profile_logit[1] (unconnected)
        NodeGene(35, "identity", 0.0),   # profile_logit[2] (unconnected)
        NodeGene(36, "tanh", 0.0),       # bend (unconnected)
        NodeGene(37, "gaussian", 0.0),   # h_seed = exp(-(2*dev_x)^2)
    )
    connections = (
        # 2D state oscillator (identical to minimal_multicellular_sensing_founder_genome)
        ConnectionGene(2, 22, 0.6),
        ConnectionGene(3, 22, -0.9),
        ConnectionGene(2, 23, 0.9),
        ConnectionGene(3, 23, 0.6),
        # Exact 3-cell straight chain budding from seed only
        ConnectionGene(0, 37, 2.0),
        ConnectionGene(37, 26, 1.0),
        ConnectionGene(15, 26, -1.0),
        ConnectionGene(14, 27, -2.0),
        # Small baseline contraction (identical to 22->11 sensing founder)
        ConnectionGene(2, 29, 0.2),
        # Rotating reproduction direction
        ConnectionGene(2, 31, 1.0),
        ConnectionGene(3, 32, 1.0),
    )
    return CPPNGenome(
        input_size=22,
        output_size=15,
        nodes=nodes,
        connections=connections,
        output_ids=tuple(range(22, 37)),
    )


def _canonical_genome_hash(genome: CPPNGenome) -> str:
    payload = json.dumps(genome.to_dict(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class BendingEvolutionConfig:
    """Fixed budgets and ecology parameters for Step 3-B (3-cell hinged baseline)."""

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

    # Surviving 9x9 flipping half-plane ecology
    evolution_steps: int = 600
    timeout_seconds: float = 180.0
    seeds: tuple[int, ...] = tuple(range(10))
    evo_width: int = 9
    evo_height: int = 9
    evo_cell_size: float = 1.0
    switch_interval: int = 80
    evo_rich_regen: float = 0.9
    evo_poor_regen: float = 0.20
    evo_capacity: float = 2.5
    evo_max_intake: float = 1.5
    evo_initial_fill: float = 1.0
    evo_diffusion_rate: float = 0.10
    evo_corpse_return_fraction: float = 0.8
    evo_max_age: int = 80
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
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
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

    # Post-hoc isolated RFT vs isotropic swim assay (zero reproduction kick)
    assay_steps: int = 120
    assay_min_post_dev_steps: int = 50
    assay_initial_energy: float = 28.0
    assay_maintenance_cost: float = 0.025
    assay_contraction_cost_rate: float = 0.01
    assay_bend_cost_rate: float = 0.01
    assay_bud_cost: float = 1.0
    assay_reproduce_min_energy: float = 1e9
    assay_max_cells: int = 16

    def __post_init__(self) -> None:
        if (
            not isinstance(self.evolution_steps, Integral)
            or isinstance(self.evolution_steps, bool)
            or not 1 <= self.evolution_steps <= 2000
        ):
            raise ValueError("evolution_steps must be an integer in [1, 2000]")
        if (
            not isinstance(self.timeout_seconds, Real)
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be a positive finite real")
        if not self.seeds or any(
            not isinstance(s, Integral) or isinstance(s, bool) or s < 0
            for s in self.seeds
        ):
            raise ValueError("seeds must be a non-empty tuple of nonnegative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates")
        if (
            not isinstance(self.assay_min_post_dev_steps, Integral)
            or isinstance(self.assay_min_post_dev_steps, bool)
            or self.assay_min_post_dev_steps < 1
        ):
            raise ValueError("assay_min_post_dev_steps must be a positive integer")
        if (
            not isinstance(self.assay_steps, Integral)
            or isinstance(self.assay_steps, bool)
            or self.assay_steps < self.assay_min_post_dev_steps + 2
        ):
            raise ValueError(
                "assay_steps must be an integer >= assay_min_post_dev_steps + 2"
            )
        if (
            not isinstance(self.assay_max_cells, Integral)
            or isinstance(self.assay_max_cells, bool)
            or self.assay_max_cells < 4
        ):
            raise ValueError("assay_max_cells must be an integer >= 4")

    def make_rft_physics_config(
        self,
        *,
        dt: float | None = None,
        bond_normal_drag: float | None = None,
        max_cells: int | None = None,
    ) -> InertialPhysicsConfig:
        return InertialPhysicsConfig(
            dt=self.dt if dt is None else float(dt),
            drag=self.drag,
            bond_normal_drag=(
                self.bond_normal_drag
                if bond_normal_drag is None
                else float(bond_normal_drag)
            ),
            quadratic_drag=self.quadratic_drag,
            spring_stiffness=self.spring_stiffness,
            repulsion_stiffness=self.repulsion_stiffness,
            max_strain=self.max_strain,
            max_overlap=self.max_overlap,
            max_bond_ratio=self.max_bond_ratio,
            max_speed=self.max_speed,
            max_cells=self.max_cells if max_cells is None else int(max_cells),
        )

    def make_evo_resource_config(self) -> ResourceGridConfig:
        map_left, map_right = make_half_plane_regen_maps(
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
            regen_maps=(map_left, map_right),
            regen_switch_interval=self.switch_interval,
            diffusion_rate=self.evo_diffusion_rate,
        )

    def make_evo_cost_config(self) -> EnergyCostConfig:
        return EnergyCostConfig(
            maintenance_cost=self.evo_maintenance_cost,
            contraction_cost_rate=self.evo_contraction_cost_rate,
            bud_cost=self.evo_bud_cost,
            reproduce_cost=self.evo_reproduce_cost,
            reproduce_min_energy=self.evo_reproduce_min_energy,
            bend_cost_rate=self.evo_bend_cost_rate,
        )

    def make_evo_death_config(self) -> DeathConfig:
        return DeathConfig(
            kill_at_zero_energy=True,
            max_age=self.evo_max_age,
            corpse_return_fraction=self.evo_corpse_return_fraction,
        )


def audit_genome_wiring(genome_dict: dict) -> dict:
    """Inspect structural & bias wiring into `bend` (36) and `child_profile_logits` (33..35)."""
    nodes = genome_dict.get("nodes", [])
    connections = genome_dict.get("connections", [])
    bias_by_id = {int(n["id"]): float(n.get("bias", 0.0)) for n in nodes}

    enabled_conns = [c for c in connections if c.get("enabled", True)]
    incoming: dict[int, list[int]] = {}
    for c in enabled_conns:
        src = int(c["source"])
        tgt = int(c["target"])
        incoming.setdefault(tgt, []).append(src)

    # Reverse BFS from bend output node (36) to find all ancestor input IDs.
    ancestors: set[int] = set()
    queue: deque[int] = deque(incoming.get(_BEND_NODE_ID, ()))
    while queue:
        nid = queue.popleft()
        if nid in ancestors:
            continue
        ancestors.add(nid)
        for parent in incoming.get(nid, ()):
            if parent not in ancestors:
                queue.append(parent)

    bend_bias = bias_by_id.get(_BEND_NODE_ID, 0.0)
    bend_incoming_count = len(incoming.get(_BEND_NODE_ID, ()))
    profile_connected = sum(len(incoming.get(pid, ())) for pid in _PROFILE_LOGIT_IDS)
    profile_bias_nonzero = any(
        abs(bias_by_id.get(pid, 0.0)) > 1e-12 for pid in _PROFILE_LOGIT_IDS
    )
    return {
        "bend_bias": float(bend_bias),
        "bend_bias_nonzero": bool(abs(bend_bias) > 1e-12),
        "bend_incoming_count": int(bend_incoming_count),
        "bend_any_input_connected": bool(ancestors & _ALL_INPUT_IDS),
        "bend_dynamic_connected": bool(ancestors & _DYNAMIC_INPUT_IDS),
        "profile_logits_connected": int(profile_connected),
        "profile_logits_bias_nonzero": bool(profile_bias_nonzero),
        "hidden_count": int(len(nodes) - int(genome_dict.get("output_size", 15))),
        "enabled_connection_count": int(len(enabled_conns)),
    }


def _com_and_vel(world: SharedLifecycleWorld) -> tuple[float, float, float, float]:
    cells = world.cells
    if not cells:
        return 0.0, 0.0, 0.0, 0.0
    n = float(len(cells))
    cx = sum(float(c.position[0]) for c in cells) / n
    cy = sum(float(c.position[1]) for c in cells) / n
    vx = sum(float(c.velocity[0]) for c in cells) / n
    vy = sum(float(c.velocity[1]) for c in cells) / n
    return cx, cy, vx, vy


def _run_single_isolated_tank(
    genome: CPPNGenome,
    *,
    config: BendingEvolutionConfig,
    bond_normal_drag: float,
    homogeneous_tissue: bool,
    axial_only: bool,
) -> dict:
    phys = config.make_rft_physics_config(
        bond_normal_drag=bond_normal_drag,
        max_cells=config.assay_max_cells,
    )
    res_zero = ResourceGridConfig(
        width=9,
        height=9,
        cell_size=1.0,
        capacity=0.0,
        regen_per_interval=0.0,
        max_intake_per_cell=0.0,
        initial_fill=0.0,
    )
    cost = EnergyCostConfig(
        maintenance_cost=config.assay_maintenance_cost,
        contraction_cost_rate=config.assay_contraction_cost_rate,
        bud_cost=config.assay_bud_cost,
        reproduce_cost=2.0,
        reproduce_min_energy=config.assay_reproduce_min_energy,
        bend_cost_rate=config.assay_bend_cost_rate,
    )
    death = DeathConfig(
        kill_at_zero_energy=True,
        max_age=None,
        corpse_return_fraction=0.0,
    )
    world = SharedLifecycleWorld(
        genome.copy(),
        seed=0,
        physics_dt=phys.dt,
        physics_config=phys,
        resource_config=res_zero,
        cost_config=cost,
        death_config=death,
        separation_config=config.separation_config,
        mutation_config=None,
        structural_mutation_config=None,
        initial_energy=config.assay_initial_energy,
        energy_max=config.assay_initial_energy,
        max_cells=config.assay_max_cells,
        bond_energy_transfer_rate=config.evo_bond_energy_transfer_rate,
        environment_sensing=True,
        tissue_bending=True,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    cx0, cy0, vx0, vy0 = _com_and_vel(world)
    states: list[dict] = [
        {
            "step": 0,
            "cells": len(world.cells),
            "com_x": cx0,
            "com_y": cy0,
            "v_com_x": vx0,
            "v_com_y": vy0,
            "hinges": 0,
            "mean_abs_bend": 0.0,
        }
    ]
    last_topo_step = 0
    reproduce_events = 0
    hinge_intervals = 0
    bend_sum = 0.0
    prev_event_count = len(world.events)
    try:
        for step in range(1, config.assay_steps + 1):
            world.step()
            new_events = world.events[prev_event_count:]
            prev_event_count = len(world.events)
            topo_changed = len(world.cells) != states[-1]["cells"]
            for ev in new_events:
                et = ev.get("type")
                if et == "reproduce":
                    reproduce_events += 1
                    topo_changed = True
                elif et in ("bud", "cell_death", "agent_death"):
                    topo_changed = True
            if topo_changed:
                last_topo_step = step
            if world.last_physics_hinge_count > 0:
                hinge_intervals += 1
            bend_sum += float(world.last_physics_mean_abs_bend)
            cx, cy, vx, vy = _com_and_vel(world)
            states.append(
                {
                    "step": step,
                    "cells": len(world.cells),
                    "com_x": cx,
                    "com_y": cy,
                    "v_com_x": vx,
                    "v_com_y": vy,
                    "hinges": int(world.last_physics_hinge_count),
                    "mean_abs_bend": float(world.last_physics_mean_abs_bend),
                }
            )
            if world.extinct:
                return {
                    "status": "extinct",
                    "failure_reason": "extinct",
                    "states": states,
                    "last_topo_step": last_topo_step,
                    "reproduce_events": reproduce_events,
                    "hinge_intervals": hinge_intervals,
                    "mean_abs_bend": bend_sum / float(step),
                    "final_cells": 0,
                }
    except (PhysicsFailure, ValueError, FloatingPointError) as exc:
        reason = (
            world.failure["reason"] if world.failure is not None else type(exc).__name__
        )
        return {
            "status": "failed",
            "failure_reason": str(reason),
            "states": states,
            "last_topo_step": last_topo_step,
            "reproduce_events": reproduce_events,
            "hinge_intervals": hinge_intervals,
            "mean_abs_bend": (
                bend_sum / float(max(1, len(states) - 1)) if len(states) > 1 else 0.0
            ),
            "final_cells": len(world.cells),
        }

    return {
        "status": "completed",
        "failure_reason": None,
        "states": states,
        "last_topo_step": last_topo_step,
        "reproduce_events": reproduce_events,
        "hinge_intervals": hinge_intervals,
        "mean_abs_bend": bend_sum / float(config.assay_steps),
        "final_cells": len(world.cells),
    }


def run_isolated_rft_assay(
    genome: CPPNGenome,
    *,
    config: BendingEvolutionConfig,
    homogeneous_tissue: bool = False,
    axial_only: bool = False,
) -> dict:
    """Measure post-development RFT displacement vs analytical isotropic control (no kick)."""
    rft = _run_single_isolated_tank(
        genome,
        config=config,
        bond_normal_drag=config.bond_normal_drag,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    iso = _run_single_isolated_tank(
        genome,
        config=config,
        bond_normal_drag=0.0,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )

    base = {
        "reproduce_events_rft": int(rft["reproduce_events"]),
        "reproduce_events_iso": int(iso["reproduce_events"]),
        "final_cells_rft": int(rft["final_cells"]),
        "final_cells_iso": int(iso["final_cells"]),
        "hinge_intervals_rft": int(rft["hinge_intervals"]),
        "mean_abs_bend_rft": float(rft["mean_abs_bend"]),
        "t_settle": None,
        "n_post": None,
        "rft_disp": None,
        "iso_disp": None,
        "net_rft_disp": None,
        "iso_analytical_error": None,
    }

    if rft["status"] == "failed" or iso["status"] == "failed":
        return {
            **base,
            "status": "failed",
            "failure_reason": rft["failure_reason"] or iso["failure_reason"],
        }
    if rft["status"] == "extinct" or iso["status"] == "extinct":
        return {
            **base,
            "status": "extinct",
            "failure_reason": "extinct",
        }
    if rft["reproduce_events"] > 0 or iso["reproduce_events"] > 0:
        return {
            **base,
            "status": "failed",
            "failure_reason": "unexpected_reproduction_in_isolated_assay",
        }

    t_settle = max(int(rft["last_topo_step"]), int(iso["last_topo_step"]))
    n_post = config.assay_steps - t_settle
    if n_post < config.assay_min_post_dev_steps:
        return {
            **base,
            "status": "unsettled_development",
            "failure_reason": None,
            "t_settle": int(t_settle),
            "n_post": int(n_post),
        }

    rft_s0 = rft["states"][t_settle]
    rft_s1 = rft["states"][config.assay_steps]
    iso_s0 = iso["states"][t_settle]
    iso_s1 = iso["states"][config.assay_steps]

    dcom_rft_x = float(rft_s1["com_x"]) - float(rft_s0["com_x"])
    dcom_rft_y = float(rft_s1["com_y"]) - float(rft_s0["com_y"])
    dcom_iso_x = float(iso_s1["com_x"]) - float(iso_s0["com_x"])
    dcom_iso_y = float(iso_s1["com_y"]) - float(iso_s0["com_y"])

    substeps_per_interval = round(0.1 / config.dt)
    substeps = n_post * substeps_per_interval
    drift_iso_x = analytical_isotropic_drift(
        float(iso_s0["v_com_x"]),
        drag=config.drag,
        dt=config.dt,
        substeps=substeps,
    )
    drift_iso_y = analytical_isotropic_drift(
        float(iso_s0["v_com_y"]),
        drag=config.drag,
        dt=config.dt,
        substeps=substeps,
    )
    iso_err = math.hypot(dcom_iso_x - drift_iso_x, dcom_iso_y - drift_iso_y)
    rft_disp = math.hypot(dcom_rft_x, dcom_rft_y)
    iso_disp = math.hypot(dcom_iso_x, dcom_iso_y)

    return {
        **base,
        "status": "ok",
        "failure_reason": None,
        "t_settle": int(t_settle),
        "n_post": int(n_post),
        "rft_disp": float(rft_disp),
        "iso_disp": float(iso_disp),
        "net_rft_disp": float(rft_disp - iso_disp),
        "iso_analytical_error": float(iso_err),
    }


def _condition_flags(cond: PartBCondition) -> tuple[bool, bool]:
    if cond == "tissue_bending":
        return False, False
    if cond == "axial_only":
        return False, True
    if cond == "homogeneous_tissue":
        return True, False
    raise ValueError(f"unknown Step 3-B condition: {cond!r}")


def _aggregate_condition(
    cond: PartBCondition,
    runs: list[dict],
    wiring_rows: list[dict],
    assay_rows: list[dict],
    *,
    verify_replay: bool,
) -> dict:
    n = len(runs)
    completed = [r for r in runs if r["status"] == "completed"]
    n_comp = len(completed)
    failed = n - n_comp
    max_res_err = max(
        (float(r["max_resource_conservation_error"]) for r in completed), default=0.0
    )
    max_cell_err = max(
        (float(r["max_cell_energy_conservation_error"]) for r in completed), default=0.0
    )
    strict_conservation_ok = (
        n_comp == n
        and max_res_err <= _CONSERVATION_TOL
        and max_cell_err <= _CONSERVATION_TOL
    )
    all_replay_ok = (
        all(r.get("replay_exact_match") is True for r in completed)
        if verify_replay
        else True
    ) and n_comp == n
    all_non_stem_births_zero = all(
        int(r.get("non_stem_agent_births", 0)) == 0 for r in completed
    )

    survived = [r for r in completed if not r["extinct"]]
    total_hinge_intervals = sum(int(r.get("hinge_intervals", 0)) for r in completed)
    seeds_with_hinges = sum(
        1 for r in completed if int(r.get("hinge_intervals", 0)) > 0
    )
    seeds_with_non_stem = sum(
        1 for r in completed if int(r.get("non_stem_cell_intervals", 0)) > 0
    )
    total_non_stem_intervals = sum(
        int(r.get("non_stem_cell_intervals", 0)) for r in completed
    )
    total_multi3_intervals = sum(
        int(r.get("multicellular3_intervals", 0)) for r in completed
    )

    n_wired = len(wiring_rows)
    ok_assays = [a for a in assay_rows if a["status"] == "ok"]
    unsettled_assays = sum(
        1 for a in assay_rows if a["status"] == "unsettled_development"
    )
    failed_assays = sum(1 for a in assay_rows if a["status"] == "failed")
    extinct_assays = sum(1 for a in assay_rows if a["status"] == "extinct")

    return {
        "condition": cond,
        "total_runs": n,
        "completed_runs": n_comp,
        "failed_runs": failed,
        "strict_conservation_ok": strict_conservation_ok,
        "max_resource_conservation_error": max_res_err,
        "max_cell_energy_conservation_error": max_cell_err,
        "all_replay_exact_match": all_replay_ok,
        "all_non_stem_births_zero": all_non_stem_births_zero,
        "survived_runs": len(survived),
        "survival_rate": float(len(survived) / n) if n else 0.0,
        "extinction_intervals": [
            r["extinction_interval"] for r in completed if r["extinct"]
        ],
        "mean_final_agents": (
            float(sum(r["final_active_agents"] for r in completed) / n_comp)
            if n_comp
            else 0.0
        ),
        "mean_final_cells": (
            float(sum(r["final_cells"] for r in completed) / n_comp) if n_comp else 0.0
        ),
        "mean_cumulative_intake": (
            float(sum(r["cumulative_intake"] for r in completed) / n_comp)
            if n_comp
            else 0.0
        ),
        "median_cumulative_intake": (
            float(np.median([r["cumulative_intake"] for r in completed]))
            if n_comp
            else 0.0
        ),
        "mean_max_generation": (
            float(sum(r["max_generation"] for r in completed) / n_comp)
            if n_comp
            else 0.0
        ),
        "max_generation_any_seed": max(
            (int(r["max_generation"]) for r in completed), default=0
        ),
        "total_hinge_intervals": int(total_hinge_intervals),
        "mean_hinge_intervals": (
            float(total_hinge_intervals / n_comp) if n_comp else 0.0
        ),
        "seeds_with_hinges": int(seeds_with_hinges),
        "mean_multicellular3_intervals": (
            float(total_multi3_intervals / n_comp) if n_comp else 0.0
        ),
        "mean_non_stem_cell_intervals": (
            float(total_non_stem_intervals / n_comp) if n_comp else 0.0
        ),
        "seeds_with_non_stem": int(seeds_with_non_stem),
        "mean_abs_applied_bend": (
            float(sum(r.get("mean_abs_applied_bend", 0.0) for r in completed) / n_comp)
            if n_comp
            else 0.0
        ),
        "mean_total_bend_cost_paid": (
            float(sum(r.get("total_bend_cost_paid", 0.0) for r in completed) / n_comp)
            if n_comp
            else 0.0
        ),
        "final_surviving_agents_audited": n_wired,
        "frac_bend_bias_nonzero": (
            float(sum(1 for w in wiring_rows if w["bend_bias_nonzero"]) / n_wired)
            if n_wired
            else 0.0
        ),
        "frac_bend_any_input_connected": (
            float(sum(1 for w in wiring_rows if w["bend_any_input_connected"]) / n_wired)
            if n_wired
            else 0.0
        ),
        "frac_bend_dynamic_connected": (
            float(sum(1 for w in wiring_rows if w["bend_dynamic_connected"]) / n_wired)
            if n_wired
            else 0.0
        ),
        "frac_profile_logits_connected": (
            float(
                sum(1 for w in wiring_rows if w["profile_logits_connected"] > 0)
                / n_wired
            )
            if n_wired
            else 0.0
        ),
        "unique_final_genomes_assayed": len(assay_rows),
        "assay_ok_count": len(ok_assays),
        "assay_unsettled_count": int(unsettled_assays),
        "assay_extinct_count": int(extinct_assays),
        "assay_failed_count": int(failed_assays),
        "assay_max_iso_analytical_error": max(
            (float(a["iso_analytical_error"]) for a in ok_assays), default=0.0
        ),
        "assay_mean_rft_disp": (
            float(sum(a["rft_disp"] for a in ok_assays) / len(ok_assays))
            if ok_assays
            else None
        ),
        "assay_max_rft_disp": (
            max(float(a["rft_disp"]) for a in ok_assays) if ok_assays else None
        ),
        "assay_mean_net_rft_disp": (
            float(sum(a["net_rft_disp"] for a in ok_assays) / len(ok_assays))
            if ok_assays
            else None
        ),
        "assay_max_net_rft_disp": (
            max(float(a["net_rft_disp"]) for a in ok_assays) if ok_assays else None
        ),
        "mean_elapsed_seconds": (
            float(sum(r["elapsed_seconds"] for r in runs) / n) if n else 0.0
        ),
    }


def _plot_step3b_comparison(
    out_dir: Path,
    *,
    conditions_agg: dict[str, dict],
    run_records: list[dict],
    assay_by_cond: dict[str, list[dict]],
    founder_assays: dict[str, dict],
    config: BendingEvolutionConfig,
) -> Path:
    colors = {
        "tissue_bending": "#2ca02c",
        "axial_only": "#d62728",
        "homogeneous_tissue": "#9467bd",
    }
    labels = {
        "tissue_bending": "tissue_bending\n(3-tissue+hinges)",
        "axial_only": "axial_only\n(0 hinges)",
        "homogeneous_tissue": "homogeneous\n(+hinges)",
    }
    conds = list(PART_B_CONDITIONS)
    x = np.arange(len(conds))

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2))

    # Panel 1: Cumulative intake per seed + survival label
    ax = axes[0, 0]
    all_intake_vals: list[float] = []
    for i, cond in enumerate(conds):
        runs = [
            r for r in run_records if r["condition"] == cond and r["status"] == "completed"
        ]
        vals = [float(r["cumulative_intake"]) for r in runs]
        all_intake_vals.extend(vals)
        surv = [not r["extinct"] for r in runs]
        jitter = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.array([0.0])
        for xj, v, ok in zip(jitter, vals, surv):
            ax.scatter(
                i + xj,
                v,
                color=colors[cond],
                marker="o" if ok else "x",
                s=44,
                alpha=0.85,
            )
        if vals:
            ax.hlines(
                float(np.mean(vals)),
                i - 0.22,
                i + 0.22,
                colors=colors[cond],
                linewidth=2.4,
            )
        agg = conditions_agg[cond]
        ax.text(
            i,
            max(vals, default=0.0) * 1.04 + 50.0,
            f"surv {agg['survived_runs']}/{agg['total_runs']}",
            ha="center",
            fontsize=8.5,
        )
    if all_intake_vals:
        ax.set_ylim(top=max(all_intake_vals) * 1.15 + 150.0)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Cumulative Intake (per seed)")
    ax.set_title("A. Survival & Cumulative Intake (o=survived, x=extinct)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Hinge intervals & non-stem cell intervals
    ax = axes[0, 1]
    width = 0.34
    h_means = [conditions_agg[c]["mean_hinge_intervals"] for c in conds]
    ns_means = [conditions_agg[c]["mean_non_stem_cell_intervals"] for c in conds]
    ax.bar(x - width / 2, h_means, width, label="hinge_intervals", color="#1f77b4")
    ax.bar(
        x + width / 2,
        ns_means,
        width,
        label="non_stem_cell_intervals",
        color="#ff7f0e",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in conds], fontsize=8.5)
    ax.set_ylabel(f"Mean Intervals (out of {config.evolution_steps})")
    ax.set_title("B. Hinges & Non-Stem Differentiation Exercised")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Bend cost & evolved wiring fractions
    ax = axes[1, 0]
    w_bias = [conditions_agg[c]["frac_bend_bias_nonzero"] * 100.0 for c in conds]
    w_dyn = [conditions_agg[c]["frac_bend_dynamic_connected"] * 100.0 for c in conds]
    w_prof = [conditions_agg[c]["frac_profile_logits_connected"] * 100.0 for c in conds]
    w = 0.24
    ax.bar(x - w, w_bias, w, label="bend bias != 0", color="#2ca02c")
    ax.bar(x, w_dyn, w, label="dynamic -> bend", color="#17becf")
    ax.bar(x + w, w_prof, w, label="conn -> profile_logits", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Surviving Final Agents (%)")
    ax.set_ylim(0, 108)
    ax.set_title("C. Post-Hoc Wiring Audit on Surviving Final Genomes")
    ax.legend(loc="best", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Post-hoc isolated RFT vs isotropic displacement
    ax = axes[1, 1]
    for i, cond in enumerate(conds):
        ok_rows = [a for a in assay_by_cond[cond] if a["status"] == "ok"]
        rft_vals = [float(a["rft_disp"]) for a in ok_rows]
        iso_vals = [float(a["iso_disp"]) for a in ok_rows]
        if rft_vals:
            jitter = np.linspace(-0.14, 0.14, len(rft_vals)) if len(rft_vals) > 1 else np.array([0.0])
            ax.scatter(
                i + jitter,
                rft_vals,
                color=colors[cond],
                s=26,
                alpha=0.75,
                label=f"{cond} RFT" if i == 0 else None,
            )
            ax.scatter(
                i + jitter,
                iso_vals,
                color="#7f7f7f",
                marker="^",
                s=18,
                alpha=0.45,
                label="isotropic ctrl" if i == 0 else None,
            )
        f_a = founder_assays.get(cond, {})
        if f_a.get("status") == "ok" and f_a.get("rft_disp") is not None:
            ax.hlines(
                float(f_a["rft_disp"]),
                i - 0.24,
                i + 0.24,
                colors="black",
                linestyles="--",
                linewidth=1.3,
                label="founder RFT" if i == 0 else None,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in conds], fontsize=8.5)
    ax.set_ylabel(f"Post-Dev COM Displacement ({config.assay_steps}-step tank)")
    ax.set_title("D. Post-Hoc Isolated RFT vs Isotropic Swim Assay (no kick)")
    ax.legend(loc="best", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Step 3-B: 3-Cell Hinged Ecology Comparison "
        f"({len(config.seeds)} seeds x {config.evolution_steps} intervals, pure linear RFT)",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plot_path = out_dir / "step3b_evolution_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_bending_evolution_suite(
    out_dir: str | Path,
    *,
    config: BendingEvolutionConfig | None = None,
    verify_replay: bool = True,
) -> dict:
    """Execute the full Step 3-B 3-condition suite + post-hoc wiring & isolated RFT assays."""
    cfg = BendingEvolutionConfig() if config is None else config
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    founder = minimal_hinged_bending_founder_genome()
    founder_hash = _canonical_genome_hash(founder)
    founder_wiring = audit_genome_wiring(founder.to_dict())

    res_cfg = cfg.make_evo_resource_config()
    cost_cfg = cfg.make_evo_cost_config()
    death_cfg = cfg.make_evo_death_config()
    phys_cfg = cfg.make_rft_physics_config()

    run_records: list[dict] = []
    wiring_by_cond: dict[str, list[dict]] = {c: [] for c in PART_B_CONDITIONS}
    assay_by_cond: dict[str, list[dict]] = {c: [] for c in PART_B_CONDITIONS}
    founder_assays: dict[str, dict] = {}

    suite_t0 = time.monotonic()
    for cond in PART_B_CONDITIONS:
        homo, axial = _condition_flags(cond)
        founder_assays[cond] = run_isolated_rft_assay(
            founder,
            config=cfg,
            homogeneous_tissue=homo,
            axial_only=axial,
        )
        for seed in cfg.seeds:
            run_dir = out_path / cond / f"seed_{seed}"
            summary = run_single_ecology(
                condition=cond,
                seed=int(seed),
                genome=founder.copy(),
                founder_kind="minimal_hinged_bending_founder",
                resource_config=res_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=cfg.separation_config,
                mutation_config=cfg.mutation_config,
                structural_mutation_config=cfg.structural_mutation_config,
                initial_energy=cfg.evo_initial_energy,
                energy_max=cfg.evo_energy_max,
                max_cells=cfg.max_cells,
                control_steps=cfg.evolution_steps,
                timeout_seconds=cfg.timeout_seconds,
                out_dir=run_dir,
                verify_replay=verify_replay,
                bond_energy_transfer_rate=cfg.evo_bond_energy_transfer_rate,
                environment_sensing=True,
                physics_config=phys_cfg,
                tissue_bending=True,
                homogeneous_tissue=homo,
                axial_only=axial,
                save_final_genomes=True,
                purpose="step3b_hinged_ecology_evolution",
            )
            summary["out_dir"] = str(run_dir)
            run_records.append(summary)

            fg_path = run_dir / "final_genomes.json"
            if summary["status"] == "completed" and fg_path.is_file():
                fg_entries = json.loads(fg_path.read_text(encoding="utf-8"))
                seen_hashes: set[str] = set()
                for entry in fg_entries:
                    gdict = entry["genome"]
                    w_audit = audit_genome_wiring(gdict)
                    w_audit["seed"] = int(seed)
                    w_audit["agent_id"] = entry["id"]
                    w_audit["generation"] = int(entry["generation"])
                    w_audit["genome_hash"] = entry["genome_hash"]
                    wiring_by_cond[cond].append(w_audit)

                    gh = str(entry["genome_hash"])
                    if gh not in seen_hashes:
                        seen_hashes.add(gh)
                        a_res = run_isolated_rft_assay(
                            CPPNGenome.from_dict(gdict),
                            config=cfg,
                            homogeneous_tissue=homo,
                            axial_only=axial,
                        )
                        a_res["seed"] = int(seed)
                        a_res["genome_hash"] = gh
                        a_res["generation"] = int(entry["generation"])
                        a_res["bend_dynamic_connected"] = w_audit[
                            "bend_dynamic_connected"
                        ]
                        a_res["bend_bias_nonzero"] = w_audit["bend_bias_nonzero"]
                        assay_by_cond[cond].append(a_res)

    conditions_agg: dict[str, dict] = {}
    for cond in PART_B_CONDITIONS:
        cond_runs = [r for r in run_records if r["condition"] == cond]
        conditions_agg[cond] = _aggregate_condition(
            cond,
            cond_runs,
            wiring_by_cond[cond],
            assay_by_cond[cond],
            verify_replay=verify_replay,
        )

    run_integrity_ok = all(
        agg["failed_runs"] == 0
        and agg["strict_conservation_ok"]
        and agg["all_replay_exact_match"]
        and agg["all_non_stem_births_zero"]
        for agg in conditions_agg.values()
    )
    majority_thresh = math.ceil(len(cfg.seeds) / 2.0)
    hinges_exercised = (
        conditions_agg["tissue_bending"]["seeds_with_hinges"] >= majority_thresh
        and conditions_agg["homogeneous_tissue"]["seeds_with_hinges"] >= majority_thresh
        and conditions_agg["axial_only"]["total_hinge_intervals"] == 0
    )
    differentiation_exercised = (
        conditions_agg["tissue_bending"]["seeds_with_non_stem"] >= 1
        and conditions_agg["homogeneous_tissue"]["seeds_with_non_stem"] == 0
    )
    comparison_valid = bool(
        run_integrity_ok
        and hinges_exercised
        and conditions_agg["tissue_bending"]["survived_runs"] >= majority_thresh
    )

    plot_path = _plot_step3b_comparison(
        out_path,
        conditions_agg=conditions_agg,
        run_records=run_records,
        assay_by_cond=assay_by_cond,
        founder_assays=founder_assays,
        config=cfg,
    )

    root = Path(__file__).resolve().parents[2]
    src_hashes = dict(_ecology_source_hashes(root))
    for rel in (
        "experiments/shared_lifecycle/bending_ecology.py",
        "experiments/shared_lifecycle/bending_ecology_evolution.py",
    ):
        p = root / rel
        if p.is_file():
            src_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    suite_summary = {
        "purpose": "step3b_hinged_ecology_evolution",
        "config": asdict(cfg),
        "verify_replay": bool(verify_replay),
        "founder_genome_hash": founder_hash,
        "founder_wiring": founder_wiring,
        "founder_assays": founder_assays,
        "run_integrity_ok": run_integrity_ok,
        "hinges_exercised": hinges_exercised,
        "differentiation_exercised": differentiation_exercised,
        "comparison_valid": comparison_valid,
        "conditions": conditions_agg,
        "runs": run_records,
        "post_hoc_assays": assay_by_cond,
        "plot_path": str(plot_path),
        "total_elapsed_seconds": float(time.monotonic() - suite_t0),
        "git": _git_provenance(root),
        "source_hashes": src_hashes,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    _write_json(out_path / "suite_summary.json", suite_summary)
    return suite_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Step 3-B 3-cell hinged ecology 3-condition comparison suite."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs") / "bending_ecology_step3b_v1",
    )
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--no-replay", action="store_true")
    args = parser.parse_args(argv)

    cfg = BendingEvolutionConfig(
        evolution_steps=args.steps,
        seeds=tuple(args.seeds),
        timeout_seconds=args.timeout,
    )
    summary = run_bending_evolution_suite(
        args.out_dir,
        config=cfg,
        verify_replay=not args.no_replay,
    )
    print(
        json.dumps(
            {
                "run_integrity_ok": summary["run_integrity_ok"],
                "hinges_exercised": summary["hinges_exercised"],
                "differentiation_exercised": summary["differentiation_exercised"],
                "comparison_valid": summary["comparison_valid"],
                "total_elapsed_seconds": round(summary["total_elapsed_seconds"], 2),
                "conditions": {
                    c: {
                        "survived": f"{a['survived_runs']}/{a['total_runs']}",
                        "mean_intake": round(a["mean_cumulative_intake"], 1),
                        "mean_hinge_iv": round(a["mean_hinge_intervals"], 1),
                        "mean_non_stem_iv": round(a["mean_non_stem_cell_intervals"], 1),
                        "mean_bend_cost": round(a["mean_total_bend_cost_paid"], 2),
                        "assay_max_net_rft": (
                            None
                            if a["assay_max_net_rft_disp"] is None
                            else round(a["assay_max_net_rft_disp"], 4)
                        ),
                    }
                    for c, a in summary["conditions"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
