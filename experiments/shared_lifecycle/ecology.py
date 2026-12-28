"""Finite shared-environment ecology experiments without external rank selection (P5-05)."""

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
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir, write_metrics_csv_npz
from simulation.cppn import (
    ConnectionGene,
    CPPNGenome,
    MutationConfig,
    NodeGene,
    StructuralMutationConfig,
)
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import InertialPhysicsConfig, PhysicsFailure
from simulation.shared_lifecycle import (
    BYPRODUCT_SENSING_INPUT_IDS,
    SENSING_INPUT_IDS,
    SIGNAL_INPUT_IDS,
    DeathConfig,
    EnergyCostConfig,
    LocalMatingConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)

METRIC_COLUMNS = (
    "control_interval",
    "time",
    "cells",
    "active_agents",
    "dead_agents",
    "total_agents",
    "occupied_tiles",
    "occupancy_ratio",
    "mean_cells_per_agent",
    "max_cells_per_agent",
    "profile0_cells",
    "profile1_cells",
    "agents_without_profile0",
    "birth_profile0_agents",
    "birth_profile1_agents",
    "total_resource",
    "cell_energy",
    "intake",
    "bond_energy_transferred",
    "regenerated",
    "maintenance_paid",
    "action_paid",
    "bud_cost_paid",
    "reproduce_cost_paid",
    "death_energy_lost",
    "corpse_energy_returned",
    "resource_diffused",
    "cumulative_intake",
    "cumulative_corpse_energy_returned",
    "cumulative_resource_diffused",
    "cumulative_agent_births",
    "cumulative_agent_deaths",
    "cumulative_buds",
    "cumulative_cell_deaths",
    "cumulative_birth_profile_mutations",
    "mean_hidden_nodes",
    "mean_connections",
    "cumulative_structural_mutations",
    "max_generation",
    "unique_genomes_alive",
    "mean_abs_contraction",
    "mean_cell_x",
    "mean_cell_y",
    "max_cell_x",
    "max_speed",
    "mean_fertility",
    "max_fertility",
    "min_fertility",
    "total_byproduct",
    "intake_a",
    "intake_b",
    "byproduct_excreted",
    "type0_agents",
    "type1_agents",
    "type0_cells",
    "type1_cells",
)


@dataclass(frozen=True)
class FiniteEcologyConfig:
    """Fixed budget and environment specification for P5-05 finite ecology runs."""

    control_steps: int = 200
    timeout_seconds: float = 120.0
    max_cells: int = 64
    initial_energy: float = 6.0
    energy_max: float = 8.0
    resource_width: int = 9
    resource_height: int = 9
    cell_size: float = 1.0
    capacity: float = 4.0
    regen_per_interval: float = 0.5
    max_intake_per_cell: float = 1.5
    initial_fill: float = 1.0
    max_age: int = 40
    cost_config: EnergyCostConfig = field(
        default_factory=lambda: EnergyCostConfig(
            maintenance_cost=0.4,
            contraction_cost_rate=0.2,
            bud_cost=1.0,
            reproduce_cost=2.0,
            reproduce_min_energy=4.0,
        )
    )
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.5, speed=0.8)
    )
    mutation_config: MutationConfig = field(
        default_factory=lambda: MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)
    )
    mutate_seeds: tuple[int, ...] = (0, 1, 2)
    random_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.control_steps, Integral)
            or isinstance(self.control_steps, bool)
            or not 1 <= self.control_steps <= 1000
        ):
            raise ValueError("control_steps must be an integer in [1, 1000]")
        if (
            not isinstance(self.timeout_seconds, Real)
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if (
            not isinstance(self.max_age, Integral)
            or isinstance(self.max_age, bool)
            or self.max_age < 1
        ):
            raise ValueError("max_age must be a positive integer")
        for name in ("mutate_seeds", "random_seeds"):
            seeds = getattr(self, name)
            if (
                not isinstance(seeds, tuple)
                or not seeds
                or any(
                    not isinstance(s, Integral) or isinstance(s, bool) or s < 0
                    for s in seeds
                )
                or len(set(seeds)) != len(seeds)
            ):
                raise ValueError(f"{name} must be a non-empty tuple of unique nonnegative ints")

    def make_resource_config(
        self, *, regen_per_interval: float | None = None
    ) -> ResourceGridConfig:
        regen = (
            self.regen_per_interval
            if regen_per_interval is None
            else float(regen_per_interval)
        )
        return ResourceGridConfig(
            width=self.resource_width,
            height=self.resource_height,
            cell_size=self.cell_size,
            capacity=self.capacity,
            regen_per_interval=regen,
            max_intake_per_cell=self.max_intake_per_cell,
            initial_fill=self.initial_fill,
        )


def minimal_reproducer_genome() -> CPPNGenome:
    """Hand-built 18->11 diagnostic founder capable of rotating offspring emission.

    Explicitly a mechanism/ecology founder (not evolved from scratch):
    - state[0..1] (nodes 18, 19) form a damped 2D oscillator driven by bias on state[0]
      so reproduce direction sweeps around the plane instead of colliding in one spot.
    - bud_gate (node 22) starts at 0.0 (off) with connections ready for mutation.
    - reproduce_gate (node 26) starts at 1.0 (on); offspring emission happens whenever
      local energy reaches reproduce_min_energy and space is available.
    """
    nodes = (
        NodeGene(18, "tanh", 0.5),       # state[0]
        NodeGene(19, "tanh", 0.0),       # state[1]
        NodeGene(20, "identity", 0.0),   # state[2]
        NodeGene(21, "identity", 0.0),   # state[3]
        NodeGene(22, "identity", 0.0),   # bud_gate (off initially)
        NodeGene(23, "identity", 0.0),   # bud_dx
        NodeGene(24, "identity", 0.0),   # bud_dy
        NodeGene(25, "tanh", 0.0),       # contraction
        NodeGene(26, "identity", 1.0),   # reproduce_gate (on)
        NodeGene(27, "identity", 0.05),  # reproduce_dx
        NodeGene(28, "identity", 0.05),  # reproduce_dy
    )
    connections = (
        # 2D state rotation on (state[0], state[1]) -> inputs 2 and 3
        ConnectionGene(2, 18, 0.6),
        ConnectionGene(3, 18, -0.9),
        ConnectionGene(2, 19, 0.9),
        ConnectionGene(3, 19, 0.6),
        # Bud direction and contraction wired to state for mutational accessibility
        ConnectionGene(2, 23, 0.5),
        ConnectionGene(3, 24, 0.5),
        ConnectionGene(2, 25, 0.2),
        # Reproduce direction driven by rotating state[0..1]
        ConnectionGene(2, 27, 1.0),
        ConnectionGene(3, 28, 1.0),
    )
    return CPPNGenome(18, 11, nodes, connections, tuple(range(18, 29)))


def random_lifecycle_genome(seed: int) -> CPPNGenome:
    """Deterministic random 18->8->11 CPPN matching Phase 2's random initialization."""
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))
    activations = ["tanh"] * 4 + ["sin"] * 2 + ["gaussian"] * 2 + ["identity"] * 11
    nodes = tuple(
        NodeGene(18 + i, activation, float(rng.uniform(-0.5, 0.5)))
        for i, activation in enumerate(activations)
    )
    connections = tuple(
        ConnectionGene(source, target, float(rng.uniform(-1.0, 1.0) / math.sqrt(n)))
        for targets, sources, n in (
            (range(18, 26), range(18), 18),
            (range(26, 37), range(18, 26), 8),
        )
        for target in targets
        for source in sources
    )
    return CPPNGenome(18, 11, nodes, connections, tuple(range(26, 37)))


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _git_provenance(root: Path) -> dict[str, object]:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"revision": rev, "dirty": bool(status), "status": status}


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        Path("simulation") / "shared_lifecycle.py",
        Path("simulation") / "bending_organism.py",
        Path("simulation") / "differentiated_organism.py",
        Path("simulation") / "interpreter.py",
        Path("simulation") / "cppn.py",
        Path("simulation") / "physics" / "inertial.py",
        Path("experiments") / "shared_lifecycle" / "ecology.py",
    )
    hashes = {}
    for rel in paths:
        content = (root / rel).read_bytes()
        hashes[str(rel)] = hashlib.sha256(content).hexdigest()
    return hashes


def _conservation_errors(world: SharedLifecycleWorld) -> tuple[float, float]:
    max_res_err = 0.0
    max_cell_err = 0.0
    bp_cfg = (
        None
        if world.resource_grid is None
        else world.resource_grid.config.byproduct
    )
    exc_frac = 0.0 if bp_cfg is None else float(bp_cfg.excretion_fraction)
    for entry in world.balance_history:
        corpse_ret = float(entry.get("corpse_energy_returned", 0.0))
        death_lost = float(entry["death_energy_lost"])
        if corpse_ret < -1e-12 or corpse_ret > death_lost + 1e-12:
            return float("inf"), float("inf")
        intake_total = float(entry["intake"])
        intake_a = float(entry.get("intake_a", intake_total))
        intake_b = float(entry.get("intake_b", 0.0))
        if abs((intake_a + intake_b) - intake_total) > 1e-12:
            return float("inf"), float("inf")
        bp_before = float(entry.get("byproduct_before", 0.0))
        bp_after = float(entry.get("byproduct_after", 0.0))
        bp_excreted = float(entry.get("byproduct_excreted", 0.0))
        bp_decayed = float(entry.get("byproduct_decayed", 0.0))
        type0_paid = float(
            entry.get(
                "type0_metabolic_paid",
                float(entry["maintenance_paid"]) + float(entry["action_paid"]),
            )
        )
        metabolic_paid = float(entry["maintenance_paid"]) + float(entry["action_paid"])
        if (
            bp_excreted < -1e-12
            or bp_excreted > exc_frac * type0_paid + 1e-12
            or metabolic_paid - bp_excreted < -1e-12
        ):
            return float("inf"), float("inf")
        res_err = abs(
            (entry["resource_after"] - entry["resource_before"])
            - (entry["regenerated"] - intake_a + corpse_ret)
        )
        bp_err = abs(
            (bp_after - bp_before) - (bp_excreted - intake_b - bp_decayed)
        )
        cell_err = abs(
            (entry["cell_energy_after"] - entry["cell_energy_before"])
            - (
                intake_total
                - entry["maintenance_paid"]
                - entry["action_paid"]
                - entry["bud_cost_paid"]
                - entry["reproduce_cost_paid"]
                - death_lost
            )
        )
        univ_before = (
            float(entry["resource_before"])
            + bp_before
            + float(entry["cell_energy_before"])
        )
        univ_after = (
            float(entry["resource_after"])
            + bp_after
            + float(entry["cell_energy_after"])
        )
        univ_sinks = (
            (metabolic_paid - bp_excreted)
            + float(entry["bud_cost_paid"])
            + float(entry["reproduce_cost_paid"])
            + (death_lost - corpse_ret)
            + bp_decayed
        )
        univ_err = abs((univ_after - univ_before) - (float(entry["regenerated"]) - univ_sinks))
        step_res_err = max(res_err, bp_err, univ_err)
        if not math.isfinite(step_res_err):
            return float("inf"), max_cell_err
        if not math.isfinite(cell_err):
            return max_res_err, float("inf")
        max_res_err = max(max_res_err, step_res_err)
        max_cell_err = max(max_cell_err, cell_err)

    cum = world.cumulative_balance
    cum_corpse = float(cum.get("corpse_energy_returned", 0.0))
    cum_intake = float(cum["intake"])
    cum_intake_a = float(cum.get("intake_a", cum_intake))
    cum_intake_b = float(cum.get("intake_b", 0.0))
    cum_bp_init = float(cum.get("initial_byproduct", 0.0))
    cum_bp_curr = float(cum.get("current_byproduct", 0.0))
    cum_bp_exc = float(cum.get("byproduct_excreted", 0.0))
    cum_bp_dec = float(cum.get("byproduct_decayed", 0.0))
    cum_res_err = abs(
        (cum["current_resource"] - cum["initial_resource"])
        - (cum["regenerated"] - cum_intake_a + cum_corpse)
    )
    cum_bp_err = abs(
        (cum_bp_curr - cum_bp_init) - (cum_bp_exc - cum_intake_b - cum_bp_dec)
    )
    cum_cell_err = abs(
        (cum["current_cell_energy"] - cum["initial_energy"])
        - (
            cum_intake
            - cum["maintenance_paid"]
            - cum["action_paid"]
            - cum["bud_cost_paid"]
            - cum["reproduce_cost_paid"]
            - cum["death_energy_lost"]
        )
    )
    cum_univ_before = (
        float(cum["initial_resource"]) + cum_bp_init + float(cum["initial_energy"])
    )
    cum_univ_after = (
        float(cum["current_resource"]) + cum_bp_curr + float(cum["current_cell_energy"])
    )
    cum_univ_sinks = (
        (float(cum["maintenance_paid"]) + float(cum["action_paid"]) - cum_bp_exc)
        + float(cum["bud_cost_paid"])
        + float(cum["reproduce_cost_paid"])
        + (float(cum["death_energy_lost"]) - cum_corpse)
        + cum_bp_dec
    )
    cum_univ_err = abs(
        (cum_univ_after - cum_univ_before)
        - (float(cum["regenerated"]) - cum_univ_sinks)
    )
    cum_env_err = max(cum_res_err, cum_bp_err, cum_univ_err)
    if not math.isfinite(cum_env_err):
        cum_env_err = float("inf")
    if not math.isfinite(cum_cell_err):
        cum_cell_err = float("inf")
    return max(max_res_err, cum_env_err), max(max_cell_err, cum_cell_err)


def _validate_control_budget(
    control_steps: int, max_control_intervals: int
) -> tuple[int, int]:
    if (
        not isinstance(control_steps, Integral)
        or isinstance(control_steps, bool)
        or int(control_steps) < 1
    ):
        raise ValueError("control_steps must be a positive integer")
    if (
        not isinstance(max_control_intervals, Integral)
        or isinstance(max_control_intervals, bool)
        or int(max_control_intervals) < 1
    ):
        raise ValueError("max_control_intervals must be a positive integer")
    steps_int = int(control_steps)
    limit_int = int(max_control_intervals)
    if steps_int > limit_int:
        raise ValueError(
            f"control_steps ({steps_int}) must be <= max_control_intervals ({limit_int})"
        )
    return steps_int, limit_int


def _execute_world(
    *,
    genome: CPPNGenome,
    seed: int,
    resource_config: ResourceGridConfig,
    cost_config: EnergyCostConfig,
    death_config: DeathConfig,
    separation_config: SeparationConfig,
    mutation_config: MutationConfig | None,
    initial_energy: float,
    energy_max: float,
    max_cells: int,
    control_steps: int,
    timeout_seconds: float,
    max_control_intervals: int = 1000,
    bond_energy_transfer_rate: float = 0.0,
    birth_profile: int | None = None,
    profile_one_reproduce_enabled: bool | None = None,
    birth_profile_mutation_prob: float = 0.0,
    structural_mutation_config: StructuralMutationConfig | None = None,
    environment_sensing: bool = False,
    zero_environment_inputs: bool = False,
    bond_signaling: bool = False,
    zero_bond_signals: bool = False,
    byproduct_sensing: bool = False,
    zero_byproduct_inputs: bool = False,
    physics_config: InertialPhysicsConfig | None = None,
    drive_off: bool = False,
    tissue_bending: bool = False,
    homogeneous_tissue: bool = False,
    axial_only: bool = False,
    second_genome: CPPNGenome | None = None,
    founder_positions: tuple[tuple[float, float], tuple[float, float]] | None = None,
    initial_metabolism_type: int = 0,
    second_metabolism_type: int | None = None,
    metabolism_mutation_prob: float = 0.0,
    interpreter_genome: InterpreterGenome | None = None,
    interpreter_slot_mutation_prob: float = 0.0,
    mating_config: LocalMatingConfig | None = None,
    initial_snapshot: dict | None = None,
) -> tuple[SharedLifecycleWorld, dict[str, list[float]], str, str | None, float]:
    steps_int, limit_int = _validate_control_budget(
        control_steps, max_control_intervals
    )
    if not isinstance(tissue_bending, bool):
        raise ValueError("tissue_bending must be a boolean")
    if profile_one_reproduce_enabled is None:
        resolved_profile_one_reproduce = not tissue_bending
    else:
        if not isinstance(profile_one_reproduce_enabled, bool):
            raise ValueError("profile_one_reproduce_enabled must be a boolean")
        resolved_profile_one_reproduce = profile_one_reproduce_enabled
    if tissue_bending and resolved_profile_one_reproduce:
        raise ValueError(
            "profile_one_reproduce_enabled must be False when tissue_bending=True"
        )
    if physics_config is not None and not isinstance(
        physics_config, InertialPhysicsConfig
    ):
        raise ValueError("physics_config must be an InertialPhysicsConfig or None")
    physics_dt = 0.01 if physics_config is None else physics_config.dt
    world = SharedLifecycleWorld(
        genome.copy() if second_genome is None else genome,
        second_genome=second_genome,
        founder_positions=founder_positions,
        seed=seed,
        physics_dt=physics_dt,
        physics_config=physics_config,
        drive_off=drive_off,
        tissue_bending=tissue_bending,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        birth_profile=birth_profile,
        profile_one_reproduce_enabled=resolved_profile_one_reproduce,
        birth_profile_mutation_prob=birth_profile_mutation_prob,
        structural_mutation_config=structural_mutation_config,
        environment_sensing=environment_sensing,
        zero_environment_inputs=zero_environment_inputs,
        bond_signaling=bond_signaling,
        zero_bond_signals=zero_bond_signals,
        byproduct_sensing=byproduct_sensing,
        zero_byproduct_inputs=zero_byproduct_inputs,
        initial_energy=initial_energy,
        energy_max=energy_max,
        max_cells=max_cells,
        max_control_intervals=limit_int,
        resource_config=resource_config,
        cost_config=cost_config,
        death_config=death_config,
        separation_config=separation_config,
        mutation_config=mutation_config,
        bond_energy_transfer_rate=bond_energy_transfer_rate,
        initial_metabolism_type=initial_metabolism_type,
        second_metabolism_type=second_metabolism_type,
        metabolism_mutation_prob=metabolism_mutation_prob,
        interpreter_genome=interpreter_genome,
        interpreter_slot_mutation_prob=interpreter_slot_mutation_prob,
        mating_config=mating_config,
    )
    series: dict[str, list[float]] = {col: [] for col in METRIC_COLUMNS}
    if tissue_bending:
        series["profile2_cells"] = []
        series["hinge_count"] = []
        series["hinge_agents"] = []
        series["mean_abs_applied_bend"] = []
        series["bend_cost_paid"] = []
    if initial_snapshot is not None:
        initial_snapshot.update(world.last_completed_snapshot)
    founders = tuple(world.agents) if second_genome is not None else ()
    if founders:
        series["shared_scarce_tiles"] = []
        for i in range(len(founders)):
            series[f"founder_{i}_agents"] = []
            series[f"founder_{i}_cells"] = []
    total_tiles = float(resource_config.width * resource_config.height)

    start_mono = time.monotonic()
    deadline = start_mono + float(timeout_seconds)
    status: Literal["completed", "failed"] = "completed"
    failure_reason: str | None = None

    event_cursor = 0
    cum_agent_births = 0
    cum_agent_deaths = 0
    cum_buds = 0
    cum_cell_deaths = 0
    cum_bp_mutations = 0
    cum_structural_mutations = 0

    try:
        for _ in range(steps_int):
            world.step(deadline=deadline)
            for ev in world.events[event_cursor:]:
                ev_type = ev["event"]
                if ev_type == "agent_birth" and ev.get("status") == "born":
                    cum_agent_births += 1
                    if ev.get("birth_profile_mutated"):
                        cum_bp_mutations += 1
                    srec = ev.get("structural_mutation")
                    if isinstance(srec, dict) and srec.get("applied"):
                        cum_structural_mutations += 1
                elif ev_type == "agent_death":
                    cum_agent_deaths += 1
                elif ev_type == "bud" and ev.get("status") == "born":
                    cum_buds += 1
                elif ev_type == "cell_death":
                    cum_cell_deaths += 1
            event_cursor = len(world.events)

            bal = world.balance_history[-1]
            cum = world.cumulative_balance
            occupied = {
                idx
                for c in world.cells
                if (idx := world.resource_grid.tile_index(c.position)) is not None
            }
            active_agents = len(world.agents)
            total_agents = len(world._agent_lineage)
            dead_agents = total_agents - active_agents
            max_gen = max(
                (entry["generation"] for entry in world._agent_lineage.values()),
                default=0,
            )
            unique_alive_hashes = {
                world._agent_lineage[aid]["genome_hash"] for aid in world.agents
            }

            series["control_interval"].append(float(bal["control_interval"]))
            series["time"].append(float(world.time * 0.1))
            series["cells"].append(float(len(world.cells)))
            series["active_agents"].append(float(active_agents))
            series["dead_agents"].append(float(dead_agents))
            series["total_agents"].append(float(total_agents))
            series["occupied_tiles"].append(float(len(occupied)))
            series["occupancy_ratio"].append(float(len(occupied) / total_tiles))
            series["mean_cells_per_agent"].append(
                float(len(world.cells) / active_agents) if active_agents else 0.0
            )
            series["max_cells_per_agent"].append(
                float(max((len(a.cells) for a in world.agents.values()), default=0))
            )
            series["profile0_cells"].append(
                float(sum(1 for c in world.cells if c.profile == 0))
            )
            series["profile1_cells"].append(
                float(sum(1 for c in world.cells if c.profile == 1))
            )
            series["agents_without_profile0"].append(
                float(
                    sum(
                        1
                        for a in world.agents.values()
                        if all(c.profile != 0 for c in a.cells)
                    )
                )
            )
            series["birth_profile0_agents"].append(
                float(sum(1 for a in world.agents.values() if a.birth_profile == 0))
            )
            series["birth_profile1_agents"].append(
                float(sum(1 for a in world.agents.values() if a.birth_profile == 1))
            )
            series["total_resource"].append(float(bal["resource_after"]))
            series["cell_energy"].append(float(bal["cell_energy_after"]))
            series["intake"].append(float(bal["intake"]))
            series["bond_energy_transferred"].append(
                float(bal["bond_energy_transferred"])
            )
            series["regenerated"].append(float(bal["regenerated"]))
            series["maintenance_paid"].append(float(bal["maintenance_paid"]))
            series["action_paid"].append(float(bal["action_paid"]))
            series["bud_cost_paid"].append(float(bal["bud_cost_paid"]))
            series["reproduce_cost_paid"].append(float(bal["reproduce_cost_paid"]))
            series["death_energy_lost"].append(float(bal["death_energy_lost"]))
            series["corpse_energy_returned"].append(
                float(bal.get("corpse_energy_returned", 0.0))
            )
            series["resource_diffused"].append(
                float(bal.get("resource_diffused", 0.0))
            )
            series["cumulative_intake"].append(float(cum["intake"]))
            series["cumulative_corpse_energy_returned"].append(
                float(cum.get("corpse_energy_returned", 0.0))
            )
            series["cumulative_resource_diffused"].append(
                float(cum.get("resource_diffused", 0.0))
            )
            series["cumulative_agent_births"].append(float(cum_agent_births))
            series["cumulative_agent_deaths"].append(float(cum_agent_deaths))
            series["cumulative_buds"].append(float(cum_buds))
            series["cumulative_cell_deaths"].append(float(cum_cell_deaths))
            series["cumulative_birth_profile_mutations"].append(
                float(cum_bp_mutations)
            )
            series["mean_hidden_nodes"].append(
                float(
                    sum(
                        len(a.genome.nodes) - a.genome.output_size
                        for a in world.agents.values()
                    )
                    / active_agents
                )
                if active_agents
                else 0.0
            )
            series["mean_connections"].append(
                float(
                    sum(len(a.genome.connections) for a in world.agents.values())
                    / active_agents
                )
                if active_agents
                else 0.0
            )
            series["cumulative_structural_mutations"].append(
                float(cum_structural_mutations)
            )
            series["max_generation"].append(float(max_gen))
            series["unique_genomes_alive"].append(float(len(unique_alive_hashes)))
            if world.cells:
                sum_abs_c = 0.0
                sum_x = 0.0
                sum_y = 0.0
                max_x = -math.inf
                for c in world.cells:
                    sum_abs_c += abs(float(world._applied_commands.get(c.id, 0.0)))
                    cx = float(c.position[0])
                    cy = float(c.position[1])
                    sum_x += cx
                    sum_y += cy
                    if cx > max_x:
                        max_x = cx
                n_cells_f = float(len(world.cells))
                series["mean_abs_contraction"].append(sum_abs_c / n_cells_f)
                series["mean_cell_x"].append(sum_x / n_cells_f)
                series["mean_cell_y"].append(sum_y / n_cells_f)
                series["max_cell_x"].append(max_x)
            else:
                series["mean_abs_contraction"].append(0.0)
                series["mean_cell_x"].append(0.0)
                series["mean_cell_y"].append(0.0)
                series["max_cell_x"].append(0.0)
            series["max_speed"].append(float(world._interval_diagnostics["max_speed"]))
            f_mean, f_min, f_max = world.resource_grid.fertility_stats()
            series["mean_fertility"].append(f_mean)
            series["max_fertility"].append(f_max)
            series["min_fertility"].append(f_min)
            series["total_byproduct"].append(float(bal.get("byproduct_after", 0.0)))
            series["intake_a"].append(float(bal.get("intake_a", bal["intake"])))
            series["intake_b"].append(float(bal.get("intake_b", 0.0)))
            series["byproduct_excreted"].append(
                float(bal.get("byproduct_excreted", 0.0))
            )
            series["type0_agents"].append(
                float(
                    sum(1 for a in world.agents.values() if a.metabolism_type == 0)
                )
            )
            series["type1_agents"].append(
                float(
                    sum(1 for a in world.agents.values() if a.metabolism_type == 1)
                )
            )
            series["type0_cells"].append(
                float(sum(1 for c in world.cells if c.metabolism_type == 0))
            )
            series["type1_cells"].append(
                float(sum(1 for c in world.cells if c.metabolism_type == 1))
            )
            if tissue_bending:
                series["profile2_cells"].append(
                    float(sum(1 for c in world.cells if c.profile == 2))
                )
                series["hinge_count"].append(float(world.last_physics_hinge_count))
                series["hinge_agents"].append(float(world.last_physics_hinge_agents))
                series["mean_abs_applied_bend"].append(
                    float(world.last_physics_mean_abs_bend)
                )
                series["bend_cost_paid"].append(
                    float(bal.get("bend_cost_paid", 0.0))
                )
            if founders:
                series["shared_scarce_tiles"].append(bal["shared_scarce_tiles"])
                roots = {
                    aid: world._agent_lineage[aid]["founder_agent_id"]
                    for aid in world.agents
                }
                for i, root in enumerate(founders):
                    series[f"founder_{i}_agents"].append(
                        sum(r == root for r in roots.values())
                    )
                    series[f"founder_{i}_cells"].append(
                        sum(roots[c.agent_id] == root for c in world.cells)
                    )
    except (PhysicsFailure, TimeoutError, ValueError, FloatingPointError, TypeError) as exc:
        status = "failed"
        failure_reason = (
            world.failure["reason"] if world.failure is not None else type(exc).__name__
        )

    elapsed = time.monotonic() - start_mono
    return world, series, status, failure_reason, elapsed


def run_single_ecology(
    *,
    condition: str,
    seed: int,
    genome: CPPNGenome,
    founder_kind: str,
    resource_config: ResourceGridConfig,
    cost_config: EnergyCostConfig,
    death_config: DeathConfig,
    separation_config: SeparationConfig,
    mutation_config: MutationConfig | None,
    initial_energy: float,
    energy_max: float,
    max_cells: int,
    control_steps: int,
    timeout_seconds: float,
    out_dir: Path,
    max_control_intervals: int = 1000,
    compact_events: bool = False,
    verify_replay: bool = False,
    bond_energy_transfer_rate: float = 0.0,
    birth_profile: int | None = None,
    profile_one_reproduce_enabled: bool | None = None,
    birth_profile_mutation_prob: float = 0.0,
    structural_mutation_config: StructuralMutationConfig | None = None,
    environment_sensing: bool = False,
    zero_environment_inputs: bool = False,
    bond_signaling: bool = False,
    zero_bond_signals: bool = False,
    byproduct_sensing: bool = False,
    zero_byproduct_inputs: bool = False,
    physics_config: InertialPhysicsConfig | None = None,
    drive_off: bool = False,
    tissue_bending: bool = False,
    homogeneous_tissue: bool = False,
    axial_only: bool = False,
    second_genome: CPPNGenome | None = None,
    founder_positions: tuple[tuple[float, float], tuple[float, float]] | None = None,
    initial_metabolism_type: int = 0,
    second_metabolism_type: int | None = None,
    metabolism_mutation_prob: float = 0.0,
    interpreter_genome: InterpreterGenome | None = None,
    interpreter_slot_mutation_prob: float = 0.0,
    mating_config: LocalMatingConfig | None = None,
    save_final_genomes: bool = False,
    purpose: str | None = None,
) -> dict:
    """Execute one finite-ecology run, save artifacts, and verify conservation & replay."""
    steps_int, limit_int = _validate_control_budget(
        control_steps, max_control_intervals
    )
    if not isinstance(compact_events, bool):
        raise ValueError("compact_events must be a boolean")
    if not isinstance(tissue_bending, bool):
        raise ValueError("tissue_bending must be a boolean")
    if profile_one_reproduce_enabled is None:
        resolved_profile_one_reproduce = not tissue_bending
    else:
        if not isinstance(profile_one_reproduce_enabled, bool):
            raise ValueError("profile_one_reproduce_enabled must be a boolean")
        resolved_profile_one_reproduce = profile_one_reproduce_enabled
    if tissue_bending and resolved_profile_one_reproduce:
        raise ValueError(
            "profile_one_reproduce_enabled must be False when tissue_bending=True"
        )
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty run output directory: {out_path}"
        )
    ensure_dir(out_path)
    exec_kwargs = {
        "genome": genome,
        "seed": seed,
        "resource_config": resource_config,
        "cost_config": cost_config,
        "death_config": death_config,
        "separation_config": separation_config,
        "mutation_config": mutation_config,
        "initial_energy": initial_energy,
        "energy_max": energy_max,
        "max_cells": max_cells,
        "control_steps": steps_int,
        "max_control_intervals": limit_int,
        "timeout_seconds": timeout_seconds,
        "bond_energy_transfer_rate": bond_energy_transfer_rate,
        "birth_profile": birth_profile,
        "profile_one_reproduce_enabled": resolved_profile_one_reproduce,
        "birth_profile_mutation_prob": birth_profile_mutation_prob,
        "structural_mutation_config": structural_mutation_config,
        "environment_sensing": environment_sensing,
        "zero_environment_inputs": zero_environment_inputs,
        "bond_signaling": bond_signaling,
        "zero_bond_signals": zero_bond_signals,
        "byproduct_sensing": byproduct_sensing,
        "zero_byproduct_inputs": zero_byproduct_inputs,
        "physics_config": physics_config,
        "drive_off": drive_off,
        "tissue_bending": tissue_bending,
        "homogeneous_tissue": homogeneous_tissue,
        "axial_only": axial_only,
        "second_genome": second_genome,
        "founder_positions": founder_positions,
        "initial_metabolism_type": initial_metabolism_type,
        "second_metabolism_type": second_metabolism_type,
        "metabolism_mutation_prob": metabolism_mutation_prob,
        "interpreter_genome": interpreter_genome,
        "interpreter_slot_mutation_prob": interpreter_slot_mutation_prob,
        "mating_config": mating_config,
    }
    world, series, status, failure_reason, elapsed = _execute_world(**exec_kwargs)

    # Persist artifacts before post-run assertions so failure diagnostics are never lost.
    lineage = world.agent_lineage
    arrays = {col: np.asarray(vals, dtype=float) for col, vals in series.items()}
    write_metrics_csv_npz(out_path, arrays, header=tuple(series.keys()))
    if compact_events:
        lifecycle_events = [
            ev
            for ev in world.events
            if not (
                ev.get("event") in ("bud", "agent_birth")
                and ev.get("status") in ("reserved", "rejected")
            )
        ]
        _write_json(out_path / "events_lifecycle.json", lifecycle_events)
        event_counts = Counter(
            (
                str(ev.get("event", "")),
                None if ev.get("status") is None else str(ev.get("status")),
                None if ev.get("reason") is None else str(ev.get("reason")),
            )
            for ev in world.events
        )
        events_summary = {
            "compact_events": True,
            "events_file": "events_lifecycle.json",
            "total_events": len(world.events),
            "lifecycle_events": len(lifecycle_events),
            "counts": [
                {
                    "event": ev_name,
                    "status": status_val,
                    "reason": reason_val,
                    "count": int(cnt),
                }
                for (ev_name, status_val, reason_val), cnt in sorted(
                    event_counts.items(),
                    key=lambda item: (
                        item[0][0],
                        item[0][1] is not None,
                        item[0][1] or "",
                        item[0][2] is not None,
                        item[0][2] or "",
                    ),
                )
            ],
        }
        _write_json(out_path / "events_summary.json", events_summary)
    else:
        _write_json(out_path / "events.json", world.events)
    _write_json(out_path / "lineage.json", lineage)
    final_snap = world.snapshot()
    _write_json(out_path / "final_snapshot.json", final_snap)
    if save_final_genomes:
        final_genomes_payload = []
        for agent in sorted(world.agents.values(), key=lambda a: a.agent_order):
            row: dict[str, object] = {
                "id": agent.id,
                "agent_order": int(agent.agent_order),
                "generation": int(agent.generation),
                "metabolism_type": int(agent.metabolism_type),
                "cell_count": len(agent.cells),
                "genome_hash": world._agent_lineage[agent.id]["genome_hash"],
                "genome": agent.genome.to_dict(),
            }
            if agent.interpreter_genome is not None:
                row["interpreter_genome"] = agent.interpreter_genome.to_dict()
                row["interpreter_differing_loci"] = int(
                    agent.interpreter_genome.differing_loci_from_default()
                )
            if mating_config is not None:
                assert agent.neat_genome is not None
                row["neat_genome"] = agent.neat_genome.to_dict()
            final_genomes_payload.append(row)
        _write_json(out_path / "final_genomes.json", final_genomes_payload)
    if world.failure is not None:
        _write_json(out_path / "failure.json", world.failure)

    root = Path(__file__).resolve().parents[2]
    metadata = {
        "condition": condition,
        "seed": int(seed),
        "founder_kind": founder_kind,
        "founder_genome": genome.to_dict(),
        "second_genome": None if second_genome is None else second_genome.to_dict(),
        "founder_positions": (
            None
            if founder_positions is None
            else [list(p) for p in founder_positions]
        ),
        "resource_config": asdict(resource_config),
        "cost_config": asdict(cost_config),
        "death_config": asdict(death_config),
        "separation_config": asdict(separation_config),
        "mutation_config": None if mutation_config is None else asdict(mutation_config),
        "structural_mutation_config": (
            None
            if structural_mutation_config is None
            else asdict(structural_mutation_config)
        ),
        "bond_energy_transfer_rate": float(bond_energy_transfer_rate),
        "birth_profile": birth_profile,
        "profile_one_reproduce_enabled": bool(resolved_profile_one_reproduce),
        "birth_profile_mutation_prob": float(birth_profile_mutation_prob),
        "initial_metabolism_type": int(initial_metabolism_type),
        "second_metabolism_type": (
            None if second_metabolism_type is None else int(second_metabolism_type)
        ),
        "metabolism_mutation_prob": float(metabolism_mutation_prob),
        "environment_sensing": bool(environment_sensing),
        "zero_environment_inputs": bool(zero_environment_inputs),
        "bond_signaling": bool(bond_signaling),
        "zero_bond_signals": bool(zero_bond_signals),
        "physics_config": asdict(world.physics_solver.config),
        "drive_off": bool(drive_off),
        "tissue_bending": bool(tissue_bending),
        "homogeneous_tissue": bool(homogeneous_tissue),
        "axial_only": bool(axial_only),
        "initial_energy": float(initial_energy),
        "energy_max": float(energy_max),
        "max_cells": int(max_cells),
        "control_steps": int(control_steps),
        "timeout_seconds": float(timeout_seconds),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "command": sys.argv,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "purpose": (
            purpose
            if purpose is not None
            else (
                "P5-05 finite shared-environment ecology without external rank selection; "
                "mechanism/ecology evaluation, not proof of de-novo evolution or OEE"
            )
        ),
    }
    if world.root_agent.interpreter_genome is not None:
        metadata["interpreter_genome"] = (
            None if interpreter_genome is None else interpreter_genome.to_dict()
        )
        metadata["interpreter_slot_mutation_prob"] = float(
            interpreter_slot_mutation_prob
        )
    if limit_int != 1000:
        metadata["max_control_intervals"] = limit_int
    if compact_events:
        metadata["compact_events"] = True
    if byproduct_sensing:
        metadata["byproduct_sensing"] = True
        metadata["zero_byproduct_inputs"] = bool(zero_byproduct_inputs)
    if mating_config is not None:
        metadata["mating_config"] = mating_config.to_dict()
    _write_json(out_path / "metadata.json", metadata)

    max_res_err, max_cell_err = _conservation_errors(world)
    if (
        not math.isfinite(max_res_err)
        or not math.isfinite(max_cell_err)
        or max_res_err > 1e-8
        or max_cell_err > 1e-8
    ):
        raise RuntimeError(
            f"conservation error exceeded tolerance: resource={max_res_err}, cell={max_cell_err}"
        )

    # Wall-clock timeout is a non-deterministic operational interruption; do not
    # misclassify it as a determinism mismatch by replaying against it.
    replay_exact_match: bool | None = None
    replay_elapsed: float | None = None
    if verify_replay and failure_reason != "timeout":
        replay_world, _, replay_status, replay_reason, replay_elapsed_raw = (
            _execute_world(**exec_kwargs)
        )
        replay_elapsed = float(replay_elapsed_raw)
        if replay_reason == "timeout":
            replay_exact_match = None
        else:
            replay_exact_match = (
                replay_status == status
                and replay_reason == failure_reason
                and replay_world.events == world.events
                and replay_world.balance_history == world.balance_history
                and replay_world.agent_lineage == world.agent_lineage
                and replay_world.snapshot() == world.snapshot()
                and (
                    mating_config is None
                    or (
                        replay_world.innovation_tracker is not None
                        and world.innovation_tracker is not None
                        and replay_world.innovation_tracker.to_dict()
                        == world.innovation_tracker.to_dict()
                    )
                )
            )
            if not replay_exact_match:
                raise RuntimeError(
                    f"independent replay mismatch for condition={condition} seed={seed}"
                )

    # Compute post-initial-energy reproduction counts, including births in a partially
    # executed failing interval via live cumulative totals as fallback.
    cum = world.cumulative_balance
    cum_intake_by_interval: dict[int, float] = {}
    cum_spent_by_interval: dict[int, float] = {}
    running_intake = 0.0
    running_spent = 0.0
    for entry in world.balance_history:
        running_intake += float(entry["intake"])
        running_spent += (
            float(entry["maintenance_paid"])
            + float(entry["action_paid"])
            + float(entry["bud_cost_paid"])
            + float(entry["reproduce_cost_paid"])
            + float(entry["death_energy_lost"])
        )
        interval_id = int(entry["control_interval"])
        cum_intake_by_interval[interval_id] = running_intake
        cum_spent_by_interval[interval_id] = running_spent

    live_cum_intake = float(cum["intake"])
    live_cum_spent = (
        float(cum["maintenance_paid"])
        + float(cum["action_paid"])
        + float(cum["bud_cost_paid"])
        + float(cum["reproduce_cost_paid"])
        + float(cum["death_energy_lost"])
    )

    agent_birth_events = [
        e for e in world.events if e["event"] == "agent_birth" and e["status"] == "born"
    ]
    cell_profile_by_id: dict[str, int] = {"cell-000000": 0}
    if second_genome is not None:
        cell_profile_by_id["cell-000001"] = 0
    profile1_agent_births = 0
    non_stem_agent_births = 0
    for ev in world.events:
        if ev["event"] == "bud" and ev.get("status") == "born":
            cell_profile_by_id[ev["child_cell_id"]] = int(ev["child_profile"])
        elif ev["event"] == "agent_birth" and ev.get("status") == "born":
            parent_prof = cell_profile_by_id.get(ev["parent_cell_id"], 0)
            if parent_prof == 1:
                profile1_agent_births += 1
            if parent_prof != 0:
                non_stem_agent_births += 1
            cell_profile_by_id[ev["child_cell_id"]] = int(ev["child_profile"])
    if not resolved_profile_one_reproduce and profile1_agent_births > 0:
        raise RuntimeError(
            f"unexpected Profile 1 agent_birth ({profile1_agent_births}) while reproduce disabled"
        )
    if tissue_bending and non_stem_agent_births > 0:
        raise RuntimeError(
            f"unexpected non-stem agent_birth ({non_stem_agent_births}) in tissue_bending mode"
        )
    total_initial_energy = float(cum["initial_energy"])
    post_initial_births = sum(
        1
        for e in agent_birth_events
        if cum_intake_by_interval.get(int(e["control_interval"]), live_cum_intake)
        > total_initial_energy
    )
    post_initial_gen2plus_births = sum(
        1
        for e in agent_birth_events
        if int(e["generation"]) >= 2
        and cum_intake_by_interval.get(int(e["control_interval"]), live_cum_intake)
        > total_initial_energy
    )
    post_initial_spent_births = sum(
        1
        for e in agent_birth_events
        if cum_intake_by_interval.get(int(e["control_interval"]), live_cum_intake)
        > total_initial_energy
        and cum_spent_by_interval.get(int(e["control_interval"]), live_cum_spent)
        > total_initial_energy
    )

    alive_ids = set(world.agents)
    unique_total = len({e["genome_hash"] for e in lineage})
    unique_final = len({e["genome_hash"] for e in lineage if e["id"] in alive_ids})
    total_mutations = sum(int(e["mutation_count"]) for e in lineage)

    # Independent 3-way cross-check between lineage parent/child birth_profile diffs,
    # agent_birth event flags, and the incremental per-step metric counter.
    lineage_by_id = {e["id"]: e for e in lineage}
    lineage_flipped_ids: set[str] = set()
    bp_0_to_1 = 0
    bp_1_to_0 = 0
    for entry in lineage:
        parent_id = entry["parent_agent_id"]
        if parent_id is None:
            continue
        parent_bp = int(lineage_by_id[parent_id]["birth_profile"])
        child_bp = int(entry["birth_profile"])
        if child_bp != parent_bp:
            lineage_flipped_ids.add(entry["id"])
            if parent_bp == 0 and child_bp == 1:
                bp_0_to_1 += 1
            elif parent_bp == 1 and child_bp == 0:
                bp_1_to_0 += 1
    event_flipped_ids = {
        e["child_agent_id"]
        for e in agent_birth_events
        if e.get("birth_profile_mutated")
    }
    if lineage_flipped_ids != event_flipped_ids:
        raise RuntimeError(
            f"birth_profile mutation mismatch between lineage ({len(lineage_flipped_ids)}) "
            f"and agent_birth events ({len(event_flipped_ids)})"
        )
    series_bp_mutations = (
        int(series["cumulative_birth_profile_mutations"][-1])
        if series["cumulative_birth_profile_mutations"]
        else 0
    )
    if status == "completed" and series_bp_mutations != len(lineage_flipped_ids):
        raise RuntimeError(
            f"cumulative_birth_profile_mutations ({series_bp_mutations}) disagrees with "
            f"lineage flips ({len(lineage_flipped_ids)})"
        )

    # Independent 3-way cross-check for structural mutations: lineage graph-size
    # deltas (skipping founders) vs agent_birth structural_mutation records vs series.
    # Under mating_config, compare against post-crossover pre_mutation_* counts so
    # sexual recombination changes are decoupled from structural mutation deltas.
    lineage_struct_ops: dict[str, str] = {}
    if mating_config is None:
        for entry in lineage:
            parent_id = entry["parent_agent_id"]
            if parent_id is None:
                continue
            parent_entry = lineage_by_id[parent_id]
            dh = int(entry["hidden_nodes"]) - int(parent_entry["hidden_nodes"])
            dc = int(entry["connection_count"]) - int(parent_entry["connection_count"])
            if (dh, dc) == (1, 1):
                lineage_struct_ops[entry["id"]] = "split"
            elif (dh, dc) == (0, 1):
                lineage_struct_ops[entry["id"]] = "add"
            elif (dh, dc) == (0, 0):
                continue
            else:
                raise RuntimeError(
                    f"unexpected structural graph delta ({dh}, {dc}) for agent {entry['id']}"
                )
    else:
        birth_event_by_child = {e["child_agent_id"]: e for e in agent_birth_events}
        lineage_mated_ids = {e["id"] for e in lineage if e.get("mated")}
        event_mated_ids = {
            e["child_agent_id"] for e in agent_birth_events if e.get("mated")
        }
        if lineage_mated_ids != event_mated_ids:
            raise RuntimeError(
                f"mating flag mismatch between lineage ({len(lineage_mated_ids)}) "
                f"and agent_birth events ({len(event_mated_ids)})"
            )
        for entry in lineage:
            if int(entry["connection_count"]) != int(entry["enabled_connection_count"]):
                raise RuntimeError(
                    f"connection_count ({entry['connection_count']}) disagrees with "
                    f"enabled_connection_count ({entry['enabled_connection_count']}) "
                    f"for agent {entry['id']}"
                )
            parent_id = entry["parent_agent_id"]
            if parent_id is None:
                continue
            ev = birth_event_by_child.get(entry["id"])
            if ev is None:
                raise RuntimeError(
                    f"missing agent_birth event for lineage entry {entry['id']}"
                )
            pre_h = int(ev["pre_mutation_hidden"])
            pre_c = int(ev["pre_mutation_enabled_connections"])
            if not ev.get("mated"):
                parent_entry = lineage_by_id[parent_id]
                if pre_h != int(parent_entry["hidden_nodes"]) or pre_c != int(
                    parent_entry["connection_count"]
                ):
                    raise RuntimeError(
                        f"asexual NEAT pre_mutation counts ({pre_h}, {pre_c}) disagree "
                        f"with parent lineage ({parent_entry['hidden_nodes']}, "
                        f"{parent_entry['connection_count']}) for agent {entry['id']}"
                    )
            dh = int(entry["hidden_nodes"]) - pre_h
            dc = int(entry["connection_count"]) - pre_c
            if (dh, dc) == (1, 1):
                lineage_struct_ops[entry["id"]] = "split"
            elif (dh, dc) == (0, 1):
                lineage_struct_ops[entry["id"]] = "add"
            elif (dh, dc) == (0, 0):
                continue
            else:
                raise RuntimeError(
                    f"unexpected post-crossover structural graph delta ({dh}, {dc}) "
                    f"for agent {entry['id']}"
                )
    event_struct_ops = {
        e["child_agent_id"]: str(e["structural_mutation"]["operation"])
        for e in agent_birth_events
        if isinstance(e.get("structural_mutation"), dict)
        and e["structural_mutation"].get("applied")
    }
    if lineage_struct_ops != event_struct_ops:
        raise RuntimeError(
            f"structural mutation mismatch between lineage ({len(lineage_struct_ops)}) "
            f"and agent_birth events ({len(event_struct_ops)})"
        )
    series_struct_mutations = (
        int(series["cumulative_structural_mutations"][-1])
        if series["cumulative_structural_mutations"]
        else 0
    )
    if status == "completed" and series_struct_mutations != len(lineage_struct_ops):
        raise RuntimeError(
            f"cumulative_structural_mutations ({series_struct_mutations}) disagrees with "
            f"lineage structural ops ({len(lineage_struct_ops)})"
        )
    structural_splits_applied = sum(
        1 for op in lineage_struct_ops.values() if op == "split"
    )
    structural_adds_applied = sum(
        1 for op in lineage_struct_ops.values() if op == "add"
    )
    structural_attempts_blocked = sum(
        1
        for e in agent_birth_events
        if isinstance(e.get("structural_mutation"), dict)
        and e["structural_mutation"].get("reason") is not None
    )
    final_hidden_counts = [
        len(a.genome.nodes) - a.genome.output_size for a in world.agents.values()
    ]
    final_conn_counts = [len(a.genome.connections) for a in world.agents.values()]
    cell_count_hist = Counter(len(a.cells) for a in world.agents.values())
    final_cells_per_agent_histogram = {
        str(k): int(cell_count_hist[k]) for k in sorted(cell_count_hist)
    }
    max_cells_per_agent_obs = int(max(series["max_cells_per_agent"], default=0.0))

    final_bp0_agents = sum(1 for a in world.agents.values() if a.birth_profile == 0)
    final_bp1_agents = sum(1 for a in world.agents.values() if a.birth_profile == 1)
    bp1_birth_intervals = [
        int(e["birth_control_interval"])
        for e in lineage
        if int(e["birth_profile"]) == 1
    ]
    first_bp1_birth_interval = (
        min(bp1_birth_intervals) if bp1_birth_intervals else None
    )

    event_corpse_sum = sum(
        float(e.get("corpse_energy_returned", 0.0))
        for e in world.events
        if e["event"] == "cell_death"
    )
    cum_corpse_returned = float(cum.get("corpse_energy_returned", 0.0))
    if abs(event_corpse_sum - cum_corpse_returned) > 1e-8:
        raise RuntimeError(
            f"cell_death corpse_energy_returned sum ({event_corpse_sum}) disagrees "
            f"with cumulative balance ({cum_corpse_returned})"
        )
    cum_death_lost = float(cum["death_energy_lost"])
    cum_corpse_dissipated = max(0.0, cum_death_lost - cum_corpse_returned)

    # Sensing-edge stats are strictly gated on environment_sensing=True so 18-input
    # genomes (where node IDs 18..21 are output nodes) never record false positives.
    if environment_sensing:
        sensing_edge_counts = [
            sum(1 for e in a.genome.connections if e.source in SENSING_INPUT_IDS)
            for a in world.agents.values()
        ]
        final_sensing_edge_agents = sum(1 for c in sensing_edge_counts if c > 0)
        final_mean_sensing_edges = (
            float(sum(sensing_edge_counts) / len(sensing_edge_counts))
            if sensing_edge_counts
            else 0.0
        )
        total_sensing_edge_births = sum(
            1
            for ev in agent_birth_events
            if isinstance(ev.get("structural_mutation"), dict)
            and ev["structural_mutation"].get("applied")
            and ev["structural_mutation"].get("operation") == "add"
            and isinstance(ev["structural_mutation"].get("change"), dict)
            and ev["structural_mutation"]["change"].get("source") in SENSING_INPUT_IDS
        )
    else:
        final_sensing_edge_agents = 0
        final_mean_sensing_edges = 0.0
        total_sensing_edge_births = 0

    # Signaling-edge stats are strictly gated on bond_signaling=True so 22-input
    # genomes (where node IDs 22..25 are state[0..3] outputs) never record false positives.
    if bond_signaling:
        signaling_edge_counts = [
            sum(1 for e in a.genome.connections if e.source in SIGNAL_INPUT_IDS)
            for a in world.agents.values()
        ]
        final_signaling_edge_agents = sum(1 for c in signaling_edge_counts if c > 0)
        final_mean_signaling_edges = (
            float(sum(signaling_edge_counts) / len(signaling_edge_counts))
            if signaling_edge_counts
            else 0.0
        )
        total_signaling_edge_births = sum(
            1
            for ev in agent_birth_events
            if isinstance(ev.get("structural_mutation"), dict)
            and ev["structural_mutation"].get("applied")
            and ev["structural_mutation"].get("operation") == "add"
            and isinstance(ev["structural_mutation"].get("change"), dict)
            and ev["structural_mutation"]["change"].get("source") in SIGNAL_INPUT_IDS
        )
    else:
        final_signaling_edge_agents = 0
        final_mean_signaling_edges = 0.0
        total_signaling_edge_births = 0

    extinction_interval: int | None = None
    for idx, count in enumerate(series["cells"]):
        if count == 0.0:
            extinction_interval = int(series["control_interval"][idx])
            break

    alive_step_indices = [
        idx for idx, count in enumerate(series["cells"]) if count > 0.0
    ]
    max_cell_x_observed = (
        float(max(series["max_cell_x"][idx] for idx in alive_step_indices))
        if alive_step_indices
        else 0.0
    )
    mean_abs_contraction_over_run = (
        float(
            sum(series["mean_abs_contraction"][idx] for idx in alive_step_indices)
            / len(alive_step_indices)
        )
        if alive_step_indices
        else 0.0
    )
    final_com_x = (
        float(sum(float(c.position[0]) for c in world.cells) / len(world.cells))
        if world.cells
        else 0.0
    )
    final_com_y = (
        float(sum(float(c.position[1]) for c in world.cells) / len(world.cells))
        if world.cells
        else 0.0
    )
    max_speed_observed = float(max(series["max_speed"], default=0.0))
    soil_fertility_enabled = resource_config.soil_fertility is not None
    final_f_mean, final_f_min, final_f_max = world.resource_grid.fertility_stats()
    peak_max_fertility_observed = float(
        max(series["max_fertility"], default=final_f_max)
    )
    lowest_min_fertility_observed = float(
        min(series["min_fertility"], default=final_f_min)
    )

    # Cross-check metabolism_type mutations between lineage diffs and agent_birth events.
    meta_flipped_ids: set[str] = set()
    meta_0_to_1 = 0
    meta_1_to_0 = 0
    for entry in lineage:
        parent_id = entry["parent_agent_id"]
        if parent_id is None:
            continue
        parent_mt = int(lineage_by_id[parent_id].get("metabolism_type", 0))
        child_mt = int(entry.get("metabolism_type", 0))
        if child_mt != parent_mt:
            meta_flipped_ids.add(entry["id"])
            if parent_mt == 0 and child_mt == 1:
                meta_0_to_1 += 1
            elif parent_mt == 1 and child_mt == 0:
                meta_1_to_0 += 1
    event_meta_flipped_ids = {
        e["child_agent_id"]
        for e in agent_birth_events
        if e.get("metabolism_mutated")
    }
    if meta_flipped_ids != event_meta_flipped_ids:
        raise RuntimeError(
            f"metabolism_type mutation mismatch between lineage ({len(meta_flipped_ids)}) "
            f"and agent_birth events ({len(event_meta_flipped_ids)})"
        )
    final_type0_agents = sum(
        1 for a in world.agents.values() if a.metabolism_type == 0
    )
    final_type1_agents = sum(
        1 for a in world.agents.values() if a.metabolism_type == 1
    )
    final_type0_cells = sum(1 for c in world.cells if c.metabolism_type == 0)
    final_type1_cells = sum(1 for c in world.cells if c.metabolism_type == 1)
    type1_births = sum(
        1
        for e in agent_birth_events
        if int(e.get("child_metabolism_type", 0)) == 1
    )
    type1_parent_births = sum(
        1
        for e in agent_birth_events
        if int(lineage_by_id[e["parent_agent_id"]].get("metabolism_type", 0)) == 1
        and int(e.get("child_metabolism_type", 0)) == 1
    )
    coexistence_intervals = sum(
        1
        for t0, t1 in zip(series["type0_agents"], series["type1_agents"])
        if t0 >= 1.0 and t1 >= 1.0
    )
    final_coexistence = bool(final_type0_agents >= 1 and final_type1_agents >= 1)
    byproduct_enabled = resource_config.byproduct is not None

    summary = {
        "condition": condition,
        "seed": int(seed),
        "founder_kind": founder_kind,
        "status": status,
        "failure_reason": failure_reason,
        "completed_intervals": int(world.time),
        "extinct": bool(world.extinct),
        "extinction_interval": extinction_interval,
        "agent_births": len(agent_birth_events),
        "agent_deaths": sum(1 for e in world.events if e["event"] == "agent_death"),
        "buds": sum(
            1 for e in world.events if e["event"] == "bud" and e["status"] == "born"
        ),
        "cell_deaths": sum(1 for e in world.events if e["event"] == "cell_death"),
        "max_generation": max((int(e["generation"]) for e in lineage), default=0),
        "max_cells_observed": int(max(series["cells"], default=0.0)),
        "max_active_agents_observed": int(max(series["active_agents"], default=0.0)),
        "max_cells_per_agent_observed": int(
            max(series["max_cells_per_agent"], default=0.0)
        ),
        "mean_cells_per_agent_final": float(
            series["mean_cells_per_agent"][-1]
            if series["mean_cells_per_agent"]
            else 0.0
        ),
        "max_occupancy_ratio": float(max(series["occupancy_ratio"], default=0.0)),
        "final_cells": int(len(world.cells)),
        "final_active_agents": int(len(world.agents)),
        "final_profile0_cells": int(sum(1 for c in world.cells if c.profile == 0)),
        "final_profile1_cells": int(sum(1 for c in world.cells if c.profile == 1)),
        "final_agents_without_profile0": int(
            sum(1 for a in world.agents.values() if all(c.profile != 0 for c in a.cells))
        ),
        "max_agents_without_profile0": int(
            max(series["agents_without_profile0"], default=0.0)
        ),
        "profile1_agent_births": int(profile1_agent_births),
        "birth_profile": birth_profile,
        "profile_one_reproduce_enabled": bool(resolved_profile_one_reproduce),
        "birth_profile_mutation_prob": float(birth_profile_mutation_prob),
        "birth_profile_mutations_total": int(len(lineage_flipped_ids)),
        "birth_profile_0_to_1": int(bp_0_to_1),
        "birth_profile_1_to_0": int(bp_1_to_0),
        "final_bp0_agents": int(final_bp0_agents),
        "final_bp1_agents": int(final_bp1_agents),
        "final_bp1_agent_fraction": (
            float(final_bp1_agents / len(world.agents)) if world.agents else 0.0
        ),
        "first_bp1_birth_interval": first_bp1_birth_interval,
        "structural_mutation_config": (
            None
            if structural_mutation_config is None
            else asdict(structural_mutation_config)
        ),
        "structural_mutations_total": int(len(lineage_struct_ops)),
        "structural_splits_applied": int(structural_splits_applied),
        "structural_adds_applied": int(structural_adds_applied),
        "structural_attempts_blocked": int(structural_attempts_blocked),
        "max_hidden_nodes_observed": max(
            (int(e["hidden_nodes"]) for e in lineage), default=0
        ),
        "max_connections_observed": max(
            (int(e["connection_count"]) for e in lineage), default=0
        ),
        "final_mean_hidden_nodes": (
            float(sum(final_hidden_counts) / len(final_hidden_counts))
            if final_hidden_counts
            else 0.0
        ),
        "final_mean_connections": (
            float(sum(final_conn_counts) / len(final_conn_counts))
            if final_conn_counts
            else 0.0
        ),
        "final_max_hidden_nodes": max(final_hidden_counts, default=0),
        "final_max_connections": max(final_conn_counts, default=0),
        "final_cells_per_agent_histogram": final_cells_per_agent_histogram,
        "final_multicellular_agents": sum(
            v for k, v in final_cells_per_agent_histogram.items() if int(k) >= 2
        ),
        "final_three_plus_cell_agents": sum(
            v for k, v in final_cells_per_agent_histogram.items() if int(k) >= 3
        ),
        "observed_three_plus_cell_agent": max_cells_per_agent_obs >= 3,
        "environment_sensing": bool(environment_sensing),
        "zero_environment_inputs": bool(zero_environment_inputs),
        "bond_signaling": bool(bond_signaling),
        "zero_bond_signals": bool(zero_bond_signals),
        "physics_config": asdict(world.physics_solver.config),
        "drive_off": bool(drive_off),
        "final_com_x": final_com_x,
        "final_com_y": final_com_y,
        "max_cell_x_observed": max_cell_x_observed,
        "max_speed_observed": max_speed_observed,
        "mean_abs_contraction_over_run": mean_abs_contraction_over_run,
        "final_sensing_edge_agents": int(final_sensing_edge_agents),
        "final_mean_sensing_edges": float(final_mean_sensing_edges),
        "total_sensing_edge_births": int(total_sensing_edge_births),
        "final_signaling_edge_agents": int(final_signaling_edge_agents),
        "final_mean_signaling_edges": float(final_mean_signaling_edges),
        "total_signaling_edge_births": int(total_signaling_edge_births),
        "initial_energy": float(initial_energy),
        "bond_energy_transfer_rate": float(bond_energy_transfer_rate),
        "cumulative_intake": float(cum["intake"]),
        "cumulative_bond_energy_transferred": float(cum["bond_energy_transferred"]),
        "cumulative_regenerated": float(cum["regenerated"]),
        "diffusion_rate": float(resource_config.diffusion_rate),
        "cumulative_resource_diffused": float(cum.get("resource_diffused", 0.0)),
        "soil_fertility_enabled": bool(soil_fertility_enabled),
        "final_mean_fertility": float(final_f_mean),
        "final_max_fertility": float(final_f_max),
        "final_min_fertility": float(final_f_min),
        "peak_max_fertility_observed": peak_max_fertility_observed,
        "lowest_min_fertility_observed": lowest_min_fertility_observed,
        "byproduct_enabled": bool(byproduct_enabled),
        "initial_metabolism_type": int(initial_metabolism_type),
        "second_metabolism_type": (
            None if second_metabolism_type is None else int(second_metabolism_type)
        ),
        "metabolism_mutation_prob": float(metabolism_mutation_prob),
        "metabolism_mutations_total": int(len(meta_flipped_ids)),
        "metabolism_0_to_1": int(meta_0_to_1),
        "metabolism_1_to_0": int(meta_1_to_0),
        "type1_births": int(type1_births),
        "type1_parent_births": int(type1_parent_births),
        "final_type0_agents": int(final_type0_agents),
        "final_type1_agents": int(final_type1_agents),
        "final_type0_cells": int(final_type0_cells),
        "final_type1_cells": int(final_type1_cells),
        "max_type1_agents_observed": int(max(series["type1_agents"], default=0.0)),
        "max_type1_cells_observed": int(max(series["type1_cells"], default=0.0)),
        "coexistence_intervals": int(coexistence_intervals),
        "final_coexistence": final_coexistence,
        "cumulative_intake_a": float(cum.get("intake_a", cum["intake"])),
        "cumulative_intake_b": float(cum.get("intake_b", 0.0)),
        "cumulative_byproduct_excreted": float(cum.get("byproduct_excreted", 0.0)),
        "cumulative_byproduct_diffused": float(cum.get("byproduct_diffused", 0.0)),
        "cumulative_byproduct_decayed": float(cum.get("byproduct_decayed", 0.0)),
        "final_total_byproduct": float(world.resource_grid.total_byproduct),
        "cumulative_maintenance_paid": float(cum["maintenance_paid"]),
        "cumulative_action_paid": float(cum["action_paid"]),
        "cumulative_bud_cost_paid": float(cum["bud_cost_paid"]),
        "cumulative_reproduce_cost_paid": float(cum["reproduce_cost_paid"]),
        "cumulative_death_energy_lost": cum_death_lost,
        "corpse_return_fraction": float(death_config.corpse_return_fraction),
        "cumulative_corpse_energy_returned": cum_corpse_returned,
        "cumulative_corpse_energy_dissipated": cum_corpse_dissipated,
        "corpse_return_efficiency": (
            float(cum_corpse_returned / cum_death_lost) if cum_death_lost > 0.0 else 0.0
        ),
        "intake_to_initial_energy_ratio": float(
            cum["intake"] / total_initial_energy
        ),
        "post_initial_energy_agent_births": int(post_initial_births),
        "post_initial_energy_gen2plus_births": int(post_initial_gen2plus_births),
        "post_initial_energy_spent_agent_births": int(post_initial_spent_births),
        "unique_genome_hashes_total": int(unique_total),
        "unique_genome_hashes_final": int(unique_final),
        "total_mutations_recorded": int(total_mutations),
        "max_resource_conservation_error": float(max_res_err),
        "max_cell_energy_conservation_error": float(max_cell_err),
        "replay_exact_match": replay_exact_match,
        "replay_elapsed_seconds": replay_elapsed,
        "elapsed_seconds": float(elapsed),
        "out_dir": str(out_path),
    }
    if tissue_bending:
        hinge_vals = series["hinge_count"]
        bend_vals = series["mean_abs_applied_bend"]
        hinge_intervals = sum(1 for h in hinge_vals if h >= 1.0)
        active_bends = [b for h, b in zip(hinge_vals, bend_vals) if h >= 1.0]
        summary.update(
            {
                "tissue_bending": True,
                "homogeneous_tissue": bool(homogeneous_tissue),
                "axial_only": bool(axial_only),
                "final_profile2_cells": int(
                    sum(1 for c in world.cells if c.profile == 2)
                ),
                "max_profile2_cells": int(max(series["profile2_cells"], default=0.0)),
                "final_hinges": int(len(world.physics_solver.hinges)),
                "max_hinges": int(max(hinge_vals, default=0.0)),
                "hinge_intervals": int(hinge_intervals),
                "mean_abs_applied_bend": (
                    float(sum(active_bends) / len(active_bends))
                    if active_bends
                    else 0.0
                ),
                "total_bend_cost_paid": float(cum.get("bend_cost_paid", 0.0)),
                "non_stem_agent_births": int(non_stem_agent_births),
                "multicellular3_intervals": int(
                    sum(1 for m in series["max_cells_per_agent"] if m >= 3.0)
                ),
                "non_stem_cell_intervals": int(
                    sum(
                        1
                        for p1, p2 in zip(
                            series["profile1_cells"], series["profile2_cells"]
                        )
                        if (p1 + p2) >= 1.0
                    )
                ),
            }
        )
    if world.root_agent.interpreter_genome is not None:
        event_interp_muts = sum(
            int(e.get("interpreter_mutation_count", 0)) for e in agent_birth_events
        )
        lineage_interp_muts = sum(
            int(e.get("interpreter_mutation_count", 0)) for e in lineage
        )
        if event_interp_muts != lineage_interp_muts:
            raise RuntimeError(
                f"interpreter mutation count mismatch between events ({event_interp_muts}) "
                f"and lineage ({lineage_interp_muts})"
            )
        unique_interp_total = len({e["interpreter_hash"] for e in lineage})
        unique_interp_final = len(
            {e["interpreter_hash"] for e in lineage if e["id"] in alive_ids}
        )
        final_diff_loci = [
            int(a.interpreter_genome.differing_loci_from_default())
            for a in world.agents.values()
            if a.interpreter_genome is not None
        ]
        summary.update(
            {
                "interpreter_slot_mutation_prob": float(
                    interpreter_slot_mutation_prob
                ),
                "interpreter_mutations_total": int(lineage_interp_muts),
                "unique_interpreter_hashes_total": int(unique_interp_total),
                "unique_interpreter_hashes_final": int(unique_interp_final),
                "final_mean_interpreter_differing_loci": (
                    float(sum(final_diff_loci) / len(final_diff_loci))
                    if final_diff_loci
                    else 0.0
                ),
                "final_max_interpreter_differing_loci": max(
                    final_diff_loci, default=0
                ),
                "final_mutated_interpreter_agents": sum(
                    1 for d in final_diff_loci if d > 0
                ),
            }
        )
    if byproduct_sensing:
        byproduct_edge_counts = [
            sum(
                1
                for e in a.genome.connections
                if e.source in BYPRODUCT_SENSING_INPUT_IDS
            )
            for a in world.agents.values()
        ]
        summary.update(
            {
                "byproduct_sensing": True,
                "zero_byproduct_inputs": bool(zero_byproduct_inputs),
                "final_byproduct_edge_agents": sum(
                    1 for c in byproduct_edge_counts if c > 0
                ),
                "final_mean_byproduct_edges": (
                    float(sum(byproduct_edge_counts) / len(byproduct_edge_counts))
                    if byproduct_edge_counts
                    else 0.0
                ),
                "total_byproduct_edge_births": sum(
                    1
                    for ev in agent_birth_events
                    if isinstance(ev.get("structural_mutation"), dict)
                    and ev["structural_mutation"].get("applied")
                    and ev["structural_mutation"].get("operation") == "add"
                    and isinstance(ev["structural_mutation"].get("change"), dict)
                    and ev["structural_mutation"]["change"].get("source")
                    in BYPRODUCT_SENSING_INPUT_IDS
                ),
            }
        )
    if mating_config is not None:
        assert world.innovation_tracker is not None
        total_births = len(agent_birth_events)
        mated_birth_events = [e for e in agent_birth_events if e.get("mated")]
        sexual_births = len(mated_birth_events)
        asexual_births = total_births - sexual_births
        heterozygous_sexual_births = sum(
            1 for e in mated_birth_events if e.get("heterozygous_mating")
        )
        mean_partner_compat: float | None = (
            None
            if sexual_births == 0
            else float(
                sum(float(e["partner_compatibility_distance"]) for e in mated_birth_events)
                / sexual_births
            )
        )
        mean_nonshared_edges: float | None = (
            None
            if sexual_births == 0
            else float(
                sum(int(e["nonshared_edges_inherited"]) for e in mated_birth_events)
                / sexual_births
            )
        )
        incompatible_mating_skips_total = sum(
            int(e.get("incompatible_mating_skips", 0)) for e in agent_birth_events
        )
        skipped_cycle_total = sum(
            len(e["crossover"]["skipped_cycle_innovations"])
            for e in mated_birth_events
            if isinstance(e.get("crossover"), dict)
        )
        skipped_limit_total = sum(
            len(e["crossover"]["skipped_limit_innovations"])
            for e in mated_birth_events
            if isinstance(e.get("crossover"), dict)
        )
        summary.update(
            {
                "mating_radius": float(mating_config.mating_radius),
                "sexual_births": int(sexual_births),
                "asexual_births": int(asexual_births),
                "mating_rate": (
                    None if total_births == 0 else float(sexual_births / total_births)
                ),
                "heterozygous_sexual_births": int(heterozygous_sexual_births),
                "mean_partner_compatibility_distance": mean_partner_compat,
                "mean_nonshared_edges_inherited": mean_nonshared_edges,
                "incompatible_mating_skips": int(incompatible_mating_skips_total),
                "total_innovations": int(world.innovation_tracker.next_innovation),
                "max_total_connections_observed": max(
                    (int(e["total_connection_count"]) for e in lineage), default=0
                ),
                "skipped_cycle_innovations_total": int(skipped_cycle_total),
                "skipped_limit_innovations_total": int(skipped_limit_total),
            }
        )
    return summary


def _plot_comparison(out_dir: Path, run_records: list[dict]) -> Path:
    """Plot time-series comparison across all main P5-05 founder runs (all seeds)."""
    condition_styles = {
        "regen_starve_clone": ("starve + clone", "#1f77b4", "-"),
        "regen_starve_mutate": ("starve + mutate", "#ff7f0e", "--"),
        "regen_aged_clone": ("max_age + clone", "#2ca02c", "-"),
        "regen_aged_mutate": ("max_age + mutate", "#d62728", "--"),
        "no_regen_control": ("no_regen control", "#7f7f7f", "-."),
    }

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 10.5), sharex=True)
    seen_counts: dict[str, int] = {}
    for rec in run_records:
        cond = rec["condition"]
        if cond not in condition_styles:
            continue
        npz_path = Path(rec["out_dir"]) / "metrics.npz"
        if not npz_path.is_file():
            continue
        data = np.load(npz_path)
        t = data["control_interval"]
        if len(t) == 0:
            continue
        base_label, color, style = condition_styles[cond]
        idx = seen_counts.get(cond, 0)
        seen_counts[cond] = idx + 1
        alpha = max(0.45, 1.0 - 0.22 * idx)
        suffix = f" (s{rec['seed']})" if "mutate" in cond else ""
        if rec["extinct"]:
            suffix += f" [ext t={rec['extinction_interval']}]"
        label = f"{base_label}{suffix}"
        axes[0].plot(
            t, data["active_agents"], label=label, color=color, linestyle=style, alpha=alpha
        )
        axes[1].plot(
            t,
            data["cumulative_agent_births"],
            label=label,
            color=color,
            linestyle=style,
            alpha=alpha,
        )
        axes[1].plot(
            t,
            data["cumulative_agent_deaths"],
            color=color,
            linestyle=":",
            alpha=0.45 * alpha,
        )
        axes[2].plot(
            t, data["total_resource"], label=label, color=color, linestyle=style, alpha=alpha
        )

    axes[0].set_ylabel("Active Agents")
    axes[0].set_title("P5-05 Finite Ecology Comparison (All Main Seeds, No External Selection)")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", fontsize=7.5, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Cumulative Births / Deaths")
    axes[1].text(
        0.01,
        0.90,
        "Solid/dashed/dash-dot: agent_birth; faint dotted: agent_death",
        transform=axes[1].transAxes,
        fontsize=8,
    )
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel("Total Grid Resource")
    axes[2].set_xlabel("Control Interval")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "ecology_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _plot_final_spatial(out_dir: Path, run_records: list[dict]) -> Path:
    """Plot final resource grid heatmap and surviving cells (including off-grid cells)."""
    by_cond: dict[str, list[dict]] = {}
    for rec in run_records:
        by_cond.setdefault(rec["condition"], []).append(rec)

    panel_specs = [
        ("regen_starve_clone", "starve + clone"),
        ("regen_aged_clone", "max_age + clone"),
        ("regen_aged_mutate", "max_age + mutate"),
        ("no_regen_control", "no_regen control"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, (cond, title) in zip(axes.ravel(), panel_specs):
        cond_runs = by_cond.get(cond, [])
        if not cond_runs:
            ax.set_visible(False)
            continue
        rec = cond_runs[0]
        snap = json.loads(
            (Path(rec["out_dir"]) / "final_snapshot.json").read_text(encoding="utf-8")
        )
        res = snap["resources"]
        amounts = np.asarray(res["amounts"], dtype=float)
        ox, oy = float(res["origin"][0]), float(res["origin"][1])
        cs = float(res["cell_size"])
        x_max = ox + res["width"] * cs
        y_max = oy + res["height"] * cs
        extent = [ox, x_max, oy, y_max]
        ax.imshow(
            amounts,
            origin="lower",
            extent=extent,
            vmin=0.0,
            vmax=max(float(res["capacity"]), 1e-6),
            cmap="YlGn",
        )
        # Draw resource grid boundary explicitly so off-grid cells remain clearly visible.
        ax.plot(
            [ox, x_max, x_max, ox, ox],
            [oy, oy, y_max, y_max, oy],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )

        gen_by_agent = {entry["id"]: entry["generation"] for entry in snap["agent_lineage"]}
        cells = snap["cells"]
        off_grid = 0
        xlim_lo, xlim_hi = ox, x_max
        ylim_lo, ylim_hi = oy, y_max
        if cells:
            xs = [float(c["position"][0]) for c in cells]
            ys = [float(c["position"][1]) for c in cells]
            for x, y in zip(xs, ys):
                if not (ox <= x < x_max and oy <= y < y_max):
                    off_grid += 1
            xlim_lo = min(xlim_lo, min(xs) - 0.5)
            xlim_hi = max(xlim_hi, max(xs) + 0.5)
            ylim_lo = min(ylim_lo, min(ys) - 0.5)
            ylim_hi = max(ylim_hi, max(ys) + 0.5)
            gens = [gen_by_agent.get(c["agent_id"], 0) for c in cells]
            pos_by_id = {c["id"]: c["position"] for c in cells}
            for first, second in snap["bonds"]:
                p1, p2 = pos_by_id[first], pos_by_id[second]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", linewidth=1.0, zorder=2)
            sc = ax.scatter(
                xs,
                ys,
                c=gens,
                cmap="viridis",
                s=45,
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Generation")
        else:
            ax.text(
                0.5,
                0.5,
                "EXTINCT",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="crimson",
            )

        seed_note = f" (s{rec['seed']})" if len(cond_runs) > 1 else ""
        survival_note = ""
        if len(cond_runs) > 1:
            survived = sum(1 for r in cond_runs if not r["extinct"])
            survival_note = f"; survived={survived}/{len(cond_runs)} seeds"
        off_grid_note = f", off_grid={off_grid}" if off_grid else ""
        ax.set_title(
            f"{title}{seed_note}{survival_note}\n"
            f"(cells={rec['final_cells']}{off_grid_note}, agents={rec['final_active_agents']}, max_gen={rec['max_generation']})",
            fontsize=8.5,
        )
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_aspect("equal")

    fig.suptitle("P5-05 Final Spatial Resource & Agent Distribution", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "final_spatial_snapshots.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_finite_ecology_suite(
    out_dir: str | Path,
    *,
    config: FiniteEcologyConfig | None = None,
) -> dict:
    """Run all P5-05 conditions, verify independent replays, and save summary + plots."""
    cfg = FiniteEcologyConfig() if config is None else config
    root_out = Path(out_dir)
    if root_out.exists() and any(root_out.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty experiment directory: {root_out}"
        )
    ensure_dir(root_out)

    founder = minimal_reproducer_genome()
    runs: list[dict] = []

    schedule = [
        (
            "regen_starve_clone",
            0,
            founder,
            "minimal_reproducer",
            cfg.make_resource_config(regen_per_interval=cfg.regen_per_interval),
            DeathConfig(kill_at_zero_energy=True, max_age=None),
            None,
            True,
        ),
        *[
            (
                "regen_starve_mutate",
                seed,
                founder,
                "minimal_reproducer",
                cfg.make_resource_config(regen_per_interval=cfg.regen_per_interval),
                DeathConfig(kill_at_zero_energy=True, max_age=None),
                cfg.mutation_config,
                True,
            )
            for seed in cfg.mutate_seeds
        ],
        (
            "regen_aged_clone",
            0,
            founder,
            "minimal_reproducer",
            cfg.make_resource_config(regen_per_interval=cfg.regen_per_interval),
            DeathConfig(kill_at_zero_energy=True, max_age=cfg.max_age),
            None,
            True,
        ),
        *[
            (
                "regen_aged_mutate",
                seed,
                founder,
                "minimal_reproducer",
                cfg.make_resource_config(regen_per_interval=cfg.regen_per_interval),
                DeathConfig(kill_at_zero_energy=True, max_age=cfg.max_age),
                cfg.mutation_config,
                True,
            )
            for seed in cfg.mutate_seeds
        ],
        (
            "no_regen_control",
            0,
            founder,
            "minimal_reproducer",
            cfg.make_resource_config(regen_per_interval=0.0),
            DeathConfig(kill_at_zero_energy=True, max_age=cfg.max_age),
            None,
            True,
        ),
        *[
            (
                "random_diagnostic",
                seed,
                random_lifecycle_genome(seed),
                f"random_18_8_11_seed_{seed}",
                cfg.make_resource_config(regen_per_interval=cfg.regen_per_interval),
                DeathConfig(kill_at_zero_energy=True, max_age=cfg.max_age),
                cfg.mutation_config,
                False,
            )
            for seed in cfg.random_seeds
        ],
    ]

    for (
        condition,
        seed,
        genome,
        founder_kind,
        res_cfg,
        death_cfg,
        mut_cfg,
        verify_replay,
    ) in schedule:
        run_dir = root_out / f"{condition}_seed{seed}"
        record = run_single_ecology(
            condition=condition,
            seed=seed,
            genome=genome,
            founder_kind=founder_kind,
            resource_config=res_cfg,
            cost_config=cfg.cost_config,
            death_config=death_cfg,
            separation_config=cfg.separation_config,
            mutation_config=mut_cfg,
            initial_energy=cfg.initial_energy,
            energy_max=cfg.energy_max,
            max_cells=cfg.max_cells,
            control_steps=cfg.control_steps,
            timeout_seconds=cfg.timeout_seconds,
            out_dir=run_dir,
            verify_replay=verify_replay,
        )
        runs.append(record)

    comparison_plot = _plot_comparison(root_out, runs)
    spatial_plot = _plot_final_spatial(root_out, runs)

    replayed = [r for r in runs if r["replay_exact_match"] is not None]
    failed_runs = [r for r in runs if r["status"] != "completed"]
    timeout_runs = [r for r in failed_runs if r["failure_reason"] == "timeout"]
    summary = {
        "experiment": "p5_05_finite_ecology",
        "config": asdict(cfg),
        "all_completed": len(failed_runs) == 0,
        "failed_run_count": len(failed_runs),
        "timeout_run_count": len(timeout_runs),
        "all_replays_matched": all(r["replay_exact_match"] is True for r in replayed),
        "replayed_run_count": len(replayed),
        "plots": {
            "ecology_comparison": str(comparison_plot),
            "final_spatial_snapshots": str(spatial_plot),
        },
        "runs": runs,
    }
    _write_json(root_out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the P5-05 finite shared-environment ecology suite."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory (must not exist with existing files).",
    )
    parser.add_argument(
        "--control-steps",
        type=int,
        default=200,
        help="Control intervals per run (default: 200).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="Operational wall-clock timeout per run (default: 120.0).",
    )
    args = parser.parse_args(argv)
    cfg = FiniteEcologyConfig(
        control_steps=args.control_steps,
        timeout_seconds=args.timeout_seconds,
    )
    summary = run_finite_ecology_suite(args.out_dir, config=cfg)
    print(
        f"Finished {len(summary['runs'])} runs "
        f"(failed={summary['failed_run_count']}, timeouts={summary['timeout_run_count']}, "
        f"all_replays_matched={summary['all_replays_matched']}) -> {args.out_dir}"
    )
    return 0 if summary["all_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
