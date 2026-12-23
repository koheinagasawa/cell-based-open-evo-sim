"""Step 3-D: 4-cell bending founder in a grazing-depletion movement-pressure ecology.

Tests whether a 4-cell 2-hinge initially unwired bending founder (`bend=0`,
`profile_logits=0`, `contraction=0`) evolves genuine RFT bending propulsion when placed
in a static Central Refuge + Grazing Meadow environment where local grazing depletes
tiles below maintenance and only RFT swimming unlocks sustained meadow foraging.

Zero changes to `simulation/` or existing harnesses:
- Runs ecology via `experiments.shared_lifecycle.ecology.run_single_ecology`.
- Runs all isolated tank assays (founder, reference swimmers, and deduplicated surviving
  `(genome_hash, interpreter_hash)` pairs) exclusively through
  `experiments.shared_lifecycle.interpreter_ecology_evolution.run_paired_interpreter_ablation`.
- Performs a deterministic post-run observation replay per completed run to compute
  exact per-agent 2-hinge prevalence (active & topological) and exact 3-way
  `ResourceGrid.tile_index(cell.position)` spatial occupancy (`refuge`, `meadow`,
  `out_of_grid`), verified for bit-exact `final_snapshot.json` and `events.json` parity.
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

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.common.metrics import ensure_dir
from experiments.shared_lifecycle.bending_ecology import bending_swimmer_forager_genome
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _write_json,
    run_single_ecology,
)
from experiments.shared_lifecycle.interpreter_ecology_evolution import (
    InterpreterEvolutionConfig,
    _aggregate_ablation_records,
    _source_hashes as _step3c_source_hashes,
    audit_interpreted_wiring,
    run_paired_interpreter_ablation,
)
from simulation.cppn import CPPNGenome, ConnectionGene, NodeGene
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import PhysicsFailure
from simulation.shared_lifecycle import (
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)

_CONSERVATION_TOL = 1e-9
_ANALYTICAL_DRIFT_TOL = 1e-12
_DEFAULT_INTERP_15 = InterpreterGenome.default(raw_size=15, include_reproduce=True)


@dataclass(frozen=True)
class Step3DCondition:
    name: str
    cppn_mutation: bool
    interpreter_mutation: bool
    axial_only: bool
    label: str
    color: str


STEP3D_CONDITIONS: tuple[Step3DCondition, ...] = (
    Step3DCondition(
        name="four_cell_coevolution",
        cppn_mutation=True,
        interpreter_mutation=True,
        axial_only=False,
        label="Coevolution\n(CPPN+Interp, RFT)",
        color="#1f77b4",
    ),
    Step3DCondition(
        name="four_cell_fixed_interpreter",
        cppn_mutation=True,
        interpreter_mutation=False,
        axial_only=False,
        label="Fixed Interp\n(CPPN only, RFT)",
        color="#ff7f0e",
    ),
    Step3DCondition(
        name="four_cell_axial_only",
        cppn_mutation=True,
        interpreter_mutation=True,
        axial_only=True,
        label="Axial Only\n(CPPN+Interp, No RFT)",
        color="#7f7f7f",
    ),
)


def refuge_bounds(
    *, width: int, height: int, refuge_size: int
) -> tuple[int, int, int, int]:
    """Return inclusive-exclusive `(y0, y1, x0, x1)` tile indices for the central refuge."""
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 1:
        raise ValueError("width must be a positive integer")
    if not isinstance(height, Integral) or isinstance(height, bool) or height < 1:
        raise ValueError("height must be a positive integer")
    if (
        not isinstance(refuge_size, Integral)
        or isinstance(refuge_size, bool)
        or not 1 <= int(refuge_size) <= min(int(width), int(height))
    ):
        raise ValueError("refuge_size must be an integer in [1, min(width, height)]")
    w = int(width)
    h = int(height)
    r = int(refuge_size)
    y0 = (h - r) // 2
    x0 = (w - r) // 2
    return (y0, y0 + r, x0, x0 + r)


def is_refuge_tile(
    iy: int,
    ix: int,
    *,
    width: int = 16,
    height: int = 16,
    refuge_size: int = 6,
) -> bool:
    """Return True iff grid tile `(iy, ix)` lies inside the central refuge."""
    y0, y1, x0, x1 = refuge_bounds(width=width, height=height, refuge_size=refuge_size)
    return y0 <= int(iy) < y1 and x0 <= int(ix) < x1


def make_refuge_grazing_regen_map(
    *,
    width: int = 16,
    height: int = 16,
    refuge_size: int = 6,
    refuge_regen: float = 0.85,
    meadow_regen: float = 0.25,
) -> tuple[tuple[float, ...], ...]:
    """Build static `(height, width)` regeneration map: central refuge + grazing meadow."""
    y0, y1, x0, x1 = refuge_bounds(width=width, height=height, refuge_size=refuge_size)
    return tuple(
        tuple(
            float(refuge_regen) if (y0 <= iy < y1 and x0 <= ix < x1) else float(meadow_regen)
            for ix in range(int(width))
        )
        for iy in range(int(height))
    )


def minimal_four_cell_bending_founder_genome() -> CPPNGenome:
    """Minimal 22->15 CPPN developing an unwired 4-cell 2-hinge all-stem chain.

    Develops in 2 intervals from a single stem seed at `(0, 0)` into the straight 4-cell
    2-hinge chain `(-2, 0) - (-1, 0) - (0, 0) - (+1, 0)` with:
    - Slow mechanically matched 2D state oscillator on `(state[0], state[1])` (`omega=0.25`, `gain=1.60`)
    - Rotating reproduction direction (`reproduce_gate` bias `1.0`, `reproduce_dx/dy` driven by oscillator)
    - Zero incoming connections and zero bias on `bend` (node 36), `contraction` (node 29),
      and `child_profile_logits` (nodes 33..35).
    """
    nodes = (
        NodeGene(22, "tanh", 0.05),      # state[0]
        NodeGene(23, "tanh", 0.0),       # state[1]
        NodeGene(24, "identity", 0.0),   # state[2]
        NodeGene(25, "identity", 0.0),   # state[3]
        NodeGene(26, "identity", 0.0),   # bud_gate
        NodeGene(27, "identity", 0.0),   # bud_dx
        NodeGene(28, "identity", 0.0),   # bud_dy
        NodeGene(29, "tanh", 0.0),       # contraction (0 incoming, 0 bias)
        NodeGene(30, "identity", 1.0),   # reproduce_gate (> 0.5)
        NodeGene(31, "identity", 0.05),  # reproduce_dx
        NodeGene(32, "identity", 0.05),  # reproduce_dy
        NodeGene(33, "identity", 0.0),   # profile_logit[0] stem (0 incoming, 0 bias)
        NodeGene(34, "identity", 0.0),   # profile_logit[1] muscle (0 incoming, 0 bias)
        NodeGene(35, "identity", 0.0),   # profile_logit[2] skeleton (0 incoming, 0 bias)
        NodeGene(36, "tanh", 0.0),       # bend (0 incoming, 0 bias)
        NodeGene(37, "gaussian", 0.0),   # h_at_0 = exp(-(3*dev_x)^2)
        NodeGene(38, "gaussian", 3.0),   # h_at_m1 = exp(-(3*dev_x + 3)^2)
        NodeGene(39, "tanh", -7.5),      # h_zero_m0 = tanh(5*h_at_0 + 5*mask[0] - 7.5)
    )
    connections = (
        # Slow 2D state oscillator (omega=0.25, gain=1.60 -> c=1.55, s=0.40)
        ConnectionGene(2, 22, 1.55),
        ConnectionGene(3, 22, -0.40),
        ConnectionGene(2, 23, 0.40),
        ConnectionGene(3, 23, 1.55),
        # Exact 4-cell 2-hinge straight-chain development
        ConnectionGene(0, 37, 3.0),
        ConnectionGene(0, 38, 3.0),
        ConnectionGene(37, 39, 5.0),
        ConnectionGene(14, 39, 5.0),
        ConnectionGene(37, 26, 1.0),
        ConnectionGene(38, 26, 1.0),
        ConnectionGene(15, 26, -1.0),
        ConnectionGene(39, 27, 1.0),
        # Rotating reproduction direction
        ConnectionGene(2, 31, 1.0),
        ConnectionGene(3, 32, 1.0),
    )
    return CPPNGenome(22, 15, nodes, connections, tuple(range(22, 37)))


def make_reproducing_four_cell_swimmer_reference(*, all_stem: bool) -> CPPNGenome:
    """Derive a reproducing 4-cell 2-hinge reference swimmer from `bending_swimmer_forager_genome`.

    Adds rotating reproduction (`node 30` bias `1.0`, `nodes 31,32` bias `0.05`,
    `2->31: 1.0`, `3->32: 1.0`). When `all_stem=True`, removes only profile-differentiation
    connections `(38->34)` and `(39->35)` and zeroes biases on `nodes 33..35` so all 4
    cells remain stem (`profile=0`) while preserving normal 3-tissue world rules.
    """
    base = bending_swimmer_forager_genome()
    new_nodes: list[NodeGene] = []
    for n in base.nodes:
        if n.id == 30:
            new_nodes.append(NodeGene(n.id, n.activation, 1.0))
        elif n.id in (31, 32):
            new_nodes.append(NodeGene(n.id, n.activation, 0.05))
        elif all_stem and n.id in (33, 34, 35):
            new_nodes.append(NodeGene(n.id, n.activation, 0.0))
        else:
            new_nodes.append(n)

    new_conns: list[ConnectionGene] = []
    for c in base.connections:
        if all_stem and (c.source, c.target) in ((38, 34), (39, 35)):
            continue
        new_conns.append(c)
    new_conns.append(ConnectionGene(2, 31, 1.0))
    new_conns.append(ConnectionGene(3, 32, 1.0))

    return CPPNGenome(
        input_size=base.input_size,
        output_size=base.output_size,
        nodes=tuple(new_nodes),
        connections=tuple(new_conns),
        output_ids=base.output_ids,
    )


@dataclass(frozen=True)
class FourCellGrazingConfig(InterpreterEvolutionConfig):
    """Fixed budgets and grazing-depletion ecology parameters for Step 3-D.

    Overrides Step 3-C defaults only for the static Central Refuge + Grazing Meadow
    environment, 4-cell population budget, lower bend cost, and `slot_mutation_prob=0.01`.
    Inherited `switch_interval` is unused because `make_evo_resource_config()` uses a
    static `regen_map` (`regen_maps=None`, `regen_switch_interval=None`).
    """

    evolution_steps: int = 1000
    seeds: tuple[int, ...] = tuple(range(10))
    reference_seeds: tuple[int, ...] = tuple(range(5))
    timeout_seconds: float = 180.0
    max_cells: int = 80
    evo_width: int = 16
    evo_height: int = 16
    evo_cell_size: float = 0.5
    refuge_size: int = 6
    evo_rich_regen: float = 0.85
    evo_poor_regen: float = 0.25
    evo_capacity: float = 3.0
    evo_diffusion_rate: float = 0.0
    evo_max_age: int = 120
    evo_maintenance_cost: float = 0.35
    evo_bend_cost_rate: float = 0.02
    separation_config: SeparationConfig = field(
        default_factory=lambda: SeparationConfig(distance=1.0, speed=0.0)
    )
    interpreter_slot_mutation_prob: float = 0.01

    def __post_init__(self) -> None:
        super().__post_init__()
        refuge_bounds(
            width=self.evo_width,
            height=self.evo_height,
            refuge_size=self.refuge_size,
        )
        if not self.reference_seeds or any(
            not isinstance(s, Integral) or isinstance(s, bool) or s < 0
            for s in self.reference_seeds
        ):
            raise ValueError(
                "reference_seeds must be a non-empty tuple of nonnegative integers"
            )
        if len(set(self.reference_seeds)) != len(self.reference_seeds):
            raise ValueError("reference_seeds must not contain duplicates")

    def make_evo_resource_config(self) -> ResourceGridConfig:
        regen_map = make_refuge_grazing_regen_map(
            width=self.evo_width,
            height=self.evo_height,
            refuge_size=self.refuge_size,
            refuge_regen=self.evo_rich_regen,
            meadow_regen=self.evo_poor_regen,
        )
        return ResourceGridConfig(
            width=self.evo_width,
            height=self.evo_height,
            cell_size=self.evo_cell_size,
            capacity=self.evo_capacity,
            regen_per_interval=float(self.evo_poor_regen),
            max_intake_per_cell=self.evo_max_intake,
            initial_fill=self.evo_initial_fill,
            regen_map=regen_map,
            regen_maps=None,
            regen_switch_interval=None,
            diffusion_rate=self.evo_diffusion_rate,
        )


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_step3c_source_hashes(root))
    extra_relpaths = (
        "experiments/shared_lifecycle/bending_ecology.py",
        "experiments/shared_lifecycle/four_cell_grazing_evolution.py",
    )
    for rel in extra_relpaths:
        p = root / rel
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def count_agents_with_min_hinges(
    world: object,
    *,
    min_hinges: int = 2,
) -> tuple[int, int]:
    """Count living agents with `>= min_hinges` (active physics hinges, topological bond hinges).

    Active physics hinges group `world.physics_solver.hinges` by the pivot cell's `agent_id`.
    Topological bond hinges count `sum(deg * (deg - 1) // 2)` over each agent's cells from
    `world.physics_solver.bonds` so 4-cell chain morphology remains directly observable even
    under `axial_only=True` where active `AngularHinge` creation is disabled.
    """
    agents = world.agents  # type: ignore[attr-defined]
    solver = world.physics_solver  # type: ignore[attr-defined]
    cell_to_agent: dict[str, str] = {}
    for aid, agent in agents.items():
        for cell in agent.cells:
            cell_to_agent[cell.id] = aid

    active_by_agent: dict[str, int] = {}
    for hinge in solver.hinges:
        aid = cell_to_agent.get(hinge.pivot)
        if aid is not None:
            active_by_agent[aid] = active_by_agent.get(aid, 0) + 1

    deg_by_cell: dict[str, int] = {}
    for bond in solver.bonds:
        ca = bond.first
        cb = bond.second
        if ca in cell_to_agent and cb in cell_to_agent and cell_to_agent[ca] == cell_to_agent[cb]:
            deg_by_cell[ca] = deg_by_cell.get(ca, 0) + 1
            deg_by_cell[cb] = deg_by_cell.get(cb, 0) + 1

    topo_by_agent: dict[str, int] = {}
    for cid, deg in deg_by_cell.items():
        if deg >= 2:
            aid = cell_to_agent[cid]
            topo_by_agent[aid] = topo_by_agent.get(aid, 0) + (deg * (deg - 1)) // 2

    active_count = sum(1 for aid in agents if active_by_agent.get(aid, 0) >= min_hinges)
    topo_count = sum(1 for aid in agents if topo_by_agent.get(aid, 0) >= min_hinges)
    return int(active_count), int(topo_count)


def run_observation_replay(
    *,
    run_summary: dict,
    run_dir: Path,
    genome: CPPNGenome,
    seed: int,
    config: FourCellGrazingConfig,
    cppn_mutation: bool,
    interpreter_mutation: bool,
    axial_only: bool,
) -> dict:
    """Deterministically replay a completed run to compute exact per-agent & tile metrics.

    Verifies bit-exact parity of both `final_snapshot.json` and `events.json` after JSON
    round-trip. Never zero-fills failed or timed-out runs.
    """
    if run_summary.get("status") != "completed":
        return {
            "status": "skipped_main_failed",
            "reason": str(run_summary.get("failure_reason") or "main_not_completed"),
            "parity_exact": False,
            "snapshot_parity_exact": False,
            "events_parity_exact": False,
        }

    resource_cfg = config.make_evo_resource_config()
    cost_cfg = config.make_evo_cost_config()
    death_cfg = config.make_evo_death_config()
    phys_cfg = config.make_rft_physics_config()

    world = SharedLifecycleWorld(
        genome=genome.copy(),
        seed=int(seed),
        physics_config=phys_cfg,
        tissue_bending=True,
        homogeneous_tissue=False,
        axial_only=bool(axial_only),
        birth_profile=None,
        profile_one_reproduce_enabled=False,
        birth_profile_mutation_prob=0.0,
        structural_mutation_config=(
            config.structural_mutation_config if cppn_mutation else None
        ),
        environment_sensing=True,
        zero_environment_inputs=False,
        bond_signaling=False,
        zero_bond_signals=False,
        initial_energy=config.evo_initial_energy,
        energy_max=config.evo_energy_max,
        max_cells=config.max_cells,
        resource_config=resource_cfg,
        cost_config=cost_cfg,
        death_config=death_cfg,
        separation_config=config.separation_config,
        mutation_config=config.mutation_config if cppn_mutation else None,
        bond_energy_transfer_rate=config.evo_bond_energy_transfer_rate,
        interpreter_genome=_DEFAULT_INTERP_15,
        interpreter_slot_mutation_prob=(
            config.interpreter_slot_mutation_prob if interpreter_mutation else 0.0
        ),
    )

    deadline = time.monotonic() + float(config.timeout_seconds)
    active_intervals = 0
    two_hinge_active_intervals = 0
    two_hinge_topo_intervals = 0
    two_hinge_active_agent_fracs: list[float] = []
    two_hinge_topo_agent_fracs: list[float] = []
    total_cells_sum = 0
    refuge_cell_intervals = 0
    meadow_cell_intervals = 0
    out_of_grid_cell_intervals = 0

    try:
        for _ in range(int(config.evolution_steps)):
            world.step(deadline=deadline)
            n_agents = len(world.agents)
            n_cells = len(world.cells)
            total_cells_sum += n_cells
            if n_agents > 0:
                active_intervals += 1
                a2, t2 = count_agents_with_min_hinges(world, min_hinges=2)
                if a2 > 0:
                    two_hinge_active_intervals += 1
                if t2 > 0:
                    two_hinge_topo_intervals += 1
                two_hinge_active_agent_fracs.append(a2 / n_agents)
                two_hinge_topo_agent_fracs.append(t2 / n_agents)
            assert world.resource_grid is not None
            for cell in world.cells:
                idx = world.resource_grid.tile_index(cell.position)
                if idx is None:
                    out_of_grid_cell_intervals += 1
                elif is_refuge_tile(
                    idx[0],
                    idx[1],
                    width=config.evo_width,
                    height=config.evo_height,
                    refuge_size=config.refuge_size,
                ):
                    refuge_cell_intervals += 1
                else:
                    meadow_cell_intervals += 1
    except TimeoutError:
        return {
            "status": "timeout",
            "reason": "observation_replay_timeout",
            "parity_exact": False,
            "snapshot_parity_exact": False,
            "events_parity_exact": False,
        }
    except PhysicsFailure as exc:
        return {
            "status": "failed",
            "reason": f"observation_physics_failure:{exc.reason}",
            "parity_exact": False,
            "snapshot_parity_exact": False,
            "events_parity_exact": False,
        }

    saved_snap = json.loads((run_dir / "final_snapshot.json").read_text(encoding="utf-8"))
    saved_events = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
    replay_snap = json.loads(json.dumps(world.snapshot()))
    replay_events = json.loads(json.dumps(world.events))
    snap_exact = replay_snap == saved_snap
    events_exact = replay_events == saved_events
    parity_exact = bool(snap_exact and events_exact)

    total_ci = refuge_cell_intervals + meadow_cell_intervals + out_of_grid_cell_intervals
    return {
        "status": "ok" if parity_exact else "parity_mismatch",
        "parity_exact": parity_exact,
        "snapshot_parity_exact": bool(snap_exact),
        "events_parity_exact": bool(events_exact),
        "active_intervals": int(active_intervals),
        "mean_cells_over_run": float(total_cells_sum / int(config.evolution_steps)),
        "two_hinge_active_interval_fraction": (
            float(two_hinge_active_intervals / active_intervals)
            if active_intervals > 0
            else None
        ),
        "two_hinge_topo_interval_fraction": (
            float(two_hinge_topo_intervals / active_intervals)
            if active_intervals > 0
            else None
        ),
        "mean_two_hinge_active_agent_fraction": (
            float(np.mean(two_hinge_active_agent_fracs))
            if two_hinge_active_agent_fracs
            else None
        ),
        "mean_two_hinge_topo_agent_fraction": (
            float(np.mean(two_hinge_topo_agent_fracs))
            if two_hinge_topo_agent_fracs
            else None
        ),
        "total_cell_intervals": int(total_ci),
        "refuge_cell_intervals": int(refuge_cell_intervals),
        "meadow_cell_intervals": int(meadow_cell_intervals),
        "out_of_grid_cell_intervals": int(out_of_grid_cell_intervals),
        "refuge_fraction": float(refuge_cell_intervals / total_ci) if total_ci > 0 else None,
        "meadow_fraction": float(meadow_cell_intervals / total_ci) if total_ci > 0 else None,
        "out_of_grid_fraction": (
            float(out_of_grid_cell_intervals / total_ci) if total_ci > 0 else None
        ),
    }


def _interpreter_hash(interp_dict: dict) -> str:
    payload = json.dumps(interp_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _deduplicate_survivor_pairs(
    run_dirs_by_seed: list[tuple[int, Path]],
) -> dict[tuple[str, str], dict]:
    """Deduplicate final surviving `(genome_hash, interpreter_hash)` pairs across seeds."""
    pairs: dict[tuple[str, str], dict] = {}
    for seed, run_dir in run_dirs_by_seed:
        fg_path = run_dir / "final_genomes.json"
        if not fg_path.is_file():
            continue
        rows = json.loads(fg_path.read_text(encoding="utf-8"))
        for row in rows:
            g_hash = str(row["genome_hash"])
            interp_dict = row.get("interpreter_genome")
            if interp_dict is None:
                interp_dict = _DEFAULT_INTERP_15.to_dict()
            i_hash = _interpreter_hash(interp_dict)
            key = (g_hash, i_hash)
            if key not in pairs:
                pairs[key] = {
                    "genome_hash": g_hash,
                    "interpreter_hash": i_hash,
                    "genome_dict": row["genome"],
                    "interpreter_dict": interp_dict,
                    "agent_count": 0,
                    "agent_count_by_seed": {},
                }
            pairs[key]["agent_count"] += 1
            seed_key = str(int(seed))
            pairs[key]["agent_count_by_seed"][seed_key] = (
                pairs[key]["agent_count_by_seed"].get(seed_key, 0) + 1
            )
    return pairs


def _validate_run_record(
    run: dict,
    *,
    label: str,
    expected_steps: int,
    require_replay: bool,
) -> list[str]:
    failures: list[str] = []
    required_keys = (
        "status",
        "completed_intervals",
        "replay_exact_match",
        "non_stem_agent_births",
        "max_resource_conservation_error",
        "max_cell_energy_conservation_error",
        "observation",
    )
    for key in required_keys:
        if key not in run:
            failures.append(f"{label}: missing required key '{key}'")
            return failures

    if run["status"] != "completed":
        failures.append(f"{label}: status={run['status']!r} != 'completed'")
    if int(run["completed_intervals"]) != int(expected_steps):
        failures.append(
            f"{label}: completed_intervals={run['completed_intervals']} != {expected_steps}"
        )
    if require_replay and run["replay_exact_match"] is not True:
        failures.append(f"{label}: replay_exact_match={run['replay_exact_match']!r} != True")
    if int(run["non_stem_agent_births"]) != 0:
        failures.append(f"{label}: non_stem_agent_births={run['non_stem_agent_births']} != 0")

    res_err = float(run["max_resource_conservation_error"])
    cell_err = float(run["max_cell_energy_conservation_error"])
    if not math.isfinite(res_err) or res_err > _CONSERVATION_TOL:
        failures.append(f"{label}: max_resource_conservation_error={res_err} > {_CONSERVATION_TOL}")
    if not math.isfinite(cell_err) or cell_err > _CONSERVATION_TOL:
        failures.append(
            f"{label}: max_cell_energy_conservation_error={cell_err} > {_CONSERVATION_TOL}"
        )

    obs = run["observation"]
    if not isinstance(obs, dict) or obs.get("status") != "ok" or obs.get("parity_exact") is not True:
        failures.append(f"{label}: observation parity failed ({obs!r})")
    return failures


def evaluate_suite_acceptance(
    summary: dict,
    *,
    require_replay: bool = True,
    enforce_reference_eco_gate: bool = True,
) -> dict:
    """Pure acceptance validator for a Step 3-D suite summary (zero silent fallbacks)."""
    failures: list[str] = []
    if "config" not in summary or "evolution_steps" not in summary["config"]:
        return {
            "passed": False,
            "analytical_drift_status": "not_evaluated",
            "evaluated_ok_pairs": 0,
            "max_iso_analytical_residual": None,
            "failures": ["missing config.evolution_steps"],
        }
    expected_steps = int(summary["config"]["evolution_steps"])

    # Founder isolated tank assay
    founder_abl = summary.get("founder_ablation")
    if not isinstance(founder_abl, dict) or founder_abl.get("status") != "ok":
        failures.append(f"founder_ablation status != 'ok': {founder_abl!r}")
    else:
        f_rft = float(founder_abl["evolved_arm"]["rft_disp"])
        if not math.isfinite(f_rft) or f_rft > 1e-9:
            failures.append(f"founder_ablation rft_disp={f_rft} > 1e-9")

    # Pre-suite reference gate + reference runs
    ref_gate = summary.get("reference_gate")
    if not isinstance(ref_gate, dict):
        failures.append("missing reference_gate")
    else:
        if ref_gate.get("tank_passed") is not True:
            failures.append("reference_gate.tank_passed is not True")
        if enforce_reference_eco_gate and ref_gate.get("ecology_passed") is not True:
            failures.append("reference_gate.ecology_passed is not True")
        for ref_name, runs in ref_gate.get("runs", {}).items():
            for run in runs:
                seed_tag = run.get("seed", "?")
                failures.extend(
                    _validate_run_record(
                        run,
                        label=f"ref:{ref_name}:seed_{seed_tag}",
                        expected_steps=expected_steps,
                        require_replay=require_replay,
                    )
                )

    # Evolutionary conditions
    conditions = summary.get("conditions", {})
    if not conditions:
        failures.append("no evolutionary conditions executed")
    total_ok_pairs = 0
    max_iso_res = 0.0
    for cond in STEP3D_CONDITIONS:
        if cond.name not in conditions:
            failures.append(f"missing condition '{cond.name}'")
            continue
        c_sum = conditions[cond.name]
        runs = c_sum.get("runs", [])
        if not runs:
            failures.append(f"{cond.name}: no runs recorded")
        for run in runs:
            seed_tag = run.get("seed", "?")
            failures.extend(
                _validate_run_record(
                    run,
                    label=f"{cond.name}:seed_{seed_tag}",
                    expected_steps=expected_steps,
                    require_replay=require_replay,
                )
            )
        abl_sum = c_sum.get("ablation_summary", {})
        ok_n = int(abl_sum.get("ok_pairs", 0))
        total_ok_pairs += ok_n
        if ok_n > 0:
            res = float(abl_sum["max_iso_analytical_residual"])
            if res > max_iso_res:
                max_iso_res = res

    if total_ok_pairs == 0:
        drift_status = "not_evaluated"
        drift_val: float | None = None
    elif max_iso_res <= _ANALYTICAL_DRIFT_TOL:
        drift_status = "passed"
        drift_val = float(max_iso_res)
    else:
        drift_status = "failed"
        drift_val = float(max_iso_res)
        failures.append(
            f"max_iso_analytical_residual={max_iso_res} > {_ANALYTICAL_DRIFT_TOL}"
        )

    return {
        "passed": len(failures) == 0,
        "analytical_drift_status": drift_status,
        "evaluated_ok_pairs": int(total_ok_pairs),
        "max_iso_analytical_residual": drift_val,
        "failures": failures,
    }


def _weighted_condition_metrics(records: list[dict]) -> dict:
    """Compute agent-weighted RFT/wiring metrics plus explicit non-ok exclusions."""
    total_agents = sum(int(r["agent_count"]) for r in records)
    ok_records = [r for r in records if r["status"] == "ok"]
    ok_agents = sum(int(r["agent_count"]) for r in ok_records)
    excluded_agents = total_agents - ok_agents
    excluded_reasons: dict[str, int] = {}
    for r in records:
        if r["status"] != "ok":
            st = str(r["status"])
            excluded_reasons[st] = excluded_reasons.get(st, 0) + int(r["agent_count"])

    if ok_agents > 0:
        w_rft = sum(
            float(r["evolved_arm"]["rft_disp"]) * int(r["agent_count"]) for r in ok_records
        ) / ok_agents
        w_iso = sum(
            float(r["evolved_arm"]["iso_disp"]) * int(r["agent_count"]) for r in ok_records
        ) / ok_agents
        w_adv = sum(
            (float(r["evolved_arm"]["rft_disp"]) - float(r["evolved_arm"]["iso_disp"]))
            * int(r["agent_count"])
            for r in ok_records
        ) / ok_agents
        w_bend_post = sum(
            float(r["evolved_arm"]["mean_abs_bend_post"]) * int(r["agent_count"])
            for r in ok_records
        ) / ok_agents
        w_rft_gt_01 = sum(
            int(r["agent_count"])
            for r in ok_records
            if float(r["evolved_arm"]["rft_disp"]) > 0.1
        ) / ok_agents
        w_rft_gt_03 = sum(
            int(r["agent_count"])
            for r in ok_records
            if float(r["evolved_arm"]["rft_disp"]) > 0.3
        ) / ok_agents
    else:
        w_rft = w_iso = w_adv = w_bend_post = w_rft_gt_01 = w_rft_gt_03 = None

    if total_agents > 0:
        w_bend_active = sum(
            int(r["agent_count"]) for r in records if r["audit"]["any_bend_active"]
        ) / total_agents
        w_bend_dynamic = sum(
            int(r["agent_count"]) for r in records if r["audit"]["any_bend_dynamic"]
        ) / total_agents
        w_logits_active = sum(
            int(r["agent_count"])
            for r in records
            if r["audit"]["any_profile_logits_active"]
        ) / total_agents
        w_interp_remapped = sum(
            int(r["agent_count"])
            for r in records
            if int(r["differing_loci_from_default"]) > 0
        ) / total_agents
    else:
        w_bend_active = w_bend_dynamic = w_logits_active = w_interp_remapped = None

    return {
        "total_surviving_agents": int(total_agents),
        "ok_surviving_agents": int(ok_agents),
        "excluded_non_ok_agent_count": int(excluded_agents),
        "excluded_non_ok_reasons": excluded_reasons,
        "weighted_evolved_rft_disp_mean": w_rft,
        "weighted_evolved_iso_disp_mean": w_iso,
        "weighted_rft_minus_iso_mean": w_adv,
        "weighted_mean_abs_bend_post_mean": w_bend_post,
        "weighted_rft_gt_0_1_fraction": w_rft_gt_01,
        "weighted_rft_gt_0_3_fraction": w_rft_gt_03,
        "weighted_bend_active_fraction": w_bend_active,
        "weighted_bend_dynamic_fraction": w_bend_dynamic,
        "weighted_profile_logits_active_fraction": w_logits_active,
        "weighted_interp_diverged_fraction": w_interp_remapped,
    }


def _summarize_runs(runs: list[dict]) -> dict:
    births = [int(r["agent_births"]) for r in runs]
    final_cells = [int(r["final_cells"]) for r in runs]
    max_gens = [int(r["max_generation"]) for r in runs]
    surviving = sum(1 for r in runs if not r["extinct"])
    ok_obs = [r["observation"] for r in runs if r["observation"].get("status") == "ok"]
    mean_cells = [float(o["mean_cells_over_run"]) for o in ok_obs]
    refuge_fracs = [
        float(o["refuge_fraction"]) for o in ok_obs if o.get("refuge_fraction") is not None
    ]
    meadow_fracs = [
        float(o["meadow_fraction"]) for o in ok_obs if o.get("meadow_fraction") is not None
    ]
    out_fracs = [
        float(o["out_of_grid_fraction"])
        for o in ok_obs
        if o.get("out_of_grid_fraction") is not None
    ]
    two_h_active_int = [
        float(o["two_hinge_active_interval_fraction"])
        for o in ok_obs
        if o.get("two_hinge_active_interval_fraction") is not None
    ]
    two_h_topo_int = [
        float(o["two_hinge_topo_interval_fraction"])
        for o in ok_obs
        if o.get("two_hinge_topo_interval_fraction") is not None
    ]
    two_h_topo_ag = [
        float(o["mean_two_hinge_topo_agent_fraction"])
        for o in ok_obs
        if o.get("mean_two_hinge_topo_agent_fraction") is not None
    ]

    return {
        "n_runs": len(runs),
        "surviving_runs": int(surviving),
        "completed_births_mean": float(np.mean(births)) if births else None,
        "completed_births_median": float(np.median(births)) if births else None,
        "final_cells_mean": float(np.mean(final_cells)) if final_cells else None,
        "final_cells_median": float(np.median(final_cells)) if final_cells else None,
        "max_generation_median": float(np.median(max_gens)) if max_gens else None,
        "mean_cells_over_run_mean": float(np.mean(mean_cells)) if mean_cells else None,
        "refuge_fraction_mean": float(np.mean(refuge_fracs)) if refuge_fracs else None,
        "meadow_fraction_mean": float(np.mean(meadow_fracs)) if meadow_fracs else None,
        "out_of_grid_fraction_mean": float(np.mean(out_fracs)) if out_fracs else None,
        "two_hinge_active_interval_fraction_mean": (
            float(np.mean(two_h_active_int)) if two_h_active_int else None
        ),
        "two_hinge_topo_interval_fraction_mean": (
            float(np.mean(two_h_topo_int)) if two_h_topo_int else None
        ),
        "two_hinge_topo_agent_fraction_mean": (
            float(np.mean(two_h_topo_ag)) if two_h_topo_ag else None
        ),
    }


def _plot_step3d_comparison(
    out_path: Path,
    *,
    summary: dict,
    ablation_by_cond: dict[str, list[dict]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=150)
    conds = list(STEP3D_CONDITIONS)
    x = np.arange(len(conds))
    labels = [c.label for c in conds]

    ref_aggs = summary["reference_gate"]["aggregates"]
    founder_stat = ref_aggs["founder_stationary"]
    ref_st_rft = ref_aggs["ref_all_stem_rft"]
    ref_st_ax = ref_aggs["ref_all_stem_axial"]
    founder_rft = float(summary["founder_ablation"]["evolved_arm"]["rft_disp"])
    ref_st_tank_rft = float(
        summary["reference_gate"]["tank"]["ref_all_stem_rft"]["evolved_arm"]["rft_disp"]
    )
    ref_3t_tank_rft = float(
        summary["reference_gate"]["tank"]["ref_3tissue_rft"]["evolved_arm"]["rft_disp"]
    )

    # Panel A: Survival & Completed Births
    ax = axes[0, 0]
    all_births: list[float] = []
    for i, c in enumerate(conds):
        runs = summary["conditions"][c.name]["runs"]
        births = [float(r["agent_births"]) for r in runs]
        all_births.extend(births)
        jitter = (
            np.linspace(-0.14, 0.14, len(births)) if len(births) > 1 else np.array([0.0])
        )
        ax.scatter(
            np.full(len(births), i) + jitter,
            births,
            color=c.color,
            alpha=0.7,
            s=38,
            zorder=3,
        )
        if births:
            ax.hlines(
                float(np.median(births)),
                i - 0.24,
                i + 0.24,
                color="black",
                linewidth=2.2,
                zorder=4,
            )
    if ref_st_rft["completed_births_mean"] is not None:
        ax.axhline(
            ref_st_rft["completed_births_mean"],
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            label=f"Ref all-stem RFT ({ref_st_rft['completed_births_mean']:.0f})",
        )
        all_births.append(float(ref_st_rft["completed_births_mean"]))
    if ref_st_ax["completed_births_mean"] is not None:
        ax.axhline(
            ref_st_ax["completed_births_mean"],
            color="#9467bd",
            linestyle=":",
            linewidth=1.2,
            label=f"Ref all-stem Axial ({ref_st_ax['completed_births_mean']:.0f})",
        )
        all_births.append(float(ref_st_ax["completed_births_mean"]))
    ymax_a = max(all_births, default=1.0)
    ax.set_ylim(-0.05 * max(ymax_a, 1.0), max(ymax_a * 1.32, 1.0))
    for i, c in enumerate(conds):
        runs = summary["conditions"][c.name]["runs"]
        surv = sum(1 for r in runs if not r["extinct"])
        top_y = max((float(r["agent_births"]) for r in runs), default=0.0)
        ax.text(
            i,
            top_y + max(ymax_a, 1.0) * 0.06,
            f"surv {surv}/{len(runs)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Completed agent births (status='born')")
    ax.set_title("A. Survival & reproduction turnover")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Meadow Occupancy (cell-interval fraction)
    ax = axes[0, 1]
    for i, c in enumerate(conds):
        runs = summary["conditions"][c.name]["runs"]
        vals = [
            float(r["observation"]["meadow_fraction"])
            for r in runs
            if r["observation"].get("meadow_fraction") is not None
        ]
        jitter = (
            np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.array([0.0])
        )
        if vals:
            ax.scatter(
                np.full(len(vals), i) + jitter,
                vals,
                color=c.color,
                alpha=0.7,
                s=38,
                zorder=3,
            )
            ax.hlines(
                float(np.median(vals)),
                i - 0.24,
                i + 0.24,
                color="black",
                linewidth=2.2,
                zorder=4,
            )
        topo_2h = summary["conditions"][c.name]["aggregate"][
            "two_hinge_topo_interval_fraction_mean"
        ]
        if topo_2h is not None:
            ax.text(
                i,
                0.03,
                f"2H topo: {100 * topo_2h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#333333",
            )
    if founder_stat["meadow_fraction_mean"] is not None:
        ax.axhline(
            founder_stat["meadow_fraction_mean"],
            color="#d62728",
            linestyle="--",
            linewidth=1.2,
            label=f"Founder eco ({founder_stat['meadow_fraction_mean']:.2f})",
        )
    if ref_st_rft["meadow_fraction_mean"] is not None:
        ax.axhline(
            ref_st_rft["meadow_fraction_mean"],
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            label=f"Ref all-stem RFT ({ref_st_rft['meadow_fraction_mean']:.2f})",
        )
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Meadow occupancy (cell-interval fraction)")
    ax.set_title("B. Spatial meadow occupancy & 2-hinge persistence")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Isolated RFT swim assay (`evolved_arm.rft_disp`)
    ax = axes[1, 0]
    all_disps: list[float] = [founder_rft, ref_st_tank_rft, ref_3t_tank_rft]
    for i, c in enumerate(conds):
        ok_disps = [
            float(r["evolved_arm"]["rft_disp"])
            for r in ablation_by_cond[c.name]
            if r["status"] == "ok"
        ]
        all_disps.extend(ok_disps)
        if ok_disps:
            rng = np.random.default_rng(300 + i)
            jx = rng.uniform(-0.16, 0.16, size=len(ok_disps))
            ax.scatter(
                np.full(len(ok_disps), i) + jx,
                ok_disps,
                color=c.color,
                alpha=0.38,
                s=20,
                zorder=3,
            )
            ax.hlines(
                float(np.median(ok_disps)),
                i - 0.24,
                i + 0.24,
                color="black",
                linewidth=2.2,
                zorder=4,
            )
    ax.axhline(
        founder_rft,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"Founder ({founder_rft:.3f})",
    )
    ax.axhline(
        ref_st_tank_rft,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.1,
        label=f"Ref all-stem ({ref_st_tank_rft:.2f})",
    )
    ax.axhline(
        ref_3t_tank_rft,
        color="#17becf",
        linestyle=":",
        linewidth=1.2,
        label=f"Ref 3-tissue ({ref_3t_tank_rft:.2f})",
    )
    ymax_c = max(all_disps, default=0.7)
    ax.set_ylim(-0.04, max(ymax_c * 1.18, 0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Isolated post-dev RFT displacement (evolved arm)")
    ax.set_title("C. Isolated RFT propulsion (unique surviving pairs)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Paired wiring-reset ablation delta_rft_disp on tank_expressed pairs
    ax = axes[1, 1]
    ablation_conds = [c for c in conds if c.interpreter_mutation]
    ax_x = np.arange(len(ablation_conds))
    all_deltas: list[float] = []
    for i, c in enumerate(ablation_conds):
        deltas = [
            float(r["delta_rft_disp"])
            for r in ablation_by_cond[c.name]
            if r["status"] == "ok" and r["expression_class"] == "tank_expressed"
        ]
        all_deltas.extend(deltas)
        if deltas:
            rng = np.random.default_rng(400 + i)
            jx = rng.uniform(-0.16, 0.16, size=len(deltas))
            ax.scatter(
                np.full(len(deltas), i) + jx,
                deltas,
                color=c.color,
                alpha=0.5,
                s=24,
                zorder=3,
            )
            ax.hlines(
                float(np.median(deltas)),
                i - 0.24,
                i + 0.24,
                color="black",
                linewidth=2.2,
                zorder=4,
            )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    if all_deltas:
        lo = min(min(all_deltas), 0.0)
        hi = max(max(all_deltas), 0.0)
        span = max(hi - lo, 0.05)
        ax.set_ylim(lo - 0.18 * span, hi + 0.22 * span)
    ax.set_xticks(ax_x)
    ax.set_xticklabels([c.label for c in ablation_conds], fontsize=8.5)
    ax.set_ylabel("Delta RFT disp (evolved - default interp)")
    ax.set_title("D. Paired Interpreter wiring ablation (tank-expressed)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Step 3-D: 4-Cell Unwired Bending Founder in Grazing-Depletion Ecology (16x16 Refuge + Meadow)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _write_readme(out_path: Path, summary: dict) -> None:
    cfg = summary["config"]
    acc = summary["acceptance"]
    ref = summary["reference_gate"]
    lines = [
        "# Step 3-D: 4-Cell Grazing-Depletion Movement-Pressure Evolution",
        "",
        "## Overview",
        f"- Output directory: `{out_path}`",
        f"- Evolution steps: `{cfg['evolution_steps']}`, seeds: `{cfg['seeds']}`, reference seeds: `{cfg['reference_seeds']}`",
        f"- Map: `{cfg['evo_width']}x{cfg['evo_height']}` (`cell_size={cfg['evo_cell_size']}`), "
        f"central `{cfg['refuge_size']}x{cfg['refuge_size']}` refuge (`regen={cfg['evo_rich_regen']}`) + "
        f"grazing meadow (`regen={cfg['evo_poor_regen']}`), static `regen_map` (`switch_interval` unused)",
        f"- Acceptance passed: `{acc['passed']}` (analytical drift: `{acc['analytical_drift_status']}`, "
        f"evaluated ok pairs: `{acc['evaluated_ok_pairs']}`)",
        "",
        "## Pre-Suite Reference Gate",
        f"- Tank gate passed: `{ref['tank_passed']}` | Ecology gate passed: `{ref['ecology_passed']}` | Halted before evolution: `{summary['halted_before_evolution']}`",
        "",
        "| Reference | Tank RFT | Tank RFT-Iso | Births (mean) | Mean cells | Meadow frac | 2H topo int |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tank_map = ref["tank"]
    for name in (
        "founder_stationary",
        "ref_all_stem_rft",
        "ref_all_stem_axial",
        "ref_3tissue_rft",
        "ref_3tissue_axial",
    ):
        agg = ref["aggregates"][name]
        t_rec = tank_map.get(name)
        if t_rec and t_rec.get("status") == "ok":
            trft = float(t_rec["evolved_arm"]["rft_disp"])
            tadv = trft - float(t_rec["evolved_arm"]["iso_disp"])
            trft_s, tadv_s = f"{trft:.4f}", f"{tadv:.4f}"
        else:
            trft_s, tadv_s = "-", "-"
        lines.append(
            f"| `{name}` | {trft_s} | {tadv_s} | {_fmt(agg['completed_births_mean'], 1)} | "
            f"{_fmt(agg['mean_cells_over_run_mean'], 1)} | {_fmt(agg['meadow_fraction_mean'], 3)} | "
            f"{_fmt(agg['two_hinge_topo_interval_fraction_mean'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Evolutionary Conditions",
            "",
            "| Condition | Surv | Births (med) | Meadow frac | 2H topo int | Ok pairs | RFT disp med / max | Weighted RFT | Bend active (w) | Expressed ΔRFT med |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cond in STEP3D_CONDITIONS:
        if cond.name not in summary["conditions"]:
            continue
        c_sum = summary["conditions"][cond.name]
        agg = c_sum["aggregate"]
        abl = c_sum["ablation_summary"]
        w = c_sum["weighted_metrics"]
        lines.append(
            f"| `{cond.name}` | {agg['surviving_runs']}/{agg['n_runs']} | "
            f"{_fmt(agg['completed_births_median'], 1)} | {_fmt(agg['meadow_fraction_mean'], 3)} | "
            f"{_fmt(agg['two_hinge_topo_interval_fraction_mean'], 3)} | {abl['ok_pairs']} | "
            f"{_fmt(abl['evolved_rft_disp_median'], 4)} / {_fmt(abl['evolved_rft_disp_max'], 4)} | "
            f"{_fmt(w['weighted_evolved_rft_disp_mean'], 4)} | "
            f"{_fmt(w['weighted_bend_active_fraction'], 3)} | "
            f"{_fmt(abl['expressed_delta_rft_disp_median'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation Boundaries",
            "- Causal claims are strictly **within** Step 3-D's 3 matched conditions (`coevolution` and `fixed_interpreter` vs `axial_only`). Multiple factors changed together relative to Step 3-C, so cross-step differences cannot be attributed to a single parameter.",
            "- `four_cell_axial_only` disables hinges/bending while retaining contraction (initially unwired at 0 connections), isolating bending + RFT propulsion specifically rather than total immobility.",
            "- No neutral-drift (zero-selection) ecology condition is included; wiring prevalence alone is descriptive, while causal RFT selection is evaluated via `evolved_arm.rft_disp` / `rft_disp - iso_disp` and ecological/meadow metrics against `axial_only`.",
            "- `delta_rft_disp` (`evolved_arm - default_arm`) measures within-condition Interpreter rewiring effects only (`0.0` identically for `fixed_interpreter` and default-interpreter reference swimmers).",
        ]
    )
    if acc["failures"]:
        lines.extend(["", "## Acceptance Failures"])
        for f in acc["failures"]:
            lines.append(f"- {f}")

    (out_path / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_step3d_suite(
    *,
    cfg: FourCellGrazingConfig | None = None,
    out_dir: Path | str = Path("outputs") / "four_cell_grazing_step3d_v1",
    verify_replay: bool = True,
    enforce_reference_eco_gate: bool = True,
) -> dict:
    """Execute Step 3-D pre-suite reference gate, 3-condition evolution, and paired ablation."""
    config = FourCellGrazingConfig() if cfg is None else cfg
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    suite_start = time.monotonic()
    founder = minimal_four_cell_bending_founder_genome()
    ref_all_stem = make_reproducing_four_cell_swimmer_reference(all_stem=True)
    ref_3tissue = make_reproducing_four_cell_swimmer_reference(all_stem=False)

    resource_cfg = config.make_evo_resource_config()
    cost_cfg = config.make_evo_cost_config()
    death_cfg = config.make_evo_death_config()
    phys_cfg = config.make_rft_physics_config()

    default_arm_cache: dict[tuple[str, bool, bool], dict] = {}

    # 1. Founder & reference isolated tank gate
    founder_audit = audit_interpreted_wiring(
        founder.to_dict(), _DEFAULT_INTERP_15.to_dict()
    )
    founder_ablation = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=config,
        homogeneous_tissue=False,
        axial_only=False,
        default_arm_cache=default_arm_cache,
    )
    ref_tank: dict[str, dict] = {
        "founder_stationary": founder_ablation,
        "ref_all_stem_rft": run_paired_interpreter_ablation(
            genome=ref_all_stem,
            interpreter_genome=_DEFAULT_INTERP_15,
            cfg=config,
            homogeneous_tissue=False,
            axial_only=False,
            default_arm_cache=default_arm_cache,
        ),
        "ref_3tissue_rft": run_paired_interpreter_ablation(
            genome=ref_3tissue,
            interpreter_genome=_DEFAULT_INTERP_15,
            cfg=config,
            homogeneous_tissue=False,
            axial_only=False,
            default_arm_cache=default_arm_cache,
        ),
        "ref_3tissue_axial": run_paired_interpreter_ablation(
            genome=ref_3tissue,
            interpreter_genome=_DEFAULT_INTERP_15,
            cfg=config,
            homogeneous_tissue=False,
            axial_only=True,
            default_arm_cache=default_arm_cache,
        ),
    }

    tank_reasons: list[str] = []
    for k in ("founder_stationary", "ref_3tissue_axial"):
        rec = ref_tank[k]
        if rec["status"] != "ok":
            tank_reasons.append(f"{k} tank status={rec['status']!r}")
        elif float(rec["evolved_arm"]["rft_disp"]) > 1e-9:
            tank_reasons.append(
                f"{k} tank rft_disp={rec['evolved_arm']['rft_disp']} > 1e-9"
            )
    for k in ("ref_all_stem_rft", "ref_3tissue_rft"):
        rec = ref_tank[k]
        if rec["status"] != "ok":
            tank_reasons.append(f"{k} tank status={rec['status']!r}")
        else:
            rft_d = float(rec["evolved_arm"]["rft_disp"])
            adv_d = rft_d - float(rec["evolved_arm"]["iso_disp"])
            if rft_d <= 0.30 or adv_d <= 0.30:
                tank_reasons.append(
                    f"{k} tank rft_disp={rft_d:.4f}, rft-iso={adv_d:.4f} (need > 0.30)"
                )
    tank_passed = len(tank_reasons) == 0

    ref_st_d = (ref_tank["ref_all_stem_rft"].get("evolved_arm") or {}).get("rft_disp")
    ref_3t_d = (ref_tank["ref_3tissue_rft"].get("evolved_arm") or {}).get("rft_disp")
    print(
        f"[step3d] tank_gate passed={tank_passed} | "
        f"ref_all_stem_rft={_fmt(ref_st_d, 3)} | "
        f"ref_3tissue_rft={_fmt(ref_3t_d, 3)}",
        flush=True,
    )

    # 2. Pre-suite ecological reference benchmarks (non-mutating, reference_seeds)
    ref_specs: tuple[tuple[str, CPPNGenome, bool], ...] = (
        ("founder_stationary", founder, False),
        ("ref_all_stem_rft", ref_all_stem, False),
        ("ref_all_stem_axial", ref_all_stem, True),
        ("ref_3tissue_rft", ref_3tissue, False),
        ("ref_3tissue_axial", ref_3tissue, True),
    )
    ref_runs_by_name: dict[str, list[dict]] = {}
    ref_aggs: dict[str, dict] = {}
    ref_eco_reasons: list[str] = []
    ref_root = out_path / "reference_benchmarks"
    ensure_dir(ref_root)

    for ref_name, ref_genome, ref_axial in ref_specs:
        runs_list: list[dict] = []
        rdir = ref_root / ref_name
        ensure_dir(rdir)
        for seed in config.reference_seeds:
            sdir = rdir / f"seed_{seed:02d}"
            run_sum = run_single_ecology(
                condition=f"ref_{ref_name}",
                seed=int(seed),
                genome=ref_genome.copy(),
                founder_kind=ref_name,
                resource_config=resource_cfg,
                cost_config=cost_cfg,
                death_config=death_cfg,
                separation_config=config.separation_config,
                mutation_config=None,
                structural_mutation_config=None,
                initial_energy=config.evo_initial_energy,
                energy_max=config.evo_energy_max,
                max_cells=config.max_cells,
                control_steps=config.evolution_steps,
                timeout_seconds=config.timeout_seconds,
                out_dir=sdir,
                verify_replay=verify_replay,
                bond_energy_transfer_rate=config.evo_bond_energy_transfer_rate,
                environment_sensing=True,
                bond_signaling=False,
                physics_config=phys_cfg,
                tissue_bending=True,
                homogeneous_tissue=False,
                axial_only=ref_axial,
                interpreter_genome=_DEFAULT_INTERP_15,
                interpreter_slot_mutation_prob=0.0,
                save_final_genomes=False,
            )
            run_sum["observation"] = run_observation_replay(
                run_summary=run_sum,
                run_dir=sdir,
                genome=ref_genome,
                seed=int(seed),
                config=config,
                cppn_mutation=False,
                interpreter_mutation=False,
                axial_only=ref_axial,
            )
            runs_list.append(run_sum)
            ref_eco_reasons.extend(
                _validate_run_record(
                    run_sum,
                    label=f"ref:{ref_name}:seed_{seed}",
                    expected_steps=config.evolution_steps,
                    require_replay=verify_replay,
                )
            )
        ref_runs_by_name[ref_name] = runs_list
        ref_aggs[ref_name] = _summarize_runs(runs_list)
        print(
            f"[step3d] ref {ref_name} done ({len(runs_list)} seeds, "
            f"births_mean={_fmt(ref_aggs[ref_name]['completed_births_mean'], 1)}, "
            f"elapsed={time.monotonic() - suite_start:.1f}s)",
            flush=True,
        )

    for pair_label, rft_key, ax_key in (
        ("all_stem", "ref_all_stem_rft", "ref_all_stem_axial"),
        ("3tissue", "ref_3tissue_rft", "ref_3tissue_axial"),
    ):
        rb = ref_aggs[rft_key]["completed_births_mean"]
        ab = ref_aggs[ax_key]["completed_births_mean"]
        rc = ref_aggs[rft_key]["mean_cells_over_run_mean"]
        ac = ref_aggs[ax_key]["mean_cells_over_run_mean"]
        if rb is None or ab is None or not (rb > ab):
            ref_eco_reasons.append(
                f"{pair_label} births_mean RFT ({rb}) <= Axial ({ab})"
            )
        if rc is None or ac is None or not (rc > ac):
            ref_eco_reasons.append(
                f"{pair_label} mean_cells_over_run RFT ({rc}) <= Axial ({ac})"
            )
    ecology_passed = len(ref_eco_reasons) == 0

    reference_gate = {
        "tank_passed": bool(tank_passed),
        "tank_reasons": tank_reasons,
        "tank": ref_tank,
        "ecology_passed": bool(ecology_passed),
        "ecology_reasons": ref_eco_reasons,
        "passed": bool(tank_passed and (ecology_passed or not enforce_reference_eco_gate)),
        "aggregates": ref_aggs,
        "runs": ref_runs_by_name,
    }

    # 3. Evolutionary 3 conditions (halted cleanly if mandatory pre-suite gate fails)
    cond_summaries: dict[str, dict] = {}
    ablation_by_cond: dict[str, list[dict]] = {}
    halted_before_evolution = not tank_passed or (
        enforce_reference_eco_gate and not ecology_passed
    )

    if not halted_before_evolution:
        for cond in STEP3D_CONDITIONS:
            cond_dir = out_path / cond.name
            ensure_dir(cond_dir)
            cond_runs: list[dict] = []
            run_dirs_by_seed: list[tuple[int, Path]] = []

            for seed in config.seeds:
                run_dir = cond_dir / f"seed_{seed:02d}"
                run_sum = run_single_ecology(
                    condition=cond.name,
                    seed=int(seed),
                    genome=founder.copy(),
                    founder_kind="minimal_four_cell_bending_founder",
                    resource_config=resource_cfg,
                    cost_config=cost_cfg,
                    death_config=death_cfg,
                    separation_config=config.separation_config,
                    mutation_config=config.mutation_config if cond.cppn_mutation else None,
                    structural_mutation_config=(
                        config.structural_mutation_config if cond.cppn_mutation else None
                    ),
                    initial_energy=config.evo_initial_energy,
                    energy_max=config.evo_energy_max,
                    max_cells=config.max_cells,
                    control_steps=config.evolution_steps,
                    timeout_seconds=config.timeout_seconds,
                    out_dir=run_dir,
                    verify_replay=verify_replay,
                    bond_energy_transfer_rate=config.evo_bond_energy_transfer_rate,
                    environment_sensing=True,
                    bond_signaling=False,
                    physics_config=phys_cfg,
                    tissue_bending=True,
                    homogeneous_tissue=False,
                    axial_only=cond.axial_only,
                    interpreter_genome=_DEFAULT_INTERP_15,
                    interpreter_slot_mutation_prob=(
                        config.interpreter_slot_mutation_prob
                        if cond.interpreter_mutation
                        else 0.0
                    ),
                    save_final_genomes=True,
                )
                run_sum["observation"] = run_observation_replay(
                    run_summary=run_sum,
                    run_dir=run_dir,
                    genome=founder,
                    seed=int(seed),
                    config=config,
                    cppn_mutation=cond.cppn_mutation,
                    interpreter_mutation=cond.interpreter_mutation,
                    axial_only=cond.axial_only,
                )
                cond_runs.append(run_sum)
                run_dirs_by_seed.append((int(seed), run_dir))
                print(
                    f"[step3d] {cond.name} seed={seed:02d} status={run_sum['status']} "
                    f"births={run_sum.get('agent_births')} cells={run_sum.get('final_cells')} "
                    f"elapsed={time.monotonic() - suite_start:.1f}s",
                    flush=True,
                )

            # Deduplicated paired ablation in standard RFT tank (axial_only=False)
            # For four_cell_axial_only this serves as the counterfactual drift null.
            unique_pairs = _deduplicate_survivor_pairs(run_dirs_by_seed)
            print(
                f"[step3d] {cond.name} paired ablation on {len(unique_pairs)} unique pairs...",
                flush=True,
            )
            ablation_records: list[dict] = []
            for (_, _), entry in sorted(unique_pairs.items()):
                g_obj = CPPNGenome.from_dict(entry["genome_dict"])
                i_obj = InterpreterGenome.from_dict(entry["interpreter_dict"])
                abl = run_paired_interpreter_ablation(
                    genome=g_obj,
                    interpreter_genome=i_obj,
                    cfg=config,
                    homogeneous_tissue=False,
                    axial_only=False,
                    default_arm_cache=default_arm_cache,
                )
                abl["genome_hash"] = entry["genome_hash"]
                abl["interpreter_hash"] = entry["interpreter_hash"]
                abl["agent_count"] = int(entry["agent_count"])
                abl["agent_count_by_seed"] = dict(entry["agent_count_by_seed"])
                abl["audit"] = audit_interpreted_wiring(
                    entry["genome_dict"], entry["interpreter_dict"]
                )
                ablation_records.append(abl)

            ablation_by_cond[cond.name] = ablation_records
            _write_json(cond_dir / "ablation_records.json", ablation_records)
            cond_summaries[cond.name] = {
                "condition": asdict(cond),
                "aggregate": _summarize_runs(cond_runs),
                "ablation_summary": _aggregate_ablation_records(ablation_records),
                "weighted_metrics": _weighted_condition_metrics(ablation_records),
                "runs": cond_runs,
            }

    root = Path(__file__).resolve().parents[2]
    realized_res_dict = {
        "width": int(resource_cfg.width),
        "height": int(resource_cfg.height),
        "cell_size": float(resource_cfg.cell_size),
        "capacity": float(resource_cfg.capacity),
        "regen_per_interval": float(resource_cfg.regen_per_interval),
        "max_intake_per_cell": float(resource_cfg.max_intake_per_cell),
        "initial_fill": float(resource_cfg.initial_fill),
        "diffusion_rate": float(resource_cfg.diffusion_rate),
        "regen_maps": None,
        "regen_switch_interval": None,
        "static_regen_map_summary": {
            "refuge_size": int(config.refuge_size),
            "refuge_bounds_y0_y1_x0_x1": list(
                refuge_bounds(
                    width=config.evo_width,
                    height=config.evo_height,
                    refuge_size=config.refuge_size,
                )
            ),
            "refuge_regen": float(config.evo_rich_regen),
            "meadow_regen": float(config.evo_poor_regen),
        },
        "note": "Inherited config.switch_interval is unused in static regen_map mode.",
    }

    summary: dict = {
        "experiment": "step3d_four_cell_grazing_evolution",
        "elapsed_seconds": float(time.monotonic() - suite_start),
        "halted_before_evolution": bool(halted_before_evolution),
        "config": asdict(config),
        "realized_resource_config": realized_res_dict,
        "founder_audit": founder_audit,
        "founder_ablation": founder_ablation,
        "reference_gate": reference_gate,
        "conditions": cond_summaries,
        "provenance": {
            "git": _git_provenance(root),
            "source_hashes": _source_hashes(root),
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
    }
    summary["acceptance"] = evaluate_suite_acceptance(
        summary,
        require_replay=verify_replay,
        enforce_reference_eco_gate=enforce_reference_eco_gate,
    )

    _write_json(out_path / "summary.json", summary)
    _write_readme(out_path, summary)
    if not halted_before_evolution:
        _plot_step3d_comparison(
            out_path / "four_cell_grazing_comparison.png",
            summary=summary,
            ablation_by_cond=ablation_by_cond,
        )
    return summary


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not vals:
        raise argparse.ArgumentTypeError("expected comma-separated non-negative integers")
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Step 3-D: 4-cell grazing-depletion movement-pressure evolution."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs") / "four_cell_grazing_step3d_v1",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=_parse_int_tuple, default=tuple(range(10)))
    parser.add_argument(
        "--reference-seeds", type=_parse_int_tuple, default=tuple(range(5))
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--skip-eco-gate", action="store_true")
    args = parser.parse_args(argv)

    cfg = FourCellGrazingConfig(
        evolution_steps=args.steps,
        seeds=args.seeds,
        reference_seeds=args.reference_seeds,
        timeout_seconds=args.timeout,
    )
    summary = run_step3d_suite(
        cfg=cfg,
        out_dir=args.out_dir,
        verify_replay=not args.no_replay,
        enforce_reference_eco_gate=not args.skip_eco_gate,
    )
    acc = summary["acceptance"]
    print(
        f"Step 3-D finished in {summary['elapsed_seconds']:.1f}s | "
        f"passed={acc['passed']} | drift={acc['analytical_drift_status']} | "
        f"out={args.out_dir}"
    )
    if acc["failures"]:
        for item in acc["failures"]:
            print(f"  FAILURE: {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
