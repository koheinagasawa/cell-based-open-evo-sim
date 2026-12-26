"""Step 3-C: InterpreterGenome integration into SharedLifecycleWorld (tissue_bending=True).

Completes the Genome x Profile x Interpreter trilogy inside the autonomous 9x9
flipping half-plane pure linear RFT ecology established in Step 3-B:
- Compares 3 controlled conditions on identical seeds (0..9) and budgets (600 intervals):
  1. `interp_coevolution`: CPPN parameter + structural mutation ON, InterpreterGenome slot mutation ON
  2. `fixed_interpreter`:  CPPN parameter + structural mutation ON, InterpreterGenome fixed at default (OFF)
  3. `interp_only`:        CPPN mutation OFF, InterpreterGenome slot mutation ON
- Audits final surviving (CPPN, InterpreterGenome) pairs through actual resolved
  `genome.output_ids[raw_index]` targets rather than hard-coded node IDs.
- Runs a paired isolated zero-kick RFT vs isotropic wiring-reset ablation comparing each
  unique surviving `(CPPN, evolved_interp)` against `(same CPPN, default_interp)` over ONE
  common post-development window `t_settle_common = max(t_settle_evolved, t_settle_default)`,
  explicitly separating `tank_expressed` vs `tank_unexpressed_only` slot differences.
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
from experiments.shared_lifecycle.bending_ecology import analytical_isotropic_drift
from experiments.shared_lifecycle.bending_ecology_evolution import (
    BendingEvolutionConfig,
    minimal_hinged_bending_founder_genome,
)
from experiments.shared_lifecycle.ecology import (
    _git_provenance,
    _source_hashes as _ecology_source_hashes,
    _write_json,
    run_single_ecology,
)
from simulation.bending_organism import BENDING_TISSUE_PRESETS
from simulation.cppn import CPPNGenome
from simulation.interpreter_genome import InterpreterGenome
from simulation.physics.inertial import PhysicsFailure
from simulation.shared_lifecycle import (
    DeathConfig,
    EnergyCostConfig,
    ResourceGridConfig,
    SeparationConfig,
    SharedLifecycleWorld,
)

_CONSERVATION_TOL = 1e-9
_DYNAMIC_INPUT_IDS: frozenset[int] = frozenset(range(2, 22))
_ALL_INPUT_IDS: frozenset[int] = frozenset(range(0, 22))
_DEFAULT_INTERP_15 = InterpreterGenome.default(raw_size=15, include_reproduce=True)
_TUPLE_SLOTS: frozenset[str] = frozenset({"bud", "reproduce", "child_profile_logits"})


@dataclass(frozen=True)
class Step3CCondition:
    name: str
    cppn_mutation: bool
    interpreter_mutation: bool
    label: str
    color: str


STEP3C_CONDITIONS: tuple[Step3CCondition, ...] = (
    Step3CCondition(
        name="interp_coevolution",
        cppn_mutation=True,
        interpreter_mutation=True,
        label="Coevolution (CPPN+Interp)",
        color="#1f77b4",
    ),
    Step3CCondition(
        name="fixed_interpreter",
        cppn_mutation=True,
        interpreter_mutation=False,
        label="Fixed Interp (CPPN only)",
        color="#ff7f0e",
    ),
    Step3CCondition(
        name="interp_only",
        cppn_mutation=False,
        interpreter_mutation=True,
        label="Interp only (CPPN fixed)",
        color="#2ca02c",
    ),
)


@dataclass(frozen=True)
class InterpreterEvolutionConfig(BendingEvolutionConfig):
    """Fixed budgets and ecology parameters for Step 3-C."""

    interpreter_slot_mutation_prob: float = 0.02

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            not isinstance(self.interpreter_slot_mutation_prob, Real)
            or isinstance(self.interpreter_slot_mutation_prob, bool)
            or not math.isfinite(float(self.interpreter_slot_mutation_prob))
            or not 0.0 <= float(self.interpreter_slot_mutation_prob) <= 1.0
        ):
            raise ValueError(
                "interpreter_slot_mutation_prob must be a finite real in [0, 1]"
            )


def _canonical_genome_hash(genome: CPPNGenome) -> str:
    payload = json.dumps(genome.to_dict(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _source_hashes(root: Path) -> dict[str, str]:
    hashes = dict(_ecology_source_hashes(root))
    extra_relpaths = (
        "simulation/interpreter_genome.py",
        "experiments/shared_lifecycle/bending_ecology_evolution.py",
        "experiments/shared_lifecycle/interpreter_ecology_evolution.py",
    )
    for rel in extra_relpaths:
        p = root / rel
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _ancestors_of(
    node_id: int, incoming: dict[int, list[int]]
) -> set[int]:
    ancestors: set[int] = set()
    queue: deque[int] = deque(incoming.get(node_id, ()))
    while queue:
        nid = queue.popleft()
        if nid in ancestors:
            continue
        ancestors.add(nid)
        for parent in incoming.get(nid, ()):
            if parent not in ancestors:
                queue.append(parent)
    return ancestors


def audit_interpreted_wiring(
    genome_dict: dict,
    interpreter_genome_dict: dict,
) -> dict:
    """Trace every (profile, slot) through InterpreterGenome -> genome.output_ids[raw_index]."""
    interp = InterpreterGenome.from_dict(interpreter_genome_dict)
    if interp.raw_size != 15 or not interp.include_reproduce:
        raise ValueError(
            "audit_interpreted_wiring expects a 15-output include_reproduce=True InterpreterGenome"
        )
    output_ids = [int(x) for x in genome_dict["output_ids"]]
    if len(output_ids) != 15:
        raise ValueError(f"expected 15 output_ids, got {len(output_ids)}")
    input_size = int(genome_dict["input_size"])
    all_input_ids = frozenset(range(0, input_size))
    dynamic_input_ids = frozenset(range(2, input_size))

    nodes = genome_dict.get("nodes", [])
    connections = genome_dict.get("connections", [])
    bias_by_id = {int(n["id"]): float(n.get("bias", 0.0)) for n in nodes}

    incoming: dict[int, list[int]] = {}
    for c in connections:
        if c.get("enabled", True):
            incoming.setdefault(int(c["target"]), []).append(int(c["source"]))

    profiles_report: dict[str, dict[str, dict]] = {}
    remapped_slots: list[str] = []
    any_bend_active = False
    any_bend_dynamic = False
    any_bend_remapped = False
    any_logits_active = False
    any_logits_remapped = False

    for pid in (0, 1, 2):
        pmap = interp.profiles[pid]
        def_map = _DEFAULT_INTERP_15.profiles[pid]
        p_rep: dict[str, dict] = {}
        for s_name, val in pmap.items():
            def_val = def_map[s_name]
            remapped = val != def_val
            if remapped:
                remapped_slots.append(f"P{pid}.{s_name}")
            if s_name in _TUPLE_SLOTS:
                raw_indices = [int(i) for i in val]  # type: ignore[union-attr]
                out_nodes = [output_ids[i] for i in raw_indices]
                anc_union: set[int] = set()
                in_counts: list[int] = []
                biases: list[float] = []
                for nid in out_nodes:
                    anc_union |= _ancestors_of(nid, incoming)
                    in_counts.append(len(incoming.get(nid, ())))
                    biases.append(float(bias_by_id.get(nid, 0.0)))
                dyn = bool(anc_union & dynamic_input_ids)
                active = any(cnt > 0 for cnt in in_counts) or any(
                    abs(b) > 1e-12 for b in biases
                )
                p_rep[s_name] = {
                    "raw_indices": raw_indices,
                    "output_node_ids": out_nodes,
                    "incoming_counts": in_counts,
                    "biases": biases,
                    "input_ancestors": sorted(anc_union & all_input_ids),
                    "dynamic_routed": dyn,
                    "active": active,
                    "remapped_from_default": remapped,
                }
                if s_name == "child_profile_logits":
                    any_logits_active = any_logits_active or active
                    any_logits_remapped = any_logits_remapped or remapped
            else:
                r_idx = int(val)  # type: ignore[arg-type]
                nid = output_ids[r_idx]
                anc = _ancestors_of(nid, incoming)
                in_cnt = len(incoming.get(nid, ()))
                bias = float(bias_by_id.get(nid, 0.0))
                dyn = bool(anc & dynamic_input_ids)
                active = in_cnt > 0 or abs(bias) > 1e-12
                p_rep[s_name] = {
                    "raw_index": r_idx,
                    "output_node_id": nid,
                    "incoming_count": in_cnt,
                    "bias": bias,
                    "input_ancestors": sorted(anc & all_input_ids),
                    "dynamic_routed": dyn,
                    "active": active,
                    "remapped_from_default": remapped,
                }
                if s_name == "bend":
                    any_bend_active = any_bend_active or active
                    any_bend_dynamic = any_bend_dynamic or dyn
                    any_bend_remapped = any_bend_remapped or remapped
        profiles_report[str(pid)] = p_rep

    return {
        "differing_loci_from_default": int(interp.differing_loci_from_default()),
        "remapped_slots": remapped_slots,
        "any_bend_active": any_bend_active,
        "any_bend_dynamic": any_bend_dynamic,
        "any_bend_remapped": any_bend_remapped,
        "p0_bend_active": bool(profiles_report["0"]["bend"]["active"]),
        "p0_bend_dynamic": bool(profiles_report["0"]["bend"]["dynamic_routed"]),
        "p1_bend_active": bool(profiles_report["1"]["bend"]["active"]),
        "p1_bend_dynamic": bool(profiles_report["1"]["bend"]["dynamic_routed"]),
        "any_profile_logits_active": any_logits_active,
        "any_profile_logits_remapped": any_logits_remapped,
        "profiles": profiles_report,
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


def _run_single_isolated_tank_interp(
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    *,
    cfg: InterpreterEvolutionConfig,
    bond_normal_drag: float,
    homogeneous_tissue: bool,
    axial_only: bool,
    resource_config: ResourceGridConfig | None = None,
    initial_energy: float | None = None,
    energy_max: float | None = None,
    cost_config: EnergyCostConfig | None = None,
    death_config: DeathConfig | None = None,
    separation_config: SeparationConfig | None = None,
    bond_energy_transfer_rate: float | None = None,
    byproduct_sensing: bool = False,
    zero_byproduct_inputs: bool = False,
    deadline: float | None = None,
) -> dict:
    phys = cfg.make_rft_physics_config(
        bond_normal_drag=bond_normal_drag,
        max_cells=cfg.assay_max_cells,
    )
    resolved_res = (
        ResourceGridConfig(
            width=9,
            height=9,
            cell_size=1.0,
            capacity=0.0,
            regen_per_interval=0.0,
            max_intake_per_cell=0.0,
            initial_fill=0.0,
        )
        if resource_config is None
        else resource_config
    )
    resolved_init_energy = (
        float(cfg.assay_initial_energy)
        if initial_energy is None
        else float(initial_energy)
    )
    resolved_energy_max = (
        resolved_init_energy if energy_max is None else float(energy_max)
    )
    resolved_cost = (
        EnergyCostConfig(
            maintenance_cost=cfg.assay_maintenance_cost,
            contraction_cost_rate=cfg.assay_contraction_cost_rate,
            bud_cost=cfg.assay_bud_cost,
            reproduce_cost=2.0,
            reproduce_min_energy=cfg.assay_reproduce_min_energy,
            bend_cost_rate=cfg.assay_bend_cost_rate,
        )
        if cost_config is None
        else cost_config
    )
    resolved_death = (
        DeathConfig(
            kill_at_zero_energy=True,
            max_age=None,
            corpse_return_fraction=0.0,
        )
        if death_config is None
        else death_config
    )
    resolved_sep = (
        cfg.separation_config if separation_config is None else separation_config
    )
    resolved_transfer_rate = (
        float(getattr(cfg, "evo_bond_energy_transfer_rate", 0.0))
        if bond_energy_transfer_rate is None
        else float(bond_energy_transfer_rate)
    )
    world = SharedLifecycleWorld(
        genome.copy(),
        seed=0,
        physics_dt=phys.dt,
        physics_config=phys,
        resource_config=resolved_res,
        cost_config=resolved_cost,
        death_config=resolved_death,
        separation_config=resolved_sep,
        mutation_config=None,
        structural_mutation_config=None,
        initial_energy=resolved_init_energy,
        energy_max=resolved_energy_max,
        max_cells=cfg.assay_max_cells,
        max_control_intervals=max(1000, int(cfg.assay_steps)),
        bond_energy_transfer_rate=resolved_transfer_rate,
        environment_sensing=True,
        byproduct_sensing=byproduct_sensing,
        zero_byproduct_inputs=zero_byproduct_inputs,
        tissue_bending=True,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
        interpreter_genome=interpreter_genome,
        interpreter_slot_mutation_prob=0.0,
    )
    cx0, cy0, vx0, vy0 = _com_and_vel(world)
    observed_profiles: set[int] = {int(c.profile) for c in world.cells}
    peak_cells = len(world.cells)
    max_abs_coord = max(
        (
            max(abs(float(c.position[0])), abs(float(c.position[1])))
            for c in world.cells
        ),
        default=0.0,
    )
    cell_deaths = 0
    hit_cell_cap = len(world.cells) >= int(cfg.assay_max_cells)
    hit_bud_energy_limit = False

    def _profile_counts() -> dict[int, int]:
        counts = {0: 0, 1: 0, 2: 0}
        for c in world.cells:
            pid = int(c.profile)
            if pid in counts:
                counts[pid] += 1
        return counts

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
    prev_event_count = len(world.events)
    try:
        for step in range(1, cfg.assay_steps + 1):
            world.step(deadline=deadline)
            new_events = world.events[prev_event_count:]
            prev_event_count = len(world.events)
            topo_changed = len(world.cells) != states[-1]["cells"]
            for ev in new_events:
                et = ev.get("event")
                ev_status = ev.get("status")
                if et == "agent_birth" and ev_status == "born":
                    reproduce_events += 1
                    topo_changed = True
                elif et == "bud" and ev_status == "born":
                    topo_changed = True
                elif et == "bud" and ev_status == "rejected":
                    ev_reason = ev.get("reason")
                    if ev_reason == "energy_limit":
                        hit_bud_energy_limit = True
                    elif ev_reason == "cell_limit":
                        hit_cell_cap = True
                elif et == "cell_death":
                    cell_deaths += 1
                    topo_changed = True
                elif et == "agent_death":
                    topo_changed = True
            if topo_changed:
                last_topo_step = step
            n_cells = len(world.cells)
            if n_cells > peak_cells:
                peak_cells = n_cells
            if n_cells >= int(cfg.assay_max_cells):
                hit_cell_cap = True
            for c in world.cells:
                observed_profiles.add(int(c.profile))
                coord = max(abs(float(c.position[0])), abs(float(c.position[1])))
                if coord > max_abs_coord:
                    max_abs_coord = coord
            cx, cy, vx, vy = _com_and_vel(world)
            states.append(
                {
                    "step": step,
                    "cells": n_cells,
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
                    "observed_profiles": sorted(observed_profiles),
                    "final_cells": 0,
                    "peak_cells": int(peak_cells),
                    "final_profile_counts": {0: 0, 1: 0, 2: 0},
                    "cell_deaths": int(cell_deaths),
                    "hit_cell_cap": bool(hit_cell_cap),
                    "hit_bud_energy_limit": bool(hit_bud_energy_limit),
                    "max_abs_coord": float(max_abs_coord),
                }
    except TimeoutError:
        return {
            "status": "failed",
            "failure_reason": "timeout",
            "states": states,
            "last_topo_step": last_topo_step,
            "reproduce_events": reproduce_events,
            "observed_profiles": sorted(observed_profiles),
            "final_cells": len(world.cells),
            "peak_cells": int(peak_cells),
            "final_profile_counts": _profile_counts(),
            "cell_deaths": int(cell_deaths),
            "hit_cell_cap": bool(hit_cell_cap),
            "hit_bud_energy_limit": bool(hit_bud_energy_limit),
            "max_abs_coord": float(max_abs_coord),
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
            "observed_profiles": sorted(observed_profiles),
            "final_cells": len(world.cells),
            "peak_cells": int(peak_cells),
            "final_profile_counts": _profile_counts(),
            "cell_deaths": int(cell_deaths),
            "hit_cell_cap": bool(hit_cell_cap),
            "hit_bud_energy_limit": bool(hit_bud_energy_limit),
            "max_abs_coord": float(max_abs_coord),
        }

    return {
        "status": "completed",
        "failure_reason": None,
        "states": states,
        "last_topo_step": last_topo_step,
        "reproduce_events": reproduce_events,
        "observed_profiles": sorted(observed_profiles),
        "final_cells": len(world.cells),
        "peak_cells": int(peak_cells),
        "final_profile_counts": _profile_counts(),
        "cell_deaths": int(cell_deaths),
        "hit_cell_cap": bool(hit_cell_cap),
        "hit_bud_energy_limit": bool(hit_bud_energy_limit),
        "max_abs_coord": float(max_abs_coord),
    }


def _run_two_tank_arm(
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    *,
    cfg: InterpreterEvolutionConfig,
    homogeneous_tissue: bool,
    axial_only: bool,
) -> dict:
    rft = _run_single_isolated_tank_interp(
        genome,
        interpreter_genome,
        cfg=cfg,
        bond_normal_drag=cfg.bond_normal_drag,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    iso = _run_single_isolated_tank_interp(
        genome,
        interpreter_genome,
        cfg=cfg,
        bond_normal_drag=0.0,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )
    return {"rft": rft, "iso": iso}


def _evaluate_arm_on_window(
    arm: dict,
    *,
    t_settle_common: int,
    cfg: InterpreterEvolutionConfig,
) -> dict:
    rft = arm["rft"]
    iso = arm["iso"]
    if rft["status"] != "completed" or iso["status"] != "completed":
        status = (
            "failed"
            if (rft["status"] == "failed" or iso["status"] == "failed")
            else "extinct"
        )
        return {
            "status": status,
            "rft_status": rft["status"],
            "iso_status": iso["status"],
            "failure_reason": rft["failure_reason"] or iso["failure_reason"],
            "t_settle_common": int(t_settle_common),
            "n_post": 0,
            "final_cells": int(rft["final_cells"]),
            "rft_disp": None,
            "iso_disp": None,
            "iso_analytical_residual": None,
            "anisotropy_ratio": None,
            "mean_abs_bend_post": None,
            "hinge_intervals_post": 0,
        }
    if rft["reproduce_events"] > 0 or iso["reproduce_events"] > 0:
        return {
            "status": "unexpected_reproduce",
            "rft_status": rft["status"],
            "iso_status": iso["status"],
            "failure_reason": "unexpected_reproduce",
            "t_settle_common": int(t_settle_common),
            "n_post": 0,
            "final_cells": int(rft["final_cells"]),
            "rft_disp": None,
            "iso_disp": None,
            "iso_analytical_residual": None,
            "anisotropy_ratio": None,
            "mean_abs_bend_post": None,
            "hinge_intervals_post": 0,
        }
    n_post = int(cfg.assay_steps - t_settle_common)
    if n_post < cfg.assay_min_post_dev_steps:
        return {
            "status": "unsettled",
            "rft_status": rft["status"],
            "iso_status": iso["status"],
            "failure_reason": "unsettled_topology",
            "t_settle_common": int(t_settle_common),
            "n_post": n_post,
            "final_cells": int(rft["final_cells"]),
            "rft_disp": None,
            "iso_disp": None,
            "iso_analytical_residual": None,
            "anisotropy_ratio": None,
            "mean_abs_bend_post": None,
            "hinge_intervals_post": 0,
        }

    rft_s0 = rft["states"][t_settle_common]
    rft_s1 = rft["states"][cfg.assay_steps]
    iso_s0 = iso["states"][t_settle_common]
    iso_s1 = iso["states"][cfg.assay_steps]

    rft_dx = float(rft_s1["com_x"]) - float(rft_s0["com_x"])
    rft_dy = float(rft_s1["com_y"]) - float(rft_s0["com_y"])
    rft_disp = math.hypot(rft_dx, rft_dy)

    iso_dx = float(iso_s1["com_x"]) - float(iso_s0["com_x"])
    iso_dy = float(iso_s1["com_y"]) - float(iso_s0["com_y"])
    iso_disp = math.hypot(iso_dx, iso_dy)

    # 2D analytical isotropic inertial drift over n_post intervals
    substeps_per_interval = round(0.1 / cfg.dt)
    n_phys_substeps = n_post * substeps_per_interval
    pred_iso_x = analytical_isotropic_drift(
        float(iso_s0["v_com_x"]),
        drag=cfg.drag,
        dt=cfg.dt,
        substeps=n_phys_substeps,
    )
    pred_iso_y = analytical_isotropic_drift(
        float(iso_s0["v_com_y"]),
        drag=cfg.drag,
        dt=cfg.dt,
        substeps=n_phys_substeps,
    )
    iso_residual = math.hypot(iso_dx - pred_iso_x, iso_dy - pred_iso_y)

    anisotropy_ratio = rft_disp / max(iso_disp, 1e-12)
    post_rft_states = rft["states"][t_settle_common + 1 : cfg.assay_steps + 1]
    mean_abs_bend_post = (
        float(sum(float(s["mean_abs_bend"]) for s in post_rft_states) / len(post_rft_states))
        if post_rft_states
        else 0.0
    )
    hinge_intervals_post = sum(1 for s in post_rft_states if int(s["hinges"]) > 0)

    return {
        "status": "ok",
        "rft_status": rft["status"],
        "iso_status": iso["status"],
        "failure_reason": None,
        "t_settle_common": int(t_settle_common),
        "n_post": n_post,
        "final_cells": int(rft["final_cells"]),
        "rft_disp": float(rft_disp),
        "iso_disp": float(iso_disp),
        "iso_analytical_residual": float(iso_residual),
        "anisotropy_ratio": float(anisotropy_ratio),
        "mean_abs_bend_post": float(mean_abs_bend_post),
        "hinge_intervals_post": int(hinge_intervals_post),
    }


def _classify_slot_expression(
    interpreter_genome: InterpreterGenome,
    *,
    observed_profiles: set[int],
    homogeneous_tissue: bool,
    axial_only: bool,
) -> tuple[str, list[str], list[str], list[str]]:
    differing: list[str] = []
    expressed: list[str] = []
    unexpressed: list[str] = []

    for pid in (0, 1, 2):
        pmap = interpreter_genome.profiles[pid]
        def_map = _DEFAULT_INTERP_15.profiles[pid]
        preset = BENDING_TISSUE_PRESETS[pid]
        for s_name, val in pmap.items():
            def_val = def_map[s_name]
            if val == def_val:
                continue
            label = f"P{pid}.{s_name}"
            differing.append(label)
            if s_name == "reproduce" or pid not in observed_profiles:
                unexpressed.append(label)
                continue
            if homogeneous_tissue:
                is_operable = not (axial_only and s_name == "bend")
            elif s_name in ("bud", "child_profile_logits"):
                is_operable = bool(preset.can_bud)
            elif s_name == "contraction":
                is_operable = bool(preset.can_contract)
            elif s_name == "bend":
                is_operable = bool(preset.can_contract) and not axial_only
            else:
                is_operable = False
            if is_operable:
                expressed.append(label)
            else:
                unexpressed.append(label)

    if not differing:
        return "identical_to_default", differing, expressed, unexpressed
    if expressed:
        return "tank_expressed", differing, expressed, unexpressed
    return "tank_unexpressed_only", differing, expressed, unexpressed


def run_paired_interpreter_ablation(
    *,
    genome: CPPNGenome,
    interpreter_genome: InterpreterGenome,
    cfg: InterpreterEvolutionConfig,
    homogeneous_tissue: bool = False,
    axial_only: bool = False,
    default_arm_cache: dict[tuple[str, bool, bool], dict] | None = None,
) -> dict:
    """Compare (genome, evolved_interp) vs (genome, default_interp) on one common window."""
    cppn_hash = _canonical_genome_hash(genome)
    cache_key = (cppn_hash, bool(homogeneous_tissue), bool(axial_only))

    if default_arm_cache is not None and cache_key in default_arm_cache:
        default_raw = default_arm_cache[cache_key]
    else:
        default_raw = _run_two_tank_arm(
            genome,
            _DEFAULT_INTERP_15,
            cfg=cfg,
            homogeneous_tissue=homogeneous_tissue,
            axial_only=axial_only,
        )
        if default_arm_cache is not None:
            default_arm_cache[cache_key] = default_raw

    if interpreter_genome == _DEFAULT_INTERP_15:
        evolved_raw = default_raw
    else:
        evolved_raw = _run_two_tank_arm(
            genome,
            interpreter_genome,
            cfg=cfg,
            homogeneous_tissue=homogeneous_tissue,
            axial_only=axial_only,
        )

    t_settle_evolved = max(
        int(evolved_raw["rft"]["last_topo_step"]),
        int(evolved_raw["iso"]["last_topo_step"]),
    )
    t_settle_default = max(
        int(default_raw["rft"]["last_topo_step"]),
        int(default_raw["iso"]["last_topo_step"]),
    )
    t_settle_common = max(t_settle_evolved, t_settle_default)

    observed_profiles = (
        set(evolved_raw["rft"]["observed_profiles"])
        | set(evolved_raw["iso"]["observed_profiles"])
        | set(default_raw["rft"]["observed_profiles"])
        | set(default_raw["iso"]["observed_profiles"])
    )
    expr_class, differing, expressed, unexpressed = _classify_slot_expression(
        interpreter_genome,
        observed_profiles=observed_profiles,
        homogeneous_tissue=homogeneous_tissue,
        axial_only=axial_only,
    )

    evolved_eval = _evaluate_arm_on_window(
        evolved_raw, t_settle_common=t_settle_common, cfg=cfg
    )
    default_eval = _evaluate_arm_on_window(
        default_raw, t_settle_common=t_settle_common, cfg=cfg
    )

    both_ok = evolved_eval["status"] == "ok" and default_eval["status"] == "ok"
    if both_ok:
        pair_status = "ok"
        delta_rft_disp: float | None = float(
            evolved_eval["rft_disp"] - default_eval["rft_disp"]
        )
        delta_anisotropy: float | None = float(
            evolved_eval["anisotropy_ratio"] - default_eval["anisotropy_ratio"]
        )
        delta_mean_abs_bend: float | None = float(
            evolved_eval["mean_abs_bend_post"] - default_eval["mean_abs_bend_post"]
        )
    else:
        statuses = {evolved_eval["status"], default_eval["status"]}
        if "unexpected_reproduce" in statuses:
            pair_status = "unexpected_reproduce"
        elif "failed" in statuses:
            pair_status = "failed"
        elif "extinct" in statuses:
            pair_status = "extinct"
        else:
            pair_status = "unsettled"
        delta_rft_disp = None
        delta_anisotropy = None
        delta_mean_abs_bend = None

    return {
        "status": pair_status,
        "expression_class": expr_class,
        "differing_loci_from_default": int(
            interpreter_genome.differing_loci_from_default()
        ),
        "differing_slots": differing,
        "expressed_differing_slots": expressed,
        "unexpressed_differing_slots": unexpressed,
        "observed_profiles": sorted(observed_profiles),
        "t_settle_evolved": int(t_settle_evolved),
        "t_settle_default": int(t_settle_default),
        "t_settle_common": int(t_settle_common),
        "evolved_arm": evolved_eval,
        "default_arm": default_eval,
        "delta_rft_disp": delta_rft_disp,
        "delta_anisotropy": delta_anisotropy,
        "delta_mean_abs_bend": delta_mean_abs_bend,
    }


def _aggregate_ablation_records(records: list[dict]) -> dict:
    total = len(records)
    by_status: dict[str, int] = {}
    by_expr: dict[str, int] = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_expr[r["expression_class"]] = by_expr.get(r["expression_class"], 0) + 1

    ok_records = [r for r in records if r["status"] == "ok"]
    expressed_ok = [
        r for r in ok_records if r["expression_class"] == "tank_expressed"
    ]
    unexpressed_ok = [
        r for r in ok_records if r["expression_class"] == "tank_unexpressed_only"
    ]

    evolved_rft_disps = [float(r["evolved_arm"]["rft_disp"]) for r in ok_records]
    evolved_bends = [float(r["evolved_arm"]["mean_abs_bend_post"]) for r in ok_records]
    evolved_ratios = [float(r["evolved_arm"]["anisotropy_ratio"]) for r in ok_records]
    max_iso_res = max(
        (
            max(
                float(r["evolved_arm"]["iso_analytical_residual"]),
                float(r["default_arm"]["iso_analytical_residual"]),
            )
            for r in ok_records
        ),
        default=0.0,
    )

    deltas_disp = [float(r["delta_rft_disp"]) for r in expressed_ok]
    deltas_bend = [float(r["delta_mean_abs_bend"]) for r in expressed_ok]
    deltas_ratio = [float(r["delta_anisotropy"]) for r in expressed_ok]
    n_improved = sum(1 for d in deltas_disp if d > 1e-9)
    n_degraded = sum(1 for d in deltas_disp if d < -1e-9)
    n_neutral = len(deltas_disp) - n_improved - n_degraded

    return {
        "total_unique_pairs": total,
        "status_counts": by_status,
        "expression_class_counts": by_expr,
        "ok_pairs": len(ok_records),
        "ok_tank_expressed_pairs": len(expressed_ok),
        "ok_tank_unexpressed_only_pairs": len(unexpressed_ok),
        "evolved_rft_disp_median": (
            float(np.median(evolved_rft_disps)) if evolved_rft_disps else None
        ),
        "evolved_rft_disp_max": (
            float(max(evolved_rft_disps)) if evolved_rft_disps else None
        ),
        "evolved_rft_gt_0_1_count": sum(1 for d in evolved_rft_disps if d > 0.1),
        "evolved_rft_gt_0_3_count": sum(1 for d in evolved_rft_disps if d > 0.3),
        "evolved_anisotropy_median": (
            float(np.median(evolved_ratios)) if evolved_ratios else None
        ),
        "evolved_anisotropy_gt_1_5_count": sum(
            1 for ratio in evolved_ratios if ratio > 1.5
        ),
        "evolved_mean_abs_bend_median": (
            float(np.median(evolved_bends)) if evolved_bends else None
        ),
        "max_iso_analytical_residual": float(max_iso_res),
        "expressed_delta_rft_disp_median": (
            float(np.median(deltas_disp)) if deltas_disp else None
        ),
        "expressed_delta_rft_disp_mean": (
            float(np.mean(deltas_disp)) if deltas_disp else None
        ),
        "expressed_delta_rft_disp_min": (
            float(min(deltas_disp)) if deltas_disp else None
        ),
        "expressed_delta_rft_disp_max": (
            float(max(deltas_disp)) if deltas_disp else None
        ),
        "expressed_delta_bend_median": (
            float(np.median(deltas_bend)) if deltas_bend else None
        ),
        "expressed_delta_anisotropy_median": (
            float(np.median(deltas_ratio)) if deltas_ratio else None
        ),
        "expressed_improved_count": int(n_improved),
        "expressed_degraded_count": int(n_degraded),
        "expressed_neutral_count": int(n_neutral),
    }


def _plot_step3c_comparison(
    out_path: Path,
    *,
    cond_summaries: dict[str, dict],
    ablation_by_cond: dict[str, list[dict]],
    founder_rft_disp: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=150)
    conds = list(STEP3C_CONDITIONS)
    x = np.arange(len(conds))
    labels = [c.label for c in conds]
    colors = [c.color for c in conds]

    # Panel A: Survival & total births (per-seed points + median)
    ax = axes[0, 0]
    all_births: list[float] = []
    for i, c in enumerate(conds):
        runs = cond_summaries[c.name]["runs"]
        births = [float(r["agent_births"]) for r in runs]
        all_births.extend(births)
        jitter = np.linspace(-0.14, 0.14, len(births)) if len(births) > 1 else np.array([0.0])
        ax.scatter(
            np.full(len(births), i) + jitter,
            births,
            color=c.color,
            alpha=0.65,
            s=36,
            zorder=3,
        )
        med = float(np.median(births)) if births else 0.0
        ax.hlines(med, i - 0.24, i + 0.24, color="black", linewidth=2.2, zorder=4)
    ymax_a = max(all_births, default=1.0)
    ax.set_ylim(-0.05 * max(ymax_a, 1.0), max(ymax_a * 1.28, 1.0))
    for i, c in enumerate(conds):
        runs = cond_summaries[c.name]["runs"]
        surv = sum(1 for r in runs if not r["extinct"])
        top_y = max((float(r["agent_births"]) for r in runs), default=0.0)
        ax.text(
            i,
            top_y + max(ymax_a, 1.0) * 0.07,
            f"surv {surv}/{len(runs)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Total agent births")
    ax.set_title("A. Ecology survival & reproduction turnover")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Final surviving InterpreterGenome differing loci (per-seed mean + max)
    ax = axes[0, 1]
    all_loci: list[float] = []
    for i, c in enumerate(conds):
        runs = cond_summaries[c.name]["runs"]
        means = [float(r.get("final_mean_interpreter_differing_loci", 0.0)) for r in runs]
        all_loci.extend(means)
        jitter = np.linspace(-0.14, 0.14, len(means)) if len(means) > 1 else np.array([0.0])
        ax.scatter(
            np.full(len(means), i) + jitter,
            means,
            color=c.color,
            alpha=0.7,
            s=36,
            zorder=3,
        )
        med = float(np.median(means)) if means else 0.0
        ax.hlines(med, i - 0.24, i + 0.24, color="black", linewidth=2.2, zorder=4)
    ymax_b = max(all_loci, default=1.0)
    ax.set_ylim(-0.08 * max(ymax_b, 1.0), max(ymax_b * 1.25, 1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean differing loci from default (max 27)")
    ax.set_title("B. Evolved InterpreterGenome divergence (final alive)")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Isolated zero-kick RFT displacement across surviving unique (CPPN, Interp) pairs
    ax = axes[1, 0]
    disp_lists: list[list[float]] = []
    for i, c in enumerate(conds):
        ok_disps = [
            float(r["evolved_arm"]["rft_disp"])
            for r in ablation_by_cond[c.name]
            if r["status"] == "ok"
        ]
        disp_lists.append(ok_disps)
        if ok_disps:
            rng = np.random.default_rng(100 + i)
            jx = rng.uniform(-0.16, 0.16, size=len(ok_disps))
            ax.scatter(
                np.full(len(ok_disps), i) + jx,
                ok_disps,
                color=c.color,
                alpha=0.35,
                s=18,
                zorder=3,
            )
            med = float(np.median(ok_disps))
            ax.hlines(med, i - 0.24, i + 0.24, color="black", linewidth=2.2, zorder=4)
    ax.axhline(
        founder_rft_disp,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"Founder ({founder_rft_disp:.4f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Isolated post-dev RFT displacement")
    ax.set_title("C. Isolated RFT swim assay (unique surviving pairs)")
    ax.legend(fontsize=8, loc="upper right")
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
            rng = np.random.default_rng(200 + i)
            jx = rng.uniform(-0.16, 0.16, size=len(deltas))
            ax.scatter(
                np.full(len(deltas), i) + jx,
                deltas,
                color=c.color,
                alpha=0.5,
                s=24,
                zorder=3,
            )
            med = float(np.median(deltas))
            ax.hlines(med, i - 0.24, i + 0.24, color="black", linewidth=2.2, zorder=4)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    if all_deltas:
        lo = min(min(all_deltas), 0.0)
        hi = max(max(all_deltas), 0.0)
        span = max(hi - lo, 0.05)
        ax.set_ylim(lo - 0.18 * span, hi + 0.22 * span)
    ax.set_xticks(ax_x)
    ax.set_xticklabels([c.label for c in ablation_conds], fontsize=8.5)
    ax.set_ylabel("Delta RFT disp (evolved - default interp)")
    ax.set_title("D. Paired wiring-reset ablation (tank-expressed pairs)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Step 3-C: InterpreterGenome in 3-Cell Hinged Bending Ecology (9x9 Half-Plane RFT)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_step3c_suite(
    *,
    cfg: InterpreterEvolutionConfig | None = None,
    out_dir: Path | str = Path("outputs") / "interpreter_ecology_step3c_v1",
    verify_replay: bool = True,
) -> dict:
    """Execute the full Step 3-C 3-condition comparison, wiring audit, and paired ablation."""
    config = InterpreterEvolutionConfig() if cfg is None else cfg
    out_path = Path(out_dir)
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty suite output directory: {out_path}"
        )
    ensure_dir(out_path)

    suite_start = time.monotonic()
    founder = minimal_hinged_bending_founder_genome()
    resource_cfg = config.make_evo_resource_config()
    cost_cfg = config.make_evo_cost_config()
    death_cfg = config.make_evo_death_config()
    phys_cfg = config.make_rft_physics_config()

    # Founder baseline audit & isolated assay
    founder_audit = audit_interpreted_wiring(
        founder.to_dict(), _DEFAULT_INTERP_15.to_dict()
    )
    default_arm_cache: dict[tuple[str, bool, bool], dict] = {}
    founder_ablation = run_paired_interpreter_ablation(
        genome=founder,
        interpreter_genome=_DEFAULT_INTERP_15,
        cfg=config,
        homogeneous_tissue=False,
        axial_only=False,
        default_arm_cache=default_arm_cache,
    )
    founder_rft_disp = (
        float(founder_ablation["evolved_arm"]["rft_disp"])
        if founder_ablation["status"] == "ok"
        else 0.0
    )

    cond_summaries: dict[str, dict] = {}
    ablation_by_cond: dict[str, list[dict]] = {}

    for cond in STEP3C_CONDITIONS:
        cond_runs: list[dict] = []
        unique_pairs: dict[tuple[str, str], tuple[dict, dict]] = {}
        cond_dir = out_path / cond.name
        ensure_dir(cond_dir)

        for seed in config.seeds:
            run_dir = cond_dir / f"seed_{seed:02d}"
            summary = run_single_ecology(
                condition=cond.name,
                seed=int(seed),
                genome=founder.copy(),
                founder_kind="minimal_hinged_bending_founder_3cell",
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
                axial_only=False,
                interpreter_genome=_DEFAULT_INTERP_15,
                interpreter_slot_mutation_prob=(
                    config.interpreter_slot_mutation_prob
                    if cond.interpreter_mutation
                    else 0.0
                ),
                save_final_genomes=True,
                purpose=(
                    f"Step 3-C {cond.name}: InterpreterGenome integration in 3-cell hinged "
                    "RFT bending ecology; mechanism & selection-response comparison"
                ),
            )
            if (
                summary["max_resource_conservation_error"] > _CONSERVATION_TOL
                or summary["max_cell_energy_conservation_error"] > _CONSERVATION_TOL
            ):
                raise RuntimeError(
                    f"Step 3-C conservation error > {_CONSERVATION_TOL} in "
                    f"{cond.name} seed={seed}: "
                    f"res={summary['max_resource_conservation_error']}, "
                    f"cell={summary['max_cell_energy_conservation_error']}"
                )
            cond_runs.append(summary)

            fg_path = run_dir / "final_genomes.json"
            if fg_path.exists():
                rows = json.loads(fg_path.read_text(encoding="utf-8"))
                for row in rows:
                    g_dict = row["genome"]
                    i_dict = row["interpreter_genome"]
                    interp_obj = InterpreterGenome.from_dict(i_dict)
                    key = (str(row["genome_hash"]), interp_obj.canonical_hash())
                    if key not in unique_pairs:
                        unique_pairs[key] = (g_dict, i_dict)

        # Post-hoc slot-aware wiring audit + paired wiring-reset ablation on all unique surviving pairs
        wiring_audits: list[dict] = []
        ablation_records: list[dict] = []
        for (g_hash, i_hash), (g_dict, i_dict) in sorted(unique_pairs.items()):
            audit = audit_interpreted_wiring(g_dict, i_dict)
            audit["genome_hash"] = g_hash
            audit["interpreter_hash"] = i_hash
            wiring_audits.append(audit)

            g_obj = CPPNGenome.from_dict(g_dict)
            i_obj = InterpreterGenome.from_dict(i_dict)
            abl = run_paired_interpreter_ablation(
                genome=g_obj,
                interpreter_genome=i_obj,
                cfg=config,
                homogeneous_tissue=False,
                axial_only=False,
                default_arm_cache=default_arm_cache,
            )
            abl["genome_hash"] = g_hash
            abl["interpreter_hash"] = i_hash
            ablation_records.append(abl)

        ablation_by_cond[cond.name] = ablation_records
        _write_json(cond_dir / "wiring_audits.json", wiring_audits)
        _write_json(cond_dir / "paired_ablation.json", ablation_records)

        n_runs = len(cond_runs)
        n_pairs = len(wiring_audits)
        cond_summaries[cond.name] = {
            "condition": cond.name,
            "cppn_mutation": cond.cppn_mutation,
            "interpreter_mutation": cond.interpreter_mutation,
            "total_runs": n_runs,
            "completed_runs": sum(1 for r in cond_runs if r["status"] == "completed"),
            "failed_runs": sum(1 for r in cond_runs if r["status"] != "completed"),
            "surviving_runs": sum(1 for r in cond_runs if not r["extinct"]),
            "replay_exact_matches": sum(
                1 for r in cond_runs if r["replay_exact_match"] is True
            ),
            "max_resource_conservation_error": max(
                (float(r["max_resource_conservation_error"]) for r in cond_runs),
                default=0.0,
            ),
            "max_cell_energy_conservation_error": max(
                (float(r["max_cell_energy_conservation_error"]) for r in cond_runs),
                default=0.0,
            ),
            "non_stem_agent_births_total": sum(
                int(r.get("non_stem_agent_births", 0)) for r in cond_runs
            ),
            "agent_births_median": float(
                np.median([float(r["agent_births"]) for r in cond_runs])
            ),
            "final_active_agents_median": float(
                np.median([float(r["final_active_agents"]) for r in cond_runs])
            ),
            "final_cells_median": float(
                np.median([float(r["final_cells"]) for r in cond_runs])
            ),
            "max_generation_median": float(
                np.median([float(r["max_generation"]) for r in cond_runs])
            ),
            "mean_abs_applied_bend_median": float(
                np.median([float(r.get("mean_abs_applied_bend", 0.0)) for r in cond_runs])
            ),
            "interpreter_mutations_total": sum(
                int(r.get("interpreter_mutations_total", 0)) for r in cond_runs
            ),
            "final_mean_interpreter_differing_loci_median": float(
                np.median(
                    [
                        float(r.get("final_mean_interpreter_differing_loci", 0.0))
                        for r in cond_runs
                    ]
                )
            ),
            "final_max_interpreter_differing_loci_max": max(
                (
                    int(r.get("final_max_interpreter_differing_loci", 0))
                    for r in cond_runs
                ),
                default=0,
            ),
            "wiring_audit_summary": {
                "total_unique_pairs": n_pairs,
                "any_bend_active_count": sum(
                    1 for a in wiring_audits if a["any_bend_active"]
                ),
                "any_bend_dynamic_count": sum(
                    1 for a in wiring_audits if a["any_bend_dynamic"]
                ),
                "any_bend_remapped_count": sum(
                    1 for a in wiring_audits if a["any_bend_remapped"]
                ),
                "p0_bend_dynamic_count": sum(
                    1 for a in wiring_audits if a["p0_bend_dynamic"]
                ),
                "p1_bend_dynamic_count": sum(
                    1 for a in wiring_audits if a["p1_bend_dynamic"]
                ),
                "any_profile_logits_active_count": sum(
                    1 for a in wiring_audits if a["any_profile_logits_active"]
                ),
                "any_profile_logits_remapped_count": sum(
                    1 for a in wiring_audits if a["any_profile_logits_remapped"]
                ),
                "mutated_interpreter_pairs_count": sum(
                    1 for a in wiring_audits if a["differing_loci_from_default"] > 0
                ),
            },
            "ablation_summary": _aggregate_ablation_records(ablation_records),
            "runs": cond_runs,
        }

    plot_path = out_path / "step3c_interpreter_comparison.png"
    _plot_step3c_comparison(
        plot_path,
        cond_summaries=cond_summaries,
        ablation_by_cond=ablation_by_cond,
        founder_rft_disp=founder_rft_disp,
    )

    root = Path(__file__).resolve().parents[2]
    suite_summary = {
        "step": "Step 3-C",
        "purpose": (
            "InterpreterGenome integration into SharedLifecycleWorld(tissue_bending=True): "
            "3-condition comparison + slot-aware wiring audit + paired wiring-reset ablation "
            "over common post-dev window"
        ),
        "config": asdict(config),
        "founder_audit": founder_audit,
        "founder_ablation": founder_ablation,
        "conditions": cond_summaries,
        "plot_path": str(plot_path),
        "elapsed_seconds": float(time.monotonic() - suite_start),
        "git": _git_provenance(root),
        "source_hashes": _source_hashes(root),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "command": sys.argv,
    }
    _write_json(out_path / "suite_summary.json", suite_summary)
    return suite_summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 3-C InterpreterGenome ecology comparison suite."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs") / "interpreter_ecology_step3c_v1",
        help="Output directory (must not exist or must be empty).",
    )
    parser.add_argument(
        "--evolution-steps",
        type=int,
        default=600,
        help="Control intervals per ecology run.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="Seed integers for each condition.",
    )
    parser.add_argument(
        "--slot-mutation-prob",
        type=float,
        default=0.02,
        help="Per-locus InterpreterGenome mutation probability.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180.0,
        help="Per-run wall-clock safeguard timeout in seconds.",
    )
    parser.add_argument(
        "--no-replay",
        action="store_true",
        help="Skip independent deterministic replay verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = InterpreterEvolutionConfig(
        evolution_steps=int(args.evolution_steps),
        seeds=tuple(int(s) for s in args.seeds),
        interpreter_slot_mutation_prob=float(args.slot_mutation_prob),
        timeout_seconds=float(args.timeout_seconds),
    )
    summary = run_step3c_suite(
        cfg=cfg,
        out_dir=args.out_dir,
        verify_replay=not args.no_replay,
    )
    print(f"Step 3-C suite completed in {summary['elapsed_seconds']:.1f}s -> {args.out_dir}")
    for cname, cdata in summary["conditions"].items():
        abl = cdata["ablation_summary"]
        print(
            f"  {cname}: surv={cdata['surviving_runs']}/{cdata['total_runs']}, "
            f"births_med={cdata['agent_births_median']:.1f}, "
            f"diff_loci_med={cdata['final_mean_interpreter_differing_loci_median']:.2f}, "
            f"pairs={abl['total_unique_pairs']} (expressed_ok={abl['ok_tank_expressed_pairs']}, "
            f"rft_med={abl['evolved_rft_disp_median']}, delta_med={abl['expressed_delta_rft_disp_median']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
