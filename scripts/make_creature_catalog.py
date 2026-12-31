"""Draw a descriptive catalog of creatures already evolved in saved runs.

No evolution is performed. Arena champions are drawn from their recorded frames.
Ecology creatures are drawn as found in the final snapshot, and selected genotypes
are redeveloped from a seed cell with the existing Tank B assay to show motion.

Usage: python -m scripts.make_creature_catalog --out outputs\\creature_catalog_v1
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from visualization.body_drawing import (  # noqa: E402
    Body,
    bond_neighbors,
    connected_pieces,
    draw_body,
)

ARENA_RUNS = (
    ("S6 adhesion", "neat_adhesion_slice6_v1", ("adult_on",)),
    ("S7 taxis", "neat_taxis_slice7_v1", ("train_3dir",)),
    ("S8 omni", "neat_omni_taxis_slice8_v1", ("static_train_3dir", "orbit_4quad_live")),
    ("S9 chase", "neat_long_chase_slice9_v1", ("stage_warp_ccw", "slow_orbit_ccw")),
    ("S10 local", "neat_local_frame_slice10_v2", ("stage_warp_ccw", "slow_orbit_ccw")),
    ("S11 dual", "neat_dual_field_slice11_v1", ("train_discrim_4ep",)),
    ("S12 carry", "neat_tactile_carry_slice12_v1", ("train_carry_4ep",)),
    ("S12-R carry", "neat_tactile_carry_v2_slice12r_v1", ("train_carry_4ep",)),
)
ECOLOGY_RUNS = (
    ("S3 plume", "chemical_plume_slice3_v1"),
    ("S4 soil", "lowkick_olfaction_slice4_opt2_v1"),
    ("S5 mating", "local_mating_slice5_v1"),
)
FOUNDER_ID = "agent-000000"
SHAPES = ("single", "chain", "branched", "sheet")
PROFILE_LABELS = "green: stem (P0)   red: muscle (P1)   blue: skeleton (P2)"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def body_shape(body: Body) -> str:
    """Classify the physical bond graph; it does not describe the current pose."""
    if len(connected_pieces(body)) > 1:
        return "disconnected"
    neighbors = bond_neighbors(body)
    if len(body.ids) == 1:
        return "single"
    if len(body.bonds) >= len(body.ids):
        return "sheet"
    return "branched" if max(map(len, neighbors.values())) > 2 else "chain"


def travel_speed(frames: Sequence[Mapping]) -> float:
    """Net COM displacement per 100 control intervals."""
    first, last = frames[0], frames[-1]
    elapsed = last["interval"] - first["interval"]
    if elapsed <= 0:
        raise ValueError("frames must span at least one control interval")
    return 100.0 * math.dist(first["com"], last["com"]) / elapsed


def split_agents(cells: Sequence[Mapping], bonds: Sequence[Sequence[str]]) -> dict[str, Body]:
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for cell in cells:
        grouped[cell["agent_id"]].append(cell)
    owner = {cell["id"]: cell["agent_id"] for cell in cells}
    agent_bonds: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for a, b in bonds:
        if owner[a] != owner[b]:
            raise ValueError(f"bond crosses agents: {(a, b)}")
        agent_bonds[owner[a]].append((a, b))
    return {
        aid: Body(
            [c["id"] for c in members],
            [[float(x) for x in c["position"]] for c in members],
            [int(c["profile"]) for c in members],
            agent_bonds[aid],
        )
        for aid, members in grouped.items()
    }


def choose_specimens(bodies: Mapping[str, Body]) -> dict[str, str]:
    """Pick the largest and the median-sized agent, breaking ties by agent ID."""
    largest = min(bodies, key=lambda aid: (-len(bodies[aid].ids), aid))
    ordered = sorted(bodies, key=lambda aid: (len(bodies[aid].ids), aid))
    return {"largest": largest, "median": ordered[len(ordered) // 2]}


# --- Data collection -------------------------------------------------------


def _find_frames(node) -> list[list[dict]]:
    if not isinstance(node, dict):
        return []
    found = [node["frames"]] if node.get("frames") else []
    for value in node.values():
        found.extend(_find_frames(value))
    return found


def load_arena(outputs: Path) -> list[dict]:
    items = []
    for label, run, arms in ARENA_RUNS:
        # Replicate "first" only: replicate "repeat" holds the same individuals.
        paths = sorted((outputs / run).glob("*/first/*/seed_*/champion_battery.json"))
        paths = paths or sorted((outputs / run).glob("*/first/*/seed_*/champion_ablation.json"))
        if not paths:
            raise FileNotFoundError(f"no champion records under {outputs / run}")
        for path in paths:
            doc = _load(path)
            episodes = [f for arm in arms if arm in doc for f in _find_frames(doc[arm])]
            if not episodes:
                raise ValueError(f"no recorded frames in {path}")
            frames = max(episodes, key=travel_speed)
            ids = [str(x) for x in doc["cell_ids"]]
            profiles = doc.get("cell_profiles") or doc.get("profiles") or [0] * len(ids)
            if isinstance(profiles, dict):
                profiles = [profiles[cid] for cid in ids]
            body = Body(
                ids,
                frames[0]["positions"],
                [int(p) for p in profiles],
                [(str(b[0]), str(b[1])) for b in doc["bonds"]],
            )
            items.append(
                {
                    "group": label,
                    "condition": path.parent.parent.name,
                    "seed": path.parent.name,
                    "body": body,
                    "frames": frames,
                    "speed": travel_speed(frames),
                }
            )
    return items


def _config_for(run: str, data: Mapping):
    from experiments.shared_lifecycle.chemical_plume_evolution import (
        ChemicalPlumeEvolutionConfig,
    )
    from experiments.shared_lifecycle.local_mating_evolution import (
        LocalMatingEvolutionConfig,
    )
    from experiments.shared_lifecycle.lowkick_olfaction_evolution import (
        LowKickOlfactionConfig,
    )

    if run.startswith("local_mating"):
        return LocalMatingEvolutionConfig.from_dict(data).base_config
    if run.startswith("lowkick"):
        return LowKickOlfactionConfig.from_dict(data)
    return ChemicalPlumeEvolutionConfig.from_dict(data)


def load_ecology(outputs: Path) -> tuple[list[dict], list[dict]]:
    """Return per-run wild populations and the specimens selected from them."""
    runs, specimens = [], []
    for label, run in ECOLOGY_RUNS:
        config = _load(outputs / run / "suite_manifest.json")["config"]
        paths = sorted((outputs / run / "runs").glob("*/seed_*/final_snapshot.json"))
        if not paths:
            raise FileNotFoundError(f"no ecology snapshots under {outputs / run}")
        for path in paths:
            snap = _load(path)
            agents = split_agents(snap["cells"], snap["bonds"])
            pieces = {aid: connected_pieces(b) for aid, b in agents.items()}
            bodies = {aid: p[0] for aid, p in pieces.items()}
            record = {
                "group": label,
                "condition": path.parent.parent.name,
                "seed": path.parent.name,
                "bodies": bodies,
                "fragmented_agents": sum(len(p) > 1 for p in pieces.values()),
                "max_agent_cells": max((len(b.ids) for b in agents.values()), default=0),
            }
            runs.append(record)
            if not bodies:
                continue
            genomes = {g["id"]: g for g in _load(path.parent / "final_genomes.json")}
            for role, aid in choose_specimens(bodies).items():
                specimens.append(
                    {
                        **{k: record[k] for k in ("group", "condition", "seed")},
                        "role": role,
                        "agent_id": aid,
                        "generation": genomes[aid]["generation"],
                        "genome_hash": genomes[aid]["genome_hash"],
                        "wild": bodies[aid],
                        "agent_cells": len(agents[aid].ids),
                        "task": {
                            "run": run,
                            "config": config,
                            "genome": genomes[aid]["genome"],
                            "interpreter": genomes[aid]["interpreter_genome"],
                            "zero_byproduct": snap["zero_byproduct_inputs"],
                            "homogeneous": snap["homogeneous_tissue"],
                            "axial_only": snap["axial_only"],
                        },
                    }
                )
    return runs, specimens


def redevelop(task: Mapping) -> dict:
    """Regrow one genotype with the unchanged Tank B assay while recording frames."""
    from experiments.shared_lifecycle import interpreter_ecology_evolution as tank
    from experiments.shared_lifecycle.chemical_plume_evolution import (
        _compute_tank_b_arm_raw,
    )

    frames: list[dict] = []
    base = tank.SharedLifecycleWorld

    class RecordingWorld(base):
        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            snap = self.snapshot()
            frames.append({"cells": snap["cells"], "bonds": snap["bonds"], "interval": self.time})
            return result

    cfg = _config_for(task["run"], task["config"])
    with mock.patch.object(tank, "SharedLifecycleWorld", RecordingWorld):
        result, _ = _compute_tank_b_arm_raw(
            task["genome"],
            task["interpreter"],
            homogeneous_tissue=task["homogeneous"],
            axial_only=task["axial_only"],
            zero_byproduct_inputs=task["zero_byproduct"],
            tank_b_cost=cfg.make_tank_b_cost_config(use_capability_cost=True),
            cfg=cfg,
        )
    # Follow only the redeveloped founder; its offspring are separate Agents.
    founder = []
    for frame in frames:
        body = split_agents(frame["cells"], frame["bonds"]).get(FOUNDER_ID)
        if body is None:
            break
        body = connected_pieces(body)[0]
        xs, ys = zip(*body.positions)
        founder.append(
            {
                "interval": frame["interval"],
                "body": body,
                "com": [sum(xs) / len(xs), sum(ys) / len(ys)],
            }
        )
    if not founder:
        raise RuntimeError("redeveloped founder left no recorded frame")
    return {
        "status": result["status"],
        "failure_reason": result.get("failure_reason"),
        "assay_peak_cells": result["peak_cells"],
        "founder": founder,
        "total_agents_seen": len({c["agent_id"] for f in frames for c in f["cells"]}),
    }


# --- Drawing ---------------------------------------------------------------


def _style(ax, half: float) -> None:
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color("#dddddd")


def _sheet(items: Sequence[Mapping], columns: int, title: str, path: Path) -> None:
    rows = math.ceil(len(items) / columns)
    half = _half([item["body"] for item in items])
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * 1.45, rows * 1.7 + 0.6), squeeze=False, layout="constrained"
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, items):
        ax.axis("on")
        draw_body(ax, item["body"], line_width=min(1.0, 7.0 / half))
        _style(ax, half)
        ax.set_title(item["label"], fontsize=6)
    fig.suptitle(f"{title}\nall panels share one scale; {PROFILE_LABELS}", fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_populations(runs: Sequence[Mapping], arena: Sequence[Mapping], path: Path) -> None:
    bins = [(1, 1), (2, 3), (4, 6), (7, 7), (8, 12), (13, 99)]
    names = ["1", "2-3", "4-6", "7", "8-12", "13+"]
    groups = {
        f"arena champions (n={len(arena)})": [i["body"] for i in arena],
    }
    for label, _ in ECOLOGY_RUNS:
        found = [b for r in runs if r["group"] == label for b in r["bodies"].values()]
        groups[f"ecology {label} (n={len(found)})"] = found
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, keys, count in (
        (axes[0], names, lambda b: names[next(i for i, (lo, hi) in enumerate(bins) if lo <= len(b.ids) <= hi)]),
        (axes[1], SHAPES, body_shape),
    ):
        width = 0.8 / len(groups)
        for k, (label, bodies) in enumerate(groups.items()):
            tally = Counter(count(b) for b in bodies)
            ax.bar(
                [i + k * width for i in range(len(keys))],
                [100 * tally[key] / len(bodies) for key in keys],
                width,
                label=label,
            )
        ax.set_xticks([i + 1.5 * width for i in range(len(keys))], keys)
        ax.set_ylabel("% of individuals")
    axes[0].set_title("cells per individual")
    axes[1].set_title("bond graph shape")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def animate(items: Sequence[Mapping], title: str, path: Path, *, columns: int = 4, n_frames: int = 60) -> None:
    """Animate world-frame motion; every panel uses the same scale."""
    rows = math.ceil(len(items) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.7, rows * 2.9 + 0.5), squeeze=False)
    half = 0.0
    centers = []
    for item in items:
        pts = [p for f in item["motion"] for p in f["body"].positions]
        lo = [min(p[k] for p in pts) for k in (0, 1)]
        hi = [max(p[k] for p in pts) for k in (0, 1)]
        centers.append([(a + b) / 2 for a, b in zip(lo, hi)])
        half = max(half, max(b - a for a, b in zip(lo, hi)) / 2 + 0.8)

    def update(k: int):
        for ax in axes.flat:
            ax.clear()
            ax.axis("off")
        for ax, item, c in zip(axes.flat, items, centers):
            motion = item["motion"]
            frame = motion[round(k * (len(motion) - 1) / (n_frames - 1))]
            ax.axis("on")
            ax.plot(*zip(*[f["com"] for f in motion]), color="#ff9f1c", lw=0.8, zorder=1)
            draw_body(ax, frame["body"], line_width=min(1.0, 8.0 / half), center=False)
            _style(ax, half)
            ax.set(xlim=(c[0] - half, c[0] + half), ylim=(c[1] - half, c[1] + half))
            ax.set_title(f"{item['label']}\nt={frame['interval']}", fontsize=7)

    fig.suptitle(f"{title}\norange: centre-of-mass path; one shared scale", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    animation.FuncAnimation(fig, update, frames=n_frames).save(
        path, writer=animation.PillowWriter(fps=12), dpi=80
    )
    plt.close(fig)


def _half(bodies: Sequence[Body]) -> float:
    reach = 0.0
    for b in bodies:
        cx = sum(p[0] for p in b.positions) / len(b.positions)
        cy = sum(p[1] for p in b.positions) / len(b.positions)
        reach = max(reach, *(max(abs(x - cx), abs(y - cy)) for x, y in b.positions))
    return reach + 0.8


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    arena = load_arena(args.outputs)
    runs, specimens = load_ecology(args.outputs)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        grown = list(pool.map(redevelop, [s["task"] for s in specimens]))
    for spec, result in zip(specimens, grown):
        founder = result.pop("founder")
        peak = max(founder, key=lambda f: len(f["body"].ids))
        # Development shifts the COM, so measure travel only after the last size change.
        final_n = len(founder[-1]["body"].ids)
        start = len(founder) - 1
        while start and len(founder[start - 1]["body"].ids) == final_n:
            start -= 1
        settled = founder[start:]
        spec.update(
            result,
            motion=founder,
            tank=peak["body"],
            settled_intervals=len(settled) - 1,
            speed=travel_speed(settled) if len(settled) > 20 else None,
        )

    def tag(i: Mapping) -> str:
        return f"{i['group']} {i['condition'][:14]} {i['seed'][-1]}"

    _sheet(
        [{**i, "label": f"{tag(i)}\n{len(i['body'].ids)}c  v={i['speed']:.2f}"} for i in arena],
        12,
        "Isolated-arena champions (one per run); v = best recorded net travel / 100 intervals",
        args.out / "01_arena_champions.png",
    )
    largest = [s for s in specimens if s["role"] == "largest"]
    for name, key, title in (
        ("02_ecology_wild_largest.png", "wild", "Ecology: LARGEST CONNECTED body alive at the end of each run (not typical)"),
        ("03_ecology_regrown_largest.png", "tank", "Same genotypes regrown from one seed cell in the Tank B assay (peak size)"),
    ):
        _sheet(
            [{**s, "body": s[key], "label": f"{tag(s)}\n{len(s[key].ids)}c g{s['generation']}"} for s in largest],
            9,
            title,
            args.out / name,
        )
    plot_populations(runs, arena, args.out / "04_size_and_shape.png")

    fastest_arena = []
    for label, _, _ in ARENA_RUNS:
        best = max((i for i in arena if i["group"] == label), key=lambda i: i["speed"])
        motion = [
            {
                "interval": f["interval"],
                "com": f["com"],
                "body": Body(best["body"].ids, f["positions"], best["body"].profiles, best["body"].bonds),
            }
            for f in best["frames"]
        ]
        fastest_arena.append({"motion": motion, "label": f"{tag(best)} v={best['speed']:.2f}"})
    animate(fastest_arena, "Fastest recorded champion of each arena slice", args.out / "05_arena_motion.gif")
    unique, seen = [], set()
    for s in sorted(largest, key=lambda s: (-len(s["wild"].ids), s["genome_hash"])):
        if s["genome_hash"] not in seen:
            seen.add(s["genome_hash"])
            unique.append(s)
    animate(
        [{"motion": s["motion"], "label": f"{tag(s)} wild {len(s['wild'].ids)}c"} for s in unique[:8]],
        "Eight largest connected wild ecology bodies, regrown from one seed cell",
        args.out / "06_ecology_motion.gif",
    )

    summary = {
        "arena": [
            {**{k: i[k] for k in ("group", "condition", "seed", "speed")}, "cells": len(i["body"].ids), "shape": body_shape(i["body"])}
            for i in arena
        ],
        "ecology_runs": [
            {
                **{k: r[k] for k in ("group", "condition", "seed")},
                "agents": len(r["bodies"]),
                "fragmented_agents": r["fragmented_agents"],
                "max_agent_cells": r["max_agent_cells"],
                "sizes": dict(sorted(Counter(len(b.ids) for b in r["bodies"].values()).items())),
                "shapes": dict(Counter(body_shape(b) for b in r["bodies"].values())),
            }
            for r in runs
        ],
        "ecology_specimens": [
            {
                **{k: s[k] for k in ("group", "condition", "seed", "role", "agent_id", "generation", "genome_hash", "status", "failure_reason", "total_agents_seen", "settled_intervals", "speed")},
                "agent_cells": s["agent_cells"],
                "assay_peak_cells": s["assay_peak_cells"],
                "wild_cells": len(s["wild"].ids),
                "wild_shape": body_shape(s["wild"]),
                "tank_peak_cells": len(s["tank"].ids),
                "tank_shape": body_shape(s["tank"]),
                "tank_profiles": dict(Counter(s["tank"].profiles)),
            }
            for s in specimens
        ],
    }
    (args.out / "catalog.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf-8")
    print(f"arena={len(arena)} ecology_runs={len(runs)} specimens={len(specimens)} -> {args.out}")


if __name__ == "__main__":
    main()
