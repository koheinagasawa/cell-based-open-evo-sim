"""Deterministic tests for the two-habitat divergence experiment."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
import math

import pytest

from experiments.shared_lifecycle import feeding_growth_evolution as fg
from experiments.shared_lifecycle import habitat_divergence_evolution as hd


# --- Translation -------------------------------------------------------------


def _record(positions: dict[str, tuple[float, float]], cut: tuple[str, str] | None = None):
    ids = sorted(positions)
    bonds = [[a, b, False] for a, b in zip(ids, ids[1:]) if (a, b) != cut]
    return {"ids": ids, "positions": [list(positions[i]) for i in ids], "bonds": bonds}


LINE = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (2.0, 0.0), "d": (3.0, 0.0)}


def _shift(cells, dx, dy=0.0):
    return {k: (x + dx, y + dy) for k, (x, y) in cells.items()}


def test_translation_sums_window_vectors_and_includes_the_last_window():
    path = [_record(_shift(LINE, x)) for x in (0.0, 0.0, 0.0, 6.0)]
    assert fg.chained_translation(path) == (6.0, 3, 0)
    there_and_back = [_record(_shift(LINE, x)) for x in (0.0, 5.0, 0.0)]
    assert fg.chained_translation(there_and_back) == (0.0, 2, 0)


def test_rotation_opposite_motion_growth_and_rear_death_are_not_translation():
    turned = {k: (1.5, x - 1.5) for k, (x, _) in LINE.items()}
    length, windows, empty = fg.chained_translation([_record(LINE), _record(turned)])
    assert length == pytest.approx(0.0, abs=1e-12) and (windows, empty) == (1, 0)

    stretched = {"a": (-12.0, 0.0), "b": (1.0, 0.0), "c": (2.0, 0.0), "d": (15.0, 0.0)}
    assert fg.chained_translation([_record(LINE), _record(stretched)])[0] == 0.0

    grown = {**LINE, "e": (4.0, 0.0), "f": (5.0, 0.0)}
    rear_dead = {k: v for k, v in grown.items() if k not in ("a", "b")}
    path = [_record(LINE), _record(grown), _record(rear_dead)]
    assert fg.chained_translation(path) == (0.0, 2, 0)


def test_only_the_largest_piece_is_followed_and_empty_windows_are_reported():
    start = _record({**LINE, "e": (9.0, 0.0)}, cut=("d", "e"))
    moved = _record({**LINE, "e": (99.0, 0.0)}, cut=("d", "e"))
    assert fg.chained_translation([start, moved]) == (0.0, 1, 0)

    replaced = _record({"x": (50.0, 0.0), "y": (51.0, 0.0)})
    assert fg.chained_translation([_record(LINE), replaced]) == (None, 0, 1)
    assert fg.chained_translation([_record(LINE)]) == (None, 0, 0)


# --- Late probe on the real World --------------------------------------------


def _small(**changes) -> fg.FeedingGrowthConfig:
    base = replace(
        hd.habitat_config("slow", seed=5),
        population_size=4,
        generations=1,
        selected_parents=2,
        control_steps=260,
        max_cells=24,
        patch_tiles=21,
    )
    return replace(base, **changes)


@pytest.fixture(scope="module")
def mover():
    """An unselected calibration genotype whose late intake depends on motion."""
    config = hd.habitat_config("slow", seed=7)
    return fg.initial_population(config)[0][1].to_cppn(), config


def test_probe_is_optional_and_stopping_motion_keeps_the_same_past(mover, monkeypatch):
    genome, config = mover
    config = replace(config, control_steps=300)
    applied: dict[bool, list[float]] = {}
    real_step = fg.SharedLifecycleWorld.step

    def recording(stop):
        def step(self, **kwargs):
            real_step(self, **kwargs)
            applied[stop].append(
                max(
                    (abs(v) for v in (*self._applied_commands.values(), *self._applied_bend_commands.values())),
                    default=0.0,
                )
            )

        return step

    plain = fg.grow_in_tank(genome, config)
    results = {}
    for stop in (False, True):
        applied[stop] = []
        monkeypatch.setattr(fg.SharedLifecycleWorld, "step", recording(stop))
        results[stop] = fg.grow_in_tank(
            genome, config, probe=fg.LateProbe(start=200, stop_motion=stop)
        )
    normal, stopped = results[False], results[True]

    late = normal.pop("late")
    assert normal == plain
    assert applied[False][:200] == applied[True][:200]
    assert max(applied[False][200:]) > 0.0 and set(applied[True][200:]) == {0.0}
    assert late["intake"] > stopped["late"]["intake"] > 0.0
    assert late["windows"] == 2


def test_probe_reports_a_body_that_dies_before_the_start():
    config = _small(initial_energy=0.5, tile_capacity=0.01, tile_regen=0.0)
    genome = fg.initial_population(config)[0][0].to_cppn()
    result = fg.grow_in_tank(genome, config, probe=fg.LateProbe(start=200))
    assert result["extinct"] is True and result["status"] == "eligible"
    assert result["late"]["intake"] is None and result["late"]["translation"] is None


# --- Classification -----------------------------------------------------------


def _run(late=100.0, move=0.0, *, status="eligible", cells=40, rod=False):
    return {
        "status": status,
        "late": {"intake": late, "translation": move},
        "shape": {"body_cells": cells, "is_rod": rod},
    }


@pytest.mark.parametrize(
    ("normal", "stopped", "expected"),
    [
        (_run(move=5.0), _run(50.0), "moving_travel"),
        (_run(move=4.99), _run(50.0), "moving_in_place"),
        (_run(), _run(50.1), "spreading"),
        (_run(cells=30), _run(120.0), "spreading"),
        (_run(cells=29), _run(100.0), "other"),
        (_run(rod=True), _run(100.0), "other"),
        # Drifting without needing motion is not covering food.
        (_run(move=5.0), _run(100.0), "other"),
        (_run(9.99), _run(0.0), "undeveloped"),
        (_run(0.0), _run(0.0), "undeveloped"),
        (_run(None, None), _run(None, None), "undeveloped"),
        # A stopped run that failed early must not look like dependence on motion.
        (_run(), _run(4.0, status="ineligible"), "undetermined"),
        (_run(status="ineligible"), _run(), "undetermined"),
        (_run(move=None), _run(10.0), "undetermined"),
    ],
)
def test_classes_are_ordered_and_failures_are_separate(normal, stopped, expected):
    assert hd.classify(normal, stopped) == expected


def test_negative_dependence_is_kept_and_missing_intake_has_none():
    assert hd.motion_dependence(_run(100.0), _run(120.0)) == pytest.approx(-0.2)
    assert hd.motion_dependence(_run(0.0), _run(0.0)) is None
    assert hd.motion_dependence(_run(None), _run(None)) is None


# --- Verdicts -----------------------------------------------------------------


def _counts(moving, spreading):
    """Each argument is (local origin, other origin, generation 0) in the local garden."""
    return {
        "moving_in_slow": dict(zip(("slow", "fast", "generation0"), moving)),
        "spreading_in_fast": dict(zip(("fast", "slow", "generation0"), spreading)),
    }


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([_counts((15, 2, 3), (15, 2, 3))] * 2 + [_counts((0, 0, 0), (0, 0, 0))], "diverged"),
        # The same genotypes only respond to where they are grown.
        ([_counts((15, 15, 3), (15, 15, 3))] * 3, "home_difference_only"),
        # The majority was already present before selection.
        ([_counts((15, 2, 16), (15, 2, 16))] * 3, "home_difference_only"),
        ([_counts((15, 2, 3), (11, 2, 3))] * 3, "not_diverged"),
        ([_counts((15, 2, 3), (15, 2, 3))] * 2, "indeterminate"),
    ],
)
def test_divergence_needs_both_habitats_and_a_common_garden(counts, expected):
    assert hd.judge(counts) == expected


def test_local_adaptation_uses_genotypes_eligible_in_both_gardens():
    def row(origin, slot, garden, intake, status="eligible"):
        return {"origin": origin, "slot": slot, "garden": garden, "intake": intake, "status": status}

    rows = []
    for slot in range(24):
        rows += [row("fast", slot, "fast", 110.0), row("fast", slot, "slow", 10.0)]
        # Counting the 20-unit failure would reverse the comparison of medians.
        failed = slot == 0
        value = 20.0 if failed else (80.0 if slot <= 11 else 120.0)
        rows.append(row("slow", slot, "fast", value, "ineligible" if failed else "eligible"))
        rows.append(row("slow", slot, "slow", 50.0))
    result = hd.local_advantage(rows)
    assert result["fast"]["medians"] == {"fast": 110.0, "slow": 120.0}
    assert result["fast"]["local_wins"] is False and result["slow"]["local_wins"] is True
    assert result["fast"]["valid"] == {"fast": 24, "slow": 23}

    for r in rows:
        if r["origin"] == "slow" and r["slot"] >= 11 and r["garden"] == "slow":
            r["status"] = "ineligible"
    assert hd.local_advantage(rows)["fast"]["local_wins"] is None


# --- Habitats and the full path -------------------------------------------------


def test_habitats_differ_only_in_regrowth():
    slow, fast = (asdict(hd.habitat_config(h, seed=200)) for h in ("slow", "fast"))
    assert {k for k in slow if slow[k] != fast[k]} == {"tile_regen"}
    assert slow["condition"] == "intake_ranking"


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("habitat") / "run"
    hd.run_experiment(
        root, template=_small(), seeds=(5,), max_workers=1, require_physics_backend=None
    )
    return root


def test_small_run_round_trip(small_run, tmp_path):
    report = hd.analyze(small_run, tmp_path / "analysis")
    assert report["verdict"] == "indeterminate"
    # (4 + 4 final + 4 shared ancestors) x 2 gardens x motion on/off
    assert report["measurements"] == 48
    assert report["replays"] and all(r["matches"] for r in report["replays"])
    for name in ("analysis.json", "strategies.png", "progress.png", "foraging.gif"):
        assert (tmp_path / "analysis" / name).stat().st_size > 0


def test_measurement_records_reject_gaps_duplicates_and_mismatched_bodies(small_run):
    evolution = fg.load_suite(small_run / "evolution")
    rows = hd.load_measurements(small_run)
    hd.verify_measurements(evolution, rows)

    with pytest.raises(ValueError, match="missing or duplicate"):
        hd.verify_measurements(evolution, rows[:-1])
    with pytest.raises(ValueError, match="missing or duplicate"):
        hd.verify_measurements(evolution, [*rows, rows[0]])
    changed = copy.deepcopy(rows)
    target = next(r for r in changed if r["origin"] == r["garden"] and not r["stop_motion"])
    target["intake"] += 1.0
    with pytest.raises(ValueError, match="differs from the evolution record"):
        hd.verify_measurements(evolution, changed)


def test_shared_ancestors_must_match_by_genotype_but_not_by_intake(small_run):
    evolution = fg.load_suite(small_run / "evolution")
    changed = copy.deepcopy(evolution)
    first = next(r for r in changed[("fast", 5)] if r["generation"] == 0)
    first["intake"] += 1.0
    hd.verify_shared_ancestors(changed)
    first["genotype"] = json.loads(json.dumps(first["genotype"]))
    first["genotype"]["connections"][0]["weight"] = math.pi
    with pytest.raises(ValueError, match="generation 0"):
        hd.verify_shared_ancestors(changed)
