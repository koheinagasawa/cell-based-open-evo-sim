"""Deterministic tests for the feeding-growth selection experiment."""

from __future__ import annotations

import copy
from dataclasses import replace
import json

import numpy as np
import pytest

from experiments.body_observation import arena_common as ac
from experiments.shared_lifecycle import feeding_growth_evolution as fg
from simulation.physics.inertial import PhysicsFailure


def _chain_record(n: int, *, adhesion: int = 0, gap: int | None = None) -> dict:
    """A lineage chain; optionally cut before cell ``gap``, plus skip-one adhesions."""
    ids = [f"cell-{i:06d}" for i in range(n)]
    bonds = [[ids[i], ids[i + 1], False] for i in range(n - 1) if i + 1 != gap]
    bonds += [[ids[2 * i], ids[2 * i + 2], True] for i in range(adhesion)]
    return {"ids": ids, "positions": [[float(i), 0.0] for i in range(n)], "bonds": bonds}


def test_shape_boundaries_separate_branching_from_adhesion():
    assert fg.shape_metrics(_chain_record(20, adhesion=3))["is_rod"] is True
    assert fg.shape_metrics(_chain_record(20, adhesion=4))["is_rod"] is False

    branched = _chain_record(20)
    # Move the last cell onto cell 5, giving it lineage degree three.
    branched["bonds"][-1] = [branched["ids"][5], branched["ids"][19], False]
    shape = fg.shape_metrics(branched)
    assert (shape["branch_cells"], shape["is_rod"]) == (1, False)
    assert shape["is_large_branched"] is False

    adhesive = fg.shape_metrics(_chain_record(40, adhesion=15))
    assert (adhesive["branch_cells"], adhesive["is_large_branched"]) == (0, False)


def test_fragments_are_not_summed_and_ties_use_the_earliest_cell():
    shape = fg.shape_metrics(_chain_record(30, gap=15))
    assert (shape["agent_cells"], shape["body_cells"], shape["pieces"]) == (30, 15, 2)

    tied = _chain_record(60, gap=30)
    # Only the later 30-cell piece is branched, so the tie must hide it.
    tied["bonds"][-1] = [tied["ids"][40], tied["ids"][59], False]
    assert fg.shape_metrics(tied)["is_large_branched"] is False

    empty = fg.shape_metrics({"ids": [], "positions": [], "bonds": []})
    assert (empty["body_cells"], empty["pieces"], empty["is_large_branched"]) == (0, 0, False)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([(2, 15, 3), (1, 12, 4), (3, 5, 2)], "increased"),
        # Growth that the control matches is not a selection effect.
        ([(2, 15, 16), (2, 15, 15), (2, 15, 3)], "no_advantage_over_control"),
        ([(2, 11, 3), (2, 11, 3), (2, 11, 3)], "neither_criterion_met"),
        ([(13, 12, 3), (13, 12, 3), (2, 15, 3)], "neither_criterion_met"),
        ([(2, 15, 3), (1, 12, 4)], "indeterminate"),
    ],
)
def test_verdict_uses_generation_zero_and_paired_control(counts, expected):
    rows = [
        {"seed": k, "generation0": g0, "final": final, "control_final": control}
        for k, (g0, final, control) in enumerate(counts)
    ]
    assert fg.judge(rows) == expected


def _small(**changes) -> fg.FeedingGrowthConfig:
    base = fg.FeedingGrowthConfig(
        population_size=4,
        generations=1,
        selected_parents=2,
        control_steps=20,
    )
    return replace(base, **changes)


def test_ranking_value_is_intake_or_fresh_random_and_never_shape():
    evaluation = {"status": "eligible", "intake": 123.25, "shape": {"branch_cells": 9}}
    intake = _small(condition="intake_ranking")
    assert fg.ranking_value(evaluation, intake, 0) == 123.25
    plain = {**evaluation, "shape": {"branch_cells": 0}}
    assert fg.ranking_value(plain, intake, 7) == 123.25

    control = _small(condition="random_ranking")
    values = [fg.ranking_value(evaluation, control, k) for k in range(5)]
    assert len(set(values)) == 5
    assert values == [
        fg.ranking_value({**evaluation, "intake": 0.0}, control, k) for k in range(5)
    ]
    assert fg.ranking_value({**evaluation, "status": "ineligible"}, control, 0) is None


def test_evaluation_failures_are_kept_distinct(monkeypatch):
    config = _small()
    genome = fg.initial_population(config)[0][0]

    def fail_with(exc):
        def step(self, *, deadline=None):
            raise exc

        monkeypatch.setattr(fg.SharedLifecycleWorld, "step", step)

    def physics(reason):
        return PhysicsFailure(reason, "after", (), np.zeros((1, 2)), np.zeros((1, 2)))

    fail_with(physics("bond_limit"))
    result = fg.grow_in_tank(genome.to_cppn(), config)
    assert (result["status"], result["reason"]) == ("ineligible", "bond_limit")

    for exc in (physics("nonfinite_calculation"), TimeoutError("late"), ValueError("bad")):
        fail_with(exc)
        with pytest.raises(type(exc)):
            fg.grow_in_tank(genome.to_cppn(), config)


def test_starved_body_is_eligible_with_its_real_intake():
    config = _small(initial_energy=0.5, tile_capacity=0.01, tile_regen=0.0)
    genome = fg.initial_population(config)[0][0]
    result = fg.grow_in_tank(genome.to_cppn(), config)
    assert result["status"] == "eligible" and result["extinct"] is True
    assert result["body"]["ids"] == []
    assert 0.0 < result["intake"] < 0.5


def test_generation_with_fewer_than_two_eligible_candidates_fails(monkeypatch, tmp_path):
    config = _small()
    calls = iter(range(100))
    real = fg.grow_in_tank

    def mostly_ineligible(genome, cfg, **kwargs):
        result = real(genome, cfg, **kwargs)
        if next(calls) > 0:
            result.update(status="ineligible", reason="bond_limit")
        return result

    monkeypatch.setattr(fg, "grow_in_tank", mostly_ineligible)
    with pytest.raises(ac.LocomotionSelectionFailure, match="fewer_than_two_eligible"):
        fg.run_trial(config, tmp_path / "trial")
    status = json.loads((tmp_path / "trial" / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"


@pytest.fixture(scope="module")
def small_suite(tmp_path_factory):
    root = tmp_path_factory.mktemp("feeding") / "suite"
    fg.run_suite(
        root, template=_small(), seeds=(5,), max_workers=1, require_physics_backend=None
    )
    return root


def test_small_suite_round_trip_and_analysis(small_suite, tmp_path):
    report = fg.analyze_suite(small_suite, tmp_path / "analysis")
    assert report["verdict"] == "indeterminate"
    assert report["candidates_verified"] == 16
    assert {r["replay_matches"] for r in report["replays"]} == {True}

    trials = fg.load_suite(small_suite)
    selected, control = trials[("intake_ranking", 5)], trials[("random_ranking", 5)]
    for a, b in zip(selected[:4], control[:4]):
        assert a["genotype"] == b["genotype"]
        assert a["intake"] == b["intake"] and a["body"] == b["body"]
    assert all(r["training_score"] == r["intake"] for r in selected if r["status"] == "eligible")
    assert {r["interpreter_genotype"]["raw_size"] for r in selected} == {15}
    for name in ("final_bodies_intake_ranking.png", "final_bodies_random_ranking.png", "progress.png", "growth.gif", "analysis.json"):
        assert (tmp_path / "analysis" / name).stat().st_size > 0


def test_verification_detects_a_changed_adhesion_label(small_suite):
    trials = fg.load_suite(small_suite)
    rows = copy.deepcopy(trials[("intake_ranking", 5)])
    target = next(r for r in rows if r["body"]["bonds"])
    target["body"]["bonds"][0][2] = not target["body"]["bonds"][0][2]
    with pytest.raises(ValueError, match="shape metrics"):
        fg.verify_candidates(rows)
