"""Deterministic tests for the scarce-habitat swimming experiment."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
import time

import pytest

from experiments.body_observation import arena_common as ac
from experiments.shared_lifecycle import feeding_growth_evolution as fg
from experiments.shared_lifecycle import habitat_divergence_evolution as hd
from experiments.shared_lifecycle import swimming_niche_evolution as sn
from simulation.cppn import ConnectionGene, CPPNGenome, NodeGene
from simulation.shared_lifecycle import ResourceGrid, ResourceGridConfig


# --- Conditions and verdict -------------------------------------------------------


def test_niche_changes_only_the_agreed_conditions():
    before, now = asdict(hd.habitat_config("slow", seed=300)), asdict(sn.niche_config(seed=300))
    assert {k: now[k] for k in now if now[k] != before[k]} == {
        "generations": 39,
        "control_steps": 2400,
        "patch_tiles": 151,
        "tile_capacity": 3.0,
        "tile_regen": 0.002,
        "maintenance_cost": 0.01,
        "trial_timeout_seconds": 18000.0,
        "suite_timeout_seconds": 18000.0,
    }


def _seeds(met, *, missed=(0, 0)):
    """``met`` seeds pass exactly at the threshold; the rest hold ``missed``."""
    rows = [(12, 11)] * met + [missed] * (6 - met)
    return [{"final": final, "generation0": first} for final, first in rows]


@pytest.mark.parametrize(
    ("swimmers", "expected"),
    [
        (_seeds(4), "repeated"),
        (_seeds(3), "some_seeds"),
        (_seeds(1), "some_seeds"),
        (_seeds(0, missed=(11, 0)), "below_criterion"),
        # Twelve swimmers that were already there before selection are not an increase.
        (_seeds(0, missed=(12, 12)), "below_criterion"),
        (_seeds(0, missed=(0, 5)), "none_detected"),
        (_seeds(4)[:5], "indeterminate"),
    ],
)
def test_verdict_boundaries(swimmers, expected):
    assert sn.judge(swimmers, as_agreed=True) == expected


def test_only_the_agreed_trials_can_be_judged():
    agreed = {("scarce", s): sn.niche_config(seed=s) for s in sn.SEEDS}
    saved = {k: replace(v, trial_timeout_seconds=17999.4) for k, v in agreed.items()}
    assert sn.follows_contract(saved)
    wrong_seed = {k: v for k, v in agreed.items() if k[1] != 305}
    wrong_seed[("scarce", 306)] = sn.niche_config(seed=306)
    assert not sn.follows_contract(wrong_seed)
    short = {k: replace(v, generations=1) for k, v in agreed.items()}
    assert not sn.follows_contract(short)
    assert sn.judge(_seeds(6), as_agreed=False) == "indeterminate"

    gentle = {("scarce", s): sn.niche_config(seed=s, variant="gentle") for s in sn.SEEDS}
    assert (sn.follows_contract(agreed), sn.follows_contract(gentle)) == ("standard", "gentle")
    assert sn.follows_contract({**agreed, ("scarce", 305): gentle[("scarce", 305)]}) is None


def test_gentle_mutation_quarters_only_the_three_probabilities():
    usual = asdict(sn.niche_config(seed=300))
    gentle = asdict(sn.niche_config(seed=300, variant="gentle"))
    assert {k for k in usual if usual[k] != gentle[k]} == {"mutation"}
    assert gentle["mutation"] == {
        **usual["mutation"],
        "weight_probability": 0.05,
        "bias_probability": 0.05,
        "activation_probability": 0.02,
    }


def test_costly_growth_changes_only_the_price_of_a_cell():
    before = asdict(sn.niche_config(seed=300, variant="gentle"))
    now = asdict(sn.niche_config(seed=300, variant="costly_growth"))
    assert {k: (before[k], now[k]) for k in now if now[k] != before[k]} == {
        "bud_cost": (8.0, 12.0)
    }


def _swimmer(**changes):
    body = {
        "strategy": "moving_travel",
        "extinct": False,
        "completed_intervals": 2400,
        "late": {"intake": 180.0, "maintenance": 180.0},
    }
    return {**body, **changes}


def test_self_feeding_needs_the_whole_run_and_its_upkeep():
    assert sn.feeds_itself(_swimmer(), 2400)
    short = {"intake": 179.9, "maintenance": 180.0}
    assert not sn.feeds_itself(_swimmer(late=short), 2400)
    assert not sn.feeds_itself(_swimmer(extinct=True, completed_intervals=1744), 2400)
    assert not sn.feeds_itself(_swimmer(strategy="moving_in_place"), 2400)


# --- World observations this experiment relies on ------------------------------------


def test_diverging_state_is_recorded_as_ineligible():
    config = replace(sn.niche_config(seed=0), control_steps=20)
    source = fg.initial_population(config)[0][0].to_cppn()
    first = source.output_ids[0]  # raw slot 0 feeds State back into the inputs
    genome = CPPNGenome(
        source.input_size,
        source.output_size,
        tuple(NodeGene(n.id, "identity", 1.0) if n.id == first else n for n in source.nodes),
        tuple(
            [c for c in source.connections if c.target != first]
            + [ConnectionGene(i, first, 1e200) for i in range(source.input_size)]
        ),
        source.output_ids,
    )
    result = fg.grow_in_tank(genome, config)
    assert (result["status"], result["reason"]) == ("ineligible", "non_finite_state")
    assert result["completed_intervals"] < 20
    assert fg.ranking_value(result, config, 0) is None


def test_wall_clock_limits_are_interruptions_not_scores():
    config = replace(sn.niche_config(seed=0), control_steps=20)
    genome = fg.initial_population(config)[0][0].to_cppn()
    with pytest.raises(TimeoutError):
        fg.grow_in_tank(genome, config, deadline=time.monotonic() - 1.0)


def test_leaving_the_patch_needs_every_cell_outside_at_one_record():
    grid = ResourceGrid(
        ResourceGridConfig(
            width=151,
            height=151,
            cell_size=1.0,
            capacity=3.0,
            regen_per_interval=0.0,
            max_intake_per_cell=1.0,
        )
    )

    def path(*records):
        return fg.left_patch([{"positions": list(r)} for r in records], grid)

    assert not path([(-75.5, 0.0)])
    assert path([(75.5, 0.0)])
    assert not path([(75.5, 0.0), (74.5, 0.0)])
    assert path([(0.0, 0.0)], [(0.0, 80.0)], [(0.0, 0.0)])
    assert not path([])


def test_motion_stops_exactly_at_the_late_start(monkeypatch):
    config = replace(sn.niche_config(seed=7), control_steps=sn.LATE_START + 50)
    genome = fg.initial_population(config)[0][1].to_cppn()
    real_step = fg.SharedLifecycleWorld.step
    applied: list[tuple[float, float]] = []

    def step(self, **kwargs):
        real_step(self, **kwargs)
        applied.append(
            tuple(
                max((abs(v) for v in commands.values()), default=0.0)
                for commands in (self._applied_commands, self._applied_bend_commands)
            )
        )

    monkeypatch.setattr(fg.SharedLifecycleWorld, "step", step)
    drive = {}
    for stop in (False, True):
        applied.clear()
        fg.grow_in_tank(
            genome, config, probe=fg.LateProbe(start=sn.LATE_START, stop_motion=stop)
        )
        drive[stop] = list(applied)
    assert drive[False][: sn.LATE_START] == drive[True][: sn.LATE_START]
    late = drive[False][sn.LATE_START :]
    assert max(c for c, _ in late) > 0.0 and max(b for _, b in late) > 0.0
    assert set(drive[True][sn.LATE_START :]) == {(0.0, 0.0)}


# --- The full path --------------------------------------------------------------------


def _small(**changes) -> fg.FeedingGrowthConfig:
    base = replace(
        sn.niche_config(seed=5),
        population_size=4,
        generations=1,
        selected_parents=2,
        control_steps=sn.LATE_START + 50,
        max_cells=24,
        patch_tiles=31,
    )
    return replace(base, **changes)


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("niche") / "run"
    return sn.run_experiment(
        root, template=_small(), seeds=(5,), max_workers=1, require_physics_backend=None
    )


def test_small_run_round_trip(small_run, tmp_path):
    report = sn.analyze(small_run, tmp_path / "analysis")
    assert report["verdict"] == "indeterminate"
    assert report["measurements"] == 16  # (4 final + 4 ancestors) x motion on/off
    assert all(r["matches"] for r in report["replays"])
    for name in ("analysis.json", "bodies.csv", "bodies_scarce.png", "foraging.gif"):
        assert (tmp_path / "analysis" / name).stat().st_size > 0


def test_saved_trials_keep_their_config_and_every_source(small_run):
    trial = small_run / "evolution" / "scarce" / "seed_5"
    saved = fg._config_from(trial)
    assert replace(saved, trial_timeout_seconds=18000.0) == _small()
    needed = ("swimming_niche_evolution.py", "structure.py", "neat_omnidirectional_taxis.py")
    for phase in ("evolution", "measurement"):
        manifest = (small_run / phase / "suite.json").read_text(encoding="utf-8")
        assert all(name in manifest for name in needed)


def test_measurements_reject_copied_and_exchanged_stopped_runs(small_run):
    evolution = fg.load_suite(small_run / "evolution")
    rows = hd.load_measurements(small_run)

    def verify(changed):
        hd.verify_measurements(
            evolution, changed, gardens=("scarce",), late_start=sn.LATE_START
        )

    verify(rows)
    stopped = [i for i, r in enumerate(rows) if r["stop_motion"]]

    copied = copy.deepcopy(rows)
    copied[stopped[0]] = {**copied[stopped[0] - 1], "stop_motion": True}
    with pytest.raises(ValueError, match="not measured as planned"):
        verify(copied)

    exchanged = copy.deepcopy(rows)
    a, b = (exchanged[i] for i in stopped[:2])
    a["slot"], b["slot"] = b["slot"], a["slot"]
    with pytest.raises(ValueError, match="not measured as planned"):
        verify(exchanged)

    with pytest.raises(ValueError, match="missing or duplicate"):
        verify(rows[:-1])
    lacking = copy.deepcopy(rows)
    del lacking[0]["late"]["outside"]
    with pytest.raises(ValueError, match="lacks the late"):
        sn.verify_late_fields(lacking)


def test_ranking_by_anything_but_food_is_rejected(small_run):
    evolution = fg.load_suite(small_run / "evolution")
    sn.verify_selection(evolution)
    row = next(r for r in evolution[("scarce", 5)] if r["status"] == "eligible")
    row["training_score"] += 1.0
    with pytest.raises(ValueError, match="not ranked by food"):
        sn.verify_selection(evolution)


def test_measurement_gets_only_the_time_evolution_left(tmp_path, monkeypatch):
    clock = [1000.0]
    given = []

    def suite(out, **kwargs):
        given.append((out.name, kwargs["suite_timeout_seconds"]))
        clock[0] += 60.0

    monkeypatch.setattr(ac, "execute_arena_suite", suite)
    monkeypatch.setattr(hd.time, "perf_counter", lambda: clock[0])
    sn.run_experiment(tmp_path / "a", template=_small(suite_timeout_seconds=100.0), seeds=(5,))
    assert given == [("evolution", 100.0), ("measurement", 40.0)]

    given.clear()
    with pytest.raises(TimeoutError):
        sn.run_experiment(tmp_path / "b", template=_small(suite_timeout_seconds=50.0), seeds=(5,))
    assert [name for name, _ in given] == ["evolution"]


# --- Comparison of mutation strengths ---------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ((1, 1, 1, 1, 1, -1), "increased"),
        ((-1, -1, -1, -1, -1, 1), "decreased"),
        ((1, 1, 1, 1, -1, -1), "unclear"),
        ((0, 0, 0, 0, 0, 0), "unclear"),
        ((1, 0, 0, 0, 0, 0), "unclear"),
        ((1, 1, 1, 1, 1), "indeterminate"),
    ],
)
def test_intake_change_needs_five_seeds_in_one_direction(changes, expected):
    before = [100.0] * len(changes)
    assert sn.judge_intake(before, [100.0 + c for c in changes]) == expected


def test_longest_run_counts_consecutive_generations():
    assert sn.longest_run([]) == 0
    assert sn.longest_run([5]) == 1
    assert sn.longest_run([0, 3, 4, 5, 9, 10]) == 3


def test_offspring_ratio_uses_the_mean_parent_and_skips_generation_zero():
    def row(cid, generation, intake, parents=()):
        return {
            "candidate_id": cid,
            "generation": generation,
            "intake": intake,
            "parent_ids": list(parents),
        }

    saved = [
        row("a", 0, 100.0),
        row("b", 0, 300.0),
        row("c", 0, 0.0),
        row("one", 1, 50.0, ["a"]),
        row("two", 1, 180.0, ["a", "b"]),
        row("none", 1, 10.0, ["c"]),
    ]
    result = sn.offspring_ratio(saved)
    assert result == {"median": pytest.approx(0.7), "children_without_ratio": 1}


def _leader_rows(generation, *, travel):
    body = {"body_cells": 5, "is_rod": False}
    return [
        {
            "origin": f"g{generation}",
            "seed": 302,
            "slot": 8,
            "candidate_id": f"g{generation}:i8",
            "garden": "scarce",
            "stop_motion": stop,
            "status": "eligible",
            "shape": body,
            "late": {"intake": 20.0 if stop else 78.0, "translation": travel, "births": 0},
        }
        for stop in (False, True)
    ]


def test_leaders_with_one_slot_in_two_generations_stay_apart():
    bodies = hd.classified_bodies([*_leader_rows(5, travel=10.0), *_leader_rows(8, travel=0.1)])
    assert {b["origin"]: b["strategy"] for b in bodies} == {
        "g5": "moving_travel",
        "g8": "moving_in_place",
    }


def test_leaders_are_the_best_fed_eligible_bodies_with_ties_to_the_lower_slot():
    def row(generation, slot, intake, status="eligible"):
        return {"generation": generation, "slot": slot, "intake": intake, "status": status}

    saved = [row(0, 0, 5.0), row(0, 1, 9.0, "ineligible"), row(0, 2, 7.0), row(0, 3, 7.0)]
    saved += [row(1, 0, 1.0), row(1, 1, 2.0)]
    planned = hd.planned_bodies({("scarce", 5): saved}, leaders=True)
    assert set(planned) == {("g0", 5, 2), ("g1", 5, 1)}


@pytest.fixture(scope="module")
def small_pair(small_run, tmp_path_factory):
    """The small standard run, its gentle partner and the leaders of both."""
    root = tmp_path_factory.mktemp("pair")
    options = {"max_workers": 1, "require_physics_backend": None}
    gentle = replace(_small(), mutation=sn.niche_config(seed=5, variant="gentle").mutation)
    after = sn.run_experiment(root / "gentle", template=gentle, seeds=(5,), **options)
    leaders = [
        sn.measure_leaders(run, root / name, **options)
        for run, name in ((small_run, "leaders_before"), (after, "leaders_after"))
    ]
    return small_run, leaders[0], after, leaders[1]


@pytest.fixture
def small_contract(monkeypatch):
    real = sn.niche_config

    def config(*, seed, variant="standard"):
        agreed = real(seed=seed, variant=variant)
        return replace(_SMALL, seed=seed, mutation=agreed.mutation, bud_cost=agreed.bud_cost)

    monkeypatch.setattr(sn, "SEEDS", (5,))
    monkeypatch.setattr(sn, "niche_config", config)


_SMALL = _small()


def test_paired_runs_are_compared_from_saved_records(small_pair, small_contract, tmp_path):
    report = sn.compare(*small_pair, tmp_path / "comparison")
    assert set(report["gentle"]) == {5}
    assert (tmp_path / "comparison" / "comparison.png").stat().st_size > 0
    with pytest.raises(ValueError, match="expected one of"):
        sn.compare(*small_pair[2:], *small_pair[:2], tmp_path / "reversed")
    with pytest.raises(ValueError, match="expected one of"):
        sn.compare(*small_pair[:2], *small_pair[:2], tmp_path / "same")


def test_pairs_with_different_ancestors_are_rejected(small_pair, small_contract):
    before, _, after, _ = small_pair
    runs = [hd.load_run(r, gardens=("scarce",), late_start=sn.LATE_START)[:2] for r in (before, after)]
    sn.verify_pairing(*runs)
    first = next(r for r in runs[1][0][("scarce", 5)] if r["generation"] == 0)
    first["intake"] += 1.0
    with pytest.raises(ValueError, match="generation 0 differs"):
        sn.verify_pairing(*runs)


def test_another_price_allows_other_meals_but_not_other_ancestors(small_pair, small_contract):
    evolution, configs, _ = hd.load_run(
        small_pair[2], gardens=("scarce",), late_start=sn.LATE_START
    )
    costly = copy.deepcopy(evolution)
    priced = {k: replace(c, bud_cost=12.0) for k, c in configs.items()}
    first = next(r for r in costly[("scarce", 5)] if r["generation"] == 0)
    first["intake"] += 1.0
    names = sn.verify_pairing((evolution, configs), (costly, priced))
    assert names == ("gentle", "costly_growth") and not sn.same_price(names)
    assert sn.same_price(("standard", "gentle"))
    first["genotype"]["connections"][0]["weight"] += 1.0
    with pytest.raises(ValueError, match="generation 0 differs"):
        sn.verify_pairing((evolution, configs), (costly, priced))


def test_costly_growth_is_compared_without_an_intake_verdict(small_pair, small_contract, tmp_path):
    options = {"max_workers": 1, "require_physics_backend": None}
    costly = sn.run_experiment(
        tmp_path / "costly",
        template=sn.niche_config(seed=5, variant="costly_growth"),
        seeds=(5,),
        **options,
    )
    leaders = sn.measure_leaders(costly, tmp_path / "leaders", **options)
    report = sn.compare(*small_pair[2:], costly, leaders, tmp_path / "comparison")
    assert report["intake"] == "not_comparable"
    assert {"gentle", "costly_growth"} <= set(report)


def test_leader_measurements_are_checked_against_their_generation(small_pair):
    before, leaders, _, _ = small_pair
    evolution = fg.load_suite(before / "evolution")
    rows = hd.load_measurements(leaders)
    assert len(rows) == 4  # one leader in each of two generations, motion on/off

    def verify(changed):
        hd.verify_measurements(
            evolution, changed, gardens=("scarce",), late_start=sn.LATE_START, leaders=True
        )

    verify(rows)
    changed = copy.deepcopy(rows)
    next(r for r in changed if r["origin"] == "g0" and not r["stop_motion"])["intake"] += 1.0
    with pytest.raises(ValueError, match="differs from the evolution record"):
        verify(changed)
    exchanged = copy.deepcopy(rows)
    a, b = (r for r in exchanged if r["stop_motion"])
    a["candidate_id"], b["candidate_id"] = b["candidate_id"], a["candidate_id"]
    with pytest.raises(ValueError, match="not measured as planned"):
        verify(exchanged)


def test_evolution_mutates_with_the_configured_probabilities(tmp_path, monkeypatch):
    used = []
    real = fg.NEATGenome.mutate

    def mutate(self, config, rng):
        used.append(config)
        return real(self, config, rng)

    monkeypatch.setattr(fg.NEATGenome, "mutate", mutate)
    mutation = sn.niche_config(seed=5, variant="gentle").mutation
    fg.run_trial(_small(control_steps=20, mutation=mutation), tmp_path / "trial")
    assert len(used) == 4 and set(used) == {mutation}
    assert mutation.weight_probability == 0.05


def test_the_agreed_gentle_run_is_recorded_as_approved(tmp_path, monkeypatch):
    suites = []
    monkeypatch.setattr(ac, "execute_arena_suite", lambda out, **kwargs: suites.append(kwargs))
    sn.run_experiment(tmp_path / "run", variant="gentle")
    assert [s["approved_budget"] for s in suites] == [True, True]
    configs = {("scarce", t.config.seed): t.config for t in suites[0]["tasks"]}
    assert sn.follows_contract(configs) == "gentle"
