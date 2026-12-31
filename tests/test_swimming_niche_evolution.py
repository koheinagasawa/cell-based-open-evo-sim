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
