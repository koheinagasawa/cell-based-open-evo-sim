"""Deterministic checks for the descriptive creature catalog helpers."""

import math

import pytest

from scripts import make_creature_catalog as catalog


def _body(positions, bonds, profiles=None):
    ids = [f"c{i}" for i in range(len(positions))]
    return catalog.Body(
        ids=ids,
        positions=[list(map(float, p)) for p in positions],
        profiles=profiles or [0] * len(ids),
        bonds=[(ids[a], ids[b]) for a, b in bonds],
    )


@pytest.mark.parametrize(
    ("positions", "bonds", "expected"),
    [
        ([(0, 0)], [], "single"),
        ([(0, 0), (1, 0), (2, 0)], [(0, 1), (1, 2)], "chain"),
        ([(0, 0), (1, 0), (2, 0), (1, 1)], [(0, 1), (1, 2), (1, 3)], "branched"),
        ([(0, 0), (1, 0), (0.5, 0.9)], [(0, 1), (1, 2), (0, 2)], "sheet"),
        ([(0, 0), (3, 0)], [], "disconnected"),
    ],
)
def test_body_shape_uses_physical_bond_graph(positions, bonds, expected):
    assert catalog.body_shape(_body(positions, bonds)) == expected


def test_cut_agent_is_measured_by_its_largest_connected_piece():
    body = _body([(0, 0), (3, 0), (4, 0), (5, 0)], [(1, 2), (2, 3)], [0, 2, 2, 1])
    pieces = catalog.connected_pieces(body)
    assert [p.ids for p in pieces] == [["c1", "c2", "c3"], ["c0"]]
    assert pieces[0].profiles == [2, 2, 1]
    assert catalog.body_shape(pieces[0]) == "chain"


def test_body_bonds_must_reference_body_cells():
    body = catalog.Body(["a"], [[0.0, 0.0]], [0], [("a", "missing")])
    with pytest.raises(ValueError, match="unknown cell"):
        catalog.body_shape(body)


def test_travel_speed_is_net_com_displacement_per_100_intervals():
    frames = [
        {"interval": 75, "com": [0.0, 0.0]},
        {"interval": 100, "com": [9.0, 9.0]},
        {"interval": 125, "com": [3.0, 4.0]},
    ]
    assert math.isclose(catalog.travel_speed(frames), 10.0)


def test_wild_bodies_split_agents_and_keep_only_internal_bonds():
    cells = [
        {"id": "c0", "agent_id": "a0", "position": [0, 0], "profile": 0},
        {"id": "c1", "agent_id": "a0", "position": [1, 0], "profile": 2},
        {"id": "c2", "agent_id": "a1", "position": [5, 0], "profile": 0},
    ]
    bodies = catalog.split_agents(cells, [["c0", "c1"]])
    assert {k: len(b.ids) for k, b in bodies.items()} == {"a0": 2, "a1": 1}
    assert bodies["a0"].profiles == [0, 2]
    assert bodies["a1"].bonds == []


def test_specimen_choice_is_largest_then_median_with_stable_ties():
    one = _body([(0, 0)], [])
    two = _body([(0, 0), (1, 0)], [(0, 1)])
    bodies = {"a3": two, "a1": one, "a2": two, "a0": one, "a4": one}
    assert catalog.choose_specimens(bodies) == {"largest": "a2", "median": "a4"}
