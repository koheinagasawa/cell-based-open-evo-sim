"""Exact structural groups for the bounded P4-03 diagnostic."""

from dataclasses import asdict
from itertools import permutations

import numpy as np

from simulation.cppn import CPPNGenome, NoLegalConnectionError

MAX_HIDDEN = 6
MAX_CONNECTIONS = 16
OPERATION_PROBABILITIES = {"none": 0.8, "split": 0.1, "add": 0.1}


def mutate_structure(
    genome: CPPNGenome, rng: np.random.Generator
) -> tuple[CPPNGenome, dict[str, object]]:
    """Attempt at most one structural change after parameter mutation."""
    hidden = len(genome.nodes) - genome.output_size
    edges = len(genome.connections)
    if hidden > MAX_HIDDEN or edges > MAX_CONNECTIONS:
        raise ValueError("parent graph exceeds the structural mutation budget")
    draw = rng.random()
    none = OPERATION_PROBABILITIES["none"]
    op = (
        "none"
        if draw < none
        else "split" if draw < none + OPERATION_PROBABILITIES["split"] else "add"
    )
    record: dict[str, object] = {
        "operation": op,
        "before": {"hidden": hidden, "connections": edges},
        "reason": None,
        "change": None,
    }
    if op == "none":
        return genome, record
    if edges == MAX_CONNECTIONS:
        record["reason"] = "connection_limit"
    elif op == "split" and hidden == MAX_HIDDEN:
        record["reason"] = "hidden_limit"
    elif op == "split":
        genome, split = genome.split_connection(rng)
        record["change"] = asdict(split)
    else:
        try:
            genome, added = genome.add_connection(rng, weight=rng.uniform(-1, 1))
        except NoLegalConnectionError:
            record["reason"] = "no_legal_connection"
        else:
            record["change"] = asdict(added)
    return genome, record


def structure_key(
    genome: CPPNGenome,
) -> tuple[int, int, int, tuple[tuple[int, int], ...]]:
    """Keep I/O slots fixed and take the least edge list over hidden relabelings."""
    fixed = (*range(genome.input_size), *genome.output_ids)
    labels = {node_id: i for i, node_id in enumerate(fixed)}
    hidden = [node.id for node in genome.nodes if node.id not in labels]
    if len(hidden) > MAX_HIDDEN:
        raise ValueError(
            "P4-03 structure classification supports at most 6 hidden nodes"
        )

    def edges(order: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        mapping = {**labels, **{n: i for i, n in enumerate(order, start=len(fixed))}}
        return tuple(
            sorted((mapping[e.source], mapping[e.target]) for e in genome.connections)
        )

    return (
        genome.input_size,
        genome.output_size,
        len(hidden),
        min(edges(order) for order in permutations(hidden)),
    )
