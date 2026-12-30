"""Immutable feedforward CPPNs with direct evaluation and explicit mutations."""

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from heapq import heapify, heappop, heappush
from numbers import Integral, Real
from typing import Literal

import numpy as np

from simulation.physics._numba_kernels import (
    EMPTY_F64,
    EMPTY_I64,
    get_cppn_kernel,
)


def _identity(value: float) -> float:
    return value


def _gaussian(value: float) -> float:
    return math.exp(-(value * value))


_ACTIVATIONS: dict[str, Callable[[float], float]] = {
    "identity": _identity,
    "tanh": math.tanh,
    "sin": math.sin,
    "gaussian": _gaussian,
}

_ACTIVATION_IDS: dict[str, int] = {
    "identity": 0,
    "tanh": 1,
    "sin": 2,
    "gaussian": 3,
}

_numba_eval_count: int = 0
_python_eval_count: int = 0


def _is_id(value: object) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and value >= 0
    )


def _finite_real(value: object, label: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite real number")
    return result


def _check_fields(data: dict[str, object], expected: set[str], label: str) -> None:
    if data.keys() != expected:
        raise ValueError(f"{label} fields must be exactly {sorted(expected)}")


@dataclass(frozen=True)
class NodeGene:
    """A computed node; IDs below the genome's input_size are implicit inputs."""

    id: int
    activation: str
    bias: float = 0.0


@dataclass(frozen=True)
class ConnectionGene:
    source: int
    target: int
    weight: float


class NoLegalConnectionError(ValueError):
    """All allowed directed edges are already present."""


@dataclass(frozen=True)
class ConnectionSplitRecord:
    removed: ConnectionGene
    node: NodeGene
    incoming: ConnectionGene
    outgoing: ConnectionGene


@dataclass(frozen=True)
class MutationConfig:
    """Explicit per-gene probabilities and Gaussian perturbation scales."""

    weight_probability: float
    bias_probability: float
    activation_probability: float
    weight_std: float
    bias_std: float

    def __post_init__(self) -> None:
        for name in (
            "weight_probability",
            "bias_probability",
            "activation_probability",
            "weight_std",
            "bias_std",
        ):
            value = _finite_real(getattr(self, name), name)
            if name.endswith("_probability"):
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{name} must be in [0, 1]")
            elif value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class StructuralMutationConfig:
    """Explicit probabilities and size bounds for single-step structural mutation."""

    split_prob: float
    add_prob: float
    max_hidden: int
    max_connections: int
    add_weight_range: float = 1.0

    def __post_init__(self) -> None:
        split_p = _finite_real(self.split_prob, "split_prob")
        add_p = _finite_real(self.add_prob, "add_prob")
        if not 0.0 <= split_p <= 1.0:
            raise ValueError("split_prob must be in [0, 1]")
        if not 0.0 <= add_p <= 1.0:
            raise ValueError("add_prob must be in [0, 1]")
        if split_p + add_p > 1.0:
            raise ValueError("split_prob + add_prob must be <= 1.0")
        if not _is_id(self.max_hidden):
            raise ValueError("max_hidden must be a nonnegative integer")
        if not _is_id(self.max_connections):
            raise ValueError("max_connections must be a nonnegative integer")
        weight_range = _finite_real(self.add_weight_range, "add_weight_range")
        if weight_range <= 0.0:
            raise ValueError("add_weight_range must be positive")
        object.__setattr__(self, "split_prob", split_p)
        object.__setattr__(self, "add_prob", add_p)
        object.__setattr__(self, "max_hidden", int(self.max_hidden))
        object.__setattr__(self, "max_connections", int(self.max_connections))
        object.__setattr__(self, "add_weight_range", weight_range)


@dataclass(frozen=True)
class MutationRecord:
    """One actual change; gene_id is a node ID or a (source, target) edge."""

    parameter: Literal["weight", "bias", "activation"]
    gene_id: int | tuple[int, int]
    before: float | str
    after: float | str


@dataclass(frozen=True)
class CPPNGenome:
    """Immutable graph parameters plus a derived feedforward evaluation order.

    Input IDs are range(input_size); computed node IDs are integers >=input_size.
    output_ids selects output_size distinct computed nodes in Raw Vector order.
    Both sizes are positive integers supplied by the caller and fixed at construction.
    All nodes, including nodes outside output ancestry, must form a DAG.
    Activation names are identity, tanh, sin and gaussian (exp(-x*x)).
    No output label or Interpreter mapping belongs to this evaluator.
    """

    input_size: int
    output_size: int
    nodes: Sequence[NodeGene]
    connections: Sequence[ConnectionGene]
    output_ids: Sequence[int]
    _order: tuple[NodeGene, ...] = field(init=False, repr=False, compare=False)
    _incoming: tuple[tuple[ConnectionGene, ...], ...] = field(
        init=False, repr=False, compare=False
    )
    _compiled_plan: tuple[
        tuple[int, int, float, Callable[[float], float], tuple[tuple[int, float], ...]],
        ...,
    ] = field(init=False, repr=False, compare=False)
    _output_indices: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _csr_node_bias: np.ndarray = field(init=False, repr=False, compare=False)
    _csr_node_act_id: np.ndarray = field(init=False, repr=False, compare=False)
    _csr_edge_ptr: np.ndarray = field(init=False, repr=False, compare=False)
    _csr_edge_src: np.ndarray = field(init=False, repr=False, compare=False)
    _csr_edge_weight: np.ndarray = field(init=False, repr=False, compare=False)
    _csr_output_indices: np.ndarray = field(init=False, repr=False, compare=False)
    _eval_counts: list[int] = field(init=False, repr=False, compare=False)

    @property
    def _numba_eval_count(self) -> int:
        return self._eval_counts[0]

    @property
    def _python_eval_count(self) -> int:
        return self._eval_counts[1]

    def __post_init__(self) -> None:
        for name in ("input_size", "output_size"):
            size = getattr(self, name)
            if not _is_id(size) or size == 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(size))

        for name in ("nodes", "connections", "output_ids"):
            if not isinstance(getattr(self, name), Sequence):
                raise ValueError(f"{name} must be a sequence")

        nodes: dict[int, NodeGene] = {}
        for node in self.nodes:
            if not isinstance(node, NodeGene):
                raise ValueError("nodes must contain NodeGene values")
            if not _is_id(node.id) or node.id < self.input_size:
                raise ValueError(
                    f"computed node id must be an integer >= {self.input_size}"
                )
            if node.id in nodes:
                raise ValueError(f"duplicate node id: {node.id}")
            if (
                not isinstance(node.activation, str)
                or node.activation not in _ACTIVATIONS
            ):
                raise ValueError(
                    f"unknown activation for node {node.id}: {node.activation!r}"
                )
            nodes[node.id] = NodeGene(
                int(node.id),
                node.activation,
                _finite_real(node.bias, f"node {node.id} bias"),
            )

        if len(self.output_ids) != self.output_size:
            raise ValueError(
                f"genome must declare exactly {self.output_size} output ids"
            )
        output_ids: list[int] = []
        for node_id in self.output_ids:
            if not _is_id(node_id) or node_id not in nodes:
                raise ValueError(
                    f"output id must identify a computed node: {node_id!r}"
                )
            if node_id in output_ids:
                raise ValueError(f"duplicate output id: {node_id}")
            output_ids.append(int(node_id))

        incoming: dict[int, list[ConnectionGene]] = {node_id: [] for node_id in nodes}
        outgoing: dict[int, list[int]] = {node_id: [] for node_id in nodes}
        indegree = {node_id: 0 for node_id in nodes}
        connections: dict[tuple[int, int], ConnectionGene] = {}
        for edge in self.connections:
            if not isinstance(edge, ConnectionGene):
                raise ValueError("connections must contain ConnectionGene values")
            if not _is_id(edge.source) or (
                edge.source >= self.input_size and edge.source not in nodes
            ):
                raise ValueError(f"unknown connection source: {edge.source!r}")
            if not _is_id(edge.target) or edge.target not in nodes:
                raise ValueError(
                    f"connection target must be a computed node: {edge.target!r}"
                )
            key = (int(edge.source), int(edge.target))
            if key in connections:
                raise ValueError(f"duplicate connection: {key}")
            normalized = ConnectionGene(
                key[0], key[1], _finite_real(edge.weight, f"connection {key} weight")
            )
            connections[key] = normalized
            incoming[normalized.target].append(normalized)
            if normalized.source in nodes:
                indegree[normalized.target] += 1
                outgoing[normalized.source].append(normalized.target)

        ready = [node_id for node_id, degree in indegree.items() if degree == 0]
        heapify(ready)
        order: list[NodeGene] = []
        while ready:
            node_id = heappop(ready)
            order.append(nodes[node_id])
            for target in outgoing[node_id]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    heappush(ready, target)
        if len(order) != len(nodes):
            raise ValueError("CPPN graph contains a cycle")

        sorted_incoming = tuple(
            tuple(sorted(incoming[node.id], key=lambda edge: edge.source))
            for node in order
        )
        slot_map = {i: i for i in range(self.input_size)}
        for slot_idx, node in enumerate(order, start=self.input_size):
            slot_map[node.id] = slot_idx
        compiled_plan = tuple(
            (
                slot_map[node.id],
                node.id,
                node.bias,
                _ACTIVATIONS[node.activation],
                tuple((slot_map[edge.source], edge.weight) for edge in inc),
            )
            for node, inc in zip(order, sorted_incoming)
        )
        output_indices = tuple(slot_map[node_id] for node_id in output_ids)

        n_comp = len(order)
        csr_bias = np.empty(n_comp, dtype=np.float64)
        csr_act = np.empty(n_comp, dtype=np.int8)
        csr_ptr = np.empty(n_comp + 1, dtype=np.int64)
        csr_ptr[0] = 0
        e_src_list: list[int] = []
        e_w_list: list[float] = []
        for idx_k, (node, inc) in enumerate(zip(order, sorted_incoming)):
            csr_bias[idx_k] = node.bias
            act_id = _ACTIVATION_IDS.get(node.activation)
            if act_id is None:
                raise ValueError(
                    f"unknown activation for node {node.id}: {node.activation!r}"
                )
            csr_act[idx_k] = act_id
            for edge in inc:
                e_src_list.append(slot_map[edge.source])
                e_w_list.append(edge.weight)
            csr_ptr[idx_k + 1] = len(e_src_list)
        csr_src = (
            np.ascontiguousarray(e_src_list, dtype=np.int64)
            if e_src_list
            else EMPTY_I64
        )
        csr_weight = (
            np.ascontiguousarray(e_w_list, dtype=np.float64)
            if e_w_list
            else EMPTY_F64
        )
        csr_out = np.ascontiguousarray(output_indices, dtype=np.int64)

        object.__setattr__(
            self, "nodes", tuple(nodes[node_id] for node_id in sorted(nodes))
        )
        object.__setattr__(
            self, "connections", tuple(connections[key] for key in sorted(connections))
        )
        object.__setattr__(self, "output_ids", tuple(output_ids))
        object.__setattr__(self, "_order", tuple(order))
        object.__setattr__(self, "_incoming", sorted_incoming)
        object.__setattr__(self, "_compiled_plan", compiled_plan)
        object.__setattr__(self, "_output_indices", output_indices)
        object.__setattr__(self, "_csr_node_bias", csr_bias)
        object.__setattr__(self, "_csr_node_act_id", csr_act)
        object.__setattr__(self, "_csr_edge_ptr", csr_ptr)
        object.__setattr__(self, "_csr_edge_src", csr_src)
        object.__setattr__(self, "_csr_edge_weight", csr_weight)
        object.__setattr__(self, "_csr_output_indices", csr_out)
        object.__setattr__(self, "_eval_counts", [0, 0])

    def to_dict(self) -> dict[str, object]:
        """Export fresh JSON-compatible genotype data, excluding derived caches."""
        return {
            "schema_version": 1,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "nodes": [
                {"id": node.id, "activation": node.activation, "bias": node.bias}
                for node in self.nodes
            ],
            "connections": [
                {"source": edge.source, "target": edge.target, "weight": edge.weight}
                for edge in self.connections
            ],
            "output_ids": list(self.output_ids),
        }

    @classmethod
    def from_dict(cls, data: object) -> "CPPNGenome":
        """Restore schema version 1; malformed data raises ValueError."""
        if not isinstance(data, dict):
            raise ValueError("genotype must be a dictionary")
        _check_fields(
            data,
            {
                "schema_version",
                "input_size",
                "output_size",
                "nodes",
                "connections",
                "output_ids",
            },
            "genotype",
        )
        version = data["schema_version"]
        if type(version) is not int or version != 1:
            raise ValueError("schema_version must be the integer 1")
        for name in ("nodes", "connections", "output_ids"):
            if not isinstance(data[name], list):
                raise ValueError(f"{name} must be a JSON array")

        nodes: list[NodeGene] = []
        for record in data["nodes"]:
            if not isinstance(record, dict):
                raise ValueError("nodes must contain dictionaries")
            _check_fields(record, {"id", "activation", "bias"}, "nodes")
            nodes.append(
                NodeGene(
                    id=record["id"],
                    activation=record["activation"],
                    bias=record["bias"],
                )
            )
        connections: list[ConnectionGene] = []
        for record in data["connections"]:
            if not isinstance(record, dict):
                raise ValueError("connections must contain dictionaries")
            _check_fields(record, {"source", "target", "weight"}, "connections")
            connections.append(
                ConnectionGene(
                    source=record["source"],
                    target=record["target"],
                    weight=record["weight"],
                )
            )
        return cls(
            input_size=data["input_size"],
            output_size=data["output_size"],
            nodes=nodes,
            connections=connections,
            output_ids=data["output_ids"],
        )

    def copy(self) -> "CPPNGenome":
        """Rebuild an independent immutable genotype and its derived caches."""
        return type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=self.nodes,
            connections=self.connections,
            output_ids=self.output_ids,
        )

    def split_connection(
        self, rng: np.random.Generator
    ) -> tuple["CPPNGenome", ConnectionSplitRecord]:
        """Split one uniformly sampled edge in canonical order, leaving the parent intact."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        if not self.connections:
            raise ValueError("cannot split a graph with no connections")
        index = int(rng.integers(len(self.connections)))
        removed = self.connections[index]
        node = NodeGene(self.nodes[-1].id + 1, "identity")
        incoming = ConnectionGene(removed.source, node.id, 1.0)
        outgoing = ConnectionGene(node.id, removed.target, removed.weight)
        child = type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=(*self.nodes, node),
            connections=(
                *self.connections[:index],
                *self.connections[index + 1 :],
                incoming,
                outgoing,
            ),
            output_ids=self.output_ids,
        )
        return child, ConnectionSplitRecord(removed, node, incoming, outgoing)

    def add_connection(
        self, rng: np.random.Generator, *, weight: float
    ) -> tuple["CPPNGenome", ConnectionGene]:
        """Uniformly add one absent acyclic edge; return the child and added gene."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        weight = _finite_real(weight, "weight")
        ancestors: dict[int, set[int]] = {}
        for node, incoming in zip(self._order, self._incoming):
            upstream = set()
            for edge in incoming:
                if edge.source >= self.input_size:
                    upstream.add(edge.source)
                    upstream.update(ancestors[edge.source])
            ancestors[node.id] = upstream

        existing = {(edge.source, edge.target) for edge in self.connections}
        node_ids = [node.id for node in self.nodes]
        candidates = [
            (source, target)
            for source in (*range(self.input_size), *node_ids)
            for target in node_ids
            if source != target
            and (source, target) not in existing
            and not (source >= self.input_size and target in ancestors[source])
        ]
        if not candidates:
            raise NoLegalConnectionError("no legal connection to add")
        source, target = candidates[int(rng.integers(len(candidates)))]
        added = ConnectionGene(source, target, weight)
        return replace(self, connections=(*self.connections, added)), added

    def mutate_structure(
        self, config: StructuralMutationConfig, rng: np.random.Generator
    ) -> tuple["CPPNGenome", dict[str, object]]:
        """Attempt at most one structural mutation (split or add), leaving parent intact."""
        if not isinstance(config, StructuralMutationConfig):
            raise ValueError("config must be a StructuralMutationConfig")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        hidden = len(self.nodes) - self.output_size
        edges = len(self.connections)
        if hidden > config.max_hidden or edges > config.max_connections:
            raise ValueError("parent graph exceeds structural mutation limits")
        before = {"hidden": hidden, "connections": edges}
        if config.split_prob == 0.0 and config.add_prob == 0.0:
            return self, {
                "operation": "none",
                "applied": False,
                "before": dict(before),
                "after": dict(before),
                "reason": None,
                "change": None,
            }
        draw = float(rng.random())
        if draw < config.split_prob:
            op = "split"
        elif draw < config.split_prob + config.add_prob:
            op = "add"
        else:
            op = "none"
        record: dict[str, object] = {
            "operation": op,
            "applied": False,
            "before": dict(before),
            "after": dict(before),
            "reason": None,
            "change": None,
        }
        if op == "none":
            return self, record
        if op == "split":
            if edges == 0:
                record["reason"] = "no_connection_to_split"
                return self, record
            if edges == config.max_connections:
                record["reason"] = "connection_limit"
                return self, record
            if hidden == config.max_hidden:
                record["reason"] = "hidden_limit"
                return self, record
            child, split = self.split_connection(rng)
            record["applied"] = True
            record["after"] = {
                "hidden": len(child.nodes) - child.output_size,
                "connections": len(child.connections),
            }
            record["change"] = asdict(split)
            return child, record
        if edges == config.max_connections:
            record["reason"] = "connection_limit"
            return self, record
        weight = float(
            rng.uniform(-config.add_weight_range, config.add_weight_range)
        )
        try:
            child, added = self.add_connection(rng, weight=weight)
        except NoLegalConnectionError:
            record["reason"] = "no_legal_connection"
            return self, record
        record["applied"] = True
        record["after"] = {
            "hidden": len(child.nodes) - child.output_size,
            "connections": len(child.connections),
        }
        record["change"] = asdict(added)
        return child, record

    def mutate(
        self, config: MutationConfig, rng: np.random.Generator
    ) -> tuple["CPPNGenome", tuple[MutationRecord, ...]]:
        """Return an independent child and actual changes, keeping graph/I/O fixed.

        Visit nodes by ID (bias, then activation), then edges by (source, target).
        Disabled parameters consume no draws. Enabled parameters draw a gate even
        at probability one, followed by noise or an alternative activation index.
        Non-finite mutations raise FloatingPointError without clipping or retry;
        the parent stays unchanged, but consumed RNG draws are not rolled back.
        """
        if not isinstance(config, MutationConfig):
            raise ValueError("config must be a MutationConfig")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        records: list[MutationRecord] = []

        def mutate_number(
            value: float,
            probability: float,
            std: float,
            parameter: Literal["weight", "bias"],
            gene_id: int | tuple[int, int],
        ) -> float:
            if probability == 0.0 or std == 0.0:
                return value
            if rng.random() >= probability:
                return value
            changed = value + float(rng.normal(0.0, std))
            if not math.isfinite(changed):
                raise FloatingPointError(
                    f"non-finite mutation of {parameter} at gene {gene_id}"
                )
            if changed != value:
                records.append(MutationRecord(parameter, gene_id, value, changed))
            return changed

        nodes: list[NodeGene] = []
        for node in self.nodes:
            bias = mutate_number(
                node.bias, config.bias_probability, config.bias_std, "bias", node.id
            )
            activation = node.activation
            if (
                config.activation_probability > 0.0
                and rng.random() < config.activation_probability
            ):
                alternatives = tuple(
                    name for name in sorted(_ACTIVATIONS) if name != activation
                )
                activation = alternatives[int(rng.integers(len(alternatives)))]
                records.append(
                    MutationRecord("activation", node.id, node.activation, activation)
                )
            nodes.append(NodeGene(node.id, activation, bias))
        connections = [
            ConnectionGene(
                edge.source,
                edge.target,
                mutate_number(
                    edge.weight,
                    config.weight_probability,
                    config.weight_std,
                    "weight",
                    (edge.source, edge.target),
                ),
            )
            for edge in self.connections
        ]
        child = type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=nodes,
            connections=connections,
            output_ids=self.output_ids,
        )
        return child, tuple(records)

    def activate(
        self,
        inputs: Sequence[float] | np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Evaluate directly; rng is accepted for Cell compatibility but never used.

        Validation failures raise ValueError. Numerical divergence raises
        FloatingPointError before an activation can hide it by saturation.
        All execution values are local to this call.
        """
        n_in = self.input_size
        cppn_jit = get_cppn_kernel()
        is_f64_arr = (
            type(inputs) is np.ndarray
            and inputs.dtype == np.float64
            and inputs.shape == (n_in,)
        )
        if cppn_jit is not None:
            if is_f64_arr:
                arr_in = (
                    inputs
                    if inputs.flags.c_contiguous
                    else np.ascontiguousarray(inputs, dtype=np.float64)
                )
            else:
                raw = np.asarray(inputs)
                if raw.shape != (n_in,) or raw.dtype.kind not in "iuf":
                    raise ValueError(
                        f"inputs must be a one-dimensional vector of {n_in} real numbers"
                    )
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        arr_in = np.ascontiguousarray(raw, dtype=np.float64)
                except (OverflowError, FloatingPointError) as exc:
                    raise ValueError("inputs must be finite float64 values") from exc
            out_buf = np.empty(self.output_size, dtype=np.float64)
            rc = cppn_jit(
                arr_in,
                n_in,
                self._csr_node_bias,
                self._csr_node_act_id,
                self._csr_edge_ptr,
                self._csr_edge_src,
                self._csr_edge_weight,
                self._csr_output_indices,
                out_buf,
            )
            if rc == 1:
                global _numba_eval_count
                self._eval_counts[0] += 1
                _numba_eval_count += 1
                return out_buf
            if rc == -1:
                raise ValueError("inputs must be finite float64 values")
            # rc == 0: fall back to Python _compiled_plan to raise exact node-ID error.
            in_list = arr_in.tolist()
        elif is_f64_arr:
            in_list = inputs.tolist()
            for v in in_list:
                if not math.isfinite(v):
                    raise ValueError("inputs must be finite float64 values")
        else:
            raw = np.asarray(inputs)
            if raw.shape != (n_in,) or raw.dtype.kind not in "iuf":
                raise ValueError(
                    f"inputs must be a one-dimensional vector of {n_in} real numbers"
                )
            try:
                with np.errstate(over="raise", invalid="raise"):
                    array = np.array(raw, dtype=np.float64, copy=True)
            except (OverflowError, FloatingPointError) as exc:
                raise ValueError("inputs must be finite float64 values") from exc
            if not np.isfinite(array).all():
                raise ValueError("inputs must be finite float64 values")
            in_list = array.tolist()

        global _python_eval_count
        self._eval_counts[1] += 1
        _python_eval_count += 1
        values = [0.0] * (n_in + len(self._compiled_plan))
        values[:n_in] = in_list
        isfinite = math.isfinite
        for dst_slot, node_id, bias, act_fn, edges in self._compiled_plan:
            total = bias
            for src_slot, weight in edges:
                total += weight * values[src_slot]
            if not isfinite(total):
                raise FloatingPointError(f"non-finite weighted sum at node {node_id}")
            value = act_fn(total)
            if not isfinite(value):
                raise FloatingPointError(f"non-finite activation at node {node_id}")
            values[dst_slot] = value
        return np.array(
            [values[idx] for idx in self._output_indices], dtype=np.float64
        )


class NoEnabledConnectionError(ValueError):
    """No enabled connection is available to split."""


@dataclass(frozen=True)
class NEATConnectionGene:
    """Connection gene carrying historical innovation ID and enabled state."""

    source: int
    target: int
    weight: float
    innovation: int
    enabled: bool = True

    def __post_init__(self) -> None:
        if not _is_id(self.source):
            raise ValueError(f"invalid connection source: {self.source!r}")
        if not _is_id(self.target):
            raise ValueError(f"invalid connection target: {self.target!r}")
        src, dst = int(self.source), int(self.target)
        if src == dst:
            raise ValueError(f"self-loop connection is not allowed: {(src, dst)}")
        weight = _finite_real(self.weight, f"connection {(src, dst)} weight")
        if not _is_id(self.innovation):
            raise ValueError(f"innovation must be a nonnegative integer: {self.innovation!r}")
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        object.__setattr__(self, "source", src)
        object.__setattr__(self, "target", dst)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "innovation", int(self.innovation))


@dataclass(frozen=True)
class NEATSplitRecord:
    disabled: NEATConnectionGene
    node: NodeGene
    incoming: NEATConnectionGene
    outgoing: NEATConnectionGene


class InnovationTracker:
    """Deterministic historical innovation and split-node allocator for one I/O contract."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        output_ids: Sequence[int],
        *,
        initial_node_ids: Sequence[int] | None = None,
    ) -> None:
        if not _is_id(input_size) or input_size == 0:
            raise ValueError("input_size must be a positive integer")
        if not _is_id(output_size) or output_size == 0:
            raise ValueError("output_size must be a positive integer")
        if not isinstance(output_ids, Sequence) or isinstance(output_ids, (str, bytes)):
            raise ValueError("output_ids must be a sequence")
        if len(output_ids) != int(output_size):
            raise ValueError(f"tracker requires exactly {int(output_size)} output_ids")
        norm_outputs: list[int] = []
        for oid in output_ids:
            if not _is_id(oid) or int(oid) < int(input_size):
                raise ValueError(f"output id must be >= {int(input_size)}: {oid!r}")
            if int(oid) in norm_outputs:
                raise ValueError(f"duplicate output id: {oid}")
            norm_outputs.append(int(oid))

        self._input_size = int(input_size)
        self._output_size = int(output_size)
        self._output_ids = tuple(norm_outputs)
        self._initial_node_ids: tuple[int, ...] | None = None
        self._next_node_id = max(self._input_size, max(self._output_ids) + 1)
        self._next_innovation = 0
        self._edge_innovations: dict[tuple[int, int], int] = {}
        self._innovation_edges: dict[int, tuple[int, int]] = {}
        self._split_records: dict[int, list[int]] = {}
        if initial_node_ids is not None:
            self.bind_initial_nodes(initial_node_ids)

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def output_size(self) -> int:
        return self._output_size

    @property
    def output_ids(self) -> tuple[int, ...]:
        return self._output_ids

    @property
    def initial_node_ids(self) -> tuple[int, ...] | None:
        return self._initial_node_ids

    @property
    def next_node_id(self) -> int:
        return self._next_node_id

    @property
    def next_innovation(self) -> int:
        return self._next_innovation

    def validate_io(
        self, input_size: int, output_size: int, output_ids: Sequence[int]
    ) -> None:
        if (
            int(input_size) != self._input_size
            or int(output_size) != self._output_size
            or tuple(int(x) for x in output_ids) != self._output_ids
        ):
            raise ValueError("genome I/O contract does not match InnovationTracker")

    def bind_initial_nodes(self, node_ids: Sequence[int]) -> None:
        if not isinstance(node_ids, Sequence) or isinstance(node_ids, (str, bytes)):
            raise ValueError("node_ids must be a sequence")
        parsed: list[int] = []
        for nid in node_ids:
            if not _is_id(nid) or int(nid) < self._input_size:
                raise ValueError(f"computed node id must be >= {self._input_size}: {nid!r}")
            if int(nid) in parsed:
                raise ValueError(f"duplicate initial node id: {nid}")
            parsed.append(int(nid))
        canonical = tuple(sorted(parsed))
        if not set(self._output_ids).issubset(canonical):
            raise ValueError("initial_node_ids must include all output_ids")
        if self._initial_node_ids is None:
            allocated_splits = {
                nid for records in self._split_records.values() for nid in records
            }
            if allocated_splits.intersection(canonical):
                raise ValueError("initial_node_ids collide with allocated split nodes")
            edge_computed = {
                nid
                for src, dst in self._edge_innovations
                for nid in (src, dst)
                if nid >= self._input_size
            }
            if not edge_computed.issubset(canonical):
                raise ValueError(
                    "initial_node_ids omit computed nodes already referenced by edges"
                )
            self._initial_node_ids = canonical
            self._next_node_id = max(self._next_node_id, canonical[-1] + 1)
        elif canonical != self._initial_node_ids:
            raise ValueError(
                "genome node IDs do not match tracker initial_node_ids"
            )

    def connection_innovation(self, source: int, target: int) -> int:
        if not _is_id(source) or not _is_id(target):
            raise ValueError("connection endpoints must be nonnegative integers")
        src, dst = int(source), int(target)
        if src == dst or dst < self._input_size:
            raise ValueError(f"invalid directed connection for tracker: {(src, dst)}")
        self._next_node_id = max(self._next_node_id, src + 1, dst + 1)
        key = (src, dst)
        existing = self._edge_innovations.get(key)
        if existing is not None:
            return existing
        innov = self._next_innovation
        self._next_innovation += 1
        self._edge_innovations[key] = innov
        self._innovation_edges[innov] = key
        return innov

    def split_connection(
        self,
        source: int,
        target: int,
        split_innovation: int,
        *,
        existing_node_ids: Iterable[int] = (),
    ) -> tuple[int, int, int]:
        if not _is_id(source) or not _is_id(target) or not _is_id(split_innovation):
            raise ValueError("split arguments must be nonnegative integers")
        src, dst, innov = int(source), int(target), int(split_innovation)
        if src == dst or dst < self._input_size:
            raise ValueError(f"invalid connection to split: {(src, dst)}")
        key = (src, dst)
        known_edge = self._innovation_edges.get(innov)
        known_innov = self._edge_innovations.get(key)
        if known_edge is not None and known_edge != key:
            raise ValueError(f"incompatible innovation {innov} for edge {key}")
        if known_innov is not None and known_innov != innov:
            raise ValueError(f"edge {key} already bound to innovation {known_innov}")
        if known_edge is None:
            self._edge_innovations[key] = innov
            self._innovation_edges[innov] = key
            self._next_innovation = max(self._next_innovation, innov + 1)
        self._next_node_id = max(self._next_node_id, src + 1, dst + 1)

        existing = {int(nid) for nid in existing_node_ids}
        if existing:
            self._next_node_id = max(self._next_node_id, max(existing) + 1)
        history = self._split_records.setdefault(innov, [])
        chosen_node: int | None = None
        for candidate_id in history:
            if candidate_id not in existing:
                chosen_node = candidate_id
                break
        if chosen_node is None:
            chosen_node = self._next_node_id
            self._next_node_id += 1
            history.append(chosen_node)
        in_innov = self.connection_innovation(src, chosen_node)
        out_innov = self.connection_innovation(chosen_node, dst)
        return chosen_node, in_innov, out_innov

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "format": "neat_innovation_tracker",
            "input_size": self._input_size,
            "output_size": self._output_size,
            "output_ids": list(self._output_ids),
            "initial_node_ids": (
                None
                if self._initial_node_ids is None
                else list(self._initial_node_ids)
            ),
            "next_node_id": self._next_node_id,
            "next_innovation": self._next_innovation,
            "edge_innovations": [
                {"source": src, "target": dst, "innovation": innov}
                for innov, (src, dst) in sorted(self._innovation_edges.items())
            ],
            "split_records": [
                {"split_innovation": innov, "node_ids": list(node_ids)}
                for innov, node_ids in sorted(self._split_records.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: object) -> "InnovationTracker":
        if not isinstance(data, dict):
            raise ValueError("tracker data must be a dictionary")
        _check_fields(
            data,
            {
                "schema_version",
                "format",
                "input_size",
                "output_size",
                "output_ids",
                "initial_node_ids",
                "next_node_id",
                "next_innovation",
                "edge_innovations",
                "split_records",
            },
            "tracker",
        )
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("tracker schema_version must be the integer 1")
        if data["format"] != "neat_innovation_tracker":
            raise ValueError("tracker format must be 'neat_innovation_tracker'")
        for name in ("output_ids", "edge_innovations", "split_records"):
            if not isinstance(data[name], list):
                raise ValueError(f"{name} must be a JSON array")
        initial_nodes = data["initial_node_ids"]
        if initial_nodes is not None and not isinstance(initial_nodes, list):
            raise ValueError("initial_node_ids must be null or a JSON array")

        tracker = cls(
            data["input_size"],
            data["output_size"],
            data["output_ids"],
            initial_node_ids=initial_nodes,
        )
        next_node = data["next_node_id"]
        next_innov = data["next_innovation"]
        if not _is_id(next_node) or int(next_node) < tracker._next_node_id:
            raise ValueError("next_node_id is invalid or smaller than initial bound")
        if not _is_id(next_innov):
            raise ValueError("next_innovation must be a nonnegative integer")

        for item in data["edge_innovations"]:
            if not isinstance(item, dict):
                raise ValueError("edge_innovations must contain dictionaries")
            _check_fields(item, {"source", "target", "innovation"}, "edge_innovations")
            src, dst, innov = item["source"], item["target"], item["innovation"]
            if not (_is_id(src) and _is_id(dst) and _is_id(innov)):
                raise ValueError("edge_innovations fields must be nonnegative integers")
            s_i, d_i, inn_i = int(src), int(dst), int(innov)
            if s_i == d_i or d_i < tracker._input_size:
                raise ValueError("invalid edge in edge_innovations")
            if s_i >= int(next_node) or d_i >= int(next_node):
                raise ValueError("edge endpoint exceeds next_node_id bound")
            if (s_i, d_i) in tracker._edge_innovations or inn_i in tracker._innovation_edges:
                raise ValueError("duplicate edge or innovation in tracker")
            if inn_i >= int(next_innov):
                raise ValueError("innovation exceeds next_innovation")
            tracker._edge_innovations[(s_i, d_i)] = inn_i
            tracker._innovation_edges[inn_i] = (s_i, d_i)

        seen_split_nodes: set[int] = set()
        for item in data["split_records"]:
            if not isinstance(item, dict):
                raise ValueError("split_records must contain dictionaries")
            _check_fields(item, {"split_innovation", "node_ids"}, "split_records")
            s_inn = item["split_innovation"]
            nids = item["node_ids"]
            if not _is_id(s_inn) or int(s_inn) not in tracker._innovation_edges:
                raise ValueError("split_innovation must reference a known edge innovation")
            if not isinstance(nids, list) or not nids:
                raise ValueError("split_records node_ids must be a nonempty JSON array")
            src, dst = tracker._innovation_edges[int(s_inn)]
            parsed_nids: list[int] = []
            for nid in nids:
                if not _is_id(nid) or int(nid) < tracker._input_size or int(nid) >= int(next_node):
                    raise ValueError("split node_id out of tracker bounds")
                nid_i = int(nid)
                if nid_i in seen_split_nodes:
                    raise ValueError("duplicate split node_id across split_records")
                if (src, nid_i) not in tracker._edge_innovations or (
                    nid_i,
                    dst,
                ) not in tracker._edge_innovations:
                    raise ValueError("split node missing incoming/outgoing edge innovation")
                seen_split_nodes.add(nid_i)
                parsed_nids.append(nid_i)
            tracker._split_records[int(s_inn)] = parsed_nids

        tracker._next_node_id = int(next_node)
        tracker._next_innovation = int(next_innov)
        return tracker


@dataclass(frozen=True)
class NEATGenome:
    """Immutable NEAT-tracked feedforward CPPN compiling enabled edges to CPPNGenome."""

    input_size: int
    output_size: int
    nodes: Sequence[NodeGene]
    connections: Sequence[NEATConnectionGene]
    output_ids: Sequence[int]
    _full_cppn: CPPNGenome = field(init=False, repr=False, compare=False)
    _evaluator: CPPNGenome = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.connections, Sequence) or isinstance(
            self.connections, (str, bytes)
        ):
            raise ValueError("connections must be a sequence")
        seen_innovations: set[int] = set()
        plain_all: list[ConnectionGene] = []
        plain_enabled: list[ConnectionGene] = []
        neat_edges: list[NEATConnectionGene] = []
        for edge in self.connections:
            if not isinstance(edge, NEATConnectionGene):
                raise ValueError("connections must contain NEATConnectionGene values")
            if edge.innovation in seen_innovations:
                raise ValueError(f"duplicate connection innovation: {edge.innovation}")
            seen_innovations.add(edge.innovation)
            neat_edges.append(edge)
            plain = ConnectionGene(edge.source, edge.target, edge.weight)
            plain_all.append(plain)
            if edge.enabled:
                plain_enabled.append(plain)

        full_cppn = CPPNGenome(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=self.nodes,
            connections=plain_all,
            output_ids=self.output_ids,
        )
        evaluator = (
            full_cppn
            if len(plain_enabled) == len(plain_all)
            else CPPNGenome(
                input_size=full_cppn.input_size,
                output_size=full_cppn.output_size,
                nodes=full_cppn.nodes,
                connections=plain_enabled,
                output_ids=full_cppn.output_ids,
            )
        )
        neat_edges.sort(key=lambda item: item.innovation)
        object.__setattr__(self, "input_size", full_cppn.input_size)
        object.__setattr__(self, "output_size", full_cppn.output_size)
        object.__setattr__(self, "nodes", full_cppn.nodes)
        object.__setattr__(self, "connections", tuple(neat_edges))
        object.__setattr__(self, "output_ids", full_cppn.output_ids)
        object.__setattr__(self, "_full_cppn", full_cppn)
        object.__setattr__(self, "_evaluator", evaluator)

    @classmethod
    def from_cppn(
        cls, genome: CPPNGenome, tracker: InnovationTracker
    ) -> "NEATGenome":
        if not isinstance(genome, CPPNGenome):
            raise ValueError("genome must be a CPPNGenome")
        if not isinstance(tracker, InnovationTracker):
            raise ValueError("tracker must be an InnovationTracker")
        tracker.validate_io(genome.input_size, genome.output_size, genome.output_ids)
        tracker.bind_initial_nodes([node.id for node in genome.nodes])
        connections = tuple(
            NEATConnectionGene(
                edge.source,
                edge.target,
                edge.weight,
                tracker.connection_innovation(edge.source, edge.target),
                True,
            )
            for edge in genome.connections
        )
        return cls(
            input_size=genome.input_size,
            output_size=genome.output_size,
            nodes=genome.nodes,
            connections=connections,
            output_ids=genome.output_ids,
        )

    def to_cppn(self) -> CPPNGenome:
        """Return an independent CPPNGenome containing only enabled connections."""
        return self._evaluator.copy()

    def copy(self) -> "NEATGenome":
        return type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=self.nodes,
            connections=self.connections,
            output_ids=self.output_ids,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "format": "neat_cppn",
            "input_size": self.input_size,
            "output_size": self.output_size,
            "nodes": [
                {"id": node.id, "activation": node.activation, "bias": node.bias}
                for node in self.nodes
            ],
            "connections": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "weight": edge.weight,
                    "innovation": edge.innovation,
                    "enabled": edge.enabled,
                }
                for edge in self.connections
            ],
            "output_ids": list(self.output_ids),
        }

    @classmethod
    def from_dict(cls, data: object) -> "NEATGenome":
        if not isinstance(data, dict):
            raise ValueError("genotype must be a dictionary")
        _check_fields(
            data,
            {
                "schema_version",
                "format",
                "input_size",
                "output_size",
                "nodes",
                "connections",
                "output_ids",
            },
            "genotype",
        )
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("schema_version must be the integer 1")
        if data["format"] != "neat_cppn":
            raise ValueError("format must be 'neat_cppn'")
        for name in ("nodes", "connections", "output_ids"):
            if not isinstance(data[name], list):
                raise ValueError(f"{name} must be a JSON array")

        nodes: list[NodeGene] = []
        for record in data["nodes"]:
            if not isinstance(record, dict):
                raise ValueError("nodes must contain dictionaries")
            _check_fields(record, {"id", "activation", "bias"}, "nodes")
            nodes.append(
                NodeGene(
                    id=record["id"],
                    activation=record["activation"],
                    bias=record["bias"],
                )
            )
        connections: list[NEATConnectionGene] = []
        for record in data["connections"]:
            if not isinstance(record, dict):
                raise ValueError("connections must contain dictionaries")
            _check_fields(
                record,
                {"source", "target", "weight", "innovation", "enabled"},
                "connections",
            )
            connections.append(
                NEATConnectionGene(
                    source=record["source"],
                    target=record["target"],
                    weight=record["weight"],
                    innovation=record["innovation"],
                    enabled=record["enabled"],
                )
            )
        return cls(
            input_size=data["input_size"],
            output_size=data["output_size"],
            nodes=nodes,
            connections=connections,
            output_ids=data["output_ids"],
        )

    def mutate(
        self, config: MutationConfig, rng: np.random.Generator
    ) -> tuple["NEATGenome", tuple[MutationRecord, ...]]:
        """Mutate biases/activations by node.id, then all connection weights by innovation."""
        if not isinstance(config, MutationConfig):
            raise ValueError("config must be a MutationConfig")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        records: list[MutationRecord] = []

        def mutate_number(
            value: float,
            probability: float,
            std: float,
            parameter: Literal["weight", "bias"],
            gene_id: int | tuple[int, int],
        ) -> float:
            if probability == 0.0 or std == 0.0:
                return value
            if rng.random() >= probability:
                return value
            changed = value + float(rng.normal(0.0, std))
            if not math.isfinite(changed):
                raise FloatingPointError(
                    f"non-finite mutation of {parameter} at gene {gene_id}"
                )
            if changed != value:
                records.append(MutationRecord(parameter, gene_id, value, changed))
            return changed

        nodes: list[NodeGene] = []
        for node in self.nodes:
            bias = mutate_number(
                node.bias, config.bias_probability, config.bias_std, "bias", node.id
            )
            activation = node.activation
            if (
                config.activation_probability > 0.0
                and rng.random() < config.activation_probability
            ):
                alternatives = tuple(
                    name for name in sorted(_ACTIVATIONS) if name != activation
                )
                activation = alternatives[int(rng.integers(len(alternatives)))]
                records.append(
                    MutationRecord("activation", node.id, node.activation, activation)
                )
            nodes.append(NodeGene(node.id, activation, bias))

        connections = [
            NEATConnectionGene(
                edge.source,
                edge.target,
                mutate_number(
                    edge.weight,
                    config.weight_probability,
                    config.weight_std,
                    "weight",
                    (edge.source, edge.target),
                ),
                edge.innovation,
                edge.enabled,
            )
            for edge in self.connections
        ]
        child = type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=nodes,
            connections=connections,
            output_ids=self.output_ids,
        )
        return child, tuple(records)

    def split_connection(
        self, rng: np.random.Generator, tracker: InnovationTracker
    ) -> tuple["NEATGenome", NEATSplitRecord]:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        if not isinstance(tracker, InnovationTracker):
            raise ValueError("tracker must be an InnovationTracker")
        tracker.validate_io(self.input_size, self.output_size, self.output_ids)

        enabled_indices = [i for i, edge in enumerate(self.connections) if edge.enabled]
        if not enabled_indices:
            raise NoEnabledConnectionError("cannot split when no connection is enabled")
        chosen_pos = enabled_indices[int(rng.integers(len(enabled_indices)))]
        target_edge = self.connections[chosen_pos]
        disabled = replace(target_edge, enabled=False)
        node_id, in_innov, out_innov = tracker.split_connection(
            target_edge.source,
            target_edge.target,
            target_edge.innovation,
            existing_node_ids=(node.id for node in self.nodes),
        )
        node = NodeGene(node_id, "identity", 0.0)
        incoming = NEATConnectionGene(target_edge.source, node_id, 1.0, in_innov, True)
        outgoing = NEATConnectionGene(
            node_id, target_edge.target, target_edge.weight, out_innov, True
        )
        child = type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=(*self.nodes, node),
            connections=(
                *self.connections[:chosen_pos],
                disabled,
                *self.connections[chosen_pos + 1 :],
                incoming,
                outgoing,
            ),
            output_ids=self.output_ids,
        )
        return child, NEATSplitRecord(disabled, node, incoming, outgoing)

    def add_connection(
        self,
        rng: np.random.Generator,
        tracker: InnovationTracker,
        *,
        weight: float,
    ) -> tuple["NEATGenome", NEATConnectionGene]:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        if not isinstance(tracker, InnovationTracker):
            raise ValueError("tracker must be an InnovationTracker")
        tracker.validate_io(self.input_size, self.output_size, self.output_ids)
        weight = _finite_real(weight, "weight")
        _, plain_added = self._full_cppn.add_connection(rng, weight=weight)
        innov = tracker.connection_innovation(plain_added.source, plain_added.target)
        added = NEATConnectionGene(
            plain_added.source, plain_added.target, plain_added.weight, innov, True
        )
        child = type(self)(
            input_size=self.input_size,
            output_size=self.output_size,
            nodes=self.nodes,
            connections=(*self.connections, added),
            output_ids=self.output_ids,
        )
        return child, added

    def mutate_structure(
        self,
        config: StructuralMutationConfig,
        rng: np.random.Generator,
        tracker: InnovationTracker,
    ) -> tuple["NEATGenome", dict[str, object]]:
        if not isinstance(config, StructuralMutationConfig):
            raise ValueError("config must be a StructuralMutationConfig")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be an explicit numpy.random.Generator")
        if not isinstance(tracker, InnovationTracker):
            raise ValueError("tracker must be an InnovationTracker")
        tracker.validate_io(self.input_size, self.output_size, self.output_ids)

        hidden = len(self.nodes) - self.output_size
        enabled_count = sum(1 for edge in self.connections if edge.enabled)
        total_count = len(self.connections)
        if hidden > config.max_hidden or enabled_count > config.max_connections:
            raise ValueError("parent graph exceeds structural mutation limits")
        before = {
            "hidden": hidden,
            "enabled_connections": enabled_count,
            "total_connections": total_count,
        }
        if config.split_prob == 0.0 and config.add_prob == 0.0:
            return self, {
                "operation": "none",
                "applied": False,
                "before": dict(before),
                "after": dict(before),
                "reason": None,
                "change": None,
            }
        draw = float(rng.random())
        if draw < config.split_prob:
            op = "split"
        elif draw < config.split_prob + config.add_prob:
            op = "add"
        else:
            op = "none"
        record: dict[str, object] = {
            "operation": op,
            "applied": False,
            "before": dict(before),
            "after": dict(before),
            "reason": None,
            "change": None,
        }
        if op == "none":
            return self, record
        if op == "split":
            if enabled_count == 0:
                record["reason"] = "no_enabled_connection"
                return self, record
            if enabled_count == config.max_connections:
                record["reason"] = "connection_limit"
                return self, record
            if hidden == config.max_hidden:
                record["reason"] = "hidden_limit"
                return self, record
            child, split = self.split_connection(rng, tracker)
            record["applied"] = True
            record["after"] = {
                "hidden": len(child.nodes) - child.output_size,
                "enabled_connections": sum(1 for e in child.connections if e.enabled),
                "total_connections": len(child.connections),
            }
            record["change"] = asdict(split)
            return child, record
        if enabled_count == config.max_connections:
            record["reason"] = "connection_limit"
            return self, record
        weight = float(rng.uniform(-config.add_weight_range, config.add_weight_range))
        try:
            child, added = self.add_connection(rng, tracker, weight=weight)
        except NoLegalConnectionError:
            record["reason"] = "no_legal_connection"
            return self, record
        record["applied"] = True
        record["after"] = {
            "hidden": len(child.nodes) - child.output_size,
            "enabled_connections": sum(1 for e in child.connections if e.enabled),
            "total_connections": len(child.connections),
        }
        record["change"] = asdict(added)
        return child, record

    def activate(
        self,
        inputs: Sequence[float] | np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        return self._evaluator.activate(inputs, rng=rng)


def _validate_compatible_neat_collection(genomes: Sequence[NEATGenome]) -> None:
    if not genomes:
        raise ValueError("expected at least one NEATGenome")
    first = genomes[0]
    if not isinstance(first, NEATGenome):
        raise ValueError("expected NEATGenome instances")
    innov_to_edge: dict[int, tuple[int, int]] = {}
    edge_to_innov: dict[tuple[int, int], int] = {}
    for genome in genomes:
        if not isinstance(genome, NEATGenome):
            raise ValueError("expected NEATGenome instances")
        if (
            genome.input_size != first.input_size
            or genome.output_size != first.output_size
            or genome.output_ids != first.output_ids
        ):
            raise ValueError("genomes have incompatible I/O contracts")
        for edge in genome.connections:
            pair = (edge.source, edge.target)
            known_pair = innov_to_edge.get(edge.innovation)
            if known_pair is not None and known_pair != pair:
                raise ValueError(
                    f"incompatible innovation mapping at innovation {edge.innovation}"
                )
            known_inn = edge_to_innov.get(pair)
            if known_inn is not None and known_inn != edge.innovation:
                raise ValueError(
                    f"incompatible innovation mapping for edge {pair}: "
                    f"{known_inn} vs {edge.innovation}"
                )
            innov_to_edge[edge.innovation] = pair
            edge_to_innov[pair] = edge.innovation


def _validate_compatible_neat_pair(first: NEATGenome, second: NEATGenome) -> None:
    _validate_compatible_neat_collection((first, second))


def _has_directed_path(
    edges: Iterable[NEATConnectionGene],
    start: int,
    goal: int,
    *,
    enabled_only: bool = False,
    skip_innovation: int | None = None,
) -> bool:
    adjacency: dict[int, list[int]] = {}
    for edge in edges:
        if enabled_only and not edge.enabled:
            continue
        if skip_innovation is not None and edge.innovation == skip_innovation:
            continue
        adjacency.setdefault(edge.source, []).append(edge.target)
    visited = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for nxt in adjacency.get(current, ()):
            if nxt == goal:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _has_bypass_via_new_edge(
    edges: Iterable[NEATConnectionGene],
    start: int,
    goal: int,
    *,
    skip_innovation: int,
    new_innovations: set[int],
) -> bool:
    if not new_innovations:
        return False
    forward_adj: dict[int, list[int]] = {}
    backward_adj: dict[int, list[int]] = {}
    new_enabled_edges: list[NEATConnectionGene] = []
    for edge in edges:
        if not edge.enabled or edge.innovation == skip_innovation:
            continue
        forward_adj.setdefault(edge.source, []).append(edge.target)
        backward_adj.setdefault(edge.target, []).append(edge.source)
        if edge.innovation in new_innovations:
            new_enabled_edges.append(edge)
    if not new_enabled_edges:
        return False

    forward_seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in forward_adj.get(cur, ()):
            if nxt not in forward_seen:
                forward_seen.add(nxt)
                queue.append(nxt)
    if goal not in forward_seen:
        return False

    backward_seen = {goal}
    queue = deque([goal])
    while queue:
        cur = queue.popleft()
        for prv in backward_adj.get(cur, ()):
            if prv not in backward_seen:
                backward_seen.add(prv)
                queue.append(prv)

    return any(
        edge.source in forward_seen and edge.target in backward_seen
        for edge in new_enabled_edges
    )


def crossover(
    parent_a: NEATGenome,
    parent_b: NEATGenome,
    rng: np.random.Generator,
    *,
    preference: Literal["first", "second", "equal"] = "first",
    max_hidden: int | None = None,
    max_enabled_connections: int | None = None,
) -> tuple[NEATGenome, dict[str, object]]:
    """Standard NEAT crossover preserving feedforward DAG and optional size caps."""
    _validate_compatible_neat_pair(parent_a, parent_b)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be an explicit numpy.random.Generator")
    if preference not in ("first", "second", "equal"):
        raise ValueError("preference must be 'first', 'second', or 'equal'")
    if max_hidden is not None:
        if not _is_id(max_hidden):
            raise ValueError("max_hidden must be a nonnegative integer")
        max_hidden = int(max_hidden)
        for parent in (parent_a, parent_b):
            if len(parent.nodes) - parent.output_size > max_hidden:
                raise ValueError("parent exceeds max_hidden")
    if max_enabled_connections is not None:
        if not _is_id(max_enabled_connections):
            raise ValueError("max_enabled_connections must be a nonnegative integer")
        max_enabled_connections = int(max_enabled_connections)
        for parent in (parent_a, parent_b):
            if sum(1 for e in parent.connections if e.enabled) > max_enabled_connections:
                raise ValueError("parent exceeds max_enabled_connections")

    nodes_a = {node.id: node for node in parent_a.nodes}
    nodes_b = {node.id: node for node in parent_b.nodes}
    edges_a = {edge.innovation: edge for edge in parent_a.connections}
    edges_b = {edge.innovation: edge for edge in parent_b.connections}

    if preference in ("first", "second"):
        dominant = parent_a if preference == "first" else parent_b
        chosen_nodes: list[NodeGene] = []
        for dom_node in dominant.nodes:
            if dom_node.id in nodes_a and dom_node.id in nodes_b:
                chosen_nodes.append(
                    nodes_a[dom_node.id] if rng.random() < 0.5 else nodes_b[dom_node.id]
                )
            else:
                chosen_nodes.append(dom_node)
        chosen_edges: list[NEATConnectionGene] = []
        for dom_edge in dominant.connections:
            inn = dom_edge.innovation
            if inn in edges_a and inn in edges_b:
                weight = edges_a[inn].weight if rng.random() < 0.5 else edges_b[inn].weight
                chosen_edges.append(
                    NEATConnectionGene(
                        dom_edge.source,
                        dom_edge.target,
                        weight,
                        inn,
                        dom_edge.enabled,
                    )
                )
            else:
                chosen_edges.append(dom_edge)
        child = NEATGenome(
            input_size=dominant.input_size,
            output_size=dominant.output_size,
            nodes=chosen_nodes,
            connections=chosen_edges,
            output_ids=dominant.output_ids,
        )
        return child, {
            "preference": preference,
            "skipped_cycle_innovations": [],
            "skipped_limit_innovations": [],
        }

    # preference == "equal": start from parent_a's skeleton and enabled states.
    node_map: dict[int, NodeGene] = {}
    for node_a in parent_a.nodes:
        if node_a.id in nodes_b:
            node_map[node_a.id] = node_a if rng.random() < 0.5 else nodes_b[node_a.id]
        else:
            node_map[node_a.id] = node_a

    b_disabled_shared: list[int] = []
    base_edges: dict[int, NEATConnectionGene] = {}
    for edge_a in parent_a.connections:
        inn = edge_a.innovation
        if inn in edges_b:
            edge_b = edges_b[inn]
            weight = edge_a.weight if rng.random() < 0.5 else edge_b.weight
            base_edges[inn] = NEATConnectionGene(
                edge_a.source, edge_a.target, weight, inn, edge_a.enabled
            )
            if edge_a.enabled and not edge_b.enabled:
                b_disabled_shared.append(inn)
        else:
            base_edges[inn] = edge_a

    def disable_bypassed(
        edge_dict: dict[int, NEATConnectionGene], new_b_innovs: set[int]
    ) -> dict[int, NEATConnectionGene]:
        updated = dict(edge_dict)
        for inn in b_disabled_shared:
            candidate = updated[inn]
            if candidate.enabled and _has_bypass_via_new_edge(
                updated.values(),
                candidate.source,
                candidate.target,
                skip_innovation=inn,
                new_innovations=new_b_innovs,
            ):
                updated[inn] = replace(candidate, enabled=False)
        return updated

    working_edges = dict(base_edges)
    accepted_b_innovs: set[int] = set()
    existing_pairs = {(e.source, e.target) for e in working_edges.values()}
    skipped_cycle: list[int] = []
    skipped_limit: list[int] = []

    for edge_b in parent_b.connections:
        if edge_b.innovation in edges_a:
            continue
        pair = (edge_b.source, edge_b.target)
        if pair in existing_pairs or (
            edge_b.source >= parent_a.input_size
            and _has_directed_path(
                working_edges.values(), edge_b.target, edge_b.source, enabled_only=False
            )
        ):
            skipped_cycle.append(edge_b.innovation)
            continue

        trial_nodes = dict(node_map)
        if edge_b.source >= parent_a.input_size and edge_b.source not in trial_nodes:
            trial_nodes[edge_b.source] = nodes_b[edge_b.source]
        if edge_b.target not in trial_nodes:
            trial_nodes[edge_b.target] = nodes_b[edge_b.target]
        trial_hidden = len(trial_nodes) - parent_a.output_size
        if max_hidden is not None and trial_hidden > max_hidden:
            skipped_limit.append(edge_b.innovation)
            continue

        trial_b_innovs = {*accepted_b_innovs, edge_b.innovation}
        trial_edges = dict(working_edges)
        trial_edges[edge_b.innovation] = edge_b
        trial_edges = disable_bypassed(trial_edges, trial_b_innovs)
        trial_enabled = sum(1 for e in trial_edges.values() if e.enabled)
        if max_enabled_connections is not None and trial_enabled > max_enabled_connections:
            skipped_limit.append(edge_b.innovation)
            continue

        node_map = trial_nodes
        working_edges = trial_edges
        accepted_b_innovs = trial_b_innovs
        existing_pairs.add(pair)

    child = NEATGenome(
        input_size=parent_a.input_size,
        output_size=parent_a.output_size,
        nodes=tuple(node_map[nid] for nid in sorted(node_map)),
        connections=tuple(working_edges[inn] for inn in sorted(working_edges)),
        output_ids=parent_a.output_ids,
    )
    return child, {
        "preference": preference,
        "skipped_cycle_innovations": skipped_cycle,
        "skipped_limit_innovations": skipped_limit,
    }


@dataclass(frozen=True)
class CompatibilityConfig:
    c_excess: float = 2.0
    c_disjoint: float = 2.0
    c_weight: float = 0.4
    c_bias: float = 0.2
    c_activation: float = 0.5
    distance_threshold: float = 0.75
    small_genome_threshold: int = 1

    def __post_init__(self) -> None:
        for name in ("c_excess", "c_disjoint", "c_weight", "c_bias", "c_activation"):
            val = _finite_real(getattr(self, name), name)
            if val < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, val)
        thresh = _finite_real(self.distance_threshold, "distance_threshold")
        if thresh <= 0.0:
            raise ValueError("distance_threshold must be positive")
        object.__setattr__(self, "distance_threshold", thresh)
        if not _is_id(self.small_genome_threshold) or int(self.small_genome_threshold) < 1:
            raise ValueError("small_genome_threshold must be a positive integer")
        object.__setattr__(self, "small_genome_threshold", int(self.small_genome_threshold))


def compatibility_distance(
    first: NEATGenome, second: NEATGenome, config: CompatibilityConfig
) -> float:
    """Compute symmetric NEAT + CPPN node compatibility distance in O(|V| + |E|)."""
    _validate_compatible_neat_pair(first, second)
    if not isinstance(config, CompatibilityConfig):
        raise ValueError("config must be a CompatibilityConfig")

    conns_a = first.connections
    conns_b = second.connections
    max_a = conns_a[-1].innovation if conns_a else -1
    max_b = conns_b[-1].innovation if conns_b else -1
    cutoff = min(max_a, max_b)

    idx_a = 0
    idx_b = 0
    excess = 0
    disjoint = 0
    matching_conns = 0
    weight_diff_sum = 0.0
    while idx_a < len(conns_a) and idx_b < len(conns_b):
        inn_a = conns_a[idx_a].innovation
        inn_b = conns_b[idx_b].innovation
        if inn_a == inn_b:
            matching_conns += 1
            weight_diff_sum += abs(conns_a[idx_a].weight - conns_b[idx_b].weight)
            idx_a += 1
            idx_b += 1
        elif inn_a < inn_b:
            if inn_a > cutoff:
                excess += 1
            else:
                disjoint += 1
            idx_a += 1
        else:
            if inn_b > cutoff:
                excess += 1
            else:
                disjoint += 1
            idx_b += 1
    while idx_a < len(conns_a):
        if conns_a[idx_a].innovation > cutoff:
            excess += 1
        else:
            disjoint += 1
        idx_a += 1
    while idx_b < len(conns_b):
        if conns_b[idx_b].innovation > cutoff:
            excess += 1
        else:
            disjoint += 1
        idx_b += 1

    larger = max(len(conns_a), len(conns_b))
    normalizer = 1 if larger < config.small_genome_threshold else max(larger, 1)
    mean_weight_diff = (
        weight_diff_sum / matching_conns if matching_conns > 0 else 0.0
    )

    nodes_a = first.nodes
    nodes_b = second.nodes
    na = 0
    nb = 0
    matching_nodes = 0
    bias_diff_sum = 0.0
    activation_mismatches = 0
    while na < len(nodes_a) and nb < len(nodes_b):
        id_a = nodes_a[na].id
        id_b = nodes_b[nb].id
        if id_a == id_b:
            matching_nodes += 1
            bias_diff_sum += abs(nodes_a[na].bias - nodes_b[nb].bias)
            if nodes_a[na].activation != nodes_b[nb].activation:
                activation_mismatches += 1
            na += 1
            nb += 1
        elif id_a < id_b:
            na += 1
        else:
            nb += 1
    mean_bias_diff = bias_diff_sum / matching_nodes if matching_nodes > 0 else 0.0
    act_mismatch_rate = (
        activation_mismatches / matching_nodes if matching_nodes > 0 else 0.0
    )

    distance = (
        (config.c_excess * excess + config.c_disjoint * disjoint) / normalizer
        + config.c_weight * mean_weight_diff
        + config.c_bias * mean_bias_diff
        + config.c_activation * act_mismatch_rate
    )
    if not math.isfinite(distance):
        raise FloatingPointError("non-finite compatibility distance")
    return float(distance)


@dataclass(frozen=True)
class Species:
    species_id: int
    representative: NEATGenome
    member_indices: tuple[int, ...]


@dataclass(frozen=True)
class SpeciationResult:
    assignments: tuple[int, ...]
    species: tuple[Species, ...]
    next_species_id: int


def speciate(
    genomes: Sequence[NEATGenome],
    config: CompatibilityConfig,
    *,
    representatives: Sequence[tuple[int, NEATGenome]] = (),
    next_species_id: int = 0,
) -> SpeciationResult:
    """Pure deterministic leader-based species classification without fitness data."""
    if not isinstance(genomes, Sequence) or isinstance(genomes, (str, bytes)) or not genomes:
        raise ValueError("genomes must be a nonempty sequence of NEATGenome")
    if not isinstance(config, CompatibilityConfig):
        raise ValueError("config must be a CompatibilityConfig")
    if not _is_id(next_species_id):
        raise ValueError("next_species_id must be a nonnegative integer")
    next_id = int(next_species_id)

    if not isinstance(representatives, Sequence) or isinstance(
        representatives, (str, bytes)
    ):
        raise ValueError("representatives must be a sequence")
    rep_list: list[tuple[int, NEATGenome]] = []
    last_sid = -1
    for item in representatives:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("representatives entries must be (species_id, NEATGenome) tuples")
        sid, rep_genome = item
        if not _is_id(sid) or int(sid) <= last_sid:
            raise ValueError("representatives must have strictly ascending nonnegative species_ids")
        if not isinstance(rep_genome, NEATGenome):
            raise ValueError("representative genome must be a NEATGenome")
        sid_i = int(sid)
        last_sid = sid_i
        rep_list.append((sid_i, rep_genome))
    if rep_list and next_id <= last_sid:
        raise ValueError("next_species_id must exceed all existing representative species_ids")
    _validate_compatible_neat_collection(
        tuple((*genomes, *(rep_genome for _, rep_genome in rep_list)))
    )

    members: dict[int, list[int]] = {sid: [] for sid, _ in rep_list}
    assignments: list[int] = []
    for index, genome in enumerate(genomes):
        assigned_sid: int | None = None
        for sid, rep_genome in rep_list:
            if compatibility_distance(genome, rep_genome, config) < config.distance_threshold:
                assigned_sid = sid
                break
        if assigned_sid is None:
            assigned_sid = next_id
            next_id += 1
            rep_list.append((assigned_sid, genome))
            members[assigned_sid] = []
        members[assigned_sid].append(index)
        assignments.append(assigned_sid)

    surviving = tuple(
        Species(sid, rep_genome, tuple(members[sid]))
        for sid, rep_genome in rep_list
        if members[sid]
    )
    return SpeciationResult(tuple(assignments), surviving, next_id)

