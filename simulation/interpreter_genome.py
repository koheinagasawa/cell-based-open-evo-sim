"""Direct-encoded per-Profile slot assignment genome for ProfiledInterpreter (Step 2-B)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

_PROFILE_IDS: tuple[int, ...] = (0, 1, 2)
_SLOT_NAMES: tuple[str, ...] = (
    "bud",
    "contraction",
    "child_profile_logits",
    "bend",
)
_TUPLE_SLOTS: frozenset[str] = frozenset({"bud", "child_profile_logits"})
_DEFAULT_PROFILE_SLOTS: dict[str, tuple[int, int, int] | int] = {
    "bud": (4, 5, 6),
    "contraction": 7,
    "child_profile_logits": (8, 9, 10),
    "bend": 11,
}


def _validate_raw_index(value: object, raw_size: int, label: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer in [0, {raw_size - 1}]")
    idx = int(value)
    if not 0 <= idx < raw_size:
        raise ValueError(f"{label} ({idx}) out of bounds for raw_size={raw_size}")
    return idx


def _tuple_or_slice(indices: tuple[int, int, int]) -> slice | np.ndarray:
    a, b, c = indices
    if b == a + 1 and c == a + 2:
        return slice(a, a + 3)
    arr = np.asarray(indices, dtype=int)
    arr.setflags(write=False)
    return arr


class InterpreterGenome:
    """Immutable direct lookup table mapping each Profile's action/differentiation slots to raw indices."""

    __slots__ = ("raw_size", "profiles", "_key")

    def __init__(
        self,
        profiles: Mapping[int, Mapping[str, object]],
        *,
        raw_size: int = 12,
    ) -> None:
        if not isinstance(raw_size, Integral) or isinstance(raw_size, bool) or int(raw_size) < 2:
            raise ValueError("raw_size must be an integer >= 2")
        r_size = int(raw_size)
        if not isinstance(profiles, Mapping):
            raise ValueError("profiles must be a mapping keyed by profile IDs (0, 1, 2)")
        norm_keys = {
            int(k)
            for k in profiles
            if isinstance(k, Integral) and not isinstance(k, bool)
        }
        if len(norm_keys) != len(profiles) or norm_keys != set(_PROFILE_IDS):
            raise ValueError(f"profiles must contain exact keys {_PROFILE_IDS}")

        frozen_profiles: dict[int, Mapping[str, tuple[int, int, int] | int]] = {}
        key_parts: list[tuple[object, ...]] = []
        for pid in _PROFILE_IDS:
            raw_map = next(v for k, v in profiles.items() if int(k) == pid)
            if not isinstance(raw_map, Mapping) or set(raw_map.keys()) != set(_SLOT_NAMES):
                raise ValueError(
                    f"profile {pid} slot map must contain exact keys {_SLOT_NAMES}"
                )
            clean_map: dict[str, tuple[int, int, int] | int] = {}
            for s_name in _SLOT_NAMES:
                raw_val = raw_map[s_name]
                if s_name in _TUPLE_SLOTS:
                    if (
                        not isinstance(raw_val, Sequence)
                        or isinstance(raw_val, (str, bytes))
                        or len(raw_val) != 3
                    ):
                        raise ValueError(
                            f"profile {pid} slot {s_name!r} must be a 3-element sequence"
                        )
                    tup = (
                        _validate_raw_index(raw_val[0], r_size, f"P{pid}.{s_name}[0]"),
                        _validate_raw_index(raw_val[1], r_size, f"P{pid}.{s_name}[1]"),
                        _validate_raw_index(raw_val[2], r_size, f"P{pid}.{s_name}[2]"),
                    )
                    clean_map[s_name] = tup
                else:
                    clean_map[s_name] = _validate_raw_index(
                        raw_val, r_size, f"P{pid}.{s_name}"
                    )
            frozen_profiles[pid] = MappingProxyType(clean_map)
            key_parts.append(
                (
                    pid,
                    clean_map["bud"],
                    clean_map["contraction"],
                    clean_map["child_profile_logits"],
                    clean_map["bend"],
                )
            )

        self.raw_size: int = r_size
        self.profiles: Mapping[int, Mapping[str, tuple[int, int, int] | int]] = (
            MappingProxyType(frozen_profiles)
        )
        self._key = (r_size, tuple(key_parts))

    @classmethod
    def default(cls, raw_size: int = 12) -> InterpreterGenome:
        return cls(
            {pid: dict(_DEFAULT_PROFILE_SLOTS) for pid in _PROFILE_IDS},
            raw_size=raw_size,
        )

    def copy(self) -> InterpreterGenome:
        return InterpreterGenome(
            {pid: dict(self.profiles[pid]) for pid in _PROFILE_IDS},
            raw_size=self.raw_size,
        )

    def with_profile_slots(self, profile_id: int, **overrides: object) -> InterpreterGenome:
        if (
            not isinstance(profile_id, Integral)
            or isinstance(profile_id, bool)
            or int(profile_id) not in _PROFILE_IDS
        ):
            raise ValueError(f"profile_id must be one of {_PROFILE_IDS}")
        unknown = set(overrides.keys()) - set(_SLOT_NAMES)
        if unknown:
            raise ValueError(f"unknown slot names: {sorted(unknown)}")
        new_profiles = {pid: dict(self.profiles[pid]) for pid in _PROFILE_IDS}
        new_profiles[int(profile_id)].update(overrides)  # type: ignore[arg-type]
        return InterpreterGenome(new_profiles, raw_size=self.raw_size)

    def to_slot_defs(self, profile_id: int) -> dict[str, slice | int | np.ndarray]:
        if (
            not isinstance(profile_id, Integral)
            or isinstance(profile_id, bool)
            or int(profile_id) not in _PROFILE_IDS
        ):
            raise ValueError(f"profile_id must be one of {_PROFILE_IDS}")
        pmap = self.profiles[int(profile_id)]
        return {
            "state": slice(0, 4),
            "bud": _tuple_or_slice(pmap["bud"]),  # type: ignore[arg-type]
            "contraction": int(pmap["contraction"]),  # type: ignore[arg-type]
            "child_profile_logits": _tuple_or_slice(pmap["child_profile_logits"]),  # type: ignore[arg-type]
            "bend": int(pmap["bend"]),  # type: ignore[arg-type]
        }

    def differing_loci_from_default(self) -> int:
        ref = _DEFAULT_PROFILE_SLOTS
        diff = 0
        for pid in _PROFILE_IDS:
            pmap = self.profiles[pid]
            for s_name in _SLOT_NAMES:
                cur_v = pmap[s_name]
                ref_v = ref[s_name]
                if s_name in _TUPLE_SLOTS:
                    diff += sum(int(a != b) for a, b in zip(cur_v, ref_v))  # type: ignore[arg-type]
                else:
                    diff += int(cur_v != ref_v)
        return diff

    def mutate(
        self, slot_mutation_prob: float, rng: np.random.Generator
    ) -> tuple[InterpreterGenome, list[dict[str, object]]]:
        if (
            not isinstance(slot_mutation_prob, Real)
            or isinstance(slot_mutation_prob, bool)
            or not math.isfinite(float(slot_mutation_prob))
            or not 0.0 <= float(slot_mutation_prob) <= 1.0
        ):
            raise ValueError("slot_mutation_prob must be a finite real in [0, 1]")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator")
        prob = float(slot_mutation_prob)
        if prob == 0.0:
            return self.copy(), []

        next_profiles: dict[int, dict[str, tuple[int, int, int] | int]] = {}
        changes: list[dict[str, object]] = []
        for pid in _PROFILE_IDS:
            pmap = self.profiles[pid]
            updated: dict[str, tuple[int, int, int] | int] = {}
            for s_name in _SLOT_NAMES:
                cur_val = pmap[s_name]
                if s_name in _TUPLE_SLOTS:
                    elems = list(cur_val)  # type: ignore[arg-type]
                    for elem_i in range(3):
                        if rng.random() < prob:
                            old_idx = int(elems[elem_i])
                            offset = int(rng.integers(1, self.raw_size))
                            new_idx = int((old_idx + offset) % self.raw_size)
                            elems[elem_i] = new_idx
                            changes.append(
                                {
                                    "profile": pid,
                                    "slot": s_name,
                                    "index": elem_i,
                                    "before": old_idx,
                                    "after": new_idx,
                                }
                            )
                    updated[s_name] = (elems[0], elems[1], elems[2])
                else:
                    old_idx = int(cur_val)  # type: ignore[arg-type]
                    if rng.random() < prob:
                        offset = int(rng.integers(1, self.raw_size))
                        new_idx = int((old_idx + offset) % self.raw_size)
                        updated[s_name] = new_idx
                        changes.append(
                            {
                                "profile": pid,
                                "slot": s_name,
                                "index": None,
                                "before": old_idx,
                                "after": new_idx,
                            }
                        )
                    else:
                        updated[s_name] = old_idx
            next_profiles[pid] = updated
        return InterpreterGenome(next_profiles, raw_size=self.raw_size), changes

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "raw_size": self.raw_size,
            "profiles": {
                str(pid): {
                    "bud": list(self.profiles[pid]["bud"]),  # type: ignore[arg-type]
                    "contraction": int(self.profiles[pid]["contraction"]),  # type: ignore[arg-type]
                    "child_profile_logits": list(
                        self.profiles[pid]["child_profile_logits"]  # type: ignore[arg-type]
                    ),
                    "bend": int(self.profiles[pid]["bend"]),  # type: ignore[arg-type]
                }
                for pid in _PROFILE_IDS
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> InterpreterGenome:
        if not isinstance(data, Mapping) or set(data.keys()) != {
            "schema_version",
            "raw_size",
            "profiles",
        }:
            raise ValueError("invalid InterpreterGenome dictionary keys")
        ver = data.get("schema_version")
        if type(ver) is not int or ver != 1:
            raise ValueError("unsupported InterpreterGenome schema_version")
        raw_sz = data.get("raw_size")
        if not isinstance(raw_sz, Integral) or isinstance(raw_sz, bool):
            raise ValueError("InterpreterGenome raw_size must be an integer")
        raw_profiles = data.get("profiles")
        if not isinstance(raw_profiles, Mapping):
            raise ValueError("InterpreterGenome profiles must be a mapping")
        parsed: dict[int, Mapping[str, object]] = {}
        for k, v in raw_profiles.items():
            if isinstance(k, bool) or not isinstance(k, (str, Integral)):
                raise ValueError(f"invalid profile key {k!r}")
            if isinstance(k, str):
                if k not in ("0", "1", "2"):
                    raise ValueError(f"invalid profile key {k!r}")
                pid = int(k)
            else:
                pid = int(k)
            if pid in parsed:
                raise ValueError(f"duplicate profile key {pid}")
            parsed[pid] = v  # type: ignore[assignment]
        return cls(parsed, raw_size=int(raw_sz))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, InterpreterGenome):
            return NotImplemented
        return self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)


def crossover_interpreter(
    first: InterpreterGenome,
    second: InterpreterGenome,
    rng: object,
) -> tuple[InterpreterGenome, dict[str, object]]:
    """Direct homologous recombination across (profile_id, slot_name) units."""
    if not isinstance(first, InterpreterGenome) or not isinstance(
        second, InterpreterGenome
    ):
        raise ValueError("both parents must be InterpreterGenome instances")
    if first.raw_size != second.raw_size:
        raise ValueError("InterpreterGenome parents must share the same raw_size")

    child_profiles: dict[int, dict[str, tuple[int, int, int] | int]] = {}
    sources: dict[str, str] = {}
    differing = 0
    for pid in _PROFILE_IDS:
        pa = first.profiles[pid]
        pb = second.profiles[pid]
        merged: dict[str, tuple[int, int, int] | int] = {}
        for s_name in _SLOT_NAMES:
            va = pa[s_name]
            vb = pb[s_name]
            locus = f"P{pid}.{s_name}"
            if va == vb:
                merged[s_name] = va
                sources[locus] = "shared"
            else:
                differing += 1
                pick_a = bool(rng.random() < 0.5)  # type: ignore[attr-defined]
                merged[s_name] = va if pick_a else vb
                sources[locus] = "first" if pick_a else "second"
        child_profiles[pid] = merged
    return (
        InterpreterGenome(child_profiles, raw_size=first.raw_size),
        {"differing_slots": differing, "sources": sources},
    )
