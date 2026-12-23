"""Direct-encoded per-Profile slot assignment genome for ProfiledInterpreter (Step 2-B / Step 3-C)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

_PROFILE_IDS: tuple[int, ...] = (0, 1, 2)
_TUPLE_SLOTS: frozenset[str] = frozenset({"bud", "reproduce", "child_profile_logits"})

_SLOTS_NO_REPRODUCE: tuple[str, ...] = (
    "bud",
    "contraction",
    "child_profile_logits",
    "bend",
)
_SLOTS_STEM_REPRODUCE: tuple[str, ...] = (
    "bud",
    "contraction",
    "reproduce",
    "child_profile_logits",
    "bend",
)
_DEFAULT_SLOTS_12: dict[str, tuple[int, int, int] | int] = {
    "bud": (4, 5, 6),
    "contraction": 7,
    "child_profile_logits": (8, 9, 10),
    "bend": 11,
}
_DEFAULT_SLOTS_15_STEM: dict[str, tuple[int, int, int] | int] = {
    "bud": (4, 5, 6),
    "contraction": 7,
    "reproduce": (8, 9, 10),
    "child_profile_logits": (11, 12, 13),
    "bend": 14,
}
_DEFAULT_SLOTS_15_SOMA: dict[str, tuple[int, int, int] | int] = {
    "bud": (4, 5, 6),
    "contraction": 7,
    "child_profile_logits": (11, 12, 13),
    "bend": 14,
}


def _layout(
    include_reproduce: bool,
) -> tuple[
    dict[int, tuple[str, ...]],
    dict[int, dict[str, tuple[int, int, int] | int]],
    int,
]:
    """Return (slot_names_by_profile, default_slots_by_profile, min_raw_size)."""
    if not isinstance(include_reproduce, bool):
        raise ValueError("include_reproduce must be a boolean")
    if not include_reproduce:
        return (
            {pid: _SLOTS_NO_REPRODUCE for pid in _PROFILE_IDS},
            {pid: dict(_DEFAULT_SLOTS_12) for pid in _PROFILE_IDS},
            2,
        )
    return (
        {
            0: _SLOTS_STEM_REPRODUCE,
            1: _SLOTS_NO_REPRODUCE,
            2: _SLOTS_NO_REPRODUCE,
        },
        {
            0: dict(_DEFAULT_SLOTS_15_STEM),
            1: dict(_DEFAULT_SLOTS_15_SOMA),
            2: dict(_DEFAULT_SLOTS_15_SOMA),
        },
        15,
    )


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

    __slots__ = ("raw_size", "include_reproduce", "profiles", "_key")

    def __init__(
        self,
        profiles: Mapping[int, Mapping[str, object]],
        *,
        raw_size: int = 12,
        include_reproduce: bool = False,
    ) -> None:
        slot_names_by_pid, _, min_raw_size = _layout(include_reproduce)
        if (
            not isinstance(raw_size, Integral)
            or isinstance(raw_size, bool)
            or int(raw_size) < min_raw_size
        ):
            raise ValueError(
                f"raw_size must be an integer >= {min_raw_size}"
            )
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
            expected_slots = slot_names_by_pid[pid]
            raw_map = next(v for k, v in profiles.items() if int(k) == pid)
            if not isinstance(raw_map, Mapping) or set(raw_map.keys()) != set(
                expected_slots
            ):
                raise ValueError(
                    f"profile {pid} slot map must contain exact keys {expected_slots}"
                )
            clean_map: dict[str, tuple[int, int, int] | int] = {}
            for s_name in expected_slots:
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
                (pid, *(clean_map[s_name] for s_name in expected_slots))
            )

        self.raw_size: int = r_size
        self.include_reproduce: bool = include_reproduce
        self.profiles: Mapping[int, Mapping[str, tuple[int, int, int] | int]] = (
            MappingProxyType(frozen_profiles)
        )
        self._key = (r_size, include_reproduce, tuple(key_parts))

    @classmethod
    def default(
        cls,
        raw_size: int | None = None,
        *,
        include_reproduce: bool = False,
    ) -> InterpreterGenome:
        _, defaults_by_pid, _ = _layout(include_reproduce)
        resolved_raw_size = (
            (15 if include_reproduce else 12) if raw_size is None else raw_size
        )
        return cls(
            defaults_by_pid,
            raw_size=resolved_raw_size,
            include_reproduce=include_reproduce,
        )

    def copy(self) -> InterpreterGenome:
        return InterpreterGenome(
            {pid: dict(self.profiles[pid]) for pid in _PROFILE_IDS},
            raw_size=self.raw_size,
            include_reproduce=self.include_reproduce,
        )

    def with_profile_slots(self, profile_id: int, **overrides: object) -> InterpreterGenome:
        if (
            not isinstance(profile_id, Integral)
            or isinstance(profile_id, bool)
            or int(profile_id) not in _PROFILE_IDS
        ):
            raise ValueError(f"profile_id must be one of {_PROFILE_IDS}")
        pid = int(profile_id)
        slot_names_by_pid, _, _ = _layout(self.include_reproduce)
        unknown = set(overrides.keys()) - set(slot_names_by_pid[pid])
        if unknown:
            raise ValueError(f"unknown slot names: {sorted(unknown)}")
        new_profiles = {p: dict(self.profiles[p]) for p in _PROFILE_IDS}
        new_profiles[pid].update(overrides)  # type: ignore[arg-type]
        return InterpreterGenome(
            new_profiles,
            raw_size=self.raw_size,
            include_reproduce=self.include_reproduce,
        )

    def to_slot_defs(self, profile_id: int) -> dict[str, slice | int | np.ndarray]:
        if (
            not isinstance(profile_id, Integral)
            or isinstance(profile_id, bool)
            or int(profile_id) not in _PROFILE_IDS
        ):
            raise ValueError(f"profile_id must be one of {_PROFILE_IDS}")
        pid = int(profile_id)
        slot_names_by_pid, _, _ = _layout(self.include_reproduce)
        pmap = self.profiles[pid]
        slots: dict[str, slice | int | np.ndarray] = {"state": slice(0, 4)}
        for s_name in slot_names_by_pid[pid]:
            if s_name in _TUPLE_SLOTS:
                slots[s_name] = _tuple_or_slice(pmap[s_name])  # type: ignore[arg-type]
            else:
                slots[s_name] = int(pmap[s_name])  # type: ignore[arg-type]
        return slots

    def differing_loci_from_default(self) -> int:
        slot_names_by_pid, defaults_by_pid, _ = _layout(self.include_reproduce)
        diff = 0
        for pid in _PROFILE_IDS:
            pmap = self.profiles[pid]
            ref = defaults_by_pid[pid]
            for s_name in slot_names_by_pid[pid]:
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

        slot_names_by_pid, _, _ = _layout(self.include_reproduce)
        next_profiles: dict[int, dict[str, tuple[int, int, int] | int]] = {}
        changes: list[dict[str, object]] = []
        for pid in _PROFILE_IDS:
            pmap = self.profiles[pid]
            updated: dict[str, tuple[int, int, int] | int] = {}
            for s_name in slot_names_by_pid[pid]:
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
        return (
            InterpreterGenome(
                next_profiles,
                raw_size=self.raw_size,
                include_reproduce=self.include_reproduce,
            ),
            changes,
        )

    def to_dict(self) -> dict[str, object]:
        slot_names_by_pid, _, _ = _layout(self.include_reproduce)
        profiles_dict: dict[str, dict[str, object]] = {}
        for pid in _PROFILE_IDS:
            pmap = self.profiles[pid]
            profiles_dict[str(pid)] = {
                s_name: (
                    list(pmap[s_name])  # type: ignore[arg-type]
                    if s_name in _TUPLE_SLOTS
                    else int(pmap[s_name])  # type: ignore[arg-type]
                )
                for s_name in slot_names_by_pid[pid]
            }
        if not self.include_reproduce:
            return {
                "schema_version": 1,
                "raw_size": self.raw_size,
                "profiles": profiles_dict,
            }
        return {
            "schema_version": 2,
            "raw_size": self.raw_size,
            "include_reproduce": True,
            "profiles": profiles_dict,
        }

    def canonical_hash(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> InterpreterGenome:
        if not isinstance(data, Mapping):
            raise ValueError("invalid InterpreterGenome dictionary keys")
        ver = data.get("schema_version")
        if type(ver) is not int or ver not in (1, 2):
            raise ValueError("unsupported InterpreterGenome schema_version")
        if ver == 1:
            if set(data.keys()) != {"schema_version", "raw_size", "profiles"}:
                raise ValueError("invalid InterpreterGenome dictionary keys")
            include_reproduce = False
        else:
            if set(data.keys()) != {
                "schema_version",
                "raw_size",
                "include_reproduce",
                "profiles",
            }:
                raise ValueError("invalid InterpreterGenome dictionary keys")
            raw_inc = data.get("include_reproduce")
            if not isinstance(raw_inc, bool):
                raise ValueError("InterpreterGenome include_reproduce must be a boolean")
            include_reproduce = raw_inc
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
        return cls(
            parsed,
            raw_size=int(raw_sz),
            include_reproduce=include_reproduce,
        )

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
    if first.include_reproduce != second.include_reproduce:
        raise ValueError(
            "InterpreterGenome parents must share the same include_reproduce setting"
        )

    slot_names_by_pid, _, _ = _layout(first.include_reproduce)
    child_profiles: dict[int, dict[str, tuple[int, int, int] | int]] = {}
    sources: dict[str, str] = {}
    differing = 0
    for pid in _PROFILE_IDS:
        pa = first.profiles[pid]
        pb = second.profiles[pid]
        merged: dict[str, tuple[int, int, int] | int] = {}
        for s_name in slot_names_by_pid[pid]:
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
        InterpreterGenome(
            child_profiles,
            raw_size=first.raw_size,
            include_reproduce=first.include_reproduce,
        ),
        {"differing_slots": differing, "sources": sources},
    )
