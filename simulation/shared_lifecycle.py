"""Multi-agent shared-environment lifecycle separating within-agent bud and offspring birth."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
from typing import Literal

import numpy as np

from simulation.agent import Agent
from simulation.bending_organism import (
    BENDING_HOMOGENEOUS_PRESET,
    BENDING_TISSUE_PRESETS,
    AdhesionConfig,
    BendingOrganismInterpreter,
    BendingTissuePreset,
    adhesion_bonds_for_new_birth,
    hinges_for_new_birth,
    lineage_bonds_for_hinges,
)
from simulation.cell import Cell
from simulation.cppn import (
    CompatibilityConfig,
    CPPNGenome,
    InnovationTracker,
    MutationConfig,
    MutationRecord,
    NEATGenome,
    StructuralMutationConfig,
    compatibility_distance,
    crossover,
)
from simulation.interpreter import ProfiledInterpreter, SlotBasedInterpreter
from simulation.interpreter_genome import InterpreterGenome, crossover_interpreter
from simulation.physics.inertial import (
    InertialPhysicsConfig,
    InertialPhysicsSolver,
    PhysicalBond,
    PhysicsFailure,
    validate_external_forces,
)
from simulation.policies import ConstantMaintenance
from simulation.world import World

BASE_INPUT_SIZE = 18
SENSING_INPUT_IDS: tuple[int, ...] = (18, 19, 20, 21)
SENSING_INPUT_SIZE = BASE_INPUT_SIZE + len(SENSING_INPUT_IDS)
BYPRODUCT_SENSING_INPUT_IDS: tuple[int, ...] = (22, 23, 24)
BYPRODUCT_INPUT_SIZE = SENSING_INPUT_SIZE + len(BYPRODUCT_SENSING_INPUT_IDS)
SIGNAL_INPUT_IDS: tuple[int, ...] = (22, 23, 24, 25)
SIGNAL_INPUT_SIZE = SENSING_INPUT_SIZE + len(SIGNAL_INPUT_IDS)
SUPPORTED_INPUT_SIZES: tuple[int, ...] = (
    BASE_INPUT_SIZE,
    SENSING_INPUT_SIZE,
    BYPRODUCT_INPUT_SIZE,
    SIGNAL_INPUT_SIZE,
)


def _expected_input_size(
    environment_sensing: bool,
    bond_signaling: bool,
    byproduct_sensing: bool = False,
) -> int:
    if bond_signaling and byproduct_sensing:
        raise ValueError(
            "bond_signaling and byproduct_sensing cannot both be enabled"
        )
    if bond_signaling:
        return SIGNAL_INPUT_SIZE
    if byproduct_sensing:
        return BYPRODUCT_INPUT_SIZE
    if environment_sensing:
        return SENSING_INPUT_SIZE
    return BASE_INPUT_SIZE


def _require_finite_real(value, name: str, *, allow_zero: bool = True) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier} and finite")
    return result


def _require_positive_int(value, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _genome_hash(genome: CPPNGenome) -> str:
    payload = json.dumps(
        genome.to_dict(), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _neat_genome_hash(genome: NEATGenome) -> str:
    payload = json.dumps(
        genome.to_dict(), sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _copy_crossover_record(record: Mapping[str, object] | None) -> dict | None:
    if record is None:
        return None
    return {
        "preference": str(record["preference"]),
        "skipped_cycle_innovations": list(record["skipped_cycle_innovations"]),  # type: ignore[arg-type]
        "skipped_limit_innovations": list(record["skipped_limit_innovations"]),  # type: ignore[arg-type]
    }


def _copy_interpreter_crossover_record(
    record: Mapping[str, object] | None,
) -> dict | None:
    if record is None:
        return None
    return {
        "differing_slots": int(record["differing_slots"]),  # type: ignore[arg-type]
        "sources": dict(record["sources"]),  # type: ignore[arg-type]
    }


def _serialize_mutation_record(record: MutationRecord) -> dict:
    gene_id = (
        list(record.gene_id)
        if isinstance(record.gene_id, tuple)
        else record.gene_id
    )
    return {
        "parameter": record.parameter,
        "gene_id": gene_id,
        "before": record.before,
        "after": record.after,
    }


def _copy_mutation_record(record: dict) -> dict:
    copied = dict(record)
    if isinstance(copied.get("gene_id"), list):
        copied["gene_id"] = list(copied["gene_id"])
    return copied


def _copy_structural_record(record: dict | None) -> dict | None:
    if record is None:
        return None
    change = record.get("change")
    copied_change = (
        None
        if change is None
        else {
            k: dict(v) if isinstance(v, dict) else v
            for k, v in change.items()
        }
    )
    return {
        "operation": record["operation"],
        "applied": bool(record["applied"]),
        "before": dict(record["before"]),
        "after": dict(record["after"]),
        "reason": record["reason"],
        "change": copied_change,
    }


def _proportional_shares(requests: Sequence[float], limit: float) -> list[float]:
    """Allocate up to `limit` proportionally without floating-point overshoot."""
    total_request = float(sum(requests))
    if limit <= 0.0 or total_request <= 0.0:
        return [0.0 for _ in requests]
    if limit >= total_request:
        return [float(r) for r in requests]
    ratio = limit / total_request
    shares = [float(r) * ratio for r in requests]
    share_sum = float(sum(shares))
    if share_sum > limit and share_sum > 0.0:
        scale = limit / share_sum
        shares = [s * scale for s in shares]
    while float(sum(shares)) > limit:
        shares = [
            float(np.nextafter(s, 0.0)) if s > 0.0 else 0.0 for s in shares
        ]
    return shares


def _validate_regen_map_2d(
    raw, *, height: int, width: int, name: str
) -> tuple[tuple[float, ...], ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{name} must be a 2D sequence of finite nonnegative reals")
    if len(raw) != height:
        raise ValueError(f"{name} height must match grid height ({height})")
    normalized_rows = []
    for row in raw:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError(
                f"{name} rows must be sequences of finite nonnegative reals"
            )
        if len(row) != width:
            raise ValueError(f"{name} width must match grid width ({width})")
        normalized_rows.append(
            tuple(_require_finite_real(val, name) for val in row)
        )
    return tuple(normalized_rows)


@dataclass(frozen=True)
class SoilFertilityConfig:
    """Opt-in dynamic soil fertility (niche construction) scaling local regeneration.

    Fertility is a bounded non-conserved ecological state per tile in
    [min_fertility, max_fertility]. Within each control interval:
      1) intake (harvest): tile fertility decreases by harvest_depletion_rate * tile_taken
      2) death: each dying cell on a tile adds fixed structural-biomass humus
         (+corpse_fertility_gain), independently of corpse_return_fraction
      3) regeneration: tile regeneration scales as base_regen * fertility (preserving exact
         resource conservation), then fertility relaxes toward baseline_fertility.
    """

    initial_fertility: float = 1.0
    baseline_fertility: float = 1.0
    min_fertility: float = 0.0
    max_fertility: float = 2.0
    corpse_fertility_gain: float = 0.0
    harvest_depletion_rate: float = 0.0
    relaxation_rate: float = 0.0

    def __post_init__(self) -> None:
        min_f = _require_finite_real(self.min_fertility, "min_fertility")
        max_f = _require_finite_real(
            self.max_fertility, "max_fertility", allow_zero=False
        )
        if min_f > max_f:
            raise ValueError("min_fertility must be <= max_fertility")
        init_f = _require_finite_real(self.initial_fertility, "initial_fertility")
        if not min_f <= init_f <= max_f:
            raise ValueError(
                "initial_fertility must be within [min_fertility, max_fertility]"
            )
        base_f = _require_finite_real(self.baseline_fertility, "baseline_fertility")
        if not min_f <= base_f <= max_f:
            raise ValueError(
                "baseline_fertility must be within [min_fertility, max_fertility]"
            )
        gain = _require_finite_real(
            self.corpse_fertility_gain, "corpse_fertility_gain"
        )
        depl = _require_finite_real(
            self.harvest_depletion_rate, "harvest_depletion_rate"
        )
        relax = _require_finite_real(self.relaxation_rate, "relaxation_rate")
        if relax > 1.0:
            raise ValueError("relaxation_rate must be within [0, 1]")
        object.__setattr__(self, "min_fertility", min_f)
        object.__setattr__(self, "max_fertility", max_f)
        object.__setattr__(self, "initial_fertility", init_f)
        object.__setattr__(self, "baseline_fertility", base_f)
        object.__setattr__(self, "corpse_fertility_gain", gain)
        object.__setattr__(self, "harvest_depletion_rate", depl)
        object.__setattr__(self, "relaxation_rate", relax)


@dataclass(frozen=True)
class ByproductConfig:
    """Opt-in secondary resource (Resource B) excreted from Type 0 metabolic costs.

    Thermodynamic contract:
      - Resource B has zero external regeneration; it is populated solely from
        excretion_fraction * actual_paid(maintenance + action) of Type 0 cells.
      - Type 1 cells harvest Resource B and do not excrete back into B (preventing
        perpetual-motion loops).
      - Resource B diffuses conservatively via 4-neighbor reflective diffusion and
        may decay exponentially by decay_rate per interval.
    """

    capacity: float = 2.0
    initial_fill: float = 0.0
    excretion_fraction: float = 0.0
    diffusion_rate: float = 0.0
    decay_rate: float = 0.0

    def __post_init__(self) -> None:
        cap = _require_finite_real(self.capacity, "capacity")
        fill = _require_finite_real(self.initial_fill, "initial_fill")
        if fill > 1.0:
            raise ValueError("initial_fill must be within [0, 1]")
        exc = _require_finite_real(self.excretion_fraction, "excretion_fraction")
        if exc > 1.0:
            raise ValueError("excretion_fraction must be within [0, 1]")
        diff = _require_finite_real(self.diffusion_rate, "diffusion_rate")
        if diff > 0.25:
            raise ValueError("diffusion_rate must be within [0, 0.25]")
        dec = _require_finite_real(self.decay_rate, "decay_rate")
        if dec > 1.0:
            raise ValueError("decay_rate must be within [0, 1]")
        object.__setattr__(self, "capacity", cap)
        object.__setattr__(self, "initial_fill", fill)
        object.__setattr__(self, "excretion_fraction", exc)
        object.__setattr__(self, "diffusion_rate", diff)
        object.__setattr__(self, "decay_rate", dec)


@dataclass(frozen=True)
class ResourceGridConfig:
    """Configuration for a finite, regenerating 2D resource grid."""

    width: int
    height: int
    cell_size: float
    capacity: float
    regen_per_interval: float
    max_intake_per_cell: float
    initial_fill: float = 1.0
    regen_map: tuple[tuple[float, ...], ...] | None = None
    regen_maps: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    regen_switch_interval: int | None = None
    diffusion_rate: float = 0.0
    soil_fertility: SoilFertilityConfig | None = None
    byproduct: ByproductConfig | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "width", _require_positive_int(self.width, "width"))
        object.__setattr__(
            self, "height", _require_positive_int(self.height, "height")
        )
        object.__setattr__(
            self,
            "cell_size",
            _require_finite_real(self.cell_size, "cell_size", allow_zero=False),
        )
        object.__setattr__(
            self, "capacity", _require_finite_real(self.capacity, "capacity")
        )
        object.__setattr__(
            self,
            "regen_per_interval",
            _require_finite_real(self.regen_per_interval, "regen_per_interval"),
        )
        object.__setattr__(
            self,
            "max_intake_per_cell",
            _require_finite_real(self.max_intake_per_cell, "max_intake_per_cell"),
        )
        fill = _require_finite_real(self.initial_fill, "initial_fill")
        if fill > 1.0:
            raise ValueError("initial_fill must be within [0, 1]")
        object.__setattr__(self, "initial_fill", fill)
        if self.regen_map is not None and self.regen_maps is not None:
            raise ValueError("cannot specify both regen_map and regen_maps")
        if self.regen_map is not None:
            object.__setattr__(
                self,
                "regen_map",
                _validate_regen_map_2d(
                    self.regen_map,
                    height=self.height,
                    width=self.width,
                    name="regen_map",
                ),
            )
        if self.regen_maps is not None:
            if self.regen_switch_interval is None:
                raise ValueError(
                    "regen_maps requires regen_switch_interval to be specified"
                )
            if isinstance(self.regen_maps, (str, bytes)) or not isinstance(
                self.regen_maps, Sequence
            ) or len(self.regen_maps) == 0:
                raise ValueError(
                    "regen_maps must be a non-empty sequence of 2D regeneration maps"
                )
            normalized_maps = tuple(
                _validate_regen_map_2d(
                    m, height=self.height, width=self.width, name="regen_maps"
                )
                for m in self.regen_maps
            )
            object.__setattr__(self, "regen_maps", normalized_maps)
            object.__setattr__(
                self,
                "regen_switch_interval",
                _require_positive_int(
                    self.regen_switch_interval, "regen_switch_interval"
                ),
            )
        elif self.regen_switch_interval is not None:
            raise ValueError(
                "regen_switch_interval requires regen_maps to be specified"
            )
        diff = _require_finite_real(self.diffusion_rate, "diffusion_rate")
        if diff > 0.25:
            raise ValueError("diffusion_rate must be within [0, 0.25]")
        object.__setattr__(self, "diffusion_rate", diff)
        if self.soil_fertility is not None and not isinstance(
            self.soil_fertility, SoilFertilityConfig
        ):
            raise ValueError("soil_fertility must be a SoilFertilityConfig or None")
        if self.byproduct is not None and not isinstance(
            self.byproduct, ByproductConfig
        ):
            raise ValueError("byproduct must be a ByproductConfig or None")


class ResourceGrid:
    """Finite 2D resource grid centered on the world origin with order-invariant intake."""

    def __init__(self, config: ResourceGridConfig) -> None:
        if not isinstance(config, ResourceGridConfig):
            raise ValueError("config must be a ResourceGridConfig")
        self.config = config
        self.origin_x = -0.5 * config.width * config.cell_size
        self.origin_y = -0.5 * config.height * config.cell_size
        self.amounts = np.full(
            (config.height, config.width),
            config.capacity * config.initial_fill,
            dtype=float,
        )
        self._regen_arrays: tuple[np.ndarray, ...] | None = None
        self._last_regen_phase: int | None = None
        if config.regen_maps is not None:
            self._regen_arrays = tuple(
                np.asarray(m, dtype=float) for m in config.regen_maps
            )
            self._regen_array = self._regen_arrays[0]
            self._last_regen_phase = 0
        elif config.regen_map is None:
            self._regen_array = np.full(
                (config.height, config.width),
                config.regen_per_interval,
                dtype=float,
            )
        else:
            self._regen_array = np.asarray(config.regen_map, dtype=float)
        self.fertility: np.ndarray | None = (
            None
            if config.soil_fertility is None
            else np.full(
                (config.height, config.width),
                config.soil_fertility.initial_fertility,
                dtype=float,
            )
        )
        self.byproduct_amounts: np.ndarray | None = (
            None
            if config.byproduct is None
            else np.full(
                (config.height, config.width),
                config.byproduct.capacity * config.byproduct.initial_fill,
                dtype=float,
            )
        )
        self.last_intake_a: float = 0.0
        self.last_intake_b: float = 0.0

    @property
    def total_byproduct(self) -> float:
        if self.byproduct_amounts is None:
            return 0.0
        return float(np.sum(self.byproduct_amounts))

    def fertility_stats(self) -> tuple[float, float, float]:
        """Return (mean, min, max) soil fertility; fast-path (1.0, 1.0, 1.0) when disabled."""
        if self.fertility is None:
            return 1.0, 1.0, 1.0
        return (
            float(np.mean(self.fertility)),
            float(np.min(self.fertility)),
            float(np.max(self.fertility)),
        )

    @property
    def total_resource(self) -> float:
        return float(np.sum(self.amounts))

    @property
    def total_capacity(self) -> float:
        return float(self.config.width * self.config.height * self.config.capacity)

    def tile_index(self, position) -> tuple[int, int] | None:
        pos = np.asarray(position, dtype=float)
        if pos.shape[0] < 2 or not np.isfinite(pos[:2]).all():
            raise ValueError("cell position must contain finite 2D coordinates")
        ix = int(np.floor((float(pos[0]) - self.origin_x) / self.config.cell_size))
        iy = int(np.floor((float(pos[1]) - self.origin_y) / self.config.cell_size))
        if 0 <= ix < self.config.width and 0 <= iy < self.config.height:
            return (iy, ix)
        return None

    def sense_local(
        self,
        position,
        *,
        metabolism_type: int = 0,
        boundary: Literal["zero", "reflect"] = "zero",
    ) -> tuple[float, float, float]:
        """Return normalized (local_resource, grad_x, grad_y) at position.

        Uses the same tile_index mapping as harvest(). Off-grid positions and
        zero-capacity grids return (0.0, 0.0, 0.0). With boundary="zero"
        (default), adjacent tiles outside the grid are treated as 0.0 (matching
        off-grid harvest=0), producing an inward gradient at boundary tiles.
        With boundary="reflect", out-of-bounds neighbors reuse the local tile's
        normalized concentration (matching _diffuse_pool's reflective Neumann
        zero-flux boundary so uniform fields have zero gradient at edges). When
        byproduct is enabled and metabolism_type == 1, senses byproduct_amounts
        normalized by byproduct.capacity.
        """
        if (
            not isinstance(metabolism_type, Integral)
            or isinstance(metabolism_type, bool)
            or int(metabolism_type) not in (0, 1)
        ):
            raise ValueError("metabolism_type must be 0 or 1")
        if not isinstance(boundary, str) or boundary not in ("zero", "reflect"):
            raise ValueError("boundary must be 'zero' or 'reflect'")
        if int(metabolism_type) == 1 and self.byproduct_amounts is None:
            raise ValueError("metabolism_type=1 requires resource_config.byproduct")
        idx = self.tile_index(position)
        if int(metabolism_type) == 1:
            assert self.byproduct_amounts is not None
            assert self.config.byproduct is not None
            arr = self.byproduct_amounts
            cap = self.config.byproduct.capacity
        else:
            arr = self.amounts
            cap = self.config.capacity
        if idx is None or cap <= 0.0:
            return 0.0, 0.0, 0.0
        iy, ix = idx
        inv_cap = 1.0 / cap
        local = float(arr[iy, ix]) * inv_cap
        oob = local if boundary == "reflect" else 0.0
        r_right = float(arr[iy, ix + 1]) * inv_cap if ix + 1 < self.config.width else oob
        r_left = float(arr[iy, ix - 1]) * inv_cap if ix - 1 >= 0 else oob
        r_up = float(arr[iy + 1, ix]) * inv_cap if iy + 1 < self.config.height else oob
        r_down = float(arr[iy - 1, ix]) * inv_cap if iy - 1 >= 0 else oob
        return local, 0.5 * (r_right - r_left), 0.5 * (r_up - r_down)

    def validate(self) -> None:
        if (
            self.amounts.shape != (self.config.height, self.config.width)
            or not np.isfinite(self.amounts).all()
            or float(np.min(self.amounts)) < -1e-12
            or float(np.max(self.amounts)) > self.config.capacity + 1e-12
        ):
            raise ValueError("resource grid amounts are out of valid bounds")
        if self.fertility is not None:
            sf = self.config.soil_fertility
            assert sf is not None
            if (
                self.fertility.shape != (self.config.height, self.config.width)
                or not np.isfinite(self.fertility).all()
                or float(np.min(self.fertility)) < sf.min_fertility - 1e-12
                or float(np.max(self.fertility)) > sf.max_fertility + 1e-12
            ):
                raise ValueError("resource grid fertility is out of valid bounds")
        if self.byproduct_amounts is not None:
            bp = self.config.byproduct
            assert bp is not None
            if (
                self.byproduct_amounts.shape != (self.config.height, self.config.width)
                or not np.isfinite(self.byproduct_amounts).all()
                or float(np.min(self.byproduct_amounts)) < -1e-12
                or float(np.max(self.byproduct_amounts)) > bp.capacity + 1e-12
            ):
                raise ValueError("resource grid byproduct_amounts are out of valid bounds")

    def _harvest_pool(
        self,
        pool_amounts: np.ndarray,
        cells: Sequence,
        *,
        deplete_fertility: bool,
        scarce_recipients: dict[tuple[int, int], list[str]] | None,
    ) -> tuple[float, dict[str, float]]:
        per_cell: dict[str, float] = {}
        buckets: dict[tuple[int, int], list] = {}
        for cell in cells:
            idx = self.tile_index(cell.position)
            if idx is None:
                per_cell[cell.id] = 0.0
            else:
                buckets.setdefault(idx, []).append(cell)

        total_taken = 0.0
        max_intake = self.config.max_intake_per_cell
        for idx in sorted(buckets):
            iy, ix = idx
            occupants = sorted(buckets[idx], key=lambda c: c.id)
            demands = [
                min(max_intake, max(0.0, float(c.energy_max) - float(c.energy)))
                for c in occupants
            ]
            total_demand = float(sum(demands))
            available = float(pool_amounts[iy, ix])
            if available <= 0.0 or total_demand <= 0.0:
                for c in occupants:
                    per_cell[c.id] = 0.0
                continue

            shares = _proportional_shares(demands, available)

            tile_taken = 0.0
            for c, share in zip(occupants, shares):
                before = float(c.energy)
                after = min(float(c.energy_max), before + share)
                if after - before > share:
                    after = float(np.nextafter(after, before))
                actual = max(0.0, after - before)
                if (
                    scarce_recipients is not None
                    and available < total_demand
                    and actual > 0.0
                ):
                    scarce_recipients.setdefault(idx, []).append(c.id)
                c.energy = after
                per_cell[c.id] = actual
                tile_taken += actual
            pool_amounts[iy, ix] = max(0.0, available - tile_taken)
            if (
                deplete_fertility
                and self.fertility is not None
                and tile_taken > 0.0
                and self.config.soil_fertility is not None
                and self.config.soil_fertility.harvest_depletion_rate > 0.0
            ):
                sf = self.config.soil_fertility
                self.fertility[iy, ix] = max(
                    sf.min_fertility,
                    float(self.fertility[iy, ix])
                    - sf.harvest_depletion_rate * tile_taken,
                )
            total_taken += tile_taken

        return float(total_taken), per_cell

    def harvest(
        self,
        cells: Sequence,
        *,
        scarce_recipients: dict[tuple[int, int], list[str]] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Passively transfer resource from tiles to occupying cells.

        Cells sharing a depleted tile split available resource proportionally to
        their capped demand in a deterministic, input-order-invariant way.
        When byproduct is enabled, metabolism_type==0 cells harvest Resource A
        (amounts) and metabolism_type==1 cells harvest Resource B (byproduct_amounts);
        fertility depletion and scarce_recipients apply strictly to Resource A.
        """
        if self.byproduct_amounts is None:
            taken_a, per_cell = self._harvest_pool(
                self.amounts,
                cells,
                deplete_fertility=True,
                scarce_recipients=scarce_recipients,
            )
            self.last_intake_a = taken_a
            self.last_intake_b = 0.0
            return taken_a, per_cell

        type0_cells = []
        type1_cells = []
        for c in cells:
            mt = getattr(c, "metabolism_type", 0)
            if mt == 0:
                type0_cells.append(c)
            elif mt == 1:
                type1_cells.append(c)
            else:
                raise ValueError(f"unsupported cell metabolism_type: {mt!r}")
        taken_a, per_a = self._harvest_pool(
            self.amounts,
            type0_cells,
            deplete_fertility=True,
            scarce_recipients=scarce_recipients,
        )
        taken_b, per_b = self._harvest_pool(
            self.byproduct_amounts,
            type1_cells,
            deplete_fertility=False,
            scarce_recipients=None,
        )
        self.last_intake_a = taken_a
        self.last_intake_b = taken_b
        per_cell = {**per_a, **per_b}
        return float(taken_a + taken_b), per_cell

    def _deposit_pool_batch(
        self,
        pool_amounts: np.ndarray,
        capacity: float,
        deposits: Sequence[tuple[str, Sequence[float], float]],
        *,
        method_name: str,
    ) -> tuple[float, dict[str, float]]:
        per_cell: dict[str, float] = {}
        seen_ids: set[str] = set()
        buckets: dict[tuple[int, int], list[tuple[str, float]]] = {}
        for cell_id, position, requested in deposits:
            if cell_id in seen_ids:
                raise ValueError(f"duplicate cell_id in {method_name}: {cell_id}")
            seen_ids.add(cell_id)
            req = _require_finite_real(requested, "deposit amount")
            idx = self.tile_index(position)
            if idx is None or req <= 0.0:
                per_cell[cell_id] = 0.0
            else:
                buckets.setdefault(idx, []).append((cell_id, req))

        total_deposited = 0.0
        for idx in sorted(buckets):
            iy, ix = idx
            entries = sorted(buckets[idx], key=lambda item: item[0])
            reqs = [req for _, req in entries]
            before = float(pool_amounts[iy, ix])
            room = max(0.0, capacity - before)
            if room <= 0.0:
                for cell_id, _ in entries:
                    per_cell[cell_id] = 0.0
                continue
            shares = _proportional_shares(reqs, room)
            raw_sum = float(sum(shares))
            after = min(capacity, before + raw_sum)
            if after - before > raw_sum:
                after = float(np.nextafter(after, before))
            pool_amounts[iy, ix] = after
            actual_tile = max(0.0, after - before)
            if raw_sum > 0.0 and actual_tile < raw_sum:
                scale = actual_tile / raw_sum
                shares = [s * scale for s in shares]
            for (cell_id, _), share in zip(entries, shares):
                per_cell[cell_id] = float(share)
            total_deposited += actual_tile

        return float(total_deposited), per_cell

    def deposit_batch(
        self, deposits: Sequence[tuple[str, Sequence[float], float]]
    ) -> tuple[float, dict[str, float]]:
        """Deposit requested resource amounts into occupying Resource A tiles order-invariantly."""
        return self._deposit_pool_batch(
            self.amounts, self.config.capacity, deposits, method_name="deposit_batch"
        )

    def deposit_byproduct_batch(
        self, deposits: Sequence[tuple[str, Sequence[float], float]]
    ) -> tuple[float, dict[str, float]]:
        """Deposit requested byproduct amounts into occupying Resource B tiles order-invariantly."""
        if self.byproduct_amounts is None:
            return 0.0, {cell_id: 0.0 for cell_id, _, _ in deposits}
        assert self.config.byproduct is not None
        return self._deposit_pool_batch(
            self.byproduct_amounts,
            self.config.byproduct.capacity,
            deposits,
            method_name="deposit_byproduct_batch",
        )

    def enrich_soil_batch(
        self, deaths: Sequence[tuple[str, Sequence[float]]]
    ) -> float:
        """Order-invariantly enrich tile soil fertility from dying cells' structural biomass."""
        if self.fertility is None:
            return 0.0
        sf = self.config.soil_fertility
        assert sf is not None
        if sf.corpse_fertility_gain <= 0.0 or not deaths:
            return 0.0
        seen_ids: set[str] = set()
        counts: dict[tuple[int, int], int] = {}
        for cell_id, position in deaths:
            if cell_id in seen_ids:
                raise ValueError(
                    f"duplicate cell_id in enrich_soil_batch: {cell_id}"
                )
            seen_ids.add(cell_id)
            idx = self.tile_index(position)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        total_added = 0.0
        for idx in sorted(counts):
            iy, ix = idx
            before = float(self.fertility[iy, ix])
            after = min(sf.max_fertility, before + counts[idx] * sf.corpse_fertility_gain)
            self.fertility[iy, ix] = after
            total_added += max(0.0, after - before)
        return float(total_added)

    def regenerate(self, control_interval: int = 0) -> float:
        if (
            not isinstance(control_interval, Integral)
            or isinstance(control_interval, bool)
            or control_interval < 0
        ):
            raise ValueError("control_interval must be a nonnegative integer")
        if self._regen_arrays is not None:
            assert self.config.regen_switch_interval is not None
            phase = (
                int(control_interval) // self.config.regen_switch_interval
            ) % len(self._regen_arrays)
            regen_array = self._regen_arrays[phase]
            self._last_regen_phase = phase
        else:
            regen_array = self._regen_array
        before = self.amounts.copy()
        if self.fertility is None:
            np.minimum(
                self.amounts + regen_array,
                self.config.capacity,
                out=self.amounts,
            )
            return float(np.sum(self.amounts - before))
        sf = self.config.soil_fertility
        assert sf is not None
        effective_regen = regen_array * self.fertility
        np.minimum(
            self.amounts + effective_regen,
            self.config.capacity,
            out=self.amounts,
        )
        regenerated = float(np.sum(self.amounts - before))
        if sf.relaxation_rate > 0.0:
            self.fertility[...] = np.clip(
                self.fertility
                + sf.relaxation_rate * (sf.baseline_fertility - self.fertility),
                sf.min_fertility,
                sf.max_fertility,
            )
        return regenerated

    def _diffuse_pool(
        self, pool_amounts: np.ndarray, capacity: float, rate: float
    ) -> float:
        if rate == 0.0:
            return 0.0
        delta = np.zeros_like(pool_amounts)
        moved = 0.0
        if pool_amounts.shape[1] > 1:
            fx = rate * (pool_amounts[:, :-1] - pool_amounts[:, 1:])
            delta[:, :-1] -= fx
            delta[:, 1:] += fx
            moved += float(np.sum(np.abs(fx)))
        if pool_amounts.shape[0] > 1:
            fy = rate * (pool_amounts[:-1, :] - pool_amounts[1:, :])
            delta[:-1, :] -= fy
            delta[1:, :] += fy
            moved += float(np.sum(np.abs(fy)))
        updated = pool_amounts + delta
        if (
            not np.isfinite(updated).all()
            or float(np.min(updated)) < -1e-12
            or float(np.max(updated)) > capacity + 1e-12
        ):
            raise ValueError("diffusion produced out-of-bounds resource amounts")
        np.clip(updated, 0.0, capacity, out=updated)
        pool_amounts[...] = updated
        return float(moved)

    def diffuse(self) -> float:
        """Conservatively diffuse Resource A to 4-connected neighbors with reflective boundaries."""
        return self._diffuse_pool(
            self.amounts, self.config.capacity, self.config.diffusion_rate
        )

    def diffuse_byproduct(self) -> float:
        """Conservatively diffuse Resource B to 4-connected neighbors with reflective boundaries."""
        if self.byproduct_amounts is None:
            return 0.0
        assert self.config.byproduct is not None
        return self._diffuse_pool(
            self.byproduct_amounts,
            self.config.byproduct.capacity,
            self.config.byproduct.diffusion_rate,
        )

    def decay_byproduct(self) -> float:
        """Apply exponential decay to Resource B and return exact decayed total."""
        if self.byproduct_amounts is None:
            return 0.0
        assert self.config.byproduct is not None
        rate = self.config.byproduct.decay_rate
        if rate == 0.0:
            return 0.0
        before = self.byproduct_amounts.copy()
        updated = np.clip(before * (1.0 - rate), 0.0, self.config.byproduct.capacity)
        self.byproduct_amounts[...] = updated
        return float(np.sum(before - self.byproduct_amounts))

    def snapshot(self) -> dict:
        return {
            "width": self.config.width,
            "height": self.config.height,
            "cell_size": self.config.cell_size,
            "origin": [self.origin_x, self.origin_y],
            "capacity": self.config.capacity,
            "diffusion_rate": self.config.diffusion_rate,
            "regen_per_interval": self.config.regen_per_interval,
            "regen_map": (
                None
                if self.config.regen_map is None
                else [list(row) for row in self.config.regen_map]
            ),
            "regen_maps": (
                None
                if self.config.regen_maps is None
                else [
                    [list(row) for row in m] for m in self.config.regen_maps
                ]
            ),
            "regen_switch_interval": self.config.regen_switch_interval,
            "active_regen_phase": self._last_regen_phase,
            "max_intake_per_cell": self.config.max_intake_per_cell,
            "total_resource": self.total_resource,
            "total_capacity": self.total_capacity,
            "amounts": self.amounts.tolist(),
            "soil_fertility_config": (
                None
                if self.config.soil_fertility is None
                else asdict(self.config.soil_fertility)
            ),
            "fertility": (
                None if self.fertility is None else self.fertility.tolist()
            ),
            "byproduct_config": (
                None
                if self.config.byproduct is None
                else asdict(self.config.byproduct)
            ),
            "total_byproduct": self.total_byproduct,
            "byproduct_amounts": (
                None
                if self.byproduct_amounts is None
                else self.byproduct_amounts.tolist()
            ),
        }


@dataclass(frozen=True)
class CapabilityCostConfig:
    """Capability-derived per-cell maintenance cost (no hard-coded profile IDs)."""

    base_maintenance: float = 0.12
    reproduce_maintenance: float = 0.35
    bud_maintenance: float = 0.05
    actuation_maintenance_rate: float = 0.10

    def __post_init__(self) -> None:
        for name in (
            "base_maintenance",
            "reproduce_maintenance",
            "bud_maintenance",
            "actuation_maintenance_rate",
        ):
            object.__setattr__(
                self, name, _require_finite_real(getattr(self, name), name)
            )

    def maintenance_for(
        self,
        preset: BendingTissuePreset,
        *,
        can_reproduce: bool,
        axial_only: bool = False,
    ) -> float:
        if not isinstance(preset, BendingTissuePreset):
            raise ValueError("preset must be a BendingTissuePreset")
        if not isinstance(can_reproduce, bool):
            raise ValueError("can_reproduce must be a boolean")
        if not isinstance(axial_only, bool):
            raise ValueError("axial_only must be a boolean")
        if preset.can_contract:
            bend_term = 0.0 if axial_only else float(preset.max_bend_angle)
            actuation = float(preset.max_strain) + bend_term
        else:
            actuation = 0.0
        return float(
            self.base_maintenance
            + (self.reproduce_maintenance if can_reproduce else 0.0)
            + (self.bud_maintenance if preset.can_bud else 0.0)
            + self.actuation_maintenance_rate * actuation
        )


@dataclass(frozen=True)
class EnergyCostConfig:
    """Explicit energy costs for maintenance, contraction, bending, budding, and reproduction."""

    maintenance_cost: float = 0.0
    contraction_cost_rate: float = 0.0
    bend_cost_rate: float = 0.0
    bud_cost: float = 1.0
    reproduce_cost: float = 1.0
    reproduce_min_energy: float | None = None
    profile_maintenance_costs: (
        Mapping[int, float] | Sequence[tuple[int, float]] | None
    ) = None
    capability_cost: CapabilityCostConfig | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "maintenance_cost",
            _require_finite_real(self.maintenance_cost, "maintenance_cost"),
        )
        object.__setattr__(
            self,
            "contraction_cost_rate",
            _require_finite_real(self.contraction_cost_rate, "contraction_cost_rate"),
        )
        object.__setattr__(
            self,
            "bend_cost_rate",
            _require_finite_real(self.bend_cost_rate, "bend_cost_rate"),
        )
        object.__setattr__(
            self, "bud_cost", _require_finite_real(self.bud_cost, "bud_cost")
        )
        repro_cost = _require_finite_real(self.reproduce_cost, "reproduce_cost")
        object.__setattr__(self, "reproduce_cost", repro_cost)
        min_energy = (
            repro_cost
            if self.reproduce_min_energy is None
            else _require_finite_real(
                self.reproduce_min_energy, "reproduce_min_energy"
            )
        )
        if min_energy < repro_cost:
            raise ValueError("reproduce_min_energy must be >= reproduce_cost")
        object.__setattr__(self, "reproduce_min_energy", min_energy)
        if self.profile_maintenance_costs is not None:
            raw = self.profile_maintenance_costs
            if isinstance(raw, Mapping):
                items = list(raw.items())
            elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                items = []
                for entry in raw:
                    if (
                        isinstance(entry, (str, bytes))
                        or not isinstance(entry, Sequence)
                        or len(entry) != 2
                    ):
                        raise ValueError(
                            "profile_maintenance_costs entries must be (profile, cost) pairs"
                        )
                    items.append((entry[0], entry[1]))
            else:
                raise ValueError(
                    "profile_maintenance_costs must be a mapping or sequence of (profile, cost) pairs"
                )
            normalized: dict[int, float] = {}
            for profile_key, cost_val in items:
                if (
                    not isinstance(profile_key, Integral)
                    or isinstance(profile_key, bool)
                    or int(profile_key) not in (0, 1)
                ):
                    raise ValueError(
                        "profile_maintenance_costs keys must be supported profile IDs (0 or 1)"
                    )
                key_int = int(profile_key)
                if key_int in normalized:
                    raise ValueError(
                        f"duplicate profile_maintenance_costs key: {key_int}"
                    )
                normalized[key_int] = _require_finite_real(
                    cost_val, "profile_maintenance_costs"
                )
            object.__setattr__(
                self,
                "profile_maintenance_costs",
                tuple(sorted(normalized.items())),
            )
        if self.capability_cost is not None:
            if not isinstance(self.capability_cost, CapabilityCostConfig):
                raise ValueError(
                    "capability_cost must be a CapabilityCostConfig or None"
                )
            if self.profile_maintenance_costs is not None:
                raise ValueError(
                    "capability_cost and profile_maintenance_costs cannot both be set"
                )
            if self.maintenance_cost != 0.0:
                raise ValueError(
                    "maintenance_cost must be 0.0 when capability_cost is set"
                )

    def maintenance_cost_for(self, profile: int) -> float:
        if self.capability_cost is not None:
            raise ValueError(
                "use SharedLifecycleWorld.maintenance_cost_for_cell() when capability_cost is set"
            )
        if self.profile_maintenance_costs is not None:
            for key, cost in self.profile_maintenance_costs:
                if key == profile:
                    return cost
        return self.maintenance_cost


@dataclass(frozen=True)
class DeathConfig:
    """Opt-in cell death rules for starvation, optional max age, and corpse return."""

    kill_at_zero_energy: bool = True
    max_age: int | None = None
    corpse_return_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.kill_at_zero_energy, bool):
            raise ValueError("kill_at_zero_energy must be a boolean")
        if self.max_age is not None:
            object.__setattr__(
                self, "max_age", _require_positive_int(self.max_age, "max_age")
            )
        corpse_frac = _require_finite_real(
            self.corpse_return_fraction, "corpse_return_fraction"
        )
        if corpse_frac > 1.0:
            raise ValueError("corpse_return_fraction must be within [0, 1]")
        object.__setattr__(self, "corpse_return_fraction", corpse_frac)
        if not self.kill_at_zero_energy and self.max_age is None:
            raise ValueError("DeathConfig requires at least one death condition")


@dataclass(frozen=True)
class SeparationConfig:
    """Physical separation distance and momentum-conserving speed for offspring birth."""

    distance: float = 1.0
    speed: float = 0.0

    def __post_init__(self) -> None:
        dist = _require_finite_real(self.distance, "distance", allow_zero=False)
        if dist < 1.0:
            raise ValueError("distance must be >= 1.0 (two cell radii)")
        spd = _require_finite_real(self.speed, "speed")
        object.__setattr__(self, "distance", dist)
        object.__setattr__(self, "speed", spd)


_COMPATIBILITY_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "c_excess",
        "c_disjoint",
        "c_weight",
        "c_bias",
        "c_activation",
        "distance_threshold",
        "small_genome_threshold",
    }
)


@dataclass(frozen=True)
class LocalMatingConfig:
    """Opt-in local facultative NEAT + InterpreterGenome mating configuration."""

    mating_radius: float = 2.0
    crossover_prob: float = 1.0
    compatibility_config: CompatibilityConfig | None = None

    def __post_init__(self) -> None:
        radius = _require_finite_real(self.mating_radius, "mating_radius")
        prob = _require_finite_real(self.crossover_prob, "crossover_prob")
        if prob > 1.0:
            raise ValueError("crossover_prob must be within [0, 1]")
        if self.compatibility_config is not None and not isinstance(
            self.compatibility_config, CompatibilityConfig
        ):
            raise ValueError(
                "compatibility_config must be a CompatibilityConfig or None"
            )
        object.__setattr__(self, "mating_radius", radius)
        object.__setattr__(self, "crossover_prob", prob)

    def to_dict(self) -> dict[str, object]:
        return {
            "mating_radius": self.mating_radius,
            "crossover_prob": self.crossover_prob,
            "compatibility_config": (
                None
                if self.compatibility_config is None
                else asdict(self.compatibility_config)
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LocalMatingConfig:
        if not isinstance(data, Mapping) or set(data.keys()) != {
            "mating_radius",
            "crossover_prob",
            "compatibility_config",
        }:
            raise ValueError("invalid LocalMatingConfig dictionary keys")
        raw_cc = data["compatibility_config"]
        if raw_cc is None:
            compat_cfg = None
        elif (
            isinstance(raw_cc, Mapping)
            and set(raw_cc.keys()) == _COMPATIBILITY_CONFIG_KEYS
        ):
            compat_cfg = CompatibilityConfig(**raw_cc)  # type: ignore[arg-type]
        else:
            raise ValueError(
                "compatibility_config must be a valid CompatibilityConfig dict or None"
            )
        return cls(
            mating_radius=data["mating_radius"],  # type: ignore[arg-type]
            crossover_prob=data["crossover_prob"],  # type: ignore[arg-type]
            compatibility_config=compat_cfg,
        )


def _select_mating_partner_from_candidates(
    *,
    parent_agent_id: str,
    parent_position: Sequence[float] | np.ndarray,
    parent_neat: NEATGenome,
    cells: Sequence[tuple[str, Sequence[float] | np.ndarray]],
    agents_by_id: Mapping[str, tuple[int, NEATGenome]],
    mating_config: LocalMatingConfig,
) -> tuple[str | None, float | None, float | None, int]:
    """Deterministically select closest compatible foreign partner within mating_radius.

    Returns (partner_agent_id, min_cell_distance, compatibility_distance, incompatible_skips).
    Deduplicates foreign living cells by agent_id keeping minimum Euclidean distance and breaks
    ties by smallest partner agent_order. Compatibility filter uses strict '<' matching cppn.py.
    """
    px = float(parent_position[0])
    py = float(parent_position[1])
    radius = mating_config.mating_radius
    min_dist_by_agent: dict[str, float] = {}
    for other_agent_id, other_pos in cells:
        if other_agent_id == parent_agent_id:
            continue
        dist = math.hypot(float(other_pos[0]) - px, float(other_pos[1]) - py)
        if dist <= radius:
            prev = min_dist_by_agent.get(other_agent_id)
            if prev is None or dist < prev:
                min_dist_by_agent[other_agent_id] = dist

    if not min_dist_by_agent:
        return None, None, None, 0

    candidates = sorted(
        (
            (min_dist, agents_by_id[aid][0], aid, agents_by_id[aid][1])
            for aid, min_dist in min_dist_by_agent.items()
        ),
        key=lambda item: (item[0], item[1]),
    )
    dist_cfg = (
        mating_config.compatibility_config
        if mating_config.compatibility_config is not None
        else CompatibilityConfig()
    )
    if mating_config.compatibility_config is None:
        min_dist, _, partner_id, partner_neat = candidates[0]
        delta = compatibility_distance(parent_neat, partner_neat, dist_cfg)
        return partner_id, float(min_dist), float(delta), 0

    threshold = dist_cfg.distance_threshold
    skips = 0
    for min_dist, _, partner_id, partner_neat in candidates:
        delta = compatibility_distance(parent_neat, partner_neat, dist_cfg)
        if delta < threshold:
            return partner_id, float(min_dist), float(delta), skips
        skips += 1
    return None, None, None, skips


class SharedLifecycleInterpreter(SlotBasedInterpreter):
    """Map an 11-element Raw Vector to State, bud, contraction, and optional reproduce."""

    def __init__(
        self, *, allow_profile_one: bool = False, reproduce_enabled: bool = True
    ) -> None:
        if not isinstance(reproduce_enabled, bool):
            raise ValueError("reproduce_enabled must be a boolean")
        slot_defs: dict[str, slice | int] = {
            "state": slice(0, 4),
            "bud": slice(4, 7),
            "contraction": 7,
        }
        if reproduce_enabled:
            slot_defs["reproduce"] = slice(8, 11)
        super().__init__(slot_defs)
        self._allowed_profiles = (0, 1) if allow_profile_one else (0,)
        self._reproduce_enabled = reproduce_enabled

    def interpret(self, output, profile=0) -> dict:
        if profile not in self._allowed_profiles:
            raise ValueError(f"unsupported shared-lifecycle profile: {profile}")
        if isinstance(output, dict):
            raise ValueError("expected an 11-element Raw Vector, not keyed outputs")
        vector = np.asarray(output, dtype=float)
        if vector.shape != (11,) or not np.isfinite(vector).all():
            raise ValueError("expected a finite 11-element Raw Vector")
        slots = super().interpret(vector, profile)
        slots["contraction"] = float(np.clip(slots["contraction"], -1, 1))
        return slots


def _build_lifecycle_interpreter(
    birth_profile: int | None,
    profile_one_contraction_slot: int,
    profile_one_reproduce_enabled: bool = True,
) -> tuple[int, ProfiledInterpreter]:
    if birth_profile is not None and (
        not isinstance(birth_profile, Integral)
        or isinstance(birth_profile, bool)
        or birth_profile not in (0, 1)
    ):
        raise ValueError("birth_profile must be 0 or 1")
    if (
        not isinstance(profile_one_contraction_slot, Integral)
        or isinstance(profile_one_contraction_slot, bool)
        or profile_one_contraction_slot not in (0, 7)
    ):
        raise ValueError("profile_one_contraction_slot must be 0 or 7")
    if not isinstance(profile_one_reproduce_enabled, bool):
        raise ValueError("profile_one_reproduce_enabled must be a boolean")
    if not profile_one_reproduce_enabled and birth_profile is None:
        raise ValueError(
            "disabling reproduce for Profile 1 requires an explicit birth_profile"
        )

    resolved_birth_profile = 0 if birth_profile is None else int(birth_profile)
    mapping = SharedLifecycleInterpreter(allow_profile_one=birth_profile is not None)
    profiles = {0: mapping} if birth_profile is None else {0: mapping, 1: mapping}
    if int(profile_one_contraction_slot) == 0 or not profile_one_reproduce_enabled:
        if birth_profile is None:
            raise ValueError("remapping Profile 1 requires an explicit birth_profile")
        alternate = SharedLifecycleInterpreter(
            allow_profile_one=True,
            reproduce_enabled=profile_one_reproduce_enabled,
        )
        if int(profile_one_contraction_slot) == 0:
            alternate.slot_defs["contraction"] = 0
        profiles[1] = alternate
    return resolved_birth_profile, ProfiledInterpreter(profiles, default_profile=0)


def _build_tissue_bending_interpreter(
    interpreter_genome: InterpreterGenome | None = None,
) -> ProfiledInterpreter:
    """Build the 15-output 3-tissue interpreter (stem-only reproduce)."""
    resolved = (
        InterpreterGenome.default(raw_size=15, include_reproduce=True)
        if interpreter_genome is None
        else interpreter_genome
    )
    return ProfiledInterpreter(
        {
            pid: BendingOrganismInterpreter(
                slot_defs=resolved.to_slot_defs(pid),
                raw_size=15,
            )
            for pid in (0, 1, 2)
        },
        default_profile=0,
    )


def _validate_lifecycle_interpreter_genome(
    interpreter_genome: InterpreterGenome | None,
) -> None:
    if interpreter_genome is None:
        return
    if not isinstance(interpreter_genome, InterpreterGenome):
        raise ValueError("interpreter_genome must be an InterpreterGenome or None")
    if interpreter_genome.raw_size != 15 or not interpreter_genome.include_reproduce:
        raise ValueError(
            "interpreter_genome in tissue_bending mode requires raw_size=15 and include_reproduce=True"
        )


class LifecycleAgent(Agent):
    """Evolutionary unit with explicit lineage metadata and inheritable rules."""

    def __init__(
        self,
        genome: CPPNGenome | None = None,
        *,
        agent_order: int = 0,
        parent_agent_id: str | None = None,
        generation: int = 0,
        birth_profile: int | None = None,
        profile_one_contraction_slot: int = 7,
        profile_one_reproduce_enabled: bool = True,
        metabolism_type: int = 0,
        tissue_bending: bool = False,
        interpreter_genome: InterpreterGenome | None = None,
        neat_genome: NEATGenome | None = None,
    ) -> None:
        if not isinstance(tissue_bending, bool):
            raise ValueError("tissue_bending must be a boolean")
        if neat_genome is not None:
            if not isinstance(neat_genome, NEATGenome):
                raise ValueError("neat_genome must be a NEATGenome or None")
            if genome is not None:
                raise ValueError(
                    "cannot specify both genome and neat_genome; genome is derived from neat_genome.to_cppn()"
                )
            resolved_genome = neat_genome.to_cppn()
        else:
            resolved_genome = genome
        expected_outputs = 15 if tissue_bending else 11
        if (
            not isinstance(resolved_genome, CPPNGenome)
            or resolved_genome.input_size not in SUPPORTED_INPUT_SIZES
            or resolved_genome.output_size != expected_outputs
        ):
            raise ValueError(
                f"shared lifecycle requires a CPPN with 18, 22, or 26 inputs and {expected_outputs} outputs (25 inputs with byproduct_sensing)"
            )
        if (
            not isinstance(agent_order, Integral)
            or isinstance(agent_order, bool)
            or agent_order < 0
        ):
            raise ValueError("agent_order must be a nonnegative integer")
        if (
            not isinstance(generation, Integral)
            or isinstance(generation, bool)
            or generation < 0
        ):
            raise ValueError("generation must be a nonnegative integer")
        if int(generation) == 0:
            if parent_agent_id is not None:
                raise ValueError("generation 0 agent must not have a parent_agent_id")
        else:
            if not isinstance(parent_agent_id, str) or not parent_agent_id:
                raise ValueError(
                    "generation > 0 agent requires a nonempty string parent_agent_id"
                )
        if (
            not isinstance(metabolism_type, Integral)
            or isinstance(metabolism_type, bool)
            or int(metabolism_type) not in (0, 1)
        ):
            raise ValueError("metabolism_type must be 0 or 1")
        if tissue_bending:
            _validate_lifecycle_interpreter_genome(interpreter_genome)
            if birth_profile is not None:
                raise ValueError(
                    "birth_profile is not supported when tissue_bending=True"
                )
            if (
                not isinstance(profile_one_contraction_slot, Integral)
                or isinstance(profile_one_contraction_slot, bool)
                or int(profile_one_contraction_slot) != 7
            ):
                raise ValueError(
                    "profile_one_contraction_slot must be 7 when tissue_bending=True"
                )
            if not isinstance(profile_one_reproduce_enabled, bool):
                raise ValueError("profile_one_reproduce_enabled must be a boolean")
            if profile_one_reproduce_enabled:
                raise ValueError(
                    "profile_one_reproduce_enabled must be False when tissue_bending=True"
                )
            resolved_birth_profile = 0
            interpreter = _build_tissue_bending_interpreter(interpreter_genome)
        else:
            if interpreter_genome is not None:
                raise ValueError(
                    "interpreter_genome requires tissue_bending=True"
                )
            resolved_birth_profile, interpreter = _build_lifecycle_interpreter(
                birth_profile,
                profile_one_contraction_slot,
                profile_one_reproduce_enabled,
            )
        self._agent_order = int(agent_order)
        self._parent_agent_id = parent_agent_id
        self._generation = int(generation)
        self._raw_birth_profile = (
            None if birth_profile is None else int(birth_profile)
        )
        self._birth_profile = resolved_birth_profile
        self._profile_one_contraction_slot = int(profile_one_contraction_slot)
        self._profile_one_reproduce_enabled = profile_one_reproduce_enabled
        self._metabolism_type = int(metabolism_type)
        self._tissue_bending = tissue_bending
        self._interpreter_genome = interpreter_genome
        self._neat_genome = neat_genome
        super().__init__(resolved_genome, interpreter, id=f"agent-{self._agent_order:06d}")

    @property
    def neat_genome(self) -> NEATGenome | None:
        return self._neat_genome

    @property
    def tissue_bending(self) -> bool:
        return self._tissue_bending

    @property
    def interpreter_genome(self) -> InterpreterGenome | None:
        return self._interpreter_genome

    @property
    def agent_order(self) -> int:
        return self._agent_order

    @property
    def parent_agent_id(self) -> str | None:
        return self._parent_agent_id

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def birth_profile(self) -> int:
        return self._birth_profile

    @property
    def profile_one_contraction_slot(self) -> int:
        return self._profile_one_contraction_slot

    @property
    def profile_one_reproduce_enabled(self) -> bool:
        return self._profile_one_reproduce_enabled

    @property
    def metabolism_type(self) -> int:
        return self._metabolism_type

    def inherit_offspring(
        self,
        agent_order: int,
        *,
        genome: CPPNGenome | None = None,
        flip_birth_profile: bool = False,
        flip_metabolism_type: bool = False,
        interpreter_genome: InterpreterGenome | None = None,
        neat_genome: NEATGenome | None = None,
        generation: int | None = None,
    ) -> LifecycleAgent:
        """Create an independent offspring Agent inheriting genotype and rules."""
        if not isinstance(flip_birth_profile, bool):
            raise ValueError("flip_birth_profile must be a boolean")
        if not isinstance(flip_metabolism_type, bool):
            raise ValueError("flip_metabolism_type must be a boolean")
        if generation is None:
            next_generation = self._generation + 1
        else:
            if (
                not isinstance(generation, Integral)
                or isinstance(generation, bool)
                or int(generation) < self._generation + 1
            ):
                raise ValueError(
                    "generation must be an integer >= parent generation + 1"
                )
            next_generation = int(generation)
        if flip_birth_profile:
            if self._raw_birth_profile is None:
                raise ValueError(
                    "flipping birth_profile requires an explicit birth_profile"
                )
            next_birth_profile: int | None = 1 - self._birth_profile
        else:
            next_birth_profile = self._raw_birth_profile
        next_metabolism = (
            1 - self._metabolism_type
            if flip_metabolism_type
            else self._metabolism_type
        )
        next_interpreter = (
            self._interpreter_genome
            if interpreter_genome is None
            else interpreter_genome
        )
        if self._neat_genome is not None or neat_genome is not None:
            if genome is not None:
                raise ValueError(
                    "cannot pass explicit genome override when using neat_genome"
                )
            if neat_genome is not None and not isinstance(neat_genome, NEATGenome):
                raise ValueError("neat_genome must be a NEATGenome or None")
            next_neat = self._neat_genome if neat_genome is None else neat_genome
            return LifecycleAgent(
                None,
                agent_order=agent_order,
                parent_agent_id=self.id,
                generation=next_generation,
                birth_profile=next_birth_profile,
                profile_one_contraction_slot=self._profile_one_contraction_slot,
                profile_one_reproduce_enabled=self._profile_one_reproduce_enabled,
                metabolism_type=next_metabolism,
                tissue_bending=self._tissue_bending,
                interpreter_genome=next_interpreter,
                neat_genome=next_neat,
            )
        return LifecycleAgent(
            self.genome.copy() if genome is None else genome,
            agent_order=agent_order,
            parent_agent_id=self.id,
            generation=next_generation,
            birth_profile=next_birth_profile,
            profile_one_contraction_slot=self._profile_one_contraction_slot,
            profile_one_reproduce_enabled=self._profile_one_reproduce_enabled,
            metabolism_type=next_metabolism,
            tissue_bending=self._tissue_bending,
            interpreter_genome=next_interpreter,
        )


class _LifecycleCell(Cell):
    def __init__(
        self,
        world: SharedLifecycleWorld,
        agent: LifecycleAgent,
        birth_order: int,
        position,
        development_position,
        energy: float,
        energy_max: float,
        velocity,
        *,
        is_seed: bool,
        profile: int | None = None,
    ) -> None:
        self._world = world
        self._agent = agent
        self._birth_order = int(birth_order)
        self._is_seed = bool(is_seed)
        self._development_position = tuple(float(x) for x in development_position)
        resolved_profile = (
            (0 if self._is_seed else agent.birth_profile)
            if profile is None
            else int(profile)
        )
        super().__init__(
            position,
            agent.genome,
            id=f"cell-{self._birth_order:06d}",
            agent_id=agent.id,
            interpreter=agent.interpreter,
            profile=resolved_profile,
            state_size=4,
            max_neighbors=0,
            include_num_neighbors=False,
            energy_init=energy,
            energy_max=energy_max,
            radius=0.5,
            mass=1,
            velocity=velocity,
        )

    @property
    def birth_order(self) -> int:
        return self._birth_order

    @property
    def is_seed(self) -> bool:
        return self._is_seed

    @property
    def development_position(self) -> tuple[float, ...]:
        return self._development_position

    @property
    def metabolism_type(self) -> int:
        return self._agent.metabolism_type

    @property
    def agent_id(self) -> str:
        return self._fixed_agent_id

    @agent_id.setter
    def agent_id(self, value) -> None:
        if hasattr(self, "_fixed_agent_id"):
            raise AttributeError("agent_id is fixed at Cell birth")
        if value != self._agent.id:
            raise ValueError(f"cell agent_id must match owning agent: {value}")
        self._fixed_agent_id = value

    @property
    def profile(self) -> int:
        return self._fixed_profile

    @profile.setter
    def profile(self, value) -> None:
        if hasattr(self, "_fixed_profile"):
            raise AttributeError("Profile is fixed at Cell birth")
        if value not in self._agent.interpreter.profiles:
            raise ValueError(f"unsupported shared-lifecycle profile: {value}")
        self._fixed_profile = value

    def sense(self, neighbors):
        return self._world.inputs_for(self.id)

    def act(self, inputs):
        raw = self.genome.activate(inputs, rng=self.rng)
        slots = self.interpreter.interpret(raw, profile=self.profile)
        self.raw_output = raw.copy()
        self.output_slots = slots
        self.next_state = slots["state"].copy()


@dataclass(frozen=True)
class _SpawnReservation:
    kind: Literal["bud", "reproduce"]
    parent_id: str
    offset: tuple[float, float]
    energy_before: float
    reserved_cost: float
    required_energy: float


class _ReservedBudding:
    def apply(self, world, parent, value, spawn_fn) -> None:
        # Within-agent bud is finalized after physics, not through the legacy spawn buffer.
        world._reserve_spawn("bud", parent, value)


class SharedLifecycleWorld(World):
    """Multi-agent shared environment separating within-agent bud and offspring birth."""

    supported_actions = ["bud", "reproduce"]

    def __init__(
        self,
        genome: CPPNGenome,
        *,
        seed: int = 0,
        physics_dt: float = 0.01,
        physics_config: InertialPhysicsConfig | None = None,
        drive_off: bool = False,
        birth_profile: int | None = None,
        profile_one_contraction_slot: int = 7,
        profile_one_reproduce_enabled: bool | None = None,
        tissue_bending: bool = False,
        homogeneous_tissue: bool = False,
        axial_only: bool = False,
        initial_energy: float = 63.0,
        energy_max: float | None = None,
        max_cells: int = 64,
        max_control_intervals: int = 1000,
        resource_config: ResourceGridConfig | None = None,
        cost_config: EnergyCostConfig | None = None,
        death_config: DeathConfig | None = None,
        separation_config: SeparationConfig | None = None,
        mutation_config: MutationConfig | None = None,
        structural_mutation_config: StructuralMutationConfig | None = None,
        birth_profile_mutation_prob: float = 0.0,
        bond_energy_transfer_rate: float = 0.0,
        environment_sensing: bool = False,
        zero_environment_inputs: bool = False,
        bond_signaling: bool = False,
        zero_bond_signals: bool = False,
        byproduct_sensing: bool = False,
        zero_byproduct_inputs: bool = False,
        second_genome: CPPNGenome | None = None,
        founder_positions: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        initial_metabolism_type: int = 0,
        second_metabolism_type: int | None = None,
        metabolism_mutation_prob: float = 0.0,
        interpreter_genome: InterpreterGenome | None = None,
        interpreter_slot_mutation_prob: float = 0.0,
        mating_config: LocalMatingConfig | None = None,
        adhesion_config: AdhesionConfig | None = None,
    ):
        if not isinstance(tissue_bending, bool):
            raise ValueError("tissue_bending must be a boolean")
        if not isinstance(homogeneous_tissue, bool):
            raise ValueError("homogeneous_tissue must be a boolean")
        if not isinstance(axial_only, bool):
            raise ValueError("axial_only must be a boolean")
        if profile_one_reproduce_enabled is None:
            resolved_profile_one_reproduce = not tissue_bending
        else:
            if not isinstance(profile_one_reproduce_enabled, bool):
                raise ValueError("profile_one_reproduce_enabled must be a boolean")
            resolved_profile_one_reproduce = profile_one_reproduce_enabled
        if not tissue_bending:
            if homogeneous_tissue:
                raise ValueError(
                    "homogeneous_tissue requires tissue_bending=True"
                )
            if axial_only:
                raise ValueError("axial_only requires tissue_bending=True")
            if (
                isinstance(cost_config, EnergyCostConfig)
                and cost_config.bend_cost_rate > 0.0
            ):
                raise ValueError(
                    "cost_config.bend_cost_rate > 0 requires tissue_bending=True"
                )
            if (
                isinstance(cost_config, EnergyCostConfig)
                and cost_config.capability_cost is not None
            ):
                raise ValueError(
                    "cost_config.capability_cost requires tissue_bending=True"
                )
        else:
            if resolved_profile_one_reproduce:
                raise ValueError(
                    "profile_one_reproduce_enabled must be False when tissue_bending=True"
                )
            if birth_profile is not None:
                raise ValueError(
                    "birth_profile is not supported when tissue_bending=True"
                )
            if profile_one_contraction_slot != 7:
                raise ValueError(
                    "profile_one_contraction_slot must be 7 when tissue_bending=True"
                )
            if (
                isinstance(cost_config, EnergyCostConfig)
                and cost_config.profile_maintenance_costs is not None
            ):
                raise ValueError(
                    "profile_maintenance_costs is not supported when tissue_bending=True"
                )
        if not isinstance(environment_sensing, bool):
            raise ValueError("environment_sensing must be a boolean")
        if not isinstance(zero_environment_inputs, bool):
            raise ValueError("zero_environment_inputs must be a boolean")
        if zero_environment_inputs and not environment_sensing:
            raise ValueError(
                "zero_environment_inputs requires environment_sensing=True"
            )
        if not isinstance(bond_signaling, bool):
            raise ValueError("bond_signaling must be a boolean")
        if not isinstance(zero_bond_signals, bool):
            raise ValueError("zero_bond_signals must be a boolean")
        if zero_bond_signals and not bond_signaling:
            raise ValueError(
                "zero_bond_signals requires bond_signaling=True"
            )
        if bond_signaling and not environment_sensing:
            raise ValueError(
                "bond_signaling requires environment_sensing=True"
            )
        if not isinstance(byproduct_sensing, bool):
            raise ValueError("byproduct_sensing must be a boolean")
        if not isinstance(zero_byproduct_inputs, bool):
            raise ValueError("zero_byproduct_inputs must be a boolean")
        if zero_byproduct_inputs and not byproduct_sensing:
            raise ValueError(
                "zero_byproduct_inputs requires byproduct_sensing=True"
            )
        if byproduct_sensing and not environment_sensing:
            raise ValueError(
                "byproduct_sensing requires environment_sensing=True"
            )
        if byproduct_sensing and bond_signaling:
            raise ValueError(
                "bond_signaling and byproduct_sensing cannot both be enabled"
            )
        if environment_sensing and resource_config is None:
            raise ValueError("environment_sensing requires resource_config")
        if (second_genome is None) != (founder_positions is None):
            raise ValueError(
                "second_genome and founder_positions must be supplied together"
            )
        expected_inputs = _expected_input_size(
            environment_sensing, bond_signaling, byproduct_sensing
        )
        expected_outputs = 15 if tissue_bending else 11
        genomes = (genome,) if second_genome is None else (genome, second_genome)
        for g in genomes:
            if not isinstance(g, CPPNGenome) or (g.input_size, g.output_size) != (
                expected_inputs,
                expected_outputs,
            ):
                raise ValueError(
                    f"shared lifecycle requires a CPPN with {expected_inputs} inputs and {expected_outputs} outputs"
                )
        if founder_positions is not None:
            if (
                not isinstance(founder_positions, Sequence)
                or len(founder_positions) != 2
            ):
                raise ValueError("founder_positions must contain two positions")
            for pos in founder_positions:
                if (
                    not isinstance(pos, Sequence)
                    or len(pos) != 2
                    or any(
                        not isinstance(x, Real)
                        or isinstance(x, bool)
                        or not math.isfinite(x)
                        for x in pos
                    )
                ):
                    raise ValueError(
                        "founder_positions must contain finite 2D positions"
                    )
            if math.dist(*founder_positions) < 1.0:
                raise ValueError(
                    "founder_positions must be at least one diameter apart"
                )
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(drive_off, bool):
            raise ValueError("drive_off must be a boolean")
        if (
            not isinstance(physics_dt, Real)
            or isinstance(physics_dt, bool)
            or physics_dt not in (0.01, 0.005)
        ):
            raise ValueError("physics_dt must be 0.01 or 0.005")
        init_energy = _require_finite_real(
            initial_energy, "initial_energy", allow_zero=False
        )
        max_energy = (
            init_energy
            if energy_max is None
            else _require_finite_real(energy_max, "energy_max", allow_zero=False)
        )
        if max_energy < init_energy:
            raise ValueError("energy_max must be >= initial_energy")
        if (
            not isinstance(max_cells, Integral)
            or isinstance(max_cells, bool)
            or max_cells < 1
        ):
            raise ValueError("max_cells must be a positive integer")
        if max_cells < len(genomes):
            raise ValueError("max_cells must accommodate both founders")
        if physics_config is not None:
            if not isinstance(physics_config, InertialPhysicsConfig):
                raise ValueError(
                    "physics_config must be an InertialPhysicsConfig or None"
                )
            if physics_config.dt != float(physics_dt):
                raise ValueError(
                    f"physics_config.dt ({physics_config.dt}) must match physics_dt ({float(physics_dt)})"
                )
            if physics_config.max_cells != int(max_cells):
                raise ValueError(
                    f"physics_config.max_cells ({physics_config.max_cells}) must match max_cells ({int(max_cells)})"
                )
        if resource_config is not None and not isinstance(
            resource_config, ResourceGridConfig
        ):
            raise ValueError("resource_config must be a ResourceGridConfig or None")
        if cost_config is not None and not isinstance(cost_config, EnergyCostConfig):
            raise ValueError("cost_config must be an EnergyCostConfig or None")
        if death_config is not None and not isinstance(death_config, DeathConfig):
            raise ValueError("death_config must be a DeathConfig or None")
        if (
            death_config is not None
            and death_config.corpse_return_fraction > 0.0
            and resource_config is None
        ):
            raise ValueError("corpse_return_fraction > 0 requires resource_config")
        if separation_config is not None and not isinstance(
            separation_config, SeparationConfig
        ):
            raise ValueError("separation_config must be a SeparationConfig or None")
        if mutation_config is not None and not isinstance(
            mutation_config, MutationConfig
        ):
            raise ValueError("mutation_config must be a MutationConfig or None")
        if structural_mutation_config is not None:
            if not isinstance(structural_mutation_config, StructuralMutationConfig):
                raise ValueError(
                    "structural_mutation_config must be a StructuralMutationConfig or None"
                )
            for g in genomes:
                hidden = len(g.nodes) - g.output_size
                edges = len(g.connections)
                if (
                    hidden > structural_mutation_config.max_hidden
                    or edges > structural_mutation_config.max_connections
                ):
                    raise ValueError(
                        "founder genome exceeds structural mutation limits"
                    )
        bp_mut_prob = _require_finite_real(
            birth_profile_mutation_prob, "birth_profile_mutation_prob"
        )
        if bp_mut_prob > 1.0:
            raise ValueError("birth_profile_mutation_prob must be within [0, 1]")
        if bp_mut_prob > 0.0 and birth_profile is None:
            raise ValueError(
                "mutating birth_profile requires an explicit birth_profile"
            )
        transfer_rate = _require_finite_real(
            bond_energy_transfer_rate, "bond_energy_transfer_rate"
        )
        if transfer_rate > 0.25:
            raise ValueError("bond_energy_transfer_rate must be within [0, 0.25]")
        if (
            not isinstance(initial_metabolism_type, Integral)
            or isinstance(initial_metabolism_type, bool)
            or int(initial_metabolism_type) not in (0, 1)
        ):
            raise ValueError("initial_metabolism_type must be 0 or 1")
        if second_metabolism_type is not None:
            if second_genome is None:
                raise ValueError(
                    "second_metabolism_type requires second_genome"
                )
            if (
                not isinstance(second_metabolism_type, Integral)
                or isinstance(second_metabolism_type, bool)
                or int(second_metabolism_type) not in (0, 1)
            ):
                raise ValueError("second_metabolism_type must be 0 or 1")
        meta_mut_prob = _require_finite_real(
            metabolism_mutation_prob, "metabolism_mutation_prob"
        )
        if meta_mut_prob > 1.0:
            raise ValueError("metabolism_mutation_prob must be within [0, 1]")
        has_byproduct = (
            resource_config is not None and resource_config.byproduct is not None
        )
        uses_type1 = (
            int(initial_metabolism_type) == 1
            or (
                second_metabolism_type is not None
                and int(second_metabolism_type) == 1
            )
            or meta_mut_prob > 0.0
        )
        if uses_type1 and not has_byproduct:
            raise ValueError(
                "Type 1 metabolism and metabolism_mutation_prob > 0 require resource_config.byproduct"
            )
        if byproduct_sensing and not has_byproduct:
            raise ValueError(
                "byproduct_sensing requires resource_config.byproduct"
            )
        if byproduct_sensing and uses_type1:
            raise ValueError(
                "byproduct_sensing cannot be combined with Type 1 metabolism or metabolism_mutation_prob > 0"
            )

        interp_mut_prob = _require_finite_real(
            interpreter_slot_mutation_prob, "interpreter_slot_mutation_prob"
        )
        if interp_mut_prob > 1.0:
            raise ValueError(
                "interpreter_slot_mutation_prob must be within [0, 1]"
            )
        interp_active = interpreter_genome is not None or interp_mut_prob > 0.0
        if interp_active and not tissue_bending:
            raise ValueError(
                "interpreter_genome and interpreter_slot_mutation_prob > 0 require tissue_bending=True"
            )
        _validate_lifecycle_interpreter_genome(interpreter_genome)
        resolved_founder_interp: InterpreterGenome | None = (
            (
                InterpreterGenome.default(raw_size=15, include_reproduce=True)
                if interpreter_genome is None
                else interpreter_genome
            )
            if interp_active
            else None
        )

        if mating_config is not None:
            if not isinstance(mating_config, LocalMatingConfig):
                raise ValueError("mating_config must be a LocalMatingConfig or None")
            if bp_mut_prob > 0.0:
                raise ValueError(
                    "mating_config is not compatible with birth_profile_mutation_prob > 0"
                )
            if meta_mut_prob > 0.0:
                raise ValueError(
                    "mating_config is not compatible with metabolism_mutation_prob > 0"
                )

        if adhesion_config is not None:
            if not isinstance(adhesion_config, AdhesionConfig):
                raise ValueError("adhesion_config must be an AdhesionConfig or None")
            if not tissue_bending:
                raise ValueError("adhesion_config requires tissue_bending=True")
            if adhesion_config.max_bond_degree != 4:
                raise ValueError(
                    "adhesion_config.max_bond_degree must be 4 in the shared-lifecycle world"
                )
        self.adhesion_config = adhesion_config
        self._adhesion_bonds: frozenset[PhysicalBond] = frozenset()

        self.max_cells = int(max_cells)
        self.max_control_intervals = _require_positive_int(
            max_control_intervals, "max_control_intervals"
        )
        self._energy_max = max_energy
        self.tissue_bending = tissue_bending
        self.homogeneous_tissue = homogeneous_tissue
        self.axial_only = axial_only
        self.birth_profile_mutation_prob = bp_mut_prob
        self.metabolism_mutation_prob = meta_mut_prob
        self.interpreter_slot_mutation_prob = interp_mut_prob
        self.mating_config = mating_config
        self.innovation_tracker: InnovationTracker | None = (
            None
            if mating_config is None
            else InnovationTracker(
                expected_inputs, expected_outputs, genomes[0].output_ids
            )
        )
        self.bond_energy_transfer_rate = transfer_rate
        self.environment_sensing = environment_sensing
        self.zero_environment_inputs = zero_environment_inputs
        self.bond_signaling = bond_signaling
        self.zero_bond_signals = zero_bond_signals
        self.byproduct_sensing = byproduct_sensing
        self.zero_byproduct_inputs = zero_byproduct_inputs
        self.resource_grid = (
            None if resource_config is None else ResourceGrid(resource_config)
        )
        self.cost_config = (
            EnergyCostConfig() if cost_config is None else cost_config
        )
        self.death_config = death_config
        self.separation_config = (
            SeparationConfig() if separation_config is None else separation_config
        )
        self.mutation_config = mutation_config
        self.structural_mutation_config = structural_mutation_config
        self._paired_founders = second_genome is not None
        self.events: list[dict] = []
        self.balance_history: list[dict] = []
        self._agent_lineage: dict[str, dict] = {}
        self._initial_resource = (
            0.0 if self.resource_grid is None else self.resource_grid.total_resource
        )
        self._initial_byproduct = (
            0.0 if self.resource_grid is None else self.resource_grid.total_byproduct
        )
        self._cumulative_totals: dict[str, float] = {
            "regenerated": 0.0,
            "intake": 0.0,
            "intake_a": 0.0,
            "intake_b": 0.0,
            "bond_energy_transferred": 0.0,
            "maintenance_due": 0.0,
            "maintenance_paid": 0.0,
            "maintenance_shortfall": 0.0,
            "action_due": 0.0,
            "action_paid": 0.0,
            "action_shortfall": 0.0,
            "type0_metabolic_paid": 0.0,
            "byproduct_excreted": 0.0,
            "byproduct_diffused": 0.0,
            "byproduct_decayed": 0.0,
            "bud_cost_paid": 0.0,
            "reproduce_cost_paid": 0.0,
            "death_energy_lost": 0.0,
            "corpse_energy_returned": 0.0,
            "resource_diffused": 0.0,
        }
        if self.tissue_bending:
            self._cumulative_totals["bend_cost_paid"] = 0.0
        self.pending_spawns: list[_SpawnReservation] = []
        self.physics_steps = 0
        self._fast_physics_intervals = 0
        self._numba_physics_substeps = 0
        self._python_physics_substeps = 0
        self.failed = False
        self.failure: dict | None = None
        self._next_birth_order = len(genomes)
        self._next_agent_order = len(genomes)
        self._phase = "initialization"
        self.drive_off = drive_off
        self._applied_commands: dict[str, float] = {}
        self._applied_bend_commands: dict[str, float] = {}
        self._cached_stiff_map: dict[str, float] | None = None
        self._cached_strain_map: dict[str, float] | None = None
        self._cached_bend_k_map: dict[str, float] | None = None
        self._cached_bend_ang_map: dict[str, float] | None = None
        self._last_physics_hinge_count = 0
        self._last_physics_hinge_agents = 0
        self._last_physics_mean_abs_bend = 0.0
        self._commands_ready = False
        self._external_forces: dict[str, np.ndarray] = {}
        self._deadline: float | None = None
        self._interval_diagnostics = {
            "max_speed": 0.0,
            "max_overlap": 0.0,
            "max_bond_length": 0.0,
        }
        self._candidate_ids: tuple[str, ...] | None = None

        founder_metabolisms = (
            (int(initial_metabolism_type),)
            if second_genome is None
            else (
                int(initial_metabolism_type),
                int(initial_metabolism_type)
                if second_metabolism_type is None
                else int(second_metabolism_type),
            )
        )
        founders = []
        cells = []
        for order, g in enumerate(genomes):
            if self.mating_config is not None:
                assert self.innovation_tracker is not None
                founder_neat = NEATGenome.from_cppn(g, self.innovation_tracker)
                agent = LifecycleAgent(
                    neat_genome=founder_neat,
                    agent_order=order,
                    birth_profile=birth_profile,
                    profile_one_contraction_slot=profile_one_contraction_slot,
                    profile_one_reproduce_enabled=resolved_profile_one_reproduce,
                    metabolism_type=founder_metabolisms[order],
                    tissue_bending=tissue_bending,
                    interpreter_genome=resolved_founder_interp,
                )
            else:
                agent = LifecycleAgent(
                    g.copy() if self._paired_founders else g,
                    agent_order=order,
                    birth_profile=birth_profile,
                    profile_one_contraction_slot=profile_one_contraction_slot,
                    profile_one_reproduce_enabled=resolved_profile_one_reproduce,
                    metabolism_type=founder_metabolisms[order],
                    tissue_bending=tissue_bending,
                    interpreter_genome=resolved_founder_interp,
                )
            self._register_agent_lineage(agent, birth_control_interval=0)
            position = (
                (0.0, 0.0) if founder_positions is None else founder_positions[order]
            )
            cell = self._new_cell(
                agent,
                order,
                position,
                (0.0, 0.0),
                init_energy,
                (0.0, 0.0),
                is_seed=True,
            )
            agent.cells.append(cell)
            founders.append(agent)
            cells.append(cell)
        self.root_agent = founders[0]
        self._initial_energy = sum(float(c.energy) for c in cells)
        resolved_physics_config = (
            replace(
                InertialPhysicsConfig(),
                dt=float(physics_dt),
                max_cells=self.max_cells,
            )
            if physics_config is None
            else physics_config
        )
        super().__init__(
            cells,
            agents=founders,
            seed=int(seed),
            energy_policy=ConstantMaintenance(0),
            reproduction_policy=_ReservedBudding(),
            use_neighbors=False,
            use_fields=False,
            physics_solver=InertialPhysicsSolver(config=resolved_physics_config),
            physics_substeps=10 if physics_dt == 0.01 else 20,
        )
        self.last_completed_snapshot = self.snapshot()

    def preset_for(self, cell: _LifecycleCell) -> BendingTissuePreset:
        """Return the bending tissue preset for a cell under tissue_bending mode."""
        if self.homogeneous_tissue:
            return BENDING_HOMOGENEOUS_PRESET
        return BENDING_TISSUE_PRESETS[int(cell.profile)]

    def maintenance_cost_for_cell(self, cell: _LifecycleCell) -> float:
        """Return per-interval maintenance cost due for a cell."""
        cap_cfg = self.cost_config.capability_cost
        if cap_cfg is not None:
            can_reproduce = (
                "reproduce" in cell.interpreter.profiles[cell.profile].slot_defs
            )
            return cap_cfg.maintenance_for(
                self.preset_for(cell),
                can_reproduce=can_reproduce,
                axial_only=self.axial_only,
            )
        return self.cost_config.maintenance_cost_for(cell.profile)

    @property
    def last_physics_hinge_count(self) -> int:
        return self._last_physics_hinge_count

    @property
    def last_physics_hinge_agents(self) -> int:
        return self._last_physics_hinge_agents

    @property
    def last_physics_mean_abs_bend(self) -> float:
        return self._last_physics_mean_abs_bend

    def _new_cell(
        self,
        agent: LifecycleAgent,
        birth_order: int,
        position,
        development_position,
        energy: float,
        velocity,
        *,
        is_seed: bool,
        profile: int | None = None,
    ) -> _LifecycleCell:
        return _LifecycleCell(
            self,
            agent,
            birth_order,
            position,
            development_position,
            energy,
            self._energy_max,
            velocity,
            is_seed=is_seed,
            profile=profile,
        )

    def inputs_for(self, cell_id: str) -> np.ndarray:
        cells = {c.id: c for c in self.cells}
        cell = cells[cell_id]
        neighbors = []
        for bond in self.physics_solver.bonds:
            if bond.first == cell_id:
                other = cells[bond.second]
            elif bond.second == cell_id:
                other = cells[bond.first]
            else:
                continue
            # Lineage bonds precede same-birth adhesion bonds, so a living parent
            # keeps slot 0.
            is_adhesion = bool(self._adhesion_bonds) and bond in self._adhesion_bonds
            neighbors.append(
                (
                    (
                        max(cell.birth_order, other.birth_order),
                        is_adhesion,
                        other.birth_order,
                    ),
                    other,
                )
            )
        neighbors.sort(key=lambda pair: pair[0])
        if len(neighbors) > 4:
            raise ValueError("physical input slots exceed four")
        relative = np.zeros((4, 2))
        mask = np.zeros(4)
        signals = (
            np.zeros(len(SIGNAL_INPUT_IDS), dtype=float)
            if self.bond_signaling
            else None
        )
        read_signals = self.bond_signaling and not self.zero_bond_signals
        for slot, (_, other) in enumerate(neighbors):
            relative[slot] = other.position - cell.position
            mask[slot] = 1
            if read_signals:
                # Bonds are strictly intra-agent (enforced by _validate_state) and
                # World.step commits next_state synchronously after all sense/act calls,
                # so other.state[2] is always the previous-interval committed signal.
                assert signals is not None
                signals[slot] = math.tanh(float(other.state[2]))
        base = np.concatenate(
            (
                cell.development_position,
                cell.state,
                relative.ravel(),
                mask,
            )
        )
        if not self.environment_sensing:
            return base
        if self.zero_environment_inputs:
            env = np.zeros(len(SENSING_INPUT_IDS), dtype=float)
        else:
            assert self.resource_grid is not None
            local, gx, gy = self.resource_grid.sense_local(
                cell.position, metabolism_type=cell.metabolism_type
            )
            norm_energy = float(cell.energy) / self._energy_max
            env = np.array([local, gx, gy, norm_energy], dtype=float)
        if self.byproduct_sensing:
            if self.zero_byproduct_inputs:
                byproduct_env = np.zeros(
                    len(BYPRODUCT_SENSING_INPUT_IDS), dtype=float
                )
            else:
                assert self.resource_grid is not None
                # metabolism_type=1 selects the byproduct pool (Resource B).
                b_local, b_gx, b_gy = self.resource_grid.sense_local(
                    cell.position, metabolism_type=1, boundary="reflect"
                )
                byproduct_env = np.array([b_local, b_gx, b_gy], dtype=float)
            return np.concatenate((base, env, byproduct_env))
        if not self.bond_signaling:
            return np.concatenate((base, env))
        assert signals is not None
        return np.concatenate((base, env, signals))

    def _spawn_event(
        self,
        kind: Literal["bud", "reproduce"],
        status: str,
        parent: _LifecycleCell,
        *,
        at_end: bool = False,
        **details,
    ) -> None:
        if kind == "bud":
            payload = {
                "event": "bud",
                "status": status,
                "agent_id": parent.agent_id,
                "parent_cell_id": parent.id,
            }
        else:
            payload = {
                "event": "agent_birth",
                "status": status,
                "parent_agent_id": parent.agent_id,
                "parent_cell_id": parent.id,
            }
        payload.update(
            {
                "control_interval": self.time,
                "time": (self.time + int(at_end)) * 0.1,
                **details,
            }
        )
        self.events.append(payload)

    def apply_reproduce(self, parent: _LifecycleCell, value) -> None:
        self._reserve_spawn("reproduce", parent, value)

    def _register_agent_lineage(
        self,
        agent: LifecycleAgent,
        *,
        birth_control_interval: int,
        mutations: Sequence[dict] = (),
        interpreter_mutations: Sequence[dict] = (),
        second_parent_agent_id: str | None = None,
        mated: bool = False,
        heterozygous_mating: bool = False,
        mating_distance: float | None = None,
        partner_compatibility_distance: float | None = None,
        nonshared_edges_inherited: int = 0,
    ) -> None:
        entry: dict = {
            "id": agent.id,
            "agent_order": agent.agent_order,
            "parent_agent_id": agent.parent_agent_id,
            "generation": agent.generation,
            "birth_control_interval": int(birth_control_interval),
            "birth_profile": agent.birth_profile,
            "metabolism_type": agent.metabolism_type,
            "profile_one_contraction_slot": agent.profile_one_contraction_slot,
            "profile_one_reproduce_enabled": agent.profile_one_reproduce_enabled,
            "hidden_nodes": len(agent.genome.nodes) - agent.genome.output_size,
            "connection_count": len(agent.genome.connections),
            "genome_hash": _genome_hash(agent.genome),
            "mutation_count": len(mutations),
            "mutations": [_copy_mutation_record(m) for m in mutations],
            "alive": True,
            "death_control_interval": None,
            "last_cell_id": None,
        }
        if agent.interpreter_genome is not None:
            entry["interpreter_hash"] = agent.interpreter_genome.canonical_hash()
            entry["interpreter_differing_loci"] = (
                agent.interpreter_genome.differing_loci_from_default()
            )
            entry["interpreter_mutation_count"] = len(interpreter_mutations)
            entry["interpreter_mutations"] = [dict(m) for m in interpreter_mutations]
        if self.mating_config is not None:
            assert agent.neat_genome is not None
            entry["second_parent_agent_id"] = second_parent_agent_id
            entry["mated"] = bool(mated)
            entry["heterozygous_mating"] = bool(heterozygous_mating)
            entry["mating_distance"] = (
                None if mating_distance is None else float(mating_distance)
            )
            entry["partner_compatibility_distance"] = (
                None
                if partner_compatibility_distance is None
                else float(partner_compatibility_distance)
            )
            entry["nonshared_edges_inherited"] = int(nonshared_edges_inherited)
            entry["enabled_connection_count"] = sum(
                1 for c in agent.neat_genome.connections if c.enabled
            )
            entry["total_connection_count"] = len(agent.neat_genome.connections)
            entry["neat_genome_hash"] = _neat_genome_hash(agent.neat_genome)
        self._agent_lineage[agent.id] = entry
        if self._paired_founders:
            self._agent_lineage[agent.id]["founder_agent_id"] = (
                agent.id
                if agent.parent_agent_id is None
                else self._agent_lineage[agent.parent_agent_id]["founder_agent_id"]
            )

    def _offspring_mutation_rng(self, child_agent_order: int) -> np.random.Generator:
        # Stream tag 0x4D555441 ('MUTA') decouples offspring mutation draws from
        # position-derived Cell RNGs while remaining deterministic per seed/order.
        ss = np.random.SeedSequence([self.seed, 0x4D555441, int(child_agent_order)])
        return np.random.Generator(np.random.PCG64(ss))

    def _birth_profile_mutation_rng(
        self, child_agent_order: int
    ) -> np.random.Generator:
        # Stream tag 0x4250524F ('BPRO') decouples birth_profile flips from CPPN
        # mutation draws so toggling bp mutation never perturbs genome RNG streams.
        ss = np.random.SeedSequence([self.seed, 0x4250524F, int(child_agent_order)])
        return np.random.Generator(np.random.PCG64(ss))

    def _structural_mutation_rng(
        self, child_agent_order: int
    ) -> np.random.Generator:
        # Stream tag 0x53545255 ('STRU') decouples structural mutations from
        # parameter mutation and birth_profile RNG streams.
        ss = np.random.SeedSequence([self.seed, 0x53545255, int(child_agent_order)])
        return np.random.Generator(np.random.PCG64(ss))

    def _metabolism_mutation_rng(
        self, child_agent_order: int
    ) -> np.random.Generator:
        # Stream tag 0x4D455441 ('META') decouples metabolism_type flips from
        # parameter, structural, and birth_profile RNG streams.
        ss = np.random.SeedSequence([self.seed, 0x4D455441, int(child_agent_order)])
        return np.random.Generator(np.random.PCG64(ss))

    def _interpreter_mutation_rng(
        self, child_agent_order: int
    ) -> np.random.Generator:
        # Stream tag 0x494E5452 ('INTR') decouples InterpreterGenome slot mutations
        # from CPPN parameter, structural, birth_profile, and metabolism RNG streams.
        ss = np.random.SeedSequence([self.seed, 0x494E5452, int(child_agent_order)])
        return np.random.Generator(np.random.PCG64(ss))

    def _mating_rng(self, child_agent_order: int) -> np.random.Generator:
        # Stream tag 0x4D415445 ('MATE') decouples crossover draws from all mutation streams.
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, 0x4D415445, int(child_agent_order)])
        )

    def _select_mating_partner(
        self, parent_cell: _LifecycleCell
    ) -> tuple[str | None, float | None, float | None, int]:
        assert self.mating_config is not None
        parent_agent: LifecycleAgent = self.agents[parent_cell.agent_id]
        assert parent_agent.neat_genome is not None
        return _select_mating_partner_from_candidates(
            parent_agent_id=parent_cell.agent_id,
            parent_position=parent_cell.position,
            parent_neat=parent_agent.neat_genome,
            cells=[(c.agent_id, c.position) for c in self.cells],
            agents_by_id={
                aid: (ag.agent_order, ag.neat_genome)
                for aid, ag in self.agents.items()
                if ag.neat_genome is not None
            },
            mating_config=self.mating_config,
        )

    @property
    def extinct(self) -> bool:
        return len(self.cells) == 0

    @property
    def agent_lineage(self) -> list[dict]:
        rows: list[dict] = []
        for entry in sorted(
            self._agent_lineage.values(), key=lambda e: e["agent_order"]
        ):
            copied = {
                **entry,
                "mutations": [_copy_mutation_record(m) for m in entry["mutations"]],
            }
            if "interpreter_mutations" in entry:
                copied["interpreter_mutations"] = [
                    dict(m) for m in entry["interpreter_mutations"]
                ]
            rows.append(copied)
        return rows

    @property
    def cumulative_balance(self) -> dict:
        return {
            "initial_energy": self._initial_energy,
            "initial_resource": self._initial_resource,
            "initial_byproduct": self._initial_byproduct,
            "current_resource": (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_resource
            ),
            "current_byproduct": (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_byproduct
            ),
            "current_cell_energy": float(sum(float(c.energy) for c in self.cells)),
            **self._cumulative_totals,
        }

    def _reserve_spawn(
        self,
        kind: Literal["bud", "reproduce"],
        parent: _LifecycleCell,
        value,
    ) -> None:
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(
                f"{kind} requires finite gate and two direction elements"
            )
        if vector[0] <= 0.5:
            return
        cost = (
            self.cost_config.bud_cost
            if kind == "bud"
            else self.cost_config.reproduce_cost
        )
        required_energy = (
            self.cost_config.bud_cost
            if kind == "bud"
            else float(self.cost_config.reproduce_min_energy)
        )
        max_intake = (
            0.0
            if self.resource_grid is None
            else self.resource_grid.config.max_intake_per_cell
        )
        degree = sum(
            parent.id in (b.first, b.second) for b in self.physics_solver.bonds
        )
        max_after_intake = min(self._energy_max, float(parent.energy) + max_intake)
        if self.bond_energy_transfer_rate > 0.0 and degree > 0:
            # Upper bound after convex bond transfer when every bonded neighbor is at energy_max.
            max_after_transfer = (
                (1.0 - self.bond_energy_transfer_rate * degree) * max_after_intake
                + (self.bond_energy_transfer_rate * degree) * self._energy_max
            )
        else:
            max_after_transfer = max_after_intake
        max_possible_energy = max_after_transfer - self.maintenance_cost_for_cell(
            parent
        )
        reason = None
        if kind == "bud" and self.tissue_bending and not self.preset_for(parent).can_bud:
            reason = "profile_bud_disabled"
        if reason is None and kind == "bud" and degree >= 4:
            reason = "degree_limit"
        if reason is None and max_possible_energy < required_energy:
            reason = "energy_limit"
        if reason is None and len(self.cells) >= self.max_cells:
            reason = "cell_limit"
        scale = float(np.max(np.abs(vector[1:])))
        if reason is None and scale == 0:
            reason = "zero_direction"
        if reason is not None:
            self._spawn_event(kind, "rejected", parent, reason=reason, spent_cost=0.0)
            return
        direction = vector[1:] / scale
        direction /= np.hypot(*direction)
        reservation = _SpawnReservation(
            kind,
            parent.id,
            (float(direction[0]), float(direction[1])),
            float(parent.energy),
            reserved_cost=cost,
            required_energy=required_energy,
        )
        self.pending_spawns.append(reservation)
        self._spawn_event(
            kind,
            "reserved",
            parent,
            offset=list(reservation.offset),
            reserved_cost=cost,
            energy_before=reservation.energy_before,
        )

    def _finish_spawn(self, reservation: _SpawnReservation) -> float:
        parent = next(c for c in self.cells if c.id == reservation.parent_id)
        parent_agent: LifecycleAgent = self.agents[parent.agent_id]
        if float(parent.energy) < reservation.required_energy:
            self._spawn_event(
                reservation.kind,
                "rejected",
                parent,
                at_end=True,
                reason="energy_limit",
                offset=list(reservation.offset),
                reserved_cost=reservation.reserved_cost,
                spent_cost=0.0,
            )
            return 0.0

        if len(self.cells) >= self.max_cells:
            self._spawn_event(
                reservation.kind,
                "rejected",
                parent,
                at_end=True,
                reason="cell_limit",
                offset=list(reservation.offset),
                reserved_cost=reservation.reserved_cost,
                spent_cost=0.0,
            )
            return 0.0

        # An earlier birth in this interval may have adhered to the parent after
        # its reservation passed the degree check.
        if (
            self.adhesion_config is not None
            and reservation.kind == "bud"
            and sum(
                parent.id in (b.first, b.second) for b in self.physics_solver.bonds
            )
            >= 4
        ):
            self._spawn_event(
                reservation.kind,
                "rejected",
                parent,
                at_end=True,
                reason="degree_limit",
                offset=list(reservation.offset),
                reserved_cost=reservation.reserved_cost,
                spent_cost=0.0,
            )
            return 0.0

        unit_offset = np.asarray(reservation.offset, dtype=float)
        if reservation.kind == "bud":
            spawn_offset = unit_offset
        else:
            spawn_offset = unit_offset * self.separation_config.distance
        position = parent.position + spawn_offset
        for other in self.cells:
            if other is parent:
                continue
            radii = parent.radius + other.radius
            overlap = (
                radii - float(np.linalg.norm(position - other.position))
            ) / radii
            if overlap > 0.05 + 1e-9:
                extra = (
                    {
                        "spawn_offset": spawn_offset.tolist(),
                        "separation_distance": self.separation_config.distance,
                    }
                    if reservation.kind == "reproduce"
                    else {}
                )
                self._spawn_event(
                    reservation.kind,
                    "rejected",
                    parent,
                    at_end=True,
                    reason="birth_overlap",
                    other_id=other.id,
                    overlap=overlap,
                    offset=list(reservation.offset),
                    reserved_cost=reservation.reserved_cost,
                    spent_cost=0.0,
                    **extra,
                )
                return 0.0

        energy_before = float(parent.energy)
        energy = (energy_before - reservation.reserved_cost) / 2.0

        if reservation.kind == "bud":
            development_position = np.asarray(parent.development_position) + unit_offset
            if self.tissue_bending:
                child_profile: int | None = (
                    0
                    if self.homogeneous_tissue
                    else int(np.argmax(parent.output_slots["child_profile_logits"]))
                )
            else:
                child_profile = None
            child = self._new_cell(
                parent_agent,
                self._next_birth_order,
                position,
                development_position,
                energy,
                parent.velocity,
                is_seed=False,
                profile=child_profile,
            )
            added_adhesion: tuple[PhysicalBond, ...] = ()
            hinge_bonds = self.physics_solver.bonds
            if self.adhesion_config is not None:
                added_adhesion = adhesion_bonds_for_new_birth(
                    self.physics_solver.bonds,
                    self.cells,
                    parent.id,
                    child,
                    self.adhesion_config,
                )
                hinge_bonds = lineage_bonds_for_hinges(
                    self.physics_solver.bonds,
                    self._adhesion_bonds,
                    added_adhesion,
                    child.id,
                )
            if self.tissue_bending and not self.axial_only:
                cell_map = {c.id: c for c in self.cells}
                cell_map[child.id] = child
                added_hinges = hinges_for_new_birth(
                    hinge_bonds, cell_map, parent.id, child
                )
                next_hinges = (*self.physics_solver.hinges, *added_hinges)
            else:
                next_hinges = ()
            solver = InertialPhysicsSolver(
                (
                    *self.physics_solver.bonds,
                    PhysicalBond(parent.id, child.id),
                    *added_adhesion,
                ),
                config=self.physics_solver.config,
                hinges=next_hinges,
            )
            candidates = [*self.cells, child]
            self._candidate_ids = tuple(sorted(c.id for c in candidates))
            solver.inspect(candidates)
            self._candidate_ids = None
            parent.energy = energy
            parent_agent.cells.append(child)
            self.add_cell(child)
            self.physics_solver = solver
            self._next_birth_order += 1
            adhesion_details: dict[str, object] = {}
            if self.adhesion_config is not None:
                if added_adhesion:
                    self._adhesion_bonds |= frozenset(added_adhesion)
                adhesion_details["adhesion_bond_targets"] = sorted(
                    b.first if b.second == child.id else b.second
                    for b in added_adhesion
                )
            self._spawn_event(
                "bud",
                "born",
                parent,
                at_end=True,
                child_cell_id=child.id,
                child_profile=child.profile,
                offset=list(reservation.offset),
                position=child.position.tolist(),
                velocity=child.velocity.tolist(),
                development_position=list(child.development_position),
                energy_before=energy_before,
                spent_cost=reservation.reserved_cost,
                parent_energy=energy,
                child_energy=energy,
                **adhesion_details,
            )
            return float(reservation.reserved_cost)

        sep_distance = self.separation_config.distance
        sep_speed = self.separation_config.speed
        parent_vel_before = parent.velocity.copy()
        half_kick = 0.5 * sep_speed * unit_offset
        child_velocity = parent_vel_before + half_kick
        parent_vel_after = parent_vel_before - half_kick

        mutation_records: tuple[dict, ...] = ()
        structural_record: dict[str, object] | None = None
        birth_profile_mutated = False
        metabolism_mutated = False
        child_interp: InterpreterGenome | None = None
        interp_changes: list[dict[str, object]] = []
        extra_mating_event_fields: dict[str, object] = {}
        lineage_mating_kwargs: dict[str, object] = {}

        if self.mating_config is None:
            working_genome = parent_agent.genome
            mutated_genome: CPPNGenome | None = None
            if self.mutation_config is not None:
                working_genome, raw_records = working_genome.mutate(
                    self.mutation_config,
                    self._offspring_mutation_rng(self._next_agent_order),
                )
                mutated_genome = working_genome
                mutation_records = tuple(
                    _serialize_mutation_record(r) for r in raw_records
                )
            if self.structural_mutation_config is not None:
                working_genome, structural_record = working_genome.mutate_structure(
                    self.structural_mutation_config,
                    self._structural_mutation_rng(self._next_agent_order),
                )
                if structural_record["applied"]:
                    mutated_genome = working_genome
            if self.birth_profile_mutation_prob > 0.0:
                bp_rng = self._birth_profile_mutation_rng(self._next_agent_order)
                if float(bp_rng.random()) < self.birth_profile_mutation_prob:
                    birth_profile_mutated = True
            if self.metabolism_mutation_prob > 0.0:
                meta_rng = self._metabolism_mutation_rng(self._next_agent_order)
                if float(meta_rng.random()) < self.metabolism_mutation_prob:
                    metabolism_mutated = True
            if parent_agent.interpreter_genome is not None:
                if self.interpreter_slot_mutation_prob > 0.0:
                    child_interp, interp_changes = (
                        parent_agent.interpreter_genome.mutate(
                            self.interpreter_slot_mutation_prob,
                            self._interpreter_mutation_rng(self._next_agent_order),
                        )
                    )
                else:
                    child_interp = parent_agent.interpreter_genome
            child_agent = parent_agent.inherit_offspring(
                self._next_agent_order,
                genome=mutated_genome,
                flip_birth_profile=birth_profile_mutated,
                flip_metabolism_type=metabolism_mutated,
                interpreter_genome=child_interp,
            )
        else:
            assert parent_agent.neat_genome is not None
            assert self.innovation_tracker is not None
            partner_id, raw_mating_dist, raw_compat_dist, incompat_skips = (
                self._select_mating_partner(parent)
            )
            do_mate = False
            mate_rng: np.random.Generator | None = None
            if partner_id is not None:
                mate_rng = self._mating_rng(self._next_agent_order)
                do_mate = float(mate_rng.random()) < self.mating_config.crossover_prob

            if do_mate:
                assert partner_id is not None and mate_rng is not None
                partner_agent: LifecycleAgent = self.agents[partner_id]
                assert partner_agent.neat_genome is not None
                parent_a = parent_agent.neat_genome
                parent_b = partner_agent.neat_genome
                smc = self.structural_mutation_config
                working_neat, crossover_rec = crossover(
                    parent_a,
                    parent_b,
                    mate_rng,
                    preference="equal",
                    max_hidden=None if smc is None else smc.max_hidden,
                    max_enabled_connections=(
                        None if smc is None else smc.max_connections
                    ),
                )
                heterozygous_mating = parent_a != parent_b
                # Count enabled connection innovations inherited from partner (parent_b)
                # that were not enabled in maternal parent_a.
                parent_a_enabled = {
                    c.innovation for c in parent_a.connections if c.enabled
                }
                parent_b_enabled = {
                    c.innovation for c in parent_b.connections if c.enabled
                }
                child_enabled = {
                    c.innovation for c in working_neat.connections if c.enabled
                }
                nonshared_edges_inherited = len(
                    (child_enabled & parent_b_enabled) - parent_a_enabled
                )
                if (
                    parent_agent.interpreter_genome is not None
                    and partner_agent.interpreter_genome is not None
                ):
                    working_interp, interp_crossover_rec = crossover_interpreter(
                        parent_agent.interpreter_genome,
                        partner_agent.interpreter_genome,
                        mate_rng,
                    )
                else:
                    working_interp = parent_agent.interpreter_genome
                    interp_crossover_rec = None
                second_parent_agent_id: str | None = partner_agent.id
                mating_distance: float | None = raw_mating_dist
                partner_compat_distance: float | None = raw_compat_dist
                child_generation = (
                    max(parent_agent.generation, partner_agent.generation) + 1
                )
            else:
                working_neat = parent_agent.neat_genome
                working_interp = parent_agent.interpreter_genome
                crossover_rec = None
                interp_crossover_rec = None
                heterozygous_mating = False
                nonshared_edges_inherited = 0
                second_parent_agent_id = None
                mating_distance = None
                partner_compat_distance = None
                child_generation = parent_agent.generation + 1

            pre_mutation_hidden = len(working_neat.nodes) - working_neat.output_size
            pre_mutation_enabled_connections = sum(
                1 for c in working_neat.connections if c.enabled
            )

            if self.mutation_config is not None:
                working_neat, raw_records = working_neat.mutate(
                    self.mutation_config,
                    self._offspring_mutation_rng(self._next_agent_order),
                )
                mutation_records = tuple(
                    _serialize_mutation_record(r) for r in raw_records
                )
            if self.structural_mutation_config is not None:
                working_neat, structural_record = working_neat.mutate_structure(
                    self.structural_mutation_config,
                    self._structural_mutation_rng(self._next_agent_order),
                    self.innovation_tracker,
                )
            if working_interp is not None:
                if self.interpreter_slot_mutation_prob > 0.0:
                    child_interp, interp_changes = working_interp.mutate(
                        self.interpreter_slot_mutation_prob,
                        self._interpreter_mutation_rng(self._next_agent_order),
                    )
                else:
                    child_interp = working_interp

            child_agent = parent_agent.inherit_offspring(
                self._next_agent_order,
                neat_genome=working_neat,
                generation=child_generation,
                interpreter_genome=child_interp,
            )
            lineage_mating_kwargs = {
                "second_parent_agent_id": second_parent_agent_id,
                "mated": do_mate,
                "heterozygous_mating": heterozygous_mating,
                "mating_distance": mating_distance,
                "partner_compatibility_distance": partner_compat_distance,
                "nonshared_edges_inherited": nonshared_edges_inherited,
            }
            extra_mating_event_fields = {
                "second_parent_agent_id": second_parent_agent_id,
                "mated": bool(do_mate),
                "heterozygous_mating": bool(heterozygous_mating),
                "mating_distance": (
                    None if mating_distance is None else float(mating_distance)
                ),
                "partner_compatibility_distance": (
                    None
                    if partner_compat_distance is None
                    else float(partner_compat_distance)
                ),
                "incompatible_mating_skips": int(incompat_skips),
                "nonshared_edges_inherited": int(nonshared_edges_inherited),
                "pre_mutation_hidden": int(pre_mutation_hidden),
                "pre_mutation_enabled_connections": int(
                    pre_mutation_enabled_connections
                ),
                "crossover": _copy_crossover_record(crossover_rec),
                "interpreter_crossover": _copy_interpreter_crossover_record(
                    interp_crossover_rec
                ),
            }

        child_genome_hash = _genome_hash(child_agent.genome)
        child = self._new_cell(
            child_agent,
            self._next_birth_order,
            position,
            (0.0, 0.0),
            energy,
            child_velocity,
            is_seed=True,
        )
        candidates = [*self.cells, child]
        self._candidate_ids = tuple(sorted(c.id for c in candidates))
        parent.velocity = parent_vel_after
        try:
            self.physics_solver.inspect(candidates)
        except BaseException:
            parent.velocity = parent_vel_before
            raise
        self._candidate_ids = None
        parent.energy = energy
        child_agent.cells.append(child)
        self.agents[child_agent.id] = child_agent
        self._register_agent_lineage(
            child_agent,
            birth_control_interval=self.time,
            mutations=mutation_records,
            interpreter_mutations=interp_changes,
            **lineage_mating_kwargs,
        )
        self.add_cell(child)
        self._next_birth_order += 1
        self._next_agent_order += 1
        extra_interp_fields: dict[str, object] = {}
        if child_agent.interpreter_genome is not None:
            extra_interp_fields = {
                "interpreter_hash": child_agent.interpreter_genome.canonical_hash(),
                "interpreter_differing_loci": (
                    child_agent.interpreter_genome.differing_loci_from_default()
                ),
                "interpreter_mutation_count": len(interp_changes),
                "interpreter_mutations": [dict(m) for m in interp_changes],
            }
        self._spawn_event(
            "reproduce",
            "born",
            parent,
            at_end=True,
            child_agent_id=child_agent.id,
            generation=child_agent.generation,
            child_cell_id=child.id,
            child_profile=child.profile,
            child_birth_profile=child_agent.birth_profile,
            birth_profile_mutated=birth_profile_mutated,
            child_metabolism_type=child_agent.metabolism_type,
            metabolism_mutated=metabolism_mutated,
            structural_mutation=_copy_structural_record(structural_record),
            genome_hash=child_genome_hash,
            mutation_count=len(mutation_records),
            mutations=[_copy_mutation_record(m) for m in mutation_records],
            offset=list(reservation.offset),
            spawn_offset=spawn_offset.tolist(),
            separation_distance=sep_distance,
            separation_speed=sep_speed,
            parent_velocity=parent.velocity.tolist(),
            position=child.position.tolist(),
            velocity=child.velocity.tolist(),
            development_position=list(child.development_position),
            energy_before=energy_before,
            spent_cost=reservation.reserved_cost,
            parent_energy=energy,
            child_energy=energy,
            **extra_interp_fields,
            **extra_mating_event_fields,
        )
        return float(reservation.reserved_cost)

    def _apply_bond_energy_transfer(self) -> float:
        """Conservatively diffuse energy across same-agent physical bonds.

        Simultaneous order-invariant update: with degree <= 4 and rate <= 0.25,
        every updated cell energy is a convex combination of itself and bonded
        neighbors, preserving [0, energy_max] and exact total energy conservation.
        """
        rate = self.bond_energy_transfer_rate
        if rate <= 0.0 or not self.physics_solver.bonds:
            return 0.0
        cells_by_id = {c.id: c for c in self.cells}
        energies_before = {cid: float(c.energy) for cid, c in cells_by_id.items()}
        deltas = {cid: 0.0 for cid in cells_by_id}
        total_transferred = 0.0
        for bond in sorted(
            self.physics_solver.bonds, key=lambda b: (b.first, b.second)
        ):
            u = bond.first
            v = bond.second
            flux = rate * (energies_before[u] - energies_before[v])
            deltas[u] -= flux
            deltas[v] += flux
            total_transferred += abs(flux)
        for cid in sorted(cells_by_id):
            delta = deltas[cid]
            if delta != 0.0:
                updated = energies_before[cid] + delta
                if updated < 0.0 and updated >= -1e-12:
                    updated = 0.0
                elif updated > self._energy_max and updated <= self._energy_max + 1e-12:
                    updated = self._energy_max
                cells_by_id[cid].energy = updated
        return float(total_transferred)

    def _apply_metabolism(self) -> tuple[dict[str, float], list[tuple[_LifecycleCell, float]]]:
        totals = {
            "maintenance_due": 0.0,
            "maintenance_paid": 0.0,
            "maintenance_shortfall": 0.0,
            "action_due": 0.0,
            "action_paid": 0.0,
            "action_shortfall": 0.0,
            "type0_metabolic_paid": 0.0,
        }
        if self.tissue_bending:
            totals["bend_cost_paid"] = 0.0
        paid_by_cell: list[tuple[_LifecycleCell, float]] = []
        action_rate = self.cost_config.contraction_cost_rate
        bend_rate = self.cost_config.bend_cost_rate
        for cell in self.cells:
            maint_due = self.maintenance_cost_for_cell(cell)
            energy = float(cell.energy)
            maint_paid = min(energy, maint_due)
            maint_shortfall = maint_due - maint_paid
            energy = max(0.0, energy - maint_paid)

            applied = abs(float(self._applied_commands.get(cell.id, 0.0)))
            contraction_due = action_rate * applied
            if self.tissue_bending:
                applied_bend = abs(float(self._applied_bend_commands.get(cell.id, 0.0)))
                bend_due = bend_rate * applied_bend
                action_due = contraction_due + bend_due
            else:
                bend_due = 0.0
                action_due = contraction_due
            action_paid = min(energy, action_due)
            action_shortfall = action_due - action_paid
            energy = max(0.0, energy - action_paid)

            cell.energy = energy
            actual_paid = maint_paid + action_paid
            paid_by_cell.append((cell, actual_paid))
            totals["maintenance_due"] += maint_due
            totals["maintenance_paid"] += maint_paid
            totals["maintenance_shortfall"] += maint_shortfall
            totals["action_due"] += action_due
            totals["action_paid"] += action_paid
            totals["action_shortfall"] += action_shortfall
            if self.tissue_bending:
                bend_paid = (
                    bend_due * (action_paid / action_due)
                    if action_due > 0.0
                    else 0.0
                )
                totals["bend_cost_paid"] += bend_paid
            if cell.metabolism_type == 0:
                totals["type0_metabolic_paid"] += actual_paid
        return totals, paid_by_cell

    def _excrete_byproduct(
        self, paid_by_cell: Sequence[tuple[_LifecycleCell, float]]
    ) -> float:
        if (
            self.resource_grid is None
            or self.resource_grid.byproduct_amounts is None
            or self.resource_grid.config.byproduct is None
        ):
            return 0.0
        frac = self.resource_grid.config.byproduct.excretion_fraction
        if frac <= 0.0:
            return 0.0
        deposits = [
            (cell.id, cell.position, frac * paid)
            for cell, paid in paid_by_cell
            if cell.metabolism_type == 0 and paid > 0.0
        ]
        if not deposits:
            return 0.0
        excreted, _ = self.resource_grid.deposit_byproduct_batch(deposits)
        return float(excreted)

    def _apply_deaths(self) -> tuple[float, float]:
        if self.death_config is None or not self.cells:
            return 0.0, 0.0
        dying: list[tuple[_LifecycleCell, list[str]]] = []
        for cell in sorted(self.cells, key=lambda c: c.birth_order):
            reasons: list[str] = []
            if self.death_config.kill_at_zero_energy and float(cell.energy) <= 0.0:
                reasons.append("energy_depleted")
            if (
                self.death_config.max_age is not None
                and cell.age >= self.death_config.max_age
            ):
                reasons.append("max_age")
            if reasons:
                dying.append((cell, reasons))
        if not dying:
            return 0.0, 0.0

        dying_by_id = {cell.id: cell for cell, _ in dying}
        dying_ids = set(dying_by_id)

        remaining_spawns: list[_SpawnReservation] = []
        for reservation in self.pending_spawns:
            if reservation.parent_id in dying_ids:
                parent = dying_by_id[reservation.parent_id]
                self._spawn_event(
                    reservation.kind,
                    "rejected",
                    parent,
                    at_end=True,
                    reason="parent_dead",
                    offset=list(reservation.offset),
                    reserved_cost=reservation.reserved_cost,
                    spent_cost=0.0,
                )
            else:
                remaining_spawns.append(reservation)
        self.pending_spawns = remaining_spawns

        dying_losses = [(cell, reasons, float(cell.energy)) for cell, reasons in dying]
        corpse_fraction = self.death_config.corpse_return_fraction
        corpse_returned = 0.0
        per_cell_returned: dict[str, float] = {}
        if corpse_fraction > 0.0 and self.resource_grid is not None:
            corpse_returned, per_cell_returned = self.resource_grid.deposit_batch(
                [
                    (cell.id, cell.position, corpse_fraction * lost)
                    for cell, _, lost in dying_losses
                ]
            )
        if (
            self.resource_grid is not None
            and self.resource_grid.fertility is not None
        ):
            self.resource_grid.enrich_soil_batch(
                [(cell.id, cell.position) for cell, _, _ in dying_losses]
            )

        death_energy_lost = 0.0
        last_dead_cell_by_agent: dict[str, str] = {}
        for cell, reasons, lost in dying_losses:
            death_energy_lost += lost
            cell.energy = 0.0
            cell.conn_out.clear()
            self._applied_commands.pop(cell.id, None)
            self._applied_bend_commands.pop(cell.id, None)
            last_dead_cell_by_agent[cell.agent_id] = cell.id
            self.events.append(
                {
                    "event": "cell_death",
                    "agent_id": cell.agent_id,
                    "cell_id": cell.id,
                    "is_seed": cell.is_seed,
                    "age": cell.age,
                    "energy_lost": lost,
                    "corpse_energy_returned": float(
                        per_cell_returned.get(cell.id, 0.0)
                    ),
                    "reason": reasons[0],
                    "reasons": list(reasons),
                    "control_interval": self.time,
                    "time": (self.time + 1) * 0.1,
                }
            )

        self.cells = [c for c in self.cells if c.id not in dying_ids]
        for cell in self.cells:
            for dead_id in dying_ids:
                cell.conn_out.pop(dead_id, None)
        for agent in self.agents.values():
            agent.cells = [c for c in agent.cells if c.id not in dying_ids]

        surviving_bonds = tuple(
            b
            for b in self.physics_solver.bonds
            if b.first not in dying_ids and b.second not in dying_ids
        )
        surviving_hinges = tuple(
            h
            for h in self.physics_solver.hinges
            if h.first not in dying_ids
            and h.pivot not in dying_ids
            and h.second not in dying_ids
        )
        if len(surviving_bonds) != len(self.physics_solver.bonds) or len(
            surviving_hinges
        ) != len(self.physics_solver.hinges):
            self.physics_solver = InertialPhysicsSolver(
                surviving_bonds,
                config=self.physics_solver.config,
                hinges=surviving_hinges,
            )
            if self._adhesion_bonds:
                self._adhesion_bonds = self._adhesion_bonds.intersection(
                    surviving_bonds
                )

        empty_agents = sorted(
            (a for a in self.agents.values() if not a.cells),
            key=lambda a: a.agent_order,
        )
        for agent in empty_agents:
            del self.agents[agent.id]
            last_cell_id = last_dead_cell_by_agent.get(agent.id)
            lineage_entry = self._agent_lineage[agent.id]
            lineage_entry["alive"] = False
            lineage_entry["death_control_interval"] = self.time
            lineage_entry["last_cell_id"] = last_cell_id
            self.events.append(
                {
                    "event": "agent_death",
                    "agent_id": agent.id,
                    "parent_agent_id": agent.parent_agent_id,
                    "generation": agent.generation,
                    "control_interval": self.time,
                    "death_control_interval": self.time,
                    "time": (self.time + 1) * 0.1,
                    "last_cell_id": last_cell_id,
                }
            )

        self._cumulative_totals["death_energy_lost"] += death_energy_lost
        self._cumulative_totals["corpse_energy_returned"] += corpse_returned
        return death_energy_lost, corpse_returned

    def _validate_state(self) -> None:
        if self.pending_spawns:
            raise ValueError("pending spawns remained from an earlier interval")
        if self.message_router is not None:
            raise ValueError("message_router is disabled in shared-lifecycle world")
        member_ids = []
        agent_orders = []
        for agent_id, agent in self.agents.items():
            if agent.id != agent_id:
                raise ValueError("Agent registry key and Agent id differ")
            if self.mating_config is not None and agent.neat_genome is None:
                raise ValueError(
                    f"active agent missing neat_genome in mating mode: {agent_id}"
                )
            if not agent.cells:
                raise ValueError(
                    f"active agent has empty cell membership: {agent_id}"
                )
            agent_orders.append(agent.agent_order)
            for cell in agent.cells:
                if cell.agent_id != agent_id:
                    raise ValueError("Agent and World cell membership differ")
                member_ids.append(id(cell))
        if len(set(agent_orders)) != len(agent_orders):
            raise ValueError("duplicate agent order")
        alive_in_lineage = {
            aid for aid, entry in self._agent_lineage.items() if entry["alive"]
        }
        if alive_in_lineage != set(self.agents):
            raise ValueError("Agent lineage and active agent registry differ")
        if len(member_ids) != len(set(member_ids)) or len(member_ids) != len(
            self.cells
        ) or set(member_ids) != {id(c) for c in self.cells}:
            raise ValueError("Agent and World cell membership differ")
        orders = [c.birth_order for c in self.cells]
        if len(set(orders)) != len(orders):
            raise ValueError("duplicate birth order")
        cell_agents = {}
        for cell in self.cells:
            agent = self.agents.get(cell.agent_id)
            if agent is None:
                raise ValueError(f"cell references unknown agent: {cell.agent_id}")
            if self.tissue_bending:
                allowed_profiles = (
                    (0,) if (cell.is_seed or self.homogeneous_tissue) else (0, 1, 2)
                )
                profile_ok = cell.profile in allowed_profiles
            else:
                expected_profile = 0 if cell.is_seed else agent.birth_profile
                profile_ok = cell.profile == expected_profile
            if (
                cell.genome is not agent.genome
                or cell.interpreter is not agent.interpreter
                or not profile_ok
                or cell.state.shape != (4,)
                or not np.isfinite(cell.state).all()
                or not np.isfinite(cell.energy)
                or not 0 <= cell.energy <= self._energy_max
                or cell.mass != 1
                or cell.radius != 0.5
            ):
                raise ValueError(f"invalid shared-lifecycle cell: {cell.id}")
            cell_agents[cell.id] = cell.agent_id
        for cell in self.cells:
            for dst_id in cell.conn_out:
                if dst_id not in cell_agents:
                    raise ValueError(
                        f"dangling conn_out reference from {cell.id}: {dst_id}"
                    )
                if cell_agents[dst_id] != cell.agent_id:
                    raise ValueError(
                        f"conn_out crosses agent boundary from {cell.id} to {dst_id}"
                    )
        bond_degrees = {cid: 0 for cid in cell_agents}
        for bond in self.physics_solver.bonds:
            if (
                bond.first not in cell_agents
                or bond.second not in cell_agents
                or cell_agents[bond.first] != cell_agents[bond.second]
            ):
                raise ValueError(
                    f"bond crosses or escapes agent boundary: {bond.first}-{bond.second}"
                )
            bond_degrees[bond.first] += 1
            bond_degrees[bond.second] += 1
        for cid, deg in bond_degrees.items():
            if deg > 4:
                raise ValueError(f"cell bond degree exceeds 4: {cid} (degree={deg})")
        if self._adhesion_bonds and not self._adhesion_bonds.issubset(
            self.physics_solver.bonds
        ):
            raise ValueError("adhesion bond is missing from active physical bonds")
        if not self.tissue_bending or self.axial_only:
            if self.physics_solver.hinges:
                raise ValueError(
                    "hinges must be empty when tissue_bending is False or axial_only is True"
                )
        elif self.physics_solver.hinges:
            bond_set = {
                frozenset((b.first, b.second)) for b in self.physics_solver.bonds
            }
            for hinge in self.physics_solver.hinges:
                if (
                    hinge.first not in cell_agents
                    or hinge.pivot not in cell_agents
                    or hinge.second not in cell_agents
                ):
                    raise ValueError(
                        f"hinge references non-living cell: {hinge.first}-{hinge.pivot}-{hinge.second}"
                    )
                pivot_agent = cell_agents[hinge.pivot]
                if (
                    cell_agents[hinge.first] != pivot_agent
                    or cell_agents[hinge.second] != pivot_agent
                ):
                    raise ValueError(
                        f"hinge crosses agent boundary: {hinge.first}-{hinge.pivot}-{hinge.second}"
                    )
                if (
                    frozenset((hinge.first, hinge.pivot)) not in bond_set
                    or frozenset((hinge.pivot, hinge.second)) not in bond_set
                ):
                    raise ValueError(
                        f"hinge edges missing from active bonds: {hinge.first}-{hinge.pivot}-{hinge.second}"
                    )
        if self.resource_grid is not None:
            self.resource_grid.validate()
        self.physics_solver.inspect(self.cells)

    def _control_commands(self) -> dict[str, float]:
        return {
            c.id: 0.0 if self.drive_off else float(c.output_slots["contraction"])
            for c in self.cells
        }

    def _prepare_physics_interval(self) -> None:
        if self._commands_ready:
            return
        if not self.tissue_bending:
            self._applied_commands = self._control_commands()
            self._commands_ready = True
            self._interval_diagnostics = dict.fromkeys(
                self._interval_diagnostics, 0.0
            )
            return
        hinges = self.physics_solver.hinges
        hinged_cell_ids = {
            cid for h in hinges for cid in (h.first, h.pivot, h.second)
        }
        applied_c: dict[str, float] = {}
        applied_b: dict[str, float] = {}
        stiff_map: dict[str, float] = {}
        strain_map: dict[str, float] = {}
        bend_k_map: dict[str, float] | None = {} if hinges else None
        bend_ang_map: dict[str, float] | None = {} if hinges else None
        cell_agent_map: dict[str, str] = {}
        for cell in self.cells:
            preset = self.preset_for(cell)
            stiff_map[cell.id] = preset.stiffness
            strain_map[cell.id] = preset.max_strain
            if bend_k_map is not None and bend_ang_map is not None:
                bend_k_map[cell.id] = preset.bend_stiffness
                bend_ang_map[cell.id] = preset.max_bend_angle
            applied_c[cell.id] = (
                0.0
                if (self.drive_off or not preset.can_contract)
                else float(cell.output_slots["contraction"])
            )
            applied_b[cell.id] = (
                0.0
                if (
                    self.drive_off
                    or self.axial_only
                    or not preset.can_contract
                    or cell.id not in hinged_cell_ids
                )
                else float(cell.output_slots["bend"])
            )
            cell_agent_map[cell.id] = cell.agent_id
        self._applied_commands = applied_c
        self._applied_bend_commands = applied_b
        self._cached_stiff_map = stiff_map
        self._cached_strain_map = strain_map
        self._cached_bend_k_map = bend_k_map
        self._cached_bend_ang_map = bend_ang_map
        self._last_physics_hinge_count = len(hinges)
        self._last_physics_hinge_agents = len(
            {cell_agent_map[h.pivot] for h in hinges}
        )
        self._last_physics_mean_abs_bend = (
            float(
                np.mean([abs(applied_b[cid]) for cid in sorted(hinged_cell_ids)])
            )
            if hinged_cell_ids
            else 0.0
        )
        self._commands_ready = True
        self._interval_diagnostics = dict.fromkeys(
            self._interval_diagnostics, 0.0
        )

    def _physics_step_kwargs(self) -> dict[str, object]:
        if not self.tissue_bending:
            if self._external_forces:
                return {"external_forces": self._external_forces}
            return {}
        return {
            "cell_stiffness": self._cached_stiff_map,
            "cell_max_strain": self._cached_strain_map,
            "cell_bend_stiffness": self._cached_bend_k_map,
            "cell_max_bend_angle": self._cached_bend_ang_map,
            "bend_commands": self._applied_bend_commands,
            "external_forces": self._external_forces
            if self._external_forces
            else None,
        }

    def _record_physics_substep(self, diagnostic) -> None:
        for name in self._interval_diagnostics:
            self._interval_diagnostics[name] = max(
                self._interval_diagnostics[name], getattr(diagnostic, name)
            )
        self.physics_steps += 1

    def _sync_physics_backend_counters(
        self,
        solver: InertialPhysicsSolver,
        before_numba: int,
        before_python: int,
    ) -> None:
        self._numba_physics_substeps += (
            int(getattr(solver, "_numba_substeps_executed", 0)) - before_numba
        )
        self._python_physics_substeps += (
            int(getattr(solver, "_python_substeps_executed", 0)) - before_python
        )

    def _step_physics(self):
        self._phase = "physics"
        self._check_deadline()
        self._prepare_physics_interval()
        solver = self.physics_solver
        b_nb = int(getattr(solver, "_numba_substeps_executed", 0))
        b_py = int(getattr(solver, "_python_substeps_executed", 0))
        try:
            diagnostic = solver.step(
                self.cells,
                self._applied_commands,
                **self._physics_step_kwargs(),
            )
        finally:
            self._sync_physics_backend_counters(solver, b_nb, b_py)
        self._record_physics_substep(diagnostic)

    def _can_batch_physics(self) -> bool:
        return (
            type(self)._step_physics is _ORIGINAL_SHARED_LIFECYCLE_STEP_PHYSICS
            and "_step_physics" not in self.__dict__
            and callable(getattr(self.physics_solver, "can_batch", None))
            and self.physics_solver.can_batch()
        )

    def _step_physics_interval(self) -> None:
        if not self._can_batch_physics():
            for _ in range(self.physics_substeps):
                self._step_physics()
            return
        self._fast_physics_intervals += 1
        self._phase = "physics"
        self._check_deadline()
        self._prepare_physics_interval()
        solver = self.physics_solver
        b_nb = int(getattr(solver, "_numba_substeps_executed", 0))
        b_py = int(getattr(solver, "_python_substeps_executed", 0))
        try:
            solver.step_many(
                self.cells,
                self._applied_commands,
                substeps=self.physics_substeps,
                on_substep_check=self._check_deadline,
                on_substep_done=self._record_physics_substep,
                **self._physics_step_kwargs(),
            )
        finally:
            self._sync_physics_backend_counters(solver, b_nb, b_py)

    def _check_deadline(self):
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError("shared-lifecycle rollout deadline exceeded")

    def step(
        self,
        *,
        deadline: float | None = None,
        external_forces: Mapping[str, Sequence[float]] | None = None,
    ):
        if deadline is not None and (
            not isinstance(deadline, Real)
            or isinstance(deadline, bool)
            or not np.isfinite(deadline)
        ):
            raise ValueError("deadline must be a finite monotonic-clock time")
        if self.failed:
            raise RuntimeError("cannot continue a failed shared-lifecycle rollout")
        if self.time >= self.max_control_intervals:
            raise RuntimeError(
                f"the {self.max_control_intervals}-control-interval observation limit was reached"
            )
        self._external_forces = validate_external_forces(
            external_forces, (cell.id for cell in self.cells)
        )
        start = self.time
        self._deadline = deadline
        self._phase = "control"
        self._commands_ready = False
        try:
            self._check_deadline()
            self._validate_state()
            resource_before = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_resource
            )
            byproduct_before = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_byproduct
            )
            cell_energy_before = float(sum(float(c.energy) for c in self.cells))
            self.cells.sort(key=lambda c: c.birth_order)
            super().step()
            # A control interval is complete only after intake, metabolism, spawns,
            # and resource regeneration finish.
            self.time = start
            self._phase = "intake"
            self._check_deadline()
            intake = 0.0
            intake_a = 0.0
            intake_b = 0.0
            shared_scarce_tiles = 0
            if self.resource_grid is not None:
                recipients = {} if self._paired_founders else None
                intake, _ = self.resource_grid.harvest(
                    self.cells, scarce_recipients=recipients
                )
                intake_a = self.resource_grid.last_intake_a
                intake_b = self.resource_grid.last_intake_b
                self._cumulative_totals["intake"] += intake
                self._cumulative_totals["intake_a"] += intake_a
                self._cumulative_totals["intake_b"] += intake_b
                if recipients:
                    roots = {
                        c.id: self._agent_lineage[c.agent_id]["founder_agent_id"]
                        for c in self.cells
                    }
                    shared_scarce_tiles = sum(
                        len({roots[cid] for cid in ids}) == 2
                        for ids in recipients.values()
                    )
            self._phase = "bond_transfer"
            self._check_deadline()
            bond_energy_transferred = self._apply_bond_energy_transfer()
            self._cumulative_totals[
                "bond_energy_transferred"
            ] += bond_energy_transferred
            self._phase = "metabolism"
            self._check_deadline()
            metabolism, paid_by_cell = self._apply_metabolism()
            for key, amount in metabolism.items():
                self._cumulative_totals[key] += amount
            self._phase = "excretion"
            self._check_deadline()
            byproduct_excreted = self._excrete_byproduct(paid_by_cell)
            self._cumulative_totals["byproduct_excreted"] += byproduct_excreted
            self._phase = "death"
            self._check_deadline()
            death_energy_lost, corpse_energy_returned = self._apply_deaths()
            self._phase = "spawn"
            bud_cost_paid = 0.0
            reproduce_cost_paid = 0.0
            while self.pending_spawns:
                self._check_deadline()
                reservation = self.pending_spawns[0]
                paid = self._finish_spawn(reservation)
                if reservation.kind == "bud":
                    bud_cost_paid += paid
                    self._cumulative_totals["bud_cost_paid"] += paid
                else:
                    reproduce_cost_paid += paid
                    self._cumulative_totals["reproduce_cost_paid"] += paid
                self.pending_spawns.pop(0)
            self._phase = "regeneration"
            self._check_deadline()
            regenerated = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.regenerate(control_interval=start)
            )
            self._cumulative_totals["regenerated"] += regenerated
            self._phase = "diffusion"
            self._check_deadline()
            resource_diffused = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.diffuse()
            )
            self._cumulative_totals["resource_diffused"] += resource_diffused
            byproduct_diffused = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.diffuse_byproduct()
            )
            self._cumulative_totals["byproduct_diffused"] += byproduct_diffused
            byproduct_decayed = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.decay_byproduct()
            )
            self._cumulative_totals["byproduct_decayed"] += byproduct_decayed
            self._check_deadline()
            resource_after = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_resource
            )
            byproduct_after = (
                0.0
                if self.resource_grid is None
                else self.resource_grid.total_byproduct
            )
            cell_energy_after = float(sum(float(c.energy) for c in self.cells))
            interval_balance = {
                "control_interval": start,
                "resource_before": resource_before,
                "resource_after": resource_after,
                "byproduct_before": byproduct_before,
                "byproduct_after": byproduct_after,
                "regenerated": regenerated,
                "resource_diffused": resource_diffused,
                "byproduct_excreted": byproduct_excreted,
                "byproduct_diffused": byproduct_diffused,
                "byproduct_decayed": byproduct_decayed,
                "intake": intake,
                "intake_a": intake_a,
                "intake_b": intake_b,
                "bond_energy_transferred": bond_energy_transferred,
                "cell_energy_before": cell_energy_before,
                "cell_energy_after": cell_energy_after,
                **metabolism,
                "bud_cost_paid": bud_cost_paid,
                "reproduce_cost_paid": reproduce_cost_paid,
                "death_energy_lost": death_energy_lost,
                "corpse_energy_returned": corpse_energy_returned,
            }
            if self._paired_founders:
                interval_balance["shared_scarce_tiles"] = shared_scarce_tiles
            self.balance_history.append(interval_balance)
            self.time = start + 1
            self.last_completed_snapshot = self.snapshot()
        except (ValueError, FloatingPointError, TypeError, TimeoutError) as exc:
            self.time = start
            self.failed = True
            failure_time = self.physics_steps * self.physics_solver.config.dt
            if isinstance(exc, PhysicsFailure) and exc.stage == "after":
                failure_time += self.physics_solver.config.dt
            for reservation in self.pending_spawns:
                parent = next(c for c in self.cells if c.id == reservation.parent_id)
                self._spawn_event(
                    reservation.kind,
                    "unexecuted",
                    parent,
                    reason="rollout_failure",
                    offset=list(reservation.offset),
                    reserved_cost=reservation.reserved_cost,
                    spent_cost=0.0,
                    time=failure_time,
                )
            self.pending_spawns.clear()
            self.failure = {
                "reason": (
                    exc.reason
                    if isinstance(exc, PhysicsFailure)
                    else (
                        "timeout"
                        if isinstance(exc, TimeoutError)
                        else type(exc).__name__
                    )
                ),
                "phase": self._phase,
                "state": self.snapshot(),
                "message": str(exc),
                "time": failure_time,
            }
            if isinstance(exc, PhysicsFailure):
                self.failure["physics_state_ids"] = list(
                    self._candidate_ids
                    if self._candidate_ids is not None
                    else sorted(c.id for c in self.cells)
                )
                self.failure["physics_position"] = exc.positions.tolist()
                self.failure["physics_velocity"] = exc.velocities.tolist()
                self.failure["physics_stage"] = exc.stage
            self._candidate_ids = None
            self.events.append(
                {
                    "event": "failure",
                    "time": failure_time,
                    "control_interval": start,
                    "reason": self.failure["reason"],
                    "phase": self._phase,
                }
            )
            raise

    def snapshot(self) -> dict:
        ordered_agents = sorted(
            self.agents.values(), key=lambda a: a.agent_order
        )
        cells_payload = []
        for c in sorted(self.cells, key=lambda c: c.birth_order):
            entry = {
                "id": c.id,
                "agent_id": c.agent_id,
                "birth_order": c.birth_order,
                "is_seed": c.is_seed,
                "position": c.position.tolist(),
                "velocity": c.velocity.tolist(),
                "development_position": list(c.development_position),
                "state": c.state.tolist(),
                "profile": c.profile,
                "metabolism_type": c.metabolism_type,
                "energy": float(c.energy),
                "age": c.age,
                "raw_output": (
                    None if c.raw_output is None else c.raw_output.tolist()
                ),
                "requested_contraction": float(
                    c.output_slots.get("contraction", 0)
                ),
                "applied_contraction": self._applied_commands.get(c.id, 0.0),
            }
            if self.tissue_bending:
                entry["requested_bend"] = float(c.output_slots.get("bend", 0.0))
                entry["applied_bend"] = self._applied_bend_commands.get(c.id, 0.0)
            cells_payload.append(entry)
        snap = {
            "time": self.time,
            "simulation_time": self.time * 0.1,
            "physical_time": self.physics_steps * self.physics_solver.config.dt,
            "physics_steps": self.physics_steps,
            "seed": self.seed,
            "drive_off": self.drive_off,
            "extinct": self.extinct,
            "active_agent_count": len(self.agents),
            "dead_agent_count": len(self._agent_lineage) - len(self.agents),
            "physics_diagnostics": dict(self._interval_diagnostics),
            "physics": asdict(self.physics_solver.config),
            "agents": [
                {
                    "id": agent.id,
                    "agent_order": agent.agent_order,
                    "parent_agent_id": agent.parent_agent_id,
                    **(
                        {
                            "second_parent_agent_id": self._agent_lineage[agent.id][
                                "second_parent_agent_id"
                            ]
                        }
                        if self.mating_config is not None
                        else {}
                    ),
                    "generation": agent.generation,
                    "birth_profile": agent.birth_profile,
                    "metabolism_type": agent.metabolism_type,
                    "profile_one_contraction_slot": agent.profile_one_contraction_slot,
                    "profile_one_reproduce_enabled": agent.profile_one_reproduce_enabled,
                    "cell_ids": [
                        c.id for c in sorted(agent.cells, key=lambda c: c.birth_order)
                    ],
                }
                for agent in ordered_agents
            ],
            "agent_lineage": self.agent_lineage,
            "cells": cells_payload,
            "bonds": [
                [b.first, b.second]
                for b in sorted(
                    self.physics_solver.bonds, key=lambda b: (b.first, b.second)
                )
            ],
            "resources": (
                None if self.resource_grid is None else self.resource_grid.snapshot()
            ),
            "separation": {
                "distance": self.separation_config.distance,
                "speed": self.separation_config.speed,
            },
            "bond_energy_transfer_rate": self.bond_energy_transfer_rate,
            "corpse_return_fraction": (
                0.0
                if self.death_config is None
                else self.death_config.corpse_return_fraction
            ),
            "environment_sensing": self.environment_sensing,
            "zero_environment_inputs": self.zero_environment_inputs,
            "bond_signaling": self.bond_signaling,
            "zero_bond_signals": self.zero_bond_signals,
            "birth_profile_mutation_prob": self.birth_profile_mutation_prob,
            "metabolism_mutation_prob": self.metabolism_mutation_prob,
            "structural_mutation_config": (
                None
                if self.structural_mutation_config is None
                else asdict(self.structural_mutation_config)
            ),
            "last_interval_balance": (
                None if not self.balance_history else dict(self.balance_history[-1])
            ),
            "cumulative_balance": self.cumulative_balance,
        }
        if self.tissue_bending:
            snap["tissue_bending"] = self.tissue_bending
            snap["homogeneous_tissue"] = self.homogeneous_tissue
            snap["axial_only"] = self.axial_only
            snap["hinges"] = [
                [h.first, h.pivot, h.second, float(h.rest_angle)]
                for h in sorted(
                    self.physics_solver.hinges,
                    key=lambda h: (h.pivot, h.first, h.second),
                )
            ]
        if self.root_agent.interpreter_genome is not None:
            snap["interpreter_slot_mutation_prob"] = (
                self.interpreter_slot_mutation_prob
            )
        if self.adhesion_config is not None:
            snap["adhesion_config"] = asdict(self.adhesion_config)
            snap["adhesion_bonds"] = [
                [b.first, b.second]
                for b in sorted(self._adhesion_bonds, key=lambda b: (b.first, b.second))
            ]
        if self.byproduct_sensing:
            snap["byproduct_sensing"] = True
            snap["zero_byproduct_inputs"] = self.zero_byproduct_inputs
        if self.mating_config is not None:
            assert self.innovation_tracker is not None
            snap["mating_config"] = self.mating_config.to_dict()
            snap["innovation_tracker_summary"] = {
                "next_node_id": self.innovation_tracker.next_node_id,
                "next_innovation": self.innovation_tracker.next_innovation,
            }
        return snap


_ORIGINAL_SHARED_LIFECYCLE_STEP_PHYSICS = SharedLifecycleWorld._step_physics
