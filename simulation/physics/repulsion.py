"""Soft repulsion force between overlapping particles.

Each particle must expose:
  - position: np.ndarray (D-dimensional)
  - radius:   float
"""

from functools import lru_cache

import numpy as np

_MAX_CACHED_TRIU_N = 256


@lru_cache(maxsize=64)
def _triu_pairs_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    idx_i, idx_j = np.triu_indices(n, k=1)
    idx_i = idx_i.astype(np.int32, copy=False)
    idx_j = idx_j.astype(np.int32, copy=False)
    idx_i.setflags(write=False)
    idx_j.setflags(write=False)
    return idx_i, idx_j


def _triu_pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n <= _MAX_CACHED_TRIU_N:
        return _triu_pairs_cached(n)
    return np.triu_indices(n, k=1)


def compute_repulsion_forces_arrays(
    positions: np.ndarray,
    radii: np.ndarray,
    *,
    stiffness: float = 1.0,
    bonded_pairs: frozenset[tuple[int, int]] | None = None,
    unbonded_out: np.ndarray | None = None,
) -> np.ndarray:
    """Return (N, D) soft-repulsion forces from pre-extracted position/radius arrays.

    Pairwise distances are scanned in vectorized upper-triangular order and
    accumulated in exact ascending (i, j) order so results are IEEE-754
    bit-identical to the scalar reference loop. When ``unbonded_out`` is
    provided, repulsion from pairs absent from ``bonded_pairs`` is accumulated
    into ``unbonded_out`` in the same single pass without altering ``forces``.
    """
    n = int(positions.shape[0])
    if n == 0:
        if unbonded_out is not None and unbonded_out.shape[0] != 0:
            raise ValueError("unbonded_out row count must match positions")
        return np.empty((0, 0), dtype=float)
    dim = int(positions.shape[1])
    if unbonded_out is not None and unbonded_out.shape != (n, dim):
        raise ValueError(
            f"unbonded_out shape {unbonded_out.shape} does not match ({n}, {dim})"
        )
    forces = np.zeros((n, dim), dtype=float)
    if n < 2:
        return forces

    idx_i, idx_j = _triu_pairs(n)
    diffs = positions[idx_i] - positions[idx_j]
    if dim == 2:
        dists = np.sqrt(diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1])
    else:
        dists = np.sqrt((diffs * diffs).sum(axis=1))
    overlaps = (radii[idx_i] + radii[idx_j]) - dists

    # Use ~(overlaps <= 0.0) under invalid='ignore' so quiet NaNs propagate
    # identically to Python's scalar 'if overlap <= 0.0: continue' without
    # raising FloatingPointError under external errstate(invalid='raise').
    with np.errstate(invalid="ignore"):
        active = ~(overlaps <= 0.0)
    for k_raw in np.flatnonzero(active):
        k = int(k_raw)
        i = int(idx_i[k])
        j = int(idx_j[k])
        dist = float(dists[k])
        overlap = float(overlaps[k])
        if dist < 1e-15:
            direction = np.zeros(dim, dtype=float)
            direction[0] = 1.0
        else:
            direction = diffs[k] / dist
        f = (stiffness * overlap) * direction
        forces[i] += f
        forces[j] -= f
        if unbonded_out is not None and (
            bonded_pairs is None or (i, j) not in bonded_pairs
        ):
            unbonded_out[i] += f
            unbonded_out[j] -= f

    return forces


def compute_repulsion_forces(particles, *, stiffness: float = 1.0) -> np.ndarray:
    """Return (N, D) force array from pairwise soft-repulsion.

    Force is linear in overlap depth:
      F_ij = stiffness * overlap * direction   (overlap = r_i + r_j - dist)
    Only applies when overlap > 0 (particles intersecting).

    Coincident particles (dist == 0) receive a deterministic nudge
    along the first axis to avoid division by zero.
    """
    n = len(particles)
    if n == 0:
        return np.empty((0, 0), dtype=float)

    dim = len(particles[0].position)
    if n == 1:
        return np.zeros((1, dim), dtype=float)

    positions = np.array([p.position for p in particles], dtype=float)
    radii = np.fromiter((p.radius for p in particles), dtype=float, count=n)
    return compute_repulsion_forces_arrays(positions, radii, stiffness=stiffness)
