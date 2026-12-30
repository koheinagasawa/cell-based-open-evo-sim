"""Optional lazy-loaded Numba JIT kernels for 2D inertial physics and CPPN evaluation.

Strict lazy import contract:
  * ``import numba`` is NEVER executed at module import time or when the effective
    backend resolves to pure Python.
  * Environment precedence:
      1. Component-specific env var (``EVO_NUMBA_PHYSICS`` / ``EVO_NUMBA_CPPN``)
      2. Umbrella env var (``EVO_NUMBA``)
      3. Code defaults (``_DEFAULT_NUMBA_PHYSICS`` / ``_DEFAULT_NUMBA_CPPN``)
  * Explicit opt-in is fail-closed: if an environment variable enables Numba and
    ``numba`` cannot be imported, ``RuntimeError`` is raised immediately.
  * Default-ON (when enabled under Case A) requires the runtime version pin
    ``_PINNED_VERSIONS`` and falls back to pure Python with a warning on mismatch.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

# Case A verified on pinned runtime (W1-W4 vs 137481f & W5 vs c6b8c27 EXACT_MATCH,
# CPPN >= 5% W5 gain over Physics-ON/CPPN-OFF). Auto-enable only on _PINNED_VERSIONS.
_DEFAULT_NUMBA_PHYSICS: bool = True
_DEFAULT_NUMBA_CPPN: bool = True

# Exact runtime pin required when default-ON auto-enable is active:
# (numba_version, llvmlite_version, numpy_version).
_PINNED_VERSIONS: tuple[str, str, str] = ("0.68.1", "0.50.0", "2.5.2")

_TRUE_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

# Shared writable C-contiguous empty/dummy arrays so Numba kernel signatures stay
# strictly invariant across with/without bonds, hinges, external forces, and tactile.
EMPTY_I64: np.ndarray = np.empty(0, dtype=np.int64)
EMPTY_F64: np.ndarray = np.empty(0, dtype=np.float64)
DUMMY_MASK_U8: np.ndarray = np.zeros((1, 1), dtype=np.uint8)
DUMMY_UNBONDED_F64: np.ndarray = np.zeros((1, 2), dtype=np.float64)

_COMPILED_PHYSICS_KERNELS: tuple[object, object] | None = None
_COMPILED_CPPN_KERNEL: object | None = None
_WARMED_SIG_COUNTS: dict[str, int] = {}
_DEFAULT_FALLBACK_REASON: str | None = None
_DEFAULT_FALLBACK_WARNED: bool = False
_MODULE_SHA256: str | None = None


def _kernels_file_sha256() -> str:
    global _MODULE_SHA256
    if _MODULE_SHA256 is None:
        _MODULE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return _MODULE_SHA256


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    if raw == "1":
        return True
    if raw == "0":
        return False
    norm = raw.strip().lower()
    if norm in _TRUE_ENV_VALUES:
        return True
    if norm in _FALSE_ENV_VALUES:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}: {raw!r} "
        "(expected one of 0, 1, true, false, yes, no, on, off)"
    )


def _resolve_toggle(component: str) -> tuple[bool, str]:
    """Return (enabled, source) where source is 'explicit_env' or 'default'."""
    if component == "physics":
        specific_var = "EVO_NUMBA_PHYSICS"
        default_val = _DEFAULT_NUMBA_PHYSICS
    elif component == "cppn":
        specific_var = "EVO_NUMBA_CPPN"
        default_val = _DEFAULT_NUMBA_CPPN
    else:
        raise ValueError(f"unknown Numba component: {component!r}")

    specific = _parse_bool_env(specific_var)
    if specific is not None:
        return specific, "explicit_env"
    umbrella = _parse_bool_env("EVO_NUMBA")
    if umbrella is not None:
        return umbrella, "explicit_env"
    return default_val, "default"


def _import_numba_for_component(component: str, source: str):
    """Import numba/llvmlite lazily, enforcing fail-closed opt-in vs version-pinned default."""
    global _DEFAULT_FALLBACK_REASON, _DEFAULT_FALLBACK_WARNED
    try:
        import llvmlite  # type: ignore[import-not-found]
        import numba  # type: ignore[import-not-found]
    except Exception as exc:
        if source == "explicit_env":
            raise RuntimeError(
                f"Numba JIT was explicitly enabled for {component} via environment "
                f"variables, but numba/llvmlite could not be imported: {exc}"
            ) from exc
        _DEFAULT_FALLBACK_REASON = f"numba/llvmlite unavailable: {exc}"
        if not _DEFAULT_FALLBACK_WARNED:
            warnings.warn(
                f"Default Numba JIT disabled ({_DEFAULT_FALLBACK_REASON}); "
                "falling back to pure Python.",
                RuntimeWarning,
                stacklevel=3,
            )
            _DEFAULT_FALLBACK_WARNED = True
        return None

    if source == "default":
        actual = (
            str(getattr(numba, "__version__", "")),
            str(getattr(llvmlite, "__version__", "")),
            str(np.__version__),
        )
        if actual != _PINNED_VERSIONS:
            _DEFAULT_FALLBACK_REASON = (
                f"runtime version mismatch: got (numba={actual[0]}, "
                f"llvmlite={actual[1]}, numpy={actual[2]}), "
                f"pinned {_PINNED_VERSIONS}"
            )
            if not _DEFAULT_FALLBACK_WARNED:
                warnings.warn(
                    f"Default Numba JIT disabled ({_DEFAULT_FALLBACK_REASON}); "
                    "falling back to pure Python.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                _DEFAULT_FALLBACK_WARNED = True
            return None

    return numba


def _numba_currently_blocked() -> bool:
    """Detect test-time sys.modules['numba'] = None blocking."""
    return ("numba" in sys.modules and sys.modules["numba"] is None) or (
        "llvmlite" in sys.modules and sys.modules["llvmlite"] is None
    )


# ---------------------------------------------------------------------------
# Module-level kernel bodies (compiled via numba.njit(cache=True, fastmath=False)
# only when enabled so cache=True persists cleanly to __pycache__).
# ---------------------------------------------------------------------------


def _inspect_kernel_py(
    positions: np.ndarray,
    velocities: np.ndarray,
    radii: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    max_speed: float,
    max_distance: float,
    max_overlap: float,
    max_bond_ratio: float,
    max_cells: int,
) -> tuple[int, float, float, float]:
    n = positions.shape[0]
    if n > max_cells:
        return 0, 0.0, 0.0, 0.0

    max_sp = 0.0
    for i in range(n):
        px = positions[i, 0]
        py = positions[i, 1]
        vx = velocities[i, 0]
        vy = velocities[i, 1]
        if not (
            math.isfinite(px)
            and math.isfinite(py)
            and math.isfinite(vx)
            and math.isfinite(vy)
        ):
            return 0, 0.0, 0.0, 0.0
        sp = math.hypot(vx, vy)
        dist = math.hypot(px, py)
        if not (math.isfinite(sp) and math.isfinite(dist)):
            return 0, 0.0, 0.0, 0.0
        if sp > max_speed or dist > max_distance:
            return 0, 0.0, 0.0, 0.0
        if sp > max_sp:
            max_sp = sp

    max_ov = 0.0
    one_minus_max_ov = 1.0 - max_overlap
    for i in range(n):
        pxi = positions[i, 0]
        pyi = positions[i, 1]
        ri = radii[i]
        for j in range(i + 1, n):
            dx = positions[j, 0] - pxi
            dy = positions[j, 1] - pyi
            if abs(dx) >= 1e150 or abs(dy) >= 1e150:
                return 0, 0.0, 0.0, 0.0
            d2 = dx * dx + dy * dy
            if not math.isfinite(d2):
                return 0, 0.0, 0.0, 0.0
            length = math.sqrt(d2)
            pr = ri + radii[j]
            if length < pr * one_minus_max_ov:
                return 0, 0.0, 0.0, 0.0
            ov = (pr - length) / pr
            if ov > max_ov:
                max_ov = ov

    max_blen = 0.0
    m_bonds = bond_i.shape[0]
    for b in range(m_bonds):
        bi = bond_i[b]
        bj = bond_j[b]
        bdx = positions[bj, 0] - positions[bi, 0]
        bdy = positions[bj, 1] - positions[bi, 1]
        if abs(bdx) >= 1e150 or abs(bdy) >= 1e150:
            return 0, 0.0, 0.0, 0.0
        bd2 = bdx * bdx + bdy * bdy
        if not math.isfinite(bd2):
            return 0, 0.0, 0.0, 0.0
        blen = math.sqrt(bd2)
        b_thresh = (radii[bi] + radii[bj]) * max_bond_ratio
        if blen > b_thresh:
            return 0, 0.0, 0.0, 0.0
        if blen > max_blen:
            max_blen = blen

    return 1, max_sp, max_ov, max_blen


def _step_substep_kernel_py(
    positions: np.ndarray,
    velocities: np.ndarray,
    radii: np.ndarray,
    masses: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    bond_k: np.ndarray,
    bond_target: np.ndarray,
    bond_degrees: np.ndarray,
    bonded_mask: np.ndarray,
    hinge_a: np.ndarray,
    hinge_p: np.ndarray,
    hinge_b: np.ndarray,
    hinge_k: np.ndarray,
    hinge_target: np.ndarray,
    ext_idx: np.ndarray,
    ext_fx: np.ndarray,
    ext_fy: np.ndarray,
    dt: float,
    drag: float,
    rep_stiff: float,
    quad_drag: float,
    normal_drag: float,
    max_speed: float,
    max_distance: float,
    max_overlap: float,
    max_bond_ratio: float,
    max_cells: int,
    record_unbonded: bool,
    forces: np.ndarray,
    out_pos: np.ndarray,
    out_vel: np.ndarray,
    sub_unbonded: np.ndarray,
) -> tuple[int, float, float, float]:
    n = positions.shape[0]
    if n > max_cells:
        return 0, 0.0, 0.0, 0.0

    for i in range(n):
        forces[i, 0] = 0.0
        forces[i, 1] = 0.0
    if record_unbonded:
        for i in range(n):
            sub_unbonded[i, 0] = 0.0
            sub_unbonded[i, 1] = 0.0

    # 1. Pairwise soft repulsion in exact ascending (i, j) order.
    for i in range(n):
        pxi = positions[i, 0]
        pyi = positions[i, 1]
        ri = radii[i]
        for j in range(i + 1, n):
            dx = pxi - positions[j, 0]
            dy = pyi - positions[j, 1]
            if abs(dx) >= 1e150 or abs(dy) >= 1e150:
                return 0, 0.0, 0.0, 0.0
            d2 = dx * dx + dy * dy
            if not math.isfinite(d2):
                return 0, 0.0, 0.0, 0.0
            dist = math.sqrt(d2)
            overlap = (ri + radii[j]) - dist
            if not math.isfinite(overlap):
                return 0, 0.0, 0.0, 0.0
            if overlap <= 0.0:
                continue
            if dist < 1e-15:
                dir_x = 1.0
                dir_y = 0.0
            else:
                dir_x = dx / dist
                dir_y = dy / dist
            mag = rep_stiff * overlap
            if not math.isfinite(mag):
                return 0, 0.0, 0.0, 0.0
            f_x = mag * dir_x
            f_y = mag * dir_y
            if not (math.isfinite(f_x) and math.isfinite(f_y)):
                return 0, 0.0, 0.0, 0.0
            forces[i, 0] += f_x
            forces[i, 1] += f_y
            forces[j, 0] -= f_x
            forces[j, 1] -= f_y
            if record_unbonded and bonded_mask[i, j] == 0:
                sub_unbonded[i, 0] += f_x
                sub_unbonded[i, 1] += f_y
                sub_unbonded[j, 0] -= f_x
                sub_unbonded[j, 1] -= f_y

    # 2. Linear drag.
    for i in range(n):
        dvx = drag * velocities[i, 0]
        dvy = drag * velocities[i, 1]
        if not (math.isfinite(dvx) and math.isfinite(dvy)):
            return 0, 0.0, 0.0, 0.0
        forces[i, 0] -= dvx
        forces[i, 1] -= dvy

    # 3. Opt-in quadratic and bond-normal drag stability checks + quadratic drag force.
    half_normal = 0.5 * normal_drag
    if quad_drag > 0.0:
        for i in range(n):
            vx = velocities[i, 0]
            vy = velocities[i, 1]
            sp = math.hypot(vx, vy)
            if not math.isfinite(sp):
                return 0, 0.0, 0.0, 0.0
            if normal_drag > 0.0:
                eff_num = (drag + quad_drag * sp + half_normal * bond_degrees[i]) * dt
            else:
                eff_num = (drag + quad_drag * sp) * dt
            if not math.isfinite(eff_num):
                return 0, 0.0, 0.0, 0.0
            eff = eff_num / masses[i]
            if not math.isfinite(eff) or eff >= 1.0:
                return 0, 0.0, 0.0, 0.0
            qs = quad_drag * sp
            qfx = qs * vx
            qfy = qs * vy
            if not (math.isfinite(qfx) and math.isfinite(qfy)):
                return 0, 0.0, 0.0, 0.0
            forces[i, 0] -= qfx
            forces[i, 1] -= qfy
    elif normal_drag > 0.0:
        for i in range(n):
            eff_num = (drag + half_normal * bond_degrees[i]) * dt
            if not math.isfinite(eff_num):
                return 0, 0.0, 0.0, 0.0
            eff = eff_num / masses[i]
            if not math.isfinite(eff) or eff >= 1.0:
                return 0, 0.0, 0.0, 0.0

    # 4. Physical bond springs (+ optional anisotropic bond-normal drag).
    m_bonds = bond_i.shape[0]
    if normal_drag > 0.0:
        for b in range(m_bonds):
            i = bond_i[b]
            j = bond_j[b]
            bk = bond_k[b]
            bt = bond_target[b]
            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            if abs(dx) >= 1e150 or abs(dy) >= 1e150:
                return 0, 0.0, 0.0, 0.0
            dist_sq = dx * dx + dy * dy
            if dist_sq == 0.0 or not math.isfinite(dist_sq):
                return 0, 0.0, 0.0, 0.0
            length = math.sqrt(dist_sq)
            scalar = bk * (length - bt)
            ffx = (scalar * dx) / length
            ffy = (scalar * dy) / length
            if not (math.isfinite(ffx) and math.isfinite(ffy)):
                return 0, 0.0, 0.0, 0.0
            forces[i, 0] += ffx
            forces[i, 1] += ffy
            forces[j, 0] -= ffx
            forces[j, 1] -= ffy
            ux = dx / length
            uy = dy / length
            vix = velocities[i, 0]
            viy = velocities[i, 1]
            vjx = velocities[j, 0]
            vjy = velocities[j, 1]
            di = vix * ux + viy * uy
            dj = vjx * ux + vjy * uy
            ndx_i = half_normal * (vix - di * ux)
            ndy_i = half_normal * (viy - di * uy)
            ndx_j = half_normal * (vjx - dj * ux)
            ndy_j = half_normal * (vjy - dj * uy)
            if not (
                math.isfinite(ndx_i)
                and math.isfinite(ndy_i)
                and math.isfinite(ndx_j)
                and math.isfinite(ndy_j)
            ):
                return 0, 0.0, 0.0, 0.0
            forces[i, 0] -= ndx_i
            forces[i, 1] -= ndy_i
            forces[j, 0] -= ndx_j
            forces[j, 1] -= ndy_j
    else:
        for b in range(m_bonds):
            i = bond_i[b]
            j = bond_j[b]
            bk = bond_k[b]
            bt = bond_target[b]
            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            if abs(dx) >= 1e150 or abs(dy) >= 1e150:
                return 0, 0.0, 0.0, 0.0
            dist_sq = dx * dx + dy * dy
            if dist_sq == 0.0 or not math.isfinite(dist_sq):
                return 0, 0.0, 0.0, 0.0
            length = math.sqrt(dist_sq)
            scalar = bk * (length - bt)
            ffx = (scalar * dx) / length
            ffy = (scalar * dy) / length
            if not (math.isfinite(ffx) and math.isfinite(ffy)):
                return 0, 0.0, 0.0, 0.0
            forces[i, 0] += ffx
            forces[i, 1] += ffy
            forces[j, 0] -= ffx
            forces[j, 1] -= ffy

    # 5. Conservative 3-cell angular hinges (degenerate check even when kh == 0.0).
    m_hinges = hinge_a.shape[0]
    for h in range(m_hinges):
        ia = hinge_a[h]
        ip = hinge_p[h]
        ib = hinge_b[h]
        kh = hinge_k[h]
        ht = hinge_target[h]
        d1x = positions[ip, 0] - positions[ia, 0]
        d1y = positions[ip, 1] - positions[ia, 1]
        d2x = positions[ib, 0] - positions[ip, 0]
        d2y = positions[ib, 1] - positions[ip, 1]
        if (
            abs(d1x) >= 1e150
            or abs(d1y) >= 1e150
            or abs(d2x) >= 1e150
            or abs(d2y) >= 1e150
        ):
            return 0, 0.0, 0.0, 0.0
        r1_sq = d1x * d1x + d1y * d1y
        r2_sq = d2x * d2x + d2y * d2y
        if not (math.isfinite(r1_sq) and math.isfinite(r2_sq)):
            return 0, 0.0, 0.0, 0.0
        if r1_sq <= 1e-12 or r2_sq <= 1e-12:
            return 0, 0.0, 0.0, 0.0
        if kh == 0.0:
            continue
        cross = d1x * d2y - d1y * d2x
        dot = d1x * d2x + d1y * d2y
        if not (math.isfinite(cross) and math.isfinite(dot)):
            return 0, 0.0, 0.0, 0.0
        phi = math.atan2(cross, dot)
        diff_ang = phi - ht
        err = math.atan2(math.sin(diff_ang), math.cos(diff_ang))
        tau = -kh * err
        fa_x = (tau * (-d1y)) / r1_sq
        fa_y = (tau * d1x) / r1_sq
        fb_x = (tau * (-d2y)) / r2_sq
        fb_y = (tau * d2x) / r2_sq
        if not (
            math.isfinite(fa_x)
            and math.isfinite(fa_y)
            and math.isfinite(fb_x)
            and math.isfinite(fb_y)
        ):
            return 0, 0.0, 0.0, 0.0
        forces[ia, 0] += fa_x
        forces[ia, 1] += fa_y
        forces[ib, 0] += fb_x
        forces[ib, 1] += fb_y
        forces[ip, 0] -= fa_x + fb_x
        forces[ip, 1] -= fa_y + fb_y

    # 6. External forces.
    m_ext = ext_idx.shape[0]
    for e in range(m_ext):
        ei = ext_idx[e]
        forces[ei, 0] += ext_fx[e]
        forces[ei, 1] += ext_fy[e]

    # 7. Semi-implicit Euler integration into double-buffered (out_pos, out_vel).
    after_max_sp = 0.0
    for i in range(n):
        f_x = forces[i, 0]
        f_y = forces[i, 1]
        if not (math.isfinite(f_x) and math.isfinite(f_y)):
            return 0, 0.0, 0.0, 0.0
        m = masses[i]
        ax = f_x / m
        ay = f_y / m
        if not (math.isfinite(ax) and math.isfinite(ay)):
            return 0, 0.0, 0.0, 0.0
        dvx = ax * dt
        dvy = ay * dt
        if not (math.isfinite(dvx) and math.isfinite(dvy)):
            return 0, 0.0, 0.0, 0.0
        nvx = velocities[i, 0] + dvx
        nvy = velocities[i, 1] + dvy
        if not (math.isfinite(nvx) and math.isfinite(nvy)):
            return 0, 0.0, 0.0, 0.0
        dpx = nvx * dt
        dpy = nvy * dt
        if not (math.isfinite(dpx) and math.isfinite(dpy)):
            return 0, 0.0, 0.0, 0.0
        npx = positions[i, 0] + dpx
        npy = positions[i, 1] + dpy
        if not (math.isfinite(npx) and math.isfinite(npy)):
            return 0, 0.0, 0.0, 0.0
        out_vel[i, 0] = nvx
        out_vel[i, 1] = nvy
        out_pos[i, 0] = npx
        out_pos[i, 1] = npy

        # 8a. Post-integration per-particle limits & max_speed.
        sp = math.hypot(nvx, nvy)
        dist = math.hypot(npx, npy)
        if not (math.isfinite(sp) and math.isfinite(dist)):
            return 0, 0.0, 0.0, 0.0
        if sp > max_speed or dist > max_distance:
            return 0, 0.0, 0.0, 0.0
        if sp > after_max_sp:
            after_max_sp = sp

    # 8b. Post-integration pairwise overlap limit & max_overlap.
    after_max_ov = 0.0
    one_minus_max_ov = 1.0 - max_overlap
    for i in range(n):
        pxi = out_pos[i, 0]
        pyi = out_pos[i, 1]
        ri = radii[i]
        for j in range(i + 1, n):
            dx = out_pos[j, 0] - pxi
            dy = out_pos[j, 1] - pyi
            if abs(dx) >= 1e150 or abs(dy) >= 1e150:
                return 0, 0.0, 0.0, 0.0
            d2 = dx * dx + dy * dy
            if not math.isfinite(d2):
                return 0, 0.0, 0.0, 0.0
            length = math.sqrt(d2)
            pr = ri + radii[j]
            if length < pr * one_minus_max_ov:
                return 0, 0.0, 0.0, 0.0
            ov = (pr - length) / pr
            if ov > after_max_ov:
                after_max_ov = ov

    # 8c. Post-integration bond length limit & max_bond_length.
    after_max_blen = 0.0
    for b in range(m_bonds):
        bi = bond_i[b]
        bj = bond_j[b]
        bdx = out_pos[bj, 0] - out_pos[bi, 0]
        bdy = out_pos[bj, 1] - out_pos[bi, 1]
        if abs(bdx) >= 1e150 or abs(bdy) >= 1e150:
            return 0, 0.0, 0.0, 0.0
        bd2 = bdx * bdx + bdy * bdy
        if not math.isfinite(bd2):
            return 0, 0.0, 0.0, 0.0
        blen = math.sqrt(bd2)
        b_thresh = (radii[bi] + radii[bj]) * max_bond_ratio
        if blen > b_thresh:
            return 0, 0.0, 0.0, 0.0
        if blen > after_max_blen:
            after_max_blen = blen

    return 1, after_max_sp, after_max_ov, after_max_blen


def _activate_cppn_kernel_py(
    inputs: np.ndarray,
    n_in: int,
    node_bias: np.ndarray,
    node_act_id: np.ndarray,
    edge_ptr: np.ndarray,
    edge_src: np.ndarray,
    edge_weight: np.ndarray,
    output_indices: np.ndarray,
    out_buf: np.ndarray,
) -> int:
    """CSR feedforward CPPN activation kernel.

    Returns:
      1  on success (output written into out_buf)
     -1  if any input is non-finite (caller raises ValueError)
      0  if any weighted sum or activation is non-finite (caller falls back to Python
         to raise the exact node-ID FloatingPointError)
    """
    n_nodes = node_bias.shape[0]
    values = np.empty(n_in + n_nodes, dtype=np.float64)
    for i in range(n_in):
        v = inputs[i]
        if not math.isfinite(v):
            return -1
        values[i] = v

    for k in range(n_nodes):
        total = node_bias[k]
        start = edge_ptr[k]
        end = edge_ptr[k + 1]
        for e in range(start, end):
            total += edge_weight[e] * values[edge_src[e]]
        if not math.isfinite(total):
            return 0
        act = node_act_id[k]
        if act == 0:
            val = total
        elif act == 1:
            val = math.tanh(total)
        elif act == 2:
            val = math.sin(total)
        else:
            val = math.exp(-(total * total))
        if not math.isfinite(val):
            return 0
        values[n_in + k] = val

    n_out = output_indices.shape[0]
    for o in range(n_out):
        out_buf[o] = values[output_indices[o]]
    return 1


# ---------------------------------------------------------------------------
# Public lazy accessors, provenance, and parent-process disk-cache warmup
# ---------------------------------------------------------------------------


def get_physics_kernels():
    """Return (_inspect_jit, _step_substep_jit) if physics Numba is enabled, else None."""
    global _COMPILED_PHYSICS_KERNELS
    enabled, source = _resolve_toggle("physics")
    if not enabled:
        return None
    if _COMPILED_PHYSICS_KERNELS is not None and not _numba_currently_blocked():
        return _COMPILED_PHYSICS_KERNELS
    numba = _import_numba_for_component("physics", source)
    if numba is None:
        return None
    inspect_jit = numba.njit(cache=True, fastmath=False)(_inspect_kernel_py)
    step_jit = numba.njit(cache=True, fastmath=False)(_step_substep_kernel_py)
    _COMPILED_PHYSICS_KERNELS = (inspect_jit, step_jit)
    return _COMPILED_PHYSICS_KERNELS


def get_cppn_kernel():
    """Return _activate_cppn_jit if CPPN Numba is enabled, else None."""
    global _COMPILED_CPPN_KERNEL
    enabled, source = _resolve_toggle("cppn")
    if not enabled:
        return None
    if _COMPILED_CPPN_KERNEL is not None and not _numba_currently_blocked():
        return _COMPILED_CPPN_KERNEL
    numba = _import_numba_for_component("cppn", source)
    if numba is None:
        return None
    cppn_jit = numba.njit(cache=True, fastmath=False)(_activate_cppn_kernel_py)
    _COMPILED_CPPN_KERNEL = cppn_jit
    return _COMPILED_CPPN_KERNEL


def get_backend_provenance() -> dict[str, object]:
    """Return backend provenance without importing numba when all toggles resolve OFF."""
    phys_enabled, phys_src = _resolve_toggle("physics")
    cppn_enabled, cppn_src = _resolve_toggle("cppn")

    phys_active = False
    cppn_active = False
    numba_ver: str | None = None
    llvmlite_ver: str | None = None

    if phys_enabled:
        phys_active = get_physics_kernels() is not None
    if cppn_enabled:
        cppn_active = get_cppn_kernel() is not None

    if phys_active or cppn_active:
        import llvmlite  # type: ignore[import-not-found]
        import numba  # type: ignore[import-not-found]

        numba_ver = str(getattr(numba, "__version__", ""))
        llvmlite_ver = str(getattr(llvmlite, "__version__", ""))

    return {
        "effective_physics_backend": "numba" if phys_active else "python",
        "effective_cppn_backend": "numba" if cppn_active else "python",
        "physics_toggle_source": phys_src,
        "cppn_toggle_source": cppn_src,
        "default_numba_physics": _DEFAULT_NUMBA_PHYSICS,
        "default_numba_cppn": _DEFAULT_NUMBA_CPPN,
        "pinned_versions": list(_PINNED_VERSIONS),
        "evo_numba_env": os.environ.get("EVO_NUMBA"),
        "evo_numba_physics_env": os.environ.get("EVO_NUMBA_PHYSICS"),
        "evo_numba_cppn_env": os.environ.get("EVO_NUMBA_CPPN"),
        "numba_version": numba_ver,
        "llvmlite_version": llvmlite_ver,
        "numpy_version": str(np.__version__),
        "numba_kernels_sha256": _kernels_file_sha256(),
        "fallback_reason": _DEFAULT_FALLBACK_REASON,
    }


def warmup_numba_kernels() -> dict[str, object]:
    """Compile all active Numba kernels once on exact production array layouts/dtypes.

    Calling this once in a parent process populates Numba's on-disk cache so spawned
    worker processes load cached machine code with zero additional compilations.
    """
    t0 = time.perf_counter()
    phys_kernels = get_physics_kernels()
    cppn_kernel = get_cppn_kernel()

    sig_counts: dict[str, int] = {}

    if phys_kernels is not None:
        inspect_jit, step_jit = phys_kernels
        if not (len(inspect_jit.signatures) > 0 and len(step_jit.signatures) > 0):
            pos = np.array([[0.0, 0.0], [0.9, 0.0], [1.8, 0.1]], dtype=np.float64)
            vel = np.array([[0.1, -0.05], [-0.05, 0.1], [0.0, 0.05]], dtype=np.float64)
            rad = np.array([0.5, 0.5, 0.5], dtype=np.float64)
            mass = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            b_i = np.array([0, 1], dtype=np.int64)
            b_j = np.array([1, 2], dtype=np.int64)
            b_k = np.array([10.0, 10.0], dtype=np.float64)
            b_t = np.array([1.0, 1.0], dtype=np.float64)
            b_deg = np.array([1.0, 2.0, 1.0], dtype=np.float64)
            mask = np.zeros((3, 3), dtype=np.uint8)
            mask[0, 1] = mask[1, 0] = 1
            mask[1, 2] = mask[2, 1] = 1
            h_a = np.array([0], dtype=np.int64)
            h_p = np.array([1], dtype=np.int64)
            h_b = np.array([2], dtype=np.int64)
            h_k = np.array([5.0], dtype=np.float64)
            h_t = np.array([0.0], dtype=np.float64)
            e_idx = np.array([0], dtype=np.int64)
            e_fx = np.array([0.1], dtype=np.float64)
            e_fy = np.array([-0.1], dtype=np.float64)
            forces = np.zeros((3, 2), dtype=np.float64)
            out_pos = np.empty((3, 2), dtype=np.float64)
            out_vel = np.empty((3, 2), dtype=np.float64)
            sub_unb = np.zeros((3, 2), dtype=np.float64)

            inspect_jit(pos, vel, rad, b_i, b_j, 10.0, 100.0, 0.2, 2.0, 64)
            inspect_jit(pos, vel, rad, EMPTY_I64, EMPTY_I64, 10.0, 100.0, 0.2, 2.0, 64)

            # Warm with bonds/hinges/ext + record_unbonded=True
            step_jit(
                pos, vel, rad, mass,
                b_i, b_j, b_k, b_t, b_deg, mask,
                h_a, h_p, h_b, h_k, h_t,
                e_idx, e_fx, e_fy,
                0.01, 0.2, 100.0, 0.0, 6.0,
                10.0, 100.0, 0.2, 2.0, 64,
                True, forces, out_pos, out_vel, sub_unb,
            )
            # Warm without bonds/hinges/ext + record_unbonded=False
            step_jit(
                pos, vel, rad, mass,
                EMPTY_I64, EMPTY_I64, EMPTY_F64, EMPTY_F64, b_deg, DUMMY_MASK_U8,
                EMPTY_I64, EMPTY_I64, EMPTY_I64, EMPTY_F64, EMPTY_F64,
                EMPTY_I64, EMPTY_F64, EMPTY_F64,
                0.01, 0.2, 100.0, 0.1, 0.0,
                10.0, 100.0, 0.2, 2.0, 64,
                False, forces, out_pos, out_vel, DUMMY_UNBONDED_F64,
            )
        sig_counts["inspect"] = len(inspect_jit.signatures)
        sig_counts["step_substep"] = len(step_jit.signatures)

    if cppn_kernel is not None:
        if len(cppn_kernel.signatures) == 0:
            inp = np.array([0.5, -0.25], dtype=np.float64)
            bias = np.array([0.1, -0.2, 0.0, 0.05], dtype=np.float64)
            act_id = np.array([0, 1, 2, 3], dtype=np.int8)
            e_ptr = np.array([0, 1, 2, 3, 4], dtype=np.int64)
            e_src = np.array([0, 1, 2, 3], dtype=np.int64)
            e_w = np.array([0.5, -0.5, 0.7, 0.3], dtype=np.float64)
            out_idx = np.array([2, 3, 4, 5], dtype=np.int64)
            out_buf = np.empty(4, dtype=np.float64)
            cppn_kernel(inp, 2, bias, act_id, e_ptr, e_src, e_w, out_idx, out_buf)
        sig_counts["activate_cppn"] = len(cppn_kernel.signatures)

    _WARMED_SIG_COUNTS.clear()
    _WARMED_SIG_COUNTS.update(sig_counts)
    prov = get_backend_provenance()
    prov["compiled_signatures"] = sig_counts
    prov["warmup_seconds"] = time.perf_counter() - t0
    return prov
