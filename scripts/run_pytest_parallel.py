"""Stdlib-only slot-weighted parallel pytest runner with process-tree containment.

Collects authoritative test node IDs first via `pytest --collect-only -q`,
excludes 0-test files, runs timing-sensitive files in an exclusive serial lane,
and schedules remaining files on a bounded slot-weighted worker pool so files
that spawn internal multiprocessing workers never oversubscribe CPU.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.body_observation.parallel_trials import (  # noqa: E402
    _ContainmentHandle,
    _PosixGroupContainment,
    _WindowsJobContainment,
    _contain_worker_process,
)

# Timing-sensitive or process-supervision files MUST run in an exclusive serial lane.
EXCLUSIVE_SERIAL_FILES: frozenset[str] = frozenset(
    {
        "test_physics_fastpath_and_parallel.py",
        "test_performance_gate.py",
    }
)

# Slot weights for test files that spawn internal multiprocessing workers.
FILE_SLOT_WEIGHTS: dict[str, int] = {
    "test_lowkick_olfaction_evolution.py": 6,
    "test_chemical_plume_evolution.py": 2,
    "test_local_mating_evolution.py": 2,
    "test_multiniche_longrun.py": 2,
    "test_capability_cost_evolution.py": 2,
    "test_neat_adhesion_evolution.py": 2,
    "test_neat_taxis_evolution.py": 2,
    "test_neat_omnidirectional_taxis.py": 2,
    "test_neat_long_horizon_chase.py": 2,
    "test_neat_local_frame_chase.py": 2,
    "test_neat_dual_field_detour.py": 2,
    "test_neat_tactile_carry.py": 2,
    "test_arena_common.py": 2,
    "test_neat_tactile_carry_v2.py": 2,
    "test_neat_interpreter_evolution.py": 2,
    "test_neat_bending_locomotion.py": 2,
    "test_numba_speedup.py": 2,
}

# Approximate LPT scheduling hints (seconds) for known heavy solo modules so
# longest-running files start immediately and do not create late tails.
HEAVY_SOLO_HINTS: dict[str, int] = {
    "test_neat_omnidirectional_taxis.py": 326,
    "test_body_disturbance.py": 293,
    "test_body_selection.py": 206,
    "test_neat_local_frame_chase.py": 185,
    "test_chemical_plume_evolution.py": 184,
    "test_neat_dual_field_detour.py": 176,
    "test_lowkick_olfaction_evolution.py": 168,
    "test_neat_long_horizon_chase.py": 144,
    "test_neat_taxis_evolution.py": 133,
    "test_body_comparison.py": 123,
    "test_neat_tactile_carry.py": 119,
    "test_neat_tactile_carry_v2.py": 95,
    "test_arena_common.py": 35,
    "test_local_mating_evolution.py": 109,
    "test_capability_cost_evolution.py": 107,
    "test_multiniche_longrun.py": 97,
    "test_neat_differentiation.py": 80,
    "test_four_cell_grazing_evolution.py": 67,
    "test_interpreter_ecology.py": 46,
    "test_body_observation.py": 39,
    "test_neat_adhesion_evolution.py": 36,
    "test_neat_locomotion.py": 31,
    "test_body_inheritance.py": 29,
    "test_bending_ecology_evolution.py": 23,
    "test_neat_interpreter_evolution.py": 21,
    "test_neat_bending_locomotion.py": 19,
    "test_topology_comparison.py": 18,
    "test_structural_evolution.py": 18,
    "test_fluctuating_evolution.py": 16,
    "test_neat_diagnostic.py": 16,
}

HEAVY_SOLO_FILES: frozenset[str] = frozenset(
    {
        *FILE_SLOT_WEIGHTS.keys(),
        *HEAVY_SOLO_HINTS.keys(),
    }
)

# Tiny launch-gate bootstrap used on Windows so the child waits until assigned
# to its Job Object before importing/running pytest (fail-closed containment).
_WINDOWS_GATE_BOOTSTRAP = (
    "import os, pathlib, runpy, sys, time; "
    "gate = pathlib.Path(sys.argv[1]); "
    "abort = pathlib.Path(sys.argv[2]); "
    "deadline = time.monotonic() + 15.0; "
    "exec('while not gate.exists():\\n"
    "  if abort.exists() or time.monotonic() >= deadline: os._exit(3)\\n"
    "  time.sleep(0.005)'); "
    "sys.argv = ['pytest', *sys.argv[3:]]; "
    "runpy.run_module('pytest', run_name='__main__')"
)


@dataclass
class _WorkerJob:
    job_id: str
    files: tuple[str, ...]
    weight: int
    lane: str  # "parallel" or "serial"
    expected_tests: int
    expected_node_ids: tuple[str, ...]
    work_dir: Path | None = None
    junit_path: Path | None = None
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    proc: subprocess.Popen[bytes] | None = None
    containment: _ContainmentHandle | None = None
    started_mono: float = 0.0
    elapsed_seconds: float = 0.0
    returncode: int | None = None
    timed_out: bool = False
    error_message: str | None = None
    executed_node_ids: list[str] = field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    error_count: int = 0
    skipped_tests: list[dict[str, str]] = field(default_factory=list)


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _normalize_file_key(raw_path: str, cwd: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(cwd.resolve())
            return rel.as_posix()
        except ValueError:
            return p.resolve().as_posix()
    return p.as_posix()


def _normalize_node_id(node_id: str, cwd: Path) -> str:
    parts = node_id.split("::")
    parts[0] = _normalize_file_key(parts[0], cwd)
    return "::".join(parts)


def collect_tests(
    targets: list[str], cwd: Path, timeout_seconds: float
) -> tuple[list[str], dict[str, list[str]]]:
    """Run authoritative `pytest --collect-only -q` and group node IDs by file."""
    with tempfile.TemporaryDirectory(prefix="pytest_collect_") as td:
        cache_dir = Path(td) / "cache"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "--no-header",
            "-o",
            f"cache_dir={cache_dir}",
            *targets,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=_worker_env(),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"pytest collection timed out after {timeout_seconds:.1f}s"
            ) from exc

    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(
            f"pytest --collect-only failed with exit code {proc.returncode}:\n{detail}"
        )

    target_roots: list[Path] = []
    for t in targets:
        tp = Path(t)
        if not tp.is_absolute():
            tp = cwd / tp
        tp_resolved = tp.resolve()
        if tp_resolved.is_dir():
            target_roots.append(tp_resolved)
        elif tp_resolved.is_file():
            target_roots.append(tp_resolved.parent)

    def _resolve_collected_file(file_part: str) -> Path | None:
        raw_p = Path(file_part)
        if raw_p.suffix != ".py":
            return None
        if raw_p.is_absolute():
            return raw_p if raw_p.is_file() else None
        in_cwd = cwd / raw_p
        if in_cwd.is_file():
            return in_cwd
        for root in target_roots:
            cand = root / raw_p
            if cand.is_file():
                return cand
        return None

    collected: list[str] = []
    by_file: dict[str, list[str]] = defaultdict(list)
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if "::" not in line:
            continue
        file_part, rest = line.split("::", 1)
        resolved = _resolve_collected_file(file_part)
        if resolved is None:
            continue
        norm_file = _normalize_file_key(str(resolved), cwd)
        norm_node = f"{norm_file}::{rest}"
        collected.append(norm_node)
        by_file[norm_file].append(norm_node)

    if not collected:
        raise RuntimeError("pytest --collect-only discovered 0 tests")

    return collected, dict(by_file)


def build_schedule(
    by_file: dict[str, list[str]], max_workers: int
) -> tuple[list[_WorkerJob], list[_WorkerJob]]:
    """Partition collected files into slot-weighted parallel jobs and serial-lane jobs."""
    serial_jobs: list[_WorkerJob] = []
    heavy_parallel: list[_WorkerJob] = []
    light_files: list[tuple[str, list[str]]] = []

    for fpath in sorted(by_file):
        node_ids = by_file[fpath]
        if not node_ids:
            continue
        base = Path(fpath).name
        if base in EXCLUSIVE_SERIAL_FILES:
            serial_jobs.append(
                _WorkerJob(
                    job_id=f"serial:{base}",
                    files=(fpath,),
                    weight=1,
                    lane="serial",
                    expected_tests=len(node_ids),
                    expected_node_ids=tuple(node_ids),
                )
            )
            continue
        weight = min(FILE_SLOT_WEIGHTS.get(base, 1), max_workers)
        if base in HEAVY_SOLO_FILES or weight > 1:
            heavy_parallel.append(
                _WorkerJob(
                    job_id=f"heavy:{base}",
                    files=(fpath,),
                    weight=weight,
                    lane="parallel",
                    expected_tests=len(node_ids),
                    expected_node_ids=tuple(node_ids),
                )
            )
        else:
            light_files.append((fpath, node_ids))

    # Run full-width jobs (weight == max_workers) first while the pool is empty so
    # they do not stall waiting to drain, then schedule all remaining heavy jobs in
    # true longest-processing-time (LPT) order.
    heavy_parallel.sort(
        key=lambda j: (
            -(1 if (max_workers > 1 and j.weight >= max_workers) else 0),
            -HEAVY_SOLO_HINTS.get(Path(j.files[0]).name, 0),
            -j.weight,
            -j.expected_tests,
            j.job_id,
        )
    )

    # Pack light weight-1 files into balanced buckets (avoiding excessive Python
    # startup overhead on large suites while preserving parallelism on small suites).
    light_jobs: list[_WorkerJob] = []
    if light_files:
        light_files.sort(key=lambda item: (-len(item[1]), item[0]))
        n_light = len(light_files)
        if n_light <= max_workers * 2:
            bucket_count = n_light
        else:
            bucket_count = max(max_workers * 2, min(18, n_light))
        bucket_files: list[list[str]] = [[] for _ in range(bucket_count)]
        bucket_nodes: list[list[str]] = [[] for _ in range(bucket_count)]
        bucket_sizes = [0] * bucket_count
        for fpath, node_ids in light_files:
            idx = min(range(bucket_count), key=lambda i: (bucket_sizes[i], i))
            bucket_files[idx].append(fpath)
            bucket_nodes[idx].extend(node_ids)
            bucket_sizes[idx] += len(node_ids)
        for idx in range(bucket_count):
            if not bucket_files[idx]:
                continue
            label = (
                Path(bucket_files[idx][0]).name
                if len(bucket_files[idx]) == 1
                else f"bucket_{idx:02d}({len(bucket_files[idx])}f)"
            )
            light_jobs.append(
                _WorkerJob(
                    job_id=f"light:{label}",
                    files=tuple(sorted(bucket_files[idx])),
                    weight=1,
                    lane="parallel",
                    expected_tests=len(bucket_nodes[idx]),
                    expected_node_ids=tuple(bucket_nodes[idx]),
                )
            )
        light_jobs.sort(key=lambda j: (-j.expected_tests, j.job_id))

    return [*heavy_parallel, *light_jobs], serial_jobs


def _launch_contained_pytest_worker(
    job: _WorkerJob,
    run_tmp: Path,
    cwd: Path,
    extra_pytest_args: list[str],
) -> None:
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in job.job_id)
    work_dir = run_tmp / f"job_{safe_name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    basetemp = work_dir / "basetemp"
    cache_dir = work_dir / "cache"
    junit_path = work_dir / "junit.xml"
    stdout_path = work_dir / "stdout.log"
    stderr_path = work_dir / "stderr.log"

    pytest_args = [
        "-q",
        "-rs",
        "--basetemp",
        str(basetemp),
        "-o",
        f"cache_dir={cache_dir}",
        "-o",
        "junit_family=legacy",
        f"--junitxml={junit_path}",
        *extra_pytest_args,
        *job.files,
    ]

    job.work_dir = work_dir
    job.junit_path = junit_path
    job.stdout_path = stdout_path
    job.stderr_path = stderr_path
    job.started_mono = time.monotonic()

    env = _worker_env()
    with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
        if os.name == "nt":
            gate_path = work_dir / "contained.ready"
            abort_path = work_dir / "abort.flag"
            cmd = [
                sys.executable,
                "-c",
                _WINDOWS_GATE_BOOTSTRAP,
                str(gate_path),
                str(abort_path),
                *pytest_args,
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=out_f,
                stderr=err_f,
            )
            try:
                handle = _contain_worker_process(proc.pid)
                assert isinstance(handle, _WindowsJobContainment)
            except Exception:
                try:
                    abort_path.write_text("abort", encoding="utf-8")
                except OSError:
                    pass
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
                raise
            gate_path.write_text("ready", encoding="utf-8")
        else:
            # On POSIX, start_new_session=True sets proc.pid as the new process-group
            # leader prior to exec, so _contain_worker_process's pgid.txt handshake
            # (intended for persistent worker_entry loops) is bypassed cleanly.
            cmd = [sys.executable, "-m", "pytest", *pytest_args]
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            handle = _PosixGroupContainment(proc.pid)

    job.proc = proc
    job.containment = handle


def _terminate_job(job: _WorkerJob) -> None:
    if job.containment is not None:
        job.containment.terminate_tree()
    if job.proc is not None and job.proc.poll() is None:
        try:
            job.proc.kill()
        except OSError:
            pass
    if job.proc is not None:
        try:
            job.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def _close_containment_after_exit(job: _WorkerJob) -> None:
    # Even after a normal worker exit, closing the handle ensures no stray
    # grandchild processes survive and releases the Win32 Job Object handle.
    if job.containment is not None:
        job.containment.terminate_tree()
        job.containment = None


def _reconstruct_node_id(
    tc: ET.Element, expected_by_file: dict[str, set[str]], cwd: Path
) -> str:
    raw_file = tc.attrib.get("file", "")
    classname = tc.attrib.get("classname", "")
    name = tc.attrib.get("name", "")
    norm_file = _normalize_file_key(raw_file, cwd) if raw_file else ""
    candidates: list[str] = []
    if norm_file:
        stem = Path(norm_file).stem
        class_part = ""
        marker = f".{stem}."
        if marker in classname:
            class_part = classname.split(marker, 1)[1].replace(".", "::")
        elif classname.startswith(f"{stem}."):
            class_part = classname[len(stem) + 1 :].replace(".", "::")
        if class_part:
            candidates.append(f"{norm_file}::{class_part}::{name}")
        candidates.append(f"{norm_file}::{name}")
    for cand in candidates:
        if norm_file in expected_by_file and cand in expected_by_file[norm_file]:
            return cand
    # Fallback matching when junit file path is relative to an external tmp_path.
    if raw_file:
        raw_base = Path(raw_file).name
        for exp_file, exp_set in expected_by_file.items():
            if Path(exp_file).name != raw_base:
                continue
            stem = Path(exp_file).stem
            class_part = ""
            marker = f".{stem}."
            if marker in classname:
                class_part = classname.split(marker, 1)[1].replace(".", "::")
            elif classname.startswith(f"{stem}."):
                class_part = classname[len(stem) + 1 :].replace(".", "::")
            if class_part:
                cand = f"{exp_file}::{class_part}::{name}"
                if cand in exp_set:
                    return cand
            cand = f"{exp_file}::{name}"
            if cand in exp_set:
                return cand
    return candidates[0] if candidates else f"{classname}::{name}"


def _parse_job_junit(job: _WorkerJob, cwd: Path) -> None:
    if job.junit_path is None or not job.junit_path.is_file():
        if job.error_message is None:
            job.error_message = "missing junit.xml (worker crashed or aborted)"
        return
    try:
        root = ET.parse(job.junit_path).getroot()
    except ET.ParseError as exc:
        job.error_message = f"corrupt junit.xml: {exc}"
        return

    expected_by_file: dict[str, set[str]] = defaultdict(set)
    for nid in job.expected_node_ids:
        expected_by_file[nid.split("::", 1)[0]].add(nid)

    seen: list[str] = []
    passed = 0
    failed = 0
    errors = 0
    skipped: list[dict[str, str]] = []
    for tc in root.iter("testcase"):
        node_id = _reconstruct_node_id(tc, expected_by_file, cwd)
        seen.append(node_id)
        fail_el = tc.find("failure")
        err_el = tc.find("error")
        skip_el = tc.find("skipped")
        if err_el is not None:
            errors += 1
        elif fail_el is not None:
            failed += 1
        elif skip_el is not None:
            skipped.append(
                {
                    "node_id": node_id,
                    "reason": skip_el.attrib.get("message", "") or (skip_el.text or "").strip(),
                }
            )
        else:
            passed += 1

    job.executed_node_ids = seen
    job.passed_count = passed
    job.failed_count = failed
    job.error_count = errors
    job.skipped_tests = skipped


def _run_job_batch(
    jobs: list[_WorkerJob],
    *,
    max_workers: int,
    worker_timeout: float,
    outer_deadline: float,
    run_tmp: Path,
    cwd: Path,
    extra_pytest_args: list[str],
    progress_interval: float,
) -> bool:
    """Run jobs respecting slot weights, child timeouts, and outer deadline.

    Returns True if outer timeout fired (aborting remaining jobs), else False.
    """
    pending = list(jobs)
    active: list[_WorkerJob] = []
    completed: list[_WorkerJob] = []
    total = len(jobs)
    last_progress = time.monotonic()
    outer_timed_out = False

    try:
        while pending or active:
            now = time.monotonic()
            if now >= outer_deadline:
                outer_timed_out = True
                print(
                    f"[outer-timeout] terminating {len(active)} active worker(s); "
                    f"{len(pending)} job(s) unstarted",
                    flush=True,
                )
                for job in active:
                    job.timed_out = True
                    job.error_message = "outer timeout exceeded"
                    _terminate_job(job)
                    job.elapsed_seconds = time.monotonic() - job.started_mono
                    job.returncode = job.proc.returncode if job.proc else -1
                    _close_containment_after_exit(job)
                    completed.append(job)
                active.clear()
                for job in pending:
                    job.error_message = "unstarted due to outer timeout"
                break

            # Launch as many pending jobs as slot capacity allows.
            used_slots = sum(j.weight for j in active)
            launched_any = True
            while pending and launched_any:
                launched_any = False
                for idx, cand in enumerate(pending):
                    if cand.weight <= max_workers - used_slots:
                        pending.pop(idx)
                        _launch_contained_pytest_worker(
                            cand, run_tmp, cwd, extra_pytest_args
                        )
                        active.append(cand)
                        used_slots += cand.weight
                        print(
                            f"[start] {cand.job_id} (tests={cand.expected_tests}, "
                            f"slots={cand.weight}, active_slots={used_slots}/{max_workers})",
                            flush=True,
                        )
                        launched_any = True
                        break

            # Poll active workers for completion or child timeout.
            still_active: list[_WorkerJob] = []
            now = time.monotonic()
            for job in active:
                assert job.proc is not None
                rc = job.proc.poll()
                if rc is not None:
                    job.returncode = rc
                    job.elapsed_seconds = now - job.started_mono
                    _close_containment_after_exit(job)
                    _parse_job_junit(job, cwd)
                    completed.append(job)
                    status = "PASS" if (rc == 0 and job.error_message is None) else "FAIL"
                    print(
                        f"[done {len(completed)}/{total}] {job.job_id}: {status} "
                        f"(rc={rc}, passed={job.passed_count}, failed={job.failed_count}, "
                        f"skipped={len(job.skipped_tests)}, {job.elapsed_seconds:.2f}s)",
                        flush=True,
                    )
                    if status != "PASS":
                        _print_failed_job_output(job)
                elif (now - job.started_mono) >= worker_timeout:
                    job.timed_out = True
                    job.error_message = f"worker timeout exceeded ({worker_timeout:.1f}s)"
                    _terminate_job(job)
                    job.elapsed_seconds = time.monotonic() - job.started_mono
                    job.returncode = job.proc.returncode if job.proc else -1
                    _close_containment_after_exit(job)
                    completed.append(job)
                    print(
                        f"[timeout {len(completed)}/{total}] {job.job_id}: "
                        f"killed after {job.elapsed_seconds:.2f}s",
                        flush=True,
                    )
                    _print_failed_job_output(job)
                else:
                    still_active.append(job)
            active = still_active

            if active and (now - last_progress) >= progress_interval:
                active_names = ", ".join(j.job_id for j in active)
                print(
                    f"[progress] completed={len(completed)}/{total} "
                    f"active={len(active)} ({active_names})",
                    flush=True,
                )
                last_progress = now

            if active:
                time.sleep(0.05)
    except KeyboardInterrupt:
        for job in active:
            job.error_message = "interrupted"
            _terminate_job(job)
            _close_containment_after_exit(job)
        raise

    return outer_timed_out


def _print_failed_job_output(job: _WorkerJob) -> None:
    for label, path in (("stdout", job.stdout_path), ("stderr", job.stderr_path)):
        if path is not None and path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                tail = "\n".join(text.splitlines()[-40:])
                print(f"--- {job.job_id} {label} ---\n{tail}\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    cpu_cap = min(6, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Slot-weighted stdlib-only parallel pytest runner with process containment."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["tests"],
        help="Test paths to collect and execute (default: tests).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=cpu_cap,
        help=f"Maximum concurrent worker slots (clamped to [1, {cpu_cap}], default: {cpu_cap}).",
    )
    parser.add_argument(
        "--worker-timeout",
        type=float,
        default=600.0,
        help="Per-worker timeout in seconds (default: 600.0).",
    )
    parser.add_argument(
        "--outer-timeout",
        type=float,
        default=2400.0,
        help="Overall run timeout in seconds (default: 2400.0).",
    )
    parser.add_argument(
        "--collect-timeout",
        type=float,
        default=60.0,
        help="Collection timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=15.0,
        help="Periodic progress report interval in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable summary JSON.",
    )
    parser.add_argument(
        "--pytest-arg",
        action="append",
        default=[],
        help="Extra argument forwarded to worker pytest invocations (repeatable).",
    )
    args = parser.parse_args(argv)

    if args.workers < 1:
        print("ERROR: --workers must be >= 1", file=sys.stderr)
        return 2
    if args.worker_timeout <= 0 or args.outer_timeout <= 0 or args.collect_timeout <= 0:
        print("ERROR: timeouts must be positive", file=sys.stderr)
        return 2

    max_workers = min(args.workers, cpu_cap)
    cwd = Path.cwd()
    run_start = time.monotonic()
    outer_deadline = run_start + args.outer_timeout

    try:
        collected_nodes, by_file = collect_tests(
            list(args.targets), cwd=cwd, timeout_seconds=args.collect_timeout
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    parallel_jobs, serial_jobs = build_schedule(by_file, max_workers=max_workers)
    all_jobs = [*parallel_jobs, *serial_jobs]
    print(
        f"[plan] collected={len(collected_nodes)} tests across {len(by_file)} files "
        f"-> {len(parallel_jobs)} parallel job(s) (max_workers={max_workers}) + "
        f"{len(serial_jobs)} exclusive serial job(s)",
        flush=True,
    )

    # Pre-warm optional Numba disk cache once in a short child process (keeping
    # this runner stdlib-only and avoiding redundant per-worker JIT compiles).
    # Skip warmup under tight supervision timeouts (<= 10s worker / <= 20s outer)
    # so synthetic timeout-cleanup tests never lose budget to JIT warmup.
    if args.worker_timeout > 10.0 and args.outer_timeout > 20.0:
        _warmup_timeout = min(60.0, max(5.0, outer_deadline - time.monotonic()))
        _warmup_code = (
            "import importlib.util, json; "
            "spec = importlib.util.find_spec('simulation.physics._numba_kernels'); "
            "print(json.dumps("
            "__import__('simulation.physics._numba_kernels', fromlist=['warmup_numba_kernels']).warmup_numba_kernels()"
            " if spec is not None else {'effective_physics_backend': 'python', 'effective_cppn_backend': 'python'}))"
        )
        _wp = subprocess.run(
            [sys.executable, "-c", _warmup_code],
            cwd=cwd,
            env=_worker_env(),
            capture_output=True,
            text=True,
            timeout=_warmup_timeout,
            check=False,
        )
        if _wp.returncode != 0:
            detail = (_wp.stdout + "\n" + _wp.stderr).strip()
            print(f"ERROR: Numba warmup failed (rc={_wp.returncode}):\n{detail}", file=sys.stderr)
            return 1
        try:
            _w_prov = json.loads(_wp.stdout.strip().splitlines()[-1])
            print(
                f"[backend] physics={_w_prov.get('effective_physics_backend')} "
                f"cppn={_w_prov.get('effective_cppn_backend')} "
                f"warmup={float(_w_prov.get('warmup_seconds', 0.0)):.2f}s",
                flush=True,
            )
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="pytest_parallel_run_") as td:
        run_tmp = Path(td)
        outer_timed_out = False
        if parallel_jobs:
            outer_timed_out = _run_job_batch(
                parallel_jobs,
                max_workers=max_workers,
                worker_timeout=args.worker_timeout,
                outer_deadline=outer_deadline,
                run_tmp=run_tmp,
                cwd=cwd,
                extra_pytest_args=list(args.pytest_arg),
                progress_interval=args.progress_interval,
            )
        if serial_jobs and not outer_timed_out:
            print("[lane] entering exclusive serial lane", flush=True)
            outer_timed_out = _run_job_batch(
                serial_jobs,
                max_workers=1,
                worker_timeout=args.worker_timeout,
                outer_deadline=outer_deadline,
                run_tmp=run_tmp,
                cwd=cwd,
                extra_pytest_args=list(args.pytest_arg),
                progress_interval=args.progress_interval,
            )

    elapsed = time.monotonic() - run_start
    executed_nodes: list[str] = []
    passed_count = 0
    failed_count = 0
    error_count = 0
    skipped_tests: list[dict[str, str]] = []
    job_failures: list[str] = []

    for job in all_jobs:
        executed_nodes.extend(job.executed_node_ids)
        passed_count += job.passed_count
        failed_count += job.failed_count
        error_count += job.error_count
        skipped_tests.extend(job.skipped_tests)
        if job.returncode != 0 or job.timed_out or job.error_message is not None:
            job_failures.append(
                f"{job.job_id} (rc={job.returncode}, timed_out={job.timed_out}, err={job.error_message})"
            )

    collected_set = set(collected_nodes)
    executed_set = set(executed_nodes)
    missing_nodes = sorted(collected_set - executed_set)
    extra_nodes = sorted(executed_set - collected_set)
    count_mismatch = len(executed_nodes) != len(collected_nodes) or bool(missing_nodes)

    ok = (
        not outer_timed_out
        and not job_failures
        and failed_count == 0
        and error_count == 0
        and not count_mismatch
    )

    print(
        f"\n[summary] status={'PASS' if ok else 'FAIL'} elapsed={elapsed:.2f}s "
        f"collected={len(collected_nodes)} executed={len(executed_nodes)} "
        f"passed={passed_count} failed={failed_count} errors={error_count} "
        f"skipped={len(skipped_tests)}",
        flush=True,
    )
    if skipped_tests:
        print("[skipped tests]", flush=True)
        for item in skipped_tests:
            print(f"  - {item['node_id']}: {item['reason']}", flush=True)
    if job_failures:
        print("[failed jobs]", flush=True)
        for msg in job_failures:
            print(f"  - {msg}", flush=True)
    if count_mismatch:
        print(
            f"[count mismatch] collected={len(collected_nodes)} vs executed={len(executed_nodes)} "
            f"(missing={len(missing_nodes)}, extra={len(extra_nodes)})",
            flush=True,
        )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "status": "pass" if ok else "fail",
            "elapsed_seconds": elapsed,
            "max_workers": max_workers,
            "collected_count": len(collected_nodes),
            "executed_count": len(executed_nodes),
            "passed_count": passed_count,
            "failed_count": failed_count,
            "error_count": error_count,
            "skipped_count": len(skipped_tests),
            "skipped_tests": skipped_tests,
            "collected_node_ids": collected_nodes,
            "executed_node_ids": executed_nodes,
            "missing_node_ids": missing_nodes,
            "extra_node_ids": extra_nodes,
            "outer_timed_out": outer_timed_out,
            "failed_jobs": job_failures,
            "jobs": [
                {
                    "job_id": j.job_id,
                    "lane": j.lane,
                    "weight": j.weight,
                    "files": list(j.files),
                    "expected_tests": j.expected_tests,
                    "executed_tests": len(j.executed_node_ids),
                    "passed": j.passed_count,
                    "failed": j.failed_count,
                    "errors": j.error_count,
                    "skipped": len(j.skipped_tests),
                    "returncode": j.returncode,
                    "timed_out": j.timed_out,
                    "error_message": j.error_message,
                    "elapsed_seconds": j.elapsed_seconds,
                }
                for j in all_jobs
            ],
        }
        args.summary_json.write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
