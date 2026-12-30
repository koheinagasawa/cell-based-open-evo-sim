"""Bounded trial-level process supervisor with Windows Job Object containment.

When ``max_workers == 1``, trials execute inline in the caller's process with
zero process-spawning overhead. When ``max_workers > 1``, a bounded pool of
persistent ``spawn`` workers executes trials via atomic file-based IPC while
the parent exclusively owns ``suite.json`` updates and hard wall-clock cleanup.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from dataclasses import dataclass, replace
import importlib
import importlib.util
import io
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import time

from experiments.cppn_diagnostic import runner as cppn_runner

os.environ.setdefault("MPLBACKEND", "Agg")


class WorkerTrialError(RuntimeError):
    """Propagates a non-timeout worker failure while preserving its exception class name."""

    def __init__(self, remote_exc_type: str, message: str) -> None:
        super().__init__(message)
        self.remote_exc_type = remote_exc_type


class WorkerTimeoutError(TimeoutError):
    """Propagates a worker timeout while preserving its original exception class name."""

    def __init__(self, remote_exc_type: str, message: str) -> None:
        super().__init__(message)
        self.remote_exc_type = remote_exc_type


def failure_exception_name(exc: BaseException) -> str:
    return str(getattr(exc, "remote_exc_type", type(exc).__name__))


@dataclass(frozen=True)
class SuiteTrialTask:
    label: str
    out_dir: Path
    config: object
    template_trial_timeout: float


class _ContainmentHandle:
    """OS-specific handle that terminates a worker and all its descendants."""

    def terminate_tree(self) -> None:
        raise NotImplementedError


class _WindowsJobContainment(_ContainmentHandle):
    def __init__(self, job_handle: int) -> None:
        self._job_handle = int(job_handle)
        self._closed = False

    def terminate_tree(self) -> None:
        if self._closed or not self._job_handle:
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle(ctypes.c_void_p(self._job_handle))
        self._closed = True
        self._job_handle = 0


class _PosixGroupContainment(_ContainmentHandle):
    def __init__(self, pgid: int) -> None:
        self._pgid = int(pgid)

    def terminate_tree(self) -> None:
        if self._pgid <= 0:
            return
        try:
            os.killpg(self._pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            pass


if os.name == "nt":
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JobBasicLimitInfo(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JobExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobBasicLimitInfo),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def _contain_worker_process(pid: int, slot_dir: Path | None = None) -> _ContainmentHandle:
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            err = ctypes.get_last_error()
            raise RuntimeError(f"CreateJobObjectW failed (winerr={err})")

        info = _JobExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_info = kernel32.SetInformationJobObject(
            wintypes.HANDLE(job),
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok_info:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(wintypes.HANDLE(job))
            raise RuntimeError(f"SetInformationJobObject failed (winerr={err})")

        proc_handle = kernel32.OpenProcess(
            0x0100 | 0x0001,  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
            False,
            int(pid),
        )
        if not proc_handle:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(wintypes.HANDLE(job))
            raise RuntimeError(f"OpenProcess({pid}) failed (winerr={err})")
        try:
            ok_assign = kernel32.AssignProcessToJobObject(
                wintypes.HANDLE(job), wintypes.HANDLE(proc_handle)
            )
            if not ok_assign:
                err = ctypes.get_last_error()
                kernel32.CloseHandle(wintypes.HANDLE(job))
                raise RuntimeError(f"AssignProcessToJobObject({pid}) failed (winerr={err})")
        finally:
            kernel32.CloseHandle(wintypes.HANDLE(proc_handle))
        return _WindowsJobContainment(int(job))

    if slot_dir is not None:
        pgid_file = slot_dir / "pgid.txt"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pgid_file.exists():
            time.sleep(0.01)
        if pgid_file.exists():
            return _PosixGroupContainment(int(pgid_file.read_text(encoding="utf-8").strip()))
    raise RuntimeError(f"POSIX process-group containment handshake failed for pid {pid}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    for attempt in range(25):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(0.005)


def _safe_read_bytes(path: Path) -> bytes:
    for attempt in range(25):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(0.005)
    raise RuntimeError(f"unreachable read loop for {path}")


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    _atomic_write_bytes(path, json.dumps(payload).encode("utf-8"))


class _MainRemappingUnpickler(pickle.Unpickler):
    """Redirects __main__ classes pickled in a CLI parent to the loaded target module."""

    def __init__(self, file_obj: io.BytesIO, target_mod: object) -> None:
        super().__init__(file_obj)
        self._target_mod = target_mod

    def find_class(self, module: str, name: str) -> object:
        if module == "__main__" and hasattr(self._target_mod, name):
            return getattr(self._target_mod, name)
        return super().find_class(module, name)


def _resolve_worker_module(mod_name: str, main_file: str | None) -> object:
    if mod_name == "__main__" and main_file:
        repo_root = Path(__file__).resolve().parents[2]
        try:
            rel = Path(main_file).resolve().relative_to(repo_root)
            if rel.suffix == ".py":
                dotted = ".".join(rel.with_suffix("").parts)
                return importlib.import_module(dotted)
        except (ValueError, ImportError):
            pass
        spec = importlib.util.spec_from_file_location("_evo_worker_main", main_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load worker main file: {main_file}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_evo_worker_main"] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(mod_name)


def _worker_entry(slot_dir_str: str) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    slot_dir = Path(slot_dir_str)
    if os.name != "nt":
        os.setsid()
        _atomic_write_bytes(slot_dir / "pgid.txt", str(os.getpgrp()).encode("utf-8"))

    ready_path = slot_dir / "contained.ready"
    abort_path = slot_dir / "abort.flag"
    gate_deadline = time.monotonic() + 15.0
    while not ready_path.exists():
        if abort_path.exists() or time.monotonic() >= gate_deadline:
            os._exit(3)
        time.sleep(0.005)

    mod_cache: dict[tuple[str, str], object] = {}
    seq = 0
    while True:
        req_path = slot_dir / f"req_{seq}.json"
        if not req_path.exists():
            if abort_path.exists():
                return
            time.sleep(0.01)
            continue

        res_path = slot_dir / f"res_{seq}.json"
        cfg_path = slot_dir / f"req_{seq}.cfg.pkl"
        try:
            envelope = json.loads(_safe_read_bytes(req_path).decode("utf-8"))
            try:
                req_path.unlink()
            except OSError:
                pass

            cmd = envelope.get("cmd")
            if cmd == "stop":
                _atomic_write_json(res_path, {"status": "stopped"})
                return

            mod_name = str(envelope["module"])
            fn_name = str(envelope["func"])
            main_file = envelope.get("main_file")
            key = (mod_name, str(main_file))
            if key not in mod_cache:
                mod_cache[key] = _resolve_worker_module(
                    mod_name, str(main_file) if main_file else None
                )
            mod = mod_cache[key]
            fn: Callable[[object, Path], object] = getattr(mod, fn_name)

            cfg_bytes = _safe_read_bytes(cfg_path)
            try:
                cfg_path.unlink()
            except OSError:
                pass
            cfg_obj = _MainRemappingUnpickler(io.BytesIO(cfg_bytes), mod).load()

            fn(cfg_obj, Path(str(envelope["out_dir"])))
        except BaseException as exc:  # noqa: BLE001 — propagate structured worker failure to parent
            _atomic_write_json(
                res_path,
                {
                    "status": "error",
                    "exc_type": type(exc).__name__,
                    "is_timeout": isinstance(
                        exc, (TimeoutError, subprocess.TimeoutExpired)
                    ),
                    "message": str(exc),
                },
            )
            return
        else:
            _atomic_write_json(res_path, {"status": "ok"})
            seq += 1


@dataclass
class _WorkerSlot:
    slot_id: int
    slot_dir: Path
    process: subprocess.Popen[bytes]
    containment: _ContainmentHandle
    seq: int = 0
    active_task: SuiteTrialTask | None = None
    started_mono: float = 0.0
    hard_deadline_mono: float = 0.0


def _call_contained(pid: int, slot_dir: Path) -> _ContainmentHandle:
    try:
        return _contain_worker_process(pid, slot_dir)
    except TypeError:
        # Support 1-arg test monkeypatches: _contain_worker_process(pid)
        return _contain_worker_process(pid)  # type: ignore[call-arg]


def _update_active_manifest(
    manifest: dict[str, object],
    manifest_path: Path,
    active_labels: list[str],
    suite_started_perf: float,
) -> None:
    ordered = sorted(active_labels)
    manifest["active_trials"] = ordered
    manifest["active_trial"] = ordered[0] if len(ordered) == 1 else None
    manifest["elapsed_seconds"] = time.perf_counter() - suite_started_perf
    cppn_runner._write_json(manifest_path, manifest)


def _collect_backend_provenance(*, warmup: bool = False) -> dict[str, object] | None:
    """Lazily inspect (and optionally warm up) optional Numba kernels.

    Uses a function-local import guarded by find_spec so older baseline revisions
    (e.g. c6b8c27 extracted via git archive) without ``_numba_kernels`` never fail
    to import ``parallel_trials``.
    """
    if importlib.util.find_spec("simulation.physics._numba_kernels") is None:
        return None
    from simulation.physics import _numba_kernels  # noqa: PLC0415

    if warmup:
        return _numba_kernels.warmup_numba_kernels()
    return _numba_kernels.get_backend_provenance()


def run_suite_trials(
    *,
    tasks: Sequence[SuiteTrialTask],
    worker_module: str,
    worker_func: str,
    manifest: dict[str, object],
    manifest_path: Path,
    suite_started_perf: float,
    suite_timeout_seconds: float,
    max_workers: int = 1,
    inline_callable: Callable[[object, Path], object] | None = None,
    hard_kill_grace_seconds: float = 2.0,
) -> None:
    """Execute ``tasks`` inline (``max_workers == 1``) or across contained persistent workers."""
    if (
        not isinstance(max_workers, Integral)
        or isinstance(max_workers, bool)
        or int(max_workers) < 1
    ):
        raise ValueError("max_workers must be an integer >= 1")
    workers = int(max_workers)
    if (
        not isinstance(suite_timeout_seconds, Real)
        or isinstance(suite_timeout_seconds, bool)
        or not math.isfinite(float(suite_timeout_seconds))
        or float(suite_timeout_seconds) <= 0.0
    ):
        raise ValueError("suite_timeout_seconds must be positive and finite")

    total_trials = len(tasks)
    manifest["max_workers"] = workers
    manifest["active_trials"] = []
    manifest["active_trial"] = None
    backend_prov = _collect_backend_provenance(warmup=False)
    if backend_prov is not None:
        manifest["backend_provenance"] = backend_prov
    if total_trials == 0:
        cppn_runner._write_json(manifest_path, manifest)
        return

    elapsed_already = max(0.0, time.perf_counter() - suite_started_perf)
    remaining_initial = float(suite_timeout_seconds) - elapsed_already
    if remaining_initial <= 0.0:
        manifest["status"] = "failed"
        manifest["elapsed_seconds"] = elapsed_already
        manifest["failure"] = {
            "exception": "TimeoutError",
            "message": "suite wall-clock timeout exceeded before trials started",
        }
        cppn_runner._write_json(manifest_path, manifest)
        raise TimeoutError("suite wall-clock timeout exceeded before trials started")

    suite_deadline_perf = suite_started_perf + float(suite_timeout_seconds)
    suite_deadline_mono = time.monotonic() + remaining_initial

    if workers == 1:
        if inline_callable is None:
            mod = importlib.import_module(worker_module)
            inline_callable = getattr(mod, worker_func)
        completed = int(manifest.get("completed_trials", 0))  # type: ignore[arg-type]
        try:
            for task in tasks:
                rem_suite = cppn_runner._remaining(suite_deadline_perf)
                eff_timeout = min(float(task.template_trial_timeout), rem_suite)
                cfg = (
                    replace(task.config, trial_timeout_seconds=eff_timeout)  # type: ignore[type-var]
                    if hasattr(task.config, "trial_timeout_seconds")
                    else task.config
                )
                _update_active_manifest(
                    manifest, manifest_path, [task.label], suite_started_perf
                )
                t0 = time.perf_counter()
                inline_callable(cfg, task.out_dir)
                dt = time.perf_counter() - t0
                completed += 1
                manifest["completed_trials"] = completed
                _update_active_manifest(manifest, manifest_path, [], suite_started_perf)
                print(
                    f"[{completed}/{total_trials}] {task.label} completed in {dt:.2f}s",
                    flush=True,
                )
        except BaseException as exc:
            manifest["active_trial"] = None
            manifest["active_trials"] = []
            manifest["status"] = "failed"
            manifest["elapsed_seconds"] = time.perf_counter() - suite_started_perf
            manifest["failure"] = {
                "exception": failure_exception_name(exc),
                "message": str(exc),
            }
            cppn_runner._write_json(manifest_path, manifest)
            raise
        return

    pool_size = min(workers, total_trials)
    # Warm up Numba disk cache once in parent before spawning workers so child
    # processes load cached machine code without redundant per-worker compiles.
    # Skip warmup under tight supervision timeouts (<= 10s) to avoid consuming
    # the test/suite budget before workers can start.
    min_trial_timeout = min(float(t.template_trial_timeout) for t in tasks)
    if remaining_initial > 10.0 and min_trial_timeout > 10.0:
        warmed_prov = _collect_backend_provenance(warmup=True)
        if warmed_prov is not None:
            manifest["backend_provenance"] = warmed_prov
    slots: list[_WorkerSlot] = []
    completed = int(manifest.get("completed_trials", 0))  # type: ignore[arg-type]
    next_idx = 0
    main_mod = sys.modules.get("__main__")
    main_spec = getattr(main_mod, "__spec__", None)
    canonical_module = (
        str(main_spec.name)
        if worker_module == "__main__" and main_spec is not None and main_spec.name
        else worker_module
    )
    main_file = (
        getattr(main_mod, "__file__", None) if canonical_module == "__main__" else None
    )
    repo_root = str(Path(__file__).resolve().parents[2])

    with tempfile.TemporaryDirectory(prefix="evo_sim_workers_") as ipc_root_str:
        ipc_root = Path(ipc_root_str)
        try:
            for slot_id in range(pool_size):
                if time.monotonic() >= suite_deadline_mono:
                    raise TimeoutError("suite wall-clock timeout exceeded during worker startup")
                slot_dir = ipc_root / f"slot_{slot_id}"
                slot_dir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env.setdefault("MPLBACKEND", "Agg")
                env.setdefault("OMP_NUM_THREADS", "1")
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                env.setdefault("MKL_NUM_THREADS", "1")
                env.setdefault("NUMEXPR_NUM_THREADS", "1")
                existing_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = (
                    f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
                )
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "experiments.body_observation.parallel_trials",
                        "--worker-slot-dir",
                        str(slot_dir),
                    ],
                    cwd=repo_root,
                    env=env,
                )
                try:
                    containment = _call_contained(proc.pid, slot_dir)
                except BaseException:
                    _atomic_write_bytes(slot_dir / "abort.flag", b"1")
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                    raise
                slots.append(
                    _WorkerSlot(
                        slot_id=slot_id,
                        slot_dir=slot_dir,
                        process=proc,
                        containment=containment,
                    )
                )
                _atomic_write_bytes(slot_dir / "contained.ready", b"1")

            while completed < total_trials:
                now_mono = time.monotonic()
                if now_mono >= suite_deadline_mono:
                    raise TimeoutError("suite wall-clock timeout exceeded")

                # Dispatch waiting tasks to any idle slots
                dispatched_any = False
                for slot in slots:
                    if slot.active_task is None and next_idx < total_trials:
                        now_mono = time.monotonic()
                        rem_suite = suite_deadline_mono - now_mono
                        if rem_suite <= 0.0:
                            raise TimeoutError("suite wall-clock timeout exceeded")
                        task = tasks[next_idx]
                        next_idx += 1
                        eff_timeout = min(float(task.template_trial_timeout), rem_suite)
                        cfg = (
                            replace(task.config, trial_timeout_seconds=eff_timeout)  # type: ignore[type-var]
                            if hasattr(task.config, "trial_timeout_seconds")
                            else task.config
                        )
                        _atomic_write_bytes(
                            slot.slot_dir / f"req_{slot.seq}.cfg.pkl",
                            pickle.dumps(cfg, protocol=pickle.HIGHEST_PROTOCOL),
                        )
                        _atomic_write_json(
                            slot.slot_dir / f"req_{slot.seq}.json",
                            {
                                "cmd": "run",
                                "module": canonical_module,
                                "func": worker_func,
                                "main_file": main_file,
                                "out_dir": str(task.out_dir),
                            },
                        )
                        slot.active_task = task
                        slot.started_mono = now_mono
                        slot.hard_deadline_mono = min(
                            suite_deadline_mono + 0.05,
                            now_mono + eff_timeout + float(hard_kill_grace_seconds),
                        )
                        dispatched_any = True

                if dispatched_any:
                    _update_active_manifest(
                        manifest,
                        manifest_path,
                        [s.active_task.label for s in slots if s.active_task is not None],
                        suite_started_perf,
                    )

                # Poll in-flight slots
                progressed = False
                now_mono = time.monotonic()
                for slot in slots:
                    task = slot.active_task
                    if task is None:
                        continue
                    res_path = slot.slot_dir / f"res_{slot.seq}.json"
                    if res_path.exists():
                        res = json.loads(_safe_read_bytes(res_path).decode("utf-8"))
                        try:
                            res_path.unlink()
                        except OSError:
                            pass
                        if res.get("status") != "ok":
                            exc_name = str(res.get("exc_type") or "RuntimeError")
                            msg = f"{task.label}: {exc_name}: {res.get('message')}"
                            if res.get("is_timeout"):
                                raise WorkerTimeoutError(exc_name, msg)
                            raise WorkerTrialError(exc_name, msg)
                        dt = time.monotonic() - slot.started_mono
                        slot.seq += 1
                        slot.active_task = None
                        completed += 1
                        manifest["completed_trials"] = completed
                        _update_active_manifest(
                            manifest,
                            manifest_path,
                            [s.active_task.label for s in slots if s.active_task is not None],
                            suite_started_perf,
                        )
                        print(
                            f"[{completed}/{total_trials}] {task.label} completed in {dt:.2f}s",
                            flush=True,
                        )
                        progressed = True
                        continue

                    if slot.process.poll() is not None:
                        if res_path.exists():
                            continue
                        raise RuntimeError(
                            f"worker {slot.process.pid} exited unexpectedly "
                            f"(exitcode={slot.process.returncode}) during {task.label}"
                        )

                    if now_mono >= slot.hard_deadline_mono:
                        raise TimeoutError(
                            f"trial {task.label} exceeded hard timeout"
                        )

                if not progressed and completed < total_trials:
                    time.sleep(0.02)

            # Request clean stop on idle workers
            for slot in slots:
                _atomic_write_json(
                    slot.slot_dir / f"req_{slot.seq}.json",
                    {"cmd": "stop"},
                )
            grace_end = time.monotonic() + 1.0
            for slot in slots:
                rem = max(0.01, grace_end - time.monotonic())
                try:
                    slot.process.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    pass

        except BaseException as exc:
            # Hard-terminate all active worker trees immediately BEFORE waiting
            for slot in slots:
                slot.containment.terminate_tree()
                if slot.process.poll() is None:
                    slot.process.kill()
            join_deadline = time.monotonic() + 2.0
            for slot in slots:
                rem = max(0.01, join_deadline - time.monotonic())
                try:
                    slot.process.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    pass

            manifest["active_trial"] = None
            manifest["active_trials"] = []
            manifest["status"] = "failed"
            manifest["elapsed_seconds"] = time.perf_counter() - suite_started_perf
            manifest["failure"] = {
                "exception": failure_exception_name(exc),
                "message": str(exc),
            }
            cppn_runner._write_json(manifest_path, manifest)
            raise
        finally:
            for slot in slots:
                slot.containment.terminate_tree()
                if slot.process.poll() is None:
                    slot.process.kill()
            cleanup_deadline = time.monotonic() + 1.0
            for slot in slots:
                if slot.process.poll() is None:
                    try:
                        slot.process.wait(timeout=max(0.01, cleanup_deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        pass


def _cli_main(argv: Sequence[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-slot-dir", type=str, required=True)
    args = parser.parse_args(argv)
    _worker_entry(args.worker_slot_dir)


if __name__ == "__main__":
    _cli_main()
