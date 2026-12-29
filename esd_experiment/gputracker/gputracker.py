#!/usr/bin/python
#!/usr/bin/python3

# This script assume exclusive usage of the GPUs. 
# If you have limited usage of GPUs, you can limit the range of gpu indices you are using.

from collections import deque
from dataclasses import replace
from itertools import islice
from typing import Optional
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time

import gpustat
import psutil
from zoo.progress import Progress

from .supervision import (
    WorkerJob,
    WorkerRecord,
    WorkerStateTracker,
    heartbeat_is_stale,
    heartbeat_stage_is_stale,
    safe_worker_name,
)

AVAILABLE_GPUS = [0, 1, 2, 3, 4, 5, 6, 7]
MAX_NCHECK = 2             # consecutive idle checks, five seconds apart
GPU_MEMORY_THRESHOLD = 500 # MB?
STALE_PROCESS_ACTIONS = {"log", "terminate"}


def cpu_thread_budget(value):
    if value != "auto":
        return int(value)
    try:
        physical = len(gpustat.GPUStatCollection.new_query().gpus)
    except Exception:
        physical = 1
    return max(1, (os.cpu_count() or 1) // max(1, physical))


class GPUDispatcher:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(GPUDispatcher, cls).__new__(cls)
        return cls._instance

    def __init__(self, config_path="gpu_config.json"):
        if hasattr(self, "initialized") and self.initialized: return
        self.config_path = config_path
        self.lock = threading.Lock()

        # State Flags
        self.shutdown_event = threading.Event() # Hard stop
        self.drain_event = threading.Event()   # Graceful stop
        self.reload_event = threading.Event()
        self.error = None
        self.stop_started_at = None
        self.occupied_gpus = set()  # Track GPU usage

        # Default Config
        self.config = {
            "available_gpus": AVAILABLE_GPUS,
            "max_checks": MAX_NCHECK,
            "memory_threshold_mb": GPU_MEMORY_THRESHOLD,
            "max_concurrent_jobs": None,
            "stale_process_action": "log",
            "heartbeat_timeout_seconds": 3600,
            "stage_timeout_seconds": {
                "load": 7200,
                "analyze": 28800,
                "save": 1800,
                "default": 14400,
            },
            "termination_grace_seconds": 60,
            "cpu_threads_per_gpu": "auto",
            "max_worker_ram_gib": 16,
            "max_worker_cache_gib": 12,
        }
        if not self.load_config():
            raise ValueError(f"Cannot load initial GPU configuration: {self.config_path}")
        self.initialized = True

    def _normalize_stage_timeouts(self, value) -> dict[str, int]:
        if value is None:
            return {}
        if isinstance(value, (int, float, str)):
            try:
                return {"default": max(0, int(value))}
            except (TypeError, ValueError):
                logging.error("Invalid stage_timeout_seconds %r; disabling stage timeouts", value)
                return {}
        if not isinstance(value, dict):
            logging.error("Invalid stage_timeout_seconds %r; disabling stage timeouts", value)
            return {}
        normalized = {}
        for stage, seconds in value.items():
            stage_name = str(stage).strip()
            if not stage_name:
                continue
            try:
                normalized[stage_name] = max(0, int(seconds))
            except (TypeError, ValueError):
                logging.error("Invalid timeout for stage %r: %r; ignoring", stage, seconds)
        return normalized

    def _normalize_config(self, raw_config: dict) -> dict:
        merged_config = dict(self.config)
        merged_config.update(raw_config)
        merged_config["available_gpus"] = [int(x) for x in merged_config["available_gpus"]]
        gpus = merged_config["available_gpus"]
        if any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError("available_gpus must contain distinct nonnegative GPU indices")
        merged_config["max_checks"] = int(merged_config["max_checks"])
        if merged_config["max_checks"] < 1:
            raise ValueError("max_checks must be >= 1")
        merged_config["memory_threshold_mb"] = int(merged_config["memory_threshold_mb"])
        if merged_config["memory_threshold_mb"] < 1:
            raise ValueError("memory_threshold_mb must be >= 1")
        if merged_config.get("max_concurrent_jobs") is not None:
            merged_config["max_concurrent_jobs"] = int(merged_config["max_concurrent_jobs"])
            if merged_config["max_concurrent_jobs"] < 1:
                raise ValueError("max_concurrent_jobs must be >= 1")
        action = str(merged_config.get("stale_process_action", "log")).strip().lower()
        if action not in STALE_PROCESS_ACTIONS:
            logging.error("Invalid stale_process_action %r; using 'log'", action)
            action = "log"
        merged_config["stale_process_action"] = action
        merged_config["heartbeat_timeout_seconds"] = max(0, int(merged_config.get("heartbeat_timeout_seconds", 3600)))
        merged_config["stage_timeout_seconds"] = self._normalize_stage_timeouts(merged_config.get("stage_timeout_seconds", {}))
        merged_config["termination_grace_seconds"] = max(1, int(merged_config.get("termination_grace_seconds", 60)))
        for key in ("max_worker_ram_gib", "max_worker_cache_gib"):
            limit = float(merged_config.get(key, 0))
            if not math.isfinite(limit) or limit < 0:
                raise ValueError(f"{key} must be finite and >= 0")
            merged_config[key] = limit
        budget = merged_config.get("cpu_threads_per_gpu", "auto")
        if budget != "auto":
            if isinstance(budget, bool) or not isinstance(budget, (int, str)) or int(budget) < 0:
                raise ValueError("cpu_threads_per_gpu must be auto or a nonnegative integer")
            budget = int(budget)
        merged_config["cpu_threads_per_gpu"] = budget
        return merged_config

    def load_config(self):
        """Reloads configuration from JSON file"""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r", encoding="utf-8") as f:
                    new_config = json.load(f)
                merged_config = self._normalize_config(new_config)
                with self.lock:
                    self.config = merged_config
                logging.info(f"Configuration reloaded: GPUs {self.config['available_gpus']}")
                return True
            else:
                logging.error(f"Config file {self.config_path} not found")
        except Exception as e:
            logging.error(f"Failed to load config: {e}")
        return False

    def request_stop(self):
        if self.stop_started_at is None:
            self.stop_started_at = time.monotonic()
        self.shutdown_event.set()

    def fail(self, message):
        # No file/log I/O here: this is also called when storage itself fails.
        self.error = self.error or str(message)
        self.request_stop()

    # --- Signal Handlers ---
    def handle_hard_stop(self, signum, frame):
        """Stop dispatch; supervisors terminate owned groups and finish cleanup."""
        self.request_stop()

    def handle_drain(self, signum, frame):
        """SIGUSR1: Stop new jobs, wait for current ones"""
        self.drain_event.set()

    def handle_reload(self, signum, frame):
        """SIGHUP: Reload Configuration"""
        self.reload_event.set()  # Never perform filesystem I/O inside a signal handler.

    def setup_signals(self):
        signal.signal(signal.SIGINT, self.handle_hard_stop)
        signal.signal(signal.SIGTERM, self.handle_hard_stop)
        signal.signal(signal.SIGUSR1, self.handle_drain)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, self.handle_reload)

    def sample_idle_gpus(self, counter):
        """Take one physical sample for consecutive idle checks."""
        try:
            with self.lock:
                allowed = self.config["available_gpus"]
                threshold = self.config["memory_threshold_mb"]
                max_checks = self.config["max_checks"]
                occupied = self.occupied_gpus.copy()
            stats = gpustat.GPUStatCollection.new_query().gpus
            candidates = []
            for device in allowed:
                if device >= len(stats):
                    self.fail(f"Configured GPU {device} is not present; check gpu_config.json")
                    return []
                status = stats[device]
                if status["memory.used"] < threshold and not status["processes"] and device not in occupied:
                    counter[device] = counter.get(device, 0) + 1
                    if counter[device] >= max_checks:
                        candidates.append(device)
                else:
                    counter.pop(device, None)
            return candidates
        except Exception as error:
            counter.clear()
            logging.error(f"Could not query GPU stats: {error}")
            return []

    def reserve_gpus(self, candidates, num_needed):
        """Atomically reserve a complete group from a recent idle sample."""
        with self.lock:
            if self.shutdown_event.is_set() or self.drain_event.is_set() or self.reload_event.is_set():
                return None
            eligible = [device for device in candidates if device in self.config["available_gpus"]
                        and device not in self.occupied_gpus]
            if len(eligible) < num_needed:
                return None
            selected = eligible[:num_needed]
            self.occupied_gpus.update(selected)
            return selected

    def get_free_gpus(self, num_needed, progress=None):
        """Wait for a complete group of idle GPUs."""
        counter = {}
        while not (self.shutdown_event.is_set() or self.drain_event.is_set()):
            if progress:
                progress()
            if self.reload_event.is_set():
                self.reload_event.clear()
                self.load_config()
                counter.clear()
            selected = self.reserve_gpus(self.sample_idle_gpus(counter), num_needed)
            if selected is not None:
                return selected
            if not self.shutdown_event.is_set():
                time.sleep(5)
        return None

# --- Thread Classes ---

class DispatchThread(threading.Thread):
    def __init__(
        self,
        name,
        bash_command_list,
        logger,
        dispatcher,
        num_gpus_needed=1,
        config_path="gpu_config.json",
        max_concurrent_jobs=None,
        state_dir=None,
        run_id=None,
        cache_root=None,
        prefetch_models=0,
        prefetch_max_gib=64,
    ):
        threading.Thread.__init__(self)
        self.name = name
        self.daemon = True
        self.bash_command_list = list(bash_command_list)
        self.logger = logger
        self.dispatcher = dispatcher
        self.num_gpus_needed = num_gpus_needed
        self.max_concurrent_jobs = max_concurrent_jobs
        self.cpu_job_limit = None
        has_cpu_jobs = any(isinstance(job, WorkerJob) and job.cpu_only for job in self.bash_command_list)
        if has_cpu_jobs:
            default_cpu_workers = min(8, max(1, (os.cpu_count() or 1) // 8))
            self.cpu_job_limit = max_concurrent_jobs or default_cpu_workers
        self.state_tracker = None
        self.state_options = dict(log_dir=state_dir, run_id=run_id, logger=logger, cache_root=cache_root) if state_dir else None
        self.prefetch_models, self.prefetch_max_gib = prefetch_models, prefetch_max_gib
        self.prefetcher = None
        self.workers = []
        self.progress_thread = None
        self.last_progress = time.monotonic()

    def _progress(self):
        self.last_progress = time.monotonic()

    def _show_progress(self):
        # A slow Slurm log or full pipe must not stall the watchdog.
        progress = Progress(self.name, len(self.bash_command_list),
                            lambda line: os.write(sys.stdout.fileno(), (line + "\n").encode()))
        progress.update(0, running=0)
        while self.is_alive():
            workers = tuple(self.workers)
            running = sum(worker.is_alive() for worker in workers)
            progress.update(len(workers) - running, running=running)
            time.sleep(0.5)
        finished = len(self.workers)
        progress.update(finished, running=0, final=True)

    def wait_for_completion(self):
        """Existing main-thread wait, with a fail-closed escape for stuck control I/O.

        Worker computations have their own stage limits. Supervisor operations
        should return within one grace period (at least 30 seconds). After stop,
        allow TERM, KILL and cleanup; never wait forever for Python threads that
        cannot be cancelled while blocked in filesystem calls.
        """
        signaled = set()
        while self.is_alive() or (self.state_tracker and self.state_tracker.refresh_started_at is not None):
            if self.is_alive():
                self.join(timeout=0.5)
            else:
                time.sleep(0.5)  # A blocked refresh can outlive the dispatcher.
            now = time.monotonic()
            grace = self.dispatcher.config["termination_grace_seconds"]
            control_limit = max(30, grace)
            checks = [(self.name, self.last_progress)] if self.is_alive() else []
            checks.extend((worker.job.worker_id, worker.last_progress)
                          for worker in self.workers if worker.is_alive())
            refresh_started_at = self.state_tracker.refresh_started_at if self.state_tracker else None
            if refresh_started_at is not None:
                checks.append(("state refresh", refresh_started_at))
            for name, last_progress in checks:
                if now - last_progress > control_limit:
                    self.dispatcher.fail(f"Supervisor stalled at {name}; check storage and retained worker state")
            if not self.dispatcher.shutdown_event.is_set():
                continue
            self.dispatcher.request_stop()
            elapsed = now - self.dispatcher.stop_started_at
            stop_signal = signal.SIGTERM if elapsed < grace else signal.SIGKILL
            for worker in self.workers:
                proc = worker.process
                if proc is not None and (proc.pid, stop_signal) not in signaled:
                    try:
                        os.killpg(proc.pid, stop_signal)
                    except ProcessLookupError:
                        pass
                    except OSError as exc:
                        self.dispatcher.fail(f"Could not signal owned worker group {proc.pid}: {exc}")
                    signaled.add((proc.pid, stop_signal))
            if elapsed > grace + control_limit + 10:
                # Logging/atexit can themselves wait for a blocked file handler.
                # Preserve on-disk evidence; do not call cleanup or release GPUs.
                message = (f"Shutdown deadline exceeded: {self.dispatcher.error or 'worker cleanup stalled'}. "
                           "SIGKILL attempted for owned groups; termination/cleanup may be incomplete. "
                           "Inspect worker PIDs and caches before resuming.\n")
                # Even stderr may block on shared storage or a full pipe.
                def report():
                    try:
                        os.write(2, message.encode())
                    except OSError:
                        pass
                try:
                    reporter = threading.Thread(target=report, daemon=True)
                    reporter.start()
                    reporter.join(timeout=0.2)
                finally:
                    os._exit(1)
        if self.progress_thread is not None:
            self.progress_thread.join(timeout=0.6)

    def _current_max_concurrent_jobs(self):
        if hasattr(self.dispatcher, "config"):
            lock = getattr(self.dispatcher, "lock", None)
            if lock is None:
                config = self.dispatcher.config
            else:
                with lock:
                    config = dict(self.dispatcher.config)
            if "max_concurrent_jobs" in config:
                return config["max_concurrent_jobs"]
        return self.max_concurrent_jobs

    def _has_job_slot(self, threads):
        max_concurrent_jobs = self._current_max_concurrent_jobs()
        if max_concurrent_jobs is None:
            max_concurrent_jobs = self.cpu_job_limit
        if max_concurrent_jobs is None:
            return True
        return sum(1 for thread in threads if thread.is_alive()) < max_concurrent_jobs

    def _coerce_job(self, item, index: int) -> WorkerJob:
        if isinstance(item, WorkerJob):
            worker_id = safe_worker_name(item.worker_id) if item.worker_id else f"{index:06d}-{safe_worker_name(item.label or item.model_id or item.command)}"
            return replace(item, worker_id=worker_id, label=item.label or item.model_id or worker_id)
        command = str(item)
        return WorkerJob(command=command, worker_id=f"{index:06d}-{safe_worker_name(command)[:80]}", label=command[:120])

    def _stopping(self):
        return self.dispatcher.shutdown_event.is_set() or self.dispatcher.drain_event.is_set()

    def _launch(self, job, cuda_devices):
        started = False
        try:
            if self.prefetcher:
                job = self.prefetcher.claim(job, self._progress, self._stopping)
            if self._stopping():
                return
            worker = ChildThread(job.worker_id, 1, cuda_devices, job,
                                 self.logger, self.dispatcher, self.state_tracker)
            worker.start()
            started = True
        finally:
            if not started:
                with self.dispatcher.lock:
                    self.dispatcher.occupied_gpus.difference_update(cuda_devices)
        self.workers.append(worker)
        if self.prefetcher:
            self.prefetcher.launched(job)
        return worker

    def _dispatch_ready(self, jobs):
        pending = deque(jobs)
        running = []
        counter = {}
        idle = []
        next_check = 0.0
        backfill_budget = {}
        while pending and not self._stopping():
            self._progress()
            if self.dispatcher.reload_event.is_set():
                self.dispatcher.reload_event.clear()
                self.dispatcher.load_config()
                counter.clear()
                idle = []
            running = [worker for worker in running if worker.is_alive()]
            if not self._has_job_slot(running):
                idle = []
                counter.clear()
                time.sleep(.5)
                continue

            with self.dispatcher.lock:
                pool_size = len(self.dispatcher.config["available_gpus"])
            lookahead = max(2, self.prefetch_models, pool_size)
            blocked = None
            for job in islice(pending, lookahead):
                if self.prefetcher and not self.prefetcher.ready(job):
                    continue
                needed = 0 if job.cpu_only else job.num_gpus or self.num_gpus_needed
                if needed and time.monotonic() >= next_check:
                    if time.monotonic() >= next_check + 5:
                        counter.clear()  # An idle observation from a missed poll is stale.
                    idle = self.dispatcher.sample_idle_gpus(counter)
                    next_check = time.monotonic() + 5
                # Let a blocked ready job yield one wave of currently idle cards.
                # This bounds bypasses until its full allocation is available.
                allowance = backfill_budget.get(blocked, len(idle))
                if blocked is not None and needed > allowance:
                    continue
                cuda_devices = self.dispatcher.reserve_gpus(idle, needed) if needed else []
                if cuda_devices is None:
                    blocked = blocked or job.worker_id
                    continue
                if blocked is not None and cuda_devices:
                    backfill_budget[blocked] = allowance - len(cuda_devices)
                backfill_budget.pop(job.worker_id, None)
                for device in cuda_devices:
                    idle.remove(device)
                    counter.pop(device, None)
                pending.remove(job)
                worker = self._launch(job, cuda_devices)
                if worker is not None:
                    running.append(worker)
                break
            else:
                idle = []  # Sample again before launching after a wait.
                time.sleep(.5)

    def run(self):
        try:
            self._progress()
            if self.bash_command_list:
                self.progress_thread = threading.Thread(
                    target=self._show_progress, name="measurement-progress", daemon=True)
                self.progress_thread.start()
            if self.state_options:
                self.state_tracker = WorkerStateTracker(**self.state_options, on_failure=self.dispatcher.fail)
            jobs = [self._coerce_job(item, index) for index, item in enumerate(self.bash_command_list)]
            if len({job.worker_id for job in jobs}) != len(jobs):
                raise ValueError("Worker IDs must be unique")
            if self.prefetch_models and self.state_tracker:
                from prefetch import Prefetcher
                self.prefetcher = Prefetcher(jobs, self.state_tracker, max_models=self.prefetch_models,
                                            max_bytes=int(self.prefetch_max_gib * 1024**3))
            self.logger.info(f"Starting PID: {os.getpid()}: {self.name}")
            self.logger.info("Controls: SIGHUP=Reload Config, SIGUSR1=Drain, SIGINT/SIGTERM=Stop and clean up")
            self._dispatch_ready(jobs)
        except Exception as exc:
            self.dispatcher.fail(f"Dispatch failed: {exc}")
        finally:
            if self.prefetcher:
                self.prefetcher.stop.set()
            for worker in self.workers:
                while worker.is_alive():
                    self._progress()
                    if self.dispatcher.reload_event.is_set():
                        self.dispatcher.reload_event.clear()
                        self.dispatcher.load_config()
                    worker.join(timeout=0.5)
            self._progress()
            if self.prefetcher:
                self.prefetcher.close()
            if self.state_tracker:
                try:
                    self.state_tracker.close()
                except Exception as exc:
                    self.dispatcher.fail(f"Could not close worker state: {exc}")


class ChildThread(threading.Thread):
    def __init__(self, name, counter, cuda_devices, job, logger, dispatcher, state_tracker=None):
        threading.Thread.__init__(self)
        self.name = name
        self.counter = counter
        self.cuda_devices = cuda_devices
        self.job = job if isinstance(job, WorkerJob) else WorkerJob(command=str(job))
        self.bash_command = self.job.command
        self.logger = logger
        self.dispatcher = dispatcher
        self.state_tracker = state_tracker
        self.daemon = True
        self._stale_logged = False
        self.process = None
        self.last_progress = time.monotonic()

    def _apply_worker_cache_env(self, env: dict, record: Optional[WorkerRecord]) -> None:
        if record is None or record.cache_path is None:
            return
        cache_path = record.cache_path
        env["HF_HOME"] = str(cache_path)
        env["HF_HUB_CACHE"] = str(cache_path / "hub")
        # HF and legacy Transformers downloads share one revision-addressed
        # cache, rather than keeping two copies of the same checkpoint.
        env["TRANSFORMERS_CACHE"] = env["HF_HUB_CACHE"]
        env["HF_DATASETS_CACHE"] = str(cache_path / "datasets")
        env["HF_XET_CACHE"] = str(cache_path / "xet")
        env["HF_MODULES_CACHE"] = str(cache_path / "modules")

    def _current_stale_config(self) -> tuple[str, int, dict[str, int], int]:
        with self.dispatcher.lock:
            config = dict(self.dispatcher.config)
        return (
            config.get("stale_process_action", "log"),
            int(config.get("heartbeat_timeout_seconds", 3600)),
            dict(self.job.stage_timeout_seconds if self.job.stage_timeout_seconds is not None else config.get("stage_timeout_seconds", {})),
            int(config.get("termination_grace_seconds", 60)),
        )

    def _group_running(self, proc):
        """Check our whole session group, not only the shell. Zombies hold no GPU."""
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return False
        found = False
        for member in psutil.process_iter():
            try:
                if os.getpgid(member.pid) == proc.pid:
                    found = True
                    if member.status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                        return True
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
            except (PermissionError, psutil.AccessDenied):
                return True  # Unknown is not permission to reuse the GPU.
        if found:
            return False
        # The group may have exited during enumeration; otherwise it is unknown.
        try:
            os.killpg(proc.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def _terminate_process(self, proc, grace_seconds: int, reason: str) -> tuple[Optional[int], str]:
        for stop_signal, timeout in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, 5)):
            self.last_progress = time.monotonic()
            if not self._group_running(proc):
                return proc.poll(), reason
            try:
                os.killpg(proc.pid, stop_signal)
            except ProcessLookupError:
                pass
            if stop_signal == signal.SIGKILL:
                reason += "_killed"
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.last_progress = time.monotonic()
                if not self._group_running(proc):
                    return proc.poll(), reason
                time.sleep(0.1)
        if self._group_running(proc):
            raise TimeoutError(f"Cannot confirm termination of worker group {proc.pid}; cache and GPU reservation retained")
        return proc.poll(), reason

    def _stale_worker_reason(
        self,
        record: WorkerRecord,
        heartbeat_timeout_seconds: Optional[int] = None,
        stage_timeout_seconds: Optional[dict[str, int]] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        if heartbeat_timeout_seconds is None or stage_timeout_seconds is None:
            _, heartbeat_timeout_seconds, stage_timeout_seconds, _ = self._current_stale_config()
        if heartbeat_is_stale(
            record.heartbeat_path,
            heartbeat_timeout_seconds,
            started_at_epoch=record.started_at_epoch,
        ):
            return "stale_heartbeat_timeout", f"No heartbeat update for {heartbeat_timeout_seconds} seconds"
        stage_stale = heartbeat_stage_is_stale(record.heartbeat_path, stage_timeout_seconds)
        if stage_stale is not None:
            return stage_stale
        return None, None

    def _resource_limit_reason(self, proc, record):
        """Sample only this worker tree and its private cache; never shared caches."""
        with self.dispatcher.lock:
            ram_limit = (self.job.ram_limit_gib or self.dispatcher.config.get("max_worker_ram_gib", 0)) * 1024 ** 3
            cache_limit = (self.job.cache_limit_gib or self.dispatcher.config.get("max_worker_cache_gib", 0)) * 1024 ** 3
        try:
            if ram_limit:
                process = psutil.Process(proc.pid)
                rss = 0
                for member in [process, *process.children(recursive=True)]:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass  # A child exited during this sample.
                if rss > ram_limit:
                    return "worker_ram_limit", f"Worker tree RSS {rss} bytes exceeds {int(ram_limit)} bytes"
            if cache_limit and record.cache_path is not None:
                allocated = 0
                def raise_walk_error(error):
                    raise error
                for directory, _, names in os.walk(record.cache_path, onerror=raise_walk_error):
                    for name in names:
                        try:
                            allocated += os.lstat(os.path.join(directory, name)).st_blocks * 512
                        except FileNotFoundError:
                            continue  # HF may rename temporary downloads.
                        if allocated > cache_limit:
                            return "worker_cache_limit", f"Private cache exceeds {int(cache_limit)} allocated bytes"
        except psutil.NoSuchProcess:
            if proc.poll() is not None:
                return None, None
            return "resource_monitor_error", "Worker vanished during resource sampling"
        except (OSError, psutil.Error) as error:
            return "resource_monitor_error", f"Cannot verify worker resource bounds: {error}"
        return None, None

    def _wait_for_process(self, proc, record: Optional[WorkerRecord]) -> tuple[Optional[int], Optional[str], Optional[str]]:
        while True:
            self.last_progress = time.monotonic()
            if self.dispatcher.shutdown_event.is_set():
                return None, "run_interrupted", "Run stopped by SIGINT/SIGTERM"
            try:
                returncode = proc.wait(timeout=5)
                if self.dispatcher.shutdown_event.is_set():
                    return returncode, "run_interrupted", "Run stopped by SIGINT/SIGTERM"
                return returncode, None, None
            except subprocess.TimeoutExpired:
                if record is None:
                    continue
                reason, message = self._resource_limit_reason(proc, record)
                if reason:
                    self.logger.warning(f"Stopping worker {record.job.worker_id}: {message}")
                    return None, reason, message  # Existing group termination and cleanup handle this failure.
                action, timeout_seconds, stage_timeouts, _ = self._current_stale_config()
                reason, message = self._stale_worker_reason(record, timeout_seconds, stage_timeouts)
                if reason is None:
                    continue
                if action == "terminate":
                    self.logger.warning(f"Terminating stale worker {record.job.worker_id}: {message}")
                    if self.state_tracker:
                        self.state_tracker.mark_worker(record.job.worker_id, "terminating", reason)
                    return None, reason, message
                if not self._stale_logged:
                    self.logger.warning(f"Stale worker observed {record.job.worker_id}: {message}")
                    if self.state_tracker:
                        self.state_tracker.mark_worker(record.job.worker_id, "stale", reason)
                    self._stale_logged = True

    def run(self):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.cuda_devices))
        with self.dispatcher.lock:
            budget = self.dispatcher.config.get("cpu_threads_per_gpu", "auto")
        threads = cpu_thread_budget(budget)
        if threads:
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[name] = str(threads * max(1, len(self.cuda_devices)))
        proc = None
        record = None
        log_handle = None
        returncode = None
        finish_reason = None
        finish_message = None

        try:
            self.last_progress = time.monotonic()
            if self.dispatcher.shutdown_event.is_set():
                return  # Signal arrived after GPU selection but before launch.
            self.logger.info(f"Executing on GPUs {self.cuda_devices}: {self.bash_command}")
            if self.state_tracker:
                record = self.state_tracker.start_worker(self.job, self.cuda_devices)
                env["WORKER_HEARTBEAT_FILE"] = str(record.heartbeat_path)
                self._apply_worker_cache_env(env, record)
                log_handle = open(record.log_path, "a", encoding="utf-8", buffering=1)

            if self.dispatcher.shutdown_event.is_set():
                finish_reason = "run_interrupted"  # Stop may arrive during setup I/O.
                return
            proc = subprocess.Popen(
                self.bash_command,
                shell=True,
                env=env,
                start_new_session=True,
                stdout=log_handle or None,
                stderr=subprocess.STDOUT if log_handle else None,
            )
            self.process = proc  # In-memory ownership precedes any status-file I/O.
            if self.state_tracker and record:
                try:
                    pgid = os.getpgid(proc.pid)
                except Exception:
                    pgid = None
                self.state_tracker.update_worker_pid(record.job.worker_id, proc.pid, pgid)
            returncode, finish_reason, finish_message = self._wait_for_process(proc, record)

        except Exception as e:
            finish_reason = finish_reason or "worker_supervisor_error"
            finish_message = str(e)
            returncode = 1 if returncode is None else returncode
            self.dispatcher.fail(f"Worker supervision failed for {self.job.worker_id}: {e}")
        finally:
            self.last_progress = time.monotonic()
            stopped = proc is None
            try:
                if proc is not None:
                    if self._group_running(proc):
                        _, _, _, grace = self._current_stale_config()
                        returncode, finish_reason = self._terminate_process(
                            proc, grace, finish_reason or "worker_descendants_remaining")
                    stopped = True
                    self.process = None
            except Exception as exc:
                self.dispatcher.fail(f"Worker {self.job.worker_id}: {exc}")
            try:
                if log_handle is not None:
                    log_handle.close()
            except Exception as exc:
                self.dispatcher.fail(f"Could not close log for {self.job.worker_id}: {exc}")
            try:
                self.last_progress = time.monotonic()
                if stopped and self.state_tracker and record:
                    self.state_tracker.finish_worker(record.job.worker_id, returncode=returncode,
                                                     reason=finish_reason, message=finish_message)
            except Exception as exc:
                self.dispatcher.fail(f"Could not finalize {self.job.worker_id}: {exc}")
            finally:
                if stopped:
                    with self.dispatcher.lock:
                        self.dispatcher.occupied_gpus.difference_update(self.cuda_devices)


def get_logger(path, fname):
    if not os.path.exists(path):
        os.mkdir(path)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    file_log_handler = logging.FileHandler(os.path.join(path, fname))
    stderr_log_handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(file_log_handler)
    logger.addHandler(stderr_log_handler)
    formatter = logging.Formatter("%(asctime)s;%(levelname)s;%(message)s", "%Y-%m-%d %H:%M:%S")
    file_log_handler.setFormatter(formatter)
    stderr_log_handler.setFormatter(formatter)
    sys.stdout.flush()

    return logger
