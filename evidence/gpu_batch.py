"""Admit independent full-spectrum jobs on the caller's CUDA devices."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import os
from pathlib import Path

from measurement_config import is_commit_sha

from .gpu_groups import GIB, Resources, choose_for_queue, estimate, fitting_width


def available_resources(devices):
    from torch import cuda

    capacity = {device: cuda.get_device_properties(device).total_memory for device in devices}
    limits = []
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    slurm_limit = os.environ.get("SLURM_MEM_PER_NODE", "")
    if slurm_limit.isdecimal() and int(slurm_limit) > 0:
        limits.append(int(slurm_limit) * 1024**2)
    # A serial worker is used when a host limit cannot be determined.
    return capacity, min(limits) * 4 // 5 if limits else None


@dataclass(frozen=True)
class _Job:
    index: int
    job: tuple
    key: str
    resources: Resources | None
    alone: bool = False
    error: str = ""

    @property
    def host_bytes(self):
        return self.resources.host_peak if self.resources is not None else 0


def _plan(index, job, key, capacity, host_budget):
    _, manifest, options, _ = job
    if options.get("retry_manifest"):
        revision = manifest["revision"]
        if not (is_commit_sha(revision) or revision.startswith("local:")):
            return _Job(index, job, key, None, error="Adaptive access retries require an exact checkpoint revision")
        # Resolve an inaccessible pin in isolation before trusting a size estimate.
        return _Job(index, job, key, Resources(1, 0, 0, 0), alone=True)
    if manifest["access"] != "granted":
        return _Job(index, job, key, None)
    fit, error = fit_memory(manifest, capacity, host_budget, options["all_experts"])
    return _Job(index, job, key, fit, error=error)


def fit_memory(manifest, capacity, host_budget, all_experts):
    try:
        request = estimate(manifest, len(capacity), all_experts=all_experts)
    except (ValueError, KeyError, TypeError) as error:
        return None, f"Could not estimate GPU memory: {error}"
    fit = fitting_width(request, capacity)
    if fit is None:
        return None, f"Estimated matrix workspace needs {request.device_min / GIB:.2f} GiB on one GPU"
    if host_budget is not None and fit.host_peak > host_budget:
        return None, f"Estimated matrix preparation needs {fit.host_peak / GIB:.2f} GiB of host RAM"
    return fit, ""


def run_adaptive_batch(jobs, capacity, host_budget, workers, artifact_key, run):
    """Run isolated jobs and yield their reports in input order.

    The runner returns after the child exits. Until then, its devices, host
    budget and output key stay reserved, including during failure cleanup.
    """
    if not capacity or workers < 1:
        raise ValueError("Adaptive batch requires a CUDA pool and at least one worker")
    workers = min(workers, len(capacity)) if host_budget is not None else 1
    keyed_jobs = []
    bindings = {}
    for job in jobs:
        _, manifest, options, _ = job
        key = artifact_key(job)
        measurement = manifest["repo_id"], manifest["revision"], options.get("sketch_k"), options["all_experts"]
        if bindings.setdefault(key, measurement) != measurement:
            raise ValueError(f"Conflicting measurements target the same artifact: {key}")
        keyed_jobs.append((job, key))
    queued = (_plan(index, job, key, capacity, host_budget) for index, (job, key) in enumerate(keyed_jobs))
    pending = deque()
    free = dict(capacity)
    headroom = host_budget if host_budget is not None else float("inf")
    active = {}
    active_keys = set()
    reports = {}
    report_index = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < 2 * workers:
                item = next(queued, None)
                if item is None:
                    break
                pending.append(item)
            if not pending and not active:
                break

            if not any(item.alone for item, _ in active.values()):
                for item in tuple(pending):
                    if len(active) == workers:
                        break
                    if item.key in active_keys:
                        continue
                    if (item.alone and active) or item.host_bytes > headroom:
                        break
                    devices = ()
                    if item.resources is not None:
                        remaining_slots = workers - len(active) - 1
                        remaining_ram = headroom - item.host_bytes
                        peer_keys = {peer.key for peer in pending if peer.resources is not None and not peer.alone
                                     and peer.key != item.key and peer.key not in active_keys
                                     and peer.host_bytes <= remaining_ram}
                        other_ready = min(len(peer_keys), remaining_slots)
                        devices = choose_for_queue(item.resources, free, other_ready)
                        if not devices:
                            continue
                    for device in devices:
                        del free[device]
                    headroom -= item.host_bytes
                    active_keys.add(item.key)
                    pending.remove(item)
                    job = item.job
                    if item.alone:
                        row, manifest, options, manifests = job
                        limits = ({device: capacity[device] for device in devices}, host_budget)
                        job = row, manifest, dict(options, adaptive_retry_limits=limits), manifests
                    active[pool.submit(run, job, devices, item.error)] = (item, devices)
                    if item.alone:
                        break

            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                item, devices = active.pop(future)
                reports[item.index] = future.result()
                active_keys.remove(item.key)
                headroom += item.host_bytes
                free.update((device, capacity[device]) for device in devices)
            while report_index in reports:
                yield reports.pop(report_index)
                report_index += 1
