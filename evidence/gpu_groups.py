"""Size exclusive GPU groups from the matrix views the native analyzer will measure."""
from dataclasses import dataclass, replace
from math import prod

GIB = 1 << 30


@dataclass(frozen=True)
class Resources:
    width: int
    device_min: int
    device_preferred: int
    host_peak: int


def estimate(manifest, devices, *, all_experts=False):
    from .fingerprint import _entries, _plan_nonempty_views
    from .sketch import SKETCH_K_MAX

    entries = _entries(manifest)
    views, _ = _plan_nonempty_views(entries, manifest.get("config", {}), manifest.get("adapter_config"), all_experts)
    sizes = [4 * prod(v.matrix_shape) for v in views]
    biggest = max(sizes, default=0)
    large_views = sum(size >= 64 << 20 for size in sizes)
    width = 1
    for group_width, workload in ((2, 4*GIB), (4, 16*GIB)):
        if devices >= group_width and large_views >= group_width and sum(sizes) >= workload:
            width = group_width

    # Full spectra are FP32. Tiled QR reduces tall rectangular views on one GPU.
    # Each GPU still needs to fit the short-axis factors. A group parallelizes views.
    minimum = 0
    for view, size in zip(views, sizes):
        short, tall = sorted(view.matrix_shape)
        direct = 4 * size  # input, contiguous copy and direct QR/SVD workspace
        budget = min(direct, 16 * 4 * short**2) if tall > 2*short and view.geometry != "conv_flat" else direct
        minimum = max(minimum, budget)
    axis = max((max(v.matrix_shape) for v in views), default=0)
    source = max((sum(entries[n].end - entries[n].start for n in v.sources) for v in views), default=0)
    # Operator/cache, decoded source, prefetched blocks, and QR scratch. A grouped
    # solve can also keep up to 4 GiB of independent spectrum inputs queued.
    host_peak = 6*GIB + 3*axis*SKETCH_K_MAX*8 + 2*source + 3*biggest + (4*GIB if width > 1 else 0)
    return Resources(width, 2*GIB + minimum, 2*GIB + 20*biggest, host_peak)


def choose(resources, free_memory):
    """Return a complete exclusive group from the supplied idle devices."""
    eligible = [(name, n) for name, n in free_memory.items() if n >= resources.device_min]
    # Prefer devices with room for the direct solve, then the largest remaining device.
    eligible.sort(key=lambda item: (item[1] >= resources.device_preferred, item[1]), reverse=True)
    if len(eligible) < resources.width:
        return ()
    return tuple(name for name, _ in eligible[:resources.width])


def fitting_width(resources, total_memory):
    """Choose the largest supported width that fits the supplied hardware."""
    count = sum(n >= resources.device_min for n in total_memory.values())
    for width in (4, 2, 1):
        if width <= min(count, resources.width):
            return replace(resources, width=width)
    return None


def choose_for_queue(resources, free_memory, other_ready):
    """Leave idle cards for other ready work when assigning a fitting group."""
    limit = max(1, len(free_memory) - other_ready)
    fit = fitting_width(replace(resources, width=min(resources.width, limit)), free_memory)
    return choose(fit, free_memory) if fit is not None else ()
