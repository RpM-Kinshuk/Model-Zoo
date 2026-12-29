"""Bounded checkpoint fingerprints and collector-compatible full spectra."""

from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import math
import os
from itertools import groupby
from pathlib import Path
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
from typing import Iterable

import h5py
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import torch

from measurement_config import (FORMAT_VERSION, NUMERICS_VERSION,
                                measurement_config, safe_filename)
from net_esd.core import compute_esd_for_weight, _svdvals_for_measurement

from . import EVIDENCE_VERSION
from .compatibility import companion_spectra_path, normalize_fingerprint_metadata, normalize_manifest
from .block_cache import BlockCache
from .delta import block_delta, _compute_device
from .hub import HubReader
from . import gguf as gguf_weights
from .safetensors_header import TensorEntry, _DTYPE_BYTES, _numel, decode_plain
from .sketch import (ROW_BLOCK, SKETCH_K_DEFAULT, SKETCH_K_MAX, SKETCH_SEED,
                     row_block_bounds, two_sided_sketch)
from .source_prefetch import SourcePrefetch
from .views import View, _expert_transpose, _fp8_blocks, decode_view, plan_views


@dataclass
class Fingerprint:
    names: list[str]
    geometry: list[str]
    component: list[str]
    rows: np.ndarray
    shape: np.ndarray
    sketch: np.ndarray
    sha256: list[str]
    spectra: list[np.ndarray]
    delta: dict[str, np.ndarray]
    coverage: list[dict]
    meta: dict
    path: Path | None = None


_TORCH_DTYPES = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16",
    torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2", torch.uint8: "U8", torch.int8: "I8",
    torch.int16: "I16", torch.int32: "I32", torch.int64: "I64", torch.bool: "BOOL",
}


def _block_hash(tensor, dtype):
    digest = hashlib.sha256(b"evidence-block-v1\0" + dtype.encode("ascii") + b"\0")
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    digest.update(raw)
    return digest.hexdigest()


def _atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    return Path(temporary)


def _source(manifest):
    repo = manifest["repo_id"]
    if not manifest["revision"].startswith("local:"):
        return repo
    locator = manifest.get("source", {}).get("zoo_data_path")
    if locator is not None or not Path(repo).is_absolute():
        root = Path(os.environ["ZOO_DATA"]).resolve()
        relative = Path(locator if locator is not None else repo)
        target = (root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(root):
            raise ValueError("Local source must stay inside ZOO_DATA")
        return str(target)
    return repo


def _entries(manifest):
    entries = {}
    for record in manifest["tensors"]:
        entry = TensorEntry(**{key: record[key] for key in ("name", "dtype", "shape", "file", "start", "end")})
        kind = record.get("ggml_type") if manifest.get("weight_format") == "gguf" else None
        expected_bytes = (_numel(entry.shape) * _DTYPE_BYTES.get(entry.dtype, 0) if kind is None
                          else gguf_weights.packed_size(entry.shape, kind))
        if (entry.dtype not in _DTYPE_BYTES or type(entry.start) is not int
                or type(entry.end) is not int or entry.start < 0
                or entry.end - entry.start != expected_bytes):
            raise ValueError("Invalid manifest tensor bounds or dtype")
        if entry.name in entries:
            raise ValueError("Duplicate manifest tensor identity")
        entries[entry.name] = entry
    return entries


def _plan_nonempty_views(entries, config, adapter_config=None, all_experts=False):
    views, coverage = plan_views(entries, config, adapter_config, all_experts)
    for record in coverage:
        if record["geometry"] and not all(entries[record["name"]].shape):
            record.update(status="skipped", reason="not_a_matrix")
    return [view for view in views if all(view.matrix_shape)], coverage


class _Sources:
    """Only the current view's reads are submitted; compute stays on the caller."""

    def __init__(self, manifest, reader, pool):
        self.manifest, self.reader, self.pool = manifest, reader, pool
        self.entries = _entries(manifest)
        self.source = _source(manifest)
        self.bytes_read = self.range_reads = 0
        self.lock = Lock()
        self.ggml_types = {}
        self.gguf_shards = {}
        self.verified_shards = set()
        if manifest.get("weight_format") == "gguf" and self.entries:
            self.ggml_types = {record["name"]: record["ggml_type"] for record in manifest["tensors"]}
            self.gguf_shards = {shard["filename"]: shard for shard in manifest["gguf"]["shards"]}

    def _size(self, shape, dtype, kind):
        return math.prod(shape) * _DTYPE_BYTES[dtype] if kind is None else gguf_weights.packed_size(shape, kind)

    def fetch(self, requests):
        resolved = []
        for name, shape, expert, rows in requests:
            entry = self.entries[name]
            kind = self.ggml_types.get(name)
            # shape is the source after leading singleton/expert axes are removed.
            size = self._size(shape, entry.dtype, kind)
            start = entry.start + (expert * size if expert is not None else 0)
            selected_shape = tuple(shape)
            if rows is not None:
                first, last, step = rows.indices(shape[0])
                if step != 1 or last < first:
                    raise ValueError("Expected contiguous source rows")
                stride = self._size((1, *shape[1:]), entry.dtype, kind)
                start += first * stride
                size = (last - first) * stride
                selected_shape = (last - first, *shape[1:])
            if not entry.start <= start <= start + size <= entry.end:
                raise ValueError("View read escapes its tensor")
            remote = self.reader.resolve(self.source, entry.file, self.manifest["revision"])
            if kind is not None:
                with self.lock:
                    if entry.file not in self.verified_shards:
                        self.bytes_read += gguf_weights.verify_shard(self.reader, remote, self.gguf_shards[entry.file])
                        self.range_reads += 1
                        self.verified_shards.add(entry.file)
            resolved.append((remote, start, start + size, entry.dtype, selected_shape, kind))

        def read(args):
            remote, start, end, dtype, shape, kind = args
            raw = self.reader.read(remote, start, end)
            with self.lock:
                self.bytes_read += len(raw)
                self.range_reads += 1
            if kind is not None and dtype not in ("I8", "U8"):
                return gguf_weights.decode(raw, kind, shape)
            return decode_plain(raw, dtype, shape) if dtype not in ("I8", "U8") else torch.frombuffer(bytearray(raw), dtype=torch.int8 if dtype == "I8" else torch.uint8).reshape(shape)

        return list(self.pool.map(read, resolved))

    def full(self, view):
        return dict(zip(view.sources, self.fetch([
            (name, self.entries[name].shape, None, None) for name in view.sources])))

    def block(self, view, bounds, full=None):
        """Return decoded block, stored block (plain only), and LoRA factors."""
        first, last = bounds
        config = self.manifest.get("config", {})
        if view.geometry == "lora_product":
            factors = full if full is not None else self.full(view)
            a, b = (factors[name].float() for name in view.sources[:2])
            if ".lora_a" in view.sources[0]:
                a, b = b.T, a.T
            else:
                a, b = a.flatten(1), b.flatten(1)
            scale = view.scale * (float(factors[view.sources[2]].item()) if len(view.sources) > 2 else 1.)
            b = b[first:last]
            return (b @ a) * scale, None, (b * scale, a)

        weight = self.entries[view.sources[0]]
        weight_shape = tuple(weight.shape)
        while len(weight_shape) > 2 and weight_shape[0] == 1 and view.slice_index is None:
            weight_shape = weight_shape[1:]
        expert = view.slice_index
        if expert is not None:
            weight_shape = weight_shape[1:]
        transpose = expert is not None and _expert_transpose(view.sources[0], weight_shape, config)
        split = "gate_up_proj" in view.sources[0] and "gate_up_proj" not in view.name
        offset = view.matrix_shape[0] if split and "up_proj" in view.name else 0
        physical_rows = None if transpose else slice(first + offset, last + offset)
        shapes, indices = [], []
        for index, name in enumerate(view.sources):
            shape = tuple(self.entries[name].shape)
            source_expert = expert if (expert is not None and shape and shape[0] == weight.shape[0]
                                      and (index == 0 or len(shape) >= len(weight.shape) - 1)) else None
            if source_expert is not None:
                shape = shape[1:]
            elif index == 0:
                shape = weight_shape
            shapes.append(shape)
            indices.append(source_expert)

        if view.decode == "plain":
            if full is None:
                stored = self.fetch([(view.sources[0], weight_shape, expert, physical_rows)])[0]
            else:
                stored = full[view.sources[0]].reshape((-1, *weight_shape))[expert] if expert is not None else full[view.sources[0]].reshape(weight_shape)
                if physical_rows is not None:
                    stored = stored[physical_rows]
            if transpose:
                stored = stored.T
                stored = stored[first + offset:last + offset]
            stored = stored.reshape(last - first, view.matrix_shape[1]).contiguous()
            return stored.float() * view.scale, stored, None

        # Decode expert slices in local matrix coordinates, preserving their full
        # source shapes so partial FP8 grids retain their original block sizes.
        local = replace(view, name=view.sources[0], geometry="matrix", slice_index=None,
                        matrix_shape=(view.matrix_shape[1], view.matrix_shape[0]) if transpose else (weight_shape[0], view.matrix_shape[1]), scale=1.)
        object.__setattr__(local, "_source_shapes", tuple(shapes))
        partial = physical_rows is not None and len(weight_shape) == 2
        requests = []
        for index, (name, shape, source_expert) in enumerate(zip(view.sources, shapes, indices)):
            rows = physical_rows if index == 0 and (partial or not transpose) else None
            if index > 0 and physical_rows is not None and shape and math.prod(shape) != 1:
                if view.decode == "fp8_scaled":
                    br = 1 if len(shape) == 1 else _fp8_blocks(weight_shape, shape, config)[0]
                    rows = slice(physical_rows.start // br, math.ceil(physical_rows.stop / br))
                elif index == 1:
                    rows = physical_rows
            requests.append((name, shape, source_expert, rows))
        if full is None:
            values = self.fetch(requests)
        else:
            values = []
            for name, shape, source_expert, rows in requests:
                value = full[name]
                value = value[source_expert] if source_expert is not None else value.reshape(shape)
                values.append(value if rows is None else value[rows])
        tensors = dict(zip(view.sources, values))
        if not partial:
            object.__setattr__(local, "_source_shapes", tuple(tuple(t.shape) for t in values))
        decoded = decode_view(local, lambda name, rows: tensors[name], config,
                              row_slice=physical_rows if partial else None)
        if transpose:
            decoded = decoded.T[first + offset:last + offset]
        return decoded.reshape(last - first, view.matrix_shape[1]) * view.scale, None, None


def _no_delta():
    return dict(frac_identical=math.nan, rel_update_norm=math.nan, rank=-1,
                status="no_parent", rank_confidence="none",
                top_singular_values=np.full(16, np.nan, np.float32))


def _parent_storage_dtype(sources, view):
    if view.decode != "plain" or view.geometry == "lora_product":
        return torch.float32
    return _TORCH_DTYPES_REVERSE.get(sources.entries[view.sources[0]].dtype, torch.float32)


_PARENT_UNAVAILABLE = object()


def _read_parent_block(sources, view, bounds, cache, full=None):
    plain = view.decode == "plain" and view.geometry != "lora_product"
    shape = (bounds[1] - bounds[0], view.matrix_shape[1])
    stored = cache.get(sources.manifest, view.name, bounds,
                       _parent_storage_dtype(sources, view), shape) if cache else None
    if stored is not None:
        return stored.float() * view.scale if plain else stored
    try:
        block, stored, _ = sources.block(view, bounds, full)
    except OSError:
        # Cached blocks remain useful after private parent downloads disappear.
        return _PARENT_UNAVAILABLE
    if cache:
        cache.put(sources.manifest, view.name, bounds, stored if plain else block.float())
    return block


def _parent_delta(block, view, bounds, parent_sources, parent_views, cache, height,
                  compute_device="cpu", *, full=None, parent_block=None):
    if parent_sources.manifest.get("access") == "parent_unavailable":
        return dict(_no_delta(), status="parent_unavailable")
    other = parent_views.get(view.name)
    if other is None:
        return _no_delta()
    parent_bounds = (0, other.matrix_shape[0]) if height is None else row_block_bounds(other.matrix_shape[0], height)
    if parent_bounds != bounds or other.matrix_shape[1] != view.matrix_shape[1]:
        result = _no_delta()
        result["status"] = "incompatible_shape"
        return result
    dtype = _parent_storage_dtype(parent_sources, other)
    if parent_block is None:
        parent_block = _read_parent_block(parent_sources, other, bounds, cache if height is not None else None, full)
    if parent_block is _PARENT_UNAVAILABLE:
        return dict(_no_delta(), status="parent_unavailable")
    if torch.device(compute_device).type == "cpu":
        return block_delta(block, parent_block, dtype)
    return block_delta(block, parent_block, dtype, compute_device=compute_device)


def _selected_delta(block, view, bounds, parent_sources, parent_views, cache, height,
                    device, delta_blocks, full_delta, *, parent_block=None):
    if parent_sources is None:
        return _no_delta()
    if (height is None and full_delta) or height in delta_blocks:
        return _parent_delta(block, view, bounds, parent_sources, parent_views, cache, height, device,
                             parent_block=parent_block)
    return dict(_no_delta(), status="not_computed")


_TORCH_DTYPES_REVERSE = {name: dtype for dtype, name in _TORCH_DTYPES.items()}


def _to_compute(tensor, device):
    return tensor.to(device=device)


def _view_device(block, device):
    # Large single required views can exceed a device even when source reads
    # are bounded. Keep the original CPU arithmetic for that view explicitly.
    if device.type == "cuda" and block.numel()*block.element_size() > 128*1024**2:
        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if block.numel()*4*20 > .8*(free + reusable):
            import warnings
            warnings.warn("Matrix exceeds CUDA workspace budget; using CPU derived statistics for this view", RuntimeWarning)
            return torch.device("cpu")
    return device


class _Records:
    def __init__(self, coverage, k, tier):
        self.coverage = [dict(record) for record in coverage]
        self.k, self.tier, self.records, self.seen = k, tier, [], {}
        self.by_source = {record["name"]: record for record in self.coverage}

    def claim(self, view, bounds, stored, host_block, dtype):
        digest = _block_hash(stored if stored is not None else host_block,
                             dtype if stored is not None else "F32")
        duplicate_key = (view.matrix_shape, bounds, digest)
        if duplicate_key in self.seen:
            for source in view.sources:
                self.by_source[source].setdefault("duplicate_of", self.seen[duplicate_key])
            return None
        self.seen[duplicate_key] = view.name
        for source in view.sources:
            self.by_source[source].setdefault("views", []).append(view.name)
        return digest

    def add(self, view, bounds, block, stored, factors, dtype, delta, *, host_block=None):
        digest = self.claim(view, bounds, stored, host_block if host_block is not None else block.float(), dtype)
        if digest is None:
            return False
        self.records.append(self.measure(view, bounds, block, factors, delta, digest))
        return True

    def measure(self, view, bounds, block, factors, delta, digest):
        sketch = two_sided_sketch(block, self.k)
        padded = np.zeros((self.k, self.k), np.float32)
        padded[:sketch.shape[0], :sketch.shape[1]] = sketch
        spectrum = np.empty(0, np.float32)
        if self.tier != "full_weights":
            if factors is None:
                singular = _svdvals_for_measurement(block.float()) if block.is_cuda else torch.linalg.svdvals(block.float())
            else:
                b, a = factors
                if block.is_cuda:
                    b, a = b.to(block.device), a.to(block.device)
                rb = torch.linalg.qr(b.double(), mode="reduced").R
                ra = torch.linalg.qr(a.double().T, mode="reduced").R
                product = rb @ ra.T
                singular = _svdvals_for_measurement(product) if product.is_cuda else torch.linalg.svdvals(product)
            spectrum = torch.sort(singular.square()).values.float().cpu().numpy()
        return dict(view=view, rows=bounds, sha256=digest, sketch=padded, spectrum=spectrum, delta=delta)

    def write(self, path, meta):
        records = sorted(self.records, key=lambda record: record["view"].name)
        n = len(records)
        spectra = [record["spectrum"] for record in records]
        tensors = {
            "sketch": np.stack([record["sketch"] for record in records]) if n else np.empty((0, self.k, self.k), np.float32),
            "rows": np.asarray([record["rows"] for record in records], dtype=np.int64).reshape(n, 2),
            "shape": np.asarray([record["view"].matrix_shape for record in records], dtype=np.int64).reshape(n, 2),
            "delta_scalars": np.asarray([[record["delta"][key] for key in ("frac_identical", "rel_update_norm", "rank")] for record in records], dtype=np.float32).reshape(n, 3),
            "delta_top_sv": np.asarray([record["delta"]["top_singular_values"] for record in records], dtype=np.float32).reshape(n, 16),
        }
        if self.tier != "full_weights":
            tensors.update(spectrum_values=np.concatenate(spectra) if n else np.empty(0, np.float32),
                           spectrum_offsets=np.asarray([0, *np.cumsum([len(s) for s in spectra])], dtype=np.int64))
        metadata = dict(meta, tier=self.tier, coverage=self.coverage,
                        names=[record["view"].name for record in records],
                        geometry=[record["view"].geometry for record in records],
                        component=[record["view"].component for record in records],
                        sha256=[record["sha256"] for record in records],
                        delta_status=[record["delta"]["status"] for record in records],
                        delta_confidence=[record["delta"]["rank_confidence"] for record in records])
        temporary = _atomic_path(path)
        try:
            save_file(tensors, str(temporary), metadata={key: value if isinstance(value, str) else json.dumps(value) for key, value in metadata.items()})
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


_EIGS_DTYPE = h5py.vlen_dtype(np.dtype("float32"))


class _Spectra:
    """Full-weight spectra file: aligned `/layers` columns plus `/eigs`.

    Streaming writers (`add`/`add_result`) need resizable, hence chunked,
    datasets. A complete batch (`add_results`) knows its record count and uses
    fixed-size contiguous datasets: identical names, dtypes and values, without
    a mostly empty 1,024-record chunk per scalar column in small models.
    """

    def __init__(self, path, compute_device, measurement=None):
        self.path, self.temporary = path, _atomic_path(path)
        self.compute_device = compute_device
        self.handle = h5py.File(self.temporary, "w")
        self.layers = self.handle.create_group("layers")
        self.eigs = None  # Created by the first streaming record or the batch write.
        self.tiled_qr_views = []
        self.measured_devices = set()
        self.config = dict(measurement) if measurement is not None else measurement_config(SimpleNamespace(analysis_source="checkpoint"))
        self.handle.attrs.update(format_version=FORMAT_VERSION, numerics_version=NUMERICS_VERSION,
                                 measurement_config_json=json.dumps(self.config, sort_keys=True),
                                 compute_device=str(compute_device))

    def measure(self, name, tensor, device):
        cfg = self.config
        result = compute_esd_for_weight(name, tensor, cfg["evals_thresh"], cfg["bins"],
                                        cfg["fix_fingers"], cfg["xmin_pos"], cfg["conv_norm"],
                                        cfg["filter_zeros"], cfg["use_svd"], True, device.index,
                                        tensor.numel(), cfg["compute_dtype"])
        if result is None:
            raise ValueError(f"No collector spectrum for view {name}")
        if result.get("compute_device") != str(device):
            raise ValueError("Collector spectrum used an unexpected compute device")
        return result

    def write_measurement(self, name, result):
        self.measured_devices.add(result["compute_device"])
        if result.pop("spectrum_solver", None) == "tiled_qr":
            self.tiled_qr_views.append(name)
        self.add_result(name, result)

    def add(self, name, tensor):
        self.write_measurement(name, self.measure(name, tensor, self.compute_device))

    def _streaming_datasets(self):
        if self.eigs is None:
            self.layers.create_dataset("longname", (0,), maxshape=(None,), dtype=h5py.string_dtype())
            self.eigs = self.handle.create_dataset("eigs", (0,), maxshape=(None,), dtype=_EIGS_DTYPE)

    def add_result(self, name, result):
        self._streaming_datasets()
        index = len(self.eigs)
        values = {key: value for key, value in result.items()
                  if key not in ("eigs", "longname") and isinstance(value, (str, int, float, bool, np.number))}
        for key, value in values.items():
            if "/" in key or not key:
                raise ValueError("Invalid spectrum metric name")
            if key not in self.layers:
                string = isinstance(value, str)
                dataset = self.layers.create_dataset(key, (index,), maxshape=(None,),
                                                     dtype=h5py.string_dtype() if string else "f8")
                if index:
                    dataset[:] = "" if string else np.nan
        for key, dataset in self.layers.items():
            if key == "longname":
                continue
            dataset.resize(index + 1, axis=0)
            dataset[index] = values.get(key, "" if h5py.check_string_dtype(dataset.dtype) else np.nan)
        names = self.layers["longname"]
        names.resize(index + 1, axis=0)
        names[index] = name
        self.eigs.resize(index + 1, axis=0)
        self.eigs[index] = np.asarray(result["eigs"], dtype=np.float32)

    def add_results(self, results):
        """Write a complete bundle once, with one write per scalar/string column."""
        if self.eigs is not None:
            raise ValueError("Batch spectrum writing requires an empty file")
        results = list(results)
        if not results:
            return
        rows = [{key: value for key, value in result.items()
                 if key not in ("eigs", "longname") and isinstance(value, (str, int, float, bool, np.number))}
                for _, result in results]
        kinds = {}  # A column's dtype follows its first value, as in streaming writes.
        for values in rows:
            for key, value in values.items():
                if "/" in key or not key:
                    raise ValueError("Invalid spectrum metric name")
                kinds.setdefault(key, h5py.string_dtype() if isinstance(value, str) else "f8")
        count = len(results)
        self.layers.create_dataset("longname", (count,), dtype=h5py.string_dtype())[:] = [
            name for name, _ in results]
        for key, kind in kinds.items():
            dataset = self.layers.create_dataset(key, (count,), dtype=kind)
            missing = "" if h5py.check_string_dtype(dataset.dtype) else np.nan
            dataset[:] = [values.get(key, missing) for values in rows]
        self.eigs = self.handle.create_dataset("eigs", (count,), dtype=_EIGS_DTYPE)
        # h5py treats equal-length object arrays as a 2D broadcast, even for
        # a variable-length dataset. Keep its per-spectrum assignment path.
        for index, (_, result) in enumerate(results):
            self.eigs[index] = np.asarray(result["eigs"], dtype=np.float32)

    def close(self, publish=False):
        if publish and self.eigs is None:
            # A published file always has the two record datasets readers open.
            self.layers.create_dataset("longname", (0,), dtype=h5py.string_dtype())
            self.eigs = self.handle.create_dataset("eigs", (0,), dtype=_EIGS_DTYPE)
        if publish:
            if self.tiled_qr_views:
                self.handle.attrs["tiled_qr_views_json"] = json.dumps(self.tiled_qr_views)
            if len(self.measured_devices) > 1:
                self.handle.attrs["compute_device"] = "mixed"
                self.handle.attrs["compute_devices_json"] = json.dumps(sorted(self.measured_devices))
        self.handle.close()
        if publish:
            os.replace(self.temporary, self.path)
        self.temporary.unlink(missing_ok=True)


class _SpectrumGroup:
    """Compute independent spectra on fixed devices and commit in native view order."""

    def __init__(self, writer, devices, max_bytes):
        self.writer, self.devices, self.max_bytes = writer, devices, max_bytes
        self.queue, self.queued_bytes, self.next_device = deque(), 0, 0
        self.device_tasks = [[] for _ in devices]
        self.workers = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"spectrum-{i}")
            for i in range(len(devices))
        ]

    def _write_oldest(self):
        commit, result, size = self.queue.popleft()
        self.queued_bytes -= size
        commit(result.result() if isinstance(result, Future) else result)

    def reserve(self, size):
        while self.queue and (len(self.queue) >= 2 * len(self.devices)
                              or self.queued_bytes + size > self.max_bytes):
            self._write_oldest()

    def submit_layer(self, size, calculate, commit):
        # Each device owns one serial executor. Prefer one whose previous layer has finished.
        ranks = [(self.next_device + i) % len(self.devices) for i in range(len(self.devices))]
        rank = min(ranks, key=lambda i: sum(not f.done() for f in self.device_tasks[i]))
        self.device_tasks[rank] = [f for f in self.device_tasks[rank] if not f.done()]
        self.next_device = (rank + 1) % len(self.devices)
        future = self.workers[rank].submit(calculate, self.devices[rank])
        self.device_tasks[rank].append(future)
        self.queue.append((commit, future, size))
        self.queued_bytes += size
        while self.queue and self.queue[0][1].done():
            self._write_oldest()

    def add(self, name, tensor, *, primary_weight=None):
        size = tensor.untyped_storage().nbytes()
        self.reserve(size)
        rank = self.next_device
        self.next_device = (rank + 1) % len(self.devices)
        weight = primary_weight if rank == 0 and primary_weight is not None else tensor
        task = (name, weight, self.devices[rank])
        # Keep the primary device on the caller so it never runs a solve
        # in parallel with the sketch calculation on that same device.
        result = (self.workers[rank].submit(self.writer.measure, *task)
                  if rank else self.writer.measure(*task))
        self.queue.append((partial(self.writer.write_measurement, name), result, size))
        self.queued_bytes += size
        while self.queue:
            first = self.queue[0][1]
            if isinstance(first, Future) and not first.done():
                break
            self._write_oldest()

    def finish(self):
        while self.queue:
            self._write_oldest()

    def close(self):
        for executor in self.workers:
            executor.shutdown(wait=True, cancel_futures=True)


def _metadata(identity, parent, k, height, stats, elapsed):
    metadata = dict(repo_id=identity["repo_id"], revision=identity["revision"],
                parent={key: parent[key] for key in ("repo_id", "revision")} if parent else None,
                sketch_k=k, sketch_seed=SKETCH_SEED, row_block=height,
                evidence_version=EVIDENCE_VERSION, elapsed_seconds=elapsed, **stats)
    if layout := identity.get("gguf", {}).get("layout_sha256"):
        metadata["gguf_layout"] = {"sha256": layout}
    return metadata


def _measure_prefetched(views, sources, parent_sources, parent_views, parent_cache,
                        heights, records, spectra, manifest, device, window, max_bytes,
                        delta_blocks, full_delta, cache_self, profile=None):
    groups = [list(group) for _, group in groupby(
        sorted(views, key=lambda view: (view.sources, view.name)), key=lambda view: view.sources)]

    def timed(key, call, *args):
        if profile is None:
            return call(*args)
        started = time.perf_counter()
        try:
            return call(*args)
        finally:
            profile[key] += time.perf_counter() - started

    def move_to_device(tensor, target):
        if profile is None or target.type != "cuda" or tensor.device.type != "cpu":
            return _to_compute(tensor, target)
        started = time.perf_counter()
        moved = _to_compute(tensor, target)
        elapsed = time.perf_counter() - started
        if profile["copy_calls"] == 0:
            profile["first_copy_seconds"] = elapsed
        profile["copy_calls"] += 1
        profile["copy_bytes"] += tensor.numel() * tensor.element_size()
        profile["copy_seconds"] += elapsed
        return moved

    def parent_requests(group):
        if parent_sources is None:
            return
        for view in group:
            other = parent_views.get(view.name)
            if other is None or other.matrix_shape[1] != view.matrix_shape[1]:
                continue
            for height in heights:
                # Full-matrix lab deltas remain uncached and on demand.
                if height is None or height not in delta_blocks:
                    continue
                bounds = row_block_bounds(view.matrix_shape[0], height)
                if row_block_bounds(other.matrix_shape[0], height) == bounds:
                    yield view.name, height, other, bounds

    def estimate(group):
        total = 0
        for name in group[0].sources:
            entry = sources.entries[name]
            total += entry.end - entry.start
            if name in sources.ggml_types:
                total += _numel(entry.shape) * _DTYPE_BYTES[entry.dtype]
        for _, _, other, bounds in parent_requests(group):
            entry = parent_sources.entries[other.sources[0]]
            plain = other.decode == "plain" and other.geometry != "lora_product"
            transposed = other.slice_index is not None and _expert_transpose(
                other.sources[0], entry.shape[1:], parent_sources.manifest.get("config", {}))
            if plain and not transposed:
                # Stored bytes, conversion and decoded fp32 block workspaces.
                total += (bounds[1] - bounds[0]) * other.matrix_shape[1] * (2 * _DTYPE_BYTES[entry.dtype] + 8)
            else:
                # Existing packed/adapter/transposed decoders may read full
                # sources. Include those reads and full decode workspaces.
                total += 2 * sum(parent_sources.entries[name].end-parent_sources.entries[name].start
                                 for name in other.sources)
                total += math.prod(other.matrix_shape) * 16
        return total

    def load(group):
        child = sources.full(group[0])
        parents = {(name, height): _read_parent_block(parent_sources, other, bounds, parent_cache)
                   for name, height, other, bounds in parent_requests(group)}
        return child, parents

    def submit_layer(view, full):
        # Keep decoded inputs private to this view, including views sharing packed sources.
        # Account for source storage, host decoding/hashing, companions and sketch QR workspace.
        rows, cols = view.matrix_shape
        decoded = 4 * cols * sum(rows if h is None else min(rows, h) for h in records)
        source_bytes = sum(sources.entries[n].end - sources.entries[n].start for n in view.sources)
        size = 2 * source_bytes + 4 * decoded + 3 * max(rows, cols) * SKETCH_K_MAX * 8
        spectra.reserve(size)
        host_started = time.perf_counter() if profile is not None else None
        cpu_full, stored_full, factors_full = timed("decode_seconds", sources.block, view, (0, rows), full)
        blocks = []
        dtype = sources.entries[view.sources[0]].dtype
        for height, result in records.items():
            bounds = (0, rows) if height is None else row_block_bounds(rows, height)
            lo, hi = bounds
            if height is None:
                block, stored = cpu_full, stored_full
            elif view.decode == "plain" and view.geometry != "lora_product":
                block = cpu_full[lo:hi]
                stored = stored_full[lo:hi] if stored_full is not None else None
            else:
                block, stored, _ = timed("decode_seconds", sources.block, view, bounds, full)
            digest = timed("block_hash_seconds", result.claim, view, bounds, stored, block, dtype)
            if digest is not None:
                blocks.append((result, height, bounds, block, digest))
        if profile is not None:
            profile["decode_and_hash_seconds"] += time.perf_counter() - host_started
        if not blocks:
            return
        conv_weight = None
        if view.geometry == "conv_flat":
            name = view.sources[0]
            conv_weight = full[name] if full is not None else stored_full.reshape(sources.entries[name].shape)

        def calculate(assigned):
            output = []
            spectrum = None
            with torch.cuda.device(assigned) if assigned.type == "cuda" else nullcontext():
                full_device = _view_device(cpu_full, assigned)
                resident = None
                for result, height, bounds, block, digest in blocks:
                    target = full_device if height is None else assigned
                    if height is not None and resident is not None:
                        weight = resident[bounds[0]:bounds[1]]
                    else:
                        weight = move_to_device(block, target)
                    if height is None and target == assigned and view.decode == "plain" and view.geometry != "lora_product":
                        resident = weight
                    factors = None
                    if factors_full is not None and height is not None:
                        lo, hi = bounds
                        factors = tuple(move_to_device(f, target) for f in (factors_full[0][lo:hi], factors_full[1]))
                    record = timed("sketch_and_row_seconds", result.measure, view, bounds, weight,
                                   factors, _no_delta(), digest)
                    output.append((result, record))
                    if height is None:
                        source = conv_weight if conv_weight is not None else weight
                        spectrum = timed("full_spectrum_seconds", spectra.writer.measure, view.name, source, assigned)
                        if profile is not None:
                            profile["spectra"] += 1
                            profile["spectra_received_cpu"] += int(source.device.type == "cpu")
            return output, spectrum

        def commit(measurement):
            output, spectrum = measurement
            for result, record in output:
                result.records.append(record)
            if spectrum is not None:
                timed("spectrum_write_seconds", spectra.writer.write_measurement, view.name, spectrum)

        spectra.submit_layer(size, calculate, commit)

    def measure_view(view, full, parents):
        plain = view.decode == "plain" and view.geometry != "lora_product"
        cpu_full, stored_full, factors_full = sources.block(view, (0, view.matrix_shape[0]), full)
        current_device = _view_device(cpu_full, device)
        gpu_full = _to_compute(cpu_full, current_device)
        gpu_factors = tuple(_to_compute(factor, current_device) for factor in factors_full) if factors_full is not None else None
        for height, result in records.items():
            bounds = (0, view.matrix_shape[0]) if height is None else row_block_bounds(view.matrix_shape[0], height)
            # A full-matrix workspace fallback must not move its small,
            # independently bounded companion computations off CUDA.
            block_device = current_device if height is None else device
            if height is None:
                cpu_block, stored, factors = cpu_full, stored_full, factors_full
                block = gpu_full
            elif plain:
                cpu_block = cpu_full[bounds[0]:bounds[1]]
                stored = stored_full[bounds[0]:bounds[1]] if stored_full is not None else None
                factors = None
                block = (gpu_full[bounds[0]:bounds[1]] if block_device == current_device
                         else _to_compute(cpu_block, block_device))
            else:
                # Decode/hash the canonical host block for packed and
                # adapter layouts; do not change F32 product rounding.
                cpu_block, stored, factors = sources.block(view, bounds, full)
                block = _to_compute(cpu_block, block_device)
            if gpu_factors is not None:
                factors = (gpu_factors[0][bounds[0]:bounds[1]], gpu_factors[1])
            delta = _selected_delta(block, view, bounds, parent_sources, parent_views,
                                    parent_cache, height, block_device, delta_blocks, full_delta,
                                    parent_block=parents.get((view.name, height)))
            kept = result.add(view, bounds, block, stored, factors,
                              sources.entries[view.sources[0]].dtype, delta, host_block=cpu_block)
            if parent_cache is not None and cache_self and height in delta_blocks:
                parent_cache.put(manifest, view.name, bounds, stored if plain else cpu_block.float())
            if kept and height is None and spectra is not None:
                if view.geometry == "conv_flat":
                    # Collector conv normalization needs the original 4D
                    # stored weight, not the flattened view used by hashes.
                    weight = full[view.sources[0]] if full is not None else stored_full.reshape(sources.entries[view.sources[0]].shape)
                else:
                    weight = block
                if isinstance(spectra, _SpectrumGroup):
                    host = weight if view.geometry == "conv_flat" else cpu_full
                    spectra.add(view.name, host, primary_weight=weight)
                else:
                    spectra.add(view.name, weight)

    def measure(group, payload):
        full, parents = payload if payload is not None else (None, {})
        for view in group:
            if isinstance(spectra, _SpectrumGroup) and parent_sources is None and parent_cache is None:
                submit_layer(view, full)
            else:
                measure_view(view, full, parents)

    loader = SourcePrefetch(groups, load, estimate, window=window, max_bytes=max_bytes)
    try:
        while True:
            try:
                group, payload = timed("source_wait_seconds", loader.next)
            except StopIteration:
                break
            measure(group, payload)
            # Release the current group's host/device references before the
            # next payload becomes current; never retain three source groups.
            del group, payload
    finally:
        loader.close()


def _measure_row_blocks(views, sources, parent_sources, parent_views, cache, records, manifest,
                device, window, max_bytes, delta_blocks, full_delta, cache_self):
    groups = [list(group) for _, group in groupby(
        sorted(views, key=lambda view: (view.sources, view.name)), key=lambda view: view.sources)]

    def load(group):
        return [sources.block(view, row_block_bounds(view.matrix_shape[0])) for view in group]

    def estimate(group):
        # Conservative upper bound includes decoded and stored host blocks.
        # Exotic decoded layouts may require whole sources; do not prefetch those.
        if any(view.decode != "plain" or view.geometry == "lora_product"
               or (view.slice_index is not None and _expert_transpose(
                   view.sources[0], sources.entries[view.sources[0]].shape[1:],
                   sources.manifest.get("config", {}))) for view in group):
            return max_bytes + 1
        return sum(min(ROW_BLOCK, view.matrix_shape[0]) * view.matrix_shape[1] * 12 for view in group)

    loader = SourcePrefetch(groups, load, estimate, window=window, max_bytes=max_bytes)
    try:
        while True:
            try:
                group, payload = loader.next()
            except StopIteration:
                break
            if payload is None:
                payload = (sources.block(view, row_block_bounds(view.matrix_shape[0])) for view in group)
            for view, (host, stored, factors) in zip(group, payload):
                bounds = row_block_bounds(view.matrix_shape[0])
                block = _to_compute(host, device) if device.type == "cuda" else host
                delta = _selected_delta(block, view, bounds, parent_sources, parent_views,
                                        cache, ROW_BLOCK, device, delta_blocks, full_delta)
                records[ROW_BLOCK].add(view, bounds, block, stored, factors,
                                       sources.entries[view.sources[0]].dtype, delta, host_block=host)
                if cache is not None and cache_self and ROW_BLOCK in delta_blocks:
                    cache.put(manifest, view.name, bounds, stored if stored is not None else host.float())
            del group, payload, host, stored, factors, block
    finally:
        loader.close()


def fingerprint_model(manifest: dict, reader: HubReader, tier: str, out_dir: Path,
                      parent: dict | None = None, parent_cache: BlockCache | Path | None = None,
                      sketch_k: int = SKETCH_K_DEFAULT, all_experts: bool = False,
                      also_row_block_sizes: tuple[int, ...] = (), read_threads: int = 8,
                      compute_device: str = "cpu", prefetch_groups: int | None = None,
                      prefetch_bytes: int = 512*1024**2,
                      delta_blocks: tuple[int, ...] = (ROW_BLOCK,), full_delta: bool = False,
                      cache_self: bool = False, write_spectra: bool = True,
                      spectrum_devices: tuple[str, ...] = ()) -> Path:
    """Measure one pinned manifest, publishing the final full-weight marker last."""
    manifest = normalize_manifest(manifest)
    if tier not in ("row_blocks", "full_weights") or not 1 <= sketch_k <= SKETCH_K_MAX or read_threads < 1:
        raise ValueError("Invalid tier, sketch size, or read thread count")
    if any(type(height) is not int or height <= 0 for height in also_row_block_sizes):
        raise ValueError("Block heights must be positive integers")
    if any(type(height) is not int or height <= 0 for height in delta_blocks):
        raise ValueError("Delta block heights must be positive integers")
    if parent_cache is not None and not isinstance(parent_cache, BlockCache):
        parent_cache = BlockCache(parent_cache)
    device = _compute_device(compute_device)
    group_devices = tuple(_compute_device(value) for value in spectrum_devices)
    if group_devices and (tier != "full_weights" or not write_spectra or group_devices[0] != device
                          or any(other.type != device.type for other in group_devices)
                          or device.type == "cuda" and len(set(group_devices)) != len(group_devices)):
        raise ValueError("Spectrum groups require full spectra and distinct allocated CUDA devices")
    window = (2 if device.type == "cuda" else 0) if prefetch_groups is None else prefetch_groups
    if type(window) is not int or window not in (0, 1, 2):
        raise ValueError("prefetch_groups must be 0, 1 or 2")
    if type(prefetch_bytes) is not int or prefetch_bytes < 1:
        raise ValueError("prefetch_bytes must be positive")
    started = time.monotonic()
    initial_resolves = reader.stats["resolves"]
    safe = safe_filename(f"{manifest['repo_id']}@{manifest['revision']}")
    out_dir = Path(out_dir)
    out = out_dir / f"{safe}.{tier}.fingerprint.safetensors"
    spectra = None
    try:
        with ThreadPoolExecutor(max_workers=read_threads) as pool:
            sources = _Sources(manifest, reader, pool)
            views, coverage = _plan_nonempty_views(sources.entries, manifest.get("config", {}), manifest.get("adapter_config"), all_experts)
            for record in coverage:
                if record["name"] in sources.ggml_types:
                    record["decode"] = "gguf_" + gguf_weights.storage_dtype(sources.ggml_types[record["name"]]).lower()
            parent_sources, parent_views = None, {}
            if parent is not None:
                parent_sources = _Sources(parent, reader, pool)
                planned, _ = _plan_nonempty_views(parent_sources.entries, parent.get("config", {}), parent.get("adapter_config"), all_experts)
                parent_views = {view.name: view for view in planned}
            heights = [None] if tier == "full_weights" else [ROW_BLOCK]
            if tier == "full_weights":
                heights += sorted(set(also_row_block_sizes))
                if write_spectra:
                    spectra = _Spectra(out_dir / f"{safe}.full_weights.spectra.h5", device)
            records = {height: _Records(coverage, sketch_k, "full_weights" if height is None else ("row_blocks" if height == ROW_BLOCK else f"row_blocks_{height}")) for height in heights}
            if tier == "full_weights" and (device.type == "cuda" or window or group_devices):
                # A single CUDA solver can overlap host preparation and writes with its next layer.
                if (not group_devices and device.type == "cuda" and window == 2 and spectra is not None
                        and parent_sources is None and parent_cache is None):
                    group_devices = (device,)
                group = _SpectrumGroup(spectra, group_devices, 8 * prefetch_bytes) if group_devices else None
                profile_slot = os.environ.get("ZOO_VOYAGER_LAYER_PROFILE_SLOT", "")
                profile = (Counter() if profile_slot.isascii() and profile_slot.isdecimal() and device.type == "cuda"
                           and len(group_devices) == 1 and parent_sources is None and parent_cache is None else None)
                try:
                    _measure_prefetched(views, sources, parent_sources, parent_views, parent_cache,
                                        heights, records, group or spectra, manifest, device, window, prefetch_bytes,
                                        delta_blocks, full_delta, cache_self, profile)
                    if group:
                        group.finish()
                    if profile is not None:
                        print(json.dumps(dict(layer_profile=dict(profile), slot=int(profile_slot),
                                              elapsed_seconds=round(time.monotonic() - started, 3))), flush=True)
                finally:
                    if group:
                        group.close()
                views = []
            if tier == "row_blocks":
                _measure_row_blocks(views, sources, parent_sources, parent_views, parent_cache, records,
                            manifest, device, window, prefetch_bytes, delta_blocks, full_delta, cache_self)
                views = []
            previous_sources, full = None, None
            # Grouping bounds the full-source cache to one weight/factor group.
            for view in sorted(views, key=lambda view: (view.sources, view.name)):
                if tier == "full_weights" and previous_sources != view.sources:
                    full = None
                    full = sources.full(view)
                    previous_sources = view.sources
                for height, result in records.items():
                    bounds = (0, view.matrix_shape[0]) if height is None else row_block_bounds(view.matrix_shape[0], height)
                    block, stored, factors = sources.block(view, bounds, full)
                    delta = _selected_delta(block, view, bounds, parent_sources, parent_views,
                                            parent_cache, height, device, delta_blocks, full_delta)
                    kept = result.add(view, bounds, block, stored, factors, sources.entries[view.sources[0]].dtype, delta)
                    if parent_cache is not None and cache_self and height in delta_blocks:
                        parent_cache.put(manifest, view.name, bounds, stored if stored is not None else block.float())
                    if kept and height is None and spectra is not None:
                        weight = full[view.sources[0]] if view.geometry == "conv_flat" else block
                        spectra.add(view.name, weight)
            stats = dict(bytes_read=sources.bytes_read + (parent_sources.bytes_read if parent_sources else 0),
                         range_reads=sources.range_reads + (parent_sources.range_reads if parent_sources else 0),
                         resolves=reader.stats["resolves"] - initial_resolves)
            for height in heights:
                if height is None:
                    continue
                result = records[height]
                path = out_dir / f"{safe}.{result.tier}.fingerprint.safetensors"
                result.write(path, _metadata(manifest, parent, sketch_k, height, stats, time.monotonic() - started))
            if tier == "full_weights":
                if write_spectra:
                    spectra.close(publish=True)
                    spectra = None
                else:
                    out = out.with_name(out.name + ".staged")
                records[None].write(out, _metadata(manifest, parent, sketch_k, ROW_BLOCK, stats, time.monotonic() - started))
            return out
    finally:
        if spectra is not None:
            spectra.close()


def fingerprint_tensors(named_tensors: Iterable[tuple[str, torch.Tensor]], out_path: Path,
                        identity: dict, sketch_k: int = SKETCH_K_DEFAULT) -> Path:
    """Write plain row-block views directly from tensors without checkpoint I/O."""
    if not all(identity.get(key) for key in ("repo_id", "revision")):
        raise ValueError("identity requires repo_id and revision")
    if not 1 <= sketch_k <= SKETCH_K_MAX:
        raise ValueError("Invalid sketch size")
    started = time.monotonic()
    records = _Records([], sketch_k, "row_blocks")
    names = set()
    for name, tensor in named_tensors:
        if name in names:
            raise ValueError("Duplicate input tensor identity")
        names.add(name)
        dtype = _TORCH_DTYPES.get(tensor.dtype)
        if dtype is None:
            raise ValueError("Unsupported input dtype")
        entry = TensorEntry(name, dtype, tuple(tensor.shape), "", 0, tensor.numel() * tensor.element_size())
        # Plan each input independently: caller tensors are already decoded,
        # so adapter factors and quantization scale pairs are never synthesized.
        views, coverage = _plan_nonempty_views({name: entry}, {}, all_experts=True)
        records.coverage.extend(coverage)
        records.by_source.update({record["name"]: record for record in coverage})
        for view in views:
            bounds = row_block_bounds(view.matrix_shape[0])
            stored = tensor.detach().cpu()
            if view.slice_index is not None:
                stored = stored[view.slice_index]
            stored = stored.reshape(-1, view.matrix_shape[1])
            if "gate_up_proj" in view.sources[0] and "gate_up_proj" not in view.name:
                half = view.matrix_shape[0]
                stored = stored[:half] if "gate_proj" in view.name else stored[half:]
            stored = stored.reshape(view.matrix_shape)[bounds[0]:bounds[1]].contiguous()
            records.add(view, bounds, stored.float(), stored, None, dtype, _no_delta())
    return records.write(Path(out_path), _metadata(identity, None, sketch_k, ROW_BLOCK,
                         dict(bytes_read=0, range_reads=0, resolves=0), time.monotonic() - started))


def load_fingerprint(path: Path) -> Fingerprint:
    path = Path(path)
    with safe_open(path, framework="numpy") as handle:
        meta = {key: value if key in {"repo_id", "revision", "tier", "evidence_version"} else json.loads(value)
                for key, value in handle.metadata().items()}
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    meta = normalize_fingerprint_metadata(meta)
    names = meta["names"]
    if meta["tier"] == "full_weights":
        spectra_path = companion_spectra_path(path)
        with h5py.File(spectra_path, "r") as handle:
            indices = {name: index for index, name in enumerate(handle["layers/longname"].asstr()[:])}
            spectra = [np.asarray(handle["eigs"][indices[name]], dtype=np.float32) for name in names]
    else:
        values, offsets = tensors["spectrum_values"], tensors["spectrum_offsets"]
        if (offsets.shape != (len(names) + 1,) or offsets[0] != 0
                or offsets[-1] != len(values) or (np.diff(offsets) < 0).any()):
            raise ValueError("Invalid spectrum offsets")
        spectra = [values[first:last] for first, last in zip(offsets[:-1], offsets[1:])]
    scalars = tensors["delta_scalars"]
    delta = {key: scalars[:, index] for index, key in enumerate(("frac_identical", "rel_update_norm", "rank"))}
    delta.update(top_sv=tensors["delta_top_sv"], status=np.asarray(meta["delta_status"]),
                 confidence=np.asarray(meta["delta_confidence"]))
    return Fingerprint(names, meta["geometry"], meta["component"], tensors["rows"], tensors["shape"],
                       tensors["sketch"], meta["sha256"], spectra, delta, meta["coverage"], meta, path)


_VIEW_RECORD_FIELDS = ("names", "geometry", "component", "sha256", "delta_status", "delta_confidence")


@dataclass
class FingerprintViews:
    """A fingerprint's per-view records without its sketches or spectra.

    Database builds need view identities, shapes, block hashes, measured delta
    scalars and coverage. Reading only these keeps build memory and I/O
    proportional to the number of views instead of the evidence bytes.
    """
    names: list[str]
    geometry: list[str]
    component: list[str]
    rows: np.ndarray
    shape: np.ndarray
    sha256: list[str]
    delta: dict[str, np.ndarray]
    meta: dict
    path: Path
    coverage_json: str

    @property
    def coverage(self) -> list[dict]:
        """Parsed on request: only the fingerprint chosen for a model needs it."""
        return json.loads(self.coverage_json)


def load_fingerprint_views(path: Path) -> FingerprintViews:
    """Read and validate a fingerprint's view records without its sketches or spectra.

    `meta` holds identity and settings fields; per-view lists and coverage are
    exposed through the dataclass fields instead. Structure is still checked
    without reading values: required tensors are present, sketches and delta
    vectors have one row per view, row-block spectrum offsets are consistent, and
    a full-weight companion has one aligned eigenvalue record per listed name and
    covers every view.
    """
    path = Path(path)
    with safe_open(path, framework="numpy") as handle:
        keys = set(handle.keys())
        missing_tensors = {"rows", "shape", "sketch", "delta_scalars", "delta_top_sv"} - keys
        if missing_tensors:
            raise ValueError(f"Fingerprint lacks tensors {sorted(missing_tensors)}: {path}")
        sketch_rows = handle.get_slice("sketch").get_shape()[0]
        top_rows = handle.get_slice("delta_top_sv").get_shape()[0]
        raw = handle.metadata()
        rows, shape, scalars = (handle.get_tensor(key) for key in ("rows", "shape", "delta_scalars"))
        has_offsets = {"spectrum_offsets", "spectrum_values"} <= keys
        offsets = handle.get_tensor("spectrum_offsets") if has_offsets else None
        value_count = handle.get_slice("spectrum_values").get_shape()[0] if has_offsets else None
    records = {key: json.loads(raw[key]) for key in _VIEW_RECORD_FIELDS}
    meta = normalize_fingerprint_metadata({
        key: value if key in {"repo_id", "revision", "tier", "evidence_version"} else json.loads(value)
        for key, value in raw.items() if key not in _VIEW_RECORD_FIELDS and key != "coverage"})
    names = records["names"]
    count = len(names)
    if (any(len(records[key]) != count for key in _VIEW_RECORD_FIELDS)
            or rows.shape != (count, 2) or shape.shape != (count, 2) or scalars.shape != (count, 3)
            or sketch_rows != count or top_rows != count):
        raise ValueError(f"Unaligned fingerprint view records: {path}")
    if meta["tier"] == "full_weights":
        with h5py.File(companion_spectra_path(path), "r") as handle:
            longnames = handle["layers/longname"].asstr()[:]
            if handle["eigs"].shape != (len(longnames),):
                raise ValueError(f"Companion spectra records are not aligned: {path}")
            missing = set(names) - set(longnames)
        if missing:
            raise ValueError(f"Companion spectra lack {len(missing)} fingerprint views: {path}")
    elif (offsets is None or offsets.shape != (count + 1,) or offsets[0] != 0
          or offsets[-1] != value_count or (np.diff(offsets) < 0).any()):
        raise ValueError("Invalid spectrum offsets")
    delta = {key: scalars[:, index] for index, key in enumerate(("frac_identical", "rel_update_norm", "rank"))}
    delta.update(status=np.asarray(records["delta_status"]), confidence=np.asarray(records["delta_confidence"]))
    return FingerprintViews(names, records["geometry"], records["component"], rows, shape,
                            records["sha256"], delta, meta, path, raw["coverage"])
