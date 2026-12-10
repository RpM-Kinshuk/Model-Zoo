"""Inspect a bounded GGUF header and decode its packed tensor ranges."""

import hashlib
import math
from pathlib import Path
import re
import struct

from .safetensors_header import TensorEntry, decode_plain


MAX_HEADER = 64 * 1024 * 1024
_SPLIT = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf")
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
            7: "?", 10: "Q", 11: "q", 12: "d"}
_PLAIN = {0: "F32", 1: "F16", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16"}


class GGUFError(ValueError):
    """A layout cannot safely be used for native measurement."""


class _NeedMore(Exception):
    pass


class _Header:
    def __init__(self, raw):
        self.raw = memoryview(raw)
        self.position = 0

    def take(self, size):
        end = self.position + size
        if end > MAX_HEADER:
            raise GGUFError("header_limit")
        if end > len(self.raw):
            raise _NeedMore(end)
        value = self.raw[self.position:end]
        self.position = end
        return value

    def read(self, kind):
        return struct.unpack("<" + kind, self.take(struct.calcsize(kind)))[0]

    def string(self, *, read):
        raw = self.take(self.read("Q"))
        if read:
            try:
                return bytes(raw).decode("utf-8")
            except UnicodeDecodeError as error:
                raise GGUFError("invalid_utf8") from error

    def metadata(self, kind, *, read=False, depth=0):
        if kind in _SCALARS:
            return self.read(_SCALARS[kind])
        if kind == 8:
            return self.string(read=read)
        if kind != 9 or depth >= 2:
            raise GGUFError("invalid_metadata_type")
        element, count = self.read("I"), self.read("Q")
        if element in _SCALARS:
            self.take(struct.calcsize(_SCALARS[element]) * count)
        else:
            if count > MAX_HEADER // 8:
                raise GGUFError("header_limit")
            for _ in range(count):
                self.metadata(element, depth=depth + 1)


def select_shards(selected, filenames):
    first = min(name for name in selected if name.endswith(".gguf"))
    split = _SPLIT.fullmatch(first)
    if not split:
        return [first]
    prefix, _, count = split.groups()
    shards = [f"{prefix}-{index:05d}-of-{count}.gguf" for index in range(1, int(count) + 1)]
    if not shards or not set(shards).issubset(filenames):
        raise GGUFError("incomplete_split")
    return shards


def _quantization(kind):
    try:
        from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
        from gguf.quants import _type_traits
    except ImportError as error:
        raise GGUFError("decoder_unavailable") from error
    try:
        dtype = GGMLQuantizationType(kind)
        block, size = GGML_QUANT_SIZES[dtype]
    except (ValueError, KeyError) as error:
        raise GGUFError("unknown_tensor_type") from error
    return dtype, block, size, dtype in _type_traits or kind in _PLAIN


def packed_size(shape, kind):
    _, block, size, _ = _quantization(kind)
    if not shape or shape[-1] % block:
        raise GGUFError("invalid_tensor_block_alignment")
    return math.prod(shape) // block * size


def storage_dtype(kind):
    return _quantization(kind)[0].name


def decode(raw, kind, shape):
    if kind in _PLAIN:
        return decode_plain(raw, _PLAIN[kind], shape)
    import numpy as np
    import torch
    from gguf.quants import dequantize

    dtype, _, _, supported = _quantization(kind)
    if not supported:
        raise GGUFError("unsupported_tensor_type")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(*shape[:-1], -1)
    return torch.from_numpy(dequantize(packed, dtype).reshape(shape))


def inspect_header(raw, filename, file_size):
    header = _Header(raw)
    if header.take(4) != b"GGUF" or header.read("I") not in (2, 3):
        raise GGUFError("unsupported_version_or_endianness")
    count, metadata_count = header.read("Q"), header.read("Q")
    if count > MAX_HEADER // 24 or metadata_count > MAX_HEADER // 12:
        raise GGUFError("header_limit")
    metadata, descriptors, names = {}, [], set()
    for _ in range(metadata_count):
        key, kind = header.string(read=True), header.read("I")
        keep = key.startswith("split.") or key in {"general.alignment", "general.architecture"} or key.endswith(".expert_count")
        value = header.metadata(kind, read=keep)
        if keep:
            if key in metadata:
                raise GGUFError("duplicate_layout_metadata")
            metadata[key] = value
    for _ in range(count):
        name, rank = header.string(read=True), header.read("I")
        if not name or name in names or not 1 <= rank <= 4:
            raise GGUFError("invalid_tensor_identity")
        names.add(name)
        shape = tuple(reversed([header.read("Q") for _ in range(rank)]))
        kind, offset = header.read("I"), header.read("Q")
        if not all(shape):
            raise GGUFError("invalid_tensor_shape")
        _, _, _, supported = _quantization(kind)
        if rank >= 2 and not supported:
            raise GGUFError("unsupported_tensor_type")
        descriptors.append((name, shape, kind, offset, packed_size(shape, kind)))
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 1 <= alignment <= 1 << 20 or alignment & (alignment - 1):
        raise GGUFError("invalid_data_alignment")
    header.take((-header.position) % alignment)
    data_start = previous_end = header.position
    if data_start > file_size:
        raise GGUFError("tensor_outside_file")
    entries, kinds = {}, {}
    for name, shape, kind, offset, size in sorted(descriptors, key=lambda item: item[3]):
        start, end = data_start + offset, data_start + offset + size
        if offset % alignment or start < previous_end or end > file_size:
            raise GGUFError("tensor_outside_file_or_overlapping")
        entries[name] = TensorEntry(name, _PLAIN.get(kind, "F32"), shape, filename, start, end)
        kinds[name] = kind
        previous_end = end
    seal = {"header_sha256": hashlib.sha256(raw[:data_start]).hexdigest(), "header_bytes": data_start}
    return entries, kinds, metadata, seal


def read_header(reader, remote):
    limit = min(MAX_HEADER, remote.size)
    size = min(limit, 64 * 1024)
    while size:
        try:
            return inspect_header(reader.read(remote, 0, size), remote.filename, remote.size)
        except _NeedMore as error:
            if error.args[0] > limit or size == limit:
                break
            size = min(limit, max(2 * size, error.args[0]))
    raise GGUFError("truncated_or_oversized_header")


def inspect_saved_header(raw, remote):
    try:
        return inspect_header(raw, remote.filename, remote.size)
    except _NeedMore as error:
        raise GGUFError("truncated_or_oversized_header") from error


def check_split(headers):
    if len(headers) == 1 and not _SPLIT.fullmatch(headers[0][0]):
        if headers[0][1].get("split.count", 1) != 1:
            raise GGUFError("incomplete_split")
        return
    total = sum(count for _, _, count in headers)
    for index, (_, metadata, _) in enumerate(headers):
        if (metadata.get("split.no"), metadata.get("split.count"), metadata.get("split.tensors.count")) != (
                index, len(headers), total):
            raise GGUFError("split_metadata_mismatch")


def verify_shard(reader, remote, sealed):
    if remote.size != sealed["size"]:
        raise GGUFError("pinned_shard_size_changed")
    for key in ("sha256", "xet_hash"):
        expected, resolved = sealed.get(key), getattr(remote, key)
        if expected and resolved and expected != resolved:
            raise GGUFError("pinned_shard_identity_changed")
    checked = 0
    local = remote.local_path or (remote.url if Path(remote.repo_id).is_dir() else None)
    if local and (expected := sealed.get("sha256")):
        digest = hashlib.sha256()
        with Path(local).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                checked += len(block)
        if checked != sealed["size"] or digest.hexdigest() != expected:
            raise GGUFError("pinned_shard_payload_changed")
    raw = reader.read(remote, 0, sealed["header_bytes"])
    if hashlib.sha256(raw).hexdigest() != sealed["header_sha256"]:
        raise GGUFError("pinned_shard_header_changed")
    return checked + len(raw)
