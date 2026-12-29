import h5py
import numpy as np
import pytest

from evidence.fingerprint import fingerprint_model, load_fingerprint_views
from evidence.hub import HubReader
from evidence.manifest import build_manifest, write_manifest
from zoo.build import build_zoo, open_tables


gguf = pytest.importorskip("gguf")


def write_gguf(path, weights, *, split=0, quantize=False):
    writer = gguf.GGUFWriter(path, "llama", split_max_tensors=split)
    for name, weight in weights.items():
        kind = gguf.GGMLQuantizationType.Q8_0
        if quantize:
            packed = gguf.quants.quantize(weight, kind)
            writer.add_tensor(name, packed, raw_dtype=kind)
        else:
            writer.add_tensor(name, weight)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("spectrum_devices", [(), ("cpu",)])
def test_gguf_tensor_ranges_feed_native_spectra_and_row_blocks(tmp_path, spectrum_devices):
    model = tmp_path / "source"
    model.mkdir()
    weight = np.random.default_rng(5).standard_normal((320, 32), dtype=np.float32)
    name = "blk.0.attn_q.weight"
    path = model / "weights.Q8_0.gguf"
    write_gguf(path, {name: weight}, quantize=True)
    write_gguf(model / "z-another-variant.gguf", {name: weight * 2})
    reader = HubReader()
    manifest = build_manifest(str(model), "main", reader, None)
    assert manifest["access"] == "granted"
    assert [entry["filename"] for entry in manifest["files"]] == [path.name]
    assert manifest["tensors"][0]["ggml_type"] == 8
    assert manifest["params_by_dtype"] == {"Q8_0": weight.size}

    output = tmp_path / "out"
    full = fingerprint_model(manifest, reader, "full_weights", output, also_row_block_sizes=(256,),
                             spectrum_devices=spectrum_devices)
    row, = output.glob("*.row_blocks.fingerprint.safetensors")
    fingerprint = load_fingerprint_views(row)
    assert fingerprint.names == [name]
    assert fingerprint.meta["gguf_layout"]["sha256"] == manifest["gguf"]["layout_sha256"]
    decoded = gguf.quants.dequantize(gguf.quants.quantize(weight, gguf.GGMLQuantizationType.Q8_0),
                                    gguf.GGMLQuantizationType.Q8_0)
    with h5py.File(full.with_name(full.name.replace(".fingerprint.safetensors", ".spectra.h5"))) as spectra:
        assert spectra["layers/longname"].asstr()[:].tolist() == [name]
        expected = np.linalg.svd(decoded.astype(np.float64), compute_uv=False) ** 2
        np.testing.assert_allclose(np.sort(spectra["eigs"][0]), np.sort(expected), rtol=2e-5)
    manifests = tmp_path / "manifests"
    write_manifest(manifest, manifests)
    database = build_zoo(manifests, [output], tmp_path / "builds/current", tmp_path)
    tables = open_tables(database)
    model_row, = tables["models"].to_dict("records")
    assert (model_row["revision"], model_row["weight_format"]) == (manifest["revision"], "gguf")
    assert tables["layers"]["longname"].tolist() == [name]
    assert tables["layers"]["h5_index"].tolist() == [0]


def test_gguf_split_variant_requires_every_shard(tmp_path):
    path = tmp_path / "weights.gguf"
    names = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"]
    weights = {name: np.ones((12, 32), dtype=np.float32) for name in names}
    write_gguf(path, weights, split=1)
    reader = HubReader()
    manifest = build_manifest(str(tmp_path), "main", reader, None)
    assert manifest["access"] == "granted"
    assert len(manifest["files"]) == 2
    assert [tensor["name"] for tensor in manifest["tensors"]] == names
    (tmp_path / manifest["files"][-1]["filename"]).unlink()
    incomplete = build_manifest(str(tmp_path), "main", HubReader(), None)
    assert incomplete["access"] == "metadata_only"
    assert incomplete["gguf"]["layout_status"] == "incomplete_split"


def test_gguf_detects_replaced_weights_behind_unchanged_header(tmp_path):
    model = tmp_path / "source"
    model.mkdir()
    path = model / "weights.gguf"
    write_gguf(path, {"linear.weight": np.ones((16, 32), dtype=np.float32)})
    reader = HubReader()
    manifest = build_manifest(str(model), "main", reader, None)
    offset = manifest["tensors"][0]["start"]
    with path.open("r+b") as stream:
        stream.seek(offset)
        stream.write(np.float32(2).tobytes())
    with pytest.raises(ValueError, match="pinned_shard_payload_changed"):
        fingerprint_model(manifest, reader, "row_blocks", tmp_path / "out")
