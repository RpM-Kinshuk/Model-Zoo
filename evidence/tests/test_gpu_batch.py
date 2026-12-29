from collections import Counter
import json
import os
import threading

import h5py
import numpy as np
import pytest

from evidence import cli, gpu_batch
from evidence.fingerprint import load_fingerprint
from evidence.gpu_groups import GIB, Resources
from evidence.manifest import write_manifest


def _job(label, width, *, key=None):
    manifest = {"repo_id": key or label, "revision": "a" * 40, "access": "granted", "width": width}
    return {"repo_id": label}, manifest, {"all_experts": False}, []


def test_adaptive_batch_shares_devices_and_serializes_output_aliases(monkeypatch):
    monkeypatch.setattr(gpu_batch, "estimate", lambda manifest, *args, **kwargs: Resources(manifest["width"], 1, 2, 10))
    capacity = {f"cuda:{index}": 100 for index in range(4)}
    ready = threading.Barrier(3, timeout=5)
    lock = threading.Lock()
    occupied = set()
    groups = {}
    large_finished = threading.Event()

    def run(job, devices, error):
        assert not error
        name = job[0]["repo_id"]
        with lock:
            assert not occupied.intersection(devices)
            occupied.update(devices)
            groups[name] = devices
        if name == "alias":
            assert large_finished.is_set()
        else:
            ready.wait()
        with lock:
            occupied.difference_update(devices)
        if name == "large":
            large_finished.set()
        return name

    jobs = [_job("large", 4), _job("small1", 1), _job("small2", 1), _job("alias", 4, key="large")]
    assert list(gpu_batch.run_adaptive_batch(jobs, capacity, 40, 4, lambda job: job[1]["repo_id"], run)) == [
        "large", "small1", "small2", "alias"]
    assert len(groups["large"]) == 2
    assert len(groups["small1"]) == len(groups["small2"]) == 1
    assert not occupied


def test_adaptive_batch_charges_host_memory_until_worker_completion(monkeypatch):
    monkeypatch.setattr(gpu_batch, "estimate", lambda *args, **kwargs: Resources(1, 1, 2, 10))
    capacity = {"cuda:0": 100, "cuda:1": 100}
    already_running = threading.Lock()
    following_model = threading.Event()

    def run(job, devices, error):
        assert devices and not error
        assert already_running.acquire(blocking=False)
        try:
            if job[0]["repo_id"] == "model0":
                assert not following_model.wait(.1)
            else:
                following_model.set()
            return job[0]["repo_id"]
        finally:
            already_running.release()

    jobs = [_job(f"model{index}", 1) for index in range(5)]
    assert list(gpu_batch.run_adaptive_batch(jobs, capacity, 10, 2, lambda job: job[1]["repo_id"], run)) == [
        f"model{index}" for index in range(5)]


def test_adaptive_batch_rejects_colliding_output_identities():
    jobs = [_job("org/model", 1), _job("org--model", 1)]
    with pytest.raises(ValueError, match="same artifact"):
        list(gpu_batch.run_adaptive_batch(jobs, {"cuda:0": 100}, 40, 1, lambda _: "same-file",
                                         lambda *args: pytest.fail("colliding pin reached a worker")))


def test_adaptive_worker_preserves_an_existing_artifact_for_another_pin(local_manifest, tmp_path):
    from safetensors.numpy import save_file

    cli._init_worker(None, None)
    row = {"repo_id": local_manifest["repo_id"], "revision": local_manifest["revision"]}
    options = dict(out=str(tmp_path), tier="full_weights", sketch_k=16, all_experts=False,
                   also_row_block_sizes=(256,), with_parent=False, adaptive_gpus=True)
    artifact = cli._artifact(local_manifest, tmp_path, "full_weights")
    save_file({"rows": np.zeros(1)}, artifact, metadata={"repo_id": "org/different", "revision": "b" * 40})
    original = artifact.read_bytes()
    record, _ = cli._batch_job((row, local_manifest, options, ()))
    assert record["status"] == "failed" and "different checkpoint" in record["message"]
    assert artifact.read_bytes() == original


def test_leased_batch_worker_masks_unassigned_devices(monkeypatch):
    from torch import cuda

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,GPU-example,7")
    monkeypatch.setattr(cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(cli, "_init_worker", lambda factory, api, devices: None)
    monkeypatch.setattr(cli, "_batch_with_retry", lambda job: job[2])
    options = cli._leased_batch_job(_job("example", 2), ("cuda:2", "cuda:1"), "", None, None)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7,GPU-example"
    assert options["devices"] == ["cuda:0", "cuda:1"] and options["spectrum_gpus"] == 2


def test_adaptive_retry_sizes_the_recovered_manifest(local_manifest, tmp_path, monkeypatch):
    cli._init_worker(None, None)
    monkeypatch.setattr(cli, "_make_manifest", lambda *args: local_manifest)
    monkeypatch.setattr(cli, "fingerprint_model", lambda *args, **kwargs: pytest.fail("oversized retry reached CUDA"))
    monkeypatch.setattr(gpu_batch, "estimate", lambda *args, **kwargs: Resources(1, 2 * GIB, 4 * GIB, 2 * GIB))
    row = {"repo_id": local_manifest["repo_id"], "revision": local_manifest["revision"]}
    options = dict(out=str(tmp_path), tier="full_weights", sketch_k=16, delta_blocks=(256,), full_delta=False,
                   also_row_block_sizes=(256,), all_experts=False, with_parent=False, progress_dir=None,
                   retry_manifest=True, adaptive_retry_limits=({"cuda:0": GIB}, 8 * GIB))
    record, recovered = cli._batch_with_retry((row, dict(local_manifest, access="no_access"), options, ()))
    assert record["status"] == "failed" and "matrix workspace" in record["message"]
    assert recovered["revision"] == row["revision"]


def test_adaptive_retry_does_not_resolve_a_moving_reference(monkeypatch):
    cli._init_worker(None, None)
    monkeypatch.setattr(cli, "_make_manifest", lambda *args: pytest.fail("moving reference was read"))
    row = dict(repo_id="org/model", revision="main")
    manifest = dict(row, access="no_access")
    job = row, manifest, dict(retry_manifest=True, all_experts=False, progress_dir=None), ()

    def run(item, devices, error):
        assert not devices and error
        row, manifest, options, manifests = item
        return cli._batch_with_retry((row, manifest, dict(options, resource_error=error), manifests))

    ((record, refreshed),) = list(gpu_batch.run_adaptive_batch([job], {"cuda:0": GIB}, 4 * GIB, 1,
                                                               lambda _: "artifact", run))
    assert record["status"] == "failed" and "exact checkpoint revision" in record["message"]
    assert refreshed is None


def test_adaptive_batch_keeps_native_outputs_and_resume(local_manifest, parent_manifest, tmp_path, monkeypatch):
    manifest_dir = tmp_path / "manifests"
    for manifest in (local_manifest, parent_manifest):
        write_manifest(manifest, manifest_dir)
    models = tmp_path / "models.csv"
    rows = [(manifest["repo_id"], manifest["revision"]) for manifest in (local_manifest, parent_manifest)]
    rows.append((local_manifest["repo_id"], ""))
    models.write_text("repo_id,revision\n" + "".join(f"{repo},{revision}\n" for repo, revision in rows))
    args = ["batch", "--models", str(models), "--manifests", str(manifest_dir),
            "--measurement_mode", "full_weights", "--no-with_parent", "--no-parent_cache",
            "--also_row_block_sizes", "256", "--sketch_k", "16"]
    baseline, adaptive = tmp_path / "baseline", tmp_path / "adaptive"
    assert cli.main(args + ["--out", str(baseline), "--compute_device", "cpu", "--workers", "1"]) == 0

    # Exercise real process startup, artifact verification and resume on CPU.
    worker = cli._run_isolated_batch
    monkeypatch.setattr(cli, "_execution_policy", lambda *args: (["cuda:0", "cuda:1"], 2))
    capacity = {"cuda:0": 20 * GIB, "cuda:1": 20 * GIB}
    monkeypatch.setattr(gpu_batch, "available_resources", lambda _: (capacity, 40 * GIB))
    monkeypatch.setattr(cli, "_run_isolated_batch", lambda job, devices, error, **kw: worker(job, (), error, **kw))
    adaptive_args = args + ["--out", str(adaptive)]
    assert cli.main(adaptive_args) == 0

    for original in baseline.glob("*.fingerprint.safetensors"):
        left, right = load_fingerprint(original), load_fingerprint(adaptive / original.name)
        assert left.names == right.names and left.coverage == right.coverage
        assert left.meta["repo_id"] == right.meta["repo_id"] and left.meta["revision"] == right.meta["revision"]
        assert left.sha256 == right.sha256
        np.testing.assert_array_equal(left.shape, right.shape)
        np.testing.assert_array_equal(left.rows, right.rows)
        np.testing.assert_array_equal(left.sketch, right.sketch)
    for original in baseline.glob("*.spectra.h5"):
        with h5py.File(original) as left, h5py.File(adaptive / original.name) as right:
            np.testing.assert_array_equal(left["layers/longname"][:], right["layers/longname"][:])
            assert len(left["eigs"]) == len(right["eigs"])
            for values, expected in zip(left["eigs"], right["eigs"]):
                np.testing.assert_array_equal(values, expected)

    def counts(folder):
        summary = json.loads((folder / "summary.json").read_text())
        return Counter(model["status"] for model in summary["models"])

    assert counts(adaptive) == counts(baseline) == {"complete": 2, "skipped": 1}
    artifacts = {path: path.stat().st_mtime_ns for path in adaptive.iterdir()
                 if path.name.endswith((".safetensors", ".h5"))}
    assert len(artifacts) == 6
    capacity.update({device: 1 for device in capacity})
    assert cli.main(adaptive_args) == 0
    assert counts(adaptive) == {"skipped": 3}
    assert {path: path.stat().st_mtime_ns for path in artifacts} == artifacts
