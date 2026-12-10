import json

import h5py
import pandas as pd
from safetensors.numpy import save_file

from zoo import layers


def test_direct_spectra_use_existing_model_and_hdf5_index(tmp_path):
    fingerprint = "pin.full_weights.fingerprint.safetensors"
    spectra = "pin.full_weights.spectra.h5"
    save_file({}, tmp_path / fingerprint, metadata={"names": json.dumps(["a.weight", "b.weight"])})
    with h5py.File(tmp_path / spectra, "w") as output:
        output.create_dataset("layers/longname", data=["b.weight", "a.weight"], dtype=h5py.string_dtype())
        output["layers/alpha"] = [2.25, 3.0]
        output["eigs"] = [[4.0, 1.0], [5.0, 1.0]]
    models = pd.DataFrame([{
        "model_key": "example/model", "full_weight_fingerprint": fingerprint, "full_weight_spectra": spectra,
    }])
    views = pd.DataFrame([{"model_key": "example/model", "name": "b.weight"}])
    result = layers.build_direct_layers(models, views, tmp_path)
    row = result.iloc[0]
    assert row.model_key == "example/model" and row.view_name == "b.weight"
    assert row.h5_index == 0 and row.alpha == 2.25
    assert result.iloc[1].view_name is None
