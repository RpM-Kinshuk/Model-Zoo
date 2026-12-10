"""Per-layer fit metrics, with eigenvalues retained in their HDF5 files."""
import json

import h5py
import pandas as pd
from safetensors import safe_open

from evidence.compatibility import is_baseline_fingerprint

from .schema import LAYERS_COLUMNS, empty_table


_TEXT_COLUMNS = {"longname", "module_name", "weight_attribute", "slice", "fit_status"}


def _read(path, *, expected_names=None):
    with h5py.File(path, "r") as handle:
        group = handle["layers"]
        count = len(group["longname"])
        if any(dataset.shape != (count,) for dataset in group.values()):
            raise ValueError("Unaligned spectrum layer records")
        columns = {name: dataset.asstr()[:] if h5py.check_string_dtype(dataset.dtype) else dataset[:]
                   for name, dataset in group.items() if name in LAYERS_COLUMNS}
        if expected_names is not None and (
            len(handle["eigs"]) != count or len(expected_names) != count
            or len(set(expected_names)) != count or set(columns["longname"]) != set(expected_names)
        ):
            raise ValueError("Spectrum layers do not match the full-weight views")
    table = pd.DataFrame(columns)
    for name in _TEXT_COLUMNS & set(table.columns):
        table[name] = [value if value else None for value in table[name]]
    table["h5_index"] = range(count)
    return table


def _finish(tables):
    if not tables:
        return empty_table(LAYERS_COLUMNS)
    return (pd.concat(tables, ignore_index=True).reindex(columns=LAYERS_COLUMNS)
            .sort_values(["model_key", "h5_index"], kind="stable").reset_index(drop=True))


def build_direct_layers(models, views, data_root):
    """Index the spectra linked by direct full-weight measurements."""
    names_by_model = views.groupby("model_key")["name"].agg(set).to_dict()
    tables = []
    for model in models.itertuples():
        if not model.full_weight_spectra or not model.full_weight_fingerprint:
            continue
        path = data_root / model.full_weight_spectra
        if path.name == "metrics.h5" or not path.is_file():
            continue
        with safe_open(data_root / model.full_weight_fingerprint, framework="numpy") as fingerprint:
            expected_names = json.loads(fingerprint.metadata()["names"])
        table = _read(path, expected_names=expected_names)
        names = names_by_model.get(model.model_key, set())
        table["view_name"] = [name if name in names else None for name in table["longname"]]
        table["model_key"] = model.model_key
        tables.append(table)
    return _finish(tables)


def build_layers(packages):
    """One row per runner layer record in each full package's `esd/metrics.h5`.

    `h5_index` addresses that file's aligned `/layers` and `/eigs` records;
    `view_name` links to the fingerprint view table when the identity matches.
    """
    tables = []
    for folder, package in packages:
        if package["kind"] != "full":
            continue
        names = set()
        for name in package["files"]:
            if is_baseline_fingerprint(name):
                with safe_open(folder / name, framework="numpy") as h:
                    names.update(json.loads(h.metadata()["names"]))
        table = _read(folder / "esd/metrics.h5")
        count = len(table)
        modules = table.get("module_name", pd.Series([None] * count))
        attributes = table.get("weight_attribute", pd.Series([None] * count))
        slices = table.get("slice", pd.Series([None] * count))
        candidates = [".".join(part for part in (module, attribute) if part) + (piece or "")
                      for module, attribute, piece in zip(modules, attributes, slices)]
        table["view_name"] = [candidate if candidate in names else None for candidate in candidates]
        table["model_key"] = package["model_key"]
        tables.append(table)
    return _finish(tables)
