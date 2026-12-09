"""Бустинг с привязкой к кодам плюс три числа трансформера.

На учебных строках число трансформера взято со складки, где этой строки не было.
Проверка и тест считаются моделью, обученной на всех учебных строках.
"""

import gc
import json

import joblib
import numpy as np
import torch

from tgml.config import ROOT
from tgml.dataset import FEATURE_SETS, read_rows
from tgml.train import MedianModel, MultiModel, SnapModel, _mae, _parts, split_role
from tgml.transformer import TARGETS, StreetTransformer, TransformerModel

EXTRA = ("tf_lanes", "tf_p1", "tf_p2")
FOLDS = 5


def _roles(lon, lat):
    return np.asarray(
        [split_role(float(x), float(y)) for x, y in zip(lon, lat)],
        dtype=np.int64,
    )


def _load_transformer(path):
    """Поднимает уже обученный трансформер. Новых эпох здесь нет."""
    blob = torch.load(path, weights_only=False)
    model = TransformerModel(layers=4)
    model.net = StreetTransformer(dropout=0.1, layers=4)
    model.net.load_state_dict(blob["state"])
    model.net.eval()
    model.mean = blob["mean"]
    model.std = blob["std"]
    model.y_mean = blob["y_mean"]
    model.y_std = blob["y_std"]
    return model


def _write_pred(table, index, pred):
    for pos, name in enumerate(TARGETS):
        table[index, pos] = np.asarray(pred[name], dtype=np.float32)


def _round(scores):
    return {name: round(float(scores[name]), 4) for name in TARGETS}


def main():
    """Добавляет три прогноза трансформера к признакам и учит бустинг с привязкой к кодам."""
    pack = np.load(ROOT / "data/processed/transformer_seq_offset.npz", allow_pickle=False)
    kinds = np.asarray(pack["kinds"], dtype=np.int64)
    nums = np.asarray(pack["nums"], dtype=np.float32)
    target = np.column_stack([pack["lanes"], pack["p1"], pack["p2"]]).astype(np.float32)
    roles = _roles(pack["lon"], pack["lat"])
    rows = read_rows(ROOT / "data/processed/v3_neighbors.jsonl")
    if len(rows) != len(roles):
        raise SystemExit(
            f"Разное число строк: таблица {len(rows)}, последовательности {len(roles)}."
        )
    for pos in (0, len(rows) // 2, len(rows) - 1):
        if abs(rows[pos]["lon"] - float(pack["lon"][pos])) > 1e-4:
            raise SystemExit("Порядок таблицы и последовательностей не совпал.")
    train_idx = np.flatnonzero((roles != 0) & (roles != 1))
    pred = np.zeros((len(rows), 3), dtype=np.float32)
    for fold in range(FOLDS):
        hold = train_idx[roles[train_idx] % FOLDS == fold]
        keep = train_idx[roles[train_idx] % FOLDS != fold]
        print(f"складка {fold + 1}: учу {len(keep)}, пишу {len(hold)}", flush=True)
        model = TransformerModel(epochs=30, layers=4)
        model.fit_arrays(kinds[keep], nums[keep], target[keep])
        _write_pred(pred, hold, model.predict_arrays(kinds[hold], nums[hold]))
        del model
        gc.collect()
    full = _load_transformer(ROOT / "models/street_transformer.pt")
    for role in (0, 1):
        index = np.flatnonzero(roles == role)
        _write_pred(pred, index, full.predict_arrays(kinds[index], nums[index]))
    del full, kinds, nums
    gc.collect()
    for pos, row in enumerate(rows):
        for name, value in zip(EXTRA, pred[pos]):
            row[name] = float(value)
    parts = _parts(rows)
    base_features = FEATURE_SETS["v3_neighbors"]
    stack_features = base_features + list(EXTRA)
    median = MedianModel().fit(parts["train"])
    plain = SnapModel(MultiModel("boosting", base_features)).fit(parts["train"])
    stacked = SnapModel(MultiModel("boosting", stack_features)).fit(parts["train"])
    scores = {}
    for split in ("val", "test"):
        scores[split] = {
            "median": _round(_mae(median, parts[split])),
            "snap": _round(_mae(plain, parts[split])),
            "stack": _round(_mae(stacked, parts[split])),
        }
        print(split, json.dumps(scores[split], ensure_ascii=False), flush=True)
    val = scores["val"]
    better = all(val["stack"][name] < val["median"][name] for name in TARGETS)
    beats_snap = all(val["stack"][name] < val["snap"][name] for name in TARGETS)
    path = ROOT / "models/street_stacked.joblib"
    joblib.dump(
        {"name": "stack_snap", "preprocess": "v3_neighbors+transformer", "model": stacked},
        path,
    )
    report = {
        "model": "stack_snap",
        "beats_median_on_val": better,
        "beats_snap_on_val": beats_snap,
        "val_mae": scores["val"],
        "test_mae": scores["test"],
        "counts": {name: len(items) for name, items in parts.items()},
        "weights": "models/street_stacked.joblib",
        "service_model_unchanged": "models/street_params.joblib",
        "note": "Три числа трансформера на учебных строках взяты с других складок.",
    }
    out = ROOT / "experiments/stack_summary.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"лучше медианы: {better}, лучше привязки к кодам: {beats_snap}", flush=True)
    print(out, flush=True)


if __name__ == "__main__":
    main()
