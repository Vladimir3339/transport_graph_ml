"""Обучает трансформер и сравнивает его с медианой по классу дороги.

Сервисную модель не заменяет. Правило то же: проверка выбирает, тест считается один раз.
"""

import json
import os

import numpy as np
import torch

from tgml.config import ROOT, load_dotenv, project_path, require_env
from tgml.labels import read_arcs, read_nodes
from tgml.train import MedianModel, _mae, _parts
from tgml.transformer import TARGETS, TransformerModel
from tgml.transformer_data import match_sequences, scan_context


def _save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        kinds=np.asarray([row["kinds"] for row in rows], dtype=np.int16),
        nums=np.asarray([row["nums"] for row in rows], dtype=np.float32),
        lanes=np.asarray([row["lanes"] for row in rows], dtype=np.float32),
        p1=np.asarray([row["p1"] for row in rows], dtype=np.float32),
        p2=np.asarray([row["p2"] for row in rows], dtype=np.float32),
        lon=np.asarray([row["lon"] for row in rows], dtype=np.float32),
        lat=np.asarray([row["lat"] for row in rows], dtype=np.float32),
        highway=np.asarray([row["highway"] for row in rows]),
    )


def _load(path):
    pack = np.load(path, allow_pickle=False)
    rows = []
    for pos, highway in enumerate(pack["highway"]):
        rows.append(
            {
                "kinds": pack["kinds"][pos],
                "nums": pack["nums"][pos],
                "lanes": float(pack["lanes"][pos]),
                "p1": float(pack["p1"][pos]),
                "p2": float(pack["p2"][pos]),
                "lon": float(pack["lon"][pos]),
                "lat": float(pack["lat"][pos]),
                "highway": str(highway),
            }
        )
    return rows


def _round(scores):
    return {name: round(float(scores[name]), 4) for name in TARGETS}


def main():
    """Учит трансформер и пишет метрики. Файл сервиса street_params.joblib не трогает."""
    load_dotenv()
    text_dir = project_path(require_env("TRANSNET_TEXT"))
    pbf = project_path(os.environ.get("OSM_PBF", "data/osm/central-fed-district-261206.osm.pbf"))
    seq_path = ROOT / "data/processed/transformer_seq_offset.npz"
    if not text_dir.is_dir():
        raise SystemExit(f"Нет каталога таблиц Транснета: {text_dir}")
    if not pbf.exists():
        raise SystemExit(f"Нет выгрузки OSM: {pbf}")
    if seq_path.exists():
        rows = _load(seq_path)
        print(f"последовательности с диска: {len(rows)}", flush=True)
    else:
        print("читаю OSM", flush=True)
        roads, grid = scan_context(pbf)
        nodes = read_nodes(text_dir)
        arcs = read_arcs(text_dir)
        rows, missed = match_sequences(arcs, nodes, roads, grid)
        print(f"сшито {len(rows)}, пропущено {missed}", flush=True)
        _save(seq_path, rows)
        del roads, grid
    parts = _parts(rows)
    print({name: len(items) for name, items in parts.items()}, flush=True)
    median = MedianModel().fit(parts["train"])
    model = TransformerModel(epochs=30, layers=4).fit(parts["train"])
    val_model = _mae(model, parts["val"])
    val_median = _mae(median, parts["val"])
    test_model = _mae(model, parts["test"])
    test_median = _mae(median, parts["test"])
    model_path = ROOT / "models/street_transformer.pt"
    torch.save(
        {
            "state": model.net.state_dict(),
            "mean": model.mean,
            "std": model.std,
            "y_mean": model.y_mean,
            "y_std": model.y_std,
        },
        model_path,
    )
    snap = {}
    summary_path = ROOT / "experiments/summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        snap = {
            "val": previous["val_mae"].get("exp5_snap"),
            "test": previous["test_mae"].get("exp5_snap"),
        }
    better = all(val_model[name] < val_median[name] for name in TARGETS)
    previous = ROOT / "experiments/transformer_summary.json"
    two_layers = None
    if previous.exists():
        two_layers = json.loads(previous.read_text(encoding="utf-8")).get("val_mae")
    report = {
        "model": "street_transformer",
        "branch": "exp/transformer",
        "service_model_unchanged": "models/street_params.joblib",
        "weights": "models/street_transformer.pt",
        "rows": len(rows),
        "counts": {name: len(items) for name, items in parts.items()},
        "beats_median_on_val": better,
        "val_mae": {"transformer": _round(val_model), "median": _round(val_median)},
        "test_mae": {"transformer": _round(test_model), "median": _round(test_median)},
        "snap": snap,
        "sequence": "1 дорога + 8 соседей + 16 объектов в коридоре 100 м",
        "offset": "вдоль оси дороги и поперечный офсет влево",
        "layers": 4,
        "heads": 4,
        "previous_two_layers_val": two_layers,
        "note": "Отношения OSM не входят. В клетке 0,005° не больше 15 объектов одного вида.",
    }
    out = ROOT / "experiments/transformer_summary.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["val_mae"], ensure_ascii=False), flush=True)
    print(json.dumps(report["test_mae"], ensure_ascii=False), flush=True)
    print(f"лучше медианы на проверке: {better}", flush=True)
    print(out, flush=True)


if __name__ == "__main__":
    main()
