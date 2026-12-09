"""Сшивает дуги Транснета с линиями OSM и пишет две версии признаков."""

import hashlib
import json
import os

import numpy as np

from tgml.config import ROOT, load_dotenv, load_yaml, project_path, require_env
from tgml.dataset import FEATURE_SETS, load_roads, match_arcs, write_rows
from tgml.labels import read_arcs, read_nodes


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_text(path):
    return md5_file(path)


def _percentile(distances, q):
    if len(distances) == 0:
        return None
    return round(float(np.percentile(distances, q)), 2)


def main():
    """Сшивает дуги с OSM и пишет три версии признаков с контрольными суммами."""
    load_dotenv()
    cfg = load_yaml("train.yaml")
    text_dir = project_path(require_env("TRANSNET_TEXT"))
    roads_path = project_path(os.environ.get("ROADS_PATH", "data/processed/roads.geojsonl"))
    pbf = project_path(os.environ.get("OSM_PBF", "data/osm/central-fed-district-261206.osm.pbf"))
    if not text_dir.is_dir():
        raise SystemExit(f"Нет каталога таблиц Транснета: {text_dir}")
    if not roads_path.exists():
        raise SystemExit(f"Нет файла дорог: {roads_path}")

    print("читаю метки", flush=True)
    nodes = read_nodes(text_dir)
    arcs = read_arcs(text_dir)
    print(f"узлов {len(nodes)}, дуг с полосами {len(arcs)}", flush=True)
    print("читаю линии OSM", flush=True)
    roads = load_roads(roads_path)
    print(f"линий {len(roads)}", flush=True)
    matched = match_arcs(arcs, nodes, roads, match_meters=float(cfg["match_meters"]))
    rows = matched["rows"]
    out_dir = ROOT / "data" / "processed"
    write_rows(out_dir / "matched.jsonl", rows)

    versions = {}
    for name, columns in FEATURE_SETS.items():
        slim = []
        for row in rows:
            item = {
                "lon": row["lon"],
                "lat": row["lat"],
                "lanes": row["lanes"],
                "p1": row["p1"],
                "p2": row["p2"],
            }
            for column in columns:
                item[column] = row[column]
            slim.append(item)
        path = out_dir / f"{name}.jsonl"
        write_rows(path, slim)
        versions[name] = {
            "file": f"data/processed/{name}.jsonl",
            "md5": md5_text(path),
            "rows": len(slim),
            "features": columns,
        }

    distances = np.asarray(matched["distances"], dtype=float)
    total = len(rows) + matched["missed"]
    report = {
        "labels": {
            "source": "Транснет, модель Москвы, таблицы __SArc.txt и __SNode.txt",
            "note": (
                "Полосы, P1 и P2 — коды модели. "
                "Скорость общественного транспорта не используется."
            ),
            "files": {
                "__SArc.txt": md5_text(text_dir / "__SArc.txt"),
                "__SNode.txt": md5_text(text_dir / "__SNode.txt"),
            },
        },
        "osm": {
            "file": pbf.name,
            "md5": md5_text(pbf) if pbf.exists() else None,
            "url": (
                "https://download.geofabrik.de/russia/"
                "central-fed-district/central-fed-district-261206.osm.pbf"
            ),
            "license": "ODbL",
            "clip_lon_lat": [35.25, 54.19, 40.01, 56.90],
        },
        "match": {
            "meters": cfg["match_meters"],
            "arcs_with_lanes": len(arcs),
            "matched": len(rows),
            "missed": matched["missed"],
            "rate": round(len(rows) / total, 4) if total else 0,
            "dist_p50_m": _percentile(distances, 50),
            "dist_p90_m": _percentile(distances, 90),
        },
        "versions": versions,
    }
    dest = ROOT / "experiments" / "data_versions.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["match"], ensure_ascii=False, indent=2), flush=True)
    print(f"записано {dest}", flush=True)


if __name__ == "__main__":
    main()
