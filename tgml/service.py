"""HTTP-сервис. Полигон приходит с карты, в ответ уходят дороги с предсказаниями."""

import json
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from tgml.config import ROOT, load_dotenv, load_yaml, project_path
from tgml.export_map import features_to_geojson, write_geojson, write_mif_mid
from tgml.geo import line_hits_ring, ring_bbox
from tgml.predict import load_bundle, predict_roads

# На карту отдаём не больше этого числа линий. Полный файл на диске содержит все.
MAP_LIMIT = 8000


class PredictRequest(BaseModel):
    """Тело POST /predict. Нужен полигон, точка сюда не подходит."""

    polygon: dict = Field(description="GeoJSON Polygon или Feature с полигоном")


class PredictResponse(BaseModel):
    """Ответ /predict. model_version — номер опыта из файла модели."""

    model_version: str
    preprocess_version: str
    count: int
    map_count: int
    geojson: dict
    files: dict


def _ring_from_polygon(polygon):
    """Внешнее кольцо полигона. Не полигон и короткое кольцо дают код 400, не падение."""
    geometry = polygon
    if polygon.get("type") == "Feature":
        geometry = polygon.get("geometry") or {}
    if geometry.get("type") != "Polygon":
        raise HTTPException(status_code=400, detail="Нужен полигон GeoJSON.")
    rings = geometry.get("coordinates") or []
    if not rings or len(rings[0]) < 3:
        raise HTTPException(status_code=400, detail="У полигона меньше трёх вершин.")
    return [(float(x), float(y)) for x, y in rings[0]]


def _load_roads(path):
    """Читает файл дорог, который сервис держит в памяти на время работы."""
    roads = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                roads.append(json.loads(line))
    return roads


def _index_roads(roads):
    """Клетки 0,05 градуса, чтобы не перебирать все улицы округа."""
    cells = {}
    for pos, road in enumerate(roads):
        xs = [p[0] for p in road["coords"]]
        ys = [p[1] for p in road["coords"]]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        ix0, ix1 = int(minx / 0.05), int(maxx / 0.05)
        iy0, iy1 = int(miny / 0.05), int(maxy / 0.05)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                cells.setdefault((ix, iy), []).append(pos)
    return cells


def create_app(roads_path=None, model_path=None, out_dir=None):
    """Собирает приложение. Глобального объекта при импорте нет, его создаёт эта функция."""
    load_dotenv()
    app = FastAPI(title="Параметры улиц", version="0.1.0")
    state = {"roads": [], "cells": {}, "bundle": None, "error": ""}

    roads_file = Path(roads_path) if roads_path else project_path(
        os.environ.get("ROADS_PATH", "data/processed/roads.geojsonl")
    )
    model_file = Path(model_path) if model_path else project_path(
        os.environ.get("MODEL_PATH", "models/street_params.joblib")
    )
    predictions = Path(out_dir) if out_dir else ROOT / "artifacts" / "predictions"
    try:
        map_limit = int(load_yaml("inference.yaml").get("map_limit", MAP_LIMIT))
    except (OSError, ValueError):
        map_limit = MAP_LIMIT

    if roads_file.exists():
        state["roads"] = _load_roads(roads_file)
        state["cells"] = _index_roads(state["roads"])
    else:
        state["error"] = f"Нет файла дорог: {roads_file}"
    if model_file.exists():
        state["bundle"] = load_bundle(model_file)
    elif not state["error"]:
        state["error"] = f"Нет файла модели: {model_file}"

    @app.get("/health")
    def health():
        """Готовность: модель и дороги загружены. Номер модели берётся из joblib."""
        bundle = state["bundle"]
        return {
            "status": "ok" if bundle and state["roads"] else "not_ready",
            "model_loaded": bundle is not None,
            "roads_loaded": bool(state["roads"]),
            "model_version": None if bundle is None else bundle.get("run_id", bundle.get("name")),
            "preprocess_version": None if bundle is None else bundle.get("preprocess"),
            "detail": state["error"],
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest):
        """Дороги внутри полигона, один вызов модели, файлы GeoJSON и MIF/MID."""
        if state["bundle"] is None or not state["roads"]:
            raise HTTPException(status_code=503, detail=state["error"] or "Модель не загружена.")
        ring = _ring_from_polygon(body.polygon)
        minx, miny, maxx, maxy = ring_bbox(ring)
        chosen = set()
        for ix in range(int(minx / 0.05), int(maxx / 0.05) + 1):
            for iy in range(int(miny / 0.05), int(maxy / 0.05) + 1):
                chosen.update(state["cells"].get((ix, iy), []))
        hit = []
        for pos in chosen:
            road = state["roads"][pos]
            if line_hits_ring(road["coords"], ring):
                hit.append(road)
        if not hit:
            raise HTTPException(status_code=404, detail="В полигоне нет загруженных дорог.")
        values = predict_roads(state["bundle"], hit)
        predicted = []
        for road, guess in zip(hit, values):
            item = dict(road)
            item.update(guess)
            predicted.append(item)
        collection = features_to_geojson(predicted)
        folder = predictions / uuid.uuid4().hex[:12]
        write_geojson(folder / "roads.geojson", collection)
        write_mif_mid(folder / "roads", predicted)
        # На карту уходит не больше лимита из inference.yaml. Файл на диске содержит все линии.
        shown = collection
        if len(predicted) > map_limit:
            shown = features_to_geojson(predicted[:map_limit])
        bundle = state["bundle"]
        return {
            "model_version": bundle.get("run_id", bundle.get("name")),
            "preprocess_version": bundle["preprocess"],
            "count": len(predicted),
            "map_count": len(shown["features"]),
            "geojson": shown,
            "files": {
                "geojson": f"/files/{folder.name}/roads.geojson",
                "mif": f"/files/{folder.name}/roads.mif",
                "mid": f"/files/{folder.name}/roads.mid",
            },
        }

    @app.get("/files/{folder}/{name}")
    def download(folder: str, name: str):
        """Отдаёт сохранённый файл предсказания. Чужие имена не открывает."""
        if name not in {"roads.geojson", "roads.mif", "roads.mid"}:
            raise HTTPException(status_code=404, detail="Такого файла нет.")
        path = predictions / folder / name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Файл ещё не сохранён.")
        return FileResponse(path, filename=name)

    index_path = ROOT / "static" / "index.html"

    @app.get("/")
    def index():
        """Страница карты. Она рисует полигон и вызывает /predict."""
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Нет страницы карты.")
        return FileResponse(index_path)

    return app
