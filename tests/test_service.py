"""Контракт сервиса на маленьком файле дорог, без выгрузки OSM.

Проверяет /health, верный /predict, отказ на точку и что номер модели берётся из файла.
"""

import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from tgml.dataset import FEATURE_SETS
from tgml.export_map import write_mif_mid
from tgml.predict import predict_road, road_to_row
from tgml.service import create_app
from tgml.train import MedianModel

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "fixtures" / "predict_ok.json").read_text(encoding="utf-8"))


def _bundle(path):
    model = MedianModel().fit(
        [
            {"highway": "residential", "lanes": 2, "p1": 800, "p2": 60},
            {"highway": "residential", "lanes": 2, "p1": 900, "p2": 50},
            {"highway": "primary", "lanes": 4, "p1": 1800, "p2": 80},
            {"highway": "primary", "lanes": 4, "p1": 1800, "p2": 70},
        ]
    )
    joblib.dump(
        {
            "name": "exp1_median",
            "preprocess": "v2_context",
            "features": FEATURE_SETS["v2_context"],
            "model": model,
            "run_id": "test-run",
        },
        path,
    )


def _client(tmp_path):
    model_path = tmp_path / "model.joblib"
    out_dir = tmp_path / "out"
    _bundle(model_path)
    app = create_app(
        roads_path=ROOT / "fixtures" / "smoke_roads.geojsonl",
        model_path=model_path,
        out_dir=out_dir,
    )
    return TestClient(app), out_dir


def test_docs_and_map_page(tmp_path):
    client, _ = _client(tmp_path)
    assert client.get("/docs").status_code == 200
    assert client.get("/").status_code == 200


def test_health_ok(tmp_path):
    client, _ = _client(tmp_path)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-run"
    assert body["preprocess_version"] == "v2_context"


def test_predict_example_and_schema(tmp_path):
    client, out_dir = _client(tmp_path)
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test-run"
    assert body["preprocess_version"] == "v2_context"
    assert body["count"] == 2
    assert body["geojson"]["type"] == "FeatureCollection"
    assert {item["properties"]["highway"] for item in body["geojson"]["features"]} == {
        "residential",
        "primary",
    }
    saved = list(out_dir.glob("*/roads.geojson"))
    assert len(saved) == 1
    again = client.post("/predict", json=EXAMPLE).json()
    assert again["geojson"] == body["geojson"]


def test_predict_rejects_bad_polygon(tmp_path):
    client, _ = _client(tmp_path)
    response = client.post(
        "/predict",
        json={"polygon": {"type": "Point", "coordinates": [37.6, 55.75]}},
    )
    assert response.status_code == 400
    assert "полигон" in response.json()["detail"].lower()


def test_missing_model_is_a_clear_error(tmp_path):
    app = create_app(
        roads_path=ROOT / "fixtures" / "smoke_roads.geojsonl",
        model_path=tmp_path / "missing.joblib",
        out_dir=tmp_path / "out",
    )
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "not_ready"
    assert health["model_loaded"] is False
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 503


def test_preprocess_without_service():
    row = road_to_row(
        {"highway": "service", "lanes_tag": None, "maxspeed_tag": None, "length_m": 12},
        FEATURE_SETS["v2_context"],
    )
    assert row["lanes_tag"] == -1
    assert row["maxspeed_tag"] == -1
    assert row["highway"] == "service"


def test_predict_uses_same_preprocess(tmp_path):
    model_path = tmp_path / "model.joblib"
    _bundle(model_path)
    bundle = joblib.load(model_path)
    values = predict_road(
        bundle,
        {"highway": "residential", "lanes_tag": None, "length_m": 100, "coords": [[0, 0], [1, 1]]},
    )
    assert values["lanes"] == 2
    assert values["preprocess_version"] == "v2_context"
    assert values["p1"] == 850.0


def test_mif_has_one_line_per_road(tmp_path):
    roads = [
        {
            "osm_id": 7,
            "highway": "residential",
            "lanes": 2,
            "p1": 800,
            "p2": 60,
            "length_m": 10,
            "coords": [[37.6, 55.75], [37.61, 55.75]],
        }
    ]
    mif, mid = write_mif_mid(tmp_path / "roads", roads)
    text = mif.read_text(encoding="utf-8")
    assert "Pline 2" in text
    assert "CoordSys Earth Projection 1, 104" in text
    assert mid.read_text(encoding="utf-8").startswith("7,")
