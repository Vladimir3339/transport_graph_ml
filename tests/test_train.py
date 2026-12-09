"""Правило выбора: тест не участвует, медиана считается только на обучении.

Маленькая синтетическая таблица, без файла Москвы и без MLflow на диске проекта.
"""

from tgml.dataset import FEATURE_SETS
from tgml.train import TARGETS, split_role, train_models


def _rows():
    rows = []
    counts = {0: 0, 1: 0, 2: 0}
    lon = 35.3
    while min(counts.values()) < 25:
        lat = 54.3
        for _ in range(30):
            role = split_role(lon, lat)
            bucket = 2 if role >= 2 else role
            if counts[bucket] < 25:
                kind = "primary" if counts[bucket] % 2 == 0 else "residential"
                lanes = 4 if kind == "primary" else 2
                rows.append(
                    {
                        "lon": lon,
                        "lat": lat,
                        "highway": kind,
                        "oneway": 0,
                        "bridge": 0,
                        "tunnel": 0,
                        "link": 0,
                        "length_m": 400 + counts[bucket],
                        "lanes_tag": lanes,
                        "maxspeed_tag": 60,
                        "sinuosity": 1.0,
                        "degree": 2,
                        "buildings": 3,
                        "lanes": lanes,
                        "p1": 1800 if kind == "primary" else 800,
                        "p2": 80 if kind == "primary" else 50,
                    }
                )
                counts[bucket] += 1
            lat += 0.07
        lon += 0.07
    return rows


def test_winner_beats_median_only_on_validation(tmp_path):
    report = train_models(_rows(), "v2_context", f"sqlite:///{tmp_path / 'mlflow.db'}")
    assert set(report["counts"]) == {"train", "val", "test"}
    assert min(report["counts"].values()) > 0
    assert report["winner_name"] in {"exp1_median", "exp2_linear", "exp3_boosting"}
    if report["winner_name"] != "exp1_median":
        winner = report["val_mae"][report["winner_name"]]
        base = report["val_mae"]["exp1_median"]
        for name in TARGETS:
            assert winner[name] < base[name]
    assert report["features"] == FEATURE_SETS["v2_context"]
