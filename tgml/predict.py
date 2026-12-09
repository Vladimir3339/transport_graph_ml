"""Применение уже выбранной модели к одной улице OSM."""

import joblib

def load_bundle(path):
    """Читает файл модели: имя опыта, признаки, сам оценщик и номер запуска MLflow."""
    return joblib.load(path)


def road_to_row(road, features):
    """Собирает строку признаков. Пустые теги полос и скорости становятся -1."""
    row = {
        "highway": road.get("highway") or "unclassified",
        "oneway": int(road.get("oneway") or 0),
        "bridge": int(road.get("bridge") or 0),
        "tunnel": int(road.get("tunnel") or 0),
        "link": int(road.get("link") or 0),
        "length_m": float(road.get("length_m") or 0),
        "lanes_tag": -1 if road.get("lanes_tag") is None else float(road["lanes_tag"]),
        "maxspeed_tag": -1 if road.get("maxspeed_tag") is None else float(road["maxspeed_tag"]),
        "sinuosity": float(road.get("sinuosity") or 1),
        "degree": float(road.get("degree") or 0),
        "buildings": float(road.get("buildings") or 0),
        "n_nbr": float(road.get("n_nbr") or 0),
        "nbr_rank": float(road.get("nbr_rank") or 0),
        "nbr_lanes": -1 if road.get("nbr_lanes") is None else float(road.get("nbr_lanes")),
        "nbr_speed": -1 if road.get("nbr_speed") is None else float(road.get("nbr_speed")),
        "nbr_same": float(road.get("nbr_same") or 0),
        "landuse_home": float(road.get("landuse_home") or 0),
        "landuse_work": float(road.get("landuse_work") or 0),
        "landuse_green": float(road.get("landuse_green") or 0),
        "amenity": float(road.get("amenity") or 0),
        "railway": float(road.get("railway") or 0),
        "water": float(road.get("water") or 0),
    }
    return {name: row[name] for name in features}


def _row_for_model(bundle, road):
    """Оставляет только признаки этой модели и пакет соседей для слоя внимания."""
    row = road_to_row(road, bundle["features"])
    row["highway"] = road.get("highway") or "unclassified"
    row["nbr_pack"] = road.get("nbr_pack") or []
    return row


def _pack(bundle, pred, pos):
    """Приводит числа к виду кодов модели: полосы 1–8, P1 не ниже 50, P2 от 10 до 130."""
    lanes = int(round(float(pred["lanes"][pos])))
    lanes = min(8, max(1, lanes))
    p1 = max(50.0, float(pred["p1"][pos]))
    p2 = min(130.0, max(10.0, float(pred["p2"][pos])))
    return {
        "lanes": lanes,
        "p1": round(p1, 1),
        "p2": round(p2, 1),
        "preprocess_version": bundle["preprocess"],
    }


def predict_roads(bundle, roads):
    """Один вызов модели на весь полигон, а не отдельный на каждую линию."""
    if not roads:
        return []
    pred = bundle["model"].predict_rows([_row_for_model(bundle, road) for road in roads])
    return [_pack(bundle, pred, pos) for pos in range(len(roads))]


def predict_road(bundle, road):
    """Предсказание для одной линии. Внутри тот же вызов, что и для полигона."""
    return predict_roads(bundle, [road])[0]
