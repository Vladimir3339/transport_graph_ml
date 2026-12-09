"""Запись результата: GeoJSON для карты и MIF/MID для ГИС."""

import json
from pathlib import Path


def features_to_geojson(roads):
    """Собирает коллекцию линий. Свойства — то, что показывается на карте."""
    features = []
    for road in roads:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "osm_id": road.get("osm_id"),
                    "highway": road.get("highway"),
                    "lanes": road["lanes"],
                    "p1": road["p1"],
                    "p2": road["p2"],
                    "length_m": road.get("length_m"),
                },
                "geometry": {"type": "LineString", "coordinates": road["coords"]},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def write_geojson(path, collection):
    """Кладёт GeoJSON на диск. Ссылка из ответа сервиса указывает на этот файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, ensure_ascii=False), encoding="utf-8")


def write_mif_mid(stem, roads):
    """MIF/MID в долготе и широте. Так файл открывается в карте без проекции модели."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    mif_path = stem.with_suffix(".mif")
    mid_path = stem.with_suffix(".mid")
    header = [
        "Version 300",
        'Charset "UTF-8"',
        'Delimiter ","',
        'CoordSys Earth Projection 1, 104',
        "Columns 6",
        "  osm_id Integer",
        "  highway Char(32)",
        "  lanes Integer",
        "  p1 Float",
        "  p2 Float",
        "  length_m Float",
        "Data",
    ]
    mif_lines = list(header)
    mid_lines = []
    for road in roads:
        coords = road["coords"]
        mif_lines.append(f"Pline {len(coords)}")
        for lon, lat in coords:
            mif_lines.append(f"{lon} {lat}")
        highway = str(road.get("highway") or "").replace('"', "")
        mid_lines.append(
            f'{int(road.get("osm_id") or 0)},"{highway}",{road["lanes"]},'
            f'{road["p1"]},{road["p2"]},{road.get("length_m") or 0}'
        )
    mif_path.write_text("\n".join(mif_lines) + "\n", encoding="utf-8")
    mid_path.write_text("\n".join(mid_lines) + "\n", encoding="utf-8")
    return mif_path, mid_path
