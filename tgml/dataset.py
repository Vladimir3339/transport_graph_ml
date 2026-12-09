"""Сшивка дуги Транснета с ближайшей линией OSM и две версии признаков."""

import json

from tgml.geo import cell_of, distance_to_line

# Ближе 40 м считаем, что это та же улица. Дальше пару не берём.
MATCH_METERS = 40
GRID_STEP = 0.002

# v1 — только то, что написано на самой линии.
# v2 — то же плюс форма линии и здания в клетке вокруг.
FEATURE_SETS = {
    "v1_tags": [
        "highway",
        "oneway",
        "bridge",
        "tunnel",
        "link",
        "length_m",
        "lanes_tag",
        "maxspeed_tag",
    ],
    "v2_context": [
        "highway",
        "oneway",
        "bridge",
        "tunnel",
        "link",
        "length_m",
        "lanes_tag",
        "maxspeed_tag",
        "sinuosity",
        "degree",
        "buildings",
    ],
    "v3_neighbors": [
        "highway",
        "oneway",
        "bridge",
        "tunnel",
        "link",
        "length_m",
        "lanes_tag",
        "maxspeed_tag",
        "sinuosity",
        "degree",
        "buildings",
        "n_nbr",
        "nbr_rank",
        "nbr_lanes",
        "nbr_speed",
        "nbr_same",
        "landuse_home",
        "landuse_work",
        "landuse_green",
        "amenity",
        "railway",
        "water",
    ],
}


def load_roads(path):
    """Читает дороги из jsonl: одна линия OSM на строку."""
    roads = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                roads.append(json.loads(line))
    return roads


def _cells_on_line(coords):
    """Клетки всех отрезков, не только вершин. Иначе длинная улица теряется в середине."""
    seen = set()
    for (ax, ay), (bx, by) in zip(coords, coords[1:]):
        span = max(abs(bx - ax), abs(by - ay))
        steps = max(1, int(span / GRID_STEP) + 1)
        for step in range(steps + 1):
            share = step / steps
            seen.add(cell_of(ax + (bx - ax) * share, ay + (by - ay) * share, GRID_STEP))
    return seen


def _grid(roads):
    """Индекс: клетка сетки -> номера дорог, которые через неё проходят."""
    cells = {}
    for pos, road in enumerate(roads):
        for key in _cells_on_line(road["coords"]):
            cells.setdefault(key, []).append(pos)
    return cells


def match_arcs(arcs, nodes, roads, match_meters=MATCH_METERS):
    """Каждой дуге с обоими узлами ищет ближайшую линию OSM."""
    cells = _grid(roads)
    rows = []
    missed = 0
    distances = []
    for number, arc in enumerate(arcs, start=1):
        if number % 5000 == 0:
            print(f"  сопоставлено дуг: {number}", flush=True)
        a = nodes.get(arc["n1"])
        b = nodes.get(arc["n2"])
        if a is None or b is None:
            missed += 1
            continue
        # Середина дуги Транснета ищется среди линий OSM соседних клеток.
        lon = (a[0] + b[0]) / 2
        lat = (a[1] + b[1]) / 2
        cx, cy = cell_of(lon, lat, GRID_STEP)
        best = None
        best_dist = match_meters
        seen = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pos in cells.get((cx + dx, cy + dy), []):
                    if pos in seen:
                        continue
                    seen.add(pos)
                    dist = distance_to_line(lon, lat, roads[pos]["coords"])
                    if dist < best_dist:
                        best_dist = dist
                        best = pos
        if best is None:
            missed += 1
            continue
        distances.append(best_dist)
        road = roads[best]
        rows.append(
            {
                "lon": lon,
                "lat": lat,
                "lanes": arc["lanes"],
                "p1": arc["p1"],
                "p2": arc["p2"],
                "highway": road["highway"],
                "oneway": road["oneway"],
                "bridge": road["bridge"],
                "tunnel": road["tunnel"],
                "link": road["link"],
                "length_m": road["length_m"],
                "lanes_tag": -1 if road["lanes_tag"] is None else road["lanes_tag"],
                "maxspeed_tag": -1 if road["maxspeed_tag"] is None else road["maxspeed_tag"],
                "sinuosity": road["sinuosity"],
                "degree": road["degree"],
                "buildings": road.get("buildings", 0),
                "n_nbr": road.get("n_nbr", 0),
                "nbr_rank": road.get("nbr_rank", 0),
                "nbr_lanes": road.get("nbr_lanes", -1),
                "nbr_speed": road.get("nbr_speed", -1),
                "nbr_same": road.get("nbr_same", 0),
                "landuse_home": road.get("landuse_home", 0),
                "landuse_work": road.get("landuse_work", 0),
                "landuse_green": road.get("landuse_green", 0),
                "amenity": road.get("amenity", 0),
                "railway": road.get("railway", 0),
                "water": road.get("water", 0),
                "nbr_pack": road.get("nbr_pack") or [],
            }
        )
    return {"rows": rows, "missed": missed, "distances": distances}


def write_rows(path, rows):
    """Пишет сшитую таблицу. По этой таблице потом считают контрольную сумму версии."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    """Читает таблицу, которую записала write_rows. Её ест обучение."""
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows
