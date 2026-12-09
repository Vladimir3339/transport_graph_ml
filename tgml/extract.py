"""Один проход по полной выгрузке OSM.

Оставляет автомобильные дороги внутри прямоугольника модели и считает
здания по клеткам сетки. Клетка 0,01 градуса — это окружение улицы.
"""

import json

import osmium

from tgml.config import ROAD_KINDS
from tgml.geo import MODEL_BBOX, cell_of, line_length, parse_lanes, parse_maxspeed, sinuosity
from tgml.roads import highway_rank

HOME = {"residential"}
WORK = {"commercial", "industrial", "retail", "construction"}
GREEN = {"forest", "grass", "meadow", "recreation_ground", "orchard", "farmland"}

# Клетка сетки зданий. 0,01 градуса около 700–1100 м.
BUILDING_STEP = 0.01


def _flag(tags, key):
    """1, если тег есть, иначе 0. Так мост и тоннель становятся числом."""
    return 1 if key in tags else 0


def _inside_bbox(coords, bbox):
    """Линия годится, если хотя бы одна точка лежит в прямоугольнике модели."""
    min_lon, min_lat, max_lon, max_lat = bbox
    for lon, lat in coords:
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            return True
    return False


class Extractor(osmium.SimpleHandler):
    def __init__(self, bbox):
        super().__init__()
        self.bbox = bbox
        self.roads = []
        self.buildings = {}
        self.home = {}
        self.work = {}
        self.green = {}
        self.amenity = {}
        self.railway = {}
        self.water = {}
        self.seen_ways = 0
        self.seen_nodes = 0

    def way(self, way):
        """Оставляет автомобильную дорогу, здание или объект окружения внутри модели."""
        self.seen_ways += 1
        if self.seen_ways % 500_000 == 0:
            print(f"  просмотрено линий: {self.seen_ways}", flush=True)
        tags = way.tags
        highway = tags.get("highway")
        is_building = "building" in tags
        is_context = _is_context(tags)
        if highway not in ROAD_KINDS and not is_building and not is_context:
            return
        try:
            coords = [(round(node.lon, 6), round(node.lat, 6)) for node in way.nodes]
        except osmium.InvalidLocationError:
            return
        if len(coords) < 2 or not _inside_bbox(coords, self.bbox):
            return
        if is_context:
            self._add_context(tags, coords)
        if highway not in ROAD_KINDS and not is_building:
            return
        if is_building and highway not in ROAD_KINDS:
            lon = sum(p[0] for p in coords) / len(coords)
            lat = sum(p[1] for p in coords) / len(coords)
            key = cell_of(lon, lat, BUILDING_STEP)
            self.buildings[key] = self.buildings.get(key, 0) + 1
            return
        ends = []
        for node in way.nodes:
            ends.append(node.ref)
        length_m = line_length(coords)
        # Нулевая длина — сбойная геометрия. Короткий съезд и дорога без тегов остаются.
        if length_m < 0.5:
            return
        self.roads.append(
            {
                "osm_id": way.id,
                "highway": highway,
                "oneway": 1 if tags.get("oneway") in {"yes", "1"} else 0,
                "bridge": _flag(tags, "bridge"),
                "tunnel": _flag(tags, "tunnel"),
                "link": 1 if str(highway).endswith("_link") else 0,
                "lanes_tag": parse_lanes(tags.get("lanes")),
                "maxspeed_tag": parse_maxspeed(tags.get("maxspeed")),
                "coords": coords,
                "ends": (ends[0], ends[-1]),
                "length_m": round(length_m, 1),
                "sinuosity": round(sinuosity(coords), 4),
            }
        )

    def node(self, node):
        """Считает точки интереса и остановки общественного транспорта по клеткам."""
        self.seen_nodes += 1
        if self.seen_nodes % 2_000_000 == 0:
            print(f"  просмотрено точек: {self.seen_nodes}", flush=True)
        tags = node.tags
        has_place = "amenity" in tags or "shop" in tags
        has_stop = "railway" in tags or "public_transport" in tags
        if not has_place and not has_stop:
            return
        if not node.location.valid():
            return
        lon, lat = node.location.lon, node.location.lat
        if not _inside_bbox([(lon, lat)], self.bbox):
            return
        key = cell_of(lon, lat, BUILDING_STEP)
        if "amenity" in tags or "shop" in tags:
            self.amenity[key] = self.amenity.get(key, 0) + 1
        if "railway" in tags or "public_transport" in tags:
            self.railway[key] = self.railway.get(key, 0) + 1

    def _add_context(self, tags, coords):
        """Кладёт землепользование, парк, воду и железную дорогу в клетку центроида."""
        lon = sum(point[0] for point in coords) / len(coords)
        lat = sum(point[1] for point in coords) / len(coords)
        key = cell_of(lon, lat, BUILDING_STEP)
        landuse = tags.get("landuse")
        if landuse in HOME:
            self.home[key] = self.home.get(key, 0) + 1
        elif landuse in WORK:
            self.work[key] = self.work.get(key, 0) + 1
        elif landuse in GREEN or tags.get("leisure") == "park":
            self.green[key] = self.green.get(key, 0) + 1
        if "amenity" in tags or "shop" in tags:
            self.amenity[key] = self.amenity.get(key, 0) + 1
        if "railway" in tags:
            self.railway[key] = self.railway.get(key, 0) + 1
        if "waterway" in tags or tags.get("natural") in {"water", "wetland"}:
            self.water[key] = self.water.get(key, 0) + 1


def _is_context(tags):
    """Объект окружения: земля, точка интереса, магазин, рельсы, вода или парк."""
    if tags.get("landuse"):
        return True
    if "amenity" in tags or "shop" in tags or "railway" in tags or "waterway" in tags:
        return True
    if tags.get("natural") in {"water", "wetland"} or tags.get("leisure") == "park":
        return True
    return False


def _around(table, cell):
    """Сумма счётчика в клетке и в восьми соседях. Это окружение улицы, не одна точка."""
    cx, cy = cell
    total = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            total += table.get((cx + dx, cy + dy), 0)
    return total


def _neighbors(roads):
    """До восьми линий с общим узлом. В пакет входят только теги OSM."""
    by_node = {}
    for pos, road in enumerate(roads):
        for node_id in road["ends"]:
            bucket = by_node.get(node_id)
            if bucket is None:
                by_node[node_id] = [pos]
            elif len(bucket) < 32:
                bucket.append(pos)
    for pos, road in enumerate(roads):
        chosen = []
        seen = {pos}
        for node_id in road["ends"]:
            for other in by_node.get(node_id, []):
                if other in seen:
                    continue
                seen.add(other)
                chosen.append(other)
                if len(chosen) >= 8:
                    break
            if len(chosen) >= 8:
                break
        pack = []
        same = 0
        for other in chosen:
            item = roads[other]
            lanes = -1 if item["lanes_tag"] is None else item["lanes_tag"]
            speed = -1 if item["maxspeed_tag"] is None else item["maxspeed_tag"]
            pack.append(
                [
                    highway_rank(item["highway"]),
                    lanes,
                    speed,
                    item["length_m"],
                    item["link"],
                    item["oneway"],
                ]
            )
            if item["highway"] == road["highway"]:
                same += 1
        road["nbr_pack"] = pack
        road["n_nbr"] = len(pack)
        road["nbr_same"] = same
        road["nbr_rank"] = max((item[0] for item in pack), default=0)
        known_lanes = [item[1] for item in pack if item[1] >= 0]
        known_speed = [item[2] for item in pack if item[2] >= 0]
        road["nbr_lanes"] = max(known_lanes) if known_lanes else -1
        road["nbr_speed"] = max(known_speed) if known_speed else -1


def extract(pbf_path, roads_path, grid_path, bbox=MODEL_BBOX):
    """Один проход по pbf. Пишет дороги jsonl и сетку зданий."""
    handler = Extractor(bbox)
    # flex_mem держит координаты узлов разреженно, иначе центральная Россия не влезает.
    handler.apply_file(str(pbf_path), locations=True, idx="flex_mem")
    degree = {}
    for road in handler.roads:
        for node_id in road["ends"]:
            degree[node_id] = degree.get(node_id, 0) + 1
    print("считаю соседей", flush=True)
    _neighbors(handler.roads)
    roads_path.parent.mkdir(parents=True, exist_ok=True)
    with roads_path.open("w", encoding="utf-8") as fh:
        for road in handler.roads:
            a, b = road.pop("ends")
            road["degree"] = degree.get(a, 0) + degree.get(b, 0)
            mid = road["coords"][len(road["coords"]) // 2]
            cell = cell_of(mid[0], mid[1], BUILDING_STEP)
            road["buildings"] = _around(handler.buildings, cell)
            road["landuse_home"] = _around(handler.home, cell)
            road["landuse_work"] = _around(handler.work, cell)
            road["landuse_green"] = _around(handler.green, cell)
            road["amenity"] = _around(handler.amenity, cell)
            road["railway"] = _around(handler.railway, cell)
            road["water"] = _around(handler.water, cell)
            fh.write(json.dumps(road, ensure_ascii=False) + "\n")
    grid_path.write_text(
        json.dumps({f"{x},{y}": count for (x, y), count in handler.buildings.items()}),
        encoding="utf-8",
    )
    return len(handler.roads), len(handler.buildings)
