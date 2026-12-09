"""Последовательность для трансформера: дорога, соседи и объекты OSM.

Числа токена, слева направо: тип, сдвиг вдоль оси дороги, поперечный офсет, размер,
синус и косинус направления, полосы или этажи, скорость или высота, ширина,
односторонность, мост, тоннель, съезд, извилистость, ранг класса, покрытие,
освещение, тротуар, замкнутость, степень узла.
"""

import math

import osmium

from tgml.config import ROAD_KINDS
from tgml.dataset import MATCH_METERS, _grid
from tgml.geo import (
    MODEL_BBOX,
    cell_of,
    distance_to_line,
    line_length,
    meters_between,
    parse_lanes,
    parse_maxspeed,
    sinuosity,
)
from tgml.roads import highway_rank
from tgml.transformer import (
    AMENITY,
    BUILDING,
    LANDUSE,
    MAX_NBR,
    MAX_OBJ,
    NEIGHBOR,
    NUM_FEATURES,
    RAILWAY,
    SELF,
    SEQ_LEN,
    WATER,
)

OBJECT_STEP = 0.005
OBJECT_CAP = 15
OFFSET_RADIUS = 100

_SURFACE = (
    "asphalt",
    "concrete",
    "paving_stones",
    "sett",
    "cobblestone",
    "gravel",
    "fine_gravel",
    "compacted",
    "ground",
    "dirt",
    "unpaved",
    "grass",
    "metal",
    "wood",
)
_BUILDING = (
    "yes",
    "house",
    "apartments",
    "residential",
    "commercial",
    "industrial",
    "retail",
    "office",
    "garage",
    "garages",
    "shed",
    "warehouse",
    "school",
    "hospital",
    "church",
    "construction",
    "detached",
    "hotel",
    "supermarket",
    "roof",
    "service",
)
_LANDUSE = (
    "residential",
    "commercial",
    "industrial",
    "retail",
    "construction",
    "forest",
    "grass",
    "meadow",
    "recreation_ground",
    "orchard",
    "farmland",
    "allotments",
    "cemetery",
    "military",
    "railway",
    "garages",
    "park",
)
_AMENITY = (
    "parking",
    "school",
    "kindergarten",
    "hospital",
    "clinic",
    "pharmacy",
    "fuel",
    "cafe",
    "restaurant",
    "fast_food",
    "bank",
    "atm",
    "bus_station",
    "place_of_worship",
    "university",
    "police",
    "fire_station",
    "marketplace",
    "shelter",
    "toilets",
)
_RAILWAY = (
    "rail",
    "subway",
    "tram",
    "light_rail",
    "station",
    "halt",
    "platform",
    "abandoned",
    "stop",
)
_WATER = ("river", "stream", "canal", "ditch", "drain", "water", "wetland", "lake")


def _vocab(names):
    """Код тега: 0 — пусто, 1 — неизвестное значение, дальше известные имена по списку."""
    return {name: pos + 2 for pos, name in enumerate(names)}


SURFACE = _vocab(_SURFACE)
BUILDING_TYPE = _vocab(_BUILDING)
LANDUSE_TYPE = _vocab(_LANDUSE)
AMENITY_TYPE = _vocab(_AMENITY)
RAILWAY_TYPE = _vocab(_RAILWAY)
WATER_TYPE = _vocab(_WATER)
HIGHWAY_CODE = _vocab(tuple(sorted(ROAD_KINDS)))


def _code(table, value):
    """Переводит строковый тег OSM в числовой код словаря."""
    if not value:
        return 0
    return table.get(str(value).split(";")[0].strip().lower(), 1)


def _number(value, low, high):
    if value is None:
        return -1.0
    text = str(value).strip().lower().replace(",", ".")
    token = ""
    for char in text:
        if char.isdigit() or (char == "." and "." not in token):
            token += char
        elif token:
            break
    if not token or token == ".":
        return -1.0
    parsed = float(token)
    if parsed < low or parsed > high:
        return -1.0
    return parsed


def _lit(value):
    if value is None:
        return -1.0
    text = str(value).strip().lower()
    if text in {"yes", "24/7"}:
        return 1.0
    if text == "no":
        return 0.0
    return 0.5


def _sidewalk(value):
    if value is None:
        return -1.0
    text = str(value).strip().lower()
    if text in {"no", "none"}:
        return 0.0
    if text in {"both", "yes"}:
        return 2.0
    if text:
        return 1.0
    return -1.0


def _offset(lon, lat, other_lon, other_lat):
    lat_rad = math.radians((lat + other_lat) / 2)
    dx = (other_lon - lon) * 111_320 * math.cos(lat_rad)
    dy = (other_lat - lat) * 110_540
    return dx, dy


def _bearing(a, b):
    dx, dy = _offset(a[0], a[1], b[0], b[1])
    hyp = math.hypot(dx, dy)
    if hyp < 1:
        return 0.0, 1.0
    return dy / hyp, dx / hyp


def _area_m(coords):
    lat0 = sum(point[1] for point in coords) / len(coords)
    kx = 111_320 * math.cos(math.radians(lat0))
    ky = 110_540
    acc = 0.0
    points = [(point[0] * kx, point[1] * ky) for point in coords]
    ring = points + [points[0]]
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def _inside(coords, bbox):
    min_lon, min_lat, max_lon, max_lat = bbox
    for lon, lat in coords:
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            return True
    return False


def numbers(
    subtype,
    dx,
    dy,
    size,
    bsin,
    bcos,
    lanes,
    speed,
    width,
    oneway,
    bridge,
    tunnel,
    link,
    curve,
    rank,
    surface,
    lit,
    sidewalk,
    closed,
    degree,
):
    """Собирает 20 чисел одного токена: положение, размер и атрибуты OSM."""
    row = [
        subtype,
        dx,
        dy,
        size,
        bsin,
        bcos,
        lanes,
        speed,
        width,
        oneway,
        bridge,
        tunnel,
        link,
        curve,
        rank,
        surface,
        lit,
        sidewalk,
        closed,
        degree,
    ]
    if len(row) != NUM_FEATURES:
        raise RuntimeError("Длина токена не совпала с числом признаков.")
    return [float(item) for item in row]


def road_numbers(road, dx, dy):
    """Числа токена дороги. dx и dy — сдвиг вдоль оси и поперечный офсет."""
    lanes = -1 if road["lanes_tag"] is None else road["lanes_tag"]
    speed = -1 if road["maxspeed_tag"] is None else road["maxspeed_tag"]
    return numbers(
        HIGHWAY_CODE.get(road["highway"], 1),
        dx,
        dy,
        road["length_m"],
        road["bearing_sin"],
        road["bearing_cos"],
        lanes,
        speed,
        road["width_m"],
        road["oneway"],
        road["bridge"],
        road["tunnel"],
        road["link"],
        road["sinuosity"],
        highway_rank(road["highway"]),
        road["surface"],
        road["lit"],
        road["sidewalk"],
        0,
        road["degree"],
    )


def _object_kind(tags):
    if "building" in tags:
        return BUILDING
    if "railway" in tags:
        return RAILWAY
    if "waterway" in tags or tags.get("natural") in {"water", "wetland"}:
        return WATER
    if "amenity" in tags or "shop" in tags:
        return AMENITY
    if tags.get("landuse") or tags.get("leisure") == "park":
        return LANDUSE
    return None


def _subtype(kind, tags):
    if kind == BUILDING:
        return _code(BUILDING_TYPE, tags.get("building"))
    if kind == LANDUSE:
        return _code(LANDUSE_TYPE, tags.get("landuse") or tags.get("leisure"))
    if kind == AMENITY:
        return _code(AMENITY_TYPE, tags.get("amenity") or tags.get("shop"))
    if kind == RAILWAY:
        return _code(RAILWAY_TYPE, tags.get("railway") or tags.get("public_transport"))
    return _code(WATER_TYPE, tags.get("waterway") or tags.get("natural"))


class ContextExtractor(osmium.SimpleHandler):
    """Дороги с атрибутами и сетка объектов. В клетке не больше 15 объектов одного вида."""

    def __init__(self, bbox):
        super().__init__()
        self.bbox = bbox
        self.roads = []
        self.grid = {}
        self.seen_ways = 0
        self.seen_nodes = 0

    def way(self, way):
        self.seen_ways += 1
        if self.seen_ways % 500_000 == 0:
            print(f"  просмотрено линий: {self.seen_ways}", flush=True)
        tags = way.tags
        highway = tags.get("highway")
        kind = None if highway in ROAD_KINDS else _object_kind(tags)
        if highway not in ROAD_KINDS and kind is None:
            return
        coords = []
        refs = []
        try:
            for node in way.nodes:
                coords.append((round(node.lon, 6), round(node.lat, 6)))
                refs.append(node.ref)
        except osmium.InvalidLocationError:
            return
        if len(coords) < 2 or not _inside(coords, self.bbox):
            return
        if highway in ROAD_KINDS:
            self._add_road(highway, tags, coords, refs)
        else:
            self._add_object(kind, tags, coords)

    def node(self, node):
        self.seen_nodes += 1
        if self.seen_nodes % 2_000_000 == 0:
            print(f"  просмотрено точек: {self.seen_nodes}", flush=True)
        tags = node.tags
        if "railway" in tags or "public_transport" in tags:
            kind = RAILWAY
        elif "amenity" in tags or "shop" in tags:
            kind = AMENITY
        else:
            return
        if not node.location.valid():
            return
        lon = round(node.location.lon, 6)
        lat = round(node.location.lat, 6)
        if not _inside([(lon, lat)], self.bbox):
            return
        self._push(kind, _subtype(kind, tags), lon, lat, 0.0, 0.0, 1.0, -1.0, -1.0, 0)

    def _add_road(self, highway, tags, coords, refs):
        length_m = line_length(coords)
        if length_m < 0.5:
            return
        bsin, bcos = _bearing(coords[0], coords[-1])
        self.roads.append(
            {
                "highway": highway,
                "oneway": 1 if tags.get("oneway") in {"yes", "1"} else 0,
                "bridge": 1 if "bridge" in tags else 0,
                "tunnel": 1 if "tunnel" in tags else 0,
                "link": 1 if str(highway).endswith("_link") else 0,
                "lanes_tag": parse_lanes(tags.get("lanes")),
                "maxspeed_tag": parse_maxspeed(tags.get("maxspeed")),
                "width_m": _number(tags.get("width"), 0.5, 40),
                "surface": _code(SURFACE, tags.get("surface")),
                "lit": _lit(tags.get("lit")),
                "sidewalk": _sidewalk(tags.get("sidewalk")),
                "coords": coords,
                "ends": (refs[0], refs[-1]),
                "mid": coords[len(coords) // 2],
                "length_m": round(length_m, 1),
                "sinuosity": round(sinuosity(coords), 4),
                "bearing_sin": round(bsin, 4),
                "bearing_cos": round(bcos, 4),
                "degree": 0,
            }
        )

    def _add_object(self, kind, tags, coords):
        lon = sum(point[0] for point in coords) / len(coords)
        lat = sum(point[1] for point in coords) / len(coords)
        closed = meters_between(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1]) < 1
        if closed and len(coords) >= 4:
            size = math.sqrt(_area_m(coords))
            bsin, bcos = 0.0, 1.0
        else:
            size = line_length(coords)
            bsin, bcos = _bearing(coords[0], coords[-1])
        levels = _number(tags.get("building:levels"), 1, 80) if kind == BUILDING else -1.0
        height = _number(tags.get("height"), 1, 200) if kind == BUILDING else -1.0
        self._push(
            kind,
            _subtype(kind, tags),
            lon,
            lat,
            size,
            bsin,
            bcos,
            levels,
            height,
            1 if closed else 0,
        )

    def _push(self, kind, subtype, lon, lat, size, bsin, bcos, levels, height, closed):
        cell = cell_of(lon, lat, OBJECT_STEP)
        bucket = self.grid.get(cell)
        if bucket is None:
            bucket = {}
            self.grid[cell] = bucket
        items = bucket.setdefault(kind, [])
        if len(items) >= OBJECT_CAP:
            return
        items.append((kind, subtype, lon, lat, size, bsin, bcos, levels, height, closed))


def scan_context(pbf_path, bbox=MODEL_BBOX):
    """Читает объекты OSM вокруг дорог и раскладывает их по клеткам."""
    handler = ContextExtractor(bbox)
    handler.apply_file(str(pbf_path), locations=True, idx="flex_mem")
    degree = {}
    for road in handler.roads:
        for node_id in road["ends"]:
            degree[node_id] = degree.get(node_id, 0) + 1
    for road in handler.roads:
        a, b = road["ends"]
        road["degree"] = degree.get(a, 0) + degree.get(b, 0)
    _neighbor_index(handler.roads)
    flat = {}
    for cell, bucket in handler.grid.items():
        joined = []
        for items in bucket.values():
            joined.extend(items)
        flat[cell] = joined
    print(f"дороги {len(handler.roads)}, клетки объектов {len(flat)}", flush=True)
    return handler.roads, flat


def _neighbor_index(roads):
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
                if len(chosen) >= MAX_NBR:
                    break
            if len(chosen) >= MAX_NBR:
                break
        road["nbr_index"] = chosen


def axis_offset(lon, lat, coords):
    """Ближайшая точка оси: расстояние, сдвиг вдоль дороги от середины, офсет влево."""
    lat0 = math.radians(lat)
    kx = 111_320 * math.cos(lat0)
    ky = 110_540
    px, py = lon * kx, lat * ky
    best_dist = None
    best_along = 0.0
    best_side = 0.0
    traveled = 0.0
    total = 0.0
    for a, b in zip(coords, coords[1:]):
        ax, ay = a[0] * kx, a[1] * ky
        bx, by = b[0] * kx, b[1] * ky
        dx, dy = bx - ax, by - ay
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            continue
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (seg * seg)))
        cx, cy = ax + t * dx, ay + t * dy
        vx, vy = px - cx, py - cy
        dist = math.hypot(vx, vy)
        side = (dx * vy - dy * vx) / seg
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_along = traveled + t * seg
            best_side = side
        traveled += seg
        total += seg
    if best_dist is None:
        return None
    return best_dist, best_along - total / 2, best_side


def _object_cells(coords):
    pad = OFFSET_RADIUS / 110_540 + OBJECT_STEP
    lons = [point[0] for point in coords]
    lats = [point[1] for point in coords]
    cx0, cy0 = cell_of(min(lons) - pad, min(lats) - pad, OBJECT_STEP)
    cx1, cy1 = cell_of(max(lons) + pad, max(lats) + pad, OBJECT_STEP)
    cells = []
    for cx in range(cx0, cx1 + 1):
        for cy in range(cy0, cy1 + 1):
            cells.append((cx, cy))
    return cells


def objects_in_radius(coords, grid, radius=OFFSET_RADIUS):
    """Объекты, чей центроид лежит в коридоре вокруг оси. Дальше радиуса не берём."""
    found = []
    for cell in _object_cells(coords):
        for item in grid.get(cell, []):
            placed = axis_offset(item[2], item[3], coords)
            if placed is None or placed[0] > radius:
                continue
            found.append((placed[0], placed[1], placed[2], item))
    found.sort(key=lambda row: row[0])
    tokens = []
    for _dist, along, side, item in found[:MAX_OBJ]:
        nums = numbers(
            item[1],
            along,
            side,
            item[4],
            item[5],
            item[6],
            item[7],
            item[8],
            -1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            -1,
            -1,
            item[9],
            0,
        )
        tokens.append((item[0], nums))
    return tokens


def _sequence(road, objects):
    """Последовательность фиксированной длины: сама дорога, соседи, затем объекты."""
    kinds = [0] * SEQ_LEN
    nums = [[0.0] * NUM_FEATURES for _ in range(SEQ_LEN)]
    kinds[0] = SELF
    nums[0] = road_numbers(road, 0.0, 0.0)
    pos = 1
    for other in road["nbr_index"]:
        kinds[pos] = NEIGHBOR
        nums[pos] = road["nbr_tokens"][pos - 1]
        pos += 1
    for kind, token in objects:
        kinds[pos] = kind
        nums[pos] = token
        pos += 1
    return kinds, nums


def match_sequences(arcs, nodes, roads, grid, match_meters=MATCH_METERS):
    """Та же сшивка, что у курсовой: середина дуги к линии OSM ближе 40 м."""
    cells = _grid(roads)
    rows = []
    missed = 0
    for number, arc in enumerate(arcs, start=1):
        if number % 5000 == 0:
            print(f"  сопоставлено дуг: {number}", flush=True)
        a = nodes.get(arc["n1"])
        b = nodes.get(arc["n2"])
        if a is None or b is None:
            missed += 1
            continue
        lon = (a[0] + b[0]) / 2
        lat = (a[1] + b[1]) / 2
        cx, cy = cell_of(lon, lat, 0.002)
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
        road = roads[best]
        road["nbr_tokens"] = []
        for other in road["nbr_index"]:
            item = roads[other]
            placed = axis_offset(item["mid"][0], item["mid"][1], road["coords"])
            along, side = (0.0, 0.0) if placed is None else (placed[1], placed[2])
            road["nbr_tokens"].append(road_numbers(item, along, side))
        objects = objects_in_radius(road["coords"], grid)
        kinds, nums = _sequence(road, objects)
        rows.append(
            {
                "lon": lon,
                "lat": lat,
                "lanes": arc["lanes"],
                "p1": arc["p1"],
                "p2": arc["p2"],
                "highway": road["highway"],
                "kinds": kinds,
                "nums": nums,
            }
        )
    return rows, missed
