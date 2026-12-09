"""Геометрия: перевод координат, длина, точка внутри полигона."""

import math

# Эллипсоид WGS84, проекция Меркатора. Так записана модель Москвы:
# CoordSys Earth Projection 10, 104, "m", 0. Это EPSG:3395.
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_E = math.sqrt(_E2)

# Прямоугольник уличных узлов модели. Всё, что снаружи, в обучение не берём.
MODEL_BBOX = (35.25, 54.19, 40.01, 56.90)


def lonlat_to_mercator(lon, lat):
    """Долгота и широта в метры проекции модели."""
    lat = max(min(lat, 89.9), -89.9)
    phi = math.radians(lat)
    sin_phi = math.sin(phi)
    con = _E * sin_phi
    ts = math.tan(math.pi / 4 - phi / 2) / ((1 - con) / (1 + con)) ** (_E / 2)
    x = _A * math.radians(lon)
    y = -_A * math.log(max(ts, 1e-15))
    return x, y


def mercator_to_lonlat(x, y):
    """Метры проекции модели в долготу и широту."""
    lon = math.degrees(x / _A)
    ts = math.exp(-y / _A)
    phi = math.pi / 2 - 2 * math.atan(ts)
    for _ in range(8):
        sin_phi = math.sin(phi)
        con = _E * sin_phi
        phi = math.pi / 2 - 2 * math.atan(ts * ((1 - con) / (1 + con)) ** (_E / 2))
    return lon, math.degrees(phi)


def meters_between(lon1, lat1, lon2, lat2):
    """Приближение в метрах. Для улиц города его достаточно."""
    lat = math.radians((lat1 + lat2) / 2)
    dx = (lon2 - lon1) * 111_320 * math.cos(lat)
    dy = (lat2 - lat1) * 110_540
    return math.hypot(dx, dy)


def line_length(coords):
    """Сумма длин отрезков линии, в метрах."""
    total = 0.0
    for a, b in zip(coords, coords[1:]):
        total += meters_between(a[0], a[1], b[0], b[1])
    return total


def sinuosity(coords):
    """Длина линии, делённая на прямую между концами. Прямая улица близка к 1."""
    length = line_length(coords)
    if len(coords) < 2:
        return 1.0
    straight = meters_between(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])
    if straight < 1:
        return 1.0
    return length / straight


def point_in_ring(lon, lat, ring):
    """Чёт-нечет. Кольцо можно передавать и замкнутым, и нет."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        crosses = (yi > lat) != (yj > lat)
        if crosses:
            x_at = (xj - xi) * (lat - yi) / (yj - yi + 1e-18) + xi
            if lon < x_at:
                inside = not inside
        j = i
    return inside


def _segments_cross(a, b, c, d):
    """Два отрезка пересекаются, если концы каждого лежат по разные стороны другого."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    s1 = side(a, b, c)
    s2 = side(a, b, d)
    s3 = side(c, d, a)
    s4 = side(c, d, b)
    return s1 * s2 < 0 and s3 * s4 < 0


def line_hits_ring(coords, ring):
    """Линия попадает в полигон, если вершина внутри или ребро пересекает границу."""
    if any(point_in_ring(x, y, ring) for x, y in coords):
        return True
    closed = list(ring)
    if closed[0] != closed[-1]:
        closed.append(closed[0])
    for a, b in zip(coords, coords[1:]):
        for c, d in zip(closed, closed[1:]):
            if _segments_cross(a, b, c, d):
                return True
    return False


def ring_bbox(ring):
    """Прямоугольник полигона: минимум и максимум долготы и широты."""
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def point_segment_meters(lon, lat, ax, ay, bx, by):
    """Расстояние от точки до отрезка, в метрах."""
    lat0 = math.radians(lat)
    def xy(x, y):
        return (
            (x - lon) * 111_320 * math.cos(lat0),
            (y - lat) * 110_540,
        )

    px, py = 0.0, 0.0
    qx, qy = xy(ax, ay)
    rx, ry = xy(bx, by)
    dx, dy = rx - qx, ry - qy
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        return math.hypot(qx - px, qy - py)
    t = max(0.0, min(1.0, ((px - qx) * dx + (py - qy) * dy) / length2))
    return math.hypot(qx + t * dx - px, qy + t * dy - py)


def distance_to_line(lon, lat, coords):
    """Кратчайшее расстояние от точки до ломаной, в метрах."""
    best = None
    for a, b in zip(coords, coords[1:]):
        dist = point_segment_meters(lon, lat, a[0], a[1], b[0], b[1])
        if best is None or dist < best:
            best = dist
    return best if best is not None else 1e12


def cell_of(lon, lat, step):
    """Номер клетки сетки. Шаг задаёт вызывающий: сшивка, разбиение или индекс карты."""
    return (math.floor(lon / step), math.floor(lat / step))


def parse_maxspeed(value):
    """Число км/ч из тега. Юридические коды России раскрыты явно."""
    if value is None:
        return None
    text = str(value).strip().lower()
    known = {"ru:urban": 60, "ru:rural": 90, "ru:motorway": 110, "ru:living_street": 20}
    if text in known:
        return known[text]
    digits = []
    for ch in text:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    number = int("".join(digits))
    if number <= 0 or number > 200:
        return None
    return number


def parse_lanes(value):
    """Целое число полос из тега OSM. Пустой и неправдоподобный тег даёт None."""
    if value is None:
        return None
    digits = []
    for ch in str(value).strip():
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    number = int("".join(digits))
    if number < 1 or number > 12:
        return None
    return number
