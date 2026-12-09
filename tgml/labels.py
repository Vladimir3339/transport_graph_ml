"""Метки с уличных дуг модели Москвы.

Полосы, P1 и P2 — это коды модели, не замер с детектора.
Колонка Speed сюда не читается: в Транснете это скорость общественного транспорта.
"""

from tgml.geo import mercator_to_lonlat


def _rows(path):
    """Строки таблицы Транснета. Первая строка — имена колонок через табуляцию."""
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    header = lines[0].split("\t")
    index = {name: pos for pos, name in enumerate(header)}
    for line in lines[1:]:
        if line:
            yield index, line.split("\t")


def read_nodes(text_dir):
    """Номер узла -> долгота, широта."""
    nodes = {}
    for index, parts in _rows(text_dir / "__SNode.txt"):
        number = int(parts[index["Number"]])
        x = float(parts[index["X"]])
        y = float(parts[index["Y"]])
        nodes[number] = mercator_to_lonlat(x, y)
    return nodes


def read_arcs(text_dir):
    """Уличные дуги с метками. Нулевые полосы — не автомобиль, их нет в обучении."""
    arcs = []
    for index, parts in _rows(text_dir / "__SArc.txt"):
        lanes = int(float(parts[index["Lanes"]]))
        if lanes <= 0:
            continue
        arcs.append(
            {
                "n1": int(parts[index["N1"]]),
                "n2": int(parts[index["N2"]]),
                "lanes": lanes,
                "p1": float(parts[index["P1"]]),
                "p2": float(parts[index["P2"]]),
            }
        )
    return arcs
