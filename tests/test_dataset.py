"""Сшивка ищет ближайшую линию и отбрасывает далёкую.

Близкая дуга остаётся, дуга в стороне не попадает в таблицу обучения.
"""

from tgml.dataset import match_arcs


def _road(coords):
    return {
        "highway": "residential",
        "oneway": 0,
        "bridge": 0,
        "tunnel": 0,
        "link": 0,
        "length_m": 100,
        "lanes_tag": 2,
        "maxspeed_tag": None,
        "sinuosity": 1,
        "degree": 2,
        "buildings": 4,
        "coords": coords,
    }


def test_match_keeps_a_close_arc_and_drops_a_far_one():
    roads = [_road([[37.60, 55.75], [37.62, 55.75]])]
    nodes = {
        1: (37.605, 55.7502),
        2: (37.606, 55.7502),
        3: (37.90, 55.90),
        4: (37.91, 55.90),
    }
    arcs = [
        {"n1": 1, "n2": 2, "lanes": 2, "p1": 800, "p2": 60},
        {"n1": 3, "n2": 4, "lanes": 1, "p1": 500, "p2": 40},
    ]
    result = match_arcs(arcs, nodes, roads, match_meters=40)
    assert result["missed"] == 1
    assert len(result["rows"]) == 1
    assert result["rows"][0]["lanes_tag"] == 2
    assert result["rows"][0]["buildings"] == 4
    assert result["distances"][0] < 40
