"""Геометрия и разбор тегов. Внешние службы не нужны."""

from tgml.geo import (
    line_hits_ring,
    mercator_to_lonlat,
    meters_between,
    parse_lanes,
    parse_maxspeed,
    point_in_ring,
    sinuosity,
)


def test_mercator_roundtrip_near_moscow():
    lon, lat = mercator_to_lonlat(4187538.0, 7473200.0)
    assert 36 < lon < 39
    assert 54 < lat < 57


def test_point_inside_square():
    ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_ring(0.5, 0.5, ring)
    assert not point_in_ring(1.5, 0.5, ring)


def test_line_crossing_ring():
    ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert line_hits_ring([(0.2, 0.2), (0.8, 0.8)], ring)
    assert not line_hits_ring([(2, 2), (3, 3)], ring)


def test_sinuosity_of_straight_line():
    value = sinuosity([(37.6, 55.75), (37.61, 55.75)])
    assert 0.99 < value < 1.01
    assert meters_between(37.6, 55.75, 37.61, 55.75) > 500


def test_parse_tags():
    assert parse_maxspeed("RU:urban") == 60
    assert parse_maxspeed("60") == 60
    assert parse_maxspeed("signals") is None
    assert parse_lanes("2") == 2
    assert parse_lanes(None) is None
