"""Трансформер читает атрибут соседа и не смотрит на пустые места последовательности."""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from tgml.geo import cell_of  # noqa: E402
from tgml.transformer import NUM_FEATURES, SEQ_LEN, StreetTransformer, TransformerModel  # noqa: E402
from tgml.transformer_data import OBJECT_STEP, objects_in_radius  # noqa: E402


def _blank():
    return [0.0] * NUM_FEATURES


def _row(lanes, neighbor_lanes):
    kinds = [0] * SEQ_LEN
    nums = [_blank() for _ in range(SEQ_LEN)]
    kinds[0] = 1
    nums[0][6] = -1
    kinds[1] = 2
    nums[1][6] = neighbor_lanes
    return {
        "kinds": kinds,
        "nums": nums,
        "lanes": lanes,
        "p1": 800.0,
        "p2": 60.0,
        "highway": "residential",
        "lon": 37.6,
        "lat": 55.75,
    }


def test_padding_does_not_change_the_road_token():
    torch.manual_seed(1)
    model = StreetTransformer(dropout=0).eval()
    kinds = torch.tensor([[1, 2, 0], [1, 2, 3]])
    nums = torch.randn(2, 3, NUM_FEATURES)
    longer_kinds = torch.zeros(2, 4, dtype=torch.long)
    longer_nums = torch.zeros(2, 4, NUM_FEATURES)
    longer_kinds[:, :3] = kinds
    longer_nums[:, :3] = nums
    longer_nums[:, 3] = 50
    with torch.no_grad():
        short = model(kinds, nums, kinds == 0)
        long = model(longer_kinds, longer_nums, longer_kinds == 0)
    assert torch.allclose(short, long, atol=1e-5)


def test_transformer_reads_the_neighbor_lane():
    rows = []
    for lanes in (1, 4):
        for _ in range(40):
            rows.append(_row(lanes, lanes))
    model = TransformerModel(epochs=25, batch=40, dropout=0)
    model.fit(rows)
    pred = model.predict_rows([_row(1, 4), _row(4, 1)])
    assert pred["lanes"][0] > pred["lanes"][1]


def test_object_outside_the_corridor_is_dropped():
    lon, lat = 37.6, 55.75
    coords = [(lon - 0.001, lat), (lon + 0.001, lat)]
    cell = cell_of(lon, lat, OBJECT_STEP)
    far = (3, 2, lon + 2, lat, 10, 0, 1, -1, -1, 0)
    near = (3, 2, lon, lat + 0.0004, 12, 0, 1, 5, 15, 1)
    found = objects_in_radius(coords, {cell: [far, near]})
    assert len(found) == 1
    assert found[0][1][3] == 12
    assert abs(found[0][1][2]) > 20
