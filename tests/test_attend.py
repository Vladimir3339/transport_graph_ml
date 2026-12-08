"""Внимание должно снимать число полос с соседней линии, если на самой линии тега нет."""

from tgml.attend import AttentionModel


def _row(lanes, neighbor):
    return {
        "highway": "residential",
        "lanes_tag": -1,
        "maxspeed_tag": 60,
        "length_m": 200,
        "link": 0,
        "oneway": 0,
        "lanes": lanes,
        "p1": lanes * 400,
        "p2": 40 + lanes * 5,
        "nbr_pack": [[2, neighbor, 60, 180, 0, 0]],
    }


def test_attention_reads_the_neighbor_lane():
    rows = []
    for lanes in (1, 2, 3, 4):
        for _ in range(40):
            rows.append(_row(lanes, lanes))
    model = AttentionModel()
    model.epochs = 40
    model.fit(rows)
    pred = model.predict_rows([_row(2, 4), _row(1, 1)])
    assert abs(pred["lanes"][0] - 4) < abs(pred["lanes"][0] - 1)
    assert abs(pred["lanes"][1] - 1) < 1.5
