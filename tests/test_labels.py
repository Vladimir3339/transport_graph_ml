"""Чтение маленькой копии таблиц Транснета."""

from tgml.labels import read_arcs, read_nodes


def test_reads_lanes_and_skips_closed_arcs(tmp_path):
    (tmp_path / "__SNode.txt").write_text(
        "Number\tX\tY\tHub\n1\t4187538\t7473200\t0\n2\t4187600\t7473300\t0\n",
        encoding="utf-8",
    )
    (tmp_path / "__SArc.txt").write_text(
        "Number\tN1\tN2\tLanes\tP1\tP2\tSpeed\n"
        "1\t1\t2\t2\t800\t60\t27\n"
        "2\t1\t2\t0\t800\t60\t1\n",
        encoding="utf-8",
    )
    nodes = read_nodes(tmp_path)
    arcs = read_arcs(tmp_path)
    assert len(nodes) == 2
    assert len(arcs) == 1
    assert arcs[0]["lanes"] == 2
    assert arcs[0]["p1"] == 800
    assert arcs[0]["p2"] == 60
    assert 36 < nodes[1][0] < 39
