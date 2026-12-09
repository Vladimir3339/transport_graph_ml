"""Один проход по выгрузке OSM. Пишет дороги и сетку зданий."""

import hashlib
import os

from tgml.config import load_dotenv, project_path, require_env
from tgml.extract import extract


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    """Проверяет сумму выгрузки и вырезает дороги внутри прямоугольника модели."""
    load_dotenv()
    pbf = project_path(require_env("OSM_PBF"))
    roads = project_path(os.environ.get("ROADS_PATH", "data/processed/roads.geojsonl"))
    grid = roads.parent / "buildings_grid.json"
    if not pbf.exists():
        raise SystemExit(f"Нет выгрузки OSM: {pbf}")
    sidecar = pbf.with_name(pbf.name + ".md5")
    print("считаю контрольную сумму выгрузки", flush=True)
    digest = md5_file(pbf)
    if sidecar.exists():
        expected = sidecar.read_text(encoding="utf-8").split()[0].strip()
        if expected.lower() != digest:
            raise SystemExit(f"Сумма OSM не совпала: {digest}, ожидалось {expected}.")
    print(f"md5 {digest}", flush=True)
    print("читаю выгрузку", flush=True)
    road_count, cell_count = extract(pbf, roads, grid)
    print(f"дорог {road_count}, клеток с зданиями {cell_count}", flush=True)
    print(f"записано {roads}", flush=True)


if __name__ == "__main__":
    main()
