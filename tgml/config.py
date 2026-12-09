"""Чтение путей и обязательных настроек. Секретов в работе нет."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Дороги, по которым в модели едет автомобиль. Пешие линии сюда не входят.
ROAD_KINDS = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}


def load_yaml(name):
    """Читает файл из configs. Обучение берёт train.yaml, сервис — inference.yaml."""
    path = ROOT / "configs" / name
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def require_env(name):
    """Останавливает запуск, если обязательная переменная пустая."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Не задан обязательный параметр: {name}.")
    return value


def project_path(value):
    """Относительный путь считает от корня проекта, не от домашнего каталога."""
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def load_dotenv():
    """Подхватывает .env, если он есть. Уже заданные переменные не затирает."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        os.environ.setdefault(key.strip(), raw.strip())
