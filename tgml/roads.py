"""Общие признаки линии OSM. Метки Транснета сюда не входят."""

RANKS = {
    "motorway": 8,
    "trunk": 7,
    "primary": 6,
    "secondary": 5,
    "tertiary": 4,
    "unclassified": 3,
    "road": 2,
    "residential": 2,
    "living_street": 2,
    "service": 1,
}


def highway_rank(name):
    """Чем крупнее класс, тем больше число. Неизвестный класс равен 2."""
    text = name or ""
    if text.endswith("_link"):
        text = text[: -len("_link")]
    return RANKS.get(text, 2)
