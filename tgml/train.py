"""Опыты на одной и той же проверке. В сервис попадает победитель, не тест."""

import mlflow
import numpy as np

from tgml.attend import AttentionModel
from tgml.dataset import FEATURE_SETS
from tgml.geo import cell_of

TARGETS = ("lanes", "p1", "p2")
SPLIT_STEP = 0.25


def split_role(lon, lat):
    """0 — тест, 1 — проверка для выбора модели, 2 и больше — обучение."""
    cx, cy = cell_of(lon, lat, SPLIT_STEP)
    bucket = (cx * 73856093 ^ cy * 19349663) & 0xFFFFFFFF
    return bucket % 10


class MedianModel:
    """Медиана меток по классу OSM. Считается только на учебных строках."""

    def __init__(self):
        self.by_class = {}
        self.fallback = None

    def fit(self, rows):
        """Считает медиану полос, P1 и P2 отдельно для каждого класса дороги."""
        buckets = {}
        for row in rows:
            store = buckets.setdefault(row["highway"], {name: [] for name in TARGETS})
            for name in TARGETS:
                store[name].append(row[name])
        self.by_class = {
            kind: {name: float(np.median(values[name])) for name in TARGETS}
            for kind, values in buckets.items()
        }
        self.fallback = {
            name: float(np.median([row[name] for row in rows])) for name in TARGETS
        }
        return self

    def predict_rows(self, rows):
        """Для каждой строки берёт медиану её класса. Незнакомый класс получает общую медиану."""
        out = {name: [] for name in TARGETS}
        for row in rows:
            chosen = self.by_class.get(row["highway"], self.fallback)
            for name in TARGETS:
                out[name].append(chosen[name])
        return {name: np.asarray(values, dtype=float) for name, values in out.items()}


class MultiModel:
    """Одна и та же таблица признаков, отдельная регрессия на каждую цель."""

    def __init__(self, kind, features):
        self.kind = kind
        self.features = features
        self.classes_ = []
        self.numeric_ = []
        self.models = {}

    def _matrix(self, rows):
        """Класс дороги становится набором нулей и единиц, остальные признаки остаются числами."""
        numeric = [name for name in self.features if name != "highway"]
        table = []
        for row in rows:
            one_hot = [1.0 if row["highway"] == kind else 0.0 for kind in self.classes_]
            numbers = [float(row[name]) for name in numeric]
            table.append(one_hot + numbers)
        return np.asarray(table, dtype=float)

    def fit(self, rows):
        """Учит три отдельные модели: на полосы, на P1 и на P2. Линейная или бустинг."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        self.classes_ = sorted({row["highway"] for row in rows})
        self.numeric_ = [name for name in self.features if name != "highway"]
        matrix = self._matrix(rows)
        for name in TARGETS:
            y = np.asarray([row[name] for row in rows], dtype=float)
            if self.kind == "linear":
                model = Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=1.0))])
            else:
                model = HistGradientBoostingRegressor(
                    max_depth=6,
                    max_iter=120,
                    learning_rate=0.08,
                    random_state=42,
                )
            model.fit(matrix, y)
            self.models[name] = model
        return self

    def predict_rows(self, rows):
        """Три прогноза на тех же столбцах, что были при обучении."""
        matrix = self._matrix(rows)
        return {name: self.models[name].predict(matrix) for name in TARGETS}


class ResidualModel:
    """Сначала медиана класса, затем бустинг поправляет остаток."""

    def __init__(self, features):
        self.base = MedianModel()
        self.fix = MultiModel("boosting", features)

    def fit(self, rows):
        """Медиана учится на метках, бустинг учится на том, насколько метка от неё отстоит."""
        self.base.fit(rows)
        base = self.base.predict_rows(rows)
        shifted = []
        for pos, row in enumerate(rows):
            item = dict(row)
            for name in TARGETS:
                item[name] = row[name] - float(base[name][pos])
            shifted.append(item)
        self.fix.fit(shifted)
        return self

    def predict_rows(self, rows):
        """Прогноз — медиана класса плюс поправка бустинга."""
        base = self.base.predict_rows(rows)
        fix = self.fix.predict_rows(rows)
        return {name: base[name] + fix[name] for name in TARGETS}


class SnapModel:
    """Округляет прогноз к кодам, которые реально встретились в обучении."""

    def __init__(self, inner):
        self.inner = inner
        self.codes = {}

    def fit(self, rows):
        """Запоминает коды, которые встретились в учебных строках, и учит внутреннюю модель."""
        self.inner.fit(rows)
        for name in TARGETS:
            values = np.asarray([row[name] for row in rows], dtype=float)
            self.codes[name] = np.unique(values)
        return self

    def predict_rows(self, rows):
        """Каждое число заменяется ближайшим учебным кодом. Так P1 остаётся кодом модели."""
        pred = self.inner.predict_rows(rows)
        out = {}
        for name in TARGETS:
            values = np.asarray(pred[name], dtype=float)
            codes = self.codes[name]
            index = np.abs(values[:, None] - codes[None, :]).argmin(axis=1)
            out[name] = codes[index]
        return out


def _mae(model, rows):
    """Средняя абсолютная ошибка отдельно по полосам, P1 и P2."""
    pred = model.predict_rows(rows)
    scores = {}
    for name in TARGETS:
        true = np.asarray([row[name] for row in rows], dtype=float)
        scores[name] = float(np.mean(np.abs(true - pred[name])))
    return scores


def _better_than_median(scores, median_scores):
    """Модель проходит дальше, только если лучше медианы по всем трём целям сразу."""
    return all(scores[name] < median_scores[name] for name in TARGETS)


def _parts(rows):
    """Делит строки по клетке: 0 — тест, 1 — проверка, остальное — обучение."""
    grouped = {"train": [], "val": [], "test": []}
    for row in rows:
        role = split_role(row["lon"], row["lat"])
        if role == 0:
            grouped["test"].append(row)
        elif role == 1:
            grouped["val"].append(row)
        else:
            grouped["train"].append(row)
    return grouped


def train_models(rows, preprocess, mlflow_uri):
    """Учит опыты на одной проверке, выбирает победителя и записывает запуски в MLflow.

    Тест считается после выбора и в правило не входит. Номер победителя уходит в файл модели.
    """
    parts = _parts(rows)
    empty = [name for name, items in parts.items() if not items]
    if empty:
        raise SystemExit(f"Пустая выборка: {', '.join(empty)}.")

    features = FEATURE_SETS[preprocess]
    named = {
        "exp1_median": MedianModel().fit(parts["train"]),
        "exp2_linear": MultiModel("linear", features).fit(parts["train"]),
        "exp3_boosting": MultiModel("boosting", features).fit(parts["train"]),
    }
    if preprocess == "v3_neighbors":
        named["exp4_residual"] = ResidualModel(features).fit(parts["train"])
        named["exp5_snap"] = SnapModel(MultiModel("boosting", features)).fit(parts["train"])
        named["exp6_attention"] = AttentionModel().fit(parts["train"])
    val_scores = {name: _mae(model, parts["val"]) for name, model in named.items()}
    median_scores = val_scores["exp1_median"]
    # Сначала медиана. Модель занимает её место, только если лучше по всем трём целям.
    winner_name = "exp1_median"
    best_sum = sum(median_scores.values())
    for name in named:
        if not _better_than_median(val_scores[name], median_scores):
            continue
        total = sum(val_scores[name].values())
        if total < best_sum:
            winner_name = name
            best_sum = total

    # Тест считают один раз, когда победитель уже выбран.
    test_scores = {name: _mae(model, parts["test"]) for name, model in named.items()}
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("street-params")
    run_ids = {}
    for name in named:
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"preprocess": preprocess, "experiment": name})
            mlflow.log_metrics(
                {f"val_mae_{key}": value for key, value in val_scores[name].items()}
            )
            mlflow.log_metrics(
                {f"test_mae_{key}": value for key, value in test_scores[name].items()}
            )
            if name == winner_name:
                mlflow.set_tag("production", "true")
            run_ids[name] = run.info.run_id

    return {
        "winner_name": winner_name,
        "winner": named[winner_name],
        "preprocess": preprocess,
        "features": features,
        "run_id": run_ids[winner_name],
        "run_ids": run_ids,
        "counts": {name: len(items) for name, items in parts.items()},
        "val_mae": val_scores,
        "test_mae": test_scores,
        "rule": (
            "На проверочных клетках модель должна быть лучше медианы "
            "по полосам, P1 и P2. Среди таких берётся меньшая сумма ошибок. "
            "Тестовые клетки в выбор не входят."
        ),
    }
