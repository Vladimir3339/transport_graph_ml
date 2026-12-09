"""Один слой внимания: линия смотрит на соседей по общим узлам.

Сосед описан только тегами OSM. Метка Транснета соседа в расчёт не входит.
Это тот же приём, что у слова в контексте, только контекст — примыкающие дороги.
"""

import numpy as np

from tgml.roads import highway_rank

TARGETS = ("lanes", "p1", "p2")


def _token(row):
    """Шесть чисел линии: ранг класса, полосы, скорость, длина, съезд, односторонность."""
    return [
        float(highway_rank(row.get("highway"))),
        -1.0 if row.get("lanes_tag") is None else float(row["lanes_tag"]),
        -1.0 if row.get("maxspeed_tag") is None else float(row["maxspeed_tag"]),
        float(row.get("length_m") or 0),
        float(row.get("link") or 0),
        float(row.get("oneway") or 0),
    ]


def _softmax(scores):
    """Веса соседей. Вычитание максимума не даёт экспоненте уйти в бесконечность."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)


class AttentionModel:
    """Дорога и до восьми соседей. Пустые места в маске не получают вес."""

    def __init__(self):
        self.k = 8
        self.d = 6
        self.h = 8
        self.epochs = 30
        self.batch = 2048
        self.lr = 0.02
        self.mean = None
        self.std = None
        self.y_mean = None
        self.y_std = None
        rng = np.random.default_rng(42)
        scale = 0.05
        self.Wq = rng.normal(0, scale, (self.d, self.h))
        self.Wk = rng.normal(0, scale, (self.d, self.h))
        self.Wv = rng.normal(0, scale, (self.d, self.h))
        self.Wo = rng.normal(0, scale, (self.d + self.h, 3))
        self.bo = np.zeros(3)
        self._adam = {}

    def _arrays(self, rows):
        count = len(rows)
        own = np.zeros((count, self.d), dtype=float)
        nbr = np.zeros((count, self.k, self.d), dtype=float)
        mask = np.zeros((count, self.k), dtype=float)
        target = np.zeros((count, 3), dtype=float)
        for i, row in enumerate(rows):
            own[i] = _token(row)
            for j, item in enumerate((row.get("nbr_pack") or [])[: self.k]):
                nbr[i, j] = item
                mask[i, j] = 1.0
            for j, name in enumerate(TARGETS):
                target[i, j] = row[name]
        return own, nbr, mask, target

    def _scale(self, own, nbr):
        flat = np.concatenate([own, nbr.reshape(-1, self.d)], axis=0)
        return (flat[: len(own)] - self.mean) / self.std, (nbr - self.mean) / self.std

    def _forward(self, own, nbr, mask):
        """Дорога спрашивает соседей. Пустые места маски получают нулевой вес."""
        query = own @ self.Wq
        keys = nbr @ self.Wk
        values = nbr @ self.Wv
        scale = self.h ** 0.5
        scores = (keys * query[:, None, :]).sum(axis=2) / scale
        scores = np.where(mask > 0, scores, -1e9)
        weights = _softmax(scores)
        weights = np.where(mask > 0, weights, 0)
        weights_sum = weights.sum(axis=1, keepdims=True)
        weights = np.where(weights_sum > 0, weights / np.maximum(weights_sum, 1e-9), 0)
        context = (weights[:, :, None] * values).sum(axis=1)
        joined = np.concatenate([own, context], axis=1)
        pred = joined @ self.Wo + self.bo
        cache = (own, nbr, mask, query, keys, values, weights, joined, scale)
        return pred, cache

    def _backward(self, error, cache):
        own, nbr, mask, query, keys, values, weights, joined, scale = cache
        d_out = joined.T @ error
        d_bias = error.sum(axis=0)
        d_joined = error @ self.Wo.T
        d_own = d_joined[:, : self.d]
        d_context = d_joined[:, self.d :]
        d_weights = (d_context[:, None, :] * values).sum(axis=2)
        d_values = weights[:, :, None] * d_context[:, None, :]
        dot = (d_weights * weights).sum(axis=1, keepdims=True)
        d_scores = weights * (d_weights - dot)
        d_scores = np.where(mask > 0, d_scores, 0) / scale
        d_query = (d_scores[:, :, None] * keys).sum(axis=1)
        d_keys = d_scores[:, :, None] * query[:, None, :]
        d_wkv = nbr.reshape(-1, self.d).T @ d_values.reshape(-1, self.h)
        d_wkk = nbr.reshape(-1, self.d).T @ d_keys.reshape(-1, self.h)
        d_wq = own.T @ d_query
        return {
            "Wo": d_out,
            "bo": d_bias,
            "Wv": d_wkv,
            "Wk": d_wkk,
            "Wq": d_wq,
        }, d_own

    def _adam_step(self, name, value, grad):
        moment, velocity = self._adam.get(name, (np.zeros_like(value), np.zeros_like(value)))
        moment = 0.9 * moment + 0.1 * grad
        velocity = 0.999 * velocity + 0.001 * (grad * grad)
        self._adam[name] = (moment, velocity)
        return value - self.lr * moment / (np.sqrt(velocity) + 1e-8)

    def fit(self, rows):
        """Учит веса на учебных строках. Ошибка — знак отклонения, не квадрат."""
        own, nbr, mask, target = self._arrays(rows)
        seen = nbr[mask > 0]
        sample = own if len(seen) == 0 else np.concatenate([own, seen], axis=0)
        self.mean = sample.mean(axis=0)
        self.std = np.maximum(sample.std(axis=0), 1.0)
        self.y_mean = target.mean(axis=0)
        self.y_std = np.maximum(target.std(axis=0), 1e-3)
        own, nbr = self._scale(own, nbr)
        goal = (target - self.y_mean) / self.y_std
        count = len(rows)
        rng = np.random.default_rng(42)
        for _ in range(self.epochs):
            order = rng.permutation(count)
            for start in range(0, count, self.batch):
                index = order[start : start + self.batch]
                pred, cache = self._forward(own[index], nbr[index], mask[index])
                error = np.sign(pred - goal[index]) / len(index)
                grads, _ = self._backward(error, cache)
                self.Wo = self._adam_step("Wo", self.Wo, grads["Wo"])
                self.bo = self._adam_step("bo", self.bo, grads["bo"])
                self.Wv = self._adam_step("Wv", self.Wv, grads["Wv"])
                self.Wk = self._adam_step("Wk", self.Wk, grads["Wk"])
                self.Wq = self._adam_step("Wq", self.Wq, grads["Wq"])
        return self

    def predict_rows(self, rows):
        """Возвращает полосы, P1 и P2 в исходных единицах, не в нормированных."""
        own, nbr, mask, _ = self._arrays(rows)
        own, nbr = self._scale(own, nbr)
        pred, _ = self._forward(own, nbr, mask)
        restored = pred * self.y_std + self.y_mean
        return {name: restored[:, i] for i, name in enumerate(TARGETS)}
