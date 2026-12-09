"""Трансформер: дорога смотрит на соседние линии и объекты OSM.

Позиция 0 — сама дорога. Дальше до восьми соседей по общим узлам и объекты
в коридоре вокруг оси. Пустые места закрыты маской. Метки Транснета в токены не входят.
"""

import numpy as np
import torch
from torch import nn

PAD = 0
SELF = 1
NEIGHBOR = 2
BUILDING = 3
LANDUSE = 4
AMENITY = 5
RAILWAY = 6
WATER = 7
N_KINDS = 8
MAX_NBR = 8
MAX_OBJ = 16
SEQ_LEN = 1 + MAX_NBR + MAX_OBJ
NUM_FEATURES = 20
TARGETS = ("lanes", "p1", "p2")


class StreetTransformer(nn.Module):
    """Несколько слоёв внимания. Ответ снимается с токена самой дороги."""

    def __init__(self, dropout=0.1, layers=4):
        super().__init__()
        width = 64
        self.kind = nn.Embedding(N_KINDS, 16)
        self.proj = nn.Linear(NUM_FEATURES, width - 16)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, kinds, nums, pad):
        """Склеивает тип токена и числа, прогоняет слои и читает ответ с первой позиции."""
        token = torch.cat([self.kind(kinds), self.proj(nums)], dim=-1)
        hidden = self.encoder(token, src_key_padding_mask=pad)
        return self.head(hidden[:, 0])


class TransformerModel:
    """Обучает трансформер и возвращает полосы, P1 и P2 в исходных единицах."""

    def __init__(self, epochs=30, batch=512, lr=1e-3, dropout=0.1, layers=4, seed=42):
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.dropout = dropout
        self.layers = layers
        self.seed = seed
        self.net = None
        self.mean = None
        self.std = None
        self.y_mean = None
        self.y_std = None

    def fit(self, rows):
        kinds, nums, target = _tables(rows)
        return self.fit_arrays(kinds, nums, target)

    def fit_arrays(self, kinds, nums, target):
        """Учит сеть по уже собранным матрицам. Пустые позиции в среднее не входят."""
        torch.manual_seed(self.seed)
        kinds = np.asarray(kinds, dtype=np.int64)
        nums = np.asarray(nums, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        seen = nums[kinds > 0]
        self.mean = seen.mean(axis=0)
        self.std = np.maximum(seen.std(axis=0), 0.5)
        self.y_mean = target.mean(axis=0)
        self.y_std = np.maximum(target.std(axis=0), 1.0)
        scaled = _scale(nums, kinds, self.mean, self.std)
        goal = (target - self.y_mean) / self.y_std
        self.net = StreetTransformer(dropout=self.dropout, layers=self.layers)
        self.net.train()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.L1Loss()
        count = len(kinds)
        rng = np.random.default_rng(self.seed)
        kind_t = torch.as_tensor(kinds)
        num_t = torch.as_tensor(scaled)
        goal_t = torch.as_tensor(goal)
        pad_t = kind_t == PAD
        for epoch in range(self.epochs):
            order = rng.permutation(count)
            total = 0.0
            seen_n = 0
            for start in range(0, count, self.batch):
                index = order[start : start + self.batch]
                pick = torch.as_tensor(index, dtype=torch.long)
                pred = self.net(kind_t[pick], num_t[pick], pad_t[pick])
                loss = loss_fn(pred, goal_t[pick])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(index)
                seen_n += len(index)
            print(f"  эпоха {epoch + 1}: L1 {total / seen_n:.4f}", flush=True)
        self.net.eval()
        return self

    def predict_rows(self, rows):
        kinds, nums, _ = _tables(rows)
        return self.predict_arrays(kinds, nums)

    def predict_arrays(self, kinds, nums):
        """Прогноз в исходных единицах: полосы, авт/ч и км/ч."""
        kinds = np.asarray(kinds, dtype=np.int64)
        nums = np.asarray(nums, dtype=np.float32)
        scaled = _scale(nums, kinds, self.mean, self.std)
        self.net.eval()
        with torch.no_grad():
            pred = self.net(
                torch.as_tensor(kinds),
                torch.as_tensor(scaled),
                torch.as_tensor(kinds == PAD),
            )
        restored = pred.numpy() * self.y_std + self.y_mean
        return {name: restored[:, pos] for pos, name in enumerate(TARGETS)}


def _tables(rows):
    """Собирает из строк три матрицы: типы токенов, числа и метки."""
    kinds = np.stack([np.asarray(row["kinds"], dtype=np.int64) for row in rows])
    nums = np.stack([np.asarray(row["nums"], dtype=np.float32) for row in rows])
    target = np.asarray([[row[name] for name in TARGETS] for row in rows], dtype=np.float32)
    return kinds, nums, target


def _scale(nums, kinds, mean, std):
    """Нормирует числа. Пустой токен после этого снова ноль, чтобы не шуметь."""
    scaled = (nums - mean.astype(np.float32)) / std.astype(np.float32)
    scaled[kinds == PAD] = 0
    return scaled.astype(np.float32)
