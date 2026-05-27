from __future__ import annotations

import math
import statistics
import time
from typing import Protocol


class Regressor(Protocol):
    def fit(self, x: list[list[float]], y: list[float]) -> None: ...
    def predict(self, x: list[list[float]]) -> list[float]: ...


class MeanRegressor:
    def __init__(self) -> None:
        self.mean = 0.0

    def fit(self, x: list[list[float]], y: list[float]) -> None:
        self.mean = statistics.mean(y) if y else 0.0

    def predict(self, x: list[list[float]]) -> list[float]:
        return [self.mean for _ in x]


class LinearRegressor:
    def __init__(self, epochs: int = 250, lr: float = 0.01) -> None:
        self.epochs = epochs
        self.lr = lr
        self.weights: list[float] = []
        self.bias = 0.0
        self.means: list[float] = []
        self.scales: list[float] = []

    def _prepare(self, x: list[list[float]], fit: bool = False) -> list[list[float]]:
        if not x:
            return []
        cols = len(x[0])
        if fit:
            self.means = []
            self.scales = []
            for col in range(cols):
                values = [row[col] for row in x]
                mean = statistics.mean(values)
                scale = statistics.pstdev(values) or 1.0
                self.means.append(mean)
                self.scales.append(scale)
        return [
            [(row[col] - self.means[col]) / self.scales[col] for col in range(cols)]
            for row in x
        ]

    def fit(self, x: list[list[float]], y: list[float]) -> None:
        if not x:
            self.weights = []
            self.bias = 0.0
            return
        x_norm = self._prepare(x, fit=True)
        cols = len(x_norm[0])
        self.weights = [0.0] * cols
        self.bias = statistics.mean(y) if y else 0.0
        n = max(1, len(y))
        for _ in range(self.epochs):
            grad_w = [0.0] * cols
            grad_b = 0.0
            for row, target in zip(x_norm, y):
                pred = self.bias + sum(w * v for w, v in zip(self.weights, row))
                err = pred - target
                grad_b += err
                for col, value in enumerate(row):
                    grad_w[col] += err * value
            self.bias -= self.lr * grad_b / n
            for col in range(cols):
                self.weights[col] -= self.lr * grad_w[col] / n

    def predict(self, x: list[list[float]]) -> list[float]:
        x_norm = self._prepare(x, fit=False)
        return [
            max(0.0, self.bias + sum(w * v for w, v in zip(self.weights, row)))
            for row in x_norm
        ]


class TraditionalCostModel:
    def __init__(self, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        self.scale = 1.0

    def _score_one(self, row: list[float]) -> float:
        values = dict(zip(self.feature_names, row))
        is_range = values.get("feature_query_type", 0.0)
        if is_range >= 0.5:
            return (
                1.0
                + values.get("feature_range_len", 0.0)
                + 2.0 * values.get("feature_range_overlap_sstables", 0.0)
                + values.get("feature_estimated_iterator_count", 0.0)
                + values.get("feature_estimated_iterator_merge_fan_in", 0.0)
            )
        return (
            1.0
            + values.get("feature_num_levels", 0.0)
            + values.get("feature_candidate_sstables_total", 0.0)
            + values.get("feature_l0_overlap_degree", 0.0)
        )

    def fit(self, x: list[list[float]], y: list[float]) -> None:
        scores = [self._score_one(row) for row in x]
        mean_score = statistics.mean(scores) if scores else 1.0
        mean_target = statistics.mean(y) if y else 0.0
        self.scale = mean_target / max(1e-9, mean_score)

    def predict(self, x: list[list[float]]) -> list[float]:
        return [max(0.0, self.scale * self._score_one(row)) for row in x]


def make_regressor(name: str, feature_names: list[str]) -> Regressor:
    lowered = name.lower()
    if lowered == "tcm":
        return TraditionalCostModel(feature_names)
    try:
        if lowered == "random_forest":
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(n_estimators=100, max_depth=20, random_state=0)
        if lowered in {"xgboost", "xgb"}:
            try:
                from xgboost import XGBRegressor

                return XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    objective="reg:squarederror",
                    random_state=0,
                )
            except Exception:
                from sklearn.ensemble import GradientBoostingRegressor

                return GradientBoostingRegressor(random_state=0)
    except Exception:
        pass
    return LinearRegressor()


def timed_fit(model: Regressor, x: list[list[float]], y: list[float]) -> float:
    start = time.perf_counter()
    model.fit(x, y)
    return time.perf_counter() - start


def timed_predict(model: Regressor, x: list[list[float]]) -> tuple[list[float], float]:
    start = time.perf_counter()
    pred = model.predict(x)
    elapsed = time.perf_counter() - start
    per_row_us = elapsed / max(1, len(x)) * 1_000_000.0
    return list(pred), per_row_us
