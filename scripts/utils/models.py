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
    AVG_RECORD_BYTES = 160.0
    BLOCK_BYTES = 4096.0

    def __init__(self, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        self.scale = 1.0
        self.intercept = 0.0

    def _score_one(self, row: list[float]) -> float:
        values = dict(zip(self.feature_names, row))
        l0_runs = values.get("feature_num_files_L0", 0.0)
        active_disk_levels = sum(
            1.0 for level in range(1, 7) if values.get(f"feature_num_files_L{level}", 0.0) > 0.0
        )
        lookup_runs = max(1.0, l0_runs + active_disk_levels)

        batch_size = values.get("feature_batch_size", 0.0)
        if batch_size > 0.0:
            positive_ratio = values.get("feature_point_positive_ratio", 0.5)
            negative_ratio = values.get("feature_point_negative_ratio", 1.0 - positive_ratio)
            expected_hit_depth = max(1.0, active_disk_levels / 2.0)
            return max(
                1.0,
                batch_size * (negative_ratio * lookup_runs + positive_ratio * expected_hit_depth),
            )

        is_range = values.get("feature_query_type", 0.0)
        if is_range >= 0.5:
            range_len = values.get("feature_range_len", 0.0)
            scan_pages = math.ceil(range_len * self.AVG_RECORD_BYTES / self.BLOCK_BYTES)
            return max(1.0, lookup_runs + scan_pages)

        positive = values.get("feature_point_lookup_positive", 0.0)
        negative = values.get("feature_point_lookup_negative", 0.0)
        if positive > 0.0 or negative > 0.0:
            expected_hit_depth = max(1.0, active_disk_levels / 2.0)
            return max(1.0, negative * lookup_runs + positive * expected_hit_depth)

        return (
            1.0
            + l0_runs
            + active_disk_levels
            + values.get("feature_num_levels", 0.0)
        )

    def fit(self, x: list[list[float]], y: list[float]) -> None:
        scores = [self._score_one(row) for row in x]
        if not scores or not y:
            self.scale = 1.0
            self.intercept = 0.0
            return
        mean_score = statistics.mean(scores)
        mean_target = statistics.mean(y)
        variance = sum((score - mean_score) ** 2 for score in scores)
        if variance <= 1e-9:
            self.scale = mean_target / max(1e-9, mean_score)
            self.intercept = 0.0
            return
        covariance = sum((score - mean_score) * (target - mean_target) for score, target in zip(scores, y))
        self.scale = covariance / variance
        self.intercept = mean_target - self.scale * mean_score

    def predict(self, x: list[list[float]]) -> list[float]:
        return [max(0.0, self.intercept + self.scale * self._score_one(row)) for row in x]


def make_regressor(name: str, feature_names: list[str]) -> Regressor:
    lowered = name.lower()
    if lowered in {"mean", "constant", "mean_baseline"}:
        return MeanRegressor()
    if lowered == "tcm":
        return TraditionalCostModel(feature_names)
    try:
        if lowered == "random_forest":
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(n_estimators=100, max_depth=20, random_state=0)
        if lowered in {"mlp", "neural_network"}:
            from sklearn.neural_network import MLPRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.compose import TransformedTargetRegressor

            return TransformedTargetRegressor(
                regressor=make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=500,
                        random_state=0,
                        early_stopping=True,
                    ),
                ),
                transformer=StandardScaler(),
            )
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
