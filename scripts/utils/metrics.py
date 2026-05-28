from __future__ import annotations

import math


def mae(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    return math.sqrt(
        sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    )


def ape_values(y_true: list[float], y_pred: list[float]) -> list[float]:
    return [abs(a - b) / max(1e-9, abs(a)) * 100.0 for a, b in zip(y_true, y_pred)]


def mape(y_true: list[float], y_pred: list[float]) -> float:
    values = ape_values(y_true, y_pred)
    return sum(values) / max(1, len(values))


def p95ape(y_true: list[float], y_pred: list[float]) -> float:
    values = sorted(ape_values(y_true, y_pred))
    if not values:
        return 0.0
    index = min(len(values) - 1, int(0.95 * (len(values) - 1)))
    return values[index]


def r2_score(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true:
        return 0.0
    mean_true = sum(y_true) / len(y_true)
    ss_tot = sum((value - mean_true) ** 2 for value in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "P95APE": p95ape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
