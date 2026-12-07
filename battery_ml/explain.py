"""Exact interventional Shapley values over the raw measured inputs.

With five inputs there are only 2^5 coalitions, so every coalition is evaluated
directly against a fixed background sample: no approximation and no compiled SHAP
dependency. Values explain the raw regression output, before the output policy.
"""
from itertools import combinations
from math import factorial
import numpy as np
import pandas as pd


def shapley(predict_fn, row: pd.Series, background: pd.DataFrame, inputs):
    """predict_fn(frame) -> raw predictions. Returns (base_value, {input: contribution})."""
    n = len(inputs)
    values = {}
    for size in range(n + 1):
        for subset in combinations(range(n), size):
            frame = background.copy()
            for i in subset:
                frame[inputs[i]] = row[inputs[i]]
            values[subset] = float(np.mean(predict_fn(frame)))
    phi = {}
    for i, name in enumerate(inputs):
        total = 0.0
        others = [j for j in range(n) if j != i]
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for subset in combinations(others, size):
                total += weight * (values[tuple(sorted(subset + (i,)))] - values[subset])
        phi[name] = total
    return values[()], phi


if __name__ == "__main__":
    # Self-check: for an additive model, Shapley value = coefficient * (x - background mean).
    bg = pd.DataFrame({"a": [0.0, 2.0], "b": [1.0, 3.0]})
    base, phi = shapley(lambda f: 3 * f.a + 2 * f.b, pd.Series({"a": 4.0, "b": 1.0}), bg, ["a", "b"])
    assert np.isclose(base, 3 * 1 + 2 * 2) and np.isclose(phi["a"], 9) and np.isclose(phi["b"], -2)
    print("ok")
