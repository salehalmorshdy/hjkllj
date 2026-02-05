"""PolyTrack V2: lightweight polynomial tracker.

This module provides a simple tracker that collects (x, y) observations,
fits a polynomial model, and can produce predictions. It uses only the
standard library and solves the least squares problem with normal equations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Iterable, List, Tuple


Number = float


def _transpose(matrix: List[List[Number]]) -> List[List[Number]]:
    return [list(row) for row in zip(*matrix)]


def _matmul(a: List[List[Number]], b: List[List[Number]]) -> List[List[Number]]:
    result = [[0.0 for _ in range(len(b[0]))] for _ in range(len(a))]
    for i in range(len(a)):
        for k in range(len(b)):
            aik = a[i][k]
            for j in range(len(b[0])):
                result[i][j] += aik * b[k][j]
    return result


def _gaussian_elimination(a: List[List[Number]], b: List[Number]) -> List[Number]:
    n = len(a)
    aug = [row[:] + [b_val] for row, b_val in zip(a, b)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Matrix is singular; cannot solve.")
        aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot_val

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    return [aug[i][-1] for i in range(n)]


def _design_matrix(xs: Iterable[Number], degree: int) -> List[List[Number]]:
    return [[x ** power for power in range(degree + 1)] for x in xs]


@dataclass
class PolyTrackV2:
    """Collects observations and fits a polynomial model."""

    observations: List[Tuple[Number, Number]] = field(default_factory=list)
    coefficients: List[Number] | None = None

    def add_observation(self, x: Number, y: Number) -> None:
        self.observations.append((float(x), float(y)))

    def extend(self, data: Iterable[Tuple[Number, Number]]) -> None:
        for x, y in data:
            self.add_observation(x, y)

    def fit(self, degree: int) -> List[Number]:
        if degree < 0:
            raise ValueError("Degree must be non-negative.")
        if len(self.observations) < degree + 1:
            raise ValueError("Not enough observations to fit the model.")

        xs = [x for x, _ in self.observations]
        ys = [y for _, y in self.observations]
        design = _design_matrix(xs, degree)
        design_t = _transpose(design)
        normal_matrix = _matmul(design_t, design)
        normal_vector = _matmul(design_t, [[y] for y in ys])
        coeffs = _gaussian_elimination(normal_matrix, [row[0] for row in normal_vector])
        self.coefficients = coeffs
        return coeffs

    def predict(self, x: Number) -> Number:
        if self.coefficients is None:
            raise ValueError("Model has not been fit yet.")
        return sum(coef * (x ** power) for power, coef in enumerate(self.coefficients))

    def predict_many(self, xs: Iterable[Number]) -> List[Number]:
        return [self.predict(x) for x in xs]

    def to_json(self) -> str:
        return json.dumps(
            {
                "observations": self.observations,
                "coefficients": self.coefficients,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, payload: str) -> "PolyTrackV2":
        data = json.loads(payload)
        tracker = cls(observations=[tuple(item) for item in data.get("observations", [])])
        tracker.coefficients = data.get("coefficients")
        return tracker


if __name__ == "__main__":
    tracker = PolyTrackV2()
    tracker.extend([(0, 1), (1, 3), (2, 7), (3, 13)])
    coeffs = tracker.fit(degree=2)
    print("Coefficients:", coeffs)
    print("Prediction at x=4:", tracker.predict(4))
