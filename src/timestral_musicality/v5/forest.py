"""Pure NumPy tree ensemble serializer and runner for zero dependency inference.

Adapted from microbians/humanizer (MIT License, https://github.com/microbians/humanizer).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

_CHUNK_ROWS = 4000


def _floor_float32(threshold: np.ndarray) -> np.ndarray:
    """Return the largest float32 not above each threshold so splits match float64."""
    near = threshold.astype(np.float32)
    return np.where(near > threshold, np.nextafter(near, np.float32(-np.inf)), near).astype(np.float32)


def _extract_tables(model: Any) -> tuple[list[tuple[Any, ...]], np.ndarray, float]:
    """Extract flat node arrays from scikit-learn forest or HistGradientBoosting models."""
    if hasattr(model, "estimators_"):
        trees: list[tuple[Any, ...]] = []
        for estimator in model.estimators_:
            tree = estimator.tree_
            leaf = tree.children_left < 0
            val = tree.value[:, :, 0]
            if val.ndim == 1:
                val = val[:, None]
            trees.append(
                (
                    tree.feature,
                    tree.threshold,
                    tree.children_left,
                    tree.children_right,
                    np.zeros(tree.node_count, dtype=bool),
                    leaf,
                    val,
                )
            )
        n_out = int(getattr(model, "n_outputs_", 1))
        return trees, np.zeros(n_out, dtype=np.float64), 1.0 / max(1, len(trees))

    trees = []
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("Categorical splits are not supported by Forest serializer.")
        trees.append(
            (
                nodes["feature_idx"],
                nodes["num_threshold"],
                nodes["left"],
                nodes["right"],
                nodes["missing_go_to_left"] > 0,
                nodes["is_leaf"] > 0,
                nodes["value"][:, None],
            )
        )
    base = np.ravel(model._baseline_prediction).astype(np.float64)
    return trees, base, 1.0


def save_forest(model: Any, path: str | Path) -> Path:
    """Serialize a scikit-learn tree ensemble into a compact pure NumPy .npz table."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    trees, base, share = _extract_tables(model)
    first = np.insert(np.cumsum([len(t[0]) for t in trees]), 0, 0)
    feature, threshold, left, right, missing, leaf, value = (
        np.concatenate([t[k] for t in trees]) for k in range(7)
    )
    offset = np.repeat(first[:-1], np.diff(first))
    here = np.arange(len(feature))
    np.savez_compressed(
        dest,
        feature=np.where(leaf, 0, feature).astype(np.int16),
        threshold=_floor_float32(np.where(leaf, 0.0, threshold)),
        left=np.where(leaf, here, left.astype(np.int64) + offset).astype(np.int32),
        right=np.where(leaf, here, right.astype(np.int64) + offset).astype(np.int32),
        missing_left=missing.astype(bool),
        value=value.astype(np.float32),
        first=first[:-1].astype(np.int32),
        base=base.astype(np.float64),
        share=np.array(share, dtype=np.float64),
        chance=np.array(hasattr(model, "predict_proba"), dtype=bool),
    )
    return dest


class Forest:
    """Zero dependency NumPy evaluator for serialized scikit-learn tree ensembles."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.feature = arrays["feature"]
        self.threshold = arrays["threshold"]
        self.left = arrays["left"]
        self.right = arrays["right"]
        self.missing_left = arrays["missing_left"]
        self.value = arrays["value"]
        self.first = arrays["first"]
        self.base = arrays["base"]
        self.share = float(np.ravel(arrays["share"])[0])
        self.chance = bool(np.ravel(arrays["chance"])[0])

    def _fall(self, x: np.ndarray) -> np.ndarray:
        at = np.tile(self.first, (len(x), 1))
        row = np.arange(len(x))[:, None]
        while True:
            seen = x[row, self.feature[at]]
            goes_left = np.where(np.isnan(seen), self.missing_left[at], seen <= self.threshold[at])
            after = np.where(goes_left, self.left[at], self.right[at])
            if np.array_equal(after, at):
                return self.value[at].astype(np.float64).sum(axis=1) * self.share + self.base
            at = after

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict values (or positive class probabilities when chance is True)."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        n_out = int(self.value.shape[1])
        if len(arr) == 0:
            return np.zeros((0,) if n_out == 1 else (0, n_out), dtype=np.float64)
        out = np.concatenate([self._fall(arr[k : k + _CHUNK_ROWS]) for k in range(0, len(arr), _CHUNK_ROWS)], axis=0)
        if n_out == 1:
            out = out[:, 0]
        if self.chance:
            out = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
        return out


def load_forest(path: str | Path) -> Forest:
    """Load a pure NumPy Forest from an .npz archive without pickle or scikit-learn."""
    with np.load(Path(path), allow_pickle=False) as stored:
        return Forest({name: stored[name] for name in stored.files})
