import numpy as np
from typing import Any


class PrecisionEngine:
    """Compute an element-wise precision weighting for a query.

    The implementation normalizes a per-dimension confidence score,
    converts it to an uncertainty, and modulates by a gate derived
    from the top two memory scores. Returns a vector with length equal
    to the query dimensionality.
    """

    def compute(self, query: np.ndarray, memories: Any, scores: np.ndarray) -> np.ndarray:
        confidence = np.abs(query)
        mean_conf = np.mean(confidence) + 1e-8
        confidence = confidence / mean_conf

        uncertainty = 1.0 / (confidence + 1e-3)
        uncertainty = uncertainty / uncertainty.mean()

        # margin between top two candidates (scalar)
        margin = float(scores[0] - scores[1])
        gate = np.exp(-4.0 * margin)

        precision = 1.0 + 0.06 * gate * uncertainty
        precision = precision / precision.mean()
        precision = np.clip(precision, 0.95, 1.08)

        return precision


class IdentityPrecision:
    """Trivial precision engine that returns ones."""

    def compute(self, query: np.ndarray, memories: Any, scores: np.ndarray) -> np.ndarray:
        return np.ones(len(query))