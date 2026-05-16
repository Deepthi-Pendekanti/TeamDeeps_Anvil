import numpy as np

EPS = 1e-8


class MemoryStore:
    """Normalized memory storage with similarity and top-k helpers.

    Patterns are L2-normalized on store so similarity computations
    correspond to cosine similarity.
    """

    def __init__(self):
        self.memories = None

    def store(self, patterns):
        """Store and L2-normalize `patterns` along axis=1.

        Parameters
        - patterns: array-like, shape (K, N)
        """
        patterns = np.asarray(patterns)
        norms = np.linalg.norm(patterns, axis=1, keepdims=True)
        self.memories = patterns / (norms + EPS)

    def similarities(self, query):
        """Return cosine similarities between stored memories and `query`."""
        query = query / (np.linalg.norm(query) + EPS)
        return self.memories @ query

    def topk(self, query, k=5):
        """Return top-k indices and scores for `query` (highest first)."""
        scores = self.similarities(query)
        # faster top-k extraction for large K
        k = min(k, scores.size)
        top_idx = np.argpartition(scores, -k)[-k:]
        order = np.argsort(scores[top_idx])  # ascending within top-k
        sorted_idx = top_idx[order][::-1]  # descending
        return sorted_idx, scores[sorted_idx]