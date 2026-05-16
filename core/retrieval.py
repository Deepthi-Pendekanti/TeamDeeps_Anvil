from core.memory_store import MemoryStore

from core.precision import (
    PrecisionEngine,
    IdentityPrecision,
)

from core.dynamics import (
    DynamicalRetriever,
)

import numpy as np
from typing import Dict, Any


class RetrievalSystem:
    """High-level retrieval system that composes storage, precision, and dynamics.

    Small performance improvements: cache attribute lookups and use local
    variables in hot paths.
    """

    def __init__(self, use_precision: bool = True, record_trajectory: bool = True, record_energies: bool = True):
        self.use_precision = use_precision
        self.store_engine = MemoryStore()

        if use_precision:
            self.precision_engine = PrecisionEngine()
        else:
            self.precision_engine = IdentityPrecision()

        self.dynamics: DynamicalRetriever | None = None
        # controls whether dynamics.run records trajectory/energies (can impact speed)
        self.record_trajectory = record_trajectory
        self.record_energies = record_energies

    def build_memory(self, patterns: np.ndarray) -> None:
        self.store_engine.store(patterns)
        self.dynamics = DynamicalRetriever(self.store_engine.memories)

    def iterative_refinement(self, query: np.ndarray, steps: int = 7) -> np.ndarray:
        current = query.copy()

        for step in range(steps):
            memories = self.store_engine.memories
            similarities = memories @ current
            best_idx = np.argmax(similarities)
            prototype = memories[best_idx]

            # progressively stronger projection
            alpha = 0.6 + 0.1 * step

            current = (1 - alpha) * current + alpha * prototype
            current = current / (np.linalg.norm(current) + 1e-8)

        return current

    def retrieve(self, query: np.ndarray) -> Dict[str, Any]:
        """Retrieve the most likely stored pattern for `query`.

        Returns a dictionary containing `prediction`, `scores`, `precision`, `final_state`,
        `trajectory`, and `energies`.
        """
        if self.use_precision:
            query = self.iterative_refinement(query)

        # cache hot attributes
        store = self.store_engine
        precision_engine = self.precision_engine
        dynamics = self.dynamics

        idx, scores = store.topk(query, k=5)
        memories = store.memories[idx]

        precision = precision_engine.compute(query, memories, scores)

        dynamics_result = dynamics.run(query, precision, record_trajectory=self.record_trajectory, record_energies=self.record_energies)
        final_state = dynamics_result["final_state"]

        similarities = store.memories @ final_state
        prediction = int(np.argmax(similarities))

        return {
            "prediction": prediction,
            "scores": similarities,
            "precision": precision,
            "final_state": final_state,
            "trajectory": dynamics_result["trajectory"],
            "energies": dynamics_result["energies"],
        }