import numpy as np
from typing import Dict, List, Any

from core.energy import EnergyFunction


class DynamicalRetriever:
    """Gradient-based dynamics that refine a state towards stored memories.

    Small performance improvements: method-local references and typed returns.
    """

    def __init__(self, memories: np.ndarray, dt: float = 0.01, steps: int = 300):
        self.X = memories
        self.dt = dt
        self.steps = steps
        self.energy_fn = EnergyFunction(memories)

    def softmax(self, z: np.ndarray) -> np.ndarray:
        z = z - np.max(z)
        e = np.exp(z)
        return e / np.sum(e)

    def gradient(self, state: np.ndarray) -> np.ndarray:
        similarities = self.X @ state
        s = self.softmax(similarities)
        attractor_pull = self.X.T @ s
        return state - attractor_pull

    def run(
        self,
        query: np.ndarray,
        precision: np.ndarray,
        record_trajectory: bool = True,
        record_energies: bool = True,
    ) -> Dict[str, Any]:
        state = query.copy()

        trajectory: List[np.ndarray] = [] if record_trajectory else []
        energies: List[float] = [] if record_energies else []

        energy_fn = self.energy_fn
        grad_fn = self.gradient
        dt = self.dt

        for _ in range(self.steps):
            if record_trajectory:
                trajectory.append(state.copy())

            if record_energies:
                energies.append(energy_fn.energy(state))

            grad = grad_fn(state)
            update = -precision * grad
            state = state + dt * update

            norm = np.linalg.norm(state)
            if norm > 1e-8:
                state = state / norm

        return {
            "final_state": state,
            "trajectory": trajectory,
            "energies": energies,
        }