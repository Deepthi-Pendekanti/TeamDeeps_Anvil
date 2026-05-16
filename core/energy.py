import numpy as np


class EnergyFunction:

    def __init__(
        self,
        memories,
        beta=8.0,
        eta=0.5
    ):

        self.X = memories

        self.beta = beta

        self.eta = eta

    def energy(self, state):

        similarities = self.X @ state

        z = self.beta * similarities

        z = z - np.max(z)

        logsumexp = np.log(
            np.sum(np.exp(z))
        )

        quadratic = 0.5 * np.dot(
            state,
            state
        )

        return (
            quadratic
            - (self.eta / self.beta)
            * logsumexp
        )