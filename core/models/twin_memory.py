import numpy as np


class TwinMemoryGenerator:

    def __init__(
        self,
        K=16,
        N=64,
        twin_noise=0.25,
        seed=42,
        anisotropy: float = 1.0,
        anisotropy_fraction: float = 0.25
    ):

        self.K = K

        self.N = N

        self.twin_noise = twin_noise

        self.rng = np.random.default_rng(seed)
        if self.K % 2 != 0:
            raise ValueError("TwinMemoryGenerator requires even K (pairs of parents and twins).")
        self.anisotropy = anisotropy
        self.anisotropy_fraction = anisotropy_fraction

    def generate(self):

        half = self.K // 2

        parents = self.rng.standard_normal(
            (half, self.N)
        )

        parents /= np.linalg.norm(
            parents,
            axis=1,
            keepdims=True
        )

        # apply anisotropy by scaling a subset of dimensions
        if self.anisotropy != 1.0 and self.anisotropy_fraction > 0.0:
            m = max(1, int(self.N * self.anisotropy_fraction))
            dims = self.rng.choice(self.N, size=m, replace=False)
            scale = np.ones(self.N)
            scale[dims] = self.anisotropy
            parents = parents * scale
            # re-normalize parents after anisotropic scaling
            parents /= np.linalg.norm(parents, axis=1, keepdims=True)

        twins = parents + self.twin_noise * self.rng.standard_normal((half, self.N))
        twins /= np.linalg.norm(twins, axis=1, keepdims=True)

        memories = np.concatenate([parents, twins], axis=0)
        return memories