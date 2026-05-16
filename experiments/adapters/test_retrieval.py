import numpy as np

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

from core.retrieval import RetrievalSystem


# random generator
rng = np.random.default_rng(42)

# create synthetic memories
patterns = rng.standard_normal((16, 64))

# create noisy query near memory 3
query = patterns[3] + 0.2 * rng.standard_normal(64)

# initialize retrieval system
system = RetrievalSystem()

# build memory store
system.build_memory(patterns)

# run retrieval
result = system.retrieve(query)

# print outputs
print()

print("Prediction:")
print(result["prediction"])

print()

print("Top Similarity:")
print(np.max(result["scores"]))

print()

print("Precision Shape:")
print(result["precision"].shape)

print()

print("First 10 Energy Values:")
print(result["energies"][:10])

print()

print("Final Energy:")
print(result["energies"][-1])

# plot energy descent
plt.figure(figsize=(8, 5))

energies = np.array(
    result["energies"]
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)

plt.plot(
    energies,
    marker="o"
)

plt.title("Full Energy Descent")

plt.xlabel("Step")

plt.ylabel("Energy")

plt.grid(True)

plt.subplot(1, 2, 2)

plt.plot(
    energies[1:],
    marker="o"
)

plt.title("Zoomed Convergence")

plt.xlabel("Step")

plt.ylabel("Energy")

plt.grid(True)

plt.tight_layout()

plt.show()
