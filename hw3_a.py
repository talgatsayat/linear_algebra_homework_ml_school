import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = np.linspace(0, 2 * np.pi, 1000)
plt.figure(figsize=(5, 5))
plt.plot(np.cos(t), np.sin(t), label="norm 2")
plt.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], label="norm 1")
plt.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], label="norm inf")
plt.axis("equal")
plt.grid()
plt.legend()
plt.savefig("hw3_a.png", dpi=150)

ugol = np.linspace(0, 2 * np.pi, 10000, endpoint=False)
u = np.stack([np.cos(ugol), np.sin(ugol)])
n1 = np.abs(u).sum(axis=0)
ninf = np.abs(u).max(axis=0)

print("norm 1:   min", n1.min(), "max", n1.max(), " konstanty:", 1, np.sqrt(2))
print("norm inf: min", ninf.min(), "max", ninf.max(), " konstanty:", 1 / np.sqrt(2), 1)
