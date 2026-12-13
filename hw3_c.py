import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def u(x):
    return x ** 3

h = 10.0 ** (-np.arange(1, 13))
vpered = (u(1 + h) - u(1)) / h
sredn = (u(1 + h) - u(1 - h)) / (2 * h)
err_vpered = np.abs(vpered - 3)
err_sredn = np.abs(sredn - 3)

for i in range(12):
    print(h[i], err_vpered[i], err_sredn[i])
plt.loglog(h, err_vpered, "o-", label="forward")
plt.loglog(h, err_sredn, "s-", label="central")
plt.xlabel("h")
plt.ylabel("error")
plt.grid()
plt.legend()
plt.savefig("hw3_c.png", dpi=150)
print("slope forward:", np.polyfit(np.log10(h[:4]), np.log10(err_vpered[:4]), 1)[0])
print("slope central:", np.polyfit(np.log10(h[:4]), np.log10(err_sredn[:4]), 1)[0])
