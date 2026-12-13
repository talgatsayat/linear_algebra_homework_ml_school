import numpy as np

def numerical_jacobian(F, x, h=1e-6):
    x = np.array(x, dtype=float)
    f0 = np.atleast_1d(F(x))
    J = np.zeros((len(f0), len(x)))
    for j in range(len(x)):
        e = np.zeros(len(x))
        e[j] = h
        J[:, j] = (np.atleast_1d(F(x + e)) - np.atleast_1d(F(x - e))) / (2 * h)
    return J

def sigma(z):
    return 1 / (1 + np.exp(-z))

def F7a(v):
    x, y = v
    return np.array([x + y ** 2, x * y])

def DF7a(v):
    x, y = v
    return np.array([[1, 2 * y], [y, x]])

W = np.array([[1.0, 2.0], [-1.0, 1.0]])
b = np.array([-3.0, 0.0])

def F7c(v):
    return sigma(W @ v + b)

def DF7c(v):
    s = sigma(W @ v + b)
    return np.diag(s * (1 - s)) @ W

def L(w, x, y):
    p = sigma(w @ x)
    return (p - y) ** 2

def grad_L(w, x, y):
    p = sigma(w @ x)
    return 2 * (p - y) * p * (1 - p) * x

rng = np.random.default_rng(0)
oshibki_7a = []
oshibki_7c = []
oshibki_8c = []

for i in range(5):
    v = rng.normal(size=2)
    oshibki_7a.append(np.abs(numerical_jacobian(F7a, v) - DF7a(v)).max())

for i in range(5):
    v = rng.normal(size=2)
    oshibki_7c.append(np.abs(numerical_jacobian(F7c, v) - DF7c(v)).max())

for i in range(5):
    w = rng.normal(size=2)
    x = rng.normal(size=2)
    chislo = numerical_jacobian(lambda ww: L(ww, x, 1.0), w)[0]
    oshibki_8c.append(np.abs(chislo - grad_L(w, x, 1.0)).max())

print("7a:", max(oshibki_7a))
print("7c:", max(oshibki_7c))
print("8c:", max(oshibki_8c))
