import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng = np.random.default_rng(0)


def make_image(m=200, n=300, noise=0.05):
    
    x = np.linspace(0, 3 * np.pi, n)
    y = np.linspace(0, 2 * np.pi, m)
    X, Y = np.meshgrid(x, y)
    
    return np.sin(X) * np.cos(Y) + X / 10 + noise * rng.normal(size=(m, n))


def rank_k(U, s, Vt, k):
    
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def main():
    
    A = make_image()
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    print("singular values:", np.round(s[:6], 2))

    ks = [1, 5, 20, 50]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].semilogy(s, ".")
    axes[0, 0].set_title("singular values")
    axes[0, 0].set_xlabel("i")
    axes[0, 1].imshow(A, cmap="gray")
    axes[0, 1].set_title("original")

    print("k, error, tail, ratio")
    
    for ax, k in zip([axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]], ks):
        Ak = rank_k(U, s, Vt, k)
        err = np.linalg.norm(A - Ak)
        tail = np.sqrt(np.sum(s[k:] ** 2))
        ratio = k * (m + n + 1) / (m * n)
        
        print(k, round(err, 4), round(tail, 4), round(ratio, 4))
        assert np.isclose(err, tail)
        ax.imshow(Ak, cmap="gray")
        ax.set_title(f"k = {k}")

    for ax in axes.flat[1:]:
        ax.set_xticks([])
        ax.set_yticks([])
        
    fig.tight_layout()
    fig.savefig("p10.png", dpi=110)
    two_norm = np.linalg.norm(A, 2)
    fro2 = np.linalg.norm(A, "fro") ** 2
    
    print("norm 2:", round(two_norm, 4), round(s[0], 4))
    print("fro^2:", round(fro2, 4), round(np.sum(s ** 2), 4))
    assert np.isclose(two_norm, s[0])
    assert np.isclose(fro2, np.sum(s ** 2))
    print("ok")


if __name__ == "__main__":
    main()
