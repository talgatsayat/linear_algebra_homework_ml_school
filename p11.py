import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng = np.random.default_rng(0)


def pca_eigh(Xc):
    
    N = Xc.shape[0] 
    S = Xc.T @ Xc / N   
    lam, Q = np.linalg.eigh(S)  
    order = np.argsort(lam)[::-1] 
    return lam[order], Q[:, order]

def pca_svd(Xc):
    
    N = Xc.shape[0]
    _, sig, Vt = np.linalg.svd(Xc, full_matrices=False)
    return sig ** 2 / N, Vt.T

def same_up_to_sign(Q1, Q2):
    
    return all(np.allclose(Q1[:, i], Q2[:, i]) or np.allclose(Q1[:, i], -Q2[:, i])
               for i in range(Q1.shape[1]))

def part_2d():
    C = np.array([[3.0, 1.5], [1.5, 1.0]])
    X = rng.multivariate_normal([2, -1], C, size=500)
    mean = X.mean(axis=0)
    Xc = X - mean
    lam, Q = pca_eigh(Xc)
    lam2, Q2 = pca_svd(Xc)
    
    print("lambda:", np.round(lam, 4))
    print("sigma^2/N:", np.round(lam2, 4))
    print("Q:", np.round(Q, 4).tolist())
    assert np.allclose(lam, lam2)
    assert same_up_to_sign(Q, Q2)

    lamC, QC = np.linalg.eigh(C)
    
    print("C eigenvalues:", np.round(lamC[::-1], 4))
    print("C eigenvectors:", np.round(QC[:, ::-1], 4).tolist())
    explained = lam[0] / lam.sum()
    print("explained:", round(explained, 4))

    q1 = Q[:, 0]
    proj = np.outer(Xc @ q1, q1)
    err = np.mean(np.sum((Xc - proj) ** 2, axis=1))
    
    print("error:", round(err, 4), round(lam[1], 4))
    assert np.isclose(err, lam[1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=8, alpha=0.5)
    
    for i, color in enumerate(["red", "green"]):
        d = np.sqrt(lam[i]) * Q[:, i]
        ax.annotate("", xy=mean + d, xytext=mean,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
        
    ax.set_aspect("equal")
    ax.set_title("principal directions")
    ax = axes[1]
    ax.scatter(X[:, 0], X[:, 1], s=8, alpha=0.25, label="data")
    P = proj + mean
    ax.scatter(P[:, 0], P[:, 1], s=8, color="red", label="projection")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title("projection on q1")
    fig.tight_layout()
    fig.savefig("p11.png", dpi=110)


def part_10d():
    
    X = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X = X + 0.05 * rng.normal(size=(500, 10))
    Xc = X - X.mean(axis=0)
    lam, _ = pca_eigh(Xc)
    
    print("10d lambda:", np.round(lam, 4).tolist())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(1, 11), lam, "o-")
    ax.set_xlabel("i")
    ax.set_title("eigenvalues")
    fig.tight_layout()
    fig.savefig("p11_10d.png", dpi=110)


def main():
    
    part_2d()
    part_10d()
    print("ok")


if __name__ == "__main__":
    main()
