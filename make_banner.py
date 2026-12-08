"""
Static profile banner: NumPy + Matplotlib only.
Writes banner-dark.svg and banner-light.svg (GitHub picks one per theme).

The figure on the right is real: 600 samples from a 3-component Gaussian
mixture, fitted with a hand-written EM algorithm, drawn as density contours.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

plt.rcParams["svg.fonttype"] = "path"     # text becomes outlines → looks identical everywhere

NAME = "Fares El Hamdaoui"
TAGLINE = "INDUSTRIAL MANAGEMENT STUDENT"
LINE3 = "Data Science  ·  Machine Learning"

SERIF = fm.FontProperties(family="Crimson Text", weight="semibold")
SANS = fm.FontProperties(family="Inter", weight="light")
MONO = fm.FontProperties(family="DejaVu Sans Mono")

THEMES = {
    "dark":  dict(bg="#0d1117", fg="#e6edf3", muted="#7d8590", faint="#21262d",
                  comps=["#58a6ff", "#d2a8ff", "#f0b37e"]),
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#656d76", faint="#eaeef2",
                  comps=["#0969da", "#8250df", "#bc4c00"]),
}

def spaced(s, gap=" "):          # thin spaces for letter tracking
    return gap.join(s)

# ------------------------------------------------------------- data + EM fit
rng = np.random.default_rng(3)
true_mu = np.array([[-1.6, -0.6], [1.4, 0.9], [0.7, -1.5]])
true_S = [np.array([[0.55, 0.30], [0.30, 0.45]]),
          np.array([[0.45, -0.25], [-0.25, 0.60]]),
          np.array([[0.30, 0.05], [0.05, 0.20]])]
X = np.vstack([rng.multivariate_normal(m, S, n)
               for m, S, n in zip(true_mu, true_S, [240, 220, 140])])

def gauss(X, mu, S):
    d = X - mu
    inv = np.linalg.inv(S)
    q = np.einsum("ni,ij,nj->n", d, inv, d)
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(S)))

K = 3
mu = X[rng.choice(len(X), K, replace=False)]
S = np.array([np.eye(2)] * K)
pi = np.ones(K) / K
for _ in range(200):                                   # EM
    R = np.stack([pi[k] * gauss(X, mu[k], S[k]) for k in range(K)], 1)
    R /= R.sum(1, keepdims=True)
    Nk = R.sum(0)
    pi = Nk / len(X)
    mu = (R.T @ X) / Nk[:, None]
    for k in range(K):
        d = X - mu[k]
        S[k] = (R[:, k, None] * d).T @ d / Nk[k] + 1e-6 * np.eye(2)
labels = R.argmax(1)
order = np.argsort(mu[:, 0])                           # stable colour order
labels = np.argsort(order)[labels]
mu, S, pi = mu[order], S[order], pi[order]

gx, gy = np.meshgrid(np.linspace(-4, 4, 400), np.linspace(-3.2, 3.2, 320))
G = np.c_[gx.ravel(), gy.ravel()]
dens = [pi[k] * gauss(G, mu[k], S[k]).reshape(gx.shape) for k in range(K)]

# ------------------------------------------------------------- draw
W, H = 12.0, 3.6
for theme, c in THEMES.items():
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.patch.set_facecolor(c["bg"])

    # right panel: the fitted mixture
    ax = fig.add_axes([0.56, 0.10, 0.40, 0.80])
    ax.set_facecolor(c["bg"])
    for k in range(K):
        lv = np.quantile(dens[k][dens[k] > 1e-4], [0.50, 0.66, 0.79, 0.89, 0.96])
        ax.contour(gx, gy, dens[k], levels=np.unique(lv), colors=c["comps"][k],
                   linewidths=0.8, alpha=0.9)
    for k in range(K):
        m = labels == k
        ax.scatter(X[m, 0], X[m, 1], s=3.5, color=c["comps"][k], alpha=0.55, lw=0)
        ax.plot(*mu[k], marker="+", ms=9, mew=1.2, color=c["fg"])
    ax.set_xlim(-3.9, 3.9); ax.set_ylim(-3.0, 3.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(c["muted"]); ax.spines[side].set_linewidth(0.6)
    ax.set_xticks([]); ax.set_yticks([])

    # left: typography
    fig.text(0.05, 0.60, NAME, color=c["fg"], fontproperties=SERIF, fontsize=50,
             va="baseline")
    fig.add_artist(plt.Line2D([0.052, 0.12], [0.50, 0.50], color=c["comps"][0],
                              lw=1.6, transform=fig.transFigure))
    fig.text(0.052, 0.37, spaced(TAGLINE), color=c["fg"], fontproperties=SANS,
             fontsize=12.5, va="baseline")
    fig.text(0.052, 0.25, LINE3, color=c["muted"], fontproperties=SANS,
             fontsize=13, va="baseline")

    fig.savefig(f"banner-{theme}.svg", facecolor=c["bg"])
    fig.savefig(f"/tmp/banner-{theme}.png", facecolor=c["bg"], dpi=100)
    plt.close(fig)
    print("wrote", f"banner-{theme}.svg")
