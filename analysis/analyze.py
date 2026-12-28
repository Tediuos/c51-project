"""Scores and C51 / HL-Gauss ratios of the randomness suite.

Run: python analysis/analyze.py
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GAMES = {"breakout": "Breakout", "space_invaders": "Space Invaders"}
LOSSES = {"mse": "DQN (MSE)", "hl_gauss": "HL-Gauss", "c51": "C51"}
STYLES = {"mse": ("#257de0", "o"), "hl_gauss": ("#f47230", "s"), "c51": ("#00b894", "^")}
PS = (0.0, 0.1, 0.25, 0.5)


def score(file):
    """Mean over the last 10% of checkpoints, one value per seed."""
    with np.load(file) as z:
        ret = z["ret"]
    k = max(1, round(0.1 * ret.shape[1]))
    return ret[:, -k:].mean(axis=1, dtype=float)


def mean_ci(x):
    """Mean, 95% t-interval and degrees of freedom."""
    m, df = np.mean(x), len(x) - 1
    h = stats.t.ppf(0.975, df) * np.std(x, ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h, df


def ratio_ci(a, b):
    """mean(a) / mean(b), 95% interval (delta method on the log) and Welch df."""
    va, vb = (np.var(x, ddof=1) / len(x) / np.mean(x) ** 2 for x in (a, b))
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    r, h = np.mean(a) / np.mean(b), stats.t.ppf(0.975, df) * np.sqrt(va + vb)
    return r, r * np.exp(-h), r * np.exp(h), df


def load(folder):
    """{(game, loss, p): scores}; stops if a file is missing."""
    files = {(g, l, p): os.path.join(folder, f"{g}__{l}_p{p}.npz")
             for g in GAMES for p in PS for l in LOSSES}
    missing = [f for f in files.values() if not os.path.exists(f)]
    if missing:
        sys.exit(f"{len(missing)} of {len(files)} result files are missing:\n  "
                 + "\n  ".join(os.path.normpath(f) for f in missing))
    return {key: score(f) for key, f in files.items()}


def compute(scores):
    """{(game, quantity, p): (value, ci_low, ci_high, df)}"""
    out = {key: mean_ci(x) for key, x in scores.items()}
    for g in GAMES:
        for p in PS:
            out[g, "c51/hl_gauss", p] = ratio_ci(scores[g, "c51", p], scores[g, "hl_gauss", p])
    return out


def draw(ax, table, game, quantity, shift=0.0, **style):
    v, lo, hi, _ = np.array([table[game, quantity, p] for p in PS]).T
    ax.errorbar(np.array(PS) + shift, v, yerr=[v - lo, hi - v], lw=2, ms=7, elinewidth=1.2,
                capsize=3, **style)


def panels(ylabel, sharey):
    fig, axes = plt.subplots(1, len(GAMES), figsize=(8, 3.4), sharey=sharey, layout="constrained")
    for ax, title in zip(axes, GAMES.values()):
        ax.set_title(title)
        ax.set_xlabel("sticky-action probability p")
        ax.set_xticks(PS, [f"{p:g}" for p in PS])
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    return fig, axes


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def fig_scores(table, folder):
    fig, axes = panels("score (mean, 95% CI)", sharey=False)
    for ax, g in zip(axes, GAMES):
        for i, (l, label) in enumerate(LOSSES.items()):
            color, marker = STYLES[l]
            draw(ax, table, g, l, shift=0.008 * (i - 1), color=color, marker=marker, label=label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    save(fig, folder, "randomness_scores")


def fig_ratio(table, folder):
    fig, axes = panels("C51 / HL-Gauss (95% CI)", sharey=True)
    for ax, g in zip(axes, GAMES):
        ax.axhline(1, color="#555555", ls="--", lw=1)
        draw(ax, table, g, "c51/hl_gauss", color="#333333", marker="o")
    save(fig, folder, "randomness_ratio")


def main(root=ROOT):
    table = compute(load(os.path.join(root, "results", "randomness")))
    with open(os.path.join(root, "results", "randomness_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "quantity", "p", "value", "ci_low", "ci_high", "df"])
        for key in sorted(table):
            w.writerow([*key, *(float(x) for x in table[key])])
    figures = os.path.join(root, "figures")
    os.makedirs(figures, exist_ok=True)
    fig_scores(table, figures)
    fig_ratio(table, figures)


if __name__ == "__main__":
    main()
