"""Scores, widths and C51 / HL-Gauss ratios with 51 and 201 atoms (Space Invaders).

Run: python analysis/analyze_atoms.py
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

from analyze import LOSSES, ROOT, STYLES, mean_ci, plt, ratio_ci, save, score

FILES = {51: os.path.join("randomness", "space_invaders__{}_p{}.npz"),
         201: os.path.join("atoms", "space_invaders__{}_b201_p{}.npz")}
METHODS = ("c51", "hl_gauss")
PS = (0.0, 0.25)


def width(file):
    """Standard deviation of "hist", mean over the last 10% of checkpoints, one value per seed."""
    with np.load(file) as z:
        hist, c = z["hist"].astype(float), json.loads(str(z["config"]))
    edges = np.linspace(c["v_min"], c["v_max"], c["num_bins"] + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    k = max(1, round(0.1 * hist.shape[1]))
    mean = hist @ centers
    std = np.sqrt((hist * (centers - mean[..., None]) ** 2).sum(axis=-1))
    return std[:, -k:].mean(axis=1)


def change_ci(a, b, a0, b0):
    """(mean(a) / mean(b)) / (mean(a0) / mean(b0)), 95% interval (log scale) and Welch df."""
    groups = (a, b, a0, b0)
    v = np.array([np.var(x, ddof=1) / len(x) / np.mean(x) ** 2 for x in groups])
    df = v.sum() ** 2 / sum(v ** 2 / [len(x) - 1 for x in groups])
    r = np.mean(a) / np.mean(b) / (np.mean(a0) / np.mean(b0))
    h = stats.t.ppf(0.975, df) * np.sqrt(v.sum())
    return r, r * np.exp(-h), r * np.exp(h), df


def load(folder):
    """{(method, atoms, p): file}; stops if a file is missing."""
    files = {(m, n, p): os.path.join(folder, name.format(m, p))
             for n, name in FILES.items() for m in METHODS for p in PS}
    missing = [f for f in files.values() if not os.path.exists(f)]
    if missing:
        sys.exit(f"{len(missing)} of {len(files)} result files are missing:\n  "
                 + "\n  ".join(os.path.normpath(f) for f in missing))
    return files


def compute(files):
    """{(quantity, atoms, p): (value, ci_low, ci_high, df)}"""
    scores = {key: score(f) for key, f in files.items()}
    out = {}
    for (m, n, p), f in files.items():
        out[f"{m} score", n, p] = mean_ci(scores[m, n, p])
        out[f"{m} width", n, p] = mean_ci(width(f))
    for p in PS:
        for n in FILES:
            out["c51/hl_gauss", n, p] = ratio_ci(scores["c51", n, p], scores["hl_gauss", n, p])
        out["c51/hl_gauss change", "201/51", p] = change_ci(
            *(scores[m, n, p] for n in (201, 51) for m in METHODS))
    return out


def draw(ax, table, quantity, p, shift, **style):
    v, lo, hi, _ = np.array([table[quantity, n, p] for n in FILES]).T
    ax.errorbar(np.arange(len(FILES)) + shift, v, yerr=[v - lo, hi - v], lw=2, ms=7,
                elinewidth=1.2, capsize=3, ls="-" if p == 0 else "--",
                mfc=style["color"] if p == 0 else "white", **style)


def figure(table, folder):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for p, shift in zip(PS, (-0.03, 0.03)):
        for m in METHODS:
            color, marker = STYLES[m]
            draw(left, table, f"{m} width", p, shift, color=color, marker=marker,
                 label=f"{LOSSES[m]}, p = {p:g}")
        draw(right, table, "c51/hl_gauss", p, shift, color="#333333", marker="o", label=f"p = {p:g}")
    right.axhline(1, color="#555555", ls=":", lw=1)
    left.set_ylim(bottom=0)
    left.set_ylabel("width (std, 95% CI)")
    right.set_ylabel("score, C51 / HL-Gauss (95% CI)")
    for ax in (left, right):
        ax.set_xlabel("number of atoms")
        ax.set_xticks(range(len(FILES)), list(FILES))
        ax.set_xlim(-0.3, len(FILES) - 0.7)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    save(fig, folder, "atoms")


def main(root=ROOT):
    table = compute(load(os.path.join(root, "results")))
    with open(os.path.join(root, "results", "atoms_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "atoms", "p", "value", "ci_low", "ci_high", "df"])
        for key, row in table.items():
            w.writerow([*key, *(float(x) for x in row)])
    figures = os.path.join(root, "figures")
    os.makedirs(figures, exist_ok=True)
    figure(table, figures)


if __name__ == "__main__":
    main()
