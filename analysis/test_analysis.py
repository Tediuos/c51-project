"""Checks of the randomness suite and of analyze.py. Run: python analysis/test_analysis.py"""
import csv
import json
import os
import runpy
import tempfile

import numpy as np

import analyze

HERE = os.path.dirname(os.path.abspath(__file__))
MINATAR = os.path.join(HERE, "..", "minatar")
EXPERIMENTS = os.path.join(MINATAR, "hlgauss", "experiments.py")
PUBLISHED = {
    ("control", "breakout__mse_lr2.5e-4"): 14.0,
    ("control", "space_invaders__mse_lr2.5e-4"): 63.4,
    ("main_v30", "breakout__hl_gauss_v30"): 14.6,
    ("main_v30", "space_invaders__hl_gauss_v30"): 72.2,
    ("main_v30", "breakout__c51_v30"): 13.0,
    ("main_v30", "space_invaders__c51_v30"): 55.6,
}


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_suite():
    suite = runpy.run_path(EXPERIMENTS)["SUITES"]["randomness"]
    runs = suite["runs"]()
    assert suite["games"] == ["breakout", "space_invaders"]
    assert suite["seeds"] == [0, 1, 2, 3, 4] and suite["frames"] == 3_000_000
    assert len(runs) == 12
    grid = {(l, p) for l in ("mse", "hl_gauss", "c51") for p in (0.0, 0.1, 0.25, 0.5)}
    assert {(c["loss"], c["sticky_prob"]) for _, c in runs} == grid
    for tag, c in runs:
        assert tag == f"{c['loss']}_p{c['sticky_prob']}"
        rest = {k: v for k, v in c.items() if k not in ("loss", "sticky_prob")}
        assert rest == dict(lr=2.5e-4, adam_eps=3.125e-4, v_max=30.0), (tag, rest)


def test_same_block():
    block = read(os.path.join(HERE, "randomness_suite.txt"))
    assert read(EXPERIMENTS).endswith("})\n\n\n" + block)
    cells = json.loads(read(os.path.join(HERE, "randomness_colab.ipynb")))["cells"]
    assert all(c["cell_type"] == "code" for c in cells)
    found = [s for s in ("".join(c["source"]) for c in cells) if s.startswith("%%writefile")]
    assert len(found) == 1
    magic, body = found[0].split("\n", 1)
    assert magic == "%%writefile -a hlgauss/experiments.py"
    assert body.rstrip("\n") == "\n\n" + block.rstrip("\n")


def test_published_scores():
    for (folder, name), want in PUBLISHED.items():
        s = np.concatenate([analyze.score(os.path.join(MINATAR, "results", d, name + ".npz"))
                            for d in (folder, folder + "_more")])
        print(f"   {name}: {s.mean():.1f} ({len(s)} seeds)")
        assert len(s) == 10 and round(s.mean(), 1) == want, (name, s.mean())


def test_intervals():
    a, b = np.array([9.0, 10.0, 11.0]), np.array([18.0, 20.0, 22.0])
    m, lo, hi, df = analyze.mean_ci(a)
    assert df == 2 and np.allclose((m, lo, hi), (10, 10 - 4.30265 / 3 ** 0.5, 10 + 4.30265 / 3 ** 0.5))
    # same relative variance, 1/300, in both groups: Welch df = 4, se of the log = sqrt(2/300)
    r, lo, hi, df = analyze.ratio_ci(a, b)
    h = 2.776445 * (2 / 300) ** 0.5
    assert np.allclose((r, lo, hi, df), (0.5, 0.5 * np.exp(-h), 0.5 * np.exp(h), 4))


def test_figures_on_fake_data():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "results", "randomness")
        os.makedirs(data)
        for g in analyze.GAMES:
            for p in analyze.PS:
                for l in analyze.LOSSES:
                    np.savez(os.path.join(data, f"{g}__{l}_p{p}.npz"), ret=rng.normal(20, 2, (5, 60)))
        analyze.main(root)
        assert sorted(os.listdir(os.path.join(root, "figures"))) == [
            "randomness_ratio.pdf", "randomness_ratio.png",
            "randomness_scores.pdf", "randomness_scores.png"]
        with open(os.path.join(root, "results", "randomness_scores.csv"), newline="") as f:
            assert len(list(csv.DictReader(f))) == 2 * 4 * (3 + 1)
        # a missing file is named, and stops the analysis
        os.remove(os.path.join(data, "breakout__c51_p0.5.npz"))
        try:
            analyze.main(root)
        except SystemExit as e:
            assert "1 of 24" in str(e) and "breakout__c51_p0.5.npz" in str(e)
        else:
            raise AssertionError("missing file not reported")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
