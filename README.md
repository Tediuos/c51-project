# Where does C51's gain come from?

RL course project on C51 (Bellemare et al., 2017). Does C51 gain from learning the
distribution, or only from the cross-entropy loss? We compare DQN (MSE), HL-Gauss and
C51 on MinAtar (Breakout, Space Invaders) while increasing the sticky-action probability p.

## Folders

- `minatar/`: training code and published results (see Credit)
- `analysis/`: randomness experiment, Colab notebook, analysis and its tests
- `results/`: our results
- `figures/`: our figures
- `projection/`: C51 projection
- `toy/`: toy example
- `slides/`: presentation

## Credit

`minatar/` is a copy of
[aliyahyavi/hl-gauss-reproduction](https://github.com/aliyahyavi/hl-gauss-reproduction)
at commit `326274623812dd2867edf525787ca55cc75f1fd3`, by Ali Yahyavi, under the MIT licence
(`minatar/LICENSE`). Our only change is the `randomness` suite at the end of
`minatar/hlgauss/experiments.py`.
