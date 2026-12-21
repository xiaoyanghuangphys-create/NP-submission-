# Chern insulator under flagged dephasing

This demo estimates conditional mutual information (CMI) and the spin-Hall Chern number in [the manuscript (Fig. 3a,b, Appendices D.3–D.4)](https://arxiv.org/abs/2610.41926). Run all commands from `chern_insulator/`.

The original simulations and requirements come from [yijian-physics/CP-fermion at f6d4577](https://github.com/yijian-physics/CP-fermion/tree/f6d457765672bf335f9e7324023b4cc612d0d375). The four CMI scripts are unchanged from [166f367](https://github.com/yijian-physics/CP-fermion/tree/166f367e574b34eba5bb019256e56f2f853b3d67).

## 1. System requirements and installation

Tested on macOS 26.5.1 (arm64) with CPython 3.12.16, NumPy 2.1.2 and Matplotlib 3.10.3. A standard CPU suffices. Allow about a minute on a desktop with binary wheels and fast internet (22 s for pip here). See [all tested versions](tested-environment.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

## 2. Run the demo

Both simulations use 20 × 30 sites, flux 2π/q, measurement probability 0.1 and base seed 1. Use fresh output paths on repeat runs.

```sh
python scan_flagged_cmi_coupled.py --lx 20 --ly 30 --q 4 --p-values 0.1 --ring-l 2 --nsample 32 --seed 1 --save results/cmi.npz --csv results/cmi.csv
python run_spin_hall.py inputs/demo.csv results/spin_hall
```

| Observable | Trajectories | Estimate | Standard error | Wall time |
| --- | ---: | ---: | ---: | ---: |
| Flagged-state CMI (nats) | 32 | 0.17463202 | 0.00716492 | 6.73 s |
| Spin-Hall Chern number | 16 | −0.95851468 | 0.00306321 | 0.77 s |

- **CMI.** On the torus (q = 4), a buffer of thickness ℓ = 2 surrounds a centered 2 × 2 region. Compare `total_mean` and `total_stderr` in `results/cmi.csv` with `reference/cmi.csv`. The matching archives are `results/cmi.npz` and `reference/cmi.npz`. Ignore timings.
- **Spin Hall.** The cylinder (q = 5) has open x, antiperiodic y and a cut at x = 10. Compare `C` and `C_stderr` in `results/spin_hall/summary.csv` with `reference/summary.csv`. This finite-size [partial translation](https://arxiv.org/abs/2404.10814) estimate uses the sign of Eq. (D33).

## 3. Supply your own data

**CMI.** Set `--p-values` (0 to 1), `--ring-l` (integer ℓ ≥ 0), `--nsample` (≥ 2 for uncertainty) and `--seed`. Require `lx` divisible by `q` and 2ℓ + 2 ≤ min(lx, ly). Each CSV row reports one rate and thickness, with a seed derived from the base seed and rate.

**Spin Hall.** Pass a copy of `inputs/demo.csv` to the runner. Keep the header. Use positive multiples of 10 for `lx` and 15 for `ly`, 0 ≤ `p` < 1, integer `nsample` ≥ 2 and integer `seed` ≥ 0. Each row produces a summary and a numbered archive. The demo’s `results/spin_hall/point_01.npz` corresponds to `reference/spin_hall.npz`, with samples in `reference/spin_hall_samples.csv`.
