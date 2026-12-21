# Toric code under bit-flip noise

This demo estimates the string observables and connected correlations in [the manuscript (Figs. 2 and 4, Appendix C)](https://arxiv.org/abs/2610.41926). Run all commands from `toric_code/`.

## 1. System requirements and installation

Tested on macOS 26.5.1 (arm64) with CPython 3.12.16, NumPy 2.1.2, SciPy 1.18.1, PFAPACK 1.1.1, cotengra 0.8.4, autoray 0.11.0, opt_einsum 3.4.0 and Matplotlib 3.10.3. A standard CPU suffices. Allow about a minute on a desktop with binary wheels and fast internet (38 s for pip here). See [all tested versions](tested-environment.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

## 2. Run the demo

The input contains 1,000 simulated 4 × 4 error configurations at bit-flip probability 0.109, generated with seed 0. Use fresh output paths on repeat runs.

```sh
python run_toric.py inputs/demo_errors.npz results/demo
python verify_enumeration.py
```

The direct low-temperature Pfaffian calculation took 25.6 s on the test Mac. The independent enumeration check took 0.54 s and should end with a `PASS` line.

Compare `results/demo/summary.csv` and `results/demo/point_001.npz` (individual samples) with the files of the same name in `reference/`. The two string estimates repeat on both distance rows.

| Observable | CSV field | Mean | Standard error |
| --- | --- | ---: | ---: |
| Logical loop | `mean_x_gamma` | 0.55445311 | 0.02094412 |
| Open string of length 2 | `mean_x_halfgamma` | 0.65964872 | 0.02491405 |
| Connected correlation at distance 1 | `connected` | 0.07764861 | 0.01912316 |
| Connected correlation at distance 2 | `connected` | 0.07678106 | 0.01755278 |

## 3. Supply your own data

Edit a copy of `inputs/demo.csv` and substitute its path below. Keep the header and use one row per simulation. Choose even `L` ≥ 4, 0 < `p` < 0.5, integer `nsamples` ≥ 2 and integer `seed` ≥ 0.

```sh
python run_toric.py inputs/demo.csv results/seeded
```

Read `results/seeded/summary.csv` by parameter row and distance. The example takes 19.3 s and gives the same samples as the demo, labelled with seed `0` instead of `fixed`.

**Optional decoder.** Use a fresh CSV path for each run.

```sh
mkdir -p results
python estimate_toric_code_success_exact.py --size 4 --p 0.109 --samples 1000 --seed 0 --quiet --output results/decoder.csv
```

The last `running_average_success` in `results/decoder.csv` should be 0.69998018 ± 0.00717026 (one standard error, 1.44 s). Compare with `reference/decoder.csv`.
