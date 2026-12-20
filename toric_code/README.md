# Toric code under bit-flip noise

This folder contains the toric-code simulations for [Lifting the mixed to the pure](https://arxiv.org/abs/2610.41926), Figs. 2 and 4 and Appendix C. The [Chern-insulator code](../chern_insulator/README.md) has its own environment and demo. All commands below start in `toric_code/`.

The quickest test evaluates the logical loop, the open string and the connected two-point function on eight fixed disorder samples. The simulation, reference data and verification script run offline once the dependencies are installed.

## 1. System requirements and installation

| Component | Tested configuration |
| --- | --- |
| OS and interpreter | Debian GNU/Linux 13.7, x86-64, CPython 3.12.16 |
| Numerical libraries | NumPy 2.1.2, SciPy 1.18.1, PFAPACK 1.1.1 |
| Tensor contraction | cotengra 0.8.4, autoray 0.11.0, opt_einsum 3.4.0 |
| Plotting | Matplotlib 3.10.3 |
| Hardware | Standard CPU. No GPU, cluster or special hardware is required for the demo. |

Use Python 3.12 and a new virtual environment. These commands use a POSIX shell. The file `requirements.txt` pins the packages above. The full set of tested packages, including indirect dependencies, is in `tested-environment.txt`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

Allow about one minute for a typical desktop installation with binary wheels and a fast network. A clean environment on the test host (AMD EPYC 9V74) took about 3 seconds to create and 12 seconds to populate with a warm package cache. A first download or a source build can take longer.

## 2. Run the demo

```sh
python run_toric.py inputs/demo_errors.npz results/demo
python verify_enumeration.py
python plot_observables.py results/demo/summary.csv results/demo/observables.png
```

Use an unused directory name for each run. The first command takes about one second on a desktop (0.70 seconds median across three test launches with one BLAS thread). The independent check took about 0.6 seconds. Matplotlib may take several extra seconds to build its font cache on the first plot.

The demo reads eight simulated 4 × 4 error configurations at bit-flip probability 0.109. It writes per-sample arrays in `point_001.npz` and two distance rows in `summary.csv`. Both have matching copies under `reference/`. The plot displays the two string observables and the connected correlation with one-standard-error bars.

| Quantity | CSV column | Expected value |
| --- | --- | ---: |
| Logical loop | `mean_x_gamma` | 0.47726989 |
| Open string of length 2 | `mean_x_halfgamma` | 0.67232961 |
| Connected correlation at distance 1 | `connected` | −0.10857657 |
| Connected correlation at distance 2 | `connected` | 0.12121515 |

The string estimates repeat on both rows. Count each once. Eight samples suffice to test the code. The small sample size makes the correlation estimates noisy.

The verification script independently sums all 65,536 spin configurations on a 4 × 4 torus for four disorder realizations at p = 0.12 and seed 1. It compares the high-temperature row-Schur solver, the direct low-temperature solver and the four-sector decoder with enumeration. Expect a final `PASS` line. The comparison uses tolerances of order 10⁻¹⁰.

## 3. Supply your own data

**Fixed errors.** Pass a NumPy archive like `inputs/demo_errors.npz`. Store binary arrays named `horizontal` and `vertical`, each of shape (N, L, L), and the scalar probability `p`. A 1 denotes an X error. Horizontal bonds connect (r, c) to (r, c+1) and vertical bonds connect (r, c) to (r+1, c), with periodic indices. Use the same p for all N samples. The runner evaluates them in order with equal weights. Use independent draws from the specified Bernoulli distribution to interpret the reported standard errors.

**Generated errors.** Edit a copy of `inputs/demo.csv`. Each row gives the even size L ≥ 4, bit-flip probability 0 < p < 0.5, number of samples ≥ 2 and nonnegative integer seed. The sample generator draws the horizontal array first and then the vertical array for each realization. This command regenerates the fixed demo using seed 0.

```sh
python run_toric.py inputs/demo.csv results/seeded
```

**Decoder.** To estimate maximum-likelihood success on a small lattice, run the separate contraction script. The output directory must already exist.

```sh
mkdir -p results
python estimate_toric_code_success_exact.py --size 4 --p 0.109 --samples 8 --seed 0 --quiet --output results/decoder.csv
```

Expect mean success 0.74624046 in about a second. See `reference/decoder.csv`. Each sample uses the largest of the four sector partition functions divided by their sum. The disorder average still has Monte Carlo uncertainty. Exact tensor contraction can require substantial memory at larger L.

## 4. From samples to manuscript observables

For each error chain E, map erroneous bonds to negative couplings on the Nishimori line. Evaluate the original and modified partition functions with the four torus twists. For a set of flipped bonds S, the sample weight is the square root of Z(E + S) / Z(E), where addition is modulo 2.

| Manuscript | Calculation |
| --- | --- |
| Fig. 2, Eqs. (16)–(19), (C12)–(C13) | Average the weights for the full dual loop and its first L/2 edges. Use the arithmetic means in the table above. |
| Fig. 4, Eqs. (20) and (C7) | For each separation r, subtract the product of the two single-bond means from the mean two-bond weight. Plot `connected` with `stderr_connected` against `chord` = (L/π) sin(πr/L). |

The review runner calls the original **direct low-temperature Pfaffian** routines and stops on numerical failure. It preserves every input draw. The original scripts and `src/tn2d_partition/` are unchanged. The original files specify no software license. The runner, plotting script, enumeration check, tables and demo outputs were added for review.

**Numerical caution.** The original low-temperature command uses row-Schur elimination by default. On this test system it replaced four realizations while obtaining eight accepted samples at L = 4, p = 0.109, seed 0. At L = 4, p = 0.12, four samples and seed 1, one two-bond weight differed from direct summation by about 0.262 even with zero resamples. The direct backend avoids those intermediate pivots. At low noise and large L, subtracting nearly equal sector contributions can still lose precision. Validate such runs independently before fitting. The following small-system check compares two contractions of the high-temperature expansion.

```sh
python estimate_connected_x_by_distance.py --L 4 --p 0.109 --nsamples 8 --seed 0 --check-reference --output-dir results/high
```

## 5. Optional figure calculations

The parameter tables reconstruct the figure settings from the preprint. For Fig. 2 the probability grid is inferred from the plot, from 0.060 to 0.160 in steps of 0.005 for even L from 6 to 16. For Fig. 4 the table uses p = 0.109 and even L from 4 to 18. Both use new seeds and one million draws per point. The original production records, seeds and fit scripts were unavailable.

Inspect the plans, then try the first point at reduced sample count.

```sh
python run_toric.py inputs/fig2.csv results/fig2 --strings-only --plan
python run_toric.py inputs/fig4.csv results/fig4 --plan
python run_toric.py inputs/fig2.csv results/small --strings-only --row 1 --samples 4
python run_toric.py inputs/fig4.csv results/corr --row 1 --samples 8
```

For production, remove `--samples` to use the table count. Use `--row k` to run one data row (starting at 1) in a separate output folder. Omitting `--row` selects the entire table. The plans cover 126 million and 8 million draws respectively. These are large calculations. Benchmark a few samples on the target hardware before allocating resources. The optional `--compiled` flag uses PFAPACK’s native library for full-matrix Pfaffians if available. It was checked on the demo.

The plotting command accepts either type of summary. It draws the unscaled estimates. To compare with the Fig. 2 collapse, use (0.109 − p)L^(1/ν) on the horizontal axis, with ν = 1.493 for the logical loop and 1.325 for the open string. Multiply the open-string mean and its uncertainty by L^1.6. These are the preprint’s reported parameters. No fit or full production run is included.
