# Toric code under bit-flip noise

This folder contains the toric-code simulations for [Lifting the mixed to the pure](https://arxiv.org/abs/2610.41926), Figs. 2 and 4 and Appendix C. The [Chern-insulator code](../chern_insulator/README.md) has its own environment and demo. All commands below start in `toric_code/`.

The demo evaluates the logical loop, the open string and the connected two-point function on 4,096 fixed disorder samples. The simulation, reference data and verification script run offline once the dependencies are installed.

## 1. System requirements and installation

| Component | Tested configuration |
| --- | --- |
| OS and interpreter | Debian GNU/Linux 13.7, x86-64, CPython 3.12.16 |
| Numerical libraries | NumPy 2.1.2, SciPy 1.18.1, PFAPACK 1.1.1 |
| Tensor contraction | cotengra 0.8.4, autoray 0.11.0, opt_einsum 3.4.0 |
| Plotting | Matplotlib 3.10.3 |
| Hardware | Standard CPU. No GPU, cluster or special hardware is required for the demo. |

Use Python 3.12 and a new virtual environment. These commands use a POSIX shell. The file `requirements.txt` pins the packages above. The full set of tested packages, including indirect dependencies, is in `tested-environment.txt`. The 4,096-sample demo was also tested on macOS 26.5.1 (arm64) with CPython 3.12.16 and the same packages.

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

Use a fresh output directory for each run. Allow about one to two minutes for the simulation on a desktop. On an arm64 Mac with one numerical thread, the first command took 67 seconds and the independent check took 0.43 seconds. The first plot took 22 seconds including creation of the Matplotlib font cache.

The demo uses 4,096 independent 4 × 4 error configurations drawn at bit-flip probability 0.109 with seed 0. The runner keeps every draw in order. It writes the per-sample arrays to `point_001.npz` and the two distance rows to `summary.csv`. Compare these files with the copies under `reference/`. The plot shows one standard error on either side of each estimate.

| Quantity | CSV column | Fixed demo | Standard error | Exact 4 × 4 average |
| --- | --- | ---: | ---: | ---: |
| Logical loop | `mean_x_gamma` | 0.57872809 | 0.01204669 | 0.58089630 |
| Open string of length 2 | `mean_x_halfgamma` | 0.65000287 | 0.01213893 | 0.64825942 |
| Connected correlation at distance 1 | `connected` | 0.08989200 | 0.00966596 | 0.10174970 |
| Connected correlation at distance 2 | `connected` | 0.05915785 | 0.00870062 | 0.05386405 |

The string estimates repeat on both rows. Count each once. The fixed demo column gives the expected numerical output for the supplied file. The last column gives an independent average over all 131,072 gauge classes of the 4 × 4 lattice, weighted by their probabilities under independent bit flips. All four demo estimates lie within 1.23 standard errors of these averages. New random draws will change the estimates.

![Logical loop, open string and connected two-point function for 4,096 samples](reference/observables.png)

The verification script independently sums all 65,536 spin configurations on a 4 × 4 torus for four disorder realizations at p = 0.12 and seed 1. It compares the high-temperature row-Schur solver, the direct low-temperature solver and the four-sector decoder with enumeration. Expect a final `PASS` line. The comparison uses tolerances of order 10⁻¹⁰.

## 3. Supply your own data

**Fixed errors.** Pass a NumPy archive like `inputs/demo_errors.npz`. Store binary arrays named `horizontal` and `vertical`, each of shape (N, L, L), and the scalar probability `p`. A 1 denotes an X error. Horizontal bonds connect (r, c) to (r, c+1) and vertical bonds connect (r, c) to (r+1, c), with periodic indices. Use the same p for all N samples. The runner evaluates them in order with equal weights. Use independent draws from the specified Bernoulli distribution to interpret the reported standard errors.

**Generated errors.** Edit a copy of `inputs/demo.csv`. Each row gives the even size L ≥ 4, bit-flip probability 0 < p < 0.5, number of samples ≥ 2 and nonnegative integer seed. The sample generator draws the horizontal array first and then the vertical array for each realization. The supplied CSV uses seed 0 to generate the same 4,096 samples. The results match the fixed-input run apart from the seed label.

```sh
python run_toric.py inputs/demo.csv results/seeded
```

**Decoder.** To estimate maximum-likelihood success on a small lattice, run the separate contraction script. The output directory must already exist.

```sh
mkdir -p results
python estimate_toric_code_success_exact.py --size 4 --p 0.109 --samples 4096 --seed 0 --quiet --output results/decoder.csv
```

For the same 4,096 draws, expect mean success 0.70544894 with a standard error of 0.00354490. This took 4.2 seconds on the Mac. See `reference/decoder.csv`. Each sample uses the largest of the four sector partition functions divided by their sum. The disorder average still has Monte Carlo uncertainty. Exact tensor contraction can require substantial memory at larger L.

## 4. From samples to manuscript observables

For each error chain E, map erroneous bonds to negative couplings on the Nishimori line. Evaluate the original and modified partition functions with the four torus twists. For a set of flipped bonds S, the sample weight is the square root of Z(E + S) / Z(E), where addition is modulo 2.

| Manuscript | Calculation |
| --- | --- |
| Fig. 2, Eqs. (16)–(19), (C12)–(C13) | The logical loop and open string are the averages of the weights for a full dual loop and its first L/2 edges, respectively. |
| Fig. 4, Eqs. (20) and (C7) | The connected correlation is the mean two-bond weight minus the product of the two single-bond means. The demo uses the chord distance (L/π) sin(πr/L). |

The review runner calls the original **direct low-temperature Pfaffian** routines and stops on numerical failure. It preserves every input draw. The original scripts and `src/tn2d_partition/` are unchanged. The original files specify no software license. The runner, plotting script, enumeration check, tables and demo outputs were added for review.

**Numerical caution.** The original low-temperature command uses row-Schur elimination by default. In a separate eight-sample test on Debian, it replaced four realizations while obtaining eight accepted samples at L = 4, p = 0.109, seed 0. At L = 4, p = 0.12, four samples and seed 1, one two-bond weight differed from direct summation by about 0.262 even with zero resamples. The direct backend avoids those intermediate pivots. At low noise and large L, subtracting nearly equal sector contributions can still lose precision. Validate such runs independently before fitting. The following separate eight-sample check compares two contractions of the high-temperature expansion.

```sh
python estimate_connected_x_by_distance.py --L 4 --p 0.109 --nsamples 8 --seed 0 --check-reference --output-dir results/high
```
