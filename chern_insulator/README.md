# Chern insulator under flagged dephasing

This package demonstrates the spin-Hall calculation for a Hofstadter Chern insulator under flagged occupation measurements. The paper [Lifting the mixed to the pure](https://arxiv.org/abs/2610.41926) describes the model and trajectory method in Appendix D.1–D.2 and the partial-translation estimator for Fig. 3(b) in Appendix D.4, Eqs. (D31)–(D33). The package also includes a swap-winding diagnostic and two clean-system checks. See the [toric-code README](../toric_code/README.md) for Figs. 2 and 4. The Chern-insulator scripts cover the spin-Hall observable and related diagnostics. The conditional mutual information in Fig. 3(a) and the endpoint observables in Fig. 5 require separate code that is outside this package.

The five simulation scripts and `requirements.txt` come unchanged from [yijian-physics/CP-fermion, revision f6d4577](https://github.com/yijian-physics/CP-fermion/tree/f6d457765672bf335f9e7324023b4cc612d0d375). That revision specifies no software license. This review package adds a parameter-table runner, a plotting script, example inputs, simulated reference data, the test environment and this guide.

## 1. System requirements and installation

The upstream README reports tests with Python 3.11. The tests reported here used CPython 3.12.16, NumPy 2.1.2 and Matplotlib 3.10.3 on Debian GNU/Linux 13.7 (x86-64). The demo uses a standard CPU and needs no GPU or other special hardware. The file `tested-environment.txt` records the direct and indirect package versions from this test.

Unzip the archive, open a terminal in `chern_insulator/`, and run the following commands in a POSIX shell with Python 3.12 installed. The first installation downloads the dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
```

Allow about a minute on a desktop with a fast connection and compatible binary wheels. Creating the environment took 2.4 seconds and installing the dependencies took 19.2 seconds on the test host (AMD EPYC 9V74). Download speed and package caches affect these times.

## 2. Run the small demo

```sh
python run_spin_hall.py inputs/demo.csv results/demo
python plot_spin_hall.py results/demo/summary.csv results/demo/spin_hall.png
```

The single row in `inputs/demo.csv` specifies a 10 × 15 cylinder, measurement probability 0.1, 16 simulated trajectories and seed 1. The simulation generates its own records. The runner creates a new output directory and refuses to overwrite an existing run. Choose a new name for each repeat.

Expect a few seconds or less on a desktop using one BLAS thread. The first command took 0.31 seconds on the test host (median of three runs including startup). The second command draws the estimate with a one-standard-error bar and saves `spin_hall.png`. Matplotlib may spend several seconds building its font cache on the first use. Compare the simulation outputs below with `reference/spin_hall.npz` and `reference/summary.csv`.

- `results/demo/point_01.npz` contains the 16 complex samples, weights, mean, phase and uncertainty.
- `results/demo/summary.csv` reports one row. For the reference run the mean was approximately −0.003239 + 0.065852i, the phase was 1.619943 radians and the spin-Hall estimate was −0.773466 with estimated standard error 0.015254. The sign follows Eq. (D33).

The demo checks code execution on a small lattice. Finite size and sampling noise affect the estimate. The supplied data are new demonstration runs. For a quick independent check, recompute the response directly from the included complex samples.

```sh
python - <<'PY'
import numpy as np
x = np.loadtxt("reference/spin_hall_samples.csv", delimiter=",", skiprows=1)
z = (x[:, 0] + 1j * x[:, 1]).mean()
print("C =", -3 * np.angle(z) / (2 * np.pi))
PY
```

The result should be about −0.773466. To analyze a separate run, use the same two-column format with a header and one row per complex estimator sample. Average complex values before taking the phase. The reference archive `reference/spin_hall.npz` stores the original arrays. Numerical libraries and random seeds can affect the last digits or the sampled trajectories.

## 3. Run other inputs

Copy `inputs/demo.csv` to a new CSV, keeping the first line. Add one parameter set per row, then pass the new filename and an unused output directory to `run_spin_hall.py`. Input data consist of model parameters. The simulation has no option to import external experimental records.

| Column | Meaning and allowed values |
| --- | --- |
| lx | Cylinder length, a positive multiple of 10 |
| ly | Circumference, a positive multiple of 15 |
| p | Probability of measuring a site, from 0 inclusive to 1 exclusive for this runner |
| nsample | Number of trajectories, at least 2 |
| seed | Nonnegative integer seed |

The runner uses flux 2π/5, one filled band, a cut at half the cylinder length, translation order 3 and charge angles π/3 and π. To change other settings, use the upstream script directly. For example, `python sample_spin_hall_flagged.py --help` lists the available options.

### How the spin-Hall estimator works

1. Diagonalize the one-particle Hamiltonian and retain the occupied orbitals. Sample a measurement record on the right half, then on the left half.
2. Starting from the same right-half state, replay the translated left-half record. Compute the square root of the ratio between its conditional probability and that of the original left-half record.
3. Multiply this weight by the partial-translation and charge-rotation overlaps for the two copies. Average the resulting complex samples to obtain the mean T.
4. Evaluate C = −3 arg(T)/(2π). The reported standard error rescales the upstream phase uncertainty by 3/(2π). Check the magnitude and uncertainty of T when its mean is small.

## 4. Optional reproduction of the Fig. 3(b) parameter scan

The input table `inputs/fig3b.csv` follows the preprint’s Appendix D.4. It fixes the length at 20 and uses circumferences 15, 30 and 45 with probabilities from 0.1 to 0.9 at intervals of 0.1. Each point uses 2,500 trajectories, increasing to 10,000 for circumferences 30 and 45 at probabilities 0.7, 0.8 and 0.9. The seeds are new, deterministic choices. Independent Monte Carlo estimates will fluctuate.

Check the plan first. This command validates 27 parameter sets and 112,500 trajectories without running them.

```sh
python run_spin_hall.py inputs/fig3b.csv results/fig3b --plan
```

The following command launches the full scan. It requires substantially more time than the demo. The input plan, small examples and a two-trajectory check at 20 × 45 were tested. The complete scan was not run. For a pilot, copy a few rows into a new table and reduce the `nsample` values. The baseline sweep in Section 5 uses much smaller samples.

```sh
python run_spin_hall.py inputs/fig3b.csv results/fig3b
```

To plot the estimates with one-standard-error bars after the scan finishes, run the following command.

```sh
python plot_spin_hall.py results/fig3b/summary.csv results/fig3b/spin_hall.pdf
```

## 5. Other examples and reference files

The following commands were tested with the same environment. The wall times are medians of three runs on the test host. The first plot can take longer as Matplotlib builds its font cache.

```sh
python sample_flagged_dephasing.py --p 0.1 --nsample 100 --nphi 17 --seed 1 --save data/winding.npz --plot data/winding.png
python sample_spin_hall_flagged.py --lx 10 --ly 15 --measurement-rate 0.1 --nsample 16 --seed 1 --save data/spin_hall.npz
python scan_spin_hall_flagged_rates.py --lx 10 --ly 15 --nsample 4 --seed 1 --save data/spin_hall_sweep.npz
python verify_single_copy.py --q 4 --method both --save none
python verify_higher_hall_orbitals.py --lx 10 --cases 3:15 --save none --plot none
```

| Command | Expected result | Time |
| --- | --- | ---: |
| Swap winding | Winding ratio +1, 17 phase points and a phase-derivative plot | 2.31 s |
| Single spin-Hall point | Same parameters and estimate as the demo | 0.15 s |
| Short spin-Hall sweep | Nine rates, four samples per rate | 0.32 s |
| Clean single-copy check | Winding +1 and agreement of the two ratio estimates to about 10⁻¹³ in this run | 0.27 s |
| Clean partial translation | Phase near 0.531568 radians | 0.12 s |

Compare files under `data/` with their counterparts under `reference/`. The sweep saves both sign conventions. Use `c_from_note_convention` for the preprint. The small sweep has too few trajectories for quantitative conclusions.


## Method references

The original repository credits [Dehghani et al.](https://arxiv.org/abs/2005.13677) for the single-copy winding diagnostic and [Kobayashi et al.](https://arxiv.org/abs/2404.10814) for the clean partial-translation diagnostic.
