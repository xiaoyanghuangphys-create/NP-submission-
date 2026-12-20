"""Estimate connected X correlations by distance with Pfaffian contractions.

Inputs are written explicitly below. CLI flags can override them.

Geometry:
    The target qubits are horizontal bonds in the last row. The first bond is
    at ``(L - 1, 0)`` and the second bond for distance ``d`` is at
    ``(L - 1, d)`` for ``d = 1, ..., L // 2``.

Logical-Z-basis estimator:
    X_e      = sqrt(Z(E + e) / Z(E))
    X_f      = sqrt(Z(E + f) / Z(E))
    XeXf     = sqrt(Z(E + e) * Z(E + f) / Z(E)^2)
    X_e X_f  = sqrt(Z(E + e + f) / Z(E))

Line-defect estimator:
    gamma = all vertical bonds in the final row. This is the horizontal dual
    loop in that row, so X_gamma is the toric-code X-logical operator.
    X_gamma = sqrt(Z(E + gamma) / Z(E))
    log X_gamma = 0.5 * (log Z(E + gamma) - log Z(E))
    halfgamma = connected L/2 vertical bonds along the same dual line starting
    at the unit site
    X_halfgamma = sqrt(Z(E + halfgamma) / Z(E))
    log X_halfgamma = 0.5 * (log Z(E + halfgamma) - log Z(E))

Partition functions:
    Every ``log Z`` below is computed from the free-fermion/Pfaffian RBIM torus
    contraction in ``rbim_pfaffian.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from estimate_toric_code_success_exact import errors_to_rbim_instance, sample_error_chain  # noqa: E402
from tn2d_partition import RbimInstance, nishimori_beta  # noqa: E402
from tn2d_partition.rbim_pfaffian import (  # noqa: E402
    pfaffian_rbim_torus,
    pfaffian_rbim_torus_row_schur,
)


# Explicit inputs for the default run.
L = 8
P = 0.06
NSAMPLES = 2
CHI = 12  # Accepted for compatibility with older BMPS command lines.
SEED = 0
OUTPUT_DIR = Path("correlation_outputs")
PROGRESS_EVERY = 10


def flip_last_row_bonds(
    instance: RbimInstance,
    horizontal_cols: tuple[int, ...] = (),
    vertical_cols: tuple[int, ...] = (),
) -> RbimInstance:
    """Return a copy with selected bonds flipped in the final row."""

    rows, lattice_cols = instance.lattice_shape
    horizontal = instance.horizontal_couplings.copy()
    vertical = instance.vertical_couplings.copy()
    for col in horizontal_cols:
        horizontal[rows - 1, col % lattice_cols] *= -1
    for col in vertical_cols:
        vertical[rows - 1, col % lattice_cols] *= -1

    return RbimInstance(
        horizontal_couplings=horizontal,
        vertical_couplings=vertical,
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        seed=instance.seed,
    )


def pfaffian_log_z_from_flips(
    instance: RbimInstance,
    beta: float,
    horizontal_cols: tuple[int, ...] = (),
    vertical_cols: tuple[int, ...] = (),
    use_direct: bool = False,
) -> float:
    """Return exact ``log Z`` after selected final-row bond flips."""

    branch_instance = (
        flip_last_row_bonds(
            instance=instance,
            horizontal_cols=horizontal_cols,
            vertical_cols=vertical_cols,
        )
        if horizontal_cols or vertical_cols
        else instance
    )
    contractor = pfaffian_rbim_torus if use_direct else pfaffian_rbim_torus_row_schur
    return contractor(instance=branch_instance, beta=beta).log_value


def estimate_samples(
    lattice_size: int,
    flip_probability: float,
    nsamples: int,
    chi: int,
    seed: int,
    progress_every: int,
    profile: bool = False,
    use_reference: bool = False,
    verbose: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, float],
]:
    """Return distances plus local and line-defect X observable samples."""

    if lattice_size <= 1 or lattice_size % 2:
        raise ValueError("lattice_size must be an even integer greater than 1.")
    if nsamples <= 1:
        raise ValueError("nsamples must be greater than 1.")

    distances = np.arange(1, lattice_size // 2 + 1, dtype=np.int64)
    no_flips: tuple[int, ...] = ()
    gamma_dual_cols = tuple(range(lattice_size))
    halfgamma_dual_cols = tuple(range(lattice_size // 2))
    e_cols = (0,)
    f_cols_by_distance = tuple((int(distance),) for distance in distances)
    ef_cols_by_distance = tuple((0, int(distance)) for distance in distances)
    x_e_samples = np.empty(nsamples, dtype=np.float64)
    x_f_samples = np.empty((nsamples, distances.size), dtype=np.float64)
    xx_samples = np.empty((nsamples, distances.size), dtype=np.float64)
    x_gamma_samples = np.empty(nsamples, dtype=np.float64)
    log_x_gamma_samples = np.empty(nsamples, dtype=np.float64)
    x_halfgamma_samples = np.empty(nsamples, dtype=np.float64)
    log_x_halfgamma_samples = np.empty(nsamples, dtype=np.float64)

    rng = np.random.default_rng(seed)
    beta = nishimori_beta(flip_probability)
    start = perf_counter()
    profile_timings = {
        "sampling_errors": 0.0,
        "pfaffian_partition_functions": 0.0,
        "summarization_output": 0.0,
    }

    if verbose:
        print(f"L = {lattice_size}")
        print(f"p = {flip_probability:.8f}")
        print(f"beta = {beta:.15f}")
        print(f"nsamples = {nsamples}")
        print(f"pfaffian_method = {'direct' if use_reference else 'row_schur'}")
        print(f"chi = {chi} (ignored)")
        print(f"target_row = {lattice_size - 1}")
        print(f"distances = {distances.tolist()}")

    for sample_index in range(nsamples):
        step_start = perf_counter() if profile else 0.0
        horizontal_errors, vertical_errors = sample_error_chain(
            lattice_size=lattice_size,
            flip_probability=flip_probability,
            rng=rng,
        )
        instance = errors_to_rbim_instance(
            horizontal_errors=horizontal_errors,
            vertical_errors=vertical_errors,
            flip_probability=flip_probability,
            seed=sample_index,
        )
        if profile:
            profile_timings["sampling_errors"] += perf_counter() - step_start

        step_start = perf_counter() if profile else 0.0
        log_z_f = np.empty(distances.size, dtype=np.float64)
        log_z_ef = np.empty(distances.size, dtype=np.float64)

        log_z0 = pfaffian_log_z_from_flips(
            instance=instance,
            beta=beta,
            horizontal_cols=no_flips,
            vertical_cols=no_flips,
            use_direct=use_reference,
        )
        log_z_gamma = pfaffian_log_z_from_flips(
            instance=instance,
            beta=beta,
            vertical_cols=gamma_dual_cols,
            use_direct=use_reference,
        )
        log_x_gamma = 0.5 * (log_z_gamma - log_z0)
        x_gamma = math.exp(log_x_gamma)
        log_x_gamma_samples[sample_index] = log_x_gamma
        x_gamma_samples[sample_index] = x_gamma
        log_z_halfgamma = pfaffian_log_z_from_flips(
            instance=instance,
            beta=beta,
            vertical_cols=halfgamma_dual_cols,
            use_direct=use_reference,
        )
        log_x_halfgamma = 0.5 * (log_z_halfgamma - log_z0)
        x_halfgamma = math.exp(log_x_halfgamma)
        log_x_halfgamma_samples[sample_index] = log_x_halfgamma
        x_halfgamma_samples[sample_index] = x_halfgamma

        log_z_e = pfaffian_log_z_from_flips(
            instance=instance,
            beta=beta,
            horizontal_cols=e_cols,
            use_direct=use_reference,
        )
        x_e_samples[sample_index] = math.exp(0.5 * (log_z_e - log_z0))

        for distance_index, f_cols in enumerate(f_cols_by_distance):
            log_z_f[distance_index] = pfaffian_log_z_from_flips(
                instance=instance,
                beta=beta,
                horizontal_cols=f_cols,
                use_direct=use_reference,
            )
            log_z_ef[distance_index] = pfaffian_log_z_from_flips(
                instance=instance,
                beta=beta,
                horizontal_cols=ef_cols_by_distance[distance_index],
                use_direct=use_reference,
            )

        if profile:
            profile_timings["pfaffian_partition_functions"] += perf_counter() - step_start

        for distance_index in range(distances.size):
            x_f_samples[sample_index, distance_index] = math.exp(
                0.5 * (log_z_f[distance_index] - log_z0),
            )
            xx_samples[sample_index, distance_index] = math.exp(
                0.5 * (log_z_ef[distance_index] - log_z0),
            )

        should_print = progress_every > 0 and (
            sample_index == 0
            or sample_index + 1 == nsamples
            or (sample_index + 1) % progress_every == 0
        )
        if verbose and should_print:
            elapsed = perf_counter() - start
            print(
                f"sample {sample_index + 1:4d}/{nsamples}: "
                f"mean_x_e = {float(np.mean(x_e_samples[: sample_index + 1])):.8f}, "
                f"mean_log_x_gamma = "
                f"{float(np.mean(log_x_gamma_samples[: sample_index + 1])):.8f}, "
                f"mean_log_x_halfgamma = "
                f"{float(np.mean(log_x_halfgamma_samples[: sample_index + 1])):.8f}, "
                f"elapsed_seconds = {elapsed:.2f}",
                flush=True,
            )

    return (
        distances,
        x_e_samples,
        x_f_samples,
        xx_samples,
        x_gamma_samples,
        log_x_gamma_samples,
        x_halfgamma_samples,
        log_x_halfgamma_samples,
        profile_timings,
    )


def summarize(
    distances: np.ndarray,
    x_e_samples: np.ndarray,
    x_f_samples: np.ndarray,
    xx_samples: np.ndarray,
    x_gamma_samples: np.ndarray,
    log_x_gamma_samples: np.ndarray,
    x_halfgamma_samples: np.ndarray,
    log_x_halfgamma_samples: np.ndarray,
) -> list[dict[str, float | int]]:
    """Compute one-point, two-point, and connected estimates by distance."""

    mean_x_e = float(np.mean(x_e_samples))
    stderr_x_e = float(np.std(x_e_samples, ddof=1) / math.sqrt(x_e_samples.size))
    mean_x_gamma = float(np.mean(x_gamma_samples))
    stderr_x_gamma = float(np.std(x_gamma_samples, ddof=1) / math.sqrt(x_gamma_samples.size))
    mean_log_x_gamma = float(np.mean(log_x_gamma_samples))
    stderr_log_x_gamma = float(
        np.std(log_x_gamma_samples, ddof=1) / math.sqrt(log_x_gamma_samples.size),
    )
    mean_x_halfgamma = float(np.mean(x_halfgamma_samples))
    stderr_x_halfgamma = float(
        np.std(x_halfgamma_samples, ddof=1) / math.sqrt(x_halfgamma_samples.size),
    )
    mean_log_x_halfgamma = float(np.mean(log_x_halfgamma_samples))
    stderr_log_x_halfgamma = float(
        np.std(log_x_halfgamma_samples, ddof=1) / math.sqrt(log_x_halfgamma_samples.size),
    )
    rows: list[dict[str, float | int]] = []

    for distance_index, distance in enumerate(distances):
        x_f = x_f_samples[:, distance_index]
        xx = xx_samples[:, distance_index]
        xexf = x_e_samples * x_f
        mean_x_f = float(np.mean(x_f))
        mean_xexf = float(np.mean(xexf))
        mean_xx = float(np.mean(xx))
        connected = mean_xx - mean_x_e * mean_x_f
        connectxexf = mean_xexf - mean_x_e * mean_x_f
        diffxexf = mean_xexf - mean_xx
        influence = (
            (xx - mean_xx)
            - mean_x_f * (x_e_samples - mean_x_e)
            - mean_x_e * (x_f - mean_x_f)
        )
        connectxexf_influence = (
            (xexf - mean_xexf)
            - mean_x_f * (x_e_samples - mean_x_e)
            - mean_x_e * (x_f - mean_x_f)
        )
        diffxexf_influence = (xexf - mean_xexf) - (xx - mean_xx)
        rows.append(
            {
                "distance": int(distance),
                "mean_x_e": mean_x_e,
                "stderr_x_e": stderr_x_e,
                "mean_x_gamma": mean_x_gamma,
                "stderr_x_gamma": stderr_x_gamma,
                "mean_log_x_gamma": mean_log_x_gamma,
                "stderr_log_x_gamma": stderr_log_x_gamma,
                "mean_x_halfgamma": mean_x_halfgamma,
                "stderr_x_halfgamma": stderr_x_halfgamma,
                "mean_log_x_halfgamma": mean_log_x_halfgamma,
                "stderr_log_x_halfgamma": stderr_log_x_halfgamma,
                "mean_x_f": mean_x_f,
                "stderr_x_f": float(np.std(x_f, ddof=1) / math.sqrt(x_f.size)),
                "mean_xexf": mean_xexf,
                "stderr_xexf": float(np.std(xexf, ddof=1) / math.sqrt(xexf.size)),
                "mean_xx": mean_xx,
                "stderr_xx": float(np.std(xx, ddof=1) / math.sqrt(xx.size)),
                "connected": connected,
                "stderr_connected": float(np.std(influence, ddof=1) / math.sqrt(xx.size)),
                "connectxexf": connectxexf,
                "stderr_connectxexf": float(
                    np.std(connectxexf_influence, ddof=1) / math.sqrt(xexf.size),
                ),
                "diffxexf": diffxexf,
                "stderr_diffxexf": float(
                    np.std(diffxexf_influence, ddof=1) / math.sqrt(xexf.size),
                ),
            },
        )

    return rows


def save_outputs(
    output_dir: Path,
    lattice_size: int,
    flip_probability: float,
    nsamples: int,
    chi: int,
    distances: np.ndarray,
    x_e_samples: np.ndarray,
    x_f_samples: np.ndarray,
    xx_samples: np.ndarray,
    x_gamma_samples: np.ndarray,
    log_x_gamma_samples: np.ndarray,
    x_halfgamma_samples: np.ndarray,
    log_x_halfgamma_samples: np.ndarray,
    summary_rows: list[dict[str, float | int]],
) -> tuple[Path, Path]:
    """Save raw samples as NPZ and summary as CSV."""

    output_dir.mkdir(parents=True, exist_ok=True)
    p_tag = f"{flip_probability:.3f}".replace(".", "p")
    stem = f"connected_x_pfaffian_L{lattice_size}_p{p_tag}_chi{chi}_n{nsamples}"
    sample_path = output_dir / f"{stem}_samples.npz"
    summary_path = output_dir / f"{stem}_summary.csv"
    xexf_samples = x_e_samples[:, np.newaxis] * x_f_samples

    np.savez_compressed(
        sample_path,
        distances=distances,
        x_e_samples=x_e_samples,
        x_f_samples=x_f_samples,
        xexf_samples=xexf_samples,
        xx_samples=xx_samples,
        x_gamma_samples=x_gamma_samples,
        log_x_gamma_samples=log_x_gamma_samples,
        x_halfgamma_samples=x_halfgamma_samples,
        log_x_halfgamma_samples=log_x_halfgamma_samples,
    )

    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return sample_path, summary_path


def check_reference_arrays(
    lattice_size: int,
    flip_probability: float,
    nsamples: int,
    chi: int,
    seed: int,
    optimized_arrays: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
) -> None:
    reference = estimate_samples(
        lattice_size=lattice_size,
        flip_probability=flip_probability,
        nsamples=nsamples,
        chi=chi,
        seed=seed,
        progress_every=0,
        use_reference=True,
        verbose=False,
    )[:8]
    names = (
        "distances",
        "x_e_samples",
        "x_f_samples",
        "xx_samples",
        "x_gamma_samples",
        "log_x_gamma_samples",
        "x_halfgamma_samples",
        "log_x_halfgamma_samples",
    )
    for name, optimized, expected in zip(names, optimized_arrays, reference):
        if not np.allclose(optimized, expected, rtol=1e-10, atol=1e-12):
            max_abs_diff = float(np.max(np.abs(optimized - expected)))
            raise AssertionError(
                f"{name} differs from reference; max_abs_diff = {max_abs_diff:.6e}",
            )

    print("reference_check = passed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate connected X correlations by distance with Pfaffian RBIM contractions.",
    )
    parser.add_argument("--L", type=int, default=L)
    parser.add_argument("--p", type=float, default=P)
    parser.add_argument("--nsamples", type=int, default=NSAMPLES)
    parser.add_argument(
        "--chi",
        type=int,
        default=CHI,
        help="Ignored; kept for older BMPS command lines.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--progress-every", type=int, default=PROGRESS_EVERY)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="Also compare row-Schur Pfaffian results against direct Pfaffian contractions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start = perf_counter()
    (
        distances,
        x_e_samples,
        x_f_samples,
        xx_samples,
        x_gamma_samples,
        log_x_gamma_samples,
        x_halfgamma_samples,
        log_x_halfgamma_samples,
        profile_timings,
    ) = estimate_samples(
        lattice_size=args.L,
        flip_probability=args.p,
        nsamples=args.nsamples,
        chi=args.chi,
        seed=args.seed,
        progress_every=args.progress_every,
        profile=args.profile,
    )

    if args.check_reference:
        check_reference_arrays(
            lattice_size=args.L,
            flip_probability=args.p,
            nsamples=args.nsamples,
            chi=args.chi,
            seed=args.seed,
            optimized_arrays=(
                distances,
                x_e_samples,
                x_f_samples,
                xx_samples,
                x_gamma_samples,
                log_x_gamma_samples,
                x_halfgamma_samples,
                log_x_halfgamma_samples,
            ),
        )

    step_start = perf_counter() if args.profile else 0.0
    summary_rows = summarize(
        distances=distances,
        x_e_samples=x_e_samples,
        x_f_samples=x_f_samples,
        xx_samples=xx_samples,
        x_gamma_samples=x_gamma_samples,
        log_x_gamma_samples=log_x_gamma_samples,
        x_halfgamma_samples=x_halfgamma_samples,
        log_x_halfgamma_samples=log_x_halfgamma_samples,
    )
    sample_path, summary_path = save_outputs(
        output_dir=args.output_dir,
        lattice_size=args.L,
        flip_probability=args.p,
        nsamples=args.nsamples,
        chi=args.chi,
        distances=distances,
        x_e_samples=x_e_samples,
        x_f_samples=x_f_samples,
        xx_samples=xx_samples,
        x_gamma_samples=x_gamma_samples,
        log_x_gamma_samples=log_x_gamma_samples,
        x_halfgamma_samples=x_halfgamma_samples,
        log_x_halfgamma_samples=log_x_halfgamma_samples,
        summary_rows=summary_rows,
    )
    if args.profile:
        profile_timings["summarization_output"] = perf_counter() - step_start

    print("summary:")
    first_row = summary_rows[0]
    print("X_gamma line observable:")
    print(
        f"    <X_gamma> = {first_row['mean_x_gamma']:.8f} "
        f"+/- {first_row['stderr_x_gamma']:.8f}"
    )
    print(
        f"    <log X_gamma> = {first_row['mean_log_x_gamma']:.8f} "
        f"+/- {first_row['stderr_log_x_gamma']:.8f}"
    )
    print("X_halfgamma line observable:")
    print(
        f"    <X_halfgamma> = {first_row['mean_x_halfgamma']:.8f} "
        f"+/- {first_row['stderr_x_halfgamma']:.8f}"
    )
    print(
        f"    <log X_halfgamma> = {first_row['mean_log_x_halfgamma']:.8f} "
        f"+/- {first_row['stderr_log_x_halfgamma']:.8f}"
    )
    for row in summary_rows:
        print(
            f"d = {row['distance']}: "
            f"<Xe> = {row['mean_x_e']:.8f}, "
            f"<Xf> = {row['mean_x_f']:.8f}, "
            f"<XeXf> = {row['mean_xexf']:.8f}, "
            f"<XX> = {row['mean_xx']:.8f}, "
            f"connected = {row['connected']:.8f} +/- {row['stderr_connected']:.8f}, "
            f"connectxexf = {row['connectxexf']:.8f} "
            f"+/- {row['stderr_connectxexf']:.8f}, "
            f"diffxexf = {row['diffxexf']:.8f} "
            f"+/- {row['stderr_diffxexf']:.8f}"
        )

    elapsed = perf_counter() - start
    print(f"time_seconds = {elapsed:.6f}")
    if args.profile:
        print("profile_seconds:")
        print(f"    sampling_errors = {profile_timings['sampling_errors']:.6f}")
        print(
            "    pfaffian_partition_functions = "
            f"{profile_timings['pfaffian_partition_functions']:.6f}"
        )
        print(f"    summarization_output = {profile_timings['summarization_output']:.6f}")
    print(f"saved_samples = {sample_path}")
    print(f"saved_summary = {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
