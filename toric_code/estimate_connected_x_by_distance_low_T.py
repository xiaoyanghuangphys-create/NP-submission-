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
    contraction using the low-temperature expansion in ``rbim_pfaffian_lowT.py``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Literal

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from estimate_toric_code_success_exact import errors_to_rbim_instance, sample_error_chain  # noqa: E402
from tn2d_partition import RbimInstance, nishimori_beta  # noqa: E402
from tn2d_partition.rbim_pfaffian_lowT import (  # noqa: E402
    pfaffian_rbim_torus_low_temperature,
    pfaffian_rbim_torus_low_temperature_row_schur,
)


# Explicit inputs for the default run.
L = 8
P = 0.06
NSAMPLES = 2
CHI = 12  # Accepted for compatibility with older BMPS command lines.
SEED = 0
OUTPUT_DIR = Path("correlation_outputs")
PROGRESS_EVERY = 10
ROW_SCHUR_FAILURE_MODE = "resample"
CHECKPOINT_EVERY = 0
COMPUTE_LINE_DEFECTS = True
ADAPTIVE_VALIDATION = True
HIGH_PRECISION_BACKEND = "longdouble"
VALIDATION_TOLERANCE = 1.0e-7

ROW_SCHUR_FAILURE_ERRORS = (
    "The Pfaffian sector sum is not positive.",
    "The low-temperature trivial-sector Pfaffian sum is not positive.",
    "Encountered a singular row block during row-Schur Pfaffian contraction.",
    "Encountered a singular final boundary block during row-Schur Pfaffian contraction.",
)
RowSchurFailureMode = Literal["raise", "direct", "resample"]
HighPrecisionBackend = Literal["none", "longdouble"]


class RowSchurPfaffianFailure(RuntimeError):
    """Known row-Schur numerical failure that can be resampled."""


@dataclass(slots=True)
class SampleLogRatios:
    """Log observable ratios for one accepted disorder sample."""

    log_x_gamma: float
    log_x_halfgamma: float
    log_x_e: float
    log_x_f: np.ndarray
    log_xx: np.ndarray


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
    row_schur_failure_mode: RowSchurFailureMode = ROW_SCHUR_FAILURE_MODE,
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
    if use_direct:
        return pfaffian_rbim_torus_low_temperature(instance=branch_instance, beta=beta).log_value

    try:
        return pfaffian_rbim_torus_low_temperature_row_schur(
            instance=branch_instance,
            beta=beta,
        ).log_value
    except ValueError as exc:
        if str(exc) not in ROW_SCHUR_FAILURE_ERRORS:
            raise
        if row_schur_failure_mode == "direct":
            return pfaffian_rbim_torus_low_temperature(
                instance=branch_instance,
                beta=beta,
            ).log_value
        if row_schur_failure_mode == "resample":
            raise RowSchurPfaffianFailure(str(exc)) from exc
        raise


def is_known_pfaffian_failure(exc: BaseException) -> bool:
    """Return whether an exception is a numerical Pfaffian failure we can retry."""

    if isinstance(exc, RowSchurPfaffianFailure):
        return True
    if isinstance(exc, np.linalg.LinAlgError):
        return True
    if isinstance(exc, ValueError):
        return str(exc) in ROW_SCHUR_FAILURE_ERRORS
    return False


def _row_leg_index(col: int, leg: int) -> int:
    return 4 * col + leg


def _add_skew_entry_longdouble(matrix: np.ndarray, row: int, col: int, value: np.longdouble) -> None:
    matrix[row, col] += value
    matrix[col, row] -= value


def _restore_skew_symmetry_longdouble(matrix: np.ndarray) -> np.ndarray:
    return np.longdouble("0.5") * (matrix - matrix.T)


def _low_temperature_dual_weights_longdouble(
    instance: RbimInstance,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, int, np.longdouble]:
    """Return low-T dual weights in extended precision."""

    beta_ld = np.longdouble(beta)
    if beta_ld <= 0:
        raise ValueError("The low-temperature expansion expects beta > 0.")

    q = np.exp(np.longdouble("-2.0") * beta_ld)
    horizontal_is_defect = instance.horizontal_couplings < 0
    vertical_is_defect = instance.vertical_couplings < 0
    defect_count = int(np.count_nonzero(horizontal_is_defect) + np.count_nonzero(vertical_is_defect))

    primal_horizontal_weights = np.where(horizontal_is_defect, 1 / q, q).astype(np.longdouble)
    primal_vertical_weights = np.where(vertical_is_defect, 1 / q, q).astype(np.longdouble)
    dual_horizontal_weights = np.roll(primal_vertical_weights, shift=-1, axis=1)
    dual_vertical_weights = np.roll(primal_horizontal_weights, shift=-1, axis=0)
    return dual_horizontal_weights, dual_vertical_weights, defect_count, q


def _row_block_from_weights_longdouble(
    horizontal_weights: np.ndarray,
    row: int,
    twist_x: int,
) -> np.ndarray:
    _, cols = horizontal_weights.shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.longdouble)
    for col in range(cols):
        site_legs = tuple(_row_leg_index(col=col, leg=leg) for leg in range(4))
        for first in range(4):
            for second in range(first + 1, 4):
                _add_skew_entry_longdouble(matrix, site_legs[first], site_legs[second], np.longdouble(1))

        horizontal_sign = np.longdouble(-1) if twist_x and col == cols - 1 else np.longdouble(1)
        _add_skew_entry_longdouble(
            matrix,
            _row_leg_index(col=col, leg=1),
            _row_leg_index(col=(col + 1) % cols, leg=3),
            horizontal_sign * np.longdouble(horizontal_weights[row, col]),
        )
    return matrix


def _vertical_coupling_block_from_weights_longdouble(
    vertical_weights: np.ndarray,
    row: int,
    twist_y: int,
) -> np.ndarray:
    rows, cols = vertical_weights.shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.longdouble)
    vertical_sign = np.longdouble(1) if twist_y and row == rows - 1 else np.longdouble(-1)
    for col in range(cols):
        matrix[_row_leg_index(col=col, leg=2), _row_leg_index(col=col, leg=0)] = (
            vertical_sign * np.longdouble(vertical_weights[row, col])
        )
    return matrix


def _solve_longdouble(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a small dense linear system in extended precision."""

    a = np.array(matrix, dtype=np.longdouble, copy=True)
    b = np.array(rhs, dtype=np.longdouble, copy=True)
    vector_rhs = b.ndim == 1
    if vector_rhs:
        b = b[:, np.newaxis]

    size = a.shape[0]
    if a.shape != (size, size) or b.shape[0] != size:
        raise ValueError("Incompatible shapes for extended-precision linear solve.")

    scale = np.max(np.abs(a)) if a.size else np.longdouble(0)
    tolerance = np.finfo(np.longdouble).eps * max(size, 1) * max(scale, np.longdouble(1)) * 100
    for col in range(size):
        pivot_row = col + int(np.argmax(np.abs(a[col:, col])))
        pivot = a[pivot_row, col]
        if abs(pivot) <= tolerance:
            raise np.linalg.LinAlgError("Singular matrix")
        if pivot_row != col:
            a[[col, pivot_row], :] = a[[pivot_row, col], :]
            b[[col, pivot_row], :] = b[[pivot_row, col], :]

        below = slice(col + 1, size)
        if col + 1 < size:
            factors = a[below, col] / a[col, col]
            a[below, col] = factors
            a[below, col + 1 :] -= factors[:, np.newaxis] * a[col, col + 1 :]
            b[below, :] -= factors[:, np.newaxis] * b[col, :]

    x = np.zeros_like(b, dtype=np.longdouble)
    for row in range(size - 1, -1, -1):
        residual = b[row, :] - a[row, row + 1 :] @ x[row + 1 :, :]
        x[row, :] = residual / a[row, row]

    return x[:, 0] if vector_rhs else x


def _pfaffian_signed_log_longdouble(matrix: np.ndarray) -> tuple[int, np.longdouble]:
    """Return sign and log(abs(Pf(K))) using extended-precision elimination."""

    skew = np.array(matrix, dtype=np.longdouble, copy=True)
    size = skew.shape[0]
    if skew.shape != (size, size) or size % 2:
        raise ValueError("The Pfaffian requires an even-dimensional square matrix.")

    scale = np.max(np.abs(skew)) if skew.size else np.longdouble(0)
    tolerance = np.finfo(np.longdouble).eps * max(size, 1) * max(scale, np.longdouble(1)) * 100
    sign = 1
    log_abs = np.longdouble(0)
    for pivot_row in range(0, size - 1, 2):
        pivot_slice = np.abs(skew[pivot_row, pivot_row + 1 :])
        pivot_col = pivot_row + 1 + int(np.argmax(pivot_slice))
        if abs(skew[pivot_row, pivot_col]) <= tolerance:
            return 0, np.longdouble("-inf")
        if pivot_col != pivot_row + 1:
            skew[:, [pivot_row + 1, pivot_col]] = skew[:, [pivot_col, pivot_row + 1]]
            skew[[pivot_row + 1, pivot_col], :] = skew[[pivot_col, pivot_row + 1], :]
            sign *= -1

        pivot = skew[pivot_row, pivot_row + 1]
        sign *= 1 if pivot > 0 else -1
        log_abs += np.log(abs(pivot))
        if pivot_row + 2 < size:
            active = slice(pivot_row + 2, size)
            first = skew[pivot_row, active].copy()
            second = skew[pivot_row + 1, active].copy()
            skew[active, active] -= (np.outer(first, second) - np.outer(second, first)) / pivot

    return sign, log_abs


def _signed_logsumexp_longdouble(terms: tuple[tuple[int, np.longdouble], ...]) -> tuple[int, np.longdouble]:
    finite_terms = [(sign, log_abs) for sign, log_abs in terms if sign != 0 and np.isfinite(log_abs)]
    if not finite_terms:
        return 0, np.longdouble("-inf")

    max_log = max(log_abs for _, log_abs in finite_terms)
    scaled_sum = np.longdouble(0)
    for sign, log_abs in finite_terms:
        scaled_sum += np.longdouble(sign) * np.exp(log_abs - max_log)
    if scaled_sum == 0:
        return 0, np.longdouble("-inf")
    return (1 if scaled_sum > 0 else -1), max_log + np.log(abs(scaled_sum))


def _row_schur_sector_signed_log_longdouble(
    horizontal_weights: np.ndarray,
    vertical_weights: np.ndarray,
    twist_x: int,
    twist_y: int,
) -> tuple[int, np.longdouble]:
    rows, cols = horizontal_weights.shape
    if vertical_weights.shape != (rows, cols):
        raise ValueError("horizontal_weights and vertical_weights must have the same shape.")
    if rows < 2:
        raise ValueError("The row-Schur Pfaffian contraction expects at least two rows.")

    row_size = 4 * cols
    boundary_block = _row_block_from_weights_longdouble(
        horizontal_weights=horizontal_weights,
        row=0,
        twist_x=twist_x,
    )
    current_block = _row_block_from_weights_longdouble(
        horizontal_weights=horizontal_weights,
        row=1,
        twist_x=twist_x,
    )
    boundary_current = _vertical_coupling_block_from_weights_longdouble(
        vertical_weights=vertical_weights,
        row=0,
        twist_y=twist_y,
    )
    if rows == 2:
        boundary_current -= _vertical_coupling_block_from_weights_longdouble(
            vertical_weights=vertical_weights,
            row=rows - 1,
            twist_y=twist_y,
        ).T

    sign = 1
    log_abs = np.longdouble(0)
    for row in range(1, rows):
        current_sign, current_log_abs = _pfaffian_signed_log_longdouble(current_block)
        if current_sign == 0:
            raise ValueError("Encountered a singular row block during row-Schur Pfaffian contraction.")
        sign *= current_sign
        log_abs += current_log_abs

        current_boundary = -boundary_current.T
        if row == rows - 1:
            update = current_boundary.T @ _solve_longdouble(current_block, current_boundary)
            boundary_block = _restore_skew_symmetry_longdouble(boundary_block + update)
            break

        current_next = _vertical_coupling_block_from_weights_longdouble(
            vertical_weights=vertical_weights,
            row=row,
            twist_y=twist_y,
        )
        next_block = _row_block_from_weights_longdouble(
            horizontal_weights=horizontal_weights,
            row=row + 1,
            twist_x=twist_x,
        )
        next_boundary = (
            -_vertical_coupling_block_from_weights_longdouble(
                vertical_weights=vertical_weights,
                row=rows - 1,
                twist_y=twist_y,
            ).T
            if row == rows - 2
            else np.zeros((row_size, row_size), dtype=np.longdouble)
        )

        coupling_to_rest = np.concatenate((current_boundary, current_next), axis=1)
        update = coupling_to_rest.T @ _solve_longdouble(current_block, coupling_to_rest)
        boundary_block = _restore_skew_symmetry_longdouble(boundary_block + update[:row_size, :row_size])
        boundary_current = np.asarray(next_boundary + update[:row_size, row_size:], dtype=np.longdouble)
        current_block = _restore_skew_symmetry_longdouble(next_block + update[row_size:, row_size:])

    final_sign, final_log_abs = _pfaffian_signed_log_longdouble(boundary_block)
    if final_sign == 0:
        return 0, np.longdouble("-inf")
    sign *= final_sign
    log_abs += final_log_abs
    return sign, log_abs


def pfaffian_log_z_from_flips_longdouble(
    instance: RbimInstance,
    beta: float,
    horizontal_cols: tuple[int, ...] = (),
    vertical_cols: tuple[int, ...] = (),
) -> float:
    """Return low-T ``log Z`` using an extended-precision row-Schur path."""

    branch_instance = (
        flip_last_row_bonds(
            instance=instance,
            horizontal_cols=horizontal_cols,
            vertical_cols=vertical_cols,
        )
        if horizontal_cols or vertical_cols
        else instance
    )
    horizontal_weights, vertical_weights, defect_count, q = _low_temperature_dual_weights_longdouble(
        instance=branch_instance,
        beta=beta,
    )
    signed_sectors = tuple(
        _row_schur_sector_signed_log_longdouble(
            horizontal_weights=horizontal_weights,
            vertical_weights=vertical_weights,
            twist_x=twist_x,
            twist_y=twist_y,
        )
        for twist_x, twist_y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    combination_sign, combination_log_abs = _signed_logsumexp_longdouble(signed_sectors)
    if combination_sign <= 0:
        raise ValueError("The low-temperature trivial-sector Pfaffian sum is not positive.")
    combination_log_abs -= np.log(np.longdouble(4))

    edge_count = int(branch_instance.horizontal_couplings.size + branch_instance.vertical_couplings.size)
    prefactor_log = (
        np.log(np.longdouble(2))
        + np.longdouble(beta) * np.longdouble(edge_count)
        + np.longdouble(defect_count) * np.log(q)
    )
    log_value = prefactor_log + combination_log_abs
    if not np.isfinite(log_value):
        raise FloatingPointError("Extended-precision low-T logZ is not finite.")
    return float(log_value)


def high_precision_log_z_from_flips(
    instance: RbimInstance,
    beta: float,
    horizontal_cols: tuple[int, ...] = (),
    vertical_cols: tuple[int, ...] = (),
    backend: HighPrecisionBackend = HIGH_PRECISION_BACKEND,
) -> float:
    """Return logZ from the selected higher-precision backend."""

    if backend == "longdouble":
        return pfaffian_log_z_from_flips_longdouble(
            instance=instance,
            beta=beta,
            horizontal_cols=horizontal_cols,
            vertical_cols=vertical_cols,
        )
    raise ValueError(f"No high-precision backend is enabled: {backend}")


def compute_sample_log_ratios(
    instance: RbimInstance,
    beta: float,
    distances: np.ndarray,
    compute_line_defects: bool,
    use_direct: bool,
    row_schur_failure_mode: RowSchurFailureMode,
    high_precision_backend: HighPrecisionBackend = "none",
) -> SampleLogRatios:
    """Compute all log observable ratios for one disorder sample."""

    use_high_precision = high_precision_backend != "none"
    log_z = high_precision_log_z_from_flips if use_high_precision else pfaffian_log_z_from_flips
    log_z_kwargs = {"backend": high_precision_backend} if use_high_precision else {
        "use_direct": use_direct,
        "row_schur_failure_mode": row_schur_failure_mode,
    }

    no_flips: tuple[int, ...] = ()
    gamma_dual_cols = tuple(range(instance.lattice_shape[0]))
    halfgamma_dual_cols = tuple(range(instance.lattice_shape[0] // 2))
    e_cols = (0,)
    f_cols_by_distance = tuple((int(distance),) for distance in distances)
    ef_cols_by_distance = tuple((0, int(distance)) for distance in distances)

    log_z0 = log_z(
        instance=instance,
        beta=beta,
        horizontal_cols=no_flips,
        vertical_cols=no_flips,
        **log_z_kwargs,
    )
    if compute_line_defects:
        log_z_gamma = log_z(
            instance=instance,
            beta=beta,
            vertical_cols=gamma_dual_cols,
            **log_z_kwargs,
        )
        log_x_gamma = 0.5 * (log_z_gamma - log_z0)
        log_z_halfgamma = log_z(
            instance=instance,
            beta=beta,
            vertical_cols=halfgamma_dual_cols,
            **log_z_kwargs,
        )
        log_x_halfgamma = 0.5 * (log_z_halfgamma - log_z0)
    else:
        log_x_gamma = math.nan
        log_x_halfgamma = math.nan

    log_z_e = log_z(
        instance=instance,
        beta=beta,
        horizontal_cols=e_cols,
        **log_z_kwargs,
    )
    log_x_e = 0.5 * (log_z_e - log_z0)

    log_x_f = np.empty(distances.size, dtype=np.float64)
    log_xx = np.empty(distances.size, dtype=np.float64)
    for distance_index, f_cols in enumerate(f_cols_by_distance):
        log_z_f = log_z(
            instance=instance,
            beta=beta,
            horizontal_cols=f_cols,
            **log_z_kwargs,
        )
        log_x_f[distance_index] = 0.5 * (log_z_f - log_z0)
        log_z_ef = log_z(
            instance=instance,
            beta=beta,
            horizontal_cols=ef_cols_by_distance[distance_index],
            **log_z_kwargs,
        )
        log_xx[distance_index] = 0.5 * (log_z_ef - log_z0)

    return SampleLogRatios(
        log_x_gamma=float(log_x_gamma),
        log_x_halfgamma=float(log_x_halfgamma),
        log_x_e=float(log_x_e),
        log_x_f=log_x_f,
        log_xx=log_xx,
    )


def validate_sample_log_ratios(
    ratios: SampleLogRatios,
    lattice_size: int,
    beta: float,
    compute_line_defects: bool,
    tolerance: float,
) -> tuple[bool, str]:
    """Validate log-ratio bounds implied by flipping bounded numbers of bonds."""

    def finite_and_bounded(name: str, values: np.ndarray, bound: float) -> tuple[bool, str]:
        if not np.all(np.isfinite(values)):
            return False, f"{name} contains nonfinite value(s)"
        max_abs = float(np.max(np.abs(values))) if values.size else 0.0
        if max_abs > bound + tolerance:
            return False, f"{name} exceeds log-bound {bound:.6g}: max_abs={max_abs:.6g}"
        return True, ""

    checks = (
        ("log_x_e", np.asarray([ratios.log_x_e], dtype=np.float64), beta),
        ("log_x_f", ratios.log_x_f, beta),
        ("log_xx", ratios.log_xx, 2.0 * beta),
    )
    for name, values, bound in checks:
        ok, reason = finite_and_bounded(name, values, bound)
        if not ok:
            return False, reason

    if compute_line_defects:
        line_checks = (
            ("log_x_gamma", np.asarray([ratios.log_x_gamma], dtype=np.float64), lattice_size * beta),
            (
                "log_x_halfgamma",
                np.asarray([ratios.log_x_halfgamma], dtype=np.float64),
                (lattice_size // 2) * beta,
            ),
        )
        for name, values, bound in line_checks:
            ok, reason = finite_and_bounded(name, values, bound)
            if not ok:
                return False, reason

    return True, ""


def store_sample_from_log_ratios(
    ratios: SampleLogRatios,
    sample_index: int,
    x_e_samples: np.ndarray,
    x_f_samples: np.ndarray,
    xx_samples: np.ndarray,
    x_gamma_samples: np.ndarray,
    log_x_gamma_samples: np.ndarray,
    x_halfgamma_samples: np.ndarray,
    log_x_halfgamma_samples: np.ndarray,
) -> None:
    """Convert validated log ratios to observable samples."""

    log_x_gamma_samples[sample_index] = ratios.log_x_gamma
    x_gamma_samples[sample_index] = math.exp(ratios.log_x_gamma) if math.isfinite(ratios.log_x_gamma) else math.nan
    log_x_halfgamma_samples[sample_index] = ratios.log_x_halfgamma
    x_halfgamma_samples[sample_index] = (
        math.exp(ratios.log_x_halfgamma) if math.isfinite(ratios.log_x_halfgamma) else math.nan
    )
    x_e_samples[sample_index] = math.exp(ratios.log_x_e)
    x_f_samples[sample_index, :] = np.exp(ratios.log_x_f)
    xx_samples[sample_index, :] = np.exp(ratios.log_xx)


def probability_tag(flip_probability: float) -> str:
    """Return the probability tag used in output filenames."""

    return f"{flip_probability:.3f}".replace(".", "p")


def output_stem(lattice_size: int, flip_probability: float, nsamples: int, chi: int) -> str:
    """Return the shared stem for sample, summary, and checkpoint files."""

    return (
        f"connected_x_pfaffian_L{lattice_size}_p{probability_tag(flip_probability)}"
        f"_chi{chi}_n{nsamples}"
    )


def save_checkpoint(
    checkpoint_path: Path,
    lattice_size: int,
    flip_probability: float,
    nsamples: int,
    chi: int,
    seed: int,
    distances: np.ndarray,
    accepted_samples: int,
    attempted_samples: int,
    row_schur_resamples: int,
    adaptive_recomputations: int,
    adaptive_recompute_failures: int,
    invalid_sample_resamples: int,
    compute_line_defects: bool,
    x_e_samples: np.ndarray,
    x_f_samples: np.ndarray,
    xx_samples: np.ndarray,
    x_gamma_samples: np.ndarray,
    log_x_gamma_samples: np.ndarray,
    x_halfgamma_samples: np.ndarray,
    log_x_halfgamma_samples: np.ndarray,
) -> None:
    """Atomically save the accepted prefix of a running Monte Carlo batch."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    accepted_slice = slice(0, accepted_samples)
    x_e_prefix = x_e_samples[accepted_slice].copy()
    x_f_prefix = x_f_samples[accepted_slice].copy()
    with tmp_path.open("wb") as file:
        np.savez_compressed(
            file,
            checkpoint_version=np.array(1, dtype=np.int64),
            complete=np.array(accepted_samples == nsamples),
            lattice_size=np.array(lattice_size, dtype=np.int64),
            flip_probability=np.array(flip_probability, dtype=np.float64),
            nsamples=np.array(nsamples, dtype=np.int64),
            chi=np.array(chi, dtype=np.int64),
            seed=np.array(seed, dtype=np.int64),
            accepted_samples=np.array(accepted_samples, dtype=np.int64),
            attempted_samples=np.array(attempted_samples, dtype=np.int64),
            row_schur_resamples=np.array(row_schur_resamples, dtype=np.int64),
            adaptive_recomputations=np.array(adaptive_recomputations, dtype=np.int64),
            adaptive_recompute_failures=np.array(adaptive_recompute_failures, dtype=np.int64),
            invalid_sample_resamples=np.array(invalid_sample_resamples, dtype=np.int64),
            line_defects_enabled=np.array(compute_line_defects),
            distances=distances,
            x_e_samples=x_e_prefix,
            x_f_samples=x_f_prefix,
            xexf_samples=x_e_prefix[:, np.newaxis] * x_f_prefix,
            xx_samples=xx_samples[accepted_slice].copy(),
            x_gamma_samples=x_gamma_samples[accepted_slice].copy(),
            log_x_gamma_samples=log_x_gamma_samples[accepted_slice].copy(),
            x_halfgamma_samples=x_halfgamma_samples[accepted_slice].copy(),
            log_x_halfgamma_samples=log_x_halfgamma_samples[accepted_slice].copy(),
        )
    tmp_path.replace(checkpoint_path)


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
    row_schur_failure_mode: RowSchurFailureMode = ROW_SCHUR_FAILURE_MODE,
    checkpoint_every: int = CHECKPOINT_EVERY,
    checkpoint_path: Path | None = None,
    max_resamples: int | None = None,
    compute_line_defects: bool = COMPUTE_LINE_DEFECTS,
    adaptive_validation: bool = ADAPTIVE_VALIDATION,
    high_precision_backend: HighPrecisionBackend = HIGH_PRECISION_BACKEND,
    validation_tolerance: float = VALIDATION_TOLERANCE,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, float | int],
]:
    """Return distances plus local and optional line-defect X observable samples."""

    if lattice_size <= 1 or lattice_size % 2:
        raise ValueError("lattice_size must be an even integer greater than 1.")
    if nsamples <= 1:
        raise ValueError("nsamples must be greater than 1.")
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be nonnegative.")
    if checkpoint_every > 0 and checkpoint_path is None:
        raise ValueError("checkpoint_path must be provided when checkpoint_every is positive.")
    if max_resamples is not None and max_resamples < 0:
        raise ValueError("max_resamples must be nonnegative when provided.")
    if validation_tolerance < 0:
        raise ValueError("validation_tolerance must be nonnegative.")
    if high_precision_backend not in ("none", "longdouble"):
        raise ValueError("unsupported high_precision_backend.")

    distances = np.arange(1, lattice_size // 2 + 1, dtype=np.int64)
    x_e_samples = np.empty(nsamples, dtype=np.float64)
    x_f_samples = np.empty((nsamples, distances.size), dtype=np.float64)
    xx_samples = np.empty((nsamples, distances.size), dtype=np.float64)
    x_gamma_samples = np.full(nsamples, np.nan, dtype=np.float64)
    log_x_gamma_samples = np.full(nsamples, np.nan, dtype=np.float64)
    x_halfgamma_samples = np.full(nsamples, np.nan, dtype=np.float64)
    log_x_halfgamma_samples = np.full(nsamples, np.nan, dtype=np.float64)

    rng = np.random.default_rng(seed)
    beta = nishimori_beta(flip_probability)
    start = perf_counter()
    profile_timings = {
        "sampling_errors": 0.0,
        "pfaffian_partition_functions": 0.0,
        "summarization_output": 0.0,
        "accepted_samples": 0,
        "attempted_samples": 0,
        "row_schur_resamples": 0,
        "line_defects_enabled": int(compute_line_defects),
        "adaptive_validation_enabled": int(adaptive_validation),
        "adaptive_recomputations": 0,
        "adaptive_recompute_failures": 0,
        "invalid_sample_resamples": 0,
    }

    if verbose:
        print(f"L = {lattice_size}")
        print(f"p = {flip_probability:.8f}")
        print(f"beta = {beta:.15f}")
        print(f"nsamples = {nsamples}")
        print(f"pfaffian_method = {'low_T_direct' if use_reference else 'low_T_row_schur'}")
        print(f"line_defects_enabled = {compute_line_defects}")
        print(f"row_schur_failure_mode = {row_schur_failure_mode}")
        print(f"adaptive_validation = {adaptive_validation}")
        print(f"high_precision_backend = {high_precision_backend}")
        print(f"validation_tolerance = {validation_tolerance}")
        print(f"checkpoint_every = {checkpoint_every}")
        if checkpoint_every > 0:
            print(f"checkpoint_path = {checkpoint_path}")
        print(f"chi = {chi} (ignored)")
        print(f"target_row = {lattice_size - 1}")
        print(f"distances = {distances.tolist()}")

    sample_index = 0
    attempted_samples = 0
    row_schur_resamples = 0
    while sample_index < nsamples:
        attempt_index = attempted_samples
        attempted_samples += 1
        profile_timings["attempted_samples"] = attempted_samples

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
            seed=attempt_index,
        )
        if profile:
            profile_timings["sampling_errors"] += perf_counter() - step_start

        step_start = perf_counter() if profile else 0.0
        ratios: SampleLogRatios | None = None
        retry_reason: str | None = None
        caught_exception: BaseException | None = None
        try:
            ratios = compute_sample_log_ratios(
                instance=instance,
                beta=beta,
                distances=distances,
                compute_line_defects=compute_line_defects,
                use_direct=use_reference,
                row_schur_failure_mode=row_schur_failure_mode,
                high_precision_backend="none",
            )
            if adaptive_validation:
                valid, retry_reason = validate_sample_log_ratios(
                    ratios=ratios,
                    lattice_size=lattice_size,
                    beta=beta,
                    compute_line_defects=compute_line_defects,
                    tolerance=validation_tolerance,
                )
                if not valid:
                    ratios = None
        except Exception as exc:  # noqa: BLE001: inspect known numerical failures below.
            if not is_known_pfaffian_failure(exc):
                raise
            caught_exception = exc
            retry_reason = str(exc)

        if ratios is None and adaptive_validation and high_precision_backend != "none":
            profile_timings["adaptive_recomputations"] = int(profile_timings["adaptive_recomputations"]) + 1
            try:
                ratios = compute_sample_log_ratios(
                    instance=instance,
                    beta=beta,
                    distances=distances,
                    compute_line_defects=compute_line_defects,
                    use_direct=use_reference,
                    row_schur_failure_mode=row_schur_failure_mode,
                    high_precision_backend=high_precision_backend,
                )
                valid, high_precision_reason = validate_sample_log_ratios(
                    ratios=ratios,
                    lattice_size=lattice_size,
                    beta=beta,
                    compute_line_defects=compute_line_defects,
                    tolerance=validation_tolerance,
                )
                if not valid:
                    retry_reason = f"high-precision validation failed: {high_precision_reason}"
                    ratios = None
            except Exception as exc:  # noqa: BLE001: convert known numerical failures into resampling.
                if not is_known_pfaffian_failure(exc):
                    raise
                retry_reason = f"high-precision recomputation failed: {exc}"
                ratios = None

        if ratios is None:
            if (
                not adaptive_validation
                and row_schur_failure_mode == "raise"
                and caught_exception is not None
            ):
                raise caught_exception
            if profile:
                profile_timings["pfaffian_partition_functions"] += perf_counter() - step_start
            row_schur_resamples += 1
            profile_timings["row_schur_resamples"] = row_schur_resamples
            profile_timings["adaptive_recompute_failures"] = (
                int(profile_timings["adaptive_recompute_failures"]) + 1
            )
            profile_timings["invalid_sample_resamples"] = int(profile_timings["invalid_sample_resamples"]) + 1
            if max_resamples is not None and row_schur_resamples > max_resamples:
                raise RuntimeError(
                    "Exceeded --max-resamples while handling low-T Pfaffian "
                    f"failures: accepted={sample_index}, attempted={attempted_samples}, "
                    f"row_schur_resamples={row_schur_resamples}."
                )
            should_report_resample = progress_every > 0 and (
                row_schur_resamples == 1 or row_schur_resamples % progress_every == 0
            )
            if verbose and should_report_resample:
                elapsed = perf_counter() - start
                print(
                    f"low_T_resample {row_schur_resamples}: "
                    f"accepted_samples = {sample_index}/{nsamples}, "
                    f"attempted_samples = {attempted_samples}, "
                    f"reason = {retry_reason}, elapsed_seconds = {elapsed:.2f}",
                    flush=True,
                )
            continue

        if profile:
            profile_timings["pfaffian_partition_functions"] += perf_counter() - step_start

        store_sample_from_log_ratios(
            ratios=ratios,
            sample_index=sample_index,
            x_e_samples=x_e_samples,
            x_f_samples=x_f_samples,
            xx_samples=xx_samples,
            x_gamma_samples=x_gamma_samples,
            log_x_gamma_samples=log_x_gamma_samples,
            x_halfgamma_samples=x_halfgamma_samples,
            log_x_halfgamma_samples=log_x_halfgamma_samples,
        )

        sample_index += 1
        profile_timings["accepted_samples"] = sample_index

        if checkpoint_every > 0 and checkpoint_path is not None and (
            sample_index == nsamples or sample_index % checkpoint_every == 0
        ):
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                lattice_size=lattice_size,
                flip_probability=flip_probability,
                nsamples=nsamples,
                chi=chi,
                seed=seed,
                distances=distances,
                accepted_samples=sample_index,
                attempted_samples=attempted_samples,
                row_schur_resamples=row_schur_resamples,
                adaptive_recomputations=int(profile_timings["adaptive_recomputations"]),
                adaptive_recompute_failures=int(profile_timings["adaptive_recompute_failures"]),
                invalid_sample_resamples=int(profile_timings["invalid_sample_resamples"]),
                compute_line_defects=compute_line_defects,
                x_e_samples=x_e_samples,
                x_f_samples=x_f_samples,
                xx_samples=xx_samples,
                x_gamma_samples=x_gamma_samples,
                log_x_gamma_samples=log_x_gamma_samples,
                x_halfgamma_samples=x_halfgamma_samples,
                log_x_halfgamma_samples=log_x_halfgamma_samples,
            )

        should_print = progress_every > 0 and (
            sample_index == 1
            or sample_index == nsamples
            or sample_index % progress_every == 0
        )
        if verbose and should_print:
            elapsed = perf_counter() - start
            if compute_line_defects:
                line_defect_progress = (
                    "mean_log_x_gamma = "
                    f"{float(np.mean(log_x_gamma_samples[:sample_index])):.8f}, "
                    "mean_log_x_halfgamma = "
                    f"{float(np.mean(log_x_halfgamma_samples[:sample_index])):.8f}, "
                )
            else:
                line_defect_progress = "line_defects = skipped, "
            print(
                f"sample {sample_index:4d}/{nsamples}: "
                f"mean_x_e = {float(np.mean(x_e_samples[:sample_index])):.8f}, "
                f"{line_defect_progress}"
                f"row_schur_resamples = {row_schur_resamples}, "
                f"adaptive_recomputations = {int(profile_timings['adaptive_recomputations'])}, "
                f"attempted_samples = {attempted_samples}, "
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
    attempted_samples: int,
    row_schur_resamples: int,
    adaptive_recomputations: int,
    adaptive_recompute_failures: int,
    invalid_sample_resamples: int,
    compute_line_defects: bool,
) -> tuple[Path, Path]:
    """Save raw samples as NPZ and summary as CSV."""

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(lattice_size, flip_probability, nsamples, chi)
    sample_path = output_dir / f"{stem}_samples.npz"
    summary_path = output_dir / f"{stem}_summary.csv"
    xexf_samples = x_e_samples[:, np.newaxis] * x_f_samples

    np.savez_compressed(
        sample_path,
        lattice_size=np.array(lattice_size, dtype=np.int64),
        flip_probability=np.array(flip_probability, dtype=np.float64),
        nsamples=np.array(nsamples, dtype=np.int64),
        chi=np.array(chi, dtype=np.int64),
        attempted_samples=np.array(attempted_samples, dtype=np.int64),
        row_schur_resamples=np.array(row_schur_resamples, dtype=np.int64),
        adaptive_recomputations=np.array(adaptive_recomputations, dtype=np.int64),
        adaptive_recompute_failures=np.array(adaptive_recompute_failures, dtype=np.int64),
        invalid_sample_resamples=np.array(invalid_sample_resamples, dtype=np.int64),
        line_defects_enabled=np.array(compute_line_defects),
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
    compute_line_defects: bool,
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
        compute_line_defects=compute_line_defects,
        adaptive_validation=False,
        high_precision_backend="none",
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
        if not np.allclose(optimized, expected, rtol=1e-10, atol=1e-12, equal_nan=True):
            max_abs_diff = float(np.max(np.abs(optimized - expected)))
            raise AssertionError(
                f"{name} differs from reference; max_abs_diff = {max_abs_diff:.6e}",
            )

    print("reference_check = passed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate connected X correlations by distance with low-temperature "
            "Pfaffian RBIM contractions."
        ),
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
    parser.add_argument(
        "--row-schur-failure-mode",
        choices=("raise", "direct", "resample"),
        default=ROW_SCHUR_FAILURE_MODE,
        help=(
            "How to handle known row-Schur Pfaffian numerical failures. "
            "'resample' discards the disorder realization and draws another one."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=CHECKPOINT_EVERY,
        help="Write an atomic checkpoint every N accepted samples. Use 0 to disable.",
    )
    parser.add_argument(
        "--max-resamples",
        type=int,
        default=None,
        help="Abort after this many total row-Schur resamples. Omit for no cap.",
    )
    parser.add_argument(
        "--no-line-defects",
        action="store_true",
        help="Skip X_gamma and X_halfgamma line-defect observables.",
    )
    parser.add_argument(
        "--no-adaptive-validation",
        action="store_true",
        help=(
            "Disable physical-bound validation and high-precision recomputation "
            "of suspicious low-T Pfaffian samples."
        ),
    )
    parser.add_argument(
        "--high-precision-backend",
        choices=("none", "longdouble"),
        default=HIGH_PRECISION_BACKEND,
        help=(
            "Backend used when adaptive validation rejects the float64 low-T result. "
            "'longdouble' uses extended-precision row-Schur blocks."
        ),
    )
    parser.add_argument(
        "--validation-tolerance",
        type=float,
        default=VALIDATION_TOLERANCE,
        help="Absolute tolerance for log-ratio physical-bound validation.",
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help=(
            "Also compare low-temperature row-Schur Pfaffian results against "
            "direct low-temperature Pfaffian contractions."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    compute_line_defects = not args.no_line_defects
    if args.check_reference and args.row_schur_failure_mode == "resample":
        raise ValueError(
            "--check-reference cannot be combined with "
            "--row-schur-failure-mode=resample because the accepted disorder "
            "sample sequence may differ from the direct reference."
        )

    start = perf_counter()
    checkpoint_path = None
    if args.checkpoint_every > 0:
        checkpoint_path = args.output_dir / (
            f"{output_stem(args.L, args.p, args.nsamples, args.chi)}_checkpoint.npz"
        )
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
        row_schur_failure_mode=args.row_schur_failure_mode,
        checkpoint_every=args.checkpoint_every,
        checkpoint_path=checkpoint_path,
        max_resamples=args.max_resamples,
        compute_line_defects=compute_line_defects,
        adaptive_validation=not args.no_adaptive_validation,
        high_precision_backend=args.high_precision_backend,
        validation_tolerance=args.validation_tolerance,
    )

    if args.check_reference:
        check_reference_arrays(
            lattice_size=args.L,
            flip_probability=args.p,
            nsamples=args.nsamples,
            chi=args.chi,
            seed=args.seed,
            compute_line_defects=compute_line_defects,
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
    for row in summary_rows:
        row["line_defects_enabled"] = int(compute_line_defects)
        row["adaptive_validation_enabled"] = int(not args.no_adaptive_validation)
        row["adaptive_recomputations"] = int(profile_timings["adaptive_recomputations"])
        row["adaptive_recompute_failures"] = int(profile_timings["adaptive_recompute_failures"])
        row["invalid_sample_resamples"] = int(profile_timings["invalid_sample_resamples"])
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
        attempted_samples=int(profile_timings["attempted_samples"]),
        row_schur_resamples=int(profile_timings["row_schur_resamples"]),
        adaptive_recomputations=int(profile_timings["adaptive_recomputations"]),
        adaptive_recompute_failures=int(profile_timings["adaptive_recompute_failures"]),
        invalid_sample_resamples=int(profile_timings["invalid_sample_resamples"]),
        compute_line_defects=compute_line_defects,
    )
    if args.profile:
        profile_timings["summarization_output"] = perf_counter() - step_start

    print("summary:")
    first_row = summary_rows[0]
    if compute_line_defects:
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
    else:
        print("line_defect_observables = skipped")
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
    print(f"accepted_samples = {int(profile_timings['accepted_samples'])}")
    print(f"attempted_samples = {int(profile_timings['attempted_samples'])}")
    print(f"row_schur_resamples = {int(profile_timings['row_schur_resamples'])}")
    print(f"adaptive_validation_enabled = {int(profile_timings['adaptive_validation_enabled'])}")
    print(f"adaptive_recomputations = {int(profile_timings['adaptive_recomputations'])}")
    print(f"adaptive_recompute_failures = {int(profile_timings['adaptive_recompute_failures'])}")
    print(f"invalid_sample_resamples = {int(profile_timings['invalid_sample_resamples'])}")
    print(f"line_defects_enabled = {compute_line_defects}")
    if checkpoint_path is not None:
        print(f"checkpoint_path = {checkpoint_path}")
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
