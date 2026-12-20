"""Low-temperature Pfaffian contractions for the square-lattice RBIM torus.

This module computes the same zero-field random-bond Ising partition function
as :mod:`tn2d_partition.rbim_pfaffian`, but uses the low-temperature/domain-wall
expansion. It is intended for low-p Nishimori-line runs where the usual
high-temperature weights ``tanh(beta J)`` are close to +/-1 and the Pfaffian
sector combination becomes poorly conditioned.

For couplings ``tau_e = +/-1`` and ``q = exp(-2 beta)``,

    Z(tau) = 2 exp(beta |E|) q^|U0|
             sum_{D trivial domain walls} prod_{e in D} w_e,

where ``U0 = {e : tau_e = -1}``, ``w_e = q`` on ferromagnetic bonds, and
``w_e = 1/q`` on antiferromagnetic bonds. The domain walls live on the dual
lattice and must be in the trivial homology sector. With the Kasteleyn
convention used by ``rbim_pfaffian.py``, that sector is

    (Pf00 + Pf01 + Pf10 + Pf11) / 4.

The expansion is exact; it is called "low-temperature" because ``q`` is small
at low temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .rbim import RbimInstance, nishimori_beta
from .rbim_pfaffian import (
    _add_skew_entry,
    _leg_index,
    _pfaffian,
    _restore_general_skew_pair,
    _restore_skew_symmetry,
    _row_leg_index,
)


RealMatrix = NDArray[np.float64]
SectorPfaffians = tuple[complex, complex, complex, complex]
SectorSigns = tuple[int, int, int, int]
SectorLogAbs = tuple[float, float, float, float]


@dataclass(slots=True)
class LowTemperaturePfaffianRbimResult:
    """Container for a low-temperature Pfaffian RBIM contraction."""

    log_value: float
    beta: float
    lattice_shape: tuple[int, int]
    prefactor_log: float
    defect_count: int
    low_temperature_weight: float
    sector_pfaffians: SectorPfaffians
    sector_signs: SectorSigns
    sector_log_abs: SectorLogAbs
    sector_combination: complex
    sector_combination_log_abs: float


def pfaffian_rbim_torus_low_temperature(
    instance: RbimInstance,
    beta: float,
) -> LowTemperaturePfaffianRbimResult:
    """Compute ``log Z`` from the low-temperature expansion using direct Pfaffians.

    This routine builds the full dual-lattice Fisher/Kasteleyn matrix for each
    torus sector. It is mostly useful as a reference for the row-Schur version.
    """

    dual_horizontal_weights, dual_vertical_weights, defect_count, q = (
        _low_temperature_dual_weights(instance=instance, beta=beta)
    )
    signed_sectors = tuple(
        _direct_sector_signed_log(
            horizontal_weights=dual_horizontal_weights,
            vertical_weights=dual_vertical_weights,
            twist_x=twist_x,
            twist_y=twist_y,
        )
        for twist_x, twist_y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    return _make_result(
        instance=instance,
        beta=beta,
        defect_count=defect_count,
        q=q,
        signed_sectors=signed_sectors,
    )


def pfaffian_rbim_torus_low_temperature_row_schur(
    instance: RbimInstance,
    beta: float,
) -> LowTemperaturePfaffianRbimResult:
    """Compute ``log Z`` from the low-temperature expansion by row Schur complements.

    The cost and memory scaling are analogous to
    :func:`tn2d_partition.rbim_pfaffian.pfaffian_rbim_torus_row_schur`, but the
    weights are the dual low-temperature domain-wall weights and the torus
    sector combination projects onto the trivial homology sector.
    """

    dual_horizontal_weights, dual_vertical_weights, defect_count, q = (
        _low_temperature_dual_weights(instance=instance, beta=beta)
    )
    signed_sectors = tuple(
        _row_schur_sector_signed_log(
            horizontal_weights=dual_horizontal_weights,
            vertical_weights=dual_vertical_weights,
            twist_x=twist_x,
            twist_y=twist_y,
        )
        for twist_x, twist_y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    return _make_result(
        instance=instance,
        beta=beta,
        defect_count=defect_count,
        q=q,
        signed_sectors=signed_sectors,
    )


def pfaffian_rbim_torus_low_temperature_nishimori(
    instance: RbimInstance,
    coupling: float = 1.0,
    *,
    row_schur: bool = True,
) -> LowTemperaturePfaffianRbimResult:
    """Compute ``log Z`` on the Nishimori line using the low-temperature expansion."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    if row_schur:
        return pfaffian_rbim_torus_low_temperature_row_schur(
            instance=instance,
            beta=beta,
        )
    return pfaffian_rbim_torus_low_temperature(instance=instance, beta=beta)


def _low_temperature_dual_weights(
    instance: RbimInstance,
    beta: float,
) -> tuple[RealMatrix, RealMatrix, int, float]:
    """Return dual domain-wall weights and the number of antiferromagnetic bonds."""

    if beta <= 0.0:
        raise ValueError("The low-temperature expansion expects beta > 0.")

    q = math.exp(-2.0 * beta)
    horizontal_is_defect = instance.horizontal_couplings < 0
    vertical_is_defect = instance.vertical_couplings < 0
    defect_count = int(np.count_nonzero(horizontal_is_defect) + np.count_nonzero(vertical_is_defect))

    primal_horizontal_weights = np.where(horizontal_is_defect, 1.0 / q, q).astype(np.float64)
    primal_vertical_weights = np.where(vertical_is_defect, 1.0 / q, q).astype(np.float64)

    # A primal vertical edge is a horizontal edge on the dual lattice; a primal
    # horizontal edge is a vertical edge on the dual lattice. The rolls only fix
    # which plaquette owns the periodic edge and do not change the loop sum.
    dual_horizontal_weights = np.roll(primal_vertical_weights, shift=-1, axis=1)
    dual_vertical_weights = np.roll(primal_horizontal_weights, shift=-1, axis=0)
    return dual_horizontal_weights, dual_vertical_weights, defect_count, q


def _make_result(
    instance: RbimInstance,
    beta: float,
    defect_count: int,
    q: float,
    signed_sectors: tuple[tuple[int, float], tuple[int, float], tuple[int, float], tuple[int, float]],
) -> LowTemperaturePfaffianRbimResult:
    sector_signs = tuple(sign for sign, _ in signed_sectors)
    sector_log_abs = tuple(log_abs for _, log_abs in signed_sectors)
    combination_sign, combination_log_abs = _signed_logsumexp(signed_sectors)
    if combination_sign <= 0:
        raise ValueError("The low-temperature trivial-sector Pfaffian sum is not positive.")
    combination_log_abs -= math.log(4.0)

    prefactor_log = _low_temperature_prefactor_log(
        instance=instance,
        beta=beta,
        defect_count=defect_count,
        q=q,
    )
    sector_pfaffians = tuple(
        complex(_signed_log_to_float(sign, log_abs), 0.0)
        for sign, log_abs in signed_sectors
    )
    sector_combination = complex(_signed_log_to_float(combination_sign, combination_log_abs), 0.0)
    return LowTemperaturePfaffianRbimResult(
        log_value=prefactor_log + combination_log_abs,
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        prefactor_log=prefactor_log,
        defect_count=defect_count,
        low_temperature_weight=q,
        sector_pfaffians=sector_pfaffians,
        sector_signs=sector_signs,
        sector_log_abs=sector_log_abs,
        sector_combination=sector_combination,
        sector_combination_log_abs=combination_log_abs,
    )


def _low_temperature_prefactor_log(
    instance: RbimInstance,
    beta: float,
    defect_count: int,
    q: float,
) -> float:
    edge_count = int(instance.horizontal_couplings.size + instance.vertical_couplings.size)
    return math.log(2.0) + beta * edge_count + defect_count * math.log(q)


def _direct_sector_signed_log(
    horizontal_weights: RealMatrix,
    vertical_weights: RealMatrix,
    twist_x: int,
    twist_y: int,
) -> tuple[int, float]:
    pfaffian = _pfaffian(
        _fisher_kasteleyn_matrix_from_weights(
            horizontal_weights=horizontal_weights,
            vertical_weights=vertical_weights,
            twist_x=twist_x,
            twist_y=twist_y,
        )
    )
    if pfaffian == 0.0:
        return 0, -math.inf
    return int(math.copysign(1.0, pfaffian)), math.log(abs(pfaffian))


def _fisher_kasteleyn_matrix_from_weights(
    horizontal_weights: RealMatrix,
    vertical_weights: RealMatrix,
    twist_x: int,
    twist_y: int,
) -> RealMatrix:
    rows, cols = horizontal_weights.shape
    if vertical_weights.shape != (rows, cols):
        raise ValueError("horizontal_weights and vertical_weights must have the same shape.")

    matrix = np.zeros((4 * rows * cols, 4 * rows * cols), dtype=np.float64)
    for row in range(rows):
        for col in range(cols):
            site_legs = tuple(_leg_index(row=row, col=col, leg=leg, cols=cols) for leg in range(4))
            for first in range(4):
                for second in range(first + 1, 4):
                    _add_skew_entry(matrix, site_legs[first], site_legs[second], 1.0)

            horizontal_sign = -1.0 if twist_x and col == cols - 1 else 1.0
            _add_skew_entry(
                matrix,
                _leg_index(row=row, col=col, leg=1, cols=cols),
                _leg_index(row=row, col=(col + 1) % cols, leg=3, cols=cols),
                horizontal_sign * float(horizontal_weights[row, col]),
            )

            vertical_sign = 1.0 if twist_y and row == rows - 1 else -1.0
            _add_skew_entry(
                matrix,
                _leg_index(row=row, col=col, leg=2, cols=cols),
                _leg_index(row=(row + 1) % rows, col=col, leg=0, cols=cols),
                vertical_sign * float(vertical_weights[row, col]),
            )

    return matrix


def _row_schur_sector_signed_log(
    horizontal_weights: RealMatrix,
    vertical_weights: RealMatrix,
    twist_x: int,
    twist_y: int,
) -> tuple[int, float]:
    rows, cols = horizontal_weights.shape
    if vertical_weights.shape != (rows, cols):
        raise ValueError("horizontal_weights and vertical_weights must have the same shape.")
    if rows < 2:
        raise ValueError("The row-Schur Pfaffian contraction expects at least two rows.")

    row_size = 4 * cols
    boundary_block = _row_block_from_weights(
        horizontal_weights=horizontal_weights,
        row=0,
        twist_x=twist_x,
    )
    current_block = _row_block_from_weights(
        horizontal_weights=horizontal_weights,
        row=1,
        twist_x=twist_x,
    )
    boundary_current = _vertical_coupling_block_from_weights(
        vertical_weights=vertical_weights,
        row=0,
        twist_y=twist_y,
    )
    if rows == 2:
        boundary_current -= _vertical_coupling_block_from_weights(
            vertical_weights=vertical_weights,
            row=rows - 1,
            twist_y=twist_y,
        ).T

    sign = 1
    log_abs = 0.0
    for row in range(1, rows):
        current_pfaffian = _pfaffian(current_block)
        if current_pfaffian == 0.0:
            raise ValueError("Encountered a singular row block during row-Schur Pfaffian contraction.")
        sign *= int(math.copysign(1.0, current_pfaffian))
        log_abs += math.log(abs(current_pfaffian))

        current_boundary = -boundary_current.T
        if row == rows - 1:
            update = current_boundary.T @ np.linalg.solve(current_block, current_boundary)
            boundary_block = _restore_skew_symmetry(boundary_block + update)
            break

        current_next = _vertical_coupling_block_from_weights(
            vertical_weights=vertical_weights,
            row=row,
            twist_y=twist_y,
        )
        next_block = _row_block_from_weights(
            horizontal_weights=horizontal_weights,
            row=row + 1,
            twist_x=twist_x,
        )
        next_boundary = (
            -_vertical_coupling_block_from_weights(
                vertical_weights=vertical_weights,
                row=rows - 1,
                twist_y=twist_y,
            ).T
            if row == rows - 2
            else np.zeros((row_size, row_size), dtype=np.float64)
        )

        coupling_to_rest = np.concatenate((current_boundary, current_next), axis=1)
        update = coupling_to_rest.T @ np.linalg.solve(current_block, coupling_to_rest)
        boundary_block = _restore_skew_symmetry(boundary_block + update[:row_size, :row_size])
        boundary_current = _restore_general_skew_pair(
            next_boundary + update[:row_size, row_size:]
        )
        current_block = _restore_skew_symmetry(next_block + update[row_size:, row_size:])

    final_pfaffian = _pfaffian(boundary_block)
    if final_pfaffian == 0.0:
        return 0, -math.inf
    sign *= int(math.copysign(1.0, final_pfaffian))
    log_abs += math.log(abs(final_pfaffian))
    return sign, log_abs


def _row_block_from_weights(
    horizontal_weights: RealMatrix,
    row: int,
    twist_x: int,
) -> RealMatrix:
    _, cols = horizontal_weights.shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.float64)
    for col in range(cols):
        site_legs = tuple(_row_leg_index(col=col, leg=leg) for leg in range(4))
        for first in range(4):
            for second in range(first + 1, 4):
                _add_skew_entry(matrix, site_legs[first], site_legs[second], 1.0)

        horizontal_sign = -1.0 if twist_x and col == cols - 1 else 1.0
        _add_skew_entry(
            matrix,
            _row_leg_index(col=col, leg=1),
            _row_leg_index(col=(col + 1) % cols, leg=3),
            horizontal_sign * float(horizontal_weights[row, col]),
        )
    return matrix


def _vertical_coupling_block_from_weights(
    vertical_weights: RealMatrix,
    row: int,
    twist_y: int,
) -> RealMatrix:
    rows, cols = vertical_weights.shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.float64)
    vertical_sign = 1.0 if twist_y and row == rows - 1 else -1.0
    for col in range(cols):
        matrix[_row_leg_index(col=col, leg=2), _row_leg_index(col=col, leg=0)] = (
            vertical_sign * float(vertical_weights[row, col])
        )
    return matrix


def _signed_logsumexp(terms: tuple[tuple[int, float], ...]) -> tuple[int, float]:
    finite_terms = [(sign, log_abs) for sign, log_abs in terms if sign != 0 and math.isfinite(log_abs)]
    if not finite_terms:
        return 0, -math.inf

    max_log = max(log_abs for _, log_abs in finite_terms)
    scaled_sum = sum(sign * math.exp(log_abs - max_log) for sign, log_abs in finite_terms)
    if scaled_sum == 0.0:
        return 0, -math.inf
    return int(math.copysign(1.0, scaled_sum)), max_log + math.log(abs(scaled_sum))


def _signed_log_to_float(sign: int, log_abs: float) -> float:
    if sign == 0:
        return 0.0
    if log_abs > math.log(np.finfo(np.float64).max):
        return math.copysign(math.inf, sign)
    return sign * math.exp(log_abs)
