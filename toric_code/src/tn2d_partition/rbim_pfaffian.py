"""Free-fermion/Pfaffian contractions for the random-bond Ising model.

This module computes the zero-field square-lattice RBIM torus partition
function

    Z = sum_sigma exp(beta * sum_e J_e sigma_i sigma_j),      J_e = +/- 1,

by the high-temperature expansion and a Gaussian fermion/matchgate network.
The important ideas are:

1. High-temperature expansion.

       exp(K_e sigma_i sigma_j)
       = cosh(K_e) * (1 + tanh(K_e) sigma_i sigma_j)

   After summing spins, only edge subsets where every vertex has even degree
   survive. Thus

       Z = 2^V prod_e cosh(K_e) * sum_even_subgraphs prod_{e in gamma} tanh(K_e).

2. Four-leg Gaussian tensor per Ising vertex.

   Each square-lattice vertex has four incident directions. We introduce four
   auxiliary Majorana/Grassmann legs ordered as

       0 = north, 1 = east, 2 = south, 3 = west.

   The local complete graph with upper-triangular skew entries +1 is the compact
   matchgate/Fisher gadget enforcing even parity of the occupied physical legs.
   Physical horizontal/vertical bonds connect neighboring legs with weight
   tanh(beta * J_e).

3. Pfaffian and torus sectors.

   The Gaussian Grassmann integral of the whole network is a Pfaffian. On a
   torus one Kasteleyn/spin-structure sector is not enough, so we evaluate four
   boundary twists and combine them as

       Z_even = (-Pf00 + Pf01 + Pf10 + Pf11) / 2.

   The final Ising result is

       log Z = V log(2) + sum_e log cosh(beta J_e) + log Z_even.

4. Row-Schur contraction.

   ``pfaffian_rbim_torus`` builds the global 4N^2 x 4N^2 skew matrix.
   ``pfaffian_rbim_torus_row_schur`` computes the same four Pfaffians by
   eliminating rows of auxiliary fermions. It repeatedly uses

       Pf([[A, B], [-B.T, D]]) = Pf(A) * Pf(D + B.T A^{-1} B),

   which is just Gaussian Grassmann integration / fermionic tensor-network
   contraction. It keeps an active dense boundary of size 4N x 4N instead of a
   global dense matrix of size 4N^2 x 4N^2.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .rbim import RbimInstance, nishimori_beta

try:
    from pfapack import pfaffian as _pfapack_pfaffian
except ImportError:  # pragma: no cover - optional acceleration dependency
    _pfapack_pfaffian = None


RealMatrix = NDArray[np.float64]
SectorPfaffians = tuple[complex, complex, complex, complex]


@dataclass(slots=True)
class PfaffianRbimResult:
    """Container for an exact free-fermion RBIM torus contraction."""

    log_value: float
    beta: float
    lattice_shape: tuple[int, int]
    prefactor_log: float
    sector_pfaffians: tuple[complex, complex, complex, complex]
    sector_combination: complex


def pfaffian_rbim_torus(instance: RbimInstance, beta: float) -> PfaffianRbimResult:
    """Compute the RBIM torus partition function from four direct Pfaffians.

    The skew matrix is the square-lattice Fisher/Kasteleyn free-fermion matrix:
    each Ising spin contributes four local Majorana legs ordered as
    ``north, east, south, west``. The local complete graph enforces the even
    high-temperature expansion constraint, while neighboring legs carry
    ``tanh(beta J_e)``. The torus partition function is the four-spin-structure
    combination

        Z = 2^V prod_e cosh(beta J_e) * (-Pf00 + Pf01 + Pf10 + Pf11) / 2.
    """

    sector_pfaffian_values = tuple(
        _pfaffian(
            _fisher_kasteleyn_matrix(
                instance=instance,
                beta=beta,
                twist_x=twist_x,
                twist_y=twist_y,
            )
        )
        for twist_x, twist_y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    sector_pfaffians = cast(
        SectorPfaffians,
        tuple(complex(value, 0.0) for value in sector_pfaffian_values),
    )
    sector_combination_value = 0.5 * (
        -sector_pfaffian_values[0]
        + sector_pfaffian_values[1]
        + sector_pfaffian_values[2]
        + sector_pfaffian_values[3]
    )
    if sector_combination_value <= 0.0:
        raise ValueError("The Pfaffian sector sum is not positive.")

    prefactor_log = _ising_high_temperature_prefactor_log(instance=instance, beta=beta)
    return PfaffianRbimResult(
        log_value=prefactor_log + math.log(sector_combination_value),
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        prefactor_log=prefactor_log,
        sector_pfaffians=sector_pfaffians,
        sector_combination=complex(sector_combination_value, 0.0),
    )


def pfaffian_rbim_torus_nishimori(
    instance: RbimInstance,
    coupling: float = 1.0,
) -> PfaffianRbimResult:
    """Compute the RBIM torus partition function on the Nishimori line."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    return pfaffian_rbim_torus(instance=instance, beta=beta)


def pfaffian_rbim_torus_row_schur(instance: RbimInstance, beta: float) -> PfaffianRbimResult:
    """Compute the RBIM torus partition function by row Schur complements.

    This evaluates the same four Pfaffian sectors as :func:`pfaffian_rbim_torus`
    but never forms the full ``4N^2 x 4N^2`` matrix. It keeps row zero as the
    torus boundary and eliminates rows ``1, ..., N - 1`` one at a time. The
    active dense Gaussian boundary has size ``4N x 4N``.
    """

    rows, _ = instance.lattice_shape
    if rows < 2:
        raise ValueError("The row-Schur Pfaffian contraction expects at least two rows.")

    # Each sector is one choice of fermionic/Kasteleyn boundary twist around
    # the two noncontractible torus cycles. The fixed linear combination below
    # removes the residual topological signs and recovers the unsigned even-loop
    # Ising expansion.
    sector_pfaffian_values = tuple(
        _row_schur_sector_pfaffian(
            instance=instance,
            beta=beta,
            twist_x=twist_x,
            twist_y=twist_y,
        )
        for twist_x, twist_y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    sector_pfaffians = cast(
        SectorPfaffians,
        tuple(complex(value, 0.0) for value in sector_pfaffian_values),
    )
    sector_combination_value = 0.5 * (
        -sector_pfaffian_values[0]
        + sector_pfaffian_values[1]
        + sector_pfaffian_values[2]
        + sector_pfaffian_values[3]
    )
    if sector_combination_value <= 0.0:
        raise ValueError("The Pfaffian sector sum is not positive.")

    prefactor_log = _ising_high_temperature_prefactor_log(instance=instance, beta=beta)
    return PfaffianRbimResult(
        log_value=prefactor_log + math.log(sector_combination_value),
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        prefactor_log=prefactor_log,
        sector_pfaffians=sector_pfaffians,
        sector_combination=complex(sector_combination_value, 0.0),
    )


def _fisher_kasteleyn_matrix(
    instance: RbimInstance,
    beta: float,
    twist_x: int,
    twist_y: int,
) -> RealMatrix:
    """Build the global Fisher/matchgate skew matrix for one torus sector.

    Matrix indices are the four auxiliary legs at every Ising site. Local
    complete-graph entries encode the even vertex tensor; physical RBIM bonds
    encode high-temperature weights ``tanh(beta J_e)``. ``twist_x`` flips bonds
    crossing the horizontal periodic seam, and ``twist_y`` flips bonds crossing
    the vertical periodic seam.
    """

    rows, cols = instance.lattice_shape
    matrix = np.zeros((4 * rows * cols, 4 * rows * cols), dtype=np.float64)

    for row in range(rows):
        for col in range(cols):
            site_legs = tuple(_leg_index(row=row, col=col, leg=leg, cols=cols) for leg in range(4))
            for first in range(4):
                for second in range(first + 1, 4):
                    _add_skew_entry(matrix, site_legs[first], site_legs[second], 1.0)

            horizontal_weight = math.tanh(beta * int(instance.horizontal_couplings[row, col]))
            horizontal_sign = -1.0 if twist_x and col == cols - 1 else 1.0
            _add_skew_entry(
                matrix,
                _leg_index(row=row, col=col, leg=1, cols=cols),
                _leg_index(row=row, col=(col + 1) % cols, leg=3, cols=cols),
                horizontal_sign * horizontal_weight,
            )

            vertical_weight = math.tanh(beta * int(instance.vertical_couplings[row, col]))
            vertical_sign = 1.0 if twist_y and row == rows - 1 else -1.0
            _add_skew_entry(
                matrix,
                _leg_index(row=row, col=col, leg=2, cols=cols),
                _leg_index(row=(row + 1) % rows, col=col, leg=0, cols=cols),
                vertical_sign * vertical_weight,
            )

    return matrix


def _row_schur_sector_pfaffian(
    instance: RbimInstance,
    beta: float,
    twist_x: int,
    twist_y: int,
) -> float:
    """Evaluate one sector Pfaffian by eliminating rows of the global matrix.

    Row zero is kept as the final boundary. Rows 1, ..., N - 1 are integrated
    out one at a time. At an intermediate step, the remaining active variables
    are

        [row-0 boundary variables, current-row variables]

    plus, implicitly, the next row to be introduced. The Schur update below is
    algebraically identical to forming the full sector matrix and taking its
    Pfaffian, but it has much lower cost.
    """

    rows, cols = instance.lattice_shape
    row_size = 4 * cols

    # ``boundary_block`` is the effective skew kernel on row zero. It starts as
    # the bare row-zero local+horizontal block and is dressed by every eliminated
    # row.
    boundary_block = _row_block(instance=instance, beta=beta, row=0, twist_x=twist_x)

    # ``current_block`` is the row being eliminated. The first eliminated row is
    # row 1; row 0 is reserved so the final Pfaffian implements the torus trace.
    current_block = _row_block(instance=instance, beta=beta, row=1, twist_x=twist_x)

    # Coupling from row-zero boundary legs to row 1. This is the vertical bond
    # block for row 0: south(row 0) -> north(row 1).
    boundary_current = _vertical_coupling_block(
        instance=instance,
        beta=beta,
        row=0,
        twist_y=twist_y,
    )
    if rows == 2:
        # For a two-row torus, row 0 and row 1 are connected by both vertical
        # directions, so include the seam coupling immediately.
        boundary_current -= _vertical_coupling_block(
            instance=instance,
            beta=beta,
            row=rows - 1,
            twist_y=twist_y,
        ).T

    sign = 1.0
    log_abs = 0.0
    for row in range(1, rows):
        # Pf(A) factor from integrating out the current row block A.
        current_pfaffian = _pfaffian(current_block)
        if current_pfaffian == 0.0:
            raise ValueError("Encountered a singular row block during row-Schur Pfaffian contraction.")
        sign *= math.copysign(1.0, current_pfaffian)
        log_abs += math.log(abs(current_pfaffian))

        # The full skew matrix block from current row to boundary is the
        # negative transpose of boundary -> current.
        current_boundary = -boundary_current.T
        if row == rows - 1:
            # Last eliminated row only couples back to the row-zero boundary.
            # This closes the vertical torus direction. The final Pfaffian of
            # ``boundary_block`` below is the trace/closure of the Gaussian
            # boundary tensor.
            update = current_boundary.T @ np.linalg.solve(current_block, current_boundary)
            boundary_block = _restore_skew_symmetry(boundary_block + update)
            break

        # Coupling from current row to the next row in the open cylinder.
        current_next = _vertical_coupling_block(
            instance=instance,
            beta=beta,
            row=row,
            twist_y=twist_y,
        )
        next_block = _row_block(instance=instance, beta=beta, row=row + 1, twist_x=twist_x)
        next_boundary = (
            # When the next row is the last physical row, it also has a vertical
            # seam coupling back to row zero. This is inserted as a direct
            # next-row -> boundary block before eliminating the next row.
            -_vertical_coupling_block(instance=instance, beta=beta, row=rows - 1, twist_y=twist_y).T
            if row == rows - 2
            else np.zeros((row_size, row_size), dtype=np.float64)
        )

        # Let A = current_block and B = coupling from current row to the still
        # active variables [boundary, next_row]. The Pfaffian Schur complement
        # updates their effective kernel by B.T A^{-1} B.
        coupling_to_rest = np.concatenate((current_boundary, current_next), axis=1)
        update = coupling_to_rest.T @ np.linalg.solve(current_block, coupling_to_rest)
        boundary_block = _restore_skew_symmetry(boundary_block + update[:row_size, :row_size])
        boundary_current = _restore_general_skew_pair(
            next_boundary + update[:row_size, row_size:]
        )
        current_block = _restore_skew_symmetry(next_block + update[row_size:, row_size:])

    final_pfaffian = _pfaffian(boundary_block)
    if final_pfaffian == 0.0:
        return 0.0
    sign *= math.copysign(1.0, final_pfaffian)
    log_abs += math.log(abs(final_pfaffian))
    return sign * math.exp(log_abs)


def _row_block(instance: RbimInstance, beta: float, row: int, twist_x: int) -> RealMatrix:
    """Build one row's local+horizontal skew block.

    The row block contains all four legs for every site in a row. It includes
    the local complete-graph matchgate at each site and horizontal physical
    bonds within that row, including the horizontal torus seam with ``twist_x``.
    Vertical couplings are added separately as inter-row blocks.
    """

    _, cols = instance.lattice_shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.float64)
    for col in range(cols):
        site_legs = tuple(_row_leg_index(col=col, leg=leg) for leg in range(4))
        for first in range(4):
            for second in range(first + 1, 4):
                _add_skew_entry(matrix, site_legs[first], site_legs[second], 1.0)

        horizontal_weight = math.tanh(beta * int(instance.horizontal_couplings[row, col]))
        horizontal_sign = -1.0 if twist_x and col == cols - 1 else 1.0
        _add_skew_entry(
            matrix,
            _row_leg_index(col=col, leg=1),
            _row_leg_index(col=(col + 1) % cols, leg=3),
            horizontal_sign * horizontal_weight,
        )
    return matrix


def _vertical_coupling_block(
    instance: RbimInstance,
    beta: float,
    row: int,
    twist_y: int,
) -> RealMatrix:
    """Build the skew block connecting row ``row`` to ``row + 1``.

    Entry convention is source row south-leg -> target row north-leg. For the
    last row, ``twist_y`` flips the vertical seam sign.
    """

    rows, cols = instance.lattice_shape
    matrix = np.zeros((4 * cols, 4 * cols), dtype=np.float64)
    vertical_sign = 1.0 if twist_y and row == rows - 1 else -1.0
    for col in range(cols):
        vertical_weight = math.tanh(beta * int(instance.vertical_couplings[row, col]))
        matrix[_row_leg_index(col=col, leg=2), _row_leg_index(col=col, leg=0)] = (
            vertical_sign * vertical_weight
        )
    return matrix


def _row_leg_index(col: int, leg: int) -> int:
    return 4 * col + leg


def _restore_skew_symmetry(matrix: RealMatrix) -> RealMatrix:
    return 0.5 * (matrix - matrix.T)


def _restore_general_skew_pair(matrix: RealMatrix) -> RealMatrix:
    return np.asarray(matrix, dtype=np.float64)


def _leg_index(row: int, col: int, leg: int, cols: int) -> int:
    return 4 * (row * cols + col) + leg


def _add_skew_entry(matrix: RealMatrix, row: int, col: int, value: float) -> None:
    matrix[row, col] += value
    matrix[col, row] -= value


def _pfaffian(matrix: RealMatrix) -> float:
    """Return the Pfaffian by skew Gaussian elimination with partial pivoting."""

    if _pfapack_pfaffian is not None:
        return float(_pfapack_pfaffian.pfaffian(np.array(matrix, dtype=np.float64, copy=True), method="P"))

    skew = np.array(matrix, dtype=np.float64, copy=True)
    size = skew.shape[0]
    if skew.shape != (size, size) or size % 2:
        raise ValueError("The Pfaffian requires an even-dimensional square matrix.")

    pfaffian = 1.0
    tolerance = 1.0e-14
    for pivot_row in range(0, size - 1, 2):
        pivot_col = pivot_row + 1 + int(np.argmax(np.abs(skew[pivot_row, pivot_row + 1 :])))
        if abs(skew[pivot_row, pivot_col]) < tolerance:
            return 0.0
        if pivot_col != pivot_row + 1:
            skew[:, [pivot_row + 1, pivot_col]] = skew[:, [pivot_col, pivot_row + 1]]
            skew[[pivot_row + 1, pivot_col], :] = skew[[pivot_col, pivot_row + 1], :]
            pfaffian *= -1.0

        pivot = skew[pivot_row, pivot_row + 1]
        pfaffian *= pivot
        if pivot_row + 2 < size:
            active = slice(pivot_row + 2, size)
            first = skew[pivot_row, active].copy()
            second = skew[pivot_row + 1, active].copy()
            skew[active, active] -= (np.outer(first, second) - np.outer(second, first)) / pivot

    return float(pfaffian)


def _ising_high_temperature_prefactor_log(instance: RbimInstance, beta: float) -> float:
    rows, cols = instance.lattice_shape
    prefactor_log = rows * cols * math.log(2.0)
    for coupling in instance.horizontal_couplings.ravel():
        prefactor_log += math.log(math.cosh(beta * int(coupling)))
    for coupling in instance.vertical_couplings.ravel():
        prefactor_log += math.log(math.cosh(beta * int(coupling)))
    return prefactor_log
