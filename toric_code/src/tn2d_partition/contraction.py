"""Exact 2D Ising-model tensor-network contractions on a torus."""

from __future__ import annotations

from dataclasses import dataclass
import math
from itertools import product
from typing import Any

import cotengra as ct
import numpy as np
from numpy.typing import NDArray


Tensor4 = NDArray[np.float64]


@dataclass(slots=True)
class ContractedNetwork:
    """Container for an exact, overflow-safe partition-function contraction."""

    log_value: float
    mantissa: float
    exponent_base10: float
    scheme: str
    beta: float
    lattice_shape: tuple[int, int]
    num_tensors: int
    optimizer: str
    flops: float
    max_tensor_elements: int


def ising_critical_beta(coupling: float = 1.0) -> float:
    """Return the critical inverse temperature for the isotropic 2D Ising model."""

    if coupling <= 0.0:
        raise ValueError("The Ising coupling must be positive.")
    return 0.5 * math.log(1.0 + math.sqrt(2.0)) / coupling


def ising_bond_matrix(
    beta: float,
    coupling: float = 1.0,
    spins: tuple[float, float] = (-1.0, 1.0),
) -> NDArray[np.float64]:
    """Return the 2 x 2 Boltzmann-weight matrix B_ij = exp(beta J s_i s_j)."""

    spin_values = np.asarray(spins, dtype=np.float64)
    if spin_values.shape != (2,):
        raise ValueError("This helper expects exactly two Ising spin values.")
    return np.exp(beta * coupling * np.outer(spin_values, spin_values))


def ising_partition_tensor(
    beta: float,
    coupling: float = 1.0,
    spins: tuple[float, float] = (-1.0, 1.0),
) -> Tensor4:
    """Build the plaquette tensor A_ijkl = B_ij B_jk B_kl B_li from Sec. IIIA."""

    bond = ising_bond_matrix(beta=beta, coupling=coupling, spins=spins)
    return np.einsum("ij,jk,kl,li->ijkl", bond, bond, bond, bond)


def ising_site_tensor(
    beta: float,
    coupling: float = 1.0,
    spins: tuple[float, float] = (-1.0, 1.0),
) -> Tensor4:
    """Build the standard rank-4 site tensor for the square-lattice Ising model."""

    bond = ising_bond_matrix(beta=beta, coupling=coupling, spins=spins)
    eigenvalues, eigenvectors = np.linalg.eigh(bond)
    if np.min(eigenvalues) < -1e-12:
        raise ValueError("The bond matrix is not positive semidefinite for this beta and coupling.")
    bond_factor = eigenvectors @ np.diag(np.sqrt(np.clip(eigenvalues, 0.0, None)))
    return np.einsum("si,sj,sk,sl->ijkl", bond_factor, bond_factor, bond_factor, bond_factor)


def exact_ising_partition_function_torus(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
    optimize: Any | None = None,
) -> ContractedNetwork:
    """Exactly contract the Ising partition function on an arbitrary n x n torus."""

    rows, cols = _normalize_lattice_shape(lattice_shape)
    beta_value = ising_critical_beta(coupling=coupling) if beta is None else float(beta)
    tensor = ising_site_tensor(beta=beta_value, coupling=coupling)
    return _exact_uniform_tensor_torus_contraction(
        tensor=tensor,
        rows=rows,
        cols=cols,
        beta_value=beta_value,
        optimize=optimize,
        scheme="exact_cotengra_site",
    )


def exact_ising_partition_function_torus_checkerboard(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
    optimize: Any | None = None,
) -> ContractedNetwork:
    """Exactly contract the even-by-even checkerboard plaquette network from Sec. IIIA."""

    rows, cols = _normalize_lattice_shape(lattice_shape)
    _validate_even_torus(rows, cols)
    beta_value = ising_critical_beta(coupling=coupling) if beta is None else float(beta)
    tensor = ising_partition_tensor(beta=beta_value, coupling=coupling)
    arrays, inputs = _checkerboard_partition_network(tensor=tensor, rows=rows, cols=cols)

    optimizer = optimize if optimize is not None else ct.GreedyOptimizer()
    tree = ct.array_contract_tree(
        inputs=inputs,
        shapes=[array.shape for array in arrays],
        optimize=optimizer,
    )
    mantissa, exponent_base10 = tree.contract(
        arrays,
        strip_exponent=True,
        check_zero=True,
    )
    stats = tree.contract_stats()
    mantissa_value = float(mantissa)
    exponent_value = float(exponent_base10)
    if mantissa_value <= 0.0:
        raise ValueError("Expected a positive partition function mantissa for the Ising model.")
    log_value = math.log(mantissa_value) + exponent_value * math.log(10.0)

    return ContractedNetwork(
        log_value=log_value,
        mantissa=mantissa_value,
        exponent_base10=exponent_value,
        scheme="exact_cotengra_checkerboard",
        beta=beta_value,
        lattice_shape=(rows, cols),
        num_tensors=len(arrays),
        optimizer=type(optimizer).__name__,
        flops=float(stats["flops"]),
        max_tensor_elements=int(stats["size"]),
    )


def brute_force_ising_partition_function_torus(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
) -> float:
    """Compute the torus partition function by explicit spin summation."""

    rows, cols = _normalize_lattice_shape(lattice_shape)
    beta_value = ising_critical_beta(coupling=coupling) if beta is None else float(beta)

    partition_function = 0.0
    for state in product((-1, 1), repeat=rows * cols):
        spins = np.asarray(state, dtype=np.int8).reshape(rows, cols)
        horizontal = np.sum(spins * np.roll(spins, shift=-1, axis=1))
        vertical = np.sum(spins * np.roll(spins, shift=-1, axis=0))
        partition_function += math.exp(beta_value * coupling * float(horizontal + vertical))
    return partition_function


def brute_force_log_ising_partition_function_torus(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
) -> float:
    """Compute log Z by explicit summation, for small-system verification only."""

    partition_function = brute_force_ising_partition_function_torus(
        lattice_shape=lattice_shape,
        beta=beta,
        coupling=coupling,
    )
    return math.log(partition_function)


def _exact_uniform_tensor_torus_contraction(
    tensor: Tensor4,
    rows: int,
    cols: int,
    beta_value: float,
    optimize: Any | None,
    scheme: str,
) -> ContractedNetwork:
    arrays, inputs = _uniform_torus_tensor_network(tensor=tensor, rows=rows, cols=cols)

    optimizer = optimize if optimize is not None else ct.GreedyOptimizer()
    tree = ct.array_contract_tree(
        inputs=inputs,
        shapes=[array.shape for array in arrays],
        optimize=optimizer,
    )
    mantissa, exponent_base10 = tree.contract(
        arrays,
        strip_exponent=True,
        check_zero=True,
    )
    stats = tree.contract_stats()
    mantissa_value = float(mantissa)
    exponent_value = float(exponent_base10)
    if mantissa_value <= 0.0:
        raise ValueError("Expected a positive partition function mantissa for the Ising model.")
    log_value = math.log(mantissa_value) + exponent_value * math.log(10.0)

    return ContractedNetwork(
        log_value=log_value,
        mantissa=mantissa_value,
        exponent_base10=exponent_value,
        scheme=scheme,
        beta=beta_value,
        lattice_shape=(rows, cols),
        num_tensors=len(arrays),
        optimizer=type(optimizer).__name__,
        flops=float(stats["flops"]),
        max_tensor_elements=int(stats["size"]),
    )


def _normalize_lattice_shape(lattice_shape: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(lattice_shape, int):
        if lattice_shape <= 0:
            raise ValueError("The lattice size must be positive.")
        return lattice_shape, lattice_shape

    rows, cols = lattice_shape
    if rows <= 0 or cols <= 0:
        raise ValueError("The lattice dimensions must be positive.")
    return rows, cols


def _validate_even_torus(rows: int, cols: int) -> None:
    if rows % 2 or cols % 2:
        raise ValueError(
            "The Sec. IIIA checkerboard A-tensor network requires an even-by-even torus."
        )


def _checkerboard_partition_network(
    tensor: Tensor4,
    rows: int,
    cols: int,
) -> tuple[list[Tensor4], list[tuple[tuple[int, int], ...]]]:
    arrays: list[Tensor4] = []
    inputs: list[tuple[tuple[int, int], ...]] = []

    for row in range(rows):
        for col in range(cols):
            if (row + col) % 2 != 0:
                continue

            lower_left = (row, col)
            lower_right = (row, (col + 1) % cols)
            upper_right = ((row + 1) % rows, (col + 1) % cols)
            upper_left = ((row + 1) % rows, col)

            arrays.append(tensor)
            inputs.append((lower_left, lower_right, upper_right, upper_left))

    return arrays, inputs


def _uniform_torus_tensor_network(
    tensor: Tensor4,
    rows: int,
    cols: int,
) -> tuple[list[Tensor4], list[tuple[tuple[str, int, int], ...]]]:
    arrays: list[Tensor4] = []
    inputs: list[tuple[tuple[str, int, int], ...]] = []

    for row in range(rows):
        for col in range(cols):
            left = ("h", row, (col - 1) % cols)
            right = ("h", row, col)
            up = ("v", (row - 1) % rows, col)
            down = ("v", row, col)
            arrays.append(tensor)
            inputs.append((left, right, up, down))

    return arrays, inputs
