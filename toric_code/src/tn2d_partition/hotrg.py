"""Finite-size HOTRG for uniform 2D Ising tensor networks on a torus."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cotengra as ct
import numpy as np
from numpy.typing import NDArray

from .contraction import ising_critical_beta, ising_site_tensor


Tensor4 = NDArray[np.float64]


@dataclass(slots=True)
class HotrgResult:
    """Container for a finite-size HOTRG run with per-step normalization."""

    log_value: float
    beta: float
    lattice_shape: tuple[int, int]
    max_bond_dim: int
    final_lattice_shape: tuple[int, int]
    final_tensor_shape: tuple[int, int, int, int]
    normalization_log: float
    steps: tuple[str, ...]


def hotrg_ising_partition_function_torus(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
    max_bond_dim: int = 16,
    optimize: Any | None = None,
) -> HotrgResult:
    """Approximate log Z on a power-of-two torus using fixed-convention HOTRG sweeps."""

    rows, cols = _normalize_lattice_shape(lattice_shape)
    _validate_hotrg_shape(rows, cols)
    if max_bond_dim <= 0:
        raise ValueError("max_bond_dim must be positive.")

    beta_value = ising_critical_beta(coupling=coupling) if beta is None else float(beta)
    tensor = ising_site_tensor(beta=beta_value, coupling=coupling)

    current_rows = rows
    current_cols = cols
    normalization_log = 0.0
    steps: list[str] = []

    while current_rows > 2 or current_cols > 2:
        if current_cols > 2:
            tensor = _hotrg_horizontal_step(tensor=tensor, max_bond_dim=max_bond_dim)
            current_cols //= 2
            tensor, step_log = _normalize_tensor(
                tensor=tensor,
                num_tensors=current_rows * current_cols,
            )
            normalization_log += step_log
            steps.append("horizontal")

        if current_rows > 2:
            tensor = _hotrg_vertical_step(tensor=tensor, max_bond_dim=max_bond_dim)
            current_rows //= 2
            tensor, step_log = _normalize_tensor(
                tensor=tensor,
                num_tensors=current_rows * current_cols,
            )
            normalization_log += step_log
            steps.append("vertical")

    final_log = _exact_uniform_tensor_torus_log_partition(
        tensor=tensor,
        rows=current_rows,
        cols=current_cols,
        optimize=optimize,
    )

    return HotrgResult(
        log_value=normalization_log + final_log,
        beta=beta_value,
        lattice_shape=(rows, cols),
        max_bond_dim=max_bond_dim,
        final_lattice_shape=(current_rows, current_cols),
        final_tensor_shape=tensor.shape,
        normalization_log=normalization_log,
        steps=tuple(steps),
    )


def _hotrg_horizontal_step(tensor: Tensor4, max_bond_dim: int) -> Tensor4:
    """Block two neighboring tensors horizontally and truncate vertical fused legs."""

    left_dim, _, up_dim, down_dim = tensor.shape
    block = np.tensordot(tensor, tensor, axes=(1, 0))
    block = np.transpose(block, (0, 3, 1, 4, 2, 5))
    block = block.reshape(left_dim, left_dim, up_dim * up_dim, down_dim * down_dim)

    projector = _leading_isometry(
        unfolded=np.transpose(block, (2, 0, 1, 3)),
        max_bond_dim=max_bond_dim,
    )
    return np.einsum("lrUD,Ui,Dj->lrij", block, projector, projector)


def _hotrg_vertical_step(tensor: Tensor4, max_bond_dim: int) -> Tensor4:
    """Block two neighboring tensors vertically and truncate horizontal fused legs."""

    left_dim, right_dim, up_dim, _ = tensor.shape
    block = np.tensordot(tensor, tensor, axes=(3, 2))
    block = np.transpose(block, (0, 3, 1, 4, 2, 5))
    block = block.reshape(left_dim * left_dim, right_dim * right_dim, up_dim, up_dim)

    projector = _leading_isometry(
        unfolded=block,
        max_bond_dim=max_bond_dim,
    )
    return np.einsum("LRud,Li,Rj->ijud", block, projector, projector)


def _leading_isometry(unfolded: NDArray[np.float64], max_bond_dim: int) -> NDArray[np.float64]:
    """Return the leading left singular vectors of the first-leg unfolding."""

    matrix = unfolded.reshape(unfolded.shape[0], -1)
    basis, _, _ = np.linalg.svd(matrix, full_matrices=False)
    keep_dim = min(max_bond_dim, basis.shape[1])
    return basis[:, :keep_dim]


def _normalize_tensor(tensor: Tensor4, num_tensors: int) -> tuple[Tensor4, float]:
    """Rescale the coarse tensor and return the induced log contribution."""

    scale = float(np.max(np.abs(tensor)))
    if scale <= 0.0:
        raise ValueError("Encountered a zero tensor during HOTRG normalization.")
    return tensor / scale, num_tensors * math.log(scale)


def _exact_uniform_tensor_torus_log_partition(
    tensor: Tensor4,
    rows: int,
    cols: int,
    optimize: Any | None = None,
) -> float:
    """Exactly contract a small uniform tensor torus and return log Z safely."""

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

    optimizer = optimize if optimize is not None else ct.GreedyOptimizer()
    tree = ct.array_contract_tree(
        inputs=inputs,
        shapes=[tensor.shape for _ in arrays],
        optimize=optimizer,
    )
    mantissa, exponent_base10 = tree.contract(
        arrays,
        strip_exponent=True,
        check_zero=True,
    )
    return math.log(float(mantissa)) + float(exponent_base10) * math.log(10.0)


def _normalize_lattice_shape(lattice_shape: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(lattice_shape, int):
        if lattice_shape <= 0:
            raise ValueError("The lattice size must be positive.")
        return lattice_shape, lattice_shape

    rows, cols = lattice_shape
    if rows <= 0 or cols <= 0:
        raise ValueError("The lattice dimensions must be positive.")
    return rows, cols


def _validate_hotrg_shape(rows: int, cols: int) -> None:
    if rows < 2 or cols < 2:
        raise ValueError("HOTRG requires lattice dimensions of at least 2.")
    if rows & (rows - 1) or cols & (cols - 1):
        raise ValueError("This finite-size HOTRG implementation currently requires powers of two.")
