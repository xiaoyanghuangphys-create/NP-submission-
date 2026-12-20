"""Random-bond Ising model utilities and tensor-network contractions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cotengra as ct
import numpy as np
from numpy.typing import NDArray

from .boundary_mpo import BoundaryMpoResult, MPO
from .contraction import ContractedNetwork


Tensor4 = NDArray[np.float64]
BondArray = NDArray[np.int8]


@dataclass(slots=True)
class RbimInstance:
    """A fixed realization of the random-bond Ising model on an n x n torus."""

    horizontal_couplings: BondArray
    vertical_couplings: BondArray
    antiferromagnetic_probability: float
    seed: int

    @property
    def lattice_shape(self) -> tuple[int, int]:
        return self.horizontal_couplings.shape


@dataclass(slots=True)
class FixedPatternHotrgResult:
    """Container for a fixed-pattern, nonuniform HOTRG contraction."""

    log_value: float
    beta: float
    lattice_shape: tuple[int, int]
    max_bond_dim: int
    final_lattice_shape: tuple[int, int]
    normalization_log: float
    steps: tuple[str, ...]


@dataclass(slots=True)
class BoundaryMpoBondFlipResult:
    """Container for a BMPS estimate of a single horizontal bond-flip cost."""

    original_log_value: float
    flipped_log_value: float
    log_value_difference: float
    beta: float
    lattice_shape: tuple[int, int]
    max_bond_dim: int | None
    flipped_bond: tuple[str, int, int]
    original_coupling: int
    flipped_coupling: int
    original_normalization_log: float
    flipped_normalization_log: float
    original_mpo_bond_dimension: int
    flipped_mpo_bond_dimension: int


def nishimori_beta(antiferromagnetic_probability: float, coupling: float = 1.0) -> float:
    """Return beta on the Nishimori line for antiferromagnetic-bond probability ``p``."""

    if not (0.0 < antiferromagnetic_probability < 1.0):
        raise ValueError("The Nishimori condition requires p strictly between 0 and 1.")
    if coupling <= 0.0:
        raise ValueError("The coupling magnitude must be positive.")
    return 0.5 * math.log((1.0 - antiferromagnetic_probability) / antiferromagnetic_probability) / coupling


def sample_rbim_instance(
    lattice_shape: int | tuple[int, int],
    antiferromagnetic_probability: float,
    seed: int = 0,
) -> RbimInstance:
    """Sample a reproducible RBIM realization with ``p = P(J = -1)``."""

    rows, cols = _normalize_lattice_shape(lattice_shape)
    if not (0.0 <= antiferromagnetic_probability <= 1.0):
        raise ValueError("antiferromagnetic_probability must lie in [0, 1].")

    rng = np.random.default_rng(seed)
    horizontal = np.where(
        rng.random((rows, cols)) < antiferromagnetic_probability,
        -1,
        1,
    ).astype(np.int8)
    vertical = np.where(
        rng.random((rows, cols)) < antiferromagnetic_probability,
        -1,
        1,
    ).astype(np.int8)

    return RbimInstance(
        horizontal_couplings=horizontal,
        vertical_couplings=vertical,
        antiferromagnetic_probability=antiferromagnetic_probability,
        seed=seed,
    )


def flip_rbim_horizontal_bond(instance: RbimInstance, row: int, col: int) -> RbimInstance:
    """Return a copy of ``instance`` with one horizontal coupling sign-flipped."""

    rows, cols = instance.lattice_shape
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError("The horizontal bond index is outside the lattice.")

    horizontal = instance.horizontal_couplings.copy()
    vertical = instance.vertical_couplings.copy()
    horizontal[row, col] *= -1

    return RbimInstance(
        horizontal_couplings=horizontal,
        vertical_couplings=vertical,
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        seed=instance.seed,
    )


def rbim_site_tensor_row(
    instance: RbimInstance,
    beta: float,
    row: int,
    horizontal_row_couplings: BondArray | None = None,
    vertical_above_row_couplings: BondArray | None = None,
    vertical_row_couplings: BondArray | None = None,
) -> tuple[Tensor4, ...]:
    """Build rank-4 site tensors for one row of a fixed RBIM realization."""

    rows, cols = instance.lattice_shape
    if not (0 <= row < rows):
        raise ValueError("The row index is outside the lattice.")

    if horizontal_row_couplings is None:
        horizontal_row = instance.horizontal_couplings[row]
    else:
        horizontal_row = np.asarray(horizontal_row_couplings, dtype=np.int8)
        if horizontal_row.shape != (cols,):
            raise ValueError("horizontal_row_couplings must have shape (cols,).")

    if vertical_row_couplings is None:
        vertical_row = instance.vertical_couplings[row]
    else:
        vertical_row = np.asarray(vertical_row_couplings, dtype=np.int8)
        if vertical_row.shape != (cols,):
            raise ValueError("vertical_row_couplings must have shape (cols,).")

    above_row = (row - 1) % rows
    if vertical_above_row_couplings is None:
        vertical_above_row = instance.vertical_couplings[above_row]
    else:
        vertical_above_row = np.asarray(vertical_above_row_couplings, dtype=np.int8)
        if vertical_above_row.shape != (cols,):
            raise ValueError("vertical_above_row_couplings must have shape (cols,).")

    factor_lookup = _bond_factor_lookup(beta)
    horizontal_left: list[NDArray[np.float64]] = []
    horizontal_right: list[NDArray[np.float64]] = []
    vertical_above_down: list[NDArray[np.float64]] = []
    vertical_row_up: list[NDArray[np.float64]] = []

    for col in range(cols):
        left_factor, right_factor = factor_lookup[int(horizontal_row[col])]
        horizontal_left.append(left_factor)
        horizontal_right.append(right_factor)

        _, above_down_factor = factor_lookup[int(vertical_above_row[col])]
        row_up_factor, _ = factor_lookup[int(vertical_row[col])]
        vertical_above_down.append(above_down_factor)
        vertical_row_up.append(row_up_factor)

    row_tensors: list[Tensor4] = []
    for col in range(cols):
        tensor = np.einsum(
            "ls,sr,us,sd->lrud",
            horizontal_right[(col - 1) % cols],
            horizontal_left[col],
            vertical_above_down[col],
            vertical_row_up[col],
        )
        row_tensors.append(tensor)

    return tuple(row_tensors)


def rbim_site_tensors(instance: RbimInstance, beta: float) -> tuple[tuple[Tensor4, ...], ...]:
    """Build one rank-4 tensor per site for a fixed RBIM realization."""

    rows, cols = instance.lattice_shape
    factor_lookup = _bond_factor_lookup(beta)
    horizontal_left: list[list[NDArray[np.float64]]] = [[None] * cols for _ in range(rows)]  # type: ignore[list-item]
    horizontal_right: list[list[NDArray[np.float64]]] = [[None] * cols for _ in range(rows)]  # type: ignore[list-item]
    vertical_up: list[list[NDArray[np.float64]]] = [[None] * cols for _ in range(rows)]  # type: ignore[list-item]
    vertical_down: list[list[NDArray[np.float64]]] = [[None] * cols for _ in range(rows)]  # type: ignore[list-item]

    for row in range(rows):
        for col in range(cols):
            left_factor, right_factor = factor_lookup[int(instance.horizontal_couplings[row, col])]
            horizontal_left[row][col] = left_factor
            horizontal_right[row][col] = right_factor

            up_factor, down_factor = factor_lookup[int(instance.vertical_couplings[row, col])]
            vertical_up[row][col] = up_factor
            vertical_down[row][col] = down_factor

    site_tensors: list[list[Tensor4]] = []
    for row in range(rows):
        row_tensors: list[Tensor4] = []
        for col in range(cols):
            left_matrix = horizontal_right[row][(col - 1) % cols]
            right_matrix = horizontal_left[row][col]
            up_matrix = vertical_down[(row - 1) % rows][col]
            down_matrix = vertical_up[row][col]

            tensor = np.einsum(
                "ls,sr,us,sd->lrud",
                left_matrix,
                right_matrix,
                up_matrix,
                down_matrix,
            )
            row_tensors.append(tensor)
        site_tensors.append(row_tensors)

    return tuple(tuple(row) for row in site_tensors)


def exact_rbim_partition_function_torus(
    instance: RbimInstance,
    beta: float,
    optimize: Any | None = None,
) -> ContractedNetwork:
    """Exactly contract the RBIM torus for a fixed realization."""

    site_tensors = rbim_site_tensors(instance=instance, beta=beta)
    rows, cols = instance.lattice_shape
    arrays: list[Tensor4] = []
    inputs: list[tuple[tuple[str, int, int], ...]] = []
    for row in range(rows):
        for col in range(cols):
            left = ("h", row, (col - 1) % cols)
            right = ("h", row, col)
            up = ("v", (row - 1) % rows, col)
            down = ("v", row, col)
            arrays.append(site_tensors[row][col])
            inputs.append((left, right, up, down))

    optimizer = optimize if optimize is not None else ct.GreedyOptimizer()
    tree = ct.array_contract_tree(
        inputs=inputs,
        shapes=[tensor.shape for tensor in arrays],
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
        raise ValueError("Expected a positive partition function mantissa for the RBIM.")

    return ContractedNetwork(
        log_value=math.log(mantissa_value) + exponent_value * math.log(10.0),
        mantissa=mantissa_value,
        exponent_base10=exponent_value,
        scheme="exact_cotengra_rbib_site",
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        num_tensors=rows * cols,
        optimizer=type(optimizer).__name__,
        flops=float(stats["flops"]),
        max_tensor_elements=int(stats["size"]),
    )


def boundary_mpo_rbim_torus(
    instance: RbimInstance,
    beta: float,
    max_bond_dim: int | None = None,
) -> BoundaryMpoResult:
    """Contract a fixed RBIM realization by sequential boundary-MPO absorption."""

    site_tensors = rbim_site_tensors(instance=instance, beta=beta)
    row_mpos = tuple(MPO.from_periodic_ring(row) for row in site_tensors)
    boundary, normalization_log = row_mpos[0].normalize()
    for row_mpo in row_mpos[1:]:
        boundary = boundary.compose_with(row_mpo)
        if max_bond_dim is not None:
            boundary, step_log = boundary.compress_and_normalize(max_bond_dim=max_bond_dim)
        else:
            boundary, step_log = boundary.normalize()
        normalization_log += step_log

    return BoundaryMpoResult(
        log_value=normalization_log + boundary.trace_log_value(),
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        max_bond_dim=max_bond_dim,
        mpo_bond_dimension=boundary.max_bond_dimension,
        normalization_log=normalization_log,
    )


def boundary_mpo_rbim_horizontal_bond_flip_cost(
    instance: RbimInstance,
    beta: float,
    row: int,
    col: int,
    max_bond_dim: int | None = None,
) -> BoundaryMpoBondFlipResult:
    """Estimate ``log Z_flipped - log Z_original`` for one horizontal bond flip.

    The contraction reuses the shared boundary-MPO prefix before ``row`` and then
    branches into the original and flipped row MPOs.
    """

    rows, cols = instance.lattice_shape
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError("The horizontal bond index is outside the lattice.")

    original_coupling = int(instance.horizontal_couplings[row, col])
    flipped_instance = flip_rbim_horizontal_bond(instance=instance, row=row, col=col)
    flipped_coupling = int(flipped_instance.horizontal_couplings[row, col])

    original_site_tensors = rbim_site_tensors(instance=instance, beta=beta)
    flipped_site_tensors = rbim_site_tensors(instance=flipped_instance, beta=beta)
    original_row_mpos = tuple(MPO.from_periodic_ring(row_tensors) for row_tensors in original_site_tensors)
    flipped_row_mpo = MPO.from_periodic_ring(flipped_site_tensors[row])

    if row == 0:
        original_boundary, original_normalization_log = original_row_mpos[0].normalize()
        flipped_boundary, flipped_normalization_log = flipped_row_mpo.normalize()
    else:
        prefix_boundary, prefix_normalization_log = original_row_mpos[0].normalize()
        for row_mpo in original_row_mpos[1:row]:
            prefix_boundary, step_log = _absorb_row_mpo(
                boundary=prefix_boundary,
                row_mpo=row_mpo,
                max_bond_dim=max_bond_dim,
            )
            prefix_normalization_log += step_log

        original_boundary, step_log = _absorb_row_mpo(
            boundary=prefix_boundary.copy(),
            row_mpo=original_row_mpos[row],
            max_bond_dim=max_bond_dim,
        )
        original_normalization_log = prefix_normalization_log + step_log

        flipped_boundary, step_log = _absorb_row_mpo(
            boundary=prefix_boundary.copy(),
            row_mpo=flipped_row_mpo,
            max_bond_dim=max_bond_dim,
        )
        flipped_normalization_log = prefix_normalization_log + step_log

    for row_mpo in original_row_mpos[row + 1 :]:
        original_boundary, step_log = _absorb_row_mpo(
            boundary=original_boundary,
            row_mpo=row_mpo,
            max_bond_dim=max_bond_dim,
        )
        original_normalization_log += step_log

        flipped_boundary, step_log = _absorb_row_mpo(
            boundary=flipped_boundary,
            row_mpo=row_mpo,
            max_bond_dim=max_bond_dim,
        )
        flipped_normalization_log += step_log

    original_log_value = original_normalization_log + original_boundary.trace_log_value()
    flipped_log_value = flipped_normalization_log + flipped_boundary.trace_log_value()

    return BoundaryMpoBondFlipResult(
        original_log_value=original_log_value,
        flipped_log_value=flipped_log_value,
        log_value_difference=flipped_log_value - original_log_value,
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        max_bond_dim=max_bond_dim,
        flipped_bond=("horizontal", row, col),
        original_coupling=original_coupling,
        flipped_coupling=flipped_coupling,
        original_normalization_log=original_normalization_log,
        flipped_normalization_log=flipped_normalization_log,
        original_mpo_bond_dimension=original_boundary.max_bond_dimension,
        flipped_mpo_bond_dimension=flipped_boundary.max_bond_dimension,
    )


def fixed_pattern_hotrg_rbim_torus(
    instance: RbimInstance,
    beta: float,
    max_bond_dim: int,
    optimize: Any | None = None,
) -> FixedPatternHotrgResult:
    """Contract a fixed RBIM realization with a deterministic nonuniform HOTRG pattern."""

    rows, cols = instance.lattice_shape
    _validate_hotrg_shape(rows, cols)
    if max_bond_dim <= 0:
        raise ValueError("max_bond_dim must be positive.")

    current = [list(row) for row in rbim_site_tensors(instance=instance, beta=beta)]
    current_rows = rows
    current_cols = cols
    normalization_log = 0.0
    steps: list[str] = []

    while current_rows > 2 or current_cols > 2:
        if current_cols > 2:
            current = _horizontal_sweep(current=current, max_bond_dim=max_bond_dim)
            current_cols //= 2
            current, sweep_log = _normalize_tensor_grid(current)
            normalization_log += sweep_log
            steps.append("horizontal")

        if current_rows > 2:
            current = _vertical_sweep(current=current, max_bond_dim=max_bond_dim)
            current_rows //= 2
            current, sweep_log = _normalize_tensor_grid(current)
            normalization_log += sweep_log
            steps.append("vertical")

    final_log = _exact_tensor_grid_log_partition(
        tensor_grid=current,
        optimize=optimize,
    )
    return FixedPatternHotrgResult(
        log_value=normalization_log + final_log,
        beta=float(beta),
        lattice_shape=instance.lattice_shape,
        max_bond_dim=max_bond_dim,
        final_lattice_shape=(current_rows, current_cols),
        normalization_log=normalization_log,
        steps=tuple(steps),
    )


def exact_rbim_partition_function_torus_nishimori(
    instance: RbimInstance,
    coupling: float = 1.0,
    optimize: Any | None = None,
) -> ContractedNetwork:
    """Exactly contract a fixed RBIM realization with beta fixed by the Nishimori condition."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    return exact_rbim_partition_function_torus(instance=instance, beta=beta, optimize=optimize)


def boundary_mpo_rbim_torus_nishimori(
    instance: RbimInstance,
    coupling: float = 1.0,
    max_bond_dim: int | None = None,
) -> BoundaryMpoResult:
    """Contract a fixed RBIM realization on the Nishimori line with boundary MPOs."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    return boundary_mpo_rbim_torus(instance=instance, beta=beta, max_bond_dim=max_bond_dim)


def boundary_mpo_rbim_horizontal_bond_flip_cost_nishimori(
    instance: RbimInstance,
    row: int,
    col: int,
    coupling: float = 1.0,
    max_bond_dim: int | None = None,
) -> BoundaryMpoBondFlipResult:
    """Estimate a horizontal bond-flip cost on the Nishimori line."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    return boundary_mpo_rbim_horizontal_bond_flip_cost(
        instance=instance,
        beta=beta,
        row=row,
        col=col,
        max_bond_dim=max_bond_dim,
    )


def fixed_pattern_hotrg_rbim_torus_nishimori(
    instance: RbimInstance,
    coupling: float = 1.0,
    max_bond_dim: int = 16,
    optimize: Any | None = None,
) -> FixedPatternHotrgResult:
    """Contract a fixed RBIM realization on the Nishimori line with fixed-pattern HOTRG."""

    beta = nishimori_beta(
        antiferromagnetic_probability=instance.antiferromagnetic_probability,
        coupling=coupling,
    )
    return fixed_pattern_hotrg_rbim_torus(
        instance=instance,
        beta=beta,
        max_bond_dim=max_bond_dim,
        optimize=optimize,
    )


def _bond_factors(beta: float, coupling: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    spins = np.array([-1.0, 1.0], dtype=np.float64)
    bond = np.exp(beta * coupling * np.outer(spins, spins))
    left_singular_vectors, singular_values, right_singular_vectors_t = np.linalg.svd(bond, full_matrices=False)
    singular_square_root = np.diag(np.sqrt(singular_values))
    return left_singular_vectors @ singular_square_root, singular_square_root @ right_singular_vectors_t


def _bond_factor_lookup(beta: float) -> dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    return {-1: _bond_factors(beta=beta, coupling=-1), 1: _bond_factors(beta=beta, coupling=1)}


def _absorb_row_mpo(
    boundary: MPO,
    row_mpo: MPO,
    max_bond_dim: int | None,
) -> tuple[MPO, float]:
    boundary = boundary.compose_with(row_mpo)
    if max_bond_dim is not None:
        return boundary.compress_and_normalize(max_bond_dim=max_bond_dim)
    return boundary.normalize()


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
        raise ValueError("The HOTRG sweep requires lattice dimensions of at least 2.")
    if rows & (rows - 1) or cols & (cols - 1):
        raise ValueError("This fixed-pattern HOTRG implementation requires powers of two.")


def _horizontal_sweep(current: list[list[Tensor4]], max_bond_dim: int) -> list[list[Tensor4]]:
    rows = len(current)
    cols = len(current[0])
    blocked: list[list[Tensor4]] = []
    for row in range(rows):
        blocked_row: list[Tensor4] = []
        for col in range(0, cols, 2):
            blocked_row.append(_contract_horizontal_pair(current[row][col], current[row][col + 1]))
        blocked.append(blocked_row)

    coarse_cols = cols // 2
    down_projectors: list[list[NDArray[np.float64]]] = [[None] * coarse_cols for _ in range(rows)]  # type: ignore[list-item]
    for row in range(rows):
        next_row = (row + 1) % rows
        for col in range(coarse_cols):
            above = blocked[row][col]
            below = blocked[next_row][col]
            down_projectors[row][col] = _shared_projector_on_leg(
                first=above,
                first_axis=3,
                second=below,
                second_axis=2,
                max_bond_dim=max_bond_dim,
            )

    coarse: list[list[Tensor4]] = []
    for row in range(rows):
        coarse_row: list[Tensor4] = []
        for col in range(coarse_cols):
            up_projector = down_projectors[(row - 1) % rows][col]
            down_projector = down_projectors[row][col]
            coarse_row.append(np.einsum("lrUD,Ui,Dj->lrij", blocked[row][col], up_projector, down_projector))
        coarse.append(coarse_row)

    return coarse


def _vertical_sweep(current: list[list[Tensor4]], max_bond_dim: int) -> list[list[Tensor4]]:
    rows = len(current)
    cols = len(current[0])
    blocked: list[list[Tensor4]] = []
    for row in range(0, rows, 2):
        blocked_row: list[Tensor4] = []
        for col in range(cols):
            blocked_row.append(_contract_vertical_pair(current[row][col], current[row + 1][col]))
        blocked.append(blocked_row)

    coarse_rows = rows // 2
    right_projectors: list[list[NDArray[np.float64]]] = [[None] * cols for _ in range(coarse_rows)]  # type: ignore[list-item]
    for row in range(coarse_rows):
        for col in range(cols):
            next_col = (col + 1) % cols
            left_tensor = blocked[row][col]
            right_tensor = blocked[row][next_col]
            right_projectors[row][col] = _shared_projector_on_leg(
                first=left_tensor,
                first_axis=1,
                second=right_tensor,
                second_axis=0,
                max_bond_dim=max_bond_dim,
            )

    coarse: list[list[Tensor4]] = []
    for row in range(coarse_rows):
        coarse_row: list[Tensor4] = []
        for col in range(cols):
            left_projector = right_projectors[row][(col - 1) % cols]
            right_projector = right_projectors[row][col]
            coarse_row.append(np.einsum("LRud,Li,Rj->ijud", blocked[row][col], left_projector, right_projector))
        coarse.append(coarse_row)

    return coarse


def _contract_horizontal_pair(left_tensor: Tensor4, right_tensor: Tensor4) -> Tensor4:
    left_dim = left_tensor.shape[0]
    right_dim = right_tensor.shape[1]
    up_dim = left_tensor.shape[2] * right_tensor.shape[2]
    down_dim = left_tensor.shape[3] * right_tensor.shape[3]

    blocked = np.tensordot(left_tensor, right_tensor, axes=(1, 0))
    blocked = np.transpose(blocked, (0, 3, 1, 4, 2, 5))
    return blocked.reshape(left_dim, right_dim, up_dim, down_dim)


def _contract_vertical_pair(top_tensor: Tensor4, bottom_tensor: Tensor4) -> Tensor4:
    left_dim = top_tensor.shape[0] * bottom_tensor.shape[0]
    right_dim = top_tensor.shape[1] * bottom_tensor.shape[1]
    up_dim = top_tensor.shape[2]
    down_dim = bottom_tensor.shape[3]

    blocked = np.tensordot(top_tensor, bottom_tensor, axes=(3, 2))
    blocked = np.transpose(blocked, (0, 3, 1, 4, 2, 5))
    return blocked.reshape(left_dim, right_dim, up_dim, down_dim)


def _shared_projector_on_leg(
    first: Tensor4,
    first_axis: int,
    second: Tensor4,
    second_axis: int,
    max_bond_dim: int,
) -> NDArray[np.float64]:
    first_matrix = np.moveaxis(first, first_axis, 0).reshape(first.shape[first_axis], -1)
    second_matrix = np.moveaxis(second, second_axis, 0).reshape(second.shape[second_axis], -1)
    combined = np.concatenate((first_matrix, second_matrix), axis=1)
    basis, _, _ = np.linalg.svd(combined, full_matrices=False)
    keep_dim = min(max_bond_dim, basis.shape[1])
    return basis[:, :keep_dim]


def _normalize_tensor_grid(grid: list[list[Tensor4]]) -> tuple[list[list[Tensor4]], float]:
    normalized: list[list[Tensor4]] = []
    log_scale = 0.0
    for row in grid:
        normalized_row: list[Tensor4] = []
        for tensor in row:
            scale = float(np.max(np.abs(tensor)))
            if scale <= 0.0:
                raise ValueError("Encountered a zero tensor during HOTRG normalization.")
            normalized_row.append(tensor / scale)
            log_scale += math.log(scale)
        normalized.append(normalized_row)
    return normalized, log_scale


def _exact_tensor_grid_log_partition(
    tensor_grid: list[list[Tensor4]],
    optimize: Any | None = None,
) -> float:
    rows = len(tensor_grid)
    cols = len(tensor_grid[0])
    arrays: list[Tensor4] = []
    inputs: list[tuple[tuple[str, int, int], ...]] = []
    for row in range(rows):
        for col in range(cols):
            left = ("h", row, (col - 1) % cols)
            right = ("h", row, col)
            up = ("v", (row - 1) % rows, col)
            down = ("v", row, col)
            arrays.append(tensor_grid[row][col])
            inputs.append((left, right, up, down))

    optimizer = optimize if optimize is not None else ct.GreedyOptimizer()
    tree = ct.array_contract_tree(
        inputs=inputs,
        shapes=[tensor.shape for tensor in arrays],
        optimize=optimizer,
    )
    mantissa, exponent_base10 = tree.contract(
        arrays,
        strip_exponent=True,
        check_zero=True,
    )
    mantissa_value = float(mantissa)
    if mantissa_value == 0.0:
        raise ValueError("Encountered a zero final scalar while contracting the coarse tensor grid.")
    # Truncation can introduce an overall negative sign even though the physical partition
    # function is positive; use the magnitude to keep the approximate log Z well defined.
    return math.log(abs(mantissa_value)) + float(exponent_base10) * math.log(10.0)
