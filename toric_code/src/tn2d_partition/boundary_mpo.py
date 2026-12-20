"""Boundary-MPO utilities for finite torus contractions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .contraction import ising_critical_beta, ising_site_tensor


Tensor4 = NDArray[np.float64]


@dataclass(slots=True)
class BoundaryMpoResult:
    """Container for a boundary-MPO ladder contraction."""

    log_value: float
    beta: float
    lattice_shape: tuple[int, int]
    max_bond_dim: int | None
    mpo_bond_dimension: int
    normalization_log: float


@dataclass(slots=True)
class MPO:
    """Open-boundary MPO with local tensors of shape (left, right, phys_in, phys_out)."""

    tensors: tuple[Tensor4, ...]

    def __post_init__(self) -> None:
        converted = tuple(np.asarray(tensor, dtype=np.float64) for tensor in self.tensors)
        if not converted:
            raise ValueError("An MPO must contain at least one local tensor.")
        for tensor in converted:
            if tensor.ndim != 4:
                raise ValueError("Each MPO tensor must have shape (left, right, phys_in, phys_out).")
        if converted[0].shape[0] != 1 or converted[-1].shape[1] != 1:
            raise ValueError("This MPO class stores open-boundary MPOs with scalar edges.")
        for left_tensor, right_tensor in zip(converted, converted[1:]):
            if left_tensor.shape[1] != right_tensor.shape[0]:
                raise ValueError("Adjacent MPO tensors have incompatible bond dimensions.")
        self.tensors = converted

    @property
    def length(self) -> int:
        return len(self.tensors)

    @property
    def bond_dimensions(self) -> tuple[int, ...]:
        dims = [self.tensors[0].shape[0]]
        dims.extend(tensor.shape[1] for tensor in self.tensors)
        return tuple(dims)

    @property
    def max_bond_dimension(self) -> int:
        return max(max(tensor.shape[0], tensor.shape[1]) for tensor in self.tensors)

    def copy(self) -> MPO:
        return MPO(tuple(tensor.copy() for tensor in self.tensors))

    def normalize(self) -> tuple[MPO, float]:
        """Left-canonicalize the MPO, then rescale only the final tensor."""

        normalized_tensors = [tensor.copy() for tensor in self.left_canonicalize_qr().tensors]
        scale = float(np.max(np.abs(normalized_tensors[-1])))
        if scale <= 0.0:
            raise ValueError("Encountered a zero final tensor while normalizing the MPO.")

        normalized_tensors[-1] /= scale
        return MPO(tuple(normalized_tensors)), math.log(scale)

    @classmethod
    def from_periodic_ring(cls, ring_tensors: Sequence[Tensor4]) -> MPO:
        """Open a periodic MPO at one seam and absorb the seam into OBC bonds."""

        periodic = tuple(np.asarray(tensor, dtype=np.float64) for tensor in ring_tensors)
        if not periodic:
            raise ValueError("Need at least one periodic tensor to build an MPO.")

        seam_dim = periodic[0].shape[0]
        if periodic[-1].shape[1] != seam_dim:
            raise ValueError("The periodic ring does not close on the chosen seam.")

        for left_tensor, right_tensor in zip(periodic, periodic[1:]):
            if left_tensor.shape[1] != right_tensor.shape[0]:
                raise ValueError("Periodic MPO tensors have incompatible neighboring bonds.")
            if left_tensor.shape[2:] != right_tensor.shape[2:]:
                raise ValueError("All periodic MPO tensors must share the same physical dimensions.")

        opened: list[Tensor4] = []
        for site, tensor in enumerate(periodic):
            left_dim, right_dim, phys_in, phys_out = tensor.shape

            if site == 0:
                current = np.zeros((1, seam_dim * right_dim, phys_in, phys_out), dtype=np.float64)
                for seam_index in range(seam_dim):
                    start = seam_index * right_dim
                    current[0, start : start + right_dim, :, :] = tensor[seam_index, :, :, :]
            elif site == len(periodic) - 1:
                current = np.zeros((seam_dim * left_dim, 1, phys_in, phys_out), dtype=np.float64)
                for seam_index in range(seam_dim):
                    start = seam_index * left_dim
                    current[start : start + left_dim, 0, :, :] = tensor[:, seam_index, :, :]
            else:
                current = np.zeros(
                    (seam_dim * left_dim, seam_dim * right_dim, phys_in, phys_out),
                    dtype=np.float64,
                )
                for seam_index in range(seam_dim):
                    left_start = seam_index * left_dim
                    right_start = seam_index * right_dim
                    current[
                        left_start : left_start + left_dim,
                        right_start : right_start + right_dim,
                        :,
                        :,
                    ] = tensor

            opened.append(current)

        return cls(tuple(opened))

    def compose_with(self, next_mpo: MPO) -> MPO:
        """Return the MPO formed by applying ``next_mpo`` after ``self``."""

        if self.length != next_mpo.length:
            raise ValueError("Can only compose MPOs of the same length.")

        product_tensors: list[Tensor4] = []
        for current_tensor, next_tensor in zip(self.tensors, next_mpo.tensors):
            if current_tensor.shape[3] != next_tensor.shape[2]:
                raise ValueError("The MPO physical output/input dimensions do not match.")

            left_dim = current_tensor.shape[0] * next_tensor.shape[0]
            right_dim = current_tensor.shape[1] * next_tensor.shape[1]
            phys_in = current_tensor.shape[2]
            phys_out = next_tensor.shape[3]

            combined = np.einsum(
                "abim,cdmj->acbdij",
                current_tensor,
                next_tensor,
            ).reshape(left_dim, right_dim, phys_in, phys_out)
            product_tensors.append(combined)

        return MPO(tuple(product_tensors))

    def left_canonicalize_qr(self) -> MPO:
        """Bring the MPO into left-canonical form with a QR sweep."""

        canonical = [tensor.copy() for tensor in self.tensors]
        for site in range(len(canonical) - 1):
            tensor = canonical[site]
            left_dim, right_dim, phys_in, phys_out = tensor.shape
            matrix = np.transpose(tensor, (0, 2, 3, 1)).reshape(left_dim * phys_in * phys_out, right_dim)
            q_factor, r_factor = np.linalg.qr(matrix, mode="reduced")
            new_right_dim = q_factor.shape[1]
            canonical[site] = np.transpose(
                q_factor.reshape(left_dim, phys_in, phys_out, new_right_dim),
                (0, 3, 1, 2),
            )
            canonical[site + 1] = np.einsum("ab,bcuv->acuv", r_factor, canonical[site + 1])

        return MPO(tuple(canonical))

    def compress(self, max_bond_dim: int) -> MPO:
        """Compress the MPO by QR left-canonicalization and right-to-left SVD truncation."""

        compressed, _ = self._compress(max_bond_dim=max_bond_dim, normalize_final_scalar=False)
        return compressed

    def compress_and_normalize(self, max_bond_dim: int) -> tuple[MPO, float]:
        """Compress the MPO and extract the final scalar from the SVD sweep."""

        return self._compress(max_bond_dim=max_bond_dim, normalize_final_scalar=True)

    def _compress(self, max_bond_dim: int, normalize_final_scalar: bool) -> tuple[MPO, float]:
        """Compress with a right-to-left SVD sweep, optionally collecting its scalar."""

        if max_bond_dim <= 0:
            raise ValueError("max_bond_dim must be positive.")

        compressed = [tensor.copy() for tensor in self.left_canonicalize_qr().tensors]
        log_scale = 0.0
        for site in range(len(compressed) - 1, -1, -1):
            tensor = compressed[site]
            left_dim, right_dim, phys_in, phys_out = tensor.shape
            matrix = np.transpose(tensor, (0, 2, 3, 1)).reshape(
                left_dim,
                phys_in * phys_out * right_dim,
            )
            u_factor, singular_values, vh_factor = np.linalg.svd(matrix, full_matrices=False)

            keep_dim = min(max_bond_dim, singular_values.size)
            u_factor = u_factor[:, :keep_dim]
            singular_values = singular_values[:keep_dim]
            vh_factor = vh_factor[:keep_dim, :]

            compressed[site] = np.transpose(
                vh_factor.reshape(keep_dim, phys_in, phys_out, right_dim),
                (0, 3, 1, 2),
            )
            transfer = u_factor * singular_values[np.newaxis, :]
            if site > 0:
                compressed[site - 1] = np.einsum("abuv,bc->acuv", compressed[site - 1], transfer)
            else:
                final_scalar = float(transfer[0, 0])
                if normalize_final_scalar:
                    scale = abs(final_scalar)
                    if scale <= 0.0:
                        raise ValueError("Encountered a zero final scalar while compressing the MPO.")
                    compressed[site] *= final_scalar / scale
                    log_scale += math.log(scale)
                else:
                    compressed[site] *= final_scalar

        return MPO(tuple(compressed)), log_scale

    def trace_log_value(self) -> float:
        """Trace the physical legs and contract the open MPO to a scalar in log form."""

        environment = np.ones(1, dtype=np.float64)
        log_scale = 0.0
        for tensor in self.tensors:
            traced = np.einsum("abii->ab", tensor)
            environment = np.einsum("a,ab->b", environment, traced)
            scale = float(np.max(np.abs(environment)))
            if scale <= 0.0:
                raise ValueError("Encountered a zero environment while tracing the MPO.")
            environment /= scale
            log_scale += math.log(scale)

        final_value = float(environment[0])
        if final_value <= 0.0:
            raise ValueError("Expected a positive scalar when tracing the boundary MPO.")
        return math.log(final_value) + log_scale


def boundary_mpo_two_layer_ising_ladder(
    length: int,
    beta: float | None = None,
    coupling: float = 1.0,
    max_bond_dim: int | None = None,
) -> BoundaryMpoResult:
    """Contract a 2 x length Ising torus using the boundary-MPO ladder construction."""

    if length <= 0:
        raise ValueError("The ladder length must be positive.")

    return boundary_mpo_ising_torus(
        lattice_shape=(2, length),
        beta=beta,
        coupling=coupling,
        max_bond_dim=max_bond_dim,
    )


def boundary_mpo_ising_torus(
    lattice_shape: int | tuple[int, int],
    beta: float | None = None,
    coupling: float = 1.0,
    max_bond_dim: int | None = None,
) -> BoundaryMpoResult:
    """Contract a uniform Ising torus by sequential row-MPO absorption and compression."""

    if isinstance(lattice_shape, int):
        rows = lattice_shape
        cols = lattice_shape
    else:
        rows, cols = lattice_shape

    if rows <= 0 or cols <= 0:
        raise ValueError("The torus dimensions must be positive.")

    beta_value = ising_critical_beta(coupling=coupling) if beta is None else float(beta)
    site_tensor = ising_site_tensor(beta=beta_value, coupling=coupling)
    row_mpo = MPO.from_periodic_ring(tuple(site_tensor.copy() for _ in range(cols)))

    boundary, normalization_log = row_mpo.normalize()
    for _ in range(1, rows):
        boundary = boundary.compose_with(row_mpo)
        if max_bond_dim is not None:
            boundary, step_log = boundary.compress_and_normalize(max_bond_dim=max_bond_dim)
        else:
            boundary, step_log = boundary.normalize()
        normalization_log += step_log

    return BoundaryMpoResult(
        log_value=normalization_log + boundary.trace_log_value(),
        beta=beta_value,
        lattice_shape=(rows, cols),
        max_bond_dim=max_bond_dim,
        mpo_bond_dimension=boundary.max_bond_dimension,
        normalization_log=normalization_log,
    )
