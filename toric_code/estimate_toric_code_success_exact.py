"""Estimate toric-code maximum-likelihood success probability with exact RBIMs.

For each sampled bit-flip error chain, we build the corresponding RBIM bond
configuration and the three configurations obtained by adding noncontractible
dual loops. The maximum-likelihood decoder success probability for that
syndrome is

    max(Z00, Z10, Z01, Z11) / (Z00 + Z10 + Z01 + Z11).

The four partition functions are evaluated by exact cotengra contraction of the
same tensor network used elsewhere in this project. The contraction tree is
constructed once and reused because all sectors have identical tensor shapes.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from time import perf_counter

import cotengra as ct
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tn2d_partition import RbimInstance, nishimori_beta, rbim_site_tensors  # noqa: E402


DEFAULT_LATTICE_SIZE = 8
DEFAULT_FLIP_PROBABILITY = 0.05
DEFAULT_SAMPLES = 100
DEFAULT_SEED = 0
DEFAULT_OUTPUT_CSV = Path("toric_code_success_exact_L8_p0p05.csv")


class ExactRbimLogZ:
    """Reusable exact cotengra contraction for fixed lattice size."""

    def __init__(self, lattice_size: int) -> None:
        if lattice_size <= 0:
            raise ValueError("lattice_size must be positive.")

        self.lattice_size = lattice_size
        self.inputs = self._build_inputs(lattice_size)
        shapes = [(2, 2, 2, 2)] * (lattice_size * lattice_size)
        self.tree = ct.array_contract_tree(
            inputs=self.inputs,
            shapes=shapes,
            optimize=ct.GreedyOptimizer(),
        )
        self.stats = self.tree.contract_stats()

    @staticmethod
    def _build_inputs(lattice_size: int) -> list[tuple[tuple[str, int, int], ...]]:
        inputs: list[tuple[tuple[str, int, int], ...]] = []
        for row in range(lattice_size):
            for col in range(lattice_size):
                left = ("h", row, (col - 1) % lattice_size)
                right = ("h", row, col)
                up = ("v", (row - 1) % lattice_size, col)
                down = ("v", row, col)
                inputs.append((left, right, up, down))
        return inputs

    def log_z(self, instance: RbimInstance, beta: float) -> float:
        """Return exact log Z for one RBIM instance."""

        site_tensors = rbim_site_tensors(instance=instance, beta=beta)
        arrays = [tensor for row in site_tensors for tensor in row]
        mantissa, exponent_base10 = self.tree.contract(
            arrays,
            strip_exponent=True,
            check_zero=True,
        )
        mantissa_value = float(mantissa)
        if mantissa_value <= 0.0:
            raise ValueError("Expected a positive RBIM partition function.")
        return math.log(mantissa_value) + float(exponent_base10) * math.log(10.0)


def sample_error_chain(
    lattice_size: int,
    flip_probability: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample independent bit flips on horizontal and vertical qubits."""

    horizontal_errors = rng.random((lattice_size, lattice_size)) < flip_probability
    vertical_errors = rng.random((lattice_size, lattice_size)) < flip_probability
    return horizontal_errors, vertical_errors


def apply_sector_loop(
    horizontal_errors: np.ndarray,
    vertical_errors: np.ndarray,
    sector: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Add one of the four noncontractible dual-loop sectors."""

    horizontal = horizontal_errors.copy()
    vertical = vertical_errors.copy()

    if sector not in {"00", "10", "01", "11"}:
        raise ValueError(f"Unknown sector {sector!r}.")

    if sector[0] == "1":
        vertical[0, :] ^= True
    if sector[1] == "1":
        horizontal[:, 0] ^= True

    return horizontal, vertical


def errors_to_rbim_instance(
    horizontal_errors: np.ndarray,
    vertical_errors: np.ndarray,
    flip_probability: float,
    seed: int,
) -> RbimInstance:
    """Convert edge-error booleans to RBIM +/-1 couplings."""

    horizontal_couplings = np.where(horizontal_errors, -1, 1).astype(np.int8)
    vertical_couplings = np.where(vertical_errors, -1, 1).astype(np.int8)
    return RbimInstance(
        horizontal_couplings=horizontal_couplings,
        vertical_couplings=vertical_couplings,
        antiferromagnetic_probability=flip_probability,
        seed=seed,
    )


def logsumexp(values: list[float]) -> float:
    """Stable log(sum(exp(values)))."""

    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def sector_log_zs(
    contractor: ExactRbimLogZ,
    horizontal_errors: np.ndarray,
    vertical_errors: np.ndarray,
    flip_probability: float,
    beta: float,
    sample_index: int,
) -> dict[str, float]:
    """Compute exact log Z for all four homology sectors."""

    log_zs: dict[str, float] = {}
    for sector in ("00", "10", "01", "11"):
        sector_horizontal, sector_vertical = apply_sector_loop(
            horizontal_errors=horizontal_errors,
            vertical_errors=vertical_errors,
            sector=sector,
        )
        instance = errors_to_rbim_instance(
            horizontal_errors=sector_horizontal,
            vertical_errors=sector_vertical,
            flip_probability=flip_probability,
            seed=sample_index,
        )
        log_zs[sector] = contractor.log_z(instance=instance, beta=beta)
    return log_zs


def success_probability_from_log_zs(log_zs: dict[str, float]) -> float:
    """Return max(Z_sector) / sum_sector Z_sector."""

    values = list(log_zs.values())
    return math.exp(max(values) - logsumexp(values))


def estimate_success_probability(
    lattice_size: int,
    flip_probability: float,
    samples: int,
    seed: int,
    output_csv: Path,
    verbose: bool = True,
) -> float:
    """Run the exact-RBIM Monte Carlo estimator and save per-sample data."""

    if not (0.0 < flip_probability < 1.0):
        raise ValueError("flip_probability must lie strictly between 0 and 1.")
    if samples <= 0:
        raise ValueError("samples must be positive.")

    rng = np.random.default_rng(seed)
    beta = nishimori_beta(flip_probability)
    contractor = ExactRbimLogZ(lattice_size=lattice_size)

    if verbose:
        print(f"lattice_size = {lattice_size}")
        print(f"physical_qubits = {2 * lattice_size * lattice_size}")
        print(f"bit_flip_probability = {flip_probability:.8f}")
        print(f"beta = {beta:.15f}")
        print(f"samples = {samples}")
        print(f"cotengra_flops_estimate = {float(contractor.stats['flops']):.6g}")
        print(f"cotengra_max_tensor_elements = {int(contractor.stats['size'])}")

    running_sum = 0.0
    start = perf_counter()

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sample",
                "afm_bonds_00",
                "logZ_00",
                "logZ_10",
                "logZ_01",
                "logZ_11",
                "winning_sector",
                "success_probability",
                "running_average_success",
            ],
        )
        writer.writeheader()

        for sample_index in range(samples):
            horizontal_errors, vertical_errors = sample_error_chain(
                lattice_size=lattice_size,
                flip_probability=flip_probability,
                rng=rng,
            )
            log_zs = sector_log_zs(
                contractor=contractor,
                horizontal_errors=horizontal_errors,
                vertical_errors=vertical_errors,
                flip_probability=flip_probability,
                beta=beta,
                sample_index=sample_index,
            )
            success_probability = success_probability_from_log_zs(log_zs)
            running_sum += success_probability
            running_average = running_sum / (sample_index + 1)
            winning_sector = max(log_zs, key=log_zs.__getitem__)
            afm_bonds_00 = int(np.count_nonzero(horizontal_errors) + np.count_nonzero(vertical_errors))

            writer.writerow(
                {
                    "sample": sample_index,
                    "afm_bonds_00": afm_bonds_00,
                    "logZ_00": f"{log_zs['00']:.15f}",
                    "logZ_10": f"{log_zs['10']:.15f}",
                    "logZ_01": f"{log_zs['01']:.15f}",
                    "logZ_11": f"{log_zs['11']:.15f}",
                    "winning_sector": winning_sector,
                    "success_probability": f"{success_probability:.15f}",
                    "running_average_success": f"{running_average:.15f}",
                },
            )

            elapsed = perf_counter() - start
            if verbose:
                print(
                    f"sample {sample_index + 1:4d}/{samples}: "
                    f"success = {success_probability:.8f}, "
                    f"running_average = {running_average:.8f}, "
                    f"winner = {winning_sector}, "
                    f"elapsed_seconds = {elapsed:.2f}",
                    flush=True,
                )

    return running_sum / samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate toric-code maximum-likelihood success probability by exact "
            "cotengra contraction of four RBIM sectors per sample."
        ),
    )
    parser.add_argument("--size", type=int, default=DEFAULT_LATTICE_SIZE)
    parser.add_argument("--p", type=float, default=DEFAULT_FLIP_PROBABILITY)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--quiet", action="store_true", help="Suppress per-sample progress output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start = perf_counter()
    success = estimate_success_probability(
        lattice_size=args.size,
        flip_probability=args.p,
        samples=args.samples,
        seed=args.seed,
        output_csv=args.output,
        verbose=not args.quiet,
    )
    elapsed = perf_counter() - start
    print(f"average_success_probability = {success:.15f}")
    print(f"average_failure_probability = {1.0 - success:.15f}")
    print(f"time_seconds = {elapsed:.6f}")
    print(f"saved_samples = {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
