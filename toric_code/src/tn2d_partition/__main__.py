"""Command-line entry point for exact Ising torus partition functions."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from time import perf_counter

from .contraction import (
    brute_force_log_ising_partition_function_torus,
    exact_ising_partition_function_torus,
)
from .hotrg import hotrg_ising_partition_function_torus


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for the Ising partition-function demo."""

    parser = argparse.ArgumentParser(
        description=(
            "Compute log Z for the 2D Ising model on an n x n torus using "
            "cotengra tensor-network contraction and brute-force summation."
        )
    )
    parser.add_argument("n", type=int, help="Linear lattice size for the n x n torus.")
    parser.add_argument("beta", type=float, help="Inverse temperature beta.")
    parser.add_argument(
        "--method",
        choices=("compare", "hotrg"),
        default="compare",
        help="Run exact+bruteforce comparison or HOTRG only.",
    )
    parser.add_argument(
        "--chi",
        type=int,
        default=16,
        help="Maximum retained bond dimension for HOTRG.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the exact tensor-network and brute-force log Z calculations."""

    parser = build_parser()
    args = parser.parse_args(argv)

    print(f"n = {args.n}")
    print(f"beta = {args.beta:.15f}")

    if args.method == "hotrg":
        start = perf_counter()
        hotrg = hotrg_ising_partition_function_torus(
            args.n,
            beta=args.beta,
            max_bond_dim=args.chi,
        )
        hotrg_seconds = perf_counter() - start

        print(f"logZ_hotrg = {hotrg.log_value:.15f}")
        print(f"time_hotrg_seconds = {hotrg_seconds:.6f}")
        print(f"hotrg_steps = {hotrg.steps}")
        print(f"hotrg_final_lattice_shape = {hotrg.final_lattice_shape}")
        return 0

    start = perf_counter()
    exact = exact_ising_partition_function_torus(args.n, beta=args.beta)
    tensor_network_seconds = perf_counter() - start

    start = perf_counter()
    brute_force_log = brute_force_log_ising_partition_function_torus(args.n, beta=args.beta)
    brute_force_seconds = perf_counter() - start

    print(f"logZ_tensor_network = {exact.log_value:.15f}")
    print(f"time_tensor_network_seconds = {tensor_network_seconds:.6f}")
    print(f"logZ_bruteforce = {brute_force_log:.15f}")
    print(f"time_bruteforce_seconds = {brute_force_seconds:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
