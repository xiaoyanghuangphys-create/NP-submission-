"""Evaluate the toric-code observables on simulated or supplied disorder samples.

This review driver calls the original low-temperature Pfaffian functions. It
preserves sample order, checks bounds and never replaces a failing realization.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import estimate_connected_x_by_distance_low_T as low
from estimate_toric_code_success_exact import (
    errors_to_rbim_instance, nishimori_beta, sample_error_chain,
)

FIELDS = ["L", "p", "nsamples", "seed"]


def read_cases(path):
    """Yield (size, probability, number of samples, seed, fixed arrays)."""
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            h, v = data["horizontal"], data["vertical"]
            p = float(data["p"].item())
        if h.ndim != 3 or h.shape != v.shape or h.shape[1] != h.shape[2]:
            raise ValueError("Expected two error arrays of shape (N, L, L).")
        if not all(np.isin(a, [0, 1]).all() for a in (h, v)):
            raise ValueError("Errors must be binary.")
        yield h.shape[1], p, h.shape[0], None, (h.astype(bool), v.astype(bool))
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != FIELDS:
                raise ValueError(f"Expected columns {FIELDS}.")
            for row in rows:
                yield (int(row["L"]), float(row["p"]), int(row["nsamples"]),
                       int(row["seed"]), None)


def compute(size, p, count, seed, fixed, strings_only):
    beta = nishimori_beta(p)
    rng = np.random.default_rng(seed) if fixed is None else None
    d = np.arange(1, size // 2 + 1)
    gx, hx = np.empty(count), np.empty(count)
    if not strings_only:
        xe = np.empty(count)
        xf = np.empty((count, d.size))
        xx = np.empty_like(xf)
    for i in range(count):
        h, v = (sample_error_chain(size, p, rng) if fixed is None
                else (fixed[0][i], fixed[1][i]))
        instance = errors_to_rbim_instance(h, v, p, i)
        try:
            if strings_only:
                log_z = low.pfaffian_log_z_from_flips(instance, beta, use_direct=True)
                for length, logs in ((size, gx), (size // 2, hx)):
                    val = low.pfaffian_log_z_from_flips(
                        instance, beta, vertical_cols=tuple(range(length)), use_direct=True)
                    logs[i] = 0.5 * (val - log_z)
                    if not np.isfinite(logs[i]) or abs(logs[i]) > beta * length + 1e-7:
                        raise ArithmeticError("String log ratio failed its physical bound.")
            else:
                ratios = low.compute_sample_log_ratios(
                    instance, beta, d, compute_line_defects=True,
                    use_direct=True, row_schur_failure_mode="raise")
                ok, why = low.validate_sample_log_ratios(ratios, size, beta, True, 1e-7)
                if not ok:
                    raise ArithmeticError(why)
                gx[i], hx[i] = ratios.log_x_gamma, ratios.log_x_halfgamma
                xe[i], xf[i], xx[i] = np.exp(ratios.log_x_e), np.exp(ratios.log_x_f), np.exp(ratios.log_xx)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ArithmeticError(f"Failed at sample {i+1} (L={size}, p={p}, seed={seed}). "
                                  "No sample was replaced.") from exc
        if (i+1) % 100 == 0:
            print(f"Calculated {i+1} of {count} samples", flush=True)
    g, half = np.exp(gx), np.exp(hx)
    data = dict(x_gamma_samples=g, x_halfgamma_samples=half,
                log_x_gamma_samples=gx, log_x_halfgamma_samples=hx)
    if strings_only:
        rows = [dict(mean_x_gamma=g.mean(), stderr_x_gamma=g.std(ddof=1) / np.sqrt(count),
                     mean_x_halfgamma=half.mean(), stderr_x_halfgamma=half.std(ddof=1) / np.sqrt(count))]
    else:
        data.update(distances=d, x_e_samples=xe, x_f_samples=xf, xx_samples=xx)
        rows = low.summarize(d, xe, xf, xx, g, gx, half, hx)
        for row in rows:
            row["chord"] = (size / math.pi) * math.sin(math.pi * row["distance"] / size)
    return data, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Parameter CSV or binary-error NPZ")
    ap.add_argument("out", type=Path, help="A new output directory")
    ap.add_argument("--plan", action="store_true", help="Validate input and exit")
    ap.add_argument("--row", type=int, help="Select one row (1-based, excluding header)")
    ap.add_argument("--samples", type=int, help="Override number of draws in a CSV")
    ap.add_argument("--strings-only", action="store_true", help="Calculate just the two string observables")
    ap.add_argument("--compiled", action="store_true",
                    help="Use the native PFAPACK library for direct, full-matrix contractions")
    args = ap.parse_args()
    cases = list(enumerate(read_cases(args.input), 1))
    if args.row is not None:
        cases = [case for case in cases if case[0] == args.row]
    if not cases:
        ap.error("No matching input.")
    jobs = []
    for index, (size, p, count, seed, fixed) in cases:
        if args.samples is not None:
            if fixed is not None:
                ap.error("--samples applies only to CSV files")
            count = args.samples
        if size < 4 or size % 2 or not 0 < p < 0.5 or count < 2 or (seed is not None and seed < 0):
            ap.error(f"Invalid row {index}. Use even L >= 4, 0 < p < 0.5, N >= 2 and seed >= 0.")
        jobs.append((index, size, p, count, seed, fixed))
    print(f"{len(jobs)} parameter sets, {sum(j[3] for j in jobs)} disorder samples", flush=True)
    if args.plan:
        return
    if args.compiled:
        # Limit this optional backend selection to this command's process.
        from pfapack.ctypes import pfaffian
        import tn2d_partition.rbim_pfaffian_lowT as backend
        backend._pfaffian = pfaffian
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for index, size, p, count, seed, fixed in jobs:
            raw, rows = compute(size, p, count, seed, fixed, args.strings_only)
            meta = dict(point=index, L=size, p=p, nsamples=count,
                        seed="fixed" if seed is None else str(seed))
            np.savez_compressed(args.out / f"point_{index:03d}.npz", **meta, **raw)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(meta) + list(rows[0]))
                writer.writeheader()
            writer.writerows({**meta, **row} for row in rows)
            stream.flush()
            print(f"Row {index}, L={size}, p={p:g}, logical={rows[0]['mean_x_gamma']:.8f}, "
                  f"open={rows[0]['mean_x_halfgamma']:.8f}", flush=True)
    print(f"Saved {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
