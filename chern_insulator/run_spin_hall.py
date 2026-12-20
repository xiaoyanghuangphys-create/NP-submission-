"""Run one or more parameter rows with the unmodified CP-fermion estimator."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ["lx", "ly", "p", "nsample", "seed"]
SUMMARY = FIELDS + ["real", "imag", "phase_rad", "C", "C_stderr"]


def parameters(path):
    with path.open(encoding="utf-8", newline="") as stream:
        table = csv.DictReader(stream)
        if table.fieldnames != FIELDS:
            raise ValueError(f"Expected columns {FIELDS}")
        rows = []
        for i, row in enumerate(table, 2):
            lx, ly = int(row["lx"]), int(row["ly"])
            p, count, seed = float(row["p"]), int(row["nsample"]), int(row["seed"])
            if (lx <= 0 or lx % 10 or ly <= 0 or ly % 15 or not 0 <= p < 1
                    or count < 2 or seed < 0):
                raise ValueError(f"Invalid geometry, rate, count or seed at line {i}")
            rows.append((lx, ly, p, count, seed))
        if not rows:
            raise ValueError("No input rows")
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="CSV with lx,ly,p,nsample,seed")
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--plan", action="store_true", help="Check inputs without running simulations")
    args = parser.parse_args()
    rows = parameters(args.table)
    print(f"{len(rows)} parameter sets, {sum(row[3] for row in rows)} trajectories", flush=True)
    if args.plan:
        return
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / "summary.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(SUMMARY)
        for i, (lx, ly, p, count, seed) in enumerate(rows, 1):
            output = args.out / f"point_{i:02d}.npz"
            subprocess.run([
                sys.executable, str(ROOT / "sample_spin_hall_flagged.py"),
                "--lx", str(lx), "--ly", str(ly), "--q", "5", "--n", "3",
                "--filled-bands", "1", "--cut-x", str(lx // 2),
                "--charge-p-first", "1", "--charge-p-second", "3",
                "--measurement-rate", str(p), "--nsample", str(count),
                "--seed", str(seed), "--save", str(output)
            ], check=True)
            with np.load(output, allow_pickle=False) as f:
                z = f["estimate"].item()
                phase = f["phase"].item()
                err = f["phase_stderr"].item()
                if not math.isfinite(phase) or not math.isfinite(err):
                    raise ArithmeticError(f"Inspect the poorly resolved complex mean in {output}")
                scale = 3.0 / (2.0 * math.pi)
                writer.writerow([lx, ly, p, count, seed, z.real, z.imag, phase,
                                 -scale * phase, scale * err])
                fp.flush()
    print(f"Saved {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
