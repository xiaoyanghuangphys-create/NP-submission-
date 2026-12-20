"""Plot the sign convention of Eq. (D33) for a run_spin_hall.py summary."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = np.genfromtxt(args.table, delimiter=",", names=True, ndmin=1)
    if not data.size:
        parser.error("No data rows.")
    fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
    for lx, ly in sorted(set(zip(data["lx"], data["ly"]))):
        rows = data[(data["lx"] == lx) & (data["ly"] == ly)]
        rows = rows[np.argsort(rows["p"])]
        ax.errorbar(rows["p"], rows["C"], yerr=rows["C_stderr"], fmt="o-",
                    linewidth=1.3, markersize=4, capsize=2, label=f"{int(lx)} × {int(ly)}")
    ax.set(xlabel="Measurement probability p", ylabel="Spin-Hall Chern number C")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
