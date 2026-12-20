"""Plot a run_toric.py summary. Each file can contain several sizes or rates."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    with args.table.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        ap.error("The input contains no results.")
    strings = [r for r in rows if r.get("distance", "1") == "1"]
    sizes = sorted({int(r["L"]) for r in rows})
    panels = 3 if "connected" in rows[0] else 2
    fig, axes = plt.subplots(1, panels, figsize=(4.5 * panels, 3.7), layout="constrained")
    for ax, key, label in zip(axes, ["x_gamma", "x_halfgamma"], ["Logical loop", "Open string"]):
        for size in sizes:
            part = sorted([r for r in strings if int(r["L"]) == size], key=lambda r: float(r["p"]))
            ax.errorbar([float(r["p"]) for r in part],
                        [float(r["mean_" + key]) for r in part],
                        yerr=[float(r["stderr_" + key]) for r in part],
                        fmt="o-", lw=1.3, ms=4, capsize=2, label=f"L = {size}")
        ax.set(xlabel="Bit-flip probability p", ylabel="Expectation value", title=label)
    axes[0].legend(fontsize=8)
    if panels == 3:
        ax = axes[-1]
        for point in dict.fromkeys(r["point"] for r in rows):
            group = [r for r in rows if r["point"] == point]
            label = f'L = {group[0]["L"]}, p = {group[0]["p"]}'
            ax.errorbar([float(r["chord"]) for r in group], [float(r["connected"]) for r in group],
                        yerr=[float(r["stderr_connected"]) for r in group], fmt="o-", lw=1.3,
                        ms=4, capsize=2, label=label)
        ax.axhline(0, color="#999999", linewidth=0.7)
        ax.set(xlabel="Chord distance", ylabel="Connected correlation", title="Two-point function")
        if len({r["point"] for r in rows}) <= 8:
            ax.legend(fontsize=7)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
