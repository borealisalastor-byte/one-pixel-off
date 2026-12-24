"""Draw the robustness figure used by the docs from benchmark/summary.csv."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"eurosat": "EuroSAT (satellite tiles)", "fashion": "Fashion-MNIST (garments)"}
STRESSES = ("haze", "blur", "occlusion")
COLORS = {"Standard": "#236c5f", "Augmented": "#b85534"}


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf8")))
    series = defaultdict(list)
    for row in rows:
        series[(row["dataset"], row["model"], row["stress"])].append(
            dict(level=int(row["level"]), acc=float(row["accuracy_mean"]),
                 lo=float(row["accuracy_lo"]), hi=float(row["accuracy_hi"])))
    for points in series.values():
        points.sort(key=lambda point: point["level"])
    return series


def series_with_clean(series, dataset, model, stress):
    """Prepend the clean point so every panel starts from the same accuracy."""
    points = series.get((dataset, model, stress), [])
    clean = series.get((dataset, model, "clean"))
    if not points or not clean:
        return None
    clean = clean[0]
    return ([0] + [point["level"] for point in points],
            [clean["acc"]] + [point["acc"] for point in points],
            [clean["lo"]] + [point["lo"] for point in points],
            [clean["hi"]] + [point["hi"] for point in points])


def draw(series, path):
    datasets = sorted({key[0] for key in series})
    fig, axes = plt.subplots(len(datasets), len(STRESSES), figsize=(11.5, 2.9*len(datasets)),
                             sharex=True, sharey=True, constrained_layout=True)
    axes = axes.reshape(len(datasets), len(STRESSES))
    for row_index, dataset in enumerate(datasets):
        for col_index, stress in enumerate(STRESSES):
            ax = axes[row_index][col_index]
            for model in ("Standard", "Augmented"):
                prepared = series_with_clean(series, dataset, model, stress)
                if prepared is None:
                    continue
                levels, middle, lower, upper = prepared
                ax.fill_between(levels, lower, upper, color=COLORS[model], alpha=0.16, linewidth=0)
                ax.plot(levels, middle, color=COLORS[model], marker="o", markersize=4,
                        linewidth=1.7, label=model)
            ax.set_title(stress.capitalize(), fontsize=11)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 1, 2, 3])
            ax.grid(alpha=0.25, linewidth=0.6)
            if col_index == 0:
                ax.set_ylabel(f"{LABELS.get(dataset, dataset)}\naccuracy", fontsize=10)
            if row_index == len(datasets) - 1:
                ax.set_xlabel("severity (0 = clean)", fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Accuracy under controlled corruption, mean of 3 seeds with 95% bootstrap intervals",
                 fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("benchmark/summary.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures/robustness.png"))
    args = parser.parse_args()
    # A missing summary used to escape as a FileNotFoundError traceback; the
    # usual cause is running the plot before benchmark.py.
    try:
        rows = load(args.summary)
    except FileNotFoundError:
        parser.error(f"no summary rows at {args.summary}; run benchmark.py first")
    draw(rows, args.out)


if __name__ == "__main__":
    main()