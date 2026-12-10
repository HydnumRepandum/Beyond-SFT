"""Draw the paper figures from the result tables.

    python scripts/figures.py --results <runs_full/results> --out <folder>

Reads each model's summary_by_configuration.csv and paired_contrasts_vs_sft.csv
(and tables/from_base/ for ds4_task2), writes PNG + PDF figures and, next to each,
a CSV of exactly the values plotted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = {"llama31": "Llama 3.1 8B", "gemma3": "Gemma 3 12B"}
TASKS = {
    "ds4_task2": "News: problem / solution / neutral",
    "ds1_task6": "Moderation tweets: frames",
    "ds3_task6": "Congress tweets: frames",
}
METRIC = "macro_f1"

# Categorical slots 1-4 of the validated reference palette, in fixed order.
SERIES = {
    "sft": ("SFT", "#257de0", "o"),
    "sft_sft": ("Continued SFT", "#f47230", "s"),
    "sft_dpo": ("SFT → DPO", "#00b894", "D"),
    "sft_kto": ("SFT → KTO", "#f2a600", "^"),
}
INK, INK_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

plt.rcParams.update(
    {
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 9.5,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def _read(results: Path, model: str, task: str, name: str) -> pd.DataFrame:
    frame = pd.read_csv(results / model / task / "tables" / name)
    if "learning_rate" in frame:
        frame["learning_rate"] = frame["learning_rate"].astype(str)
    return frame


def _best(summary: pd.DataFrame, method: str) -> pd.DataFrame:
    """Per training size, the strategy and learning rate with the highest mean."""
    rows = summary[summary["method"] == method]
    return rows.loc[rows.groupby("train_size")[f"{METRIC}_mean"].idxmax()]


def _save(fig, out: Path, name: str, data: pd.DataFrame) -> None:
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    data.to_csv(out / f"{name}_data.csv", index=False)
    plt.close(fig)


def learning_curves(results: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    plotted = []
    for r, model in enumerate(MODELS):
        for c, task in enumerate(TASKS):
            ax = axes[r, c]
            summary = _read(results, model, task, "summary_by_configuration.csv")
            zero = summary.loc[summary["method"] == "zero_shot", f"{METRIC}_mean"].iloc[0]
            ax.axhline(zero, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=1)
            plotted.append({"model": model, "task": task, "series": "zero_shot", f"{METRIC}_mean": zero})
            for method, (label, color, marker) in SERIES.items():
                best = _best(summary, method).sort_values("train_size")
                ax.errorbar(
                    best["train_size"], best[f"{METRIC}_mean"], yerr=best[f"{METRIC}_std"],
                    color=color, marker=marker, ms=5.5, mec="white", mew=0.8, lw=1.6,
                    elinewidth=0.9, capsize=0, zorder=3,
                )
                for row in best.itertuples():
                    plotted.append({
                        "model": model, "task": task, "series": method, "train_size": row.train_size,
                        "preference_strategy": row.preference_strategy, "learning_rate": row.learning_rate,
                        f"{METRIC}_mean": getattr(row, f"{METRIC}_mean"), f"{METRIC}_std": getattr(row, f"{METRIC}_std"),
                        "seed_count": row.seed_count,
                    })
            sizes = sorted(s for s in summary["train_size"].unique() if s > 0)
            ax.set_xscale("log")
            ax.set_xticks(sizes, [str(s) for s in sizes])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 1)
            if r == 0:
                ax.set_title(TASKS[task], loc="left")
            if c == 0:
                ax.set_ylabel(f"{MODELS[model]}\nMacro-F1")
            if r == 1:
                ax.set_xlabel("Training examples")
    handles = [Line2D([], [], color=c, marker=m, mec="white", lw=1.6, label=l) for l, c, m in SERIES.values()]
    handles.append(Line2D([], [], color=REF, lw=1.2, ls=(0, (4, 3)), label="Zero-shot"))
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.0, -0.035,
        "Each point: best learning rate (and, for DPO, best preference strategy) at that size; "
        "mean over 3 seeds, bars ±1 SD.",
        color=INK_2, fontsize=8,
    )
    fig.tight_layout()
    _save(fig, out, "fig1_learning_curves", pd.DataFrame(plotted))


DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue", ["#a82a2b", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"]
)
CONTRASTS = [
    ("sft_sft", "na", "Continued SFT"),
    ("sft_dpo", "all_wrong", "DPO · all wrong"),
    ("sft_dpo", "random_wrong", "DPO · random wrong"),
    ("sft_dpo", "hard_negative", "DPO · hard negative"),
    ("sft_kto", "all_wrong", "KTO · all wrong"),
]


def gains_over_sft(results: Path, out: Path) -> None:
    columns = [(task, size) for task in TASKS for size in (50, 100, 250, 500, 1000)
               if not (task != "ds4_task2" and size == 1000)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"hspace": 0.35})
    plotted, limit = [], 0.4
    for ax, model in zip(axes, MODELS):
        grid = np.full((len(CONTRASTS), len(columns)), np.nan)
        stars = np.full(grid.shape, "", dtype=object)
        for j, (task, size) in enumerate(columns):
            summary = _read(results, model, task, "summary_by_configuration.csv")
            contrasts = _read(results, model, task, "paired_contrasts_vs_sft.csv")
            for i, (method, strategy, _) in enumerate(CONTRASTS):
                rows = summary[(summary["method"] == method) & (summary["preference_strategy"] == strategy)
                               & (summary["train_size"] == size)]
                lr = rows.loc[rows[f"{METRIC}_mean"].idxmax(), "learning_rate"]
                hit = contrasts[(contrasts["method"] == method) & (contrasts["preference_strategy"] == strategy)
                                & (contrasts["train_size"] == size) & (contrasts["learning_rate"] == lr)].iloc[0]
                grid[i, j] = hit[f"{METRIC}_difference"]
                p = hit[f"{METRIC}_p_holm"]
                stars[i, j] = "*" if p < 0.05 else ""
                plotted.append({
                    "model": model, "task": task, "train_size": size, "method": method,
                    "preference_strategy": strategy, "learning_rate": lr,
                    f"{METRIC}_difference": grid[i, j], f"{METRIC}_ci_low": hit[f"{METRIC}_ci_low"],
                    f"{METRIC}_ci_high": hit[f"{METRIC}_ci_high"], f"{METRIC}_p_holm": p,
                })
        image = ax.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                value = grid[i, j]
                dark = abs(value) > 0.22
                points = round(value * 100)
                ax.text(j, i, f"{points:+d}{stars[i, j]}" if points else f"0{stars[i, j]}", ha="center", va="center", fontsize=7.5,
                        color="white" if dark else INK)
        ax.set_yticks(range(len(CONTRASTS)), [c[2] for c in CONTRASTS])
        ax.set_xticks(range(len(columns)), [str(size) for _, size in columns])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CONTRASTS)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        ax.set_ylabel(MODELS[model], fontweight="bold", labelpad=8)
        start = 0
        for task in TASKS:
            width = sum(1 for t, _ in columns if t == task)
            if start:
                ax.axvline(start - 0.5, color="white", lw=6)
            if model == "llama31":
                ax.text(start + width / 2 - 0.5, -0.75, TASKS[task], ha="center", va="bottom",
                        fontsize=8, color=INK_2)
            start += width
    axes[-1].set_xlabel("Training examples")
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, extend="both")
    bar.set_label("Δ macro-F1 vs SFT (points)")
    bar.set_ticks([-0.4, -0.2, 0, 0.2, 0.4], labels=["−40", "−20", "0", "+20", "+40"])
    bar.outline.set_visible(False)
    fig.text(
        0.0, -0.02,
        "Cells: paired difference with SFT at each row's best learning rate; "
        "* Holm-adjusted p < .05 (two-level paired bootstrap, 2,000 draws).",
        color=INK_2, fontsize=8,
    )
    _save(fig, out, "fig2_gain_over_sft", pd.DataFrame(plotted))


def from_base(results: Path, out: Path) -> None:
    rates = ["5e-06", "2e-05", "0.0001", "0.0002"]
    rate_labels = ["5e-6", "2e-5", "1e-4", "2e-4"]
    lines = [
        ("dpo", "DPO from base", SERIES["sft_dpo"][1], "D", "-", "white"),
        ("sft_dpo", "SFT → DPO", SERIES["sft_dpo"][1], "D", (0, (3, 2)), None),
        ("kto", "KTO from base", SERIES["sft_kto"][1], "^", "-", "white"),
        ("sft_kto", "SFT → KTO", SERIES["sft_kto"][1], "^", (0, (3, 2)), None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharey=True, sharex=True)
    plotted = []
    for r, model in enumerate(MODELS):
        base = _read(results, model, "ds4_task2", "from_base/summary_by_configuration.csv")
        main = _read(results, model, "ds4_task2", "summary_by_configuration.csv")
        for c, size in enumerate((100, 1000)):
            ax = axes[r, c]
            zero = main.loc[main["method"] == "zero_shot", f"{METRIC}_mean"].iloc[0]
            sft = main[(main["method"] == "sft") & (main["train_size"] == size)].iloc[0]
            sft_value = sft[f"{METRIC}_mean"]
            gap = max(0.0, 0.05 - abs(sft_value - zero)) / 2
            sign = 1 if sft_value >= zero else -1
            for value, label, style, nudge in ((zero, "zero-shot", (0, (4, 3)), -sign * gap),
                                               (sft_value, "SFT", (0, (1, 2)), sign * gap)):
                ax.axhline(value, color=REF, lw=1.2, ls=style, zorder=1)
                ax.text(3.15, value + nudge, label, color=INK_2, fontsize=8, va="center")
            for method, label, color, marker, style, fill in lines:
                frame = base if method in ("dpo", "kto") else main
                rows = frame[(frame["method"] == method) & (frame["preference_strategy"] == "all_wrong")
                             & (frame["train_size"] == size)].set_index("learning_rate")
                xs = [i for i, rate in enumerate(rates) if rate in rows.index]
                ys = [rows.loc[rates[i], f"{METRIC}_mean"] for i in xs]
                sd = [rows.loc[rates[i], f"{METRIC}_std"] for i in xs]
                ax.errorbar(xs, ys, yerr=sd, color=color, marker=marker, ms=6, ls=style, lw=1.6,
                            mfc=color if fill else "white", mec=fill or color, mew=1.0 if fill else 1.4,
                            elinewidth=0.9, zorder=3)
                for i, y, s in zip(xs, ys, sd):
                    plotted.append({"model": model, "train_size": size, "series": label, "preference_strategy": "all_wrong",
                                    "learning_rate": rates[i], f"{METRIC}_mean": y, f"{METRIC}_std": s})
            plotted += [{"model": model, "train_size": size, "series": "zero_shot", f"{METRIC}_mean": zero},
                        {"model": model, "train_size": size, "series": "SFT", f"{METRIC}_mean": sft[f"{METRIC}_mean"]}]
            ax.set_xticks(range(len(rates)), rate_labels)
            ax.set_xlim(-0.3, 3.1)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(f"{size} training examples", loc="left")
            if c == 0:
                ax.set_ylabel(f"{MODELS[model]}\nMacro-F1")
            if r == 1:
                ax.set_xlabel("Learning rate")
    handles = [Line2D([], [], color=color, marker=marker, ls=style, lw=1.6, ms=6,
                      mfc=color if fill else "white", mec=fill or color, label=label)
               for _, label, color, marker, style, fill in lines]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.0, -0.035,
        "News problem/solution task (ds4), all-wrong preference pairs. Mean over 3 seeds, bars ±1 SD. "
        "SFT → DPO/KTO were not run at 2e-4.",
        color=INK_2, fontsize=8,
    )
    fig.tight_layout()
    _save(fig, out, "fig3_from_base", pd.DataFrame(plotted))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    learning_curves(args.results, args.out)
    gains_over_sft(args.results, args.out)
    from_base(args.results, args.out)


if __name__ == "__main__":
    main()
