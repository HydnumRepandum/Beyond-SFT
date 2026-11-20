"""Log-prob scoring versus free generation, on the same model, prompt and test items.

For each stage (the zero-shot model and every SFT seed) the log-prob predictions in
`predictions_test.csv` are paired item by item with the generation predictions written
by `scripts/score_generation.py`. The question is whether reading the label from
candidate log-probs costs accuracy compared with letting the model generate it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import canonical_label_ids
from .stats import _accuracy, _encode, _macro_f1, holm_adjust, mcnemar_exact, paired_bootstrap
from .utils import ensure_dir, resolve_path

STAGE_LABELS = {"zero_shot": "zero-shot", "sft": "SFT"}


def stage_run_dirs(config: dict[str, Any], train_size: int | str | None = None) -> list[dict[str, Any]]:
    """The zero-shot run and every finished SFT run, as (stage, seed, run path) records."""
    runs_root = resolve_path(config["project"]["outputs_root"]) / "runs"
    records: list[dict[str, Any]] = []
    baseline = runs_root / "baseline"
    if (baseline / "predictions_test.csv").exists():
        records.append({"stage": "zero_shot", "seed": 0, "run": "baseline", "run_dir": baseline})
    size_glob = f"train_{str(train_size).lower()}" if train_size is not None else "train_*"
    for predictions in sorted(runs_root.glob(f"seed_*/{size_glob}/allocation_shared/sft/predictions_test.csv")):
        run_dir = predictions.parent
        seed = int(run_dir.parts[-4].removeprefix("seed_"))
        records.append(
            {
                "stage": "sft",
                "seed": seed,
                "run": str(run_dir.relative_to(runs_root)),
                "run_dir": run_dir,
            }
        )
    return records


def _aligned(run_dir: Path, tag: str, labels: list[str]) -> pd.DataFrame | None:
    generation_path = run_dir / f"generation_{tag}.csv"
    if not generation_path.exists():
        return None
    logprob = pd.read_csv(run_dir / "predictions_test.csv", usecols=["example_id", "label", "predicted_label"])
    generated = pd.read_csv(generation_path)
    merged = logprob.merge(
        generated[["example_id", "predicted_label", "predicted_label_strict", "lenient_labels", "strict_labels"]],
        on="example_id",
        suffixes=("_logprob", "_generation"),
        validate="one_to_one",
    )
    if len(merged) != len(logprob):
        raise ValueError(f"{generation_path} does not cover the same test items as the log-prob predictions.")
    merged["y_true"] = _encode(merged["label"], labels)
    merged["y_logprob"] = _encode(merged["predicted_label_logprob"], labels)
    merged["y_generation"] = _encode(merged["predicted_label_generation"], labels)
    merged["y_generation_strict"] = _encode(merged["predicted_label_strict"], labels)
    return merged


def _run_row(record: dict[str, Any], tag: str, merged: pd.DataFrame, class_count: int) -> dict[str, Any]:
    y_true = merged["y_true"].to_numpy()
    lenient_samples = np.array([json.loads(value) for value in merged["lenient_labels"]])
    strict_samples = np.array([json.loads(value) for value in merged["strict_labels"]])
    sample_accuracy = (lenient_samples == merged["label"].to_numpy()[:, None]).mean(axis=0)
    logprob_correct = merged["y_logprob"].to_numpy() == y_true
    generation_correct = merged["y_generation"].to_numpy() == y_true
    test = mcnemar_exact(logprob_correct, generation_correct)

    row = {
        "stage": record["stage"],
        "seed": record["seed"],
        "generation": tag,
        "test_items": int(len(merged)),
        "logprob_accuracy": float(_accuracy(y_true, merged["y_logprob"].to_numpy())),
        "logprob_macro_f1": float(_macro_f1(y_true, merged["y_logprob"].to_numpy(), class_count)),
        "generation_accuracy": float(_accuracy(y_true, merged["y_generation"].to_numpy())),
        "generation_macro_f1": float(_macro_f1(y_true, merged["y_generation"].to_numpy(), class_count)),
        "generation_strict_accuracy": float(_accuracy(y_true, merged["y_generation_strict"].to_numpy())),
        # Share of generated outputs from which no label could be read (counted as errors).
        "invalid_rate_lenient": float((lenient_samples == "__INVALID__").mean()),
        "invalid_rate_strict": float((strict_samples == "__INVALID__").mean()),
        "single_sample_accuracy_mean": float(sample_accuracy.mean()),
        "single_sample_accuracy_std": float(sample_accuracy.std(ddof=1)) if len(sample_accuracy) > 1 else np.nan,
        "label_agreement": float(
            (merged["predicted_label_logprob"].to_numpy() == merged["predicted_label_generation"].to_numpy()).mean()
        ),
        "only_logprob_correct": test["only_a_correct"],
        "only_generation_correct": test["only_b_correct"],
        "mcnemar_p": test["p_value"],
    }
    return row


def compare_scoring(
    config: dict[str, Any],
    tags: list[str],
    train_size: int | str | None = None,
    n_boot: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run and pooled comparison of log-prob scoring with each generation setting.

    The pooled difference is log-prob minus generation (lenient parse, majority vote over
    samples), from the seed-and-item bootstrap used elsewhere. Positive values mean
    log-prob scoring is more accurate.
    """
    labels = canonical_label_ids(config)
    per_run_rows: list[dict[str, Any]] = []
    pairs: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for record in stage_run_dirs(config, train_size):
        for tag in tags:
            merged = _aligned(record["run_dir"], tag, labels)
            if merged is None:
                continue
            per_run_rows.append(_run_row(record, tag, merged, len(labels)))
            pairs.setdefault((record["stage"], tag), []).append(
                (merged["y_true"].to_numpy(), merged["y_logprob"].to_numpy(), merged["y_generation"].to_numpy())
            )

    per_run = pd.DataFrame(per_run_rows)
    if per_run.empty:
        return per_run, per_run

    pooled_rows: list[dict[str, Any]] = []
    numeric = [
        "logprob_accuracy",
        "logprob_macro_f1",
        "generation_accuracy",
        "generation_macro_f1",
        "generation_strict_accuracy",
        "invalid_rate_lenient",
        "invalid_rate_strict",
        "label_agreement",
        "only_logprob_correct",
        "only_generation_correct",
    ]
    for (stage, tag), group in per_run.groupby(["stage", "generation"], sort=False):
        bootstrap = paired_bootstrap(pairs[(stage, tag)], len(labels), n_boot=n_boot)
        row: dict[str, Any] = {
            "stage": STAGE_LABELS.get(stage, stage),
            "generation": tag,
            "seed_count": int(len(group)),
            **{f"{column}_mean": float(group[column].mean()) for column in numeric},
        }
        for metric, values in bootstrap.items():
            for name, value in values.items():
                row[f"logprob_minus_generation_{metric}_{name}"] = value
        pooled_rows.append(row)

    pooled = pd.DataFrame(pooled_rows)
    for metric in ["accuracy", "macro_f1"]:
        column = f"logprob_minus_generation_{metric}_p_value"
        pooled[column.replace("p_value", "p_holm")] = holm_adjust(pooled[column].tolist())
    return per_run, pooled


def write_scoring_comparison(
    config: dict[str, Any],
    tags: list[str],
    train_size: int | str | None = None,
    n_boot: int = 2000,
) -> dict[str, str]:
    tables_dir = ensure_dir(resolve_path(config["project"]["results_root"]) / "tables")
    per_run, pooled = compare_scoring(config, tags, train_size=train_size, n_boot=n_boot)
    if per_run.empty:
        raise RuntimeError("No generation outputs found. Run scripts/compare_scoring.py without --tables-only first.")
    per_run_path = tables_dir / "logprob_vs_generation_by_run.csv"
    pooled_path = tables_dir / "logprob_vs_generation.csv"
    per_run.to_csv(per_run_path, index=False)
    pooled.to_csv(pooled_path, index=False)
    return {"by_run": str(per_run_path), "pooled": str(pooled_path)}
