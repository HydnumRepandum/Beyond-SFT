"""Paired comparisons between training configurations.

Every comparison is paired twice: the two configurations are evaluated on the same
test items, and they are matched on training seed (which, in the revision protocol,
also fixes the training subset). Uncertainty comes from a two-level bootstrap that
resamples seeds and test items.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .config import DPO_STRATEGIES, FROM_BASE_METHODS, canonical_label_ids
from .utils import ensure_dir, resolve_path

RUN_KEYS = ["method", "preference_strategy", "learning_rate"]
CELL_KEYS = ["train_size", "data_allocation"]


def collect_runs(config: dict[str, Any], from_base: bool = False) -> pd.DataFrame:
    """One row per finished run, read from each run's metadata.json.

    Runs of a negative strategy that is no longer in DPO_STRATEGIES (left on disk by an
    older version of the protocol) are skipped, so they enter neither the tables nor the
    Holm families. DPO/KTO trained from the base model are a separate experiment with its
    own tables, so they are skipped too unless `from_base` is set.
    """
    runs_root = resolve_path(config["project"]["outputs_root"]) / "runs"
    rows: list[dict[str, Any]] = []
    for metadata_path in sorted(runs_root.glob("seed_*/train_*/allocation_*/*/metadata.json")):
        run_dir = metadata_path.parent
        predictions_path = run_dir / "predictions_test.csv"
        if not predictions_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        strategy = str(metadata.get("preference_strategy", "na"))
        if strategy != "na" and strategy not in DPO_STRATEGIES:
            continue
        if not from_base and str(metadata["method"]) in FROM_BASE_METHODS:
            continue
        learning_rate = metadata.get("learning_rate_override")
        rows.append(
            {
                "method": str(metadata["method"]),
                "preference_strategy": strategy,
                "learning_rate": "default" if learning_rate is None else f"{float(learning_rate):g}",
                "seed": int(metadata["seed"]),
                "train_size": str(metadata["train_size"]),
                "data_allocation": str(metadata.get("data_allocation", "shared")),
                "predictions_path": str(predictions_path),
            }
        )
    baseline_predictions = runs_root / "baseline" / "predictions_test.csv"
    if baseline_predictions.exists():
        # The untuned model with the same prompt and log-prob scoring: the zero-shot row.
        rows.append(
            {
                "method": "zero_shot",
                "preference_strategy": "na",
                "learning_rate": "na",
                "seed": 0,
                "train_size": "0",
                "data_allocation": "none",
                "predictions_path": str(baseline_predictions),
            }
        )
    return pd.DataFrame(rows)


def _encode(values: pd.Series, labels: list[str]) -> np.ndarray:
    """Label ids as integers; anything outside the label set becomes len(labels)."""
    mapping = {label: index for index, label in enumerate(labels)}
    return values.map(mapping).fillna(len(labels)).astype(int).to_numpy()


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return (y_true == y_pred).mean(axis=-1)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, class_count: int) -> np.ndarray:
    """Macro F1 over the task classes, vectorised over leading (bootstrap) axes."""
    scores = []
    for class_id in range(class_count):
        true_positive = ((y_true == class_id) & (y_pred == class_id)).sum(axis=-1)
        predicted = (y_pred == class_id).sum(axis=-1)
        actual = (y_true == class_id).sum(axis=-1)
        denominator = predicted + actual
        scores.append(np.where(denominator > 0, 2 * true_positive / np.maximum(denominator, 1), 0.0))
    return np.mean(scores, axis=0)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on two sets of predictions for the same items."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else float(binomtest(only_a, discordant, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value}


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def paired_bootstrap(
    seed_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    class_count: int,
    n_boot: int = 2000,
    random_state: int = 0,
) -> dict[str, dict[str, float]]:
    """Treatment-minus-reference difference in accuracy and macro F1.

    `seed_pairs` holds one (y_true, y_treatment, y_reference) triple per training seed,
    aligned on test items. Each bootstrap replicate resamples seeds, then test items
    within each drawn seed, and averages the difference over the drawn seeds.
    """
    rng = np.random.default_rng(random_state)
    metrics = {
        "accuracy": _accuracy,
        "macro_f1": lambda y_true, y_pred: _macro_f1(y_true, y_pred, class_count),
    }

    def differences(triples, item_index=None):
        output = {name: [] for name in metrics}
        for position, (y_true, y_treatment, y_reference) in enumerate(triples):
            if item_index is not None:
                rows = item_index[position]
                y_true, y_treatment, y_reference = y_true[rows], y_treatment[rows], y_reference[rows]
            for name, metric in metrics.items():
                output[name].append(metric(y_true, y_treatment) - metric(y_true, y_reference))
        return {name: np.mean(values, axis=0) for name, values in output.items()}

    point = differences(seed_pairs)
    seed_count = len(seed_pairs)
    replicates = {name: np.empty(n_boot) for name in metrics}
    for replicate in range(n_boot):
        drawn = rng.integers(0, seed_count, size=seed_count)
        triples = [seed_pairs[index] for index in drawn]
        item_index = [rng.integers(0, len(triple[0]), size=len(triple[0])) for triple in triples]
        for name, value in differences(triples, item_index).items():
            replicates[name][replicate] = value

    result: dict[str, dict[str, float]] = {}
    for name in metrics:
        values = replicates[name]
        p_value = 2 * min((values <= 0).mean(), (values >= 0).mean())
        result[name] = {
            "difference": float(point[name]),
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
            "p_value": float(min(1.0, max(p_value, 1.0 / n_boot))),
        }
    return result


def _load_predictions(path: str, labels: list[str]) -> pd.DataFrame:
    dataframe = pd.read_csv(path, usecols=["example_id", "label", "predicted_label"])
    return pd.DataFrame(
        {
            "example_id": dataframe["example_id"],
            "y_true": _encode(dataframe["label"], labels),
            "y_pred": _encode(dataframe["predicted_label"], labels),
        }
    ).set_index("example_id")


def summary_table(config: dict[str, Any], runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds for every configuration."""
    labels = canonical_label_ids(config)
    rows = []
    for _, run in runs.iterrows():
        predictions = _load_predictions(run["predictions_path"], labels)
        y_true, y_pred = predictions["y_true"].to_numpy(), predictions["y_pred"].to_numpy()
        rows.append(
            {
                **{key: run[key] for key in [*RUN_KEYS, *CELL_KEYS, "seed"]},
                "accuracy": float(_accuracy(y_true, y_pred)),
                "macro_f1": float(_macro_f1(y_true, y_pred, len(labels))),
            }
        )
    per_run = pd.DataFrame(rows)
    summary = (
        per_run.groupby([*RUN_KEYS, *CELL_KEYS])[["accuracy", "macro_f1"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = ["_".join(part for part in column if part) for column in summary.columns]
    return summary.drop(columns=["macro_f1_count"]).rename(columns={"accuracy_count": "seed_count"})


def contrast_table(
    config: dict[str, Any],
    runs: pd.DataFrame,
    reference_method: str,
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Compare every configuration with a reference method, seed by seed.

    With `sft_sft` (continued SFT) as reference the comparison is budget-matched: the
    reference is the run with the same seed, train size and learning rate. With `sft`
    as reference the comparison is against the plain SFT stage.
    """
    labels = canonical_label_ids(config)
    reference_runs = runs[runs["method"] == reference_method]
    match_on_learning_rate = reference_method not in {"sft", "zero_shot"}
    rows: list[dict[str, Any]] = []

    treatments = runs[runs["method"] != reference_method]
    for keys, group in treatments.groupby([*RUN_KEYS, *CELL_KEYS]):
        treatment = dict(zip([*RUN_KEYS, *CELL_KEYS], keys))
        if treatment["method"] in {"sft", "zero_shot"}:
            continue
        candidates = reference_runs[
            (reference_runs["train_size"] == treatment["train_size"])
            & (reference_runs["data_allocation"] == treatment["data_allocation"])
        ]
        if match_on_learning_rate:
            candidates = candidates[candidates["learning_rate"] == treatment["learning_rate"]]
        reference_by_seed = candidates.set_index("seed")["predictions_path"].to_dict()

        seed_pairs, fixed, broken = [], [], []
        for _, run in group.iterrows():
            if run["seed"] not in reference_by_seed:
                continue
            treatment_df = _load_predictions(run["predictions_path"], labels)
            reference_df = _load_predictions(reference_by_seed[run["seed"]], labels).reindex(treatment_df.index)
            if reference_df["y_pred"].isna().any():
                raise ValueError(f"Test items differ between {run['predictions_path']} and its reference.")
            y_true = treatment_df["y_true"].to_numpy()
            y_treatment = treatment_df["y_pred"].to_numpy()
            y_reference = reference_df["y_pred"].to_numpy().astype(int)
            seed_pairs.append((y_true, y_treatment, y_reference))
            fixed.append(int(((y_treatment == y_true) & (y_reference != y_true)).sum()))
            broken.append(int(((y_treatment != y_true) & (y_reference == y_true)).sum()))
        if not seed_pairs:
            continue

        bootstrap = paired_bootstrap(seed_pairs, len(labels), n_boot=n_boot)
        row: dict[str, Any] = {
            **treatment,
            "reference": reference_method,
            "seed_count": len(seed_pairs),
            "test_items": len(seed_pairs[0][0]),
            # Test items the treatment gets right and the reference wrong, and the reverse.
            "items_fixed_mean": float(np.mean(fixed)),
            "items_broken_mean": float(np.mean(broken)),
        }
        for metric, values in bootstrap.items():
            for name, value in values.items():
                row[f"{metric}_{name}"] = value
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for metric in ["accuracy", "macro_f1"]:
        table[f"{metric}_p_holm"] = holm_adjust(table[f"{metric}_p_value"].tolist())
    return table.sort_values([*CELL_KEYS, "learning_rate", "method", "preference_strategy"]).reset_index(drop=True)


def dpo_vs_kto_table(
    config: dict[str, Any], runs: pd.DataFrame, dpo_method: str = "sft_dpo", kto_method: str = "sft_kto", n_boot: int = 2000
) -> pd.DataFrame:
    """DPO (each negative strategy) minus KTO, paired on seed, train size and learning rate.

    The rows are their own Holm family. A positive difference means DPO is better.
    """
    pair = runs[runs["method"].isin([dpo_method, kto_method])]
    if not (pair["method"] == dpo_method).any() or not (pair["method"] == kto_method).any():
        return pd.DataFrame()
    return contrast_table(config, pair, kto_method, n_boot=n_boot)


def best_rate_bootstrap(
    seeds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    class_count: int,
    n_boot: int = 2000,
    random_state: int = 0,
) -> dict[str, dict[str, float]]:
    """Best learning rate of the treatment minus best learning rate of the reference.

    `seeds` holds one (y_true, treatment, reference) triple per training seed, where
    treatment and reference are (learning rates x test items) prediction arrays. The best
    rate is chosen again inside every replicate (mean over the drawn seeds and items), so
    the interval includes the noise of picking the rate on the test set. Rates are
    picked separately for each metric.
    """
    rng = np.random.default_rng(random_state)
    metrics = {
        "accuracy": _accuracy,
        "macro_f1": lambda y_true, y_pred: _macro_f1(y_true, y_pred, class_count),
    }

    def scores(triples, item_index=None):
        output = {}
        for name, metric in metrics.items():
            treatment, reference = [], []
            for position, (y_true, y_treatment, y_reference) in enumerate(triples):
                if item_index is not None:
                    rows = item_index[position]
                    y_true, y_treatment, y_reference = y_true[rows], y_treatment[:, rows], y_reference[:, rows]
                treatment.append(metric(y_true, y_treatment))
                reference.append(metric(y_true, y_reference))
            output[name] = (np.mean(treatment, axis=0), np.mean(reference, axis=0))
        return output

    point = scores(seeds)
    seed_count = len(seeds)
    replicates = {name: np.empty(n_boot) for name in metrics}
    for replicate in range(n_boot):
        drawn = [seeds[index] for index in rng.integers(0, seed_count, size=seed_count)]
        item_index = [rng.integers(0, len(triple[0]), size=len(triple[0])) for triple in drawn]
        for name, (treatment, reference) in scores(drawn, item_index).items():
            replicates[name][replicate] = treatment.max() - reference.max()

    result: dict[str, dict[str, float]] = {}
    for name in metrics:
        treatment, reference = point[name]
        values = replicates[name]
        p_value = 2 * min((values <= 0).mean(), (values >= 0).mean())
        result[name] = {
            "difference": float(treatment.max() - reference.max()),
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
            "p_value": float(min(1.0, max(p_value, 1.0 / n_boot))),
            "treatment_best": int(treatment.argmax()),
            "reference_best": int(reference.argmax()),
        }
    return result


def dpo_vs_kto_best_rate_table(
    config: dict[str, Any], runs: pd.DataFrame, dpo_method: str = "sft_dpo", kto_method: str = "sft_kto", n_boot: int = 2000
) -> pd.DataFrame:
    """DPO minus KTO, each at its own best learning rate, per train size and DPO strategy.

    Only learning rates run for both methods and seeds present at every one of those rates
    enter a comparison. The rows are their own Holm family.
    """
    labels = canonical_label_ids(config)
    rows: list[dict[str, Any]] = []
    dpo_runs = runs[runs["method"] == dpo_method]
    kto_runs = runs[runs["method"] == kto_method]
    for keys, dpo in dpo_runs.groupby(["preference_strategy", *CELL_KEYS]):
        strategy, *cell_values = keys
        cell = dict(zip(CELL_KEYS, cell_values))
        kto = kto_runs[(kto_runs["train_size"] == cell["train_size"]) & (kto_runs["data_allocation"] == cell["data_allocation"])]
        rates = sorted(set(dpo["learning_rate"]) & set(kto["learning_rate"]), key=float)
        if not rates:
            continue
        both = pd.concat([dpo, kto])
        both = both[both["learning_rate"].isin(rates)]
        complete = both.groupby("seed").size() == 2 * len(rates)
        seed_list = sorted(complete[complete].index)
        if not seed_list:
            continue

        def stacked(frame, seed, index):
            arrays = []
            for rate in rates:
                path = frame[(frame["seed"] == seed) & (frame["learning_rate"] == rate)]["predictions_path"].iloc[0]
                predictions = _load_predictions(path, labels).reindex(index)
                if predictions["y_pred"].isna().any():
                    raise ValueError(f"Test items differ in {path}.")
                arrays.append(predictions["y_pred"].to_numpy().astype(int))
            return np.stack(arrays)

        seeds = []
        for seed in seed_list:
            first = dpo[(dpo["seed"] == seed) & (dpo["learning_rate"] == rates[0])]["predictions_path"].iloc[0]
            reference_index = _load_predictions(first, labels)
            seeds.append((reference_index["y_true"].to_numpy(), stacked(dpo, seed, reference_index.index),
                          stacked(kto, seed, reference_index.index)))

        bootstrap = best_rate_bootstrap(seeds, len(labels), n_boot=n_boot)
        row: dict[str, Any] = {
            "method": dpo_method, "preference_strategy": strategy, **cell, "reference": kto_method,
            "learning_rates": " ".join(rates), "seed_count": len(seeds), "test_items": len(seeds[0][0]),
        }
        for metric, values in bootstrap.items():
            row[f"{metric}_difference"] = values["difference"]
            row[f"{metric}_ci_low"] = values["ci_low"]
            row[f"{metric}_ci_high"] = values["ci_high"]
            row[f"{metric}_p_value"] = values["p_value"]
            row[f"{metric}_best_rate_{dpo_method}"] = rates[values["treatment_best"]]
            row[f"{metric}_best_rate_{kto_method}"] = rates[values["reference_best"]]
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for metric in ["accuracy", "macro_f1"]:
        table[f"{metric}_p_holm"] = holm_adjust(table[f"{metric}_p_value"].tolist())
    return table.sort_values([*CELL_KEYS, "preference_strategy"]).reset_index(drop=True)


def from_base_contrasts(config: dict[str, Any], runs: pd.DataFrame, n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    """Paired contrasts of DPO/KTO from the base model. Each table is its own Holm family.

    - zero_shot: did training move the model at all?
    - sft: same data, steps and batch size, so the matched comparison;
    - after_sft: the same method, negatives and learning rate started from SFT (more total
      training; learning rates that were not run after SFT are left out);
    - kto: DPO minus KTO, both from the base model, at the same seed, size and learning rate;
    - kto_best_rate: the same, but each method at its own best learning rate.
    """
    treatments = runs[runs["method"].isin(FROM_BASE_METHODS)]
    tables = {}

    # One zero-shot run is paired with every seed and train size.
    zero_shot = runs[runs["method"] == "zero_shot"]
    if not zero_shot.empty:
        copies = treatments[["seed", *CELL_KEYS]].drop_duplicates().assign(
            method="zero_shot", preference_strategy="na", learning_rate="na",
            predictions_path=zero_shot["predictions_path"].iloc[0],
        )
        tables["zero_shot"] = contrast_table(config, pd.concat([treatments, copies]), "zero_shot", n_boot=n_boot)

    sft = runs[runs["method"] == "sft"]
    tables["sft"] = contrast_table(config, pd.concat([treatments, sft]), "sft", n_boot=n_boot)

    parts = []
    for method, strategy in sorted(set(zip(treatments["method"], treatments["preference_strategy"]))):
        same = treatments[(treatments["method"] == method) & (treatments["preference_strategy"] == strategy)]
        after = runs[(runs["method"] == f"sft_{method}") & (runs["preference_strategy"] == strategy)]
        parts.append(contrast_table(config, pd.concat([same, after]), f"sft_{method}", n_boot=n_boot))
    parts = [part for part in parts if not part.empty]
    if parts:
        table = pd.concat(parts, ignore_index=True)
        for metric in ["accuracy", "macro_f1"]:
            table[f"{metric}_p_holm"] = holm_adjust(table[f"{metric}_p_value"].tolist())
        tables["after_sft"] = table

    dpo_vs_kto = dpo_vs_kto_table(config, treatments, "dpo", "kto", n_boot=n_boot)
    if not dpo_vs_kto.empty:
        tables["kto"] = dpo_vs_kto
    best_rate = dpo_vs_kto_best_rate_table(config, treatments, "dpo", "kto", n_boot=n_boot)
    if not best_rate.empty:
        tables["kto_best_rate"] = best_rate
    return tables


def write_statistics(config: dict[str, Any], n_boot: int = 2000, from_base_only: bool = False) -> dict[str, str]:
    """Main tables from the main protocol's runs, and tables/from_base/ when DPO/KTO from base exist.

    With `from_base_only` the main tables are left untouched, so a from-base run cannot
    overwrite them (for example after old outputs were deleted from /scratch).
    """
    tables_dir = ensure_dir(resolve_path(config["project"]["results_root"]) / "tables")
    every_run = collect_runs(config, from_base=True)
    if every_run.empty:
        raise RuntimeError("No finished runs found under the configured outputs_root.")
    runs = every_run[~every_run["method"].isin(FROM_BASE_METHODS)]
    outputs: dict[str, str] = {}
    if from_base_only or runs.empty:
        return {**outputs, **_write_from_base(config, tables_dir, every_run, n_boot)}

    summary_path = tables_dir / "summary_by_configuration.csv"
    summary_table(config, runs).to_csv(summary_path, index=False)
    outputs["summary"] = str(summary_path)

    for reference_method in ["sft_sft", "sft"]:
        if not (runs["method"] == reference_method).any():
            continue
        path = Path(tables_dir) / f"paired_contrasts_vs_{reference_method}.csv"
        contrast_table(config, runs, reference_method, n_boot=n_boot).to_csv(path, index=False)
        outputs[f"contrasts_vs_{reference_method}"] = str(path)

    dpo_vs_kto = dpo_vs_kto_table(config, runs, n_boot=n_boot)
    if not dpo_vs_kto.empty:
        path = Path(tables_dir) / "paired_contrasts_dpo_vs_kto.csv"
        dpo_vs_kto.to_csv(path, index=False)
        outputs["contrasts_dpo_vs_kto"] = str(path)
        path = Path(tables_dir) / "paired_contrasts_dpo_vs_kto_best_rate.csv"
        dpo_vs_kto_best_rate_table(config, runs, n_boot=n_boot).to_csv(path, index=False)
        outputs["contrasts_dpo_vs_kto_best_rate"] = str(path)

    outputs.update(_write_from_base(config, tables_dir, every_run, n_boot))
    return outputs


def _write_from_base(config: dict[str, Any], tables_dir, every_run: pd.DataFrame, n_boot: int) -> dict[str, str]:
    outputs: dict[str, str] = {}
    if every_run["method"].isin(FROM_BASE_METHODS).any():
        from_base_dir = ensure_dir(Path(tables_dir) / "from_base")
        path = from_base_dir / "summary_by_configuration.csv"
        summary_table(config, every_run[every_run["method"].isin([*FROM_BASE_METHODS, "zero_shot"])]).to_csv(path, index=False)
        outputs["from_base_summary"] = str(path)
        for reference, table in from_base_contrasts(config, every_run, n_boot=n_boot).items():
            path = from_base_dir / f"paired_contrasts_vs_{reference}.csv"
            table.to_csv(path, index=False)
            outputs[f"from_base_contrasts_vs_{reference}"] = str(path)
    return outputs
