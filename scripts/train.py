from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401

from topic_alignment.config import (
    DPO_STRATEGIES,
    FROM_BASE_STRATEGIES,
    canonical_label_ids,
    data_allocation_variants,
    learning_rate_tag,
    load_config,
    post_learning_rates,
    stage_budget,
)
from topic_alignment.data import (
    allocate_training_rows,
    load_prepared_split,
    load_prepared_subset,
    prepare_dataset_artifacts,
)
from topic_alignment.evaluation import compute_metrics_bundle
from topic_alignment.inference import score_dataframe, write_prediction_artifacts
from topic_alignment.modeling import create_stage_run_dir, load_model_with_adapter, save_run_metadata
from topic_alignment.provenance import ledger_stage, stage_label
from topic_alignment.preferences import rejected_label_agreement, select_rejected_labels
from topic_alignment.prompting import build_kto_rows, build_preference_row, candidate_responses
from topic_alignment.training import stage_overrides, train_dpo, train_kto, train_sft
from topic_alignment.utils import resolve_path, set_global_seed, write_json, write_jsonl


DEFAULT_CONFIG = "configs/llama31.yaml"
POST_METHODS = ["sft-continue", "dpo", "kto"]


def _sft_paths(config: dict, seed: int, train_size: str, allocation: str):
    sft_dir = create_stage_run_dir(config, seed, train_size, allocation, "sft")
    sft_adapter_dir = sft_dir / "adapter"
    tagged_test_path = sft_dir / "tagged_test_predictions.csv"
    return sft_dir, sft_adapter_dir, tagged_test_path


def _load_tagged_test(tagged_test_path):
    return pd.read_csv(tagged_test_path).drop(
        columns=["predicted_label", "predicted_response", "is_correct", "hard_negative_label"],
        errors="ignore",
    )


def _test_frame(config: dict, tagged_test_path) -> pd.DataFrame:
    """The SFT-tagged test set when it exists, else the plain test split (no hard-case tags)."""
    if tagged_test_path is not None and Path(tagged_test_path).exists():
        return _load_tagged_test(tagged_test_path)
    return load_prepared_split(config, "test")


def _apply_tags(dataframe: pd.DataFrame, threshold: float) -> pd.DataFrame:
    tagged = dataframe.copy()
    tagged["is_hard_primary"] = tagged["score_margin"] <= threshold
    tagged["is_hard_secondary"] = tagged["predicted_label"] != tagged["label"]
    return tagged


def _train_sft_stage(args: argparse.Namespace, config: dict) -> None:
    prepare_dataset_artifacts(config)
    run_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "sft")
    save_run_metadata(
        run_dir,
        {
            "method": "sft",
            "seed": args.seed,
            "train_size": args.train_size,
            "data_allocation": args.allocation,
        },
    )

    source_train_df = load_prepared_subset(config, args.seed, args.train_size)
    allocation_payload = allocate_training_rows(source_train_df, config, seed=args.seed, data_allocation=args.allocation)
    train_df = allocation_payload["sft_train"]
    preference_source_df = allocation_payload["preference_source"]
    write_json(run_dir / "data_allocation.json", allocation_payload["summary"])
    train_df.to_csv(run_dir / "sft_train_split.csv", index=False)
    preference_source_df.to_csv(run_dir / "preference_source_split.csv", index=False)

    adapter_dir = train_sft(config, train_df, run_dir, seed=args.seed)
    test_df = load_prepared_split(config, "test")
    model, tokenizer = load_model_with_adapter(config, adapter_dir, trainable=False)
    set_global_seed(args.seed)

    predictions_train = score_dataframe(
        model,
        tokenizer,
        train_df,
        config,
        progress_label="sft-train",
    )
    predictions_preference_source = score_dataframe(
        model,
        tokenizer,
        preference_source_df,
        config,
        progress_label="sft-preference-source",
    )
    predictions_test = score_dataframe(
        model,
        tokenizer,
        test_df,
        config,
        progress_label="sft-test",
    )

    write_prediction_artifacts(predictions_train, run_dir, "train", config)
    write_prediction_artifacts(
        predictions_preference_source,
        run_dir,
        "preference_source",
        config,
    )
    write_prediction_artifacts(predictions_test, run_dir, "test", config)


def _tag_hard_cases(args: argparse.Namespace, config: dict) -> None:
    sft_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "sft")
    missing = [
        path.name
        for path in [
            sft_dir / "predictions_train.csv",
            sft_dir / "predictions_test.csv",
        ]
        if not path.exists()
    ]
    if missing:
        raise RuntimeError(
            f"Missing SFT prediction files in {sft_dir}. Run `python scripts/train.py sft` first. Missing: {missing}"
        )

    train_df = pd.read_csv(sft_dir / "predictions_train.csv")
    test_df = pd.read_csv(sft_dir / "predictions_test.csv")

    threshold = float(train_df["score_margin"].quantile(float(config["difficulty"]["primary"]["margin_quantile"])))
    write_json(
        sft_dir / "difficulty_definition.json",
        {
            "primary_method": "low_margin",
            "threshold_source": "sft train score_margin quantile",
            "threshold_quantile": config["difficulty"]["primary"]["margin_quantile"],
            "threshold_value": threshold,
            "secondary_method": "pilot_misclassified",
        },
    )

    tagged_test = _apply_tags(test_df, threshold)
    tagged_test.to_csv(sft_dir / "tagged_test_predictions.csv", index=False)


def _build_preferences(args: argparse.Namespace, config: dict) -> None:
    labels = canonical_label_ids(config)
    sft_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "sft")
    preferences_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "preferences")
    predictions_source_path = sft_dir / "predictions_preference_source.csv"
    if not predictions_source_path.exists():
        predictions_source_path = sft_dir / "predictions_train.csv"
    if not predictions_source_path.exists():
        raise RuntimeError(
            f"Missing {predictions_source_path}. Run `python scripts/train.py sft` first."
        )
    predictions_train = pd.read_csv(predictions_source_path)
    _write_preference_files(
        config, preferences_dir, predictions_train.to_dict("records"), args.seed, args.allocation,
        config["dpo"]["strategies"],
    )


def _build_base_preferences(config: dict, seed: int, train_size: str, allocation: str) -> Path:
    """Rebuild a cell's random_wrong, all_wrong and KTO preference files without SFT.

    These negatives depend only on the preference-source rows and the seed, so the files
    are the same as the main protocol's. hard_negative needs SFT scores and is left out.
    """
    prepare_dataset_artifacts(config)
    source_train_df = load_prepared_subset(config, seed, train_size)
    allocation_payload = allocate_training_rows(source_train_df, config, seed=seed, data_allocation=allocation)
    preferences_dir = create_stage_run_dir(config, seed, train_size, allocation, "preferences")
    strategies = [strategy for strategy in config["dpo"]["strategies"] if strategy != "hard_negative"]
    _write_preference_files(
        config, preferences_dir, allocation_payload["preference_source"].to_dict("records"), seed, allocation,
        strategies, rebuilt_without_sft=True,
    )
    return preferences_dir


def _write_preference_files(
    config: dict,
    preferences_dir: Path,
    records: list[dict],
    seed: int,
    allocation: str,
    strategies: list[str],
    rebuilt_without_sft: bool = False,
) -> None:
    labels = canonical_label_ids(config)
    rng = random.Random(seed)
    summaries: dict[str, dict[str, int | str]] = {}
    kto_strategy = str(config.get("kto", {}).get("dataset_strategy", "all_wrong"))
    kto_rows = []
    for record in records:
        gold_label = record["label"]
        for kto_row in build_kto_rows(record["text"], gold_label, config):
            kto_rows.append(
                {
                    "example_id": record["example_id"],
                    "gold_label": gold_label,
                    "completion_label": gold_label if bool(kto_row["label"]) else kto_row["completion"],
                    "completion_kind": "desirable" if bool(kto_row["label"]) else "undesirable",
                    "strategy": kto_strategy,
                    **kto_row,
                }
            )

    kto_output_df = pd.DataFrame(kto_rows)
    if not kto_output_df.empty:
        completion_map = {response: label for label, response in candidate_responses(config).items()}
        kto_output_df["completion_label"] = kto_output_df["completion"].map(completion_map)
    kto_output_df.to_csv(preferences_dir / f"kto_{kto_strategy}.csv", index=False)
    write_jsonl(preferences_dir / f"kto_{kto_strategy}.jsonl", kto_rows)
    summaries["kto"] = {
        "strategy": kto_strategy,
        "row_count": int(len(kto_output_df)),
        "desirable_row_count": int(kto_output_df["label"].sum()) if not kto_output_df.empty else 0,
        "undesirable_row_count": int((~kto_output_df["label"]).sum()) if not kto_output_df.empty else 0,
        "data_allocation": str(allocation),
    }

    tables: dict[str, pd.DataFrame] = {}
    for strategy in strategies:
        rows = []
        for record in records:
            gold_label = record["label"]
            rejected_labels = select_rejected_labels(
                strategy,
                gold_label,
                labels,
                rng,
                in_sample_record=record,
            )
            for rejected_label in rejected_labels:
                preference_row = {
                    "example_id": record["example_id"],
                    "gold_label": gold_label,
                    "rejected_label": rejected_label,
                    "strategy": strategy,
                }
                preference_row.update(build_preference_row(record["text"], gold_label, rejected_label, config))
                rows.append(preference_row)

        output_df = pd.DataFrame(rows)
        tables[strategy] = output_df
        output_df.to_csv(preferences_dir / f"{strategy}.csv", index=False)
        write_jsonl(preferences_dir / f"{strategy}.jsonl", rows)
        summaries[strategy] = {
            "row_count": int(len(output_df)),
            "source_example_count": int(output_df["example_id"].nunique()),
            "data_allocation": str(allocation),
        }

    # How often each single-negative strategy picks the same label as the in-sample
    # hard negative. Chance agreement for random_wrong is 1/(K-1).
    summaries["rejected_label_agreement_with_hard_negative"] = rejected_label_agreement(tables, "hard_negative")
    if rebuilt_without_sft:
        summaries["rebuilt_without_sft"] = True
    write_json(preferences_dir / "summary.json", summaries)


def _is_done(run_dir: Path) -> bool:
    return (Path(run_dir) / "predictions_test.csv").exists()


def _post_stage_settings(args: argparse.Namespace, config: dict, start_from: str, source_examples: int):
    learning_rate = getattr(args, "learning_rate", None)
    budget = stage_budget(config, start_from, source_examples)
    return learning_rate, budget


def _train_sft_continue_stage(args: argparse.Namespace, config: dict) -> None:
    """Control arm: continue the SFT adapter with the SFT objective.

    It uses the same rows, optimizer settings, learning rate and step budget as SFT->DPO,
    so any gain of SFT->DPO/KTO over this arm is due to the preference objective and not
    to extra training.
    """
    sft_dir, sft_adapter_dir, tagged_test_path = _sft_paths(config, args.seed, args.train_size, args.allocation)
    source_path = sft_dir / "preference_source_split.csv"
    if not sft_adapter_dir.exists() or not source_path.exists():
        raise RuntimeError(f"Missing SFT outputs in {sft_dir}. Run `python scripts/train.py sft` first.")
    if not tagged_test_path.exists():
        raise RuntimeError(f"Missing {tagged_test_path}. Run `python scripts/train.py tag-hard-cases` first.")

    source_df = pd.read_csv(source_path)
    learning_rate, budget = _post_stage_settings(args, config, "sft", len(source_df))
    run_dir = create_stage_run_dir(
        config,
        args.seed,
        args.train_size,
        args.allocation,
        f"sft_continued_from_sft{learning_rate_tag(learning_rate)}",
    )
    save_run_metadata(
        run_dir,
        {
            "method": "sft_sft",
            "seed": args.seed,
            "train_size": args.train_size,
            "preference_strategy": "na",
            "start_from": "sft",
            "data_allocation": args.allocation,
            "learning_rate_override": learning_rate,
            "budget": budget,
        },
    )
    dpo_cfg = config["dpo"]
    shared_keys = [
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "warmup_ratio",
        "weight_decay",
        "optim",
    ]
    stage_cfg = stage_overrides({key: dpo_cfg[key] for key in shared_keys if key in dpo_cfg}, learning_rate, budget)
    adapter_dir = train_sft(
        config,
        source_df,
        run_dir,
        seed=args.seed,
        init_adapter_dir=sft_adapter_dir,
        stage_cfg=stage_cfg,
    )
    _write_test_outputs(
        config,
        adapter_dir,
        run_dir,
        tagged_test_path,
        args.seed,
        progress_label="sft-continued-test",
        method="sft_sft",
        preference_strategy="na",
        allocation=args.allocation,
    )


def _write_test_outputs(
    config: dict,
    adapter_dir,
    run_dir,
    tagged_test_path,
    seed: int,
    progress_label: str,
    method: str,
    preference_strategy: str,
    allocation: str,
) -> None:
    model, tokenizer = load_model_with_adapter(config, adapter_dir, trainable=False)
    set_global_seed(seed)
    test_df = _test_frame(config, tagged_test_path)
    predictions_test = score_dataframe(
        model,
        tokenizer,
        test_df,
        config,
        progress_label=progress_label,
    )
    write_prediction_artifacts(predictions_test, run_dir, "test", config)
    write_json(
        run_dir / "metrics.json",
        {
            "metadata": {
                "method": method,
                "preference_strategy": preference_strategy,
                "data_allocation": allocation,
            },
            "test": compute_metrics_bundle(predictions_test, config),
        },
    )


def _train_dpo_stage(args: argparse.Namespace, config: dict) -> None:
    method = "dpo" if args.start_from == "base" else "sft_dpo"
    preferences_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "preferences")
    preference_path = preferences_dir / f"{args.preference_strategy}.csv"
    if not preference_path.exists():
        raise RuntimeError(f"Missing {preference_path}. Run `python scripts/train.py build-preferences` first.")
    preference_df = pd.read_csv(preference_path)
    learning_rate, budget = _post_stage_settings(
        args, config, args.start_from, int(preference_df["example_id"].nunique())
    )

    run_dir = create_stage_run_dir(
        config,
        args.seed,
        args.train_size,
        args.allocation,
        f"dpo_{args.preference_strategy}_from_{args.start_from}{learning_rate_tag(learning_rate)}",
    )
    save_run_metadata(
        run_dir,
        {
            "method": method,
            "seed": args.seed,
            "train_size": args.train_size,
            "preference_strategy": args.preference_strategy,
            "start_from": args.start_from,
            "data_allocation": args.allocation,
            "learning_rate_override": learning_rate,
            "budget": budget,
        },
    )

    _, sft_adapter_dir, tagged_test_path = _sft_paths(config, args.seed, args.train_size, args.allocation)
    if args.start_from == "sft" and not sft_adapter_dir.exists():
        raise RuntimeError(f"Missing SFT adapter directory {sft_adapter_dir}. Run `python scripts/train.py sft` first.")
    if args.start_from == "sft" and not tagged_test_path.exists():
        raise RuntimeError(f"Missing {tagged_test_path}. Run `python scripts/train.py tag-hard-cases` first.")

    adapter_dir = train_dpo(
        config,
        preference_df,
        run_dir,
        seed=args.seed,
        start_from=args.start_from,
        sft_adapter_dir=sft_adapter_dir if args.start_from == "sft" else None,
        learning_rate=learning_rate,
        budget=budget,
    )
    _write_test_outputs(
        config,
        adapter_dir,
        run_dir,
        tagged_test_path,
        args.seed,
        progress_label="dpo-test",
        method=method,
        preference_strategy=args.preference_strategy,
        allocation=args.allocation,
    )


def _train_kto_stage(args: argparse.Namespace, config: dict) -> None:
    dataset_strategy = str(args.dataset_strategy or config.get("kto", {}).get("dataset_strategy", "all_wrong"))
    expected_strategy = str(config.get("kto", {}).get("dataset_strategy", "all_wrong"))
    if dataset_strategy != expected_strategy:
        raise ValueError(f"Unsupported KTO dataset strategy: {dataset_strategy}. Expected {expected_strategy}.")

    method = "kto" if args.start_from == "base" else "sft_kto"
    preferences_dir = create_stage_run_dir(config, args.seed, args.train_size, args.allocation, "preferences")
    kto_path = preferences_dir / f"kto_{dataset_strategy}.csv"
    if not kto_path.exists():
        raise RuntimeError(f"Missing {kto_path}. Run `python scripts/train.py build-preferences` first.")
    kto_df = pd.read_csv(kto_path)
    learning_rate, budget = _post_stage_settings(args, config, args.start_from, int(kto_df["example_id"].nunique()))

    run_dir = create_stage_run_dir(
        config,
        args.seed,
        args.train_size,
        args.allocation,
        f"kto_{dataset_strategy}_from_{args.start_from}{learning_rate_tag(learning_rate)}",
    )
    save_run_metadata(
        run_dir,
        {
            "method": method,
            "seed": args.seed,
            "train_size": args.train_size,
            "preference_strategy": dataset_strategy,
            "start_from": args.start_from,
            "data_allocation": args.allocation,
            "learning_rate_override": learning_rate,
            "budget": budget,
        },
    )

    _, sft_adapter_dir, tagged_test_path = _sft_paths(config, args.seed, args.train_size, args.allocation)
    if args.start_from == "sft" and not sft_adapter_dir.exists():
        raise RuntimeError(f"Missing SFT adapter directory {sft_adapter_dir}. Run `python scripts/train.py sft` first.")
    if args.start_from == "sft" and not tagged_test_path.exists():
        raise RuntimeError(f"Missing {tagged_test_path}. Run `python scripts/train.py tag-hard-cases` first.")

    adapter_dir = train_kto(
        config,
        kto_df,
        run_dir,
        seed=args.seed,
        start_from=args.start_from,
        sft_adapter_dir=sft_adapter_dir if args.start_from == "sft" else None,
        learning_rate=learning_rate,
        budget=budget,
    )
    _write_test_outputs(
        config,
        adapter_dir,
        run_dir,
        tagged_test_path,
        args.seed,
        progress_label="kto-test",
        method=method,
        preference_strategy=dataset_strategy,
        allocation=args.allocation,
    )


def _run(script_name: str, *script_args: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / script_name
    command = [sys.executable, str(script_path), *script_args]
    # Start/stop time and GPU energy of each stage, when BEYOND_SFT_STAGE_LEDGER is set.
    named_args = list(script_args) if script_name == "train.py" else [script_name.removesuffix(".py"), *script_args]
    with ledger_stage(stage_label(named_args), script_name, list(script_args)):
        subprocess.run(command, check=True)


def _selected_task_args(args: argparse.Namespace) -> list[str]:
    return ["--task", str(args.task)] if getattr(args, "task", None) else []


def _run_full(args: argparse.Namespace, config: dict) -> None:
    manifest = prepare_dataset_artifacts(config)
    available_sizes = manifest["available_train_sizes"]
    strategies = ["hard_negative"]
    if args.include_random_wrong:
        strategies.append("random_wrong")

    task_args = _selected_task_args(args)
    _run("prepare_data.py", "--config", args.config, *task_args)
    _run("score.py", "--config", args.config, *task_args)

    for seed in config["task"]["subset_seeds"]:
        for train_size in available_sizes:
            for allocation in data_allocation_variants(config):
                _run(
                    "train.py",
                    "sft",
                    "--config",
                    args.config,
                    *task_args,
                    "--seed",
                    str(seed),
                    "--train-size",
                    str(train_size),
                    "--allocation",
                    allocation,
                )
                _run(
                    "train.py",
                    "tag-hard-cases",
                    "--config",
                    args.config,
                    *task_args,
                    "--seed",
                    str(seed),
                    "--train-size",
                    str(train_size),
                    "--allocation",
                    allocation,
                )
                _run(
                    "train.py",
                    "build-preferences",
                    "--config",
                    args.config,
                    *task_args,
                    "--seed",
                    str(seed),
                    "--train-size",
                    str(train_size),
                    "--allocation",
                    allocation,
                )
                for strategy in strategies:
                    if allocation == "shared":
                        _run(
                            "train.py",
                            "dpo",
                            "--config",
                            args.config,
                            *task_args,
                            "--seed",
                            str(seed),
                            "--train-size",
                            str(train_size),
                            "--preference-strategy",
                            strategy,
                            "--start-from",
                            "base",
                            "--allocation",
                            allocation,
                        )
                    _run(
                        "train.py",
                        "dpo",
                        "--config",
                        args.config,
                        *task_args,
                        "--seed",
                        str(seed),
                        "--train-size",
                        str(train_size),
                        "--preference-strategy",
                        strategy,
                        "--start-from",
                        "sft",
                        "--allocation",
                        allocation,
                    )
                if allocation == "shared":
                    _run(
                        "train.py",
                        "kto",
                        "--config",
                        args.config,
                        *task_args,
                        "--seed",
                        str(seed),
                        "--train-size",
                        str(train_size),
                        "--start-from",
                        "base",
                        "--allocation",
                        allocation,
                    )
                _run(
                    "train.py",
                    "kto",
                    "--config",
                    args.config,
                    *task_args,
                    "--seed",
                    str(seed),
                    "--train-size",
                    str(train_size),
                    "--start-from",
                    "sft",
                    "--allocation",
                    allocation,
                )

    _run("aggregate.py", "--config", args.config, *task_args)


def _run_from_base(args: argparse.Namespace, config: dict) -> None:
    """Cold-start check: DPO and KTO trained directly from the base model, without SFT.

    Uses the preference files of the main protocol, with the SFT stage's steps and batch
    size. A cell whose files are missing gets them rebuilt from its training rows and seed,
    which gives the same negatives; nothing is trained or scored with SFT here. hard_negative
    is left out because its negatives come from SFT predictions.
    """
    base = ["--config", args.config, *_selected_task_args(args)]
    seeds = args.seeds or config["task"]["subset_seeds"]
    if not args.train_sizes:
        raise SystemExit("--from-base needs --train-sizes")
    learning_rates = args.learning_rates or post_learning_rates(config)
    kto_strategy = str(config.get("kto", {}).get("dataset_strategy", "all_wrong"))
    cells = [(seed, size) for size in args.train_sizes for seed in seeds]

    needed = [f"{name}.csv" for name in [*FROM_BASE_STRATEGIES, f"kto_{kto_strategy}"]]
    baseline_dir = resolve_path(config["project"]["outputs_root"]) / "runs" / "baseline"
    if not (baseline_dir / "predictions_test.csv").exists():
        _run("score.py", *base)  # zero-shot reference, deterministic
    for seed, size in cells:
        preferences_dir = create_stage_run_dir(config, seed, size, "shared", "preferences")
        if not all((preferences_dir / name).exists() for name in needed):
            print(f"Rebuilding preference files for seed {seed}, size {size}", flush=True)
            _build_base_preferences(config, seed, str(size), "shared")

    for seed, size in cells:
        cell = [*base, "--seed", str(seed), "--train-size", str(size), "--allocation", "shared"]
        for learning_rate in learning_rates:
            tag = learning_rate_tag(learning_rate)
            lr_args = [] if learning_rate is None else ["--learning-rate", str(learning_rate)]
            for strategy in FROM_BASE_STRATEGIES:
                if not _is_done(create_stage_run_dir(config, seed, size, "shared", f"dpo_{strategy}_from_base{tag}")):
                    _run("train.py", "dpo", *cell, *lr_args, "--preference-strategy", strategy, "--start-from", "base")
            if not _is_done(create_stage_run_dir(config, seed, size, "shared", f"kto_{kto_strategy}_from_base{tag}")):
                _run("train.py", "kto", *cell, *lr_args, "--start-from", "base")

    # Only the from-base tables: the main tables stay as the main protocol wrote them.
    _run("stats.py", *base, "--from-base-only")


def _run_protocol(args: argparse.Namespace, config: dict) -> None:
    """Revision grid: seeds x train sizes x learning rates, with the continued-SFT control.

    Every stage is skipped when its test predictions already exist, so the command can
    be re-run after an interruption (time limit, requeue).
    """
    if getattr(args, "from_base", False):
        _run_from_base(args, config)
        return
    manifest = prepare_dataset_artifacts(config)
    task_args = _selected_task_args(args)
    base = ["--config", args.config, *task_args]
    baseline_dir = resolve_path(config["project"]["outputs_root"]) / "runs" / "baseline"
    if not (baseline_dir / "predictions_test.csv").exists():
        _run("score.py", *base)

    seeds = args.seeds or config["task"]["subset_seeds"]
    train_sizes = args.train_sizes or manifest["available_train_sizes"]
    learning_rates = args.learning_rates or post_learning_rates(config)
    kto_strategy = str(config.get("kto", {}).get("dataset_strategy", "all_wrong"))
    post_methods = set(args.post_methods or POST_METHODS)

    for seed in seeds:
        for train_size in train_sizes:
            for allocation in data_allocation_variants(config):
                cell = [*base, "--seed", str(seed), "--train-size", str(train_size), "--allocation", allocation]

                def stage_dir(name: str) -> Path:
                    return create_stage_run_dir(config, seed, train_size, allocation, name)

                sft_dir = stage_dir("sft")
                if not _is_done(sft_dir):
                    _run("train.py", "sft", *cell)
                _run("train.py", "tag-hard-cases", *cell)
                _run("train.py", "build-preferences", *cell)

                for learning_rate in learning_rates:
                    tag = learning_rate_tag(learning_rate)
                    lr_args = [] if learning_rate is None else ["--learning-rate", str(learning_rate)]

                    if "sft-continue" in post_methods and not _is_done(stage_dir(f"sft_continued_from_sft{tag}")):
                        _run("train.py", "sft-continue", *cell, *lr_args)

                    dpo_runs = [(strategy, "sft") for strategy in config["dpo"]["strategies"]] if "dpo" in post_methods else []
                    if "dpo" in post_methods and allocation == "shared" and not args.skip_base_start:
                        dpo_runs.append(("random_wrong", "base"))
                    for strategy, start_from in dpo_runs:
                        if _is_done(stage_dir(f"dpo_{strategy}_from_{start_from}{tag}")):
                            continue
                        _run(
                            "train.py", "dpo", *cell, *lr_args,
                            "--preference-strategy", strategy, "--start-from", start_from,
                        )

                    kto_starts = ["sft"] if "kto" in post_methods else []
                    if "kto" in post_methods and allocation == "shared" and not args.skip_base_start:
                        kto_starts.append("base")
                    for start_from in kto_starts:
                        if _is_done(stage_dir(f"kto_{kto_strategy}_from_{start_from}{tag}")):
                            continue
                        _run("train.py", "kto", *cell, *lr_args, "--start-from", start_from)

    _run("stats.py", *base)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and orchestrate SFT, DPO, and KTO experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sft_parser = subparsers.add_parser("sft", description="Train one SFT run.")
    sft_parser.add_argument("--config", default=DEFAULT_CONFIG)
    sft_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    sft_parser.add_argument("--seed", type=int, required=True)
    sft_parser.add_argument("--train-size", required=True)
    sft_parser.add_argument("--allocation", default="shared")

    tag_parser = subparsers.add_parser("tag-hard-cases", description="Tag hard test cases from SFT predictions.")
    tag_parser.add_argument("--config", default=DEFAULT_CONFIG)
    tag_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    tag_parser.add_argument("--seed", type=int, required=True)
    tag_parser.add_argument("--train-size", required=True)
    tag_parser.add_argument("--allocation", default="shared")

    preference_parser = subparsers.add_parser("build-preferences", description="Build DPO/KTO datasets from SFT predictions.")
    preference_parser.add_argument("--config", default=DEFAULT_CONFIG)
    preference_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    preference_parser.add_argument("--seed", type=int, required=True)
    preference_parser.add_argument("--train-size", required=True)
    preference_parser.add_argument("--allocation", default="shared")

    dpo_parser = subparsers.add_parser("dpo", description="Train DPO or SFT->DPO.")
    dpo_parser.add_argument("--config", default=DEFAULT_CONFIG)
    dpo_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    dpo_parser.add_argument("--seed", type=int, required=True)
    dpo_parser.add_argument("--train-size", required=True)
    dpo_parser.add_argument("--preference-strategy", required=True, choices=DPO_STRATEGIES)
    dpo_parser.add_argument("--start-from", required=True, choices=["base", "sft"])
    dpo_parser.add_argument("--allocation", default="shared")
    dpo_parser.add_argument("--learning-rate", type=float, default=None)

    kto_parser = subparsers.add_parser("kto", description="Train KTO or SFT->KTO.")
    kto_parser.add_argument("--config", default=DEFAULT_CONFIG)
    kto_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    kto_parser.add_argument("--seed", type=int, required=True)
    kto_parser.add_argument("--train-size", required=True)
    kto_parser.add_argument("--dataset-strategy", default=None)
    kto_parser.add_argument("--start-from", required=True, choices=["base", "sft"])
    kto_parser.add_argument("--allocation", default="shared")
    kto_parser.add_argument("--learning-rate", type=float, default=None)

    for name, description in [
        ("sft-continue", "Control arm: continue SFT with the post-training budget."),
    ]:
        extra_parser = subparsers.add_parser(name, description=description)
        extra_parser.add_argument("--config", default=DEFAULT_CONFIG)
        extra_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
        extra_parser.add_argument("--seed", type=int, required=True)
        extra_parser.add_argument("--train-size", required=True)
        extra_parser.add_argument("--allocation", default="shared")
        if name == "sft-continue":
            extra_parser.add_argument("--learning-rate", type=float, default=None)

    protocol_parser = subparsers.add_parser("protocol", description="Run the revision experiment grid.")
    protocol_parser.add_argument("--config", default="configs/llama31_revision.yaml")
    protocol_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    protocol_parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Subset of seeds to run.")
    protocol_parser.add_argument("--train-sizes", nargs="*", default=None, help="Subset of train sizes to run.")
    protocol_parser.add_argument("--learning-rates", type=float, nargs="*", default=None)
    protocol_parser.add_argument("--skip-base-start", action="store_true", help="Skip DPO/KTO without prior SFT.")
    protocol_parser.add_argument(
        "--from-base", action="store_true", help="Only DPO/KTO from the base model, without SFT (cold-start check)."
    )
    protocol_parser.add_argument(
        "--post-methods",
        nargs="*",
        choices=POST_METHODS,
        default=None,
        help="Stages after SFT to run (default: all). E.g. --post-methods dpo for a zero-shot/SFT/DPO smoke test.",
    )

    full_parser = subparsers.add_parser("full", description="Run the full configured experiment grid.")
    full_parser.add_argument("--config", default=DEFAULT_CONFIG)
    full_parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    full_parser.add_argument("--include-random-wrong", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config, task_key=getattr(args, "task", None))

    if args.command == "sft":
        _train_sft_stage(args, config)
    elif args.command == "tag-hard-cases":
        _tag_hard_cases(args, config)
    elif args.command == "build-preferences":
        _build_preferences(args, config)
    elif args.command == "dpo":
        _train_dpo_stage(args, config)
    elif args.command == "kto":
        _train_kto_stage(args, config)
    elif args.command == "sft-continue":
        _train_sft_continue_stage(args, config)
    elif args.command == "full":
        _run_full(args, config)
    elif args.command == "protocol":
        _run_protocol(args, config)
    else:
        raise ValueError(f"Unsupported train command: {args.command}")


if __name__ == "__main__":
    main()
