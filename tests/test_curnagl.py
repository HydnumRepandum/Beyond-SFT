"""Cluster tooling: checkpoint resume, provenance records, footprint and cost estimate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from topic_alignment.config import load_config
from topic_alignment.provenance import integrate_power_csv, ledger_stage, read_jsonl, stage_label
from topic_alignment.training import _strategy_kwargs, last_checkpoint

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

BOOKKEEPING = {"save_strategy", "save_steps", "save_total_limit"}


@pytest.mark.parametrize("model", ["llama31", "gemma3"])
def test_curnagl_config_runs_the_same_experiment_as_the_revision(model):
    for task in ["ds4_task2", "ds1_task6", "ds3_task6"]:
        revision = load_config(f"configs/{model}_revision.yaml", task_key=task)
        cluster = load_config(f"configs/{model}_curnagl.yaml", task_key=task)
        for section in ["model", "peft", "format", "difficulty", "inference"]:
            assert cluster.get(section) == revision.get(section), section
        for section in ["sft", "dpo", "kto"]:
            strip = lambda cfg: {k: v for k, v in cfg.items() if k not in BOOKKEEPING}  # noqa: E731
            assert strip(cluster[section]) == strip(revision[section]), section
            assert cluster[section]["save_strategy"] == "steps"
        assert {k: v for k, v in cluster["protocol"].items() if k != "seeds"} == {
            k: v for k, v in revision["protocol"].items() if k != "seeds"
        }
        assert cluster["task"]["subset_seeds"] == [11, 22, 33]
        assert cluster["tracking"]["enabled"] is True


def test_last_checkpoint_takes_the_newest_complete_one(tmp_path):
    trainer = tmp_path / "trainer"
    assert last_checkpoint(trainer) is None
    for step, complete in [(25, True), (50, True), (75, False)]:
        folder = trainer / f"checkpoint-{step}"
        folder.mkdir(parents=True)
        if complete:
            (folder / "trainer_state.json").write_text("{}")
    assert last_checkpoint(trainer) == str(trainer / "checkpoint-50")


def test_save_steps_only_passed_with_the_steps_strategy():
    class Args:
        def __init__(self, eval_strategy=None, save_strategy=None, save_steps=None, do_eval=None):
            pass

    assert _strategy_kwargs(Args, "no", "steps", 25)["save_steps"] == 25
    assert "save_steps" not in _strategy_kwargs(Args, "no", "epoch", 25)
    assert "save_steps" not in _strategy_kwargs(Args, "no", "steps", None)


def test_ledger_records_start_and_end_and_failures(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    with ledger_stage("unused", "x.py", []):  # no env var: nothing written
        pass
    assert not ledger.exists()

    monkeypatch.setenv("BEYOND_SFT_STAGE_LEDGER", str(ledger))
    with ledger_stage("sft seed=11", "train.py", ["sft", "--seed", "11"]):
        pass
    with pytest.raises(RuntimeError):
        with ledger_stage("dpo seed=11", "train.py", ["dpo"]):
            raise RuntimeError("boom")
    rows = read_jsonl(ledger)
    assert [(row["event"], row["stage"]) for row in rows] == [
        ("start", "sft seed=11"),
        ("end", "sft seed=11"),
        ("start", "dpo seed=11"),
        ("end", "dpo seed=11"),
    ]
    assert rows[1]["status"] == "completed" and rows[3]["status"] == "failed"
    assert rows[1]["duration_s"] >= 0


def test_stage_label_names_the_run():
    args = ["dpo", "--config", "c.yaml", "--seed", "11", "--train-size", "1000", "--learning-rate", "0.0001",
            "--preference-strategy", "hard_negative", "--start-from", "sft"]
    assert stage_label(args) == "dpo seed=11 train-size=1000 preference-strategy=hard_negative start-from=sft learning-rate=0.0001"


def test_power_log_integration(tmp_path):
    log = tmp_path / "power.csv"
    lines = ["# header"] + [f"{t},100,300" for t in range(0, 3601, 5)]
    lines += [f"{t},100,300" for t in range(10000, 10061, 5)]  # after a gap: not bridged
    log.write_text("\n".join(lines))
    result = integrate_power_csv(log)
    assert result["gpu_energy_kwh"] == pytest.approx(0.1 + 100 * 60 / 3.6e6)
    assert result["module_energy_kwh"] == pytest.approx(3 * result["gpu_energy_kwh"])
    assert result["gpu_power_mean_w"] == 100


def _manifest(*args, env=None):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_manifest.py"), *args],
        cwd=REPO, capture_output=True, text=True, env=env, check=False,
    )


def test_manifest_start_end_and_footprint(tmp_path):
    task_dir = tmp_path / "ds4_task2"
    attempt = task_dir / "attempt_1_r0"
    assert _manifest("start", "--attempt-dir", str(attempt), "--task", "ds4_task2",
                     "--hash-file", "configs/llama31_curnagl.yaml").returncode == 0
    start = json.loads((attempt / "manifest_start.json").read_text())
    assert start["environment"]["git"]["commit"]
    assert start["environment"]["python"]["key_packages"]["pandas"]
    assert start["environment"]["files_sha256"]["configs/llama31_curnagl.yaml"]
    assert "COMET_API_KEY" not in json.dumps(start["environment"]["environment"]).replace("<redacted>", "")

    (attempt / "power.csv").write_text("\n".join(f"{t},200,500" for t in range(0, 721, 5)))
    assert _manifest("end", "--attempt-dir", str(attempt), "--task-dir", str(task_dir),
                     "--status", "completed").returncode == 0
    end = json.loads((attempt / "manifest_end.json").read_text())
    assert end["status"] == "completed" and end["end_utc"] and end["duration_s"] >= 0
    assert read_jsonl(task_dir / "attempts.jsonl")[0]["module_energy_kwh_sampled"] == pytest.approx(0.1)

    result = _manifest("footprint", "--task-dir", str(task_dir))
    assert result.returncode == 0, result.stderr
    report = json.loads((task_dir / "footprint.json").read_text())
    assert report["totals"]["it_energy_kwh"] == pytest.approx(0.1)
    assert "co2e_kg" not in report["totals"] and "facility_energy_kwh" not in report["totals"]
    assert "pue" not in report["assumptions"]
    assert (task_dir / "footprint.md").exists()


def test_manifest_step_passes_on_the_exit_code(tmp_path):
    env = {**os.environ, "BEYOND_SFT_STAGE_LEDGER": str(tmp_path / "ledger.jsonl")}
    ok = _manifest("step", "--name", "ok", "--", sys.executable, "-c", "pass", env=env)
    bad = _manifest("step", "--name", "bad", "--", sys.executable, "-c", "raise SystemExit(3)", env=env)
    assert ok.returncode == 0 and bad.returncode == 3
    ends = [row for row in read_jsonl(tmp_path / "ledger.jsonl") if row["event"] == "end"]
    assert [(row["stage"], row["status"], row["level"]) for row in ends] == [("ok", "completed", "step"), ("bad", "failed", "step")]


def test_cost_estimate_covers_the_whole_grid_and_calibrates(tmp_path):
    import estimate_cost

    stages, info = estimate_cost.plan("configs/llama31_curnagl.yaml", "ds4_task2", 1000, 3, 3, 5)
    kinds = [stage.kind for stage in stages]
    assert kinds.count("dpo") == 3 * 3 * 3 and "oof-score" not in kinds
    assert kinds.count("kto") == 9 and kinds.count("sft-continue") == 9 and kinds.count("sft") == 3
    assert info["sft_steps"] == 375 and info["post_steps"] == 125
    hours = sum(stage.seconds for stage in stages) / 3600
    assert 5 < hours < 60

    # A ledger where every DPO took twice the predicted time doubles the DPO estimate.
    predicted, counts = estimate_cost._per_kind(stages)
    ledger = tmp_path / "stage_ledger.jsonl"
    mean_dpo = predicted["dpo"] / counts["dpo"]
    ledger.write_text("\n".join(
        json.dumps({"event": "end", "level": "stage", "status": "completed",
                    "stage": "dpo seed=11 preference-strategy=hard_negative", "duration_s": 2 * mean_dpo})
        for _ in range(4)
    ))
    factors = estimate_cost.calibration_factors(tmp_path, predicted, counts)
    assert factors == {"dpo": pytest.approx(2.0)}
    assert estimate_cost.walltime(10, 1.5) == "15:00:00"


def test_protocol_smoke_runs_only_zero_shot_sft_and_dpo(tmp_path, monkeypatch):
    import argparse

    import train

    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        f"extends: {REPO / 'configs' / 'llama31_curnagl.yaml'}\n"
        f"project:\n  outputs_root: {tmp_path / 'outputs'}\n  results_root: {tmp_path / 'results'}\n"
        "tracking:\n  enabled: false\n"
    )
    config = load_config(str(runtime), task_key="ds4_task2")
    calls = []
    monkeypatch.setattr(train, "_run", lambda script, *args: calls.append((script, args[0] if script == "train.py" else None)))
    args = argparse.Namespace(
        config=str(runtime), task="ds4_task2", seeds=[11], train_sizes=["50"], learning_rates=[1e-4],
        skip_base_start=True, post_methods=["dpo"],
    )
    train._run_protocol(args, config)
    commands = [command or script for script, command in calls]
    assert commands[0] == "score.py"  # zero-shot baseline
    assert commands[1:4] == ["sft", "tag-hard-cases", "build-preferences"]
    assert "oof-score" not in commands
    assert commands.count("dpo") == 3
    assert "kto" not in commands and "sft-continue" not in commands
    assert commands[-1] == "stats.py"


def test_estimate_for_added_sizes_skips_zero_shot_and_generation():
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    def walltime(*extra):
        out = subprocess.run(
            [sys.executable, "scripts/estimate_cost.py", "--task", "ds4_task2", "--print-walltime", *extra],
            cwd=REPO, env=env, capture_output=True, text=True, check=True,
        ).stdout.split()[-1]
        hours, minutes, _ = map(int, out.split(":"))
        return hours * 60 + minutes
    added = walltime("--train-size", "50", "100", "250", "500", "--added-sizes")
    with_generation = walltime("--train-size", "50", "100", "250", "500")
    assert added < with_generation
    assert 0 < added


def test_task_samples_dir_matches_the_provided_folders():
    for task in ("ds1_task6", "ds3_task6", "ds4_task2"):
        folder = subprocess.run(
            ["bash", "-c", f"source hpc/curnagl/config.env >/dev/null 2>&1; task_samples_dir {task}"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert (REPO / "data" / "raw_or_samples" / folder / f"{folder}_train_set_50.csv").exists()


def test_gemma_runs_the_llama_protocol_with_its_own_model():
    for task in ["ds4_task2", "ds1_task6", "ds3_task6"]:
        llama = load_config("configs/llama31_curnagl.yaml", task_key=task)
        gemma = load_config("configs/gemma3_curnagl.yaml", task_key=task)
        assert gemma["model"]["base_model_id"] == "unsloth/gemma-3-12b-it-qat-unsloth-bnb-4bit"
        assert gemma["model"]["model_backend"] == "vision"
        for section in ["protocol", "sft", "dpo", "kto", "task", "peft", "format", "inference"]:
            assert gemma[section] == llama[section], section
        assert gemma["project"]["outputs_root"] != llama["project"]["outputs_root"]


def _config_env(command):
    return subprocess.run(
        ["bash", "-c", f"source hpc/curnagl/config.env >/dev/null 2>&1; {command}"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout.strip()


def test_model_names_in_the_cluster_scripts():
    assert _config_env("model_run_id llama31 ds4_task2") == "ds4_task2"
    assert _config_env("model_run_id gemma3 ds4_task2") == "gemma3__ds4_task2"
    assert _config_env("comet_project llama31 ds4_task2 full") == "beyond-sft-curnagl-ds4-task2"
    assert _config_env("comet_project gemma3 ds1_task6 smoke") == "beyond-sft-curnagl-gemma3-ds1-task6-smoke"
    for model in ("llama31", "gemma3"):
        config = load_config(f"configs/{model}_curnagl.yaml", task_key="ds4_task2")
        assert _config_env(f"model_base_id {model}") == config["model"]["base_model_id"]


def test_gemma_estimate_scales_a_llama_calibration(tmp_path):
    import estimate_cost

    assert estimate_cost.run_task("gemma3__ds1_task6__sizes_50-100") == "ds1_task6"
    llama, _ = estimate_cost.plan("configs/llama31_curnagl.yaml", "ds4_task2", 1000, 3, 3, 5)
    gemma, info = estimate_cost.plan("configs/gemma3_curnagl.yaml", "ds4_task2", 1000, 3, 3, 5)
    scale = info["model_relative_cost"]
    assert scale > 1
    llama_dpo, gemma_dpo = (sum(s.seconds for s in stages if s.kind == "dpo") for stages in (llama, gemma))
    assert gemma_dpo == pytest.approx(scale * llama_dpo)

    # A Llama ledger at exactly the predicted times: Gemma's estimate stays Llama's x scale.
    predicted, counts = estimate_cost._per_kind(llama)
    run = tmp_path / "ds4_task2"
    run.mkdir()
    (run / "stage_ledger.jsonl").write_text("\n".join(
        json.dumps({"event": "end", "level": "stage", "status": "completed",
                    "stage": "dpo seed=11", "duration_s": predicted["dpo"] / counts["dpo"]})
        for _ in range(3)
    ))
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    def hours(*args):
        out = subprocess.run(
            [sys.executable, "scripts/estimate_cost.py", "--task", "ds4_task2", "--quiet", *args],
            cwd=REPO, env=env, capture_output=True, text=True, check=True,
        ).stdout
        return float(out.split("GPU time      : ")[1].split(" h")[0])
    calibrated = hours("--config", "configs/gemma3_curnagl.yaml", "--calibrate", str(run),
                       "--calibration-config", "configs/llama31_curnagl.yaml")
    assert calibrated == pytest.approx(hours("--config", "configs/gemma3_curnagl.yaml"), abs=0.15)


def _from_base_args(tmp_path):
    import argparse

    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        f"extends: {REPO / 'configs' / 'gemma3_curnagl.yaml'}\n"
        f"project:\n  outputs_root: {tmp_path / 'outputs'}\n  results_root: {tmp_path / 'results'}\n"
        "tracking:\n  enabled: false\n"
    )
    config = load_config(str(runtime), task_key="ds4_task2")
    args = argparse.Namespace(config=str(runtime), task="ds4_task2", seeds=[11], train_sizes=["50", "100"],
                              learning_rates=[1e-4, 2e-4], skip_base_start=False, post_methods=None, from_base=True)
    return args, config


def test_from_base_trains_dpo_and_kto_without_any_sft(tmp_path, monkeypatch):
    import train
    from topic_alignment.utils import resolve_path

    args, config = _from_base_args(tmp_path)
    calls, rebuilt = [], []
    monkeypatch.setattr(train, "_run", lambda script, *rest: calls.append((script, *rest)))

    cells = {}
    for size in args.train_sizes:
        cells[size] = resolve_path(config["project"]["outputs_root"]) / "runs/seed_11" / f"train_{size}" / "allocation_shared"
    # Size 50 has the main protocol's files; size 100 lost them and gets them rebuilt, without any SFT file.
    for name in ["random_wrong.csv", "all_wrong.csv", "kto_all_wrong.csv"]:
        (cells["50"] / "preferences").mkdir(parents=True, exist_ok=True)
        (cells["50"] / "preferences" / name).write_text("x")
    monkeypatch.setattr(train, "_build_base_preferences", lambda config, seed, size, allocation: rebuilt.append((seed, size)))
    done = cells["50"] / "kto_all_wrong_from_base__lr2e-4"
    done.mkdir()
    (done / "predictions_test.csv").write_text("x")
    train._run_protocol(args, config)
    assert rebuilt == [(11, "100")]
    # The zero-shot reference is scored again when it is missing; stats write only the from-base tables.
    assert [call[0] for call in calls] == ["score.py"] + ["train.py"] * 11 + ["stats.py"]
    assert calls[-1][-1] == "--from-base-only"  # 2 sizes x 2 rates x 3, minus the finished one
    for call in calls[1:-1]:
        assert call[1] in {"dpo", "kto"} and call[call.index("--start-from") + 1] == "base"
        assert "hard_negative" not in call


def test_from_base_estimate_has_only_dpo_and_kto():
    import estimate_cost

    stages, info = estimate_cost.plan("configs/gemma3_curnagl.yaml", "ds4_task2", 50, 3, 4, 5, from_base=True)
    kinds = [stage.kind for stage in stages]
    assert (kinds.count("dpo"), kinds.count("kto"), kinds.count("cpu"), len(kinds)) == (24, 12, 1, 37)
    assert info["steps"] == 19


def test_from_base_statistics_stay_out_of_the_main_tables(tmp_path):
    import numpy as np
    import pandas as pd

    from topic_alignment.config import canonical_label_ids, learning_rate_tag
    from topic_alignment.stats import collect_runs, write_statistics
    from topic_alignment.utils import resolve_path

    _, config = _from_base_args(tmp_path)
    runs_root = resolve_path(config["project"]["outputs_root"]) / "runs"
    labels = canonical_label_ids(config)
    rng = np.random.default_rng(0)
    gold = rng.choice(labels, size=120)

    def write(folder, accuracy, metadata=None):
        folder.mkdir(parents=True)
        guess = np.where(rng.random(120) < accuracy, gold, labels[0])
        pd.DataFrame({"example_id": range(120), "label": gold, "predicted_label": guess}).to_csv(
            folder / "predictions_test.csv", index=False)
        if metadata:
            (folder / "metadata.json").write_text(json.dumps(
                {"train_size": "50", "data_allocation": "shared", **metadata}))

    write(runs_root / "baseline", 0.2)
    for seed in (11, 22, 33):
        cell = runs_root / f"seed_{seed}" / "train_50" / "allocation_shared"
        write(cell / "sft", 0.8, {"method": "sft", "seed": seed})
        for rate in (1e-4, 2e-4):
            tag = learning_rate_tag(rate)
            for method, strategy in (("dpo", "all_wrong"), ("kto", "all_wrong")):
                shared = {"seed": seed, "preference_strategy": strategy, "learning_rate_override": rate}
                write(cell / f"{method}_{strategy}_from_base{tag}", 0.9 if method == "dpo" else 0.2, {"method": method, **shared})
                if rate == 1e-4:
                    write(cell / f"{method}_{strategy}_from_sft{tag}", 0.8, {"method": f"sft_{method}", **shared})
            if rate == 1e-4:
                write(cell / f"sft_continued_from_sft{tag}", 0.8, {"method": "sft_sft", "seed": seed, "learning_rate_override": rate})

    assert not set(collect_runs(config)["method"]) & {"dpo", "kto"}
    outputs = write_statistics(config, n_boot=200)
    for key in ("summary", "contrasts_vs_sft", "contrasts_vs_sft_sft"):
        assert not set(pd.read_csv(outputs[key])["method"]) & {"dpo", "kto"}, key

    tables = {name: pd.read_csv(outputs[f"from_base_contrasts_vs_{name}"]) for name in ("zero_shot", "sft", "after_sft")}
    assert {name: len(table) for name, table in tables.items()} == {"zero_shot": 4, "sft": 4, "after_sft": 2}
    for table in tables.values():
        assert set(table["method"]) == {"dpo", "kto"} and (table["seed_count"] == 3).all()
    dpo = tables["zero_shot"].query("method == 'dpo'")
    assert (dpo["accuracy_ci_low"] > 0.2).all()
    pairs = set(zip(tables["after_sft"]["method"], tables["after_sft"]["reference"]))
    assert pairs == {("dpo", "sft_dpo"), ("kto", "sft_kto")}

    # Direct DPO-vs-KTO test, matched on seed, size and learning rate.
    main = pd.read_csv(outputs["contrasts_dpo_vs_kto"])
    assert list(zip(main["method"], main["preference_strategy"], main["reference"])) == [("sft_dpo", "all_wrong", "sft_kto")]
    assert (main["seed_count"] == 3).all()
    from_base = pd.read_csv(outputs["from_base_contrasts_vs_kto"])
    assert set(from_base["method"]) == {"dpo"} and set(from_base["reference"]) == {"kto"}
    assert sorted(from_base["learning_rate"].astype(str)) == ["0.0001", "0.0002"]
    assert (from_base["accuracy_ci_low"] > 0.4).all() and (from_base["accuracy_p_holm"] < 0.05).all()
    best = pd.read_csv(outputs["contrasts_dpo_vs_kto_best_rate"], dtype={"learning_rates": str})
    assert len(best) == 1 and best["learning_rates"].iloc[0] == "0.0001"
    from_base_best = pd.read_csv(outputs["from_base_contrasts_vs_kto_best_rate"], dtype={"learning_rates": str})
    assert len(from_base_best) == 1 and from_base_best["learning_rates"].iloc[0] == "0.0001 0.0002"
    assert (from_base_best["accuracy_ci_low"] > 0.4).all()


def test_best_rate_bootstrap_picks_each_methods_own_best_rate():
    import numpy as np

    from topic_alignment.stats import best_rate_bootstrap

    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 3, size=200)

    def predictions(accuracy):
        return np.where(rng.random(200) < accuracy, y_true, (y_true + 1) % 3)

    # Treatment is best at its second rate, reference at its first; best-vs-best is about 0.
    seeds = [(y_true, np.stack([predictions(0.3), predictions(0.8)]), np.stack([predictions(0.8), predictions(0.3)]))
             for _ in range(3)]
    result = best_rate_bootstrap(seeds, 3, n_boot=300)["accuracy"]
    assert (result["treatment_best"], result["reference_best"]) == (1, 0)
    assert abs(result["difference"]) < 0.06 and result["ci_low"] < 0 < result["ci_high"]


def test_rebuilt_preferences_match_the_main_protocol(tmp_path):
    import random

    import pandas as pd
    import train
    from topic_alignment.config import canonical_label_ids

    _, config = _from_base_args(tmp_path)
    labels = canonical_label_ids(config)
    rng = random.Random(3)
    records = []
    for index in range(40):
        record = {"example_id": index, "text": f"text {index}", "label": rng.choice(labels)}
        record.update({f"score__{label}": rng.random() for label in labels})
        records.append(record)

    main, rebuilt = tmp_path / "main", tmp_path / "rebuilt"
    main.mkdir(); rebuilt.mkdir()
    train._write_preference_files(config, main, records, 22, "shared", config["dpo"]["strategies"])
    strategies = [strategy for strategy in config["dpo"]["strategies"] if strategy != "hard_negative"]
    train._write_preference_files(config, rebuilt, [{k: v for k, v in r.items() if not k.startswith("score__")}
                                                    for r in records], 22, "shared", strategies, rebuilt_without_sft=True)
    for name in ["random_wrong.csv", "all_wrong.csv", "kto_all_wrong.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(main / name), pd.read_csv(rebuilt / name))
    assert not (rebuilt / "hard_negative.csv").exists()


def test_from_base_only_statistics_leave_the_main_tables_alone(tmp_path):
    import numpy as np
    import pandas as pd

    from topic_alignment.config import canonical_label_ids, learning_rate_tag
    from topic_alignment.stats import write_statistics
    from topic_alignment.utils import resolve_path

    _, config = _from_base_args(tmp_path)
    runs_root = resolve_path(config["project"]["outputs_root"]) / "runs"
    tables = resolve_path(config["project"]["results_root"]) / "tables"
    tables.mkdir(parents=True)
    (tables / "summary_by_configuration.csv").write_text("kept")
    labels = canonical_label_ids(config)
    rng = np.random.default_rng(0)
    gold = rng.choice(labels, size=60)
    # Only from-base runs survive (old main-protocol outputs deleted), no zero-shot either.
    for seed in (11, 22):
        for method in ("dpo", "kto"):
            folder = runs_root / f"seed_{seed}/train_50/allocation_shared/{method}_all_wrong_from_base{learning_rate_tag(1e-4)}"
            folder.mkdir(parents=True)
            pd.DataFrame({"example_id": range(60), "label": gold, "predicted_label": gold}).to_csv(
                folder / "predictions_test.csv", index=False)
            (folder / "metadata.json").write_text(json.dumps({"method": method, "seed": seed, "train_size": "50",
                "preference_strategy": "all_wrong", "learning_rate_override": 1e-4}))

    for from_base_only in (True, False):
        outputs = write_statistics(config, n_boot=50, from_base_only=from_base_only)
        assert "summary" not in outputs and "from_base_summary" in outputs
        assert (tables / "summary_by_configuration.csv").read_text() == "kept"
    assert len(pd.read_csv(outputs["from_base_contrasts_vs_kto"])) == 1


def test_from_base_job_never_rewrites_the_main_tables():
    script = (REPO / "hpc" / "curnagl" / "run_task.sbatch").read_text()
    stats_lines = [line for line in script.splitlines() if "scripts/stats.py" in line]
    assert stats_lines and all('"${STATS_ARGS[@]}"' in line for line in stats_lines)
    assert 'STATS_ARGS=(--from-base-only)' in script
