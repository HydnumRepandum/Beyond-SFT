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
