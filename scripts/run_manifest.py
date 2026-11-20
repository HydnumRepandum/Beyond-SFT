"""Provenance records for cluster runs: environment, start/stop times, energy and footprint.

    python scripts/run_manifest.py start --attempt-dir DIR --task ds4_task2
    python scripts/run_manifest.py step  --name protocol -- python scripts/train.py protocol ...
    python scripts/run_manifest.py end   --attempt-dir DIR --status completed --exit-code 0
    python scripts/run_manifest.py footprint --task-dir DIR [--pue 1.3 --carbon-intensity 100]

`start`/`end` write manifest_start.json / manifest_end.json in the attempt folder and append
one line per attempt to <task-dir>/attempts.jsonl. `step` runs a command and records it in the
stage ledger (level "step"). `footprint` sums all attempts of a task into footprint.json and
footprint.md (time, GPU-hours, energy, CO2e, cost), with a per-stage breakdown.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from topic_alignment.provenance import (
    LEDGER_ENV,
    append_jsonl,
    energy_delta_kwh,
    environment_snapshot,
    gpu_energy_mj,
    integrate_power_csv,
    ledger_stage,
    now_utc,
    read_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Defaults for the footprint. They are assumptions, printed with every report: replace them
# with values you can cite (data-centre PUE from DCSR, grid carbon intensity for the period).
DEFAULT_PUE = 1.3
DEFAULT_CARBON_INTENSITY = 100.0  # gCO2e per kWh
DEFAULT_CPU_WATTS_PER_CORE = 3.5  # Grace CPU: about 250 W over 72 cores
DEFAULT_MEMORY_WATTS_PER_GB = 0.375  # Green Algorithms default
# Illustrative DCSR rates from the wiki page "Understanding your cluster usage costs".
DEFAULT_GPU_RATE = 0.30  # CHF per GPU-hour
DEFAULT_CPU_RATE = 0.005  # CHF per CPU-hour
DEFAULT_MEMORY_RATE = 0.0003  # CHF per GB-hour above 4 GB per CPU


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _slurm_allocation() -> dict[str, Any]:
    env = os.environ
    return {
        "job_id": env.get("SLURM_JOB_ID"),
        "job_name": env.get("SLURM_JOB_NAME"),
        "restart_count": int(env.get("SLURM_RESTART_COUNT", "0") or 0),
        "partition": env.get("SLURM_JOB_PARTITION"),
        "account": env.get("SLURM_JOB_ACCOUNT"),
        "node": env.get("SLURMD_NODENAME"),
        "cpus": int(env.get("SLURM_CPUS_PER_TASK") or env.get("SLURM_CPUS_ON_NODE") or 0) or None,
        "memory_mb": int(env.get("SLURM_MEM_PER_NODE") or 0) or None,
        "gpus": env.get("SLURM_GPUS_ON_NODE") or env.get("SLURM_JOB_GPUS"),
        "submit_dir": env.get("SLURM_SUBMIT_DIR"),
    }


def cmd_start(args: argparse.Namespace) -> None:
    attempt_dir = Path(args.attempt_dir)
    extra = [Path(path) for path in args.hash_file]
    payload = {
        "event": "start",
        "task": args.task,
        "mode": args.mode,
        "start_utc": now_utc(),
        "start_unix": time.time(),
        "slurm": _slurm_allocation(),
        "environment": environment_snapshot(REPO_ROOT, extra_files=extra),
    }
    _write_json(attempt_dir / "manifest_start.json", payload)
    print(f"[manifest] start recorded in {attempt_dir / 'manifest_start.json'}")


def _ledger_summary(ledger: Path, since_unix: float | None) -> dict[str, Any]:
    ends = [row for row in read_jsonl(ledger) if row.get("event") == "end" and row.get("level") == "stage"]
    if since_unix is not None:
        ends = [row for row in ends if _to_unix(row.get("time_utc")) >= since_unix]
    return {
        "stages_finished": sum(row.get("status") == "completed" for row in ends),
        "stages_failed": sum(row.get("status") != "completed" for row in ends),
        "stage_seconds": round(sum(float(row.get("duration_s") or 0) for row in ends), 1),
    }


def _to_unix(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return 0.0


def cmd_end(args: argparse.Namespace) -> None:
    attempt_dir = Path(args.attempt_dir)
    start_path = attempt_dir / "manifest_start.json"
    start = json.loads(start_path.read_text()) if start_path.exists() else {}
    end_unix = time.time()
    start_unix = float(start.get("start_unix") or end_unix)
    start_energy = ((start.get("environment") or {}).get("gpu") or {}).get("energy_counter_mj")
    end_energy = gpu_energy_mj()
    power = integrate_power_csv(attempt_dir / "power.csv")
    task_dir = Path(args.task_dir) if args.task_dir else attempt_dir.parent
    slurm = start.get("slurm") or _slurm_allocation()
    payload = {
        "event": "end",
        "task": start.get("task", args.task),
        "mode": start.get("mode", args.mode),
        "status": args.status,
        "exit_code": args.exit_code,
        "start_utc": start.get("start_utc"),
        "end_utc": now_utc(),
        "duration_s": round(end_unix - start_unix, 1),
        "slurm": slurm,
        "gpu_energy_kwh_nvml": energy_delta_kwh(start_energy, end_energy),
        "power_log": power,
        "ledger": _ledger_summary(task_dir / "stage_ledger.jsonl", start_unix),
        "attempt_dir": str(attempt_dir),
    }
    _write_json(attempt_dir / "manifest_end.json", payload)
    attempt_line = {key: payload[key] for key in ["task", "mode", "status", "exit_code", "start_utc", "end_utc", "duration_s"]}
    attempt_line.update(
        {
            "slurm_job_id": slurm.get("job_id"),
            "restart_count": slurm.get("restart_count"),
            "node": slurm.get("node"),
            "cpus": slurm.get("cpus"),
            "memory_mb": slurm.get("memory_mb"),
            "gpus": 1 if slurm.get("gpus") else 0,
            "gpu_energy_kwh_nvml": payload["gpu_energy_kwh_nvml"],
            "gpu_energy_kwh_sampled": power.get("gpu_energy_kwh"),
            "module_energy_kwh_sampled": power.get("module_energy_kwh"),
            "attempt_dir": str(attempt_dir),
        }
    )
    append_jsonl(task_dir / "attempts.jsonl", attempt_line)
    print(f"[manifest] end recorded ({args.status}, {payload['duration_s'] / 3600:.2f} h)")
    if args.comet:
        _log_attempt_to_comet(args, payload, start, attempt_dir, task_dir)


def _log_attempt_to_comet(args, payload, start, attempt_dir: Path, task_dir: Path) -> None:
    """One Comet experiment per attempt, holding the manifests, ledger and power log."""
    if not os.environ.get("COMET_API_KEY"):
        print("[manifest] COMET_API_KEY not set; attempt not logged to Comet.")
        return
    try:
        import comet_ml

        project = os.environ.get("COMET_PROJECT_NAME", "beyond-sft-curnagl")
        workspace = os.environ.get("COMET_WORKSPACE") or None
        online = os.environ.get("COMET_START_ONLINE", "1") != "0"
        if online:
            experiment = comet_ml.Experiment(project_name=project, workspace=workspace, log_code=False,
                                             auto_metric_logging=False, auto_param_logging=False,
                                             log_env_details=False, log_git_metadata=False)
        else:
            experiment = comet_ml.OfflineExperiment(project_name=project, workspace=workspace, log_code=False,
                                                    offline_directory=os.environ.get("COMET_OFFLINE_DIRECTORY"))
        slurm = payload["slurm"]
        experiment.set_name(f"job__{payload['task']}__{payload['mode']}__{slurm.get('job_id')}__a{slurm.get('restart_count')}")
        experiment.add_tags(["slurm-attempt", "curnagl", "gh200", str(payload["task"]), str(payload["mode"]), args.status])
        environment = start.get("environment") or {}
        packages = (environment.get("python") or {}).get("key_packages") or {}
        experiment.log_parameters({f"pkg_{name}": version for name, version in packages.items()})
        experiment.log_parameters({f"slurm_{key}": value for key, value in slurm.items()})
        experiment.log_parameters(
            {
                "git_commit": (environment.get("git") or {}).get("commit"),
                "git_dirty": (environment.get("git") or {}).get("dirty"),
                "gpu": json.dumps((environment.get("gpu") or {}).get("inventory")),
                "start_utc": payload["start_utc"],
                "end_utc": payload["end_utc"],
                "status": args.status,
            }
        )
        metrics = {
            "duration_h": payload["duration_s"] / 3600,
            "stages_finished": payload["ledger"]["stages_finished"],
            "stages_failed": payload["ledger"]["stages_failed"],
        }
        for key, value in [
            ("gpu_energy_kwh_nvml", payload["gpu_energy_kwh_nvml"]),
            ("gpu_energy_kwh_sampled", payload["power_log"].get("gpu_energy_kwh")),
            ("module_energy_kwh_sampled", payload["power_log"].get("module_energy_kwh")),
            ("gpu_power_mean_w", payload["power_log"].get("gpu_power_mean_w")),
        ]:
            if value is not None:
                metrics[key] = value
        experiment.log_metrics(metrics)
        for path in [attempt_dir / "manifest_start.json", attempt_dir / "manifest_end.json",
                     attempt_dir / "power.csv", task_dir / "stage_ledger.jsonl", task_dir / "attempts.jsonl"]:
            if path.exists():
                experiment.log_asset(str(path), file_name=path.name)
        experiment.end()
        print(f"[manifest] attempt logged to Comet project {project} ({'online' if online else 'offline'}).")
    except Exception as error:  # never fail a run because of tracking
        print(f"[manifest] Comet logging failed: {error!r}")


def cmd_step(args: argparse.Namespace) -> int:
    """Run one top-level step, record it in the ledger, and pass on its exit code."""
    command = list(args.step_command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("step: no command given")
    child: subprocess.Popen | None = None

    def forward(signum, _frame):
        if child is not None and child.poll() is None:
            child.send_signal(signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    with ledger_stage(args.name, Path(command[1]).name if len(command) > 1 else command[0], command, level="step"):
        child = subprocess.Popen(command)
        code = child.wait()
        if code != 0:
            raise SystemExit(code)
    return 0


# --------------------------------------------------------------------------------------
# Footprint


def _attempt_rows(task_dir: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(task_dir / "attempts.jsonl")
    # An attempt killed without its end record still has a start manifest: count it to the
    # last power sample or ledger line, so its time is not silently dropped.
    recorded = {row.get("attempt_dir") for row in rows}
    for start_path in sorted(task_dir.glob("attempt_*/manifest_start.json")):
        attempt_dir = start_path.parent
        if str(attempt_dir) in recorded:
            continue
        start = json.loads(start_path.read_text())
        power = integrate_power_csv(attempt_dir / "power.csv")
        last = power.get("last_unix") or start.get("start_unix")
        rows.append(
            {
                "task": start.get("task"),
                "mode": start.get("mode"),
                "status": "no_end_record",
                "start_utc": start.get("start_utc"),
                "end_utc": None,
                "duration_s": round(float(last) - float(start.get("start_unix")), 1),
                "slurm_job_id": (start.get("slurm") or {}).get("job_id"),
                "restart_count": (start.get("slurm") or {}).get("restart_count"),
                "cpus": (start.get("slurm") or {}).get("cpus"),
                "memory_mb": (start.get("slurm") or {}).get("memory_mb"),
                "gpus": 1,
                "gpu_energy_kwh_sampled": power.get("gpu_energy_kwh"),
                "module_energy_kwh_sampled": power.get("module_energy_kwh"),
                "attempt_dir": str(attempt_dir),
            }
        )
    return rows


def _energy_kwh(row: dict[str, Any], hours: float, args: argparse.Namespace) -> tuple[float, str]:
    """IT energy of one attempt, preferring measured whole-module power."""
    cpus = float(row.get("cpus") or 0)
    memory_gb = float(row.get("memory_mb") or 0) / 1024
    if row.get("module_energy_kwh_sampled"):
        # Grace Hopper module power covers GPU, Grace CPU and LPDDR5X together.
        return float(row["module_energy_kwh_sampled"]), "measured: GH200 module power"
    gpu = row.get("gpu_energy_kwh_nvml") or row.get("gpu_energy_kwh_sampled")
    estimated = hours * (cpus * args.cpu_watts_per_core + memory_gb * args.memory_watts_per_gb) / 1000
    if gpu:
        return float(gpu) + estimated, "measured GPU + estimated CPU/memory"
    return estimated, "estimated CPU/memory only (no GPU reading)"


def cmd_footprint(args: argparse.Namespace) -> None:
    task_dir = Path(args.task_dir)
    attempts = _attempt_rows(task_dir)
    if not attempts:
        raise SystemExit(f"No attempts recorded under {task_dir}")

    total = defaultdict(float)
    attempt_table = []
    for row in attempts:
        hours = float(row.get("duration_s") or 0) / 3600
        cpus = float(row.get("cpus") or 0)
        memory_gb = float(row.get("memory_mb") or 0) / 1024
        gpus = float(row.get("gpus") or 0)
        it_kwh, method = _energy_kwh(row, hours, args)
        facility_kwh = it_kwh * args.pue
        cost = hours * (gpus * args.gpu_rate + cpus * args.cpu_rate + max(0.0, memory_gb - 4 * cpus) * args.memory_rate)
        attempt_table.append(
            {
                "slurm_job_id": row.get("slurm_job_id"),
                "restart_count": row.get("restart_count"),
                "status": row.get("status"),
                "start_utc": row.get("start_utc"),
                "end_utc": row.get("end_utc"),
                "hours": round(hours, 3),
                "it_energy_kwh": round(it_kwh, 4),
                "energy_method": method,
                "co2e_kg": round(facility_kwh * args.carbon_intensity / 1000, 4),
                "cost_chf": round(cost, 3),
            }
        )
        total["hours"] += hours
        total["gpu_hours"] += hours * gpus
        total["cpu_hours"] += hours * cpus
        total["it_energy_kwh"] += it_kwh
        total["facility_energy_kwh"] += facility_kwh
        total["co2e_kg"] += facility_kwh * args.carbon_intensity / 1000
        total["cost_chf"] += cost

    # Per stage: GPU energy and time from the ledger, completed stages only.
    stages = []
    for row in read_jsonl(task_dir / "stage_ledger.jsonl"):
        if row.get("event") != "end" or row.get("level") != "stage":
            continue
        stages.append(
            {
                "stage": row.get("stage"),
                "status": row.get("status"),
                "end_utc": row.get("time_utc"),
                "minutes": round(float(row.get("duration_s") or 0) / 60, 2),
                "gpu_energy_kwh": None if row.get("gpu_energy_kwh") is None else round(float(row["gpu_energy_kwh"]), 5),
                "slurm_job_id": row.get("slurm_job_id"),
            }
        )

    assumptions = {
        "pue": args.pue,
        "carbon_intensity_g_per_kwh": args.carbon_intensity,
        "cpu_watts_per_core": args.cpu_watts_per_core,
        "memory_watts_per_gb": args.memory_watts_per_gb,
        "gpu_rate_chf_per_hour": args.gpu_rate,
        "cpu_rate_chf_per_hour": args.cpu_rate,
        "memory_rate_chf_per_gb_hour": args.memory_rate,
        "note": "PUE, carbon intensity and rates are assumptions unless you replaced them with cited values.",
    }
    report = {
        "task_dir": str(task_dir),
        "totals": {key: round(value, 4) for key, value in total.items()},
        "attempts": attempt_table,
        "stages": stages,
        "assumptions": assumptions,
    }
    _write_json(task_dir / "footprint.json", report)
    lines = [
        f"# Footprint: {task_dir.name}",
        "",
        "| total | value |",
        "|---|---|",
        *[f"| {key} | {value:.4g} |" for key, value in report["totals"].items()],
        "",
        "## Attempts (one per Slurm start; a requeue is a new attempt)",
        "",
        "| job | restart | status | start (UTC) | end (UTC) | h | IT kWh | method | kg CO2e | CHF |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {row['slurm_job_id']} | {row['restart_count']} | {row['status']} | {row['start_utc']} | {row['end_utc']} | "
            f"{row['hours']} | {row['it_energy_kwh']} | {row['energy_method']} | {row['co2e_kg']} | {row['cost_chf']} |"
            for row in attempt_table
        ],
        "",
        "## Stages",
        "",
        "| stage | status | end (UTC) | min | GPU kWh |",
        "|---|---|---|---|---|",
        *[f"| {row['stage']} | {row['status']} | {row['end_utc']} | {row['minutes']} | {row['gpu_energy_kwh']} |" for row in stages],
        "",
        "## Assumptions",
        "",
        *[f"- {key}: {value}" for key, value in assumptions.items()],
        "",
    ]
    (task_dir / "footprint.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
    print(f"[footprint] written to {task_dir / 'footprint.md'}")


def _add_footprint_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pue", type=float, default=DEFAULT_PUE)
    parser.add_argument("--carbon-intensity", type=float, default=DEFAULT_CARBON_INTENSITY, help="gCO2e per kWh")
    parser.add_argument("--cpu-watts-per-core", type=float, default=DEFAULT_CPU_WATTS_PER_CORE)
    parser.add_argument("--memory-watts-per-gb", type=float, default=DEFAULT_MEMORY_WATTS_PER_GB)
    parser.add_argument("--gpu-rate", type=float, default=DEFAULT_GPU_RATE, help="CHF per GPU-hour")
    parser.add_argument("--cpu-rate", type=float, default=DEFAULT_CPU_RATE, help="CHF per CPU-hour")
    parser.add_argument("--memory-rate", type=float, default=DEFAULT_MEMORY_RATE, help="CHF per GB-hour above 4 GB/CPU")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start")
    start.add_argument("--attempt-dir", required=True)
    start.add_argument("--task", required=True)
    start.add_argument("--mode", default="full")
    start.add_argument("--hash-file", action="append", default=[], help="Record the sha256 of this file.")

    end = sub.add_parser("end")
    end.add_argument("--attempt-dir", required=True)
    end.add_argument("--task-dir", default=None)
    end.add_argument("--task", default=None)
    end.add_argument("--mode", default="full")
    end.add_argument("--status", required=True)
    end.add_argument("--exit-code", type=int, default=0)
    end.add_argument("--comet", action="store_true", help="Also log this attempt to Comet.")

    step = sub.add_parser("step")
    step.add_argument("--name", required=True)
    step.add_argument("step_command", nargs=argparse.REMAINDER)

    footprint = sub.add_parser("footprint")
    footprint.add_argument("--task-dir", required=True)
    _add_footprint_options(footprint)

    args = parser.parse_args()
    if args.command == "start":
        cmd_start(args)
    elif args.command == "end":
        cmd_end(args)
    elif args.command == "step":
        sys.exit(cmd_step(args))
    else:
        cmd_footprint(args)


if __name__ == "__main__":
    if os.environ.get(LEDGER_ENV) is None and len(sys.argv) > 1 and sys.argv[1] == "step":
        print("[manifest] BEYOND_SFT_STAGE_LEDGER is not set; the step is not recorded.", file=sys.stderr)
    main()
