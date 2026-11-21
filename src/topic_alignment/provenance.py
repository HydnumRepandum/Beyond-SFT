"""Run provenance: what ran, where, with which software, when it started and stopped, and how
much energy it used.

Three kinds of records are written for each task on the cluster:

* `attempt_*/manifest_start.json` and `manifest_end.json`: one pair per Slurm attempt (a job
  that hits its time limit is requeued and starts a new attempt). They hold the hardware,
  software versions, git state, Slurm allocation, start/stop times and GPU energy counters.
* `stage_ledger.jsonl`: one line per training/scoring stage (SFT, DPO, ...), with start/stop
  times and the GPU energy used by that stage alone, appended by `scripts/train.py`.
* `power_*.csv`: GPU (and, on Grace Hopper, whole-module) power sampled every few seconds.

`scripts/run_manifest.py footprint` turns these into time and IT energy per task and stage.
Everything here is best effort: a missing tool (nvidia-smi, NVML, git, Slurm) is recorded as
missing and never stops a run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

LEDGER_ENV = "BEYOND_SFT_STAGE_LEDGER"
SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
ENV_PREFIXES = (
    "SLURM_",
    "CUDA_",
    "NVIDIA_",
    "HF_",
    "TRANSFORMERS_",
    "TORCH",
    "PYTORCH_",
    "OMP_",
    "MKL_",
    "COMET_PROJECT",
    "COMET_WORKSPACE",
    "COMET_START_ONLINE",
    "BEYOND_SFT_",
    "UNSLOTH_",
)
KEY_PACKAGES = (
    "torch",
    "torchvision",
    "triton",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "bitsandbytes",
    "unsloth",
    "unsloth_zoo",
    "datasets",
    "numpy",
    "pandas",
    "scikit-learn",
    "comet_ml",
    "nvidia-ml-py",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run(command: list[str] | str, timeout: float = 30.0) -> str | None:
    try:
        result = subprocess.run(
            command,
            shell=isinstance(command, str),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _safe_env() -> dict[str, str]:
    """Environment variables that describe the run, without anything that looks like a secret."""
    selected = {}
    for name, value in sorted(os.environ.items()):
        if not name.startswith(ENV_PREFIXES):
            continue
        if any(marker in name.upper() for marker in SECRET_MARKERS):
            selected[name] = "<redacted>"
            continue
        selected[name] = value
    for name in ["LOADEDMODULES", "VIRTUAL_ENV", "CONDA_DEFAULT_ENV", "PATH"]:
        if name in os.environ:
            selected[name] = os.environ[name]
    return selected


# --------------------------------------------------------------------------------------
# GPU


def gpu_energy_mj() -> list[int] | None:
    """NVML cumulative energy per GPU in millijoules (since the driver was loaded)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return [
                int(pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(index)))
                for index in range(pynvml.nvmlDeviceGetCount())
            ]
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def energy_delta_kwh(start_mj: list[int] | None, end_mj: list[int] | None) -> float | None:
    if not start_mj or not end_mj or len(start_mj) != len(end_mj):
        return None
    delta = sum(max(0, end - start) for start, end in zip(start_mj, end_mj))
    return delta / 3.6e9  # mJ -> kWh


def gpu_inventory() -> list[dict[str, str]] | None:
    fields = [
        "index",
        "name",
        "uuid",
        "serial",
        "driver_version",
        "vbios_version",
        "memory.total",
        "power.limit",
        "compute_cap",
        "pci.bus_id",
    ]
    output = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    if output is None:
        # Older drivers lack compute_cap; retry without it.
        fields.remove("compute_cap")
        output = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    if output is None:
        return None
    rows = []
    for line in output.splitlines():
        values = [value.strip() for value in line.split(",")]
        rows.append(dict(zip(fields, values)))
    return rows


# --------------------------------------------------------------------------------------
# Software and code


def _package_versions() -> dict[str, str]:
    from importlib import metadata

    versions = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            versions[name] = distribution.version
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as error:  # pragma: no cover - depends on the runtime
        return {"available": False, "error": repr(error)}
    info: dict[str, Any] = {
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    if torch.cuda.is_available():
        info["devices"] = [
            {
                "name": torch.cuda.get_device_name(index),
                "capability": ".".join(map(str, torch.cuda.get_device_capability(index))),
                "total_memory_gb": round(torch.cuda.get_device_properties(index).total_memory / 1024**3, 2),
            }
            for index in range(torch.cuda.device_count())
        ]
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def git_state(repo_root: Path) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        return _run(["git", "-C", str(repo_root), *args])

    diff = git("diff", "HEAD") or ""
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "remote": git("remote", "get-url", "origin"),
        "dirty": bool(git("status", "--porcelain")),
        "status": git("status", "--porcelain"),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def environment_snapshot(repo_root: Path, extra_files: list[Path] | None = None) -> dict[str, Any]:
    """Everything needed to say on which machine and software stack a run happened."""
    packages = _package_versions()
    lower = {name.lower().replace("_", "-"): version for name, version in packages.items()}
    key_packages = {name: lower.get(name.lower().replace("_", "-")) for name in KEY_PACKAGES}
    return {
        "captured_at_utc": now_utc(),
        "captured_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": {
            "hostname": socket.gethostname(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "kernel": platform.release(),
            "cpu_count_visible": os.cpu_count(),
            "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "lscpu": _run(["lscpu"]),
            "os_release": _read_text("/etc/os-release"),
            "memory_total_kb": _meminfo_total(),
        },
        "gpu": {
            "inventory": gpu_inventory(),
            "nvidia_smi": _run(["nvidia-smi"]),
            "energy_counter_mj": gpu_energy_mj(),
        },
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "key_packages": key_packages,
            "all_packages": packages,
        },
        "torch": _torch_info(),
        "git": git_state(repo_root),
        "files_sha256": {str(path): file_sha256(path) for path in (extra_files or [])},
        "slurm": {
            "job": _run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]])
            if os.environ.get("SLURM_JOB_ID")
            else None,
        },
        "environment": _safe_env(),
        "command_line": " ".join(shlex.quote(part) for part in sys.argv),
    }


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text()
    except OSError:
        return None


def _meminfo_total() -> int | None:
    text = _read_text("/proc/meminfo")
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1])
    return None


# --------------------------------------------------------------------------------------
# Stage ledger


def append_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut by a kill; ignore it
    return rows


def stage_label(script_args: list[str]) -> str:
    """Readable stage name from a `train.py <command> ...` argument list."""
    if not script_args:
        return "unknown"
    parts = [script_args[0]]
    options = {}
    for index, value in enumerate(script_args):
        if value.startswith("--") and index + 1 < len(script_args) and not script_args[index + 1].startswith("--"):
            options[value[2:]] = script_args[index + 1]
    for key in ["seed", "train-size", "preference-strategy", "start-from", "learning-rate", "run", "mode"]:
        if key in options:
            parts.append(f"{key}={options[key]}")
    return " ".join(parts)


@contextmanager
def ledger_stage(name: str, script: str, script_args: list[str], level: str = "stage") -> Iterator[None]:
    """Record start, stop, duration and GPU energy of one stage in the ledger.

    Does nothing unless BEYOND_SFT_STAGE_LEDGER points to a file, so runs outside the cluster job are
    unchanged. A `start` line is written first, so a stage killed by a time limit still shows
    when it began.
    """
    ledger = os.environ.get(LEDGER_ENV)
    if not ledger:
        yield
        return
    common = {
        "level": level,
        "stage": name,
        "script": script,
        "args": script_args,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "task": os.environ.get("BEYOND_SFT_TASK"),
        "host": socket.gethostname(),
    }
    start_energy = gpu_energy_mj()
    start_time = time.time()
    append_jsonl(ledger, {**common, "event": "start", "time_utc": now_utc()})
    status = "failed"
    try:
        yield
        status = "completed"
    finally:
        end_energy = gpu_energy_mj()
        append_jsonl(
            ledger,
            {
                **common,
                "event": "end",
                "status": status,
                "time_utc": now_utc(),
                "duration_s": round(time.time() - start_time, 1),
                "gpu_energy_kwh": energy_delta_kwh(start_energy, end_energy),
            },
        )


# --------------------------------------------------------------------------------------
# Power samples


def integrate_power_csv(path: Path | str) -> dict[str, Any]:
    """Energy (kWh) from a power log written by hpc/curnagl/power_sampler.sh.

    Columns: unix_time, gpu_power_w[, module_power_w]. Trapezoid rule; gaps over 120 s are
    not bridged (the sampler was not running then).
    """
    path = Path(path)
    if not path.exists():
        return {"samples": 0}
    times: list[float] = []
    gpu: list[float | None] = []
    module: list[float | None] = []
    with path.open() as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            try:
                times.append(float(row[0]))
            except ValueError:
                continue
            gpu.append(_to_float(row[1]) if len(row) > 1 else None)
            module.append(_to_float(row[2]) if len(row) > 2 else None)

    def integrate(values: list[float | None]) -> float | None:
        total_ws = 0.0
        used = False
        for index in range(1, len(times)):
            gap = times[index] - times[index - 1]
            a, b = values[index - 1], values[index]
            if a is None or b is None or gap <= 0 or gap > 120:
                continue
            total_ws += 0.5 * (a + b) * gap
            used = True
        return total_ws / 3.6e6 if used else None

    covered = sum(
        times[index] - times[index - 1]
        for index in range(1, len(times))
        if 0 < times[index] - times[index - 1] <= 120
    )
    gpu_values = [value for value in gpu if value is not None]
    return {
        "samples": len(times),
        "covered_s": round(covered, 1),
        "first_unix": times[0] if times else None,
        "last_unix": times[-1] if times else None,
        "gpu_energy_kwh": integrate(gpu),
        "module_energy_kwh": integrate(module),
        "gpu_power_mean_w": round(sum(gpu_values) / len(gpu_values), 1) if gpu_values else None,
        "gpu_power_max_w": max(gpu_values) if gpu_values else None,
    }


def _to_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return None
