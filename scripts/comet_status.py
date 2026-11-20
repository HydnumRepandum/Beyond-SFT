"""Check the cluster runs from anywhere (laptop, login node) through the Comet API.

    export COMET_API_KEY=...            # or ~/.comet.config
    python scripts/comet_status.py                       # every task project
    python scripts/comet_status.py --task ds4_task2      # one task
    python scripts/comet_status.py --task ds4_task2 --smoke

Lists, per Comet project `beyond-sft-curnagl-<task>`:
  * the Slurm attempts (one experiment each, tagged slurm-attempt): status, start, end,
    duration, GPU energy, stages finished;
  * the training stages (one experiment per SFT / DPO / KTO run): running or finished,
    last step and last training loss, newest first.
A stage that is "running" with no new step for a long time usually means the job stopped.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone

TASKS = ["ds4_task2", "ds1_task6", "ds3_task6"]


def _time(millis) -> str:
    if not millis:
        return "-"
    return datetime.fromtimestamp(int(millis) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _summary_value(summary: list[dict], *names: str):
    for item in summary or []:
        if item.get("name") in names:
            return item.get("valueCurrent"), item.get("stepCurrent")
    return None, None


def project_report(api, workspace: str, project: str, limit: int) -> None:
    try:
        experiments = api.get_experiments(workspace, project_name=project)
    except Exception as error:
        print(f"\n## {project}: not found or not readable ({error})")
        return
    print(f"\n## {workspace}/{project}: {len(experiments)} experiments")
    rows = []
    for experiment in experiments:
        metadata = experiment.get_metadata() or {}
        rows.append((metadata.get("startTimeMillis") or 0, experiment, metadata))
    rows.sort(key=lambda row: row[0], reverse=True)

    attempts = [(experiment, metadata) for _, experiment, metadata in rows if (experiment.name or "").startswith("job__")]
    stages = [(experiment, metadata) for _, experiment, metadata in rows if not (experiment.name or "").startswith("job__")]

    if attempts:
        print("\nSlurm attempts:")
        for experiment, metadata in attempts:
            others = {item.get("name"): item.get("valueCurrent") for item in (experiment.get_others_summary() or [])}
            params = {item.get("name"): item.get("valueCurrent") for item in (experiment.get_parameters_summary() or [])}
            summary = experiment.get_metrics_summary() or []
            duration, _ = _summary_value(summary, "duration_h")
            energy, _ = _summary_value(summary, "module_energy_kwh_sampled", "gpu_energy_kwh_nvml")
            finished, _ = _summary_value(summary, "stages_finished")
            parts = [
                f"  {experiment.name:<48}",
                f"status={params.get('status') or others.get('status')}",
                f"start={params.get('start_utc')}",
                f"end={params.get('end_utc')}",
            ]
            if duration is not None:
                parts.append(f"h={float(duration):.2f}")
            if energy is not None:
                parts.append(f"kWh={float(energy):.2f}")
            if finished is not None:
                parts.append(f"stages={finished}")
            print("  ".join(parts))

    running = sum(bool(metadata.get("running")) for _, metadata in stages)
    print(f"\nTraining stages: {len(stages)} logged, {running} running. Newest {min(limit, len(stages))}:")
    for experiment, metadata in stages[:limit]:
        summary = experiment.get_metrics_summary() or []
        loss, step = _summary_value(summary, "train/loss", "loss", "train_loss")
        state = "RUNNING " if metadata.get("running") else "finished"
        loss_text = f"loss={float(loss):.4f}" if loss is not None else "loss=-"
        print(
            f"  {state} {_time(metadata.get('startTimeMillis'))} -> {_time(metadata.get('endTimeMillis'))}"
            f"  step={step if step is not None else '-':<6} {loss_text:<14} {experiment.name}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--project-base", default=os.environ.get("COMET_PROJECT_BASE", "beyond-sft-curnagl"))
    parser.add_argument("--workspace", default=os.environ.get("COMET_WORKSPACE"))
    parser.add_argument("--limit", type=int, default=15, help="Training stages to list per project.")
    args = parser.parse_args()

    from comet_ml import API

    api = API()  # COMET_API_KEY from the environment or ~/.comet.config
    workspace = args.workspace or api.get_default_workspace()
    for task in [args.task] if args.task else TASKS:
        project = f"{args.project_base}-{task.replace('_', '-')}" + ("-smoke" if args.smoke else "")
        project_report(api, workspace, project, args.limit)


if __name__ == "__main__":
    main()
