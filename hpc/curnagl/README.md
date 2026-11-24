# Running the revision on Curnagl (GH200)

Runs the revision protocol on the UNIL Curnagl cluster: one Slurm job per task and model, three seeds, on one Grace Hopper GH200. Two models: Llama 3.1 8B Instruct (`llama31`, the default) and Gemma 3 12B Instruct (`gemma3`, `--model gemma3`), both 4-bit with LoRA. The protocol is SFT, then continued SFT, SFT→DPO with three negative strategies and SFT→KTO, each at three learning rates, followed by the log-prob vs generation check. Every job records its environment, start and stop times, and energy use.

## What the cluster gives us (from the DCSR wiki)

| | |
|---|---|
| Partition | `gpu-gh`, request with `--gres=gpu:1`. The wiki says 2 nodes, but in November 2026 the partition has **one** (`dnagh001`): while a task runs, nobody else gets the GH200. Check `squeue -p gpu-gh` before submitting. |
| Node | 1× GH200 96 GB HBM3, 72-core Neoverse-V2 (**aarch64**), 480 GB LPDDR5X |
| Login node | x86, so the Python environment must be **built on a GH200 node** (`submit.sh setup`) |
| Walltime | jobs are limited to 3 days; we request ≤ 48 h and requeue if needed |
| DCSR checkpointing (CRIU) | does **not** support GPU jobs, so checkpointing is done by our code (below) |
| `/scratch/$USER` | fast, not backed up, files older than 2 weeks can be purged when full |
| Billing | CPU-h, GPU-h and GB-h above 4 GB/CPU, billed per project quarterly. Reports use the rates of the cluster's `Scost` tool for `gpu-gh` (0.281 CHF/GPU-h, 0.00426 CHF/CPU-h, 0.000198 CHF/GB-h); recheck with `Scost hpc/curnagl/run_task.sbatch`. |

## Cost estimate (before any run)

`bash hpc/curnagl/submit.sh estimate` gives the estimate for each task: 3 seeds, 3 learning rates, 3 DPO strategies, and the generation check with T=0 and T=1×5. The job requests 1 GH200, 16 CPUs and 64 GB, which costs 0.349 CHF/h at the Scost rates.

| task | train / test | tokens / example | GPU-h (range) | CHF (range) | walltime requested |
|---|---|---|---|---|---|
| ds4_task2 | 1000 / 196 | ~650 | 18.7 (11–30) | 7.1 (4.3–11.4) | 28:30 |
| ds1_task6 | 500 / 843 | ~1150 | 25.1 (15–40) | 9.5 (5.7–15.3) | 38:00 |
| ds3_task6 | 500 / 341 | ~1160 | 19.8 (12–32) | 7.5 (4.5–12.0) | 30:00 |
| **all** | | | **~64 h** | **~24 CHF** | |

How the estimate works:

* About 70% of the time goes to the 36 DPO runs per task.
* The throughput figures are a prior, not a measurement.
* After the first task finishes, `submit.sh` calibrates the next tasks from that task's measured stage times. You can also run it by hand: `scripts/estimate_cost.py --task ds1_task6 --calibrate <provenance dir of ds4_task2>`.
* Energy is roughly 11–15 kWh of IT energy per task, assuming 0.6 kW average module power. The measured value replaces this after the run.

## One-time setup

All steps run on the login node (`ssh <user>@curnagl.dcsr.unil.ch`; off campus you need the VPN).

1. **Clone the code onto scratch** (private repository: use a GitHub token or SSH key):

   ```bash
   mkdir -p /scratch/$USER/beyond_sft && cd /scratch/$USER/beyond_sft
   git clone https://github.com/HydnumRepandum/Beyond-SFT-revision.git && cd Beyond-SFT-revision
   ```

2. **Settings:**
   * `cp hpc/curnagl/config.local.env.example hpc/curnagl/config.local.env`
   * Set `SLURM_ACCOUNT_NAME`. `sacctmgr show assoc user=$USER format=account%40` lists your accounts.
   * This file is git-ignored, so the commit recorded for each run stays clean.

3. **Login-node tools:**
   * Run `bash hpc/curnagl/login_setup.sh`. It installs a small venv and rclone, downloads the 4-bit Llama 3.1 8B (~6 GB) into the shared cache, and creates `~/.beyond_sft_secrets`.
   * Put your Comet key in that file: `export COMET_API_KEY=...`.
   * **Google Drive:** run the `rclone config` command the script prints and create a remote named `gdrive` of type `drive`.
     * Answer "n" to "Use web browser to automatically authenticate?".
     * Run the `rclone authorize "drive" ...` line it gives you on your laptop.
     * Paste the token back.
   * Everything goes to **one fixed Drive folder**, `beyond_sft_alignment/curnagl_gh200/`. It is separate from the earlier Colab `revision_v2` folder.

4. **Build and check the GH200 environment:**
   * Run `bash hpc/curnagl/submit.sh setup`. It takes about 30–60 minutes on a GH200 node.
   * The job writes `setup_report_<jobid>.txt`, with OK/FAIL for each check:
     * aarch64 node;
     * internet access to PyPI, Hugging Face, Comet and Google;
     * PyTorch CUDA build for ARM, and Unsloth, bitsandbytes 4-bit and the model load;
     * the unit tests;
     * the NVML energy counter and GH200 module power;
     * **a test write to your Drive folder from the compute node**;
     * **the Comet API key from the compute node**.
   * If the compute node has no internet, the jobs still run:
     * Comet logs offline, and Drive is synced from the login node by `sync_results.sh`.
     * Its network results are saved in `compute_node_network.env` and read by every task job.

## Running, one task at a time

```bash
bash hpc/curnagl/submit.sh smoke ds4_task2   # zero-shot, SFT, SFT->DPO on 50 examples, 1 seed, 1 LR (≤ 2 h). Check it, then:
bash hpc/curnagl/submit.sh task ds4_task2    # the real run (walltime from the estimate)
bash hpc/curnagl/submit.sh task ds1_task6    # after ds4_task2 is done (estimate now calibrated)
bash hpc/curnagl/submit.sh task ds3_task6
```

The real run uses each task's largest provided train file. To add the smaller provided files (same seeds, learning rates and methods; zero-shot and the generation check are not repeated):

```bash
bash hpc/curnagl/submit.sh task ds1_task6 --sizes "50 100 250"
bash hpc/curnagl/submit.sh task ds4_task2 --sizes "50 100 250 500" --after <job id of the ds4_task2 run>
```

Each such run has its own records in `runs_full/provenance/<task>__sizes_<sizes>/` (Drive: `provenance_sizes_<sizes>/`), writes its runs next to the largest-size ones, and recomputes the task's statistics over every size. `--after` queues the job until the given job has ended.

**Gemma 3 12B.** The same commands with `--model gemma3` run the same protocol with `configs/gemma3_curnagl.yaml`:

```bash
MODEL=gemma3 bash hpc/curnagl/login_setup.sh               # once: downloads the 4-bit Gemma 3 12B (~9 GB)
bash hpc/curnagl/submit.sh smoke ds4_task2 --model gemma3
bash hpc/curnagl/submit.sh task ds4_task2 --model gemma3
bash hpc/curnagl/submit.sh task ds4_task2 --model gemma3 --sizes "50 100 250 500" --after <job id>
```

Gemma's runs are kept apart from Llama's:

| | Llama 3.1 8B | Gemma 3 12B |
|---|---|---|
| outputs, results | `runs_full/{outputs,results}/llama31/<task>/` | `runs_full/{outputs,results}/gemma3/<task>/` |
| provenance | `runs_full/provenance/<task>/` | `runs_full/provenance/gemma3__<task>/` |
| Drive | `runs_full/<task>/` | `runs_full/gemma3/<task>/` |
| Comet project | `beyond-sft-curnagl-<task>` | `beyond-sft-curnagl-gemma3-<task>` |

Until a Gemma run has finished, its estimate is the Llama run of the same task times 1.7 (`MODEL_RELATIVE_COST` in `scripts/estimate_cost.py`, a guess from parameter count). After that, Gemma calibrates from its own runs. To sync a Gemma run by hand: `MODEL=gemma3 bash hpc/curnagl/sync_results.sh full <task> gemma3__<task>`.

`submit.sh task` refuses to submit in these cases:
* the task is already `DONE` (use `--force` to rerun it);
* a job for the task is already queued or running;
* the code has uncommitted changes, so the commit in the manifest would not be the code that ran (`--allow-dirty` overrides).

The job itself also takes a lock, so two jobs can never write the same task.

**Checkpoints.** A job can stop for any reason (time limit, node failure, error). Resubmitting with the same command continues where it stopped:

* **Stage level:**
  * each SFT, DPO, KTO and continued-SFT run and each generation run is skipped once its outputs exist;
  * the zero-shot baseline is too.
* **Inside a stage:** the trainer saves a checkpoint every 25 optimizer steps (about 1–3 minutes of work) and resumes from the newest complete one.
* **Time limit:**
  * Slurm warns the job 15 minutes before the limit (`--signal=B:USR1@900`);
  * the job stops the current stage, writes its records, syncs, and requeues itself, at most `MAX_REQUEUES=3` times.

**Monitoring:**

```bash
bash hpc/curnagl/submit.sh status                       # queue + stages finished per task
tail -f /scratch/$USER/beyond_sft/logs/bsft-full-ds4_task2-<jobid>.out
python scripts/comet_status.py --task ds4_task2         # from anywhere with COMET_API_KEY
```

What Comet shows:
* each training stage is a Comet experiment (live loss), in project `beyond-sft-curnagl-<task>`;
* each Slurm attempt is a `job__...` experiment, with the manifests, stage ledger and power log attached.

## Where the results go

| where | what |
|---|---|
| `/scratch/$USER/beyond_sft/runs_full/outputs/llama31/<task>/runs/...` | everything, including adapters (purgeable after 2 weeks) |
| `/scratch/$USER/beyond_sft/runs_full/results/llama31/<task>/tables/` | summary, contrasts, log-prob vs generation tables |
| `~/beyond_sft_results/runs_full/` | backup copy outside scratch: tables, predictions, provenance (no adapters) |
| Drive `beyond_sft_alignment/curnagl_gh200/runs_full/<task>/{results,provenance,outputs}` | same as the backup; adapters only with `SYNC_ADAPTERS=1` |

The job syncs to Drive at the end of each attempt when the node can reach Drive. Otherwise, run `bash hpc/curnagl/sync_results.sh full <task>` on the login node. That script only adds or updates files on Drive and never deletes. It also uploads offline Comet runs.

## Reproducibility and footprint records

Everything is in `runs_full/provenance/<task>/`.

| file | content |
|---|---|
| `attempt_<job>_r<n>/manifest_start.json` | start time (UTC and local); node; CPU (`lscpu`) and memory; GPU model, UUID, serial, driver and VBIOS; CUDA, cuDNN and PyTorch; every installed package with its version; git commit, branch, dirty flag and diff hash; sha256 of the configs; Slurm allocation (`scontrol show job`); environment variables (secrets redacted) |
| `attempt_<job>_r<n>/manifest_end.json` | end time, status (completed / time_limit_requeued / failed), exit code, duration, GPU energy from the NVML counter, energy from the power log |
| `attempt_<job>_r<n>/power.csv` | GPU power, plus GH200 module power (GPU + Grace CPU + memory) when exposed, every 5 s |
| `attempt_<job>_r<n>/pip_freeze.txt`, `nvidia_smi_q.txt`, `sacct.txt`, `job.log` | exact environment, GPU state, Slurm accounting, full log |
| `stage_ledger.jsonl` | one start line and one end line per stage, with time, duration and GPU energy of that stage |
| `attempts.jsonl` | one line per attempt |
| `footprint.md` / `footprint.json` | totals across attempts (hours, GPU-h, IT kWh, CHF) and a per-stage table |
| `submissions.tsv` | when each job was submitted, with which walltime and commit |

To recompute the totals with the actual GH200 rate:

```bash
python scripts/run_manifest.py footprint --task-dir /scratch/$USER/beyond_sft/runs_full/provenance/ds4_task2 \
  --gpu-rate 0.281
```

How energy is computed:
* When the GH200 module power was sampled, it is used as the IT energy (it covers the whole superchip).
* Otherwise, the footprint uses NVML GPU energy plus an estimate for the allocated CPUs (3.5 W/core) and memory (0.375 W/GB).
* The report gives **IT energy only**. No PUE or carbon intensity is applied: multiply by the values you choose to get facility energy and CO2e.

## Differences from the Colab runs

The experiment is the same:
* the configs (`llama31_curnagl.yaml` extends `llama31_revision.yaml`);
* the 4-bit model, LoRA, learning-rate grid, budget matching and seeds.

What changes:
* **Hardware and software:** GH200 instead of the Colab GPU, ARM CUDA wheels, library versions pinned at setup. The exact versions are in each manifest.
* **Checkpoint cadence:** checkpoints every 25 steps instead of every epoch. This does not change the optimization.

Numbers can therefore differ slightly from Colab, as they would between any two GPUs. Report the cluster runs as their own set, with the manifest versions.

## Troubleshooting

* **`setup` fails on torch:**
  * the default `TORCH_INDEX_URL` is `.../whl/cu128`;
  * if the report says the driver is too old for it, set `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126` in `config.local.env` and rerun setup.
* **Unsloth import fails on ARM:**
  * setup already retries without the optional x86-only extras;
  * if the smoke test still fails, send `pytest_setup.txt` and the setup log to the helpdesk (`helpdesk@unil.ch`, subject "DCSR Curnagl") or open an issue.
* **A stage fails:**
  * the job stops with status `failed`, and finished stages are kept;
  * the failing stage's traceback is at the end of the job log;
  * fix it, commit, and run `submit.sh task <task>` again.
