# Beyond Supervised Fine-Tuning
> **Evaluating Preference-Based Post-Training Methods for Political Text Annotation with Large Language Models**

---

[![Computational Social Science](https://img.shields.io/badge/Domain-Computational%20Social%20Science-blue.svg)](#)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](#)
[![Unsloth](https://img.shields.io/badge/Backend-Unsloth%20%2F%20TRL-orange.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](#)

This repository holds the code for the revision runs of the paper: **Supervised Fine-Tuning (SFT)** compared with **Preference Alignment (PA)**, namely **Direct Preference Optimization (DPO)** and **Kahneman–Tversky Optimization (KTO)**, on low-data political text classification tasks with Llama 3.1 8B. The runs execute on the UNIL Curnagl cluster (one GH200 GPU per task). The code of the submitted manuscript is in the original `Beyond-SFT` repository.

## Quickstart

Everything runs on Curnagl, one Slurm job per task. Setup, cost estimate, checkpoints and provenance records are described in [hpc/curnagl/README.md](hpc/curnagl/README.md).

```bash
bash hpc/curnagl/submit.sh setup             # build and check the GH200 environment (once)
bash hpc/curnagl/submit.sh smoke ds4_task2   # 50 examples, 1 seed: check everything runs
bash hpc/curnagl/submit.sh task ds4_task2    # full protocol for one task
```

The protocol itself (seeds, budget matching, learning-rate grid, negative strategies, statistics) is described in [docs/REVISION_PROTOCOL.md](docs/REVISION_PROTOCOL.md).

## ABSTRACT

The complexity and inherent ambiguity of political text annotation tasks present a persistent challenge in social science research, particularly in low-data regimes where expert labels are scarce. While Supervised Fine-Tuning (SFT) is the prevailing post-training paradigm for Large Language Models (LLMs), the efficacy of Preference Alignment (PA) methods remains largely unexplored in this domain. This study addresses the question of whether PA strategies, such as Direct Preference Optimization (DPO) and Kahneman–Tversky Optimization (KTO), enhance classification performance over SFT alone in political text classification. Reusing a prior experimental design across three low-data political annotation tasks, we systematically compare SFT against standalone and sequential PA configurations using the Llama 3.1:8B and Gemma 3:12B models, employing a candidate-label log-probabilities method. Our findings show that applying a PA method after SFT can improve performance in some data regimes. SFT followed by DPO with model-based hard negatives was the most frequent top configuration and outperformed SFT alone in about half of the settings. Without prior SFT, DPO remained close to zero-shot performance, while KTO improved with more data but still trailed SFT in most settings. This research provides practical guidelines and epistemological reflexivity for implementing PA in social science workflows, underscores the enhanced performance of smaller, fine-tuned models over proprietary baselines, and reinforces the conclusion that researchers must deliberately select a post-training strategy tailored to the specific conceptual and data constraints of their annotation task.

---

## 🗺️ Pipeline & Orchestration Architecture

```mermaid
flowchart TD
    RawData[Raw Datasets] --> PrepareData[prepare_data.py]
    PrepareData --> TestSplit[Evaluation Split]
    PrepareData --> TrainSubset[Training Subset: 50, 100, 250, 500, 1000]
    
    TrainSubset --> ScoreBase[score.py: Pretrained Baseline]
    
    TrainSubset --> TrainSFT[train.py sft: SFT Pilot Adapter]
    TrainSFT --> SFTPreds[Train & Test Predictions]
    
    SFTPreds --> TagHard[train.py tag-hard-cases: Margin-Based & Misclassified Identification]
    TagHard --> BuildPrefs[train.py build-preferences: Pairwise & KTO Datasets]
    
    BuildPrefs --> TrainDPO[train.py dpo: DPO Alignment]
    BuildPrefs --> TrainKTO[train.py kto: KTO Alignment]
    
    ScoreBase --> Aggregate[aggregate.py: Comprehensive Tables & Figures]
    TrainSFT --> Aggregate
    TrainDPO --> Aggregate
    TrainKTO --> Aggregate
```

The workflow executes in a modular, highly reproducible sequence:
1. **Data Preprocessing (`prepare_data.py`)**: Stratifies datasets and generates standardized train-size subsets.
2. **Pretrained Baseline (`score.py`)**: Runs zero-shot/few-shot evaluations on the base model using candidate log-probability scoring.
3. **SFT Pilot Training (`train.py sft`)**: Trains a supervised adapter on the training subset using LoRA.
4. **Hard Case Tagging (`train.py tag-hard-cases`)**: Scores the dataset and tags low-confidence (margin-based) and misclassified examples.
5. **Preference Dataset Construction (`train.py build-preferences`)**: Generates pairwise DPO rows (`chosen` vs. `rejected`) and binary KTO rows (`desirable` vs. `undesirable`).
6. **Preference Alignment (`train.py dpo` / `kto`)**: Optimizes the model starting from the base model or the SFT pilot adapter.
7. **Aggregation & Reporting (`aggregate.py`)**: Generates comparative leaderboards, per-class breakdowns, training curves, and confusion matrices.

---

## 📊 Supported Tasks & Data Registry

The pipeline supports three low-performance, high-ambiguity annotation tasks derived from the computational social science study of Alizadeh et al. (2025). The settings are loaded from the task registry in `configs/llama31.yaml`. Each task has one provided training file per size in `data/raw_or_samples/`, used as is by every seed.

| Task ID | Dataset Source | Target Concept | Admissible Classes | Eval Size | Training Regimes |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **`ds1_task6`** | Tweets (2020-2021) | Content Moderation Superframes | **A**: Policy, **B**: Morality/Law, **C**: Economics, **D**: Other | 843 | `[50, 100, 250, 500]` |
| **`ds3_task6`** | Congress Tweets (2017-22) | Political Superframes | **A**: Policy, **B**: Morality/Law, **C**: Economics, **D**: Other | 341 | `[50, 100, 250, 500]` |
| **`ds4_task2`** | News Articles | Problem / Solution / Neutral | **A**: Problem, **B**: Solution, **C**: Neutral | 196 | `[50, 100, 250, 500, 1000]` |

---

## 🧪 Alignment Strategies & Data Allocation

### 1. DPO Preference Construction Strategies
Preference alignment is framed over **closed-label choices**: the chosen answer is the gold label and the rejected answer is a wrong label. Four strategies pick the rejected label:
*   **`random_wrong`**: one wrong label drawn uniformly at random.
*   **`hard_negative`**: the wrong label that the SFT adapter, trained on this example, scores highest.
*   **`hard_negative_oof`**: the same, but scored by an SFT model that never saw the example (5-fold out-of-fold).
*   **`all_wrong`**: every wrong label, giving K−1 pairs per example.

### 2. KTO Dataset Construction
KTO evaluates binary desirability rather than pairwise comparisons. The pipeline structures KTO as an all-label dataset:
*   **1 Desirable Row**: `Prompt` + Gold JSON label completion (`label = True`).
*   **K-1 Undesirable Rows**: `Prompt` + each incorrect JSON label completion (`label = False`).

### 3. Data Allocation Regimes
The pipeline supports two allocation regimes:
*   **`shared`**: SFT and the preference optimization step both train on the full selected subset.
*   **`sft25_dpo75`**: SFT is trained on a stratified 25% split of the training subset. The SFT pilot then generates hard negatives and builds preferences strictly on the remaining 75% of the subset, isolating the alignment step from SFT training rows.

---

## 📁 Repository Structure

```directory
Beyond-SFT-revision/
├── configs/
│   ├── llama31.yaml              # Base settings and task registry for Llama 3.1 8B Instruct
│   ├── llama31_revision.yaml     # Revision protocol (extends llama31.yaml)
│   └── llama31_curnagl.yaml      # Cluster runs: 3 seeds, step checkpoints (extends the revision config)
├── data/raw_or_samples/          # Provided train files per size and eval files, per task
├── docs/                         # Revision protocol, methodological decisions, hard-case tagging
├── hpc/curnagl/                  # Slurm jobs, setup, submission, Drive sync, cluster README
├── scripts/
│   ├── train.py                  # CLI: prepare, SFT, DPO, KTO, OOF scoring, and the full protocol
│   ├── score.py                  # Zero-shot baseline with candidate log-probability scoring
│   ├── score_generation.py       # Free generation scoring (greedy and sampled)
│   ├── compare_scoring.py        # Log-prob vs generation comparison
│   ├── stats.py                  # Paired bootstrap contrasts and summary tables
│   ├── estimate_cost.py          # GPU-hours and cost estimate per task
│   ├── run_manifest.py           # Environment, start/stop and energy records per job
│   └── comet_status.py           # Check runs in Comet
├── src/topic_alignment/          # Package: data, prompting, training, inference, stats, provenance
├── tests/                        # Unit tests (run by the setup job on the cluster)
├── dataset_task_mappings.csv     # Dataset registry metadata
├── pyproject.toml
└── requirements.txt
```

---

## 📈 Evaluation & Candidate Log-Probability Scoring

To bypass the stochasticity and formatting failures of auto-regressive generation, predictions are scored using a **closed-label candidate log-probability scoring** method:
1. Admissible class labels are structured as short, canonical JSON completions (e.g., `{"label":"A"}`, `{"label":"B"}`).
2. The pipeline calculates the exact conditional log-probability assigned by the model to each candidate completion.
3. Class scores are normalized across candidates:
   $$P(\text{Class } c) = \frac{\exp(\log P(c))}{\sum_{i} \exp(\log P(i))}$$
4. The predicted class corresponds to the candidate obtaining the highest score. Score margins between the top two classes serve as a robust measure of model uncertainty.

---
