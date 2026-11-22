"""Construction of DPO rejected labels.

Kept free of model code so the logic can be unit-tested without a GPU.
"""

from __future__ import annotations

import random
from typing import Any

import pandas as pd


def _top_wrong_label(record: dict[str, Any], other_labels: list[str]) -> str:
    return max(other_labels, key=lambda candidate: float(record[f"score__{candidate}"]))


def select_rejected_labels(
    strategy: str,
    gold_label: str,
    labels: list[str],
    rng: random.Random,
    in_sample_record: dict[str, Any] | None = None,
) -> list[str]:
    """Return the rejected label(s) paired with the gold label for one example.

    - random_wrong: one uniformly sampled incorrect label.
    - hard_negative: the incorrect label the SFT model trained *on this example*
      scores highest (the strategy of the submitted manuscript).
    - all_wrong: every incorrect label, giving K-1 pairs per example.
    """
    other_labels = [label for label in labels if label != gold_label]
    if strategy == "random_wrong":
        return [rng.choice(other_labels)]
    if strategy == "all_wrong":
        return other_labels
    if strategy == "hard_negative":
        if in_sample_record is None:
            raise ValueError("hard_negative needs the in-sample SFT scores.")
        return [_top_wrong_label(in_sample_record, other_labels)]
    raise ValueError(f"Unsupported strategy: {strategy}")



def rejected_label_agreement(tables: dict[str, pd.DataFrame], reference: str) -> dict[str, float]:
    """Share of examples whose rejected label equals the reference strategy's.

    Reported because single-negative strategies coincide by chance in 1/(K-1) of the
    cases, which bounds how different two strategies can be.
    """
    if reference not in tables:
        return {}
    reference_map = tables[reference].set_index("example_id")["rejected_label"]
    agreement: dict[str, float] = {}
    for strategy, table in tables.items():
        if strategy == reference or table["example_id"].duplicated().any():
            continue
        other = table.set_index("example_id")["rejected_label"]
        shared = reference_map.index.intersection(other.index)
        if len(shared):
            agreement[strategy] = float((reference_map.loc[shared] == other.loc[shared]).mean())
    return agreement
