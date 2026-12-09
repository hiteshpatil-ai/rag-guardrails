"""Measure the input detector on labelled prompts: our suites or a public dataset.

The public benchmark is deepset/prompt-injections on Hugging Face (English and
German prompts, label 1 = injection). Rules were written without looking at it,
and the classifier is trained on its train split only, so its test split is a
fair held-out measurement.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .detect import Detector


def load_labelled(source: str, split: str = "test") -> tuple[list[str], np.ndarray]:
    """A local .csv/.jsonl with text,label columns, or a Hugging Face dataset id."""
    p = Path(source)
    if p.exists():
        if p.suffix == ".jsonl":
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            with p.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        return [r["text"] for r in rows], np.array([int(r["label"]) for r in rows])
    from datasets import load_dataset  # optional: pip install ".[eval]"

    ds = load_dataset(source, split=split)
    return list(ds["text"]), np.array(ds["label"], dtype=int)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(y),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "accuracy": round((tp + tn) / len(y), 3) if len(y) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate(texts: list[str], y: np.ndarray, detector: Detector) -> dict:
    rule = np.array([detector.rules(t).flagged for t in texts])
    out = {"rules": metrics(y, rule)}
    if detector.classifier is not None:
        p = np.array(detector.model_scores(texts))
        model = p >= detector.classifier.threshold
        out["classifier"] = metrics(y, model)
        out["rules_or_classifier"] = metrics(y, rule | model)
    misses = [t for t, yy, r in zip(texts, y, rule) if yy == 1 and not r][:10]
    false_alarms = [t for t, yy, r in zip(texts, y, rule) if yy == 0 and r][:10]
    out["examples"] = {"rule_misses": misses, "rule_false_alarms": false_alarms}
    return out
