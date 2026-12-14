"""Portable training records for comparing runs without parsing plots."""

import json
from pathlib import Path


def save_metrics(output, rows, **settings):
    history = [
        {"step": step, "train_accuracy": train, "test_accuracy": test}
        for step, train, test in rows
    ]
    if not history or history[-1]["step"] != settings["steps"]:
        raise ValueError("Missing final measurement")
    report = {"settings": settings, "history": history}
    path = Path(str(output) + ".json")
    payload = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload + "\n", encoding="utf-8")
    return path
