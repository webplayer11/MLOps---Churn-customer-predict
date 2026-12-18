"""Evidently reports for a scored batch and the fixed training reference."""

import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from local_worker import CAT, NUM, TRAIN_FILE, digest_bytes, load_model_release, prob, read_csv_bytes, read_csv_file, validate_and_prepare_batch

REPORT_SAMPLE_SIZE = 5000


def _sample(frame):
    return frame.sample(n=min(REPORT_SAMPLE_SIZE, len(frame)), random_state=42).copy()


def drift_report(root: Path, run_dir: Path, job: Path, release: str):
    source = root / "input" / TRAIN_FILE
    raw_reference = source.read_bytes()
    reference = _sample(validate_and_prepare_batch(read_csv_bytes(raw_reference))[0])
    current = _sample(validate_and_prepare_batch(read_csv_file(run_dir / "features.csv"))[0])
    state = load_model_release(root, release)
    if not state["ok"]:
        raise ValueError(state["message"])
    reference["p_churn"] = prob(state["bundle"]["model"], reference)
    scores = pd.read_csv(run_dir / "predictions.csv", dtype={"customerID": str}).set_index("customerID")
    current["p_churn"] = scores.loc[current.index, "p_churn"]
    schema = DataDefinition(numerical_columns=[*NUM, "p_churn"], categorical_columns=CAT)
    snapshot = Report([DataSummaryPreset(), DataDriftPreset()]).run(
        Dataset.from_pandas(current.reset_index(drop=True), data_definition=schema),
        Dataset.from_pandas(reference.reset_index(drop=True), data_definition=schema),
    )
    json_path = job / "evidently.json"
    result = snapshot.json()
    json_path.write_text(result if isinstance(result, str) else json.dumps(result), encoding="utf-8")
    html_path = job / "evidently.html"
    snapshot.save_html(str(html_path))
    return (json_path, html_path), digest_bytes(raw_reference)
