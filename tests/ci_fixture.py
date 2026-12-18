"""Create synthetic Telco-format inputs and a real LightGBM seed model for CI."""

import argparse
import random
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_worker import DEFAULT_RELEASE, TRAIN_FILE, _publish_candidate_release, digest_file, set_active_release
from local_worker import train_candidate_bundle, validate_and_prepare_batch


def create_fixture(root: Path):
    rng = random.Random(171)
    rows = []
    for index in range(3550):
        tenure = rng.randrange(1, 73)
        monthly = rng.randrange(35, 121)
        rows.append({
            "customerID": f"ci-{index:05d}", "gender": rng.choice(["Female", "Male"]),
            "SeniorCitizen": rng.choice(["0", "1"]), "Partner": rng.choice(["Yes", "No"]),
            "Dependents": rng.choice(["Yes", "No"]), "tenure": tenure,
            "InternetService": rng.choice(["DSL", "Fiber optic"]), "OnlineSecurity": rng.choice(["Yes", "No"]),
            "OnlineBackup": rng.choice(["Yes", "No"]), "DeviceProtection": rng.choice(["Yes", "No"]),
            "TechSupport": rng.choice(["Yes", "No"]), "StreamingTV": rng.choice(["Yes", "No"]),
            "StreamingMovies": rng.choice(["Yes", "No"]),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"]),
            "PaperlessBilling": rng.choice(["Yes", "No"]), "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure, "Churn": "Yes" if tenure <= 20 else "No",
        })
    data = pd.DataFrame(rows)
    reference = root / "input" / TRAIN_FILE
    reference.parent.mkdir(parents=True, exist_ok=True)
    training = data.iloc[:2150]
    training.to_csv(reference, index=False)
    features = validate_and_prepare_batch(training)[0]
    labels = training.set_index("customerID")["Churn"].map({"Yes": 1, "No": 0})
    bundle = train_candidate_bundle(
        features.iloc[:1100], labels.iloc[:1100], features.iloc[1100:1600], labels.iloc[1100:1600],
        features.iloc[1600:], labels.iloc[1600:], DEFAULT_RELEASE,
    )
    _publish_candidate_release(root, bundle, digest_file(reference), {"train_device": "CPU", "synthetic": True})
    set_active_release(root, DEFAULT_RELEASE)
    batch = data.iloc[2150:3350]
    day = "2026-12-10"
    score = batch.drop(columns="Churn").assign(as_of=day).to_csv(index=False)
    truth = batch[["customerID", "Churn"]].assign(as_of=day).to_csv(index=False)
    (root / "score.csv").write_text(score, encoding="utf-8")
    (root / "labels.csv").write_text(truth, encoding="utf-8")
    with ZipFile(root / "batches.zip", "w", ZIP_DEFLATED) as archive:
        archive.writestr(f"app_test_batches/predict_{day}.csv", score)
        archive.writestr(f"app_test_batches/labels_{day}.csv", truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    create_fixture(parser.parse_args().root.resolve())
