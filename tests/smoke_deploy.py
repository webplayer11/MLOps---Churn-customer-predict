"""Exercise a deployed API through the same HTTP client as the Windows app."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from artifact_storage import fingerprint
from remote_client import VpsClient


def wait_done(client, job_id, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.job(job_id)
        if job["state"] == "done":
            return job
        if job["state"] == "error":
            raise RuntimeError(job["message"])
        time.sleep(0.7)
    raise TimeoutError(f"Hết thời gian chờ job {job_id}.")


def verify_archive(client, job_id, output, expected=()):
    output = output / f"{job_id}.zip"
    client.download(job_id, output)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(expected).issubset(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["job_id"] == job_id
    return manifest, output


def exercise(client, score_path, labels_path, as_of, output, *, expected_version=None, expect_keep=False):
    health = client.health()
    assert health["ready"], health
    score = client.submit("score", score_path, as_of)
    score_job = wait_done(client, score["job_id"])
    duplicate = client.submit("score", score_path, as_of)
    assert duplicate["job_id"] == score["job_id"] and duplicate["duplicate"]
    score_manifest, score_zip = verify_archive(client, score["job_id"], output, (
        "predictions.csv", "drift.csv", "scenarios.csv", "evidently.html", "evidently.json",
    ))
    assert score_manifest["mlflow_run_id"] and score_manifest["zenml_run_id"]
    digest, size = fingerprint(score_path)
    assert (score_manifest["input"]["sha256"], score_manifest["input"]["size"]) == (digest, size)
    assert score_manifest["objects"]["input"]["sha256"] == digest
    score_run_id = score_job["score_run_id"]
    assert any(run["score_run_id"] == score_run_id for run in client.runs())
    model_version = score_manifest["model_version"]
    if expected_version is not None:
        assert model_version == expected_version, model_version

    requested = client.submit("evaluate", labels_path, as_of, score_run_id)
    evaluated = wait_done(client, requested["job_id"])
    evaluated_manifest, _ = verify_archive(client, requested["job_id"], output, ("metrics.json", "decision.json"))
    assert evaluated_manifest["input"]["sha256"] == fingerprint(labels_path)[0]
    assert evaluated_manifest["score_run_id"] == score_run_id and evaluated_manifest["model_version"] == model_version
    assert evaluated["summary"]["metrics"]["coverage"] == 1.0
    if expect_keep:
        assert "Giữ model" in evaluated["summary"]["decision"]
    return {
        "score_job_id": score["job_id"], "evaluation_job_id": requested["job_id"], "score_run_id": score_run_id,
        "model_version": model_version, "scored": score_job["summary"]["scored_count"],
        "coverage": evaluated["summary"]["metrics"]["coverage"], "decision": evaluated["summary"]["decision"],
        "score_zip_sha256": fingerprint(score_zip)[0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--score", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--as-of")
    parser.add_argument("--model-version")
    parser.add_argument("--expect-keep", action="store_true")
    parser.add_argument("--verify-job", help="Verify that a job and its ZIP survived restart.")
    args = parser.parse_args()
    if args.url:
        os.environ["TELCO_API_URL"] = args.url
    client = VpsClient.from_env()
    if client is None:
        parser.error("Cần --url hoặc TELCO_API_URL.")
    with TemporaryDirectory(prefix="telco-deploy-smoke-") as temporary:
        output = Path(temporary)
        if args.verify_job:
            job = wait_done(client, args.verify_job)
            manifest, archive = verify_archive(client, args.verify_job, output)
            result = {"job_id": job["job_id"], "model_version": manifest["model_version"],
                      "zip_sha256": fingerprint(archive)[0]}
        else:
            if not (args.score and args.labels and args.as_of):
                parser.error("Cần --score, --labels và --as-of.")
            result = exercise(client, args.score, args.labels, args.as_of, output,
                              expected_version=args.model_version, expect_keep=args.expect_keep)
    print(json.dumps(result, ensure_ascii=False))
