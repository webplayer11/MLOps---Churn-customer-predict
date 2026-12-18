"""Verify the integrated batch loop, late labels, one promotion, and rollback."""

import argparse
import io
import json
import os
import subprocess
import sys
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from fastapi.testclient import TestClient
from mlflow import MlflowClient

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import create_app
from job_store import job_key, queue_json
from local_worker import DEFAULT_ROOT, TRAIN_FILE, get_active_release, read_csv_file
from mlops_registry import Registry
from smoke_api import running_process, wait_for


def run_smoke(source, root):
    release = get_active_release(source)
    base = read_csv_file(source / "input" / TRAIN_FILE)
    base = base.loc[base["InternetService"].ne("No")].sample(n=1700, random_state=11).reset_index(drop=True)
    base["Churn"] = base["tenure"].astype(int).ge(36).map({True: "Yes", False: "No"})

    for setting in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI", "ZENML_STORE_URL", "ZENML_SERVER_URL",
                    "ZENML_ACTIVE_STACK_ID", "R2_BUCKET", "R2_ENDPOINT", "R2_PREFIX"):
        os.environ.pop(setting, None)
    os.environ.update({
        "TELCO_ROOT": str(root), "TELCO_MLFLOW_MODEL": "telco-churn-smoke", "TELCO_API_TOKEN": "",
        "ZENML_CONFIG_PATH": str(root / "zenml"), "ZENML_ANALYTICS_OPT_IN": "false", "DO_NOT_TRACK": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH")])),
    })
    shutil.copytree(source / "models" / release, root / "models" / release)
    input_folder = root / "input"
    input_folder.mkdir()
    base.iloc[:500].to_csv(input_folder / TRAIN_FILE, index=False)
    registry = Registry(root)
    initial = registry.register(release, {"test_reference": True}, "seed")
    assert registry.switch(initial, None, job_key("seed", initial)) == "applied"
    client = MlflowClient(tracking_uri=registry.client.tracking_uri)
    os.environ["MLFLOW_TRACKING_URI"] = registry.client.tracking_uri
    restored = Registry(root / "restored").model(initial)
    assert restored["release"] == release
    assert (root / "restored" / "models" / release / "model.joblib").is_file()
    os.environ.pop("MLFLOW_TRACKING_URI")

    def champion():
        return str(client.get_model_version_by_alias(registry.name, "champion").version)

    results = []
    worker_log = root / "worker.log"
    worker_args = ["-X", "utf8", str(SRC_DIR / "local_worker.py"), "--mlops"]
    with running_process(worker_args, dict(os.environ), worker_log) as worker, TestClient(create_app()) as api:
        wait_for(lambda: api.get("/healthz").status_code == 200, [worker])

        def submit(data, date, kind, score_run_id=None):
            fields = {"kind": kind, "as_of": date}
            if score_run_id:
                fields["score_run_id"] = score_run_id
            submitted = api.post("/v1/jobs", data=fields, files={"file": ("batch.csv", data, "text/csv")})
            job_id = submitted.raise_for_status().json()["job_id"]
            def final_state():
                state = api.get(f"/v1/jobs/{job_id}").raise_for_status().json()
                return state if state["state"] in {"done", "error"} else None

            state = wait_for(final_state, [worker])
            assert state["state"] == "done", state
            payload = api.get(f"/v1/jobs/{job_id}/result").raise_for_status().content
            with ZipFile(io.BytesIO(payload)) as archive:
                assert archive.testzip() is None
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["zenml_run_id"] and manifest["mlflow_run_id"]
                assert client.get_run(manifest["mlflow_run_id"]).info.status == "FINISHED"
                if kind == "score":
                    html = archive.read("evidently.html")
                    assert b"<html" in html[:1024].lower()
                    assert json.loads(archive.read("evidently.json"))
                    assert len(manifest["drift_reference_sha256"]) == 64
            results.append(manifest)
            return state["summary"]

        def score(rows, date):
            return submit(rows.drop(columns="Churn").to_csv(index=False).encode(), date, "score")

        def evaluate(rows, date, run, *, replay=False):
            labels = rows[["customerID", "Churn"]].assign(as_of=date).to_csv(index=False).encode()
            return submit(labels + (b"\n" if replay else b""), date, "evaluate", run["score_run_id"])

        older, newer, probe = base.iloc[500:900], base.iloc[900:1300], base.iloc[1300:1500]
        first_date, second_date = "2026-11-10", "2026-11-11"
        older_run, newer_run = score(older, first_date), score(newer, second_date)
        assert older_run["model_version"] == newer_run["model_version"] == initial
        kept = evaluate(newer, second_date, newer_run)
        assert "Chưa đủ kỳ" in kept["decision"], kept
        assert champion() == initial
        canonical = root / "runs" / release / second_date / "label_snapshot.json"
        full_snapshot = queue_json(canonical)
        partial = evaluate(newer.iloc[:150], second_date, newer_run)
        assert partial["metrics"]["coverage"] < 1
        assert queue_json(canonical) == full_snapshot and full_snapshot["labeled"] == len(newer)

        promoted = evaluate(older, first_date, older_run)
        comparison = promoted["candidate_comparison"]
        assert "kích hoạt" in promoted["decision"], promoted
        assert comparison["train_periods"] == [first_date] and comparison["holdout_as_of"] == second_date
        assert comparison["candidate"]["AP"] > comparison["current"]["AP"]
        assert comparison["candidate"]["recall"] >= comparison["current"]["recall"]
        promoted_version = champion()
        assert promoted_version != initial
        assert score(probe, "2026-11-12")["model_version"] == promoted_version

        assert registry.switch(initial, promoted_version, uuid4().hex) == "applied"
        replayed = evaluate(older, first_date, older_run, replay=True)
        assert "Giữ model đang phục vụ" in replayed["decision"], replayed
        assert champion() == initial
        assert len(client.search_model_versions(f"name = '{registry.name}'")) == 2
        assert score(probe, "2026-11-13")["model_version"] == initial

    print(json.dumps({
        "zenml_runs": len({item["zenml_run_id"] for item in results}),
        "tracking_runs": len({item["mlflow_run_id"] for item in results}),
        "initial_version": initial, "promoted_version": promoted_version, "version_after_rollback": champion(),
        "holdout": comparison["holdout_as_of"], "AP_before": comparison["current"]["AP"],
        "AP_after": comparison["candidate"]["AP"], "recall_before": comparison["current"]["recall"],
        "recall_after": comparison["candidate"]["recall"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlops-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--state-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = args.mlops_root.resolve()
    if args.state_root:
        run_smoke(source, args.state_root.resolve())
    else:
        # Let the child release the SQLite connections before removing its files.
        with TemporaryDirectory(prefix="telco-mlops-smoke-") as directory:
            result = subprocess.run([
                sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                "--mlops-root", str(source), "--state-root", directory,
            ])
            if result.returncode:
                log = Path(directory) / "worker.log"
                if log.is_file():
                    print(log.read_text(encoding="utf-8", errors="replace")[-12000:], file=sys.stderr)
        raise SystemExit(result.returncode)
