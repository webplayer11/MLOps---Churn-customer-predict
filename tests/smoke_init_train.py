"""Verify first-model training through the local queue and the HTTP MLOps stack."""

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ci_fixture import create_fixture
from job_store import queue_json, submit_local_job
from local_worker import DEFAULT_RELEASE, TRAIN_FILE
from remote_client import VpsClient
from smoke_api import PERIOD, running_process, wait_for


def verify_initial_release(root, job_id, history, expected_version):
    job = root / "demo_jobs" / job_id
    model = root / "models" / DEFAULT_RELEASE
    assert (model / "model.joblib").is_file()
    source_hash = hashlib.sha256(history.read_bytes()).hexdigest()
    assert (root / "input" / TRAIN_FILE).read_bytes() == history.read_bytes()
    assert queue_json(model / "manifest.json")["train_sha256"] == source_hash
    with (model / "data_split.csv").open(encoding="utf-8", newline="") as file:
        assert Counter(row["split"] for row in csv.DictReader(file)) == {"Train": 1290, "Validation": 430, "Test": 430}
    with ZipFile(job / "result.zip") as archive:
        assert archive.testzip() is None
        assert {"manifest.json", "baseline.csv", "report.md"} <= set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["model_version"] == expected_version
        assert manifest["train_sha256"] == source_hash and 0 <= manifest["threshold"] <= 1
        return manifest


def exercise(root, fixture, constant, remote, log_dir):
    root.mkdir()
    assert not (root / "models").exists() and not (root / "input").exists()
    history = fixture / "input" / TRAIN_FILE
    scores, labels = fixture / "score.csv", fixture / "labels.csv"
    altered = log_dir / "altered.csv"
    altered.write_bytes(history.read_bytes() + b"\n")
    env = {key: value for key, value in os.environ.items() if key not in {
        "MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI", "ZENML_STORE_URL", "ZENML_SERVER_URL",
        "ZENML_ACTIVE_STACK_ID", "R2_BUCKET", "R2_ENDPOINT", "R2_PREFIX",
    }}
    env.update(TELCO_ROOT=str(root), TELCO_API_TOKEN="init-smoke-token", ZENML_CONFIG_PATH=str(root / "zenml"),
               TELCO_MLFLOW_MODEL="telco-init-smoke", ZENML_ANALYTICS_OPT_IN="false", DO_NOT_TRACK="1",
               MLFLOW_DISABLE_AGENT_HINT="1", PYTHONIOENCODING="utf-8", TELCO_INIT_MIN_TEST_AP="0.5",
               TELCO_INIT_MIN_TEST_RECALL="0.5",
               PYTHONPATH=os.pathsep.join(filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH")])))

    def check_loop(send, read_job, health, processes, prequeued_id=None):
        def terminal(job_id):
            status = read_job(job_id)
            return status if status.get("state") in {"done", "error"} else None

        wait_for(lambda: health().get("needs_initial_model"), processes)
        if remote:
            wait_for(lambda: "Chưa có mô hình gốc" in read_job(prequeued_id)["message"], processes)
            assert read_job(prequeued_id)["state"] == "queued"
            try:
                send("score", scores, PERIOD)
            except OSError as error:
                assert "HTTP 409" in str(error) and "Chưa có mô hình gốc" in str(error), error
            else:
                raise AssertionError("API nhận job score dù đang chờ mô hình gốc.")
        else:
            denied = send("score", scores, PERIOD)
            status = wait_for(lambda: terminal(denied["job_id"]), processes)
            assert status["state"] == "error" and "Chưa có mô hình gốc" in status["message"], status

        for wrong, expected in ((labels, "đủ 16 cột"), (constant, "chưa đạt chất lượng")):
            bad = send("init_train", wrong)
            status = wait_for(lambda: terminal(bad["job_id"]), processes)
            assert status["state"] == "error" and expected in status["message"], status
            assert not list((root / "models").glob("*/model.joblib")) and not (root / "input" / TRAIN_FILE).exists()

        initialized = send("init_train", history)
        identity = initialized["job_id"]
        status = wait_for(lambda: terminal(identity), processes)
        assert status["state"] == "done", status
        version = "1" if remote else DEFAULT_RELEASE
        manifest = verify_initial_release(root, identity, history, version)
        duplicate = send("init_train", history, "2026-12-11")
        assert duplicate["job_id"] == identity
        if remote:
            assert duplicate["duplicate"] and manifest["zenml_run_id"] and manifest["mlflow_run_id"]
            assert manifest["objects"]["input"]["uri"].startswith("local://")
        else:
            assert queue_json(root / "models" / "active_release.json")["active_release"] == DEFAULT_RELEASE

        # Simulate a worker interruption after activation but before recording success.
        path = root / "demo_jobs" / identity / "status.json"
        (path.parent / "simulated.tmp").write_text('{"state":"running"}', encoding="utf-8")
        (path.parent / "simulated.tmp").replace(path)
        resumed = wait_for(lambda: terminal(identity), processes)
        assert resumed["state"] == "done" and resumed["summary"]["model_version"] == version, resumed

        conflicting = send("init_train", altered)
        status = wait_for(lambda: terminal(conflicting["job_id"]), processes)
        assert status["state"] == "error" and "Đã có mô hình gốc" in status["message"], status
        assert len(list((root / "models").glob("*/model.joblib"))) == 1
        wait_for(lambda: health().get("ready") or health().get("model_ok"), processes)
        scored = send("score", scores, PERIOD)
        if prequeued_id:
            assert scored["job_id"] == prequeued_id and scored["duplicate"]
        scored_status = wait_for(lambda: terminal(scored["job_id"]), processes)
        assert scored_status["state"] == "done", scored_status
        evaluated = send("evaluate", labels, PERIOD, scored_status)
        result = wait_for(lambda: terminal(evaluated["job_id"]), processes)
        assert result["state"] == "done" and result["summary"]["metrics"]["coverage"] == 1.0, result
        return identity, resumed["summary"]["metrics"], scored_status["summary"]["scored_count"]

    worker_args = [str(SRC_DIR / "local_worker.py"), "--mlops"] if remote else [str(SRC_DIR / "local_worker.py")]
    with ExitStack() as processes:
        if remote:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            args = ["-m", "uvicorn", "api:create_app", "--factory", "--host", "127.0.0.1", "--port", str(port)]
            api = processes.enter_context(running_process(args, env, log_dir / "api.log"))
            wait_for(lambda: httpx.get(url + "/healthz", trust_env=False).status_code == 503, [api])
            client = VpsClient(url, token=env["TELCO_API_TOKEN"])
            prequeued_id = client.submit("score", scores, PERIOD)["job_id"]

        worker = processes.enter_context(running_process(worker_args, env,
                                         log_dir / ("mlops-worker.log" if remote else "local-worker.log")))
        if remote:
            def send(kind, path, period=None, scored=None):
                return client.submit(kind, path, period, scored["score_run_id"] if scored else None)

            identity, metrics, rows = check_loop(send, client.job, client.health, [worker, api], prequeued_id)
            client.download(identity, log_dir / "download.zip")
            with ZipFile(log_dir / "download.zip") as archive:
                assert archive.testzip() is None and "baseline.csv" in archive.namelist()
            champ = running_registry_status(env)
            assert champ == {"active": "1", "versions": ["1"]}, champ
        else:
            queue = root / "demo_jobs"

            def send(kind, path, period=None, scored=None):
                return {"job_id": submit_local_job(root, kind, path, period or PERIOD,
                                                   scored["summary"]["release"] if scored else None)}

            _, metrics, rows = check_loop(send, lambda identity: queue_json(queue / identity / "status.json"),
                                          lambda: queue_json(queue / "worker.json"), [worker])
    print(json.dumps({"mode": "mlops" if remote else "local", "test_AP": metrics["AP"],
                      "test_Recall": metrics["recall"], "scored_rows": rows, "label_coverage": 1.0}))


def running_registry_status(env):
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-c", (
        "import json,os; from pathlib import Path; from mlops_registry import Registry; "
        "registry=Registry(Path(os.environ['TELCO_ROOT'])); "
        "print(json.dumps(dict(active=registry.active_version(), "
        "versions=[str(v.version) for v in registry.client.search_model_versions(\"name = 'telco-init-smoke'\")])))"
    )], env=env, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="telco-init-smoke-") as temporary:
        root = Path(temporary)
        fixture = args.fixture or root / "fixture"
        if not args.fixture:
            create_fixture(fixture)
        constant_path = root / "constant.csv"
        with (fixture / "input" / TRAIN_FILE).open(encoding="utf-8", newline="") as source, \
                constant_path.open("w", encoding="utf-8", newline="") as target:
            data = csv.DictReader(source)
            first = next(data)
            writer = csv.DictWriter(target, data.fieldnames)
            writer.writeheader()
            writer.writerow(first)
            for row in data:
                writer.writerow({**first, "customerID": row["customerID"], "Churn": row["Churn"]})
        try:
            for remote in (False, True):
                exercise(root / ("mlops" if remote else "local"), fixture, constant_path, remote, root)
        except Exception:
            for log in root.glob("*.log"):
                print(log.name, log.read_text(encoding="utf-8", errors="replace")[-7000:])
            raise


if __name__ == "__main__":
    main()
