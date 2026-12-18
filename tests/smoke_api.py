"""Exercise the API and worker entry points against an isolated copy of a real model."""

import argparse
import csv
import hashlib
import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import httpx

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_worker import DEFAULT_ROOT, get_active_release, read_csv_bytes, score_and_monitor_batch

PERIOD = "2026-12-10"
UPLOAD_LIMIT = 512 * 1024


def sample_batches(archive_path):
    def encode(fields, rows):
        handle = io.StringIO(newline="")
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
        return handle.getvalue().encode("utf-8")

    with ZipFile(archive_path) as archive:
        with archive.open(f"app_test_batches/predict_{PERIOD}.csv") as member:
            reader = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""))
            rows = list(islice(reader, 1200))
            scoring = encode(reader.fieldnames, rows)
        selected = {row["customerID"] for row in rows if row["InternetService"] != "No"}
        with archive.open(f"app_test_batches/labels_{PERIOD}.csv") as member:
            reader = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""))
            labels = encode(reader.fieldnames, (row for row in reader if row["customerID"] in selected))
    return scoring, labels


@contextmanager
def running_process(args, env, log_path):
    with log_path.open("wb") as log:
        process = subprocess.Popen([sys.executable, "-B", *args], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def wait_for(check, processes=(), timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"Tiến trình {process.args} đã dừng với mã {process.returncode}.")
        try:
            result = check()
            if result:
                return result
        except httpx.TransportError:
            pass
        time.sleep(0.15)
    raise TimeoutError("Hết thời gian chờ API hoặc worker.")


def verify_zip(client, job_id, expected_names, data, summary):
    response = client.get(f"/v1/jobs/{job_id}/result")
    response.raise_for_status()
    assert response.headers["content-type"] == "application/zip"
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) >= expected_names | {"manifest.json"}
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["job_id"] == job_id
        assert manifest["as_of"] == PERIOD
        assert manifest["kind"] == summary["kind"]
        assert manifest["score_run_id"] == summary["score_run_id"]
        assert manifest["model_version"] == summary["model_version"]
        assert manifest["input"] == {
            "path": f"demo_jobs/{job_id}/input.csv", "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
        }
        return archive.read("predictions.csv")


def run_smoke(root, batches):
    score_csv, labels_csv = sample_batches(batches)
    release = get_active_release(root)
    token = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="telco-api-smoke-") as temp:
        temp = Path(temp)
        target = temp / "state"
        shutil.copytree(root / "models" / release, target / "models" / release)
        env = {**os.environ, "TELCO_ROOT": str(target), "TELCO_API_TOKEN": token,
               "TELCO_MAX_UPLOAD_BYTES": str(UPLOAD_LIMIT), "PYTHONIOENCODING": "utf-8",
               "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH")]))}
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        api_cmd = ["-m", "uvicorn", "api:create_app", "--factory", "--host", "127.0.0.1", "--port", str(port)]
        worker_cmd = [str(SRC_DIR / "local_worker.py")]

        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, trust_env=False) as client:
            def submit(kind, data, period=PERIOD, run_id=None):
                fields = {"kind": kind, "as_of": period}
                if run_id is not None:
                    fields["score_run_id"] = run_id
                return client.post("/v1/jobs", data=fields, files={"file": ("batch.csv", data, "text/csv")})

            def final_state(job_id):
                result = client.get(f"/v1/jobs/{job_id}").raise_for_status().json()
                return result if result["state"] in {"done", "error"} else None

            try:
                with running_process(api_cmd, env, temp / "api.log") as api:
                    wait_for(lambda: client.get("/healthz").status_code == 503, [api])
                    assert httpx.get(f"{url}/v1/runs", trust_env=False).status_code == 401
                    assert submit("score", b"").status_code == 422
                    assert submit("score", b"x" * (UPLOAD_LIMIT + 1)).status_code == 413
                    assert submit("evaluate", labels_csv, run_id="0" * 32).status_code == 409
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        replies = list(executor.map(lambda _: submit("score", score_csv), range(4)))
                    accepted = [reply.raise_for_status().json() for reply in replies]
                    job_id = accepted[0]["job_id"]
                    assert {item["job_id"] for item in accepted} == {job_id}
                    assert sum(not item["duplicate"] for item in accepted) == 1
                    assert client.get(f"/v1/jobs/{job_id}").json()["state"] == "queued"
                    assert client.get(f"/v1/jobs/{job_id}/result").status_code == 409

                # A previously claimed job remains recoverable when the worker restarts.
                pending = target / "demo_jobs" / job_id / "status.json"
                pending.write_text(json.dumps({"state": "running", "release": release}), encoding="utf-8")
                with running_process(api_cmd, env, temp / "api-restart.log") as api:
                    with running_process(worker_cmd, env, temp / "worker.log") as worker:
                        processes = [api, worker]
                        wait_for(lambda: client.get("/healthz").status_code == 200, processes)
                        score = wait_for(lambda: final_state(job_id), processes)
                        assert score["state"] == "done", score
                        report = score["summary"]
                        predictions = verify_zip(client, job_id, {"predictions.csv", "drift.csv", "scenarios.csv", "report.md"}, score_csv, report)
                        run_id = score["score_run_id"]
                        assert client.get("/v1/runs").json()["runs"] == [{
                            "score_run_id": run_id, "as_of": PERIOD, "release": release, "model_version": release,
                        }]
                        assert submit("evaluate", labels_csv, "2026-12-11", run_id).status_code == 422

                        received = submit("evaluate", labels_csv, run_id=run_id).raise_for_status().json()
                        eval_id = received["job_id"]
                        evaluated = wait_for(lambda: final_state(eval_id), processes)
                        assert evaluated["state"] == "done", evaluated
                        evaluation = evaluated["summary"]
                        assert evaluation["metrics"]["coverage"] == 1.0
                        assert "Giữ model" in evaluation["decision"]
                        assert get_active_release(target) == release
                        assert verify_zip(client, eval_id, {"metrics.json", "segments.csv", "decision.json"}, labels_csv, evaluation) == predictions
                        assert submit("evaluate", labels_csv, run_id=run_id).json() == {
                            "job_id": eval_id, "duplicate": True, "state": "done",
                        }

                        conflict = submit("score", score_csv + b"\n").raise_for_status().json()
                        rejected = wait_for(lambda: final_state(conflict["job_id"]), processes)
                        assert rejected["state"] == "error" and "tệp CSV khác" in rejected["message"], rejected

                local_copy = temp / "local"
                shutil.copytree(root / "models" / release, local_copy / "models" / release)
                local = score_and_monitor_batch(local_copy, release, read_csv_bytes(score_csv), score_csv, PERIOD)
                assert local["scored_count"] == report["scored_count"]
                assert (local["run_dir"] / "predictions.csv").read_bytes() == predictions
                print(json.dumps({
                    "model": release, "scored": report["scored_count"], "coverage": evaluation["metrics"]["coverage"],
                    "AP": evaluation["metrics"]["AP"], "recall": evaluation["metrics"]["recall"],
                    "decision": evaluation["decision"], "predictions_match_local": True,
                }, ensure_ascii=False))
            except Exception:
                for path in temp.glob("*.log"):
                    print(f"\n{path.name}\n{path.read_text(encoding='utf-8', errors='replace')[-7000:]}", file=sys.stderr)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlops-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--batches", type=Path,
                        default=Path(__file__).resolve().parent.parent / "samples" / "app_test_batches.zip")
    args = parser.parse_args()
    run_smoke(args.mlops_root.resolve(), args.batches.resolve())
