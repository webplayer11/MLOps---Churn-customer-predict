"""Filesystem contract shared by the API and the batch worker."""

import hashlib
import json
import re
import shutil
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

JOB_ID = re.compile(r"[0-9a-f]{32}")
RELEASE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
DEFAULT_MAX_UPLOAD_BYTES = 64 * 1024 * 1024
INITIAL_MODEL_REQUIRED = "Chưa có mô hình gốc · Hãy nạp CSV lịch sử có nhãn (Churn) để tự động huấn luyện."


class UploadTooLarge(ValueError):
    pass


def queue_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def is_iso_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def job_key(*parts: str | None) -> str:
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:32]


def score_run_info(run_dir: Path) -> dict | None:
    release, as_of = run_dir.parent.name, run_dir.name
    if not RELEASE_NAME.fullmatch(release) or not is_iso_date(as_of):
        return None
    meta = queue_json(run_dir / "run.json")
    digest = meta.get("source")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        return None
    if meta.get("release") != release or meta.get("as_of") != as_of or not (run_dir / "predictions.csv").is_file():
        return None
    model_version = meta.get("model_version")
    run_id = job_key(release, as_of, digest, model_version) if model_version else job_key(release, as_of, digest)
    return {"score_run_id": run_id, "as_of": as_of, "release": release, "model_version": model_version or release}


def list_api_runs(root: Path) -> list[dict]:
    runs = [run for path in (root / "runs").glob("*/*/run.json") if (run := score_run_info(path.parent))]
    return sorted(runs, key=lambda run: (run["as_of"], run["release"]), reverse=True)


def api_request(queue: Path, job_id: str) -> dict:
    if not JOB_ID.fullmatch(job_id):
        return {}
    request = queue_json(queue / job_id / "request.json")
    return request if request.get("origin") == "api" else {}


def store_upload(
    queue: Path,
    uploaded: BinaryIO,
    *,
    kind: str,
    as_of: str,
    max_bytes: int,
    run: dict | None,
    origin: str = "api",
) -> tuple[str, bool]:
    """Publish an upload with one directory rename, even for concurrent submissions."""
    stage = Path(tempfile.mkdtemp(prefix=".upload-", dir=queue))
    try:
        size = 0
        digest = hashlib.sha256()
        with (stage / "input.csv").open("wb") as output:
            for block in iter(lambda: uploaded.read(1024 * 1024), b""):
                size += len(block)
                if size > max_bytes:
                    raise UploadTooLarge("CSV vượt quá dung lượng cho phép.")
                digest.update(block)
                output.write(block)
        if not size:
            raise ValueError("Tệp CSV trống.")

        sha256 = digest.hexdigest()
        run_id = run["score_run_id"] if run else None
        job_id = job_key(kind, origin, sha256) if kind == "init_train" else job_key(kind, as_of, sha256, run_id)
        request = {
            "version": 1,
            "origin": origin,
            "kind": kind,
            "as_of": as_of,
            "release": run["release"] if run else None,
            "model_version": run["model_version"] if run else None,
            "score_run_id": run_id,
            "sha256": sha256,
            "size": size,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (stage / "request.json").write_text(json.dumps(request), encoding="utf-8")
        try:
            stage.rename(queue / job_id)
        except OSError:
            existing = queue_json(queue / job_id / "request.json")
            identity = ("origin", "kind", "sha256", "size", "score_run_id")
            if kind != "init_train":
                identity += ("as_of",)
            if not existing or any(existing.get(key) != request[key] for key in identity):
                raise
            return job_id, True
        return job_id, False
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def submit_local_job(root: Path, kind: str, source: Path, as_of: str, release: str | None = None) -> str:
    queue = root / "demo_jobs"
    if kind == "init_train":
        queue.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as uploaded:
            job_id, _ = store_upload(queue, uploaded, kind=kind, as_of=as_of,
                                     max_bytes=DEFAULT_MAX_UPLOAD_BYTES, run=None, origin="desktop")
        return job_id

    job_id = uuid4().hex
    job = queue / job_id
    job.mkdir(parents=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as uploaded, (job / "input.csv").open("wb") as output:
        for chunk in iter(lambda: uploaded.read(1024 * 1024), b""):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if not size:
        raise ValueError("Tệp CSV trống.")

    request = {"version": 1, "kind": kind, "as_of": as_of, "release": release,
               "size": size, "sha256": digest.hexdigest()}
    marker = job / "request.tmp"
    marker.write_text(json.dumps(request), encoding="utf-8")
    marker.replace(job / "request.json")
    return job_id
