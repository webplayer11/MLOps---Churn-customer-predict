"""HTTP entry point for Telco Churn batch jobs."""

import hmac
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from job_store import DEFAULT_MAX_UPLOAD_BYTES, INITIAL_MODEL_REQUIRED, JOB_ID, UploadTooLarge
from job_store import api_request, is_iso_date, list_api_runs, queue_json, store_upload

DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent / "Mlops"
bearer = HTTPBearer(auto_error=False)


def create_app() -> FastAPI:
    root = Path(os.environ.get("TELCO_ROOT") or DEFAULT_ROOT).resolve()
    queue = root / "demo_jobs"
    max_upload_bytes = int(os.environ.get("TELCO_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES))
    token = os.environ.get("TELCO_API_TOKEN", "").encode("utf-8")
    if max_upload_bytes <= 0:
        raise ValueError("TELCO_MAX_UPLOAD_BYTES phải lớn hơn 0.")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        queue.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(title="Telco Churn Batch API", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def limit_known_upload_size(request, call_next):
        if request.method == "POST" and request.url.path == "/v1/jobs":
            size = request.headers.get("content-length", "")
            if size.isascii() and size.isdecimal() and int(size) > max_upload_bytes + 64 * 1024:
                return JSONResponse({"detail": "Yêu cầu vượt quá dung lượng cho phép."}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def authorize(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> None:
        if token and (credentials is None or not hmac.compare_digest(token, credentials.credentials.encode("utf-8"))):
            raise HTTPException(401, "Cần Bearer token hợp lệ.", headers={"WWW-Authenticate": "Bearer"})

    router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])

    def job_snapshot(job_id: str) -> dict:
        submitted = api_request(queue, job_id)
        if not submitted:
            raise HTTPException(404, "Không tìm thấy job.")
        current = queue_json(queue / job_id / "status.json")
        summary = current.get("summary")
        return {
            "job_id": job_id,
            "kind": submitted["kind"],
            "as_of": submitted["as_of"],
            "score_run_id": (summary or {}).get("score_run_id") or submitted.get("score_run_id"),
            "release": current.get("release") or submitted.get("release"),
            "model_version": current.get("model_version") or submitted.get("model_version"),
            "state": current.get("state", "queued"),
            "message": current.get("message", "Đã lưu CSV và đang chờ worker."),
            "created_utc": submitted["created_utc"],
            "updated_utc": current.get("updated_utc", submitted["created_utc"]),
            "summary": summary,
            "zip_size": current.get("zip_size"),
        }

    def worker_health():
        worker = queue_json(queue / "worker.json")
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(worker.get("updated_utc", ""))
            online = bool(worker.get("online")) and age.total_seconds() < 180
        except (TypeError, ValueError):
            online = False
        ready = online and bool(worker.get("model_ok"))
        return {"ready": ready, "worker_online": online, "release": worker.get("release"),
                "model_version": worker.get("model_version"),
                "needs_initial_model": online and not ready and bool(worker.get("needs_initial_model"))}

    @app.get("/healthz")
    def health():
        health_status = worker_health()
        return JSONResponse(health_status, status_code=200 if health_status["ready"] else 503)

    @router.post("/jobs", status_code=202)
    def submit_job(
        file: Annotated[UploadFile, File()],
        kind: Annotated[Literal["score", "evaluate", "init_train"], Form()],
        as_of: Annotated[str | None, Form()] = None,
        score_run_id: Annotated[str | None, Form()] = None,
    ):
        if as_of is None and kind == "init_train":
            as_of = datetime.now(timezone.utc).date().isoformat()
        if as_of is None or not is_iso_date(as_of):
            raise HTTPException(422, "as_of phải là ngày hợp lệ theo dạng YYYY-MM-DD.")
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(422, "Hãy gửi tệp có phần mở rộng .csv.")
        if file.size is not None and file.size > max_upload_bytes:
            raise HTTPException(413, "CSV vượt quá dung lượng cho phép.")

        run = None
        if kind == "evaluate":
            if not score_run_id or not JOB_ID.fullmatch(score_run_id):
                raise HTTPException(422, "Job evaluate cần score_run_id hợp lệ từ GET /v1/runs.")
            run = next((item for item in list_api_runs(root) if item["score_run_id"] == score_run_id), None)
            if run is None:
                raise HTTPException(409, {
                    "code": "score_run_unavailable",
                    "message": "Lô gốc chưa sẵn sàng. Giữ CSV nhãn và gửi lại khi lô xuất hiện trong GET /v1/runs.",
                })
            if run["as_of"] != as_of:
                raise HTTPException(422, "as_of phải trùng ngày chốt của lô đã chọn.")
        elif score_run_id is not None:
            raise HTTPException(422, "score_run_id chỉ dành cho job evaluate.")
        if kind == "score" and worker_health()["needs_initial_model"]:
            raise HTTPException(409, {"code": "initial_model_required", "message": INITIAL_MODEL_REQUIRED})

        try:
            job_id, duplicate = store_upload(
                queue, file.file, kind=kind, as_of=as_of, max_bytes=max_upload_bytes, run=run,
            )
        except UploadTooLarge as error:
            raise HTTPException(413, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"job_id": job_id, "duplicate": duplicate, "state": job_snapshot(job_id)["state"]}

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return job_snapshot(job_id)

    @router.get("/jobs/{job_id}/result", response_class=FileResponse)
    def download_result(job_id: str):
        snapshot = job_snapshot(job_id)
        archive = queue / job_id / "result.zip"
        if snapshot["state"] != "done" or not archive.is_file() or archive.stat().st_size != snapshot["zip_size"]:
            raise HTTPException(409, "ZIP của job chưa sẵn sàng.")
        return FileResponse(archive, media_type="application/zip", filename=f"telco-{job_id}.zip")

    @router.get("/runs")
    def runs():
        return {"runs": list_api_runs(root)}

    app.include_router(router)
    return app
