"""HTTP client for the Windows app and deployment smoke checks."""

import json
import os
import re
import shutil
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class VpsClient:
    def __init__(self, url: str, *, token="", access_id="", access_secret="", timeout=60):
        parsed = urlsplit(url.strip())
        loopback_http = parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if ((parsed.scheme != "https" and not loopback_http) or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
            raise ValueError("TELCO_API_URL cần địa chỉ HTTPS của API. HTTP chỉ dùng để thử qua loopback.")
        if bool(access_id) != bool(access_secret):
            raise ValueError("Cần cả Access Client ID và Access Client Secret.")
        self.url = parsed.geturl().rstrip("/")
        self.timeout = timeout
        self.headers = {}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        if access_id:
            self.headers.update({"CF-Access-Client-Id": access_id, "CF-Access-Client-Secret": access_secret})
        self.opener = build_opener(NoRedirect())

    @classmethod
    def from_env(cls):
        url = os.environ.get("TELCO_API_URL", "").strip()
        if url:
            return cls(url, token=os.environ.get("TELCO_API_TOKEN", ""),
                       access_id=os.environ.get("CF_ACCESS_CLIENT_ID", ""),
                       access_secret=os.environ.get("CF_ACCESS_CLIENT_SECRET", ""))
        return None

    def _request(self, path, *, data=None, headers=None, allowed=()):
        request = Request(self.url + path, data=data, headers={**self.headers, **(headers or {})})
        try:
            return self.opener.open(request, timeout=self.timeout)
        except HTTPError as error:
            if error.code in allowed:
                return error
            with error:
                try:
                    detail = json.loads(error.read(64 * 1024)).get("detail")
                except (ValueError, AttributeError):
                    detail = None
            if isinstance(detail, dict):
                detail = detail.get("message")
            message = detail if isinstance(detail, str) else "Kiểm tra URL, xác thực và trạng thái máy chủ."
            raise OSError(f"API trả HTTP {error.code}. {message}") from None

    def _json(self, path, **kwargs):
        with self._request(path, **kwargs) as response:
            try:
                value = json.load(response)
            except (ValueError, IncompleteRead) as error:
                raise OSError("Máy chủ trả dữ liệu ngoài định dạng API Telco.") from error
        if not isinstance(value, dict):
            raise OSError("Máy chủ trả dữ liệu ngoài định dạng API Telco.")
        return value

    def submit(self, kind: str, source: Path, as_of: str | None = None, score_run_id: str | None = None) -> dict:
        boundary = "telco-" + uuid4().hex
        form = {"kind": kind}
        if as_of is not None:
            form["as_of"] = as_of
        if score_run_id:
            form["score_run_id"] = score_run_id
        fields = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
                  for key, value in form.items()]
        prefix = ("".join(fields) + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="batch.csv"\r\n'
                  "Content-Type: text/csv\r\n\r\n").encode("utf-8")
        suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
        with source.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size

            def body():
                yield prefix
                remaining = size
                while remaining:
                    block = stream.read(min(1024 * 1024, remaining))
                    if not block:
                        raise OSError("Tệp CSV đã thay đổi trong lúc gửi.")
                    yield block
                    remaining -= len(block)
                yield suffix

            return self._json("/v1/jobs", data=body(), headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(prefix) + size + len(suffix)),
            })

    def health(self):
        return self._json("/healthz", allowed=(503,))

    def runs(self):
        return self._json("/v1/runs")["runs"]

    @staticmethod
    def job_path(job_id: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Mã job từ API không hợp lệ.")
        return f"/v1/jobs/{job_id}"

    def job(self, job_id):
        return self._json(self.job_path(job_id))

    def snapshot(self, job_id):
        health = self.health()
        health["runs"] = [
            {**run, "label": f"{run['as_of']} · {run['release']} · {run['score_run_id'][:8]}"}
            for run in self.runs()
        ]
        status = self.job(job_id) if job_id else {}
        return health, status, job_id if status.get("state") == "done" and status.get("zip_size") else None

    def download(self, job_id, destination):
        destination = Path(destination)
        path = self.job_path(job_id) + "/result"
        temp = None
        try:
            with self._request(path) as response:
                if response.headers.get_content_type() != "application/zip":
                    raise OSError("Phản hồi tải xuống không phải tệp ZIP.")
                with NamedTemporaryFile(dir=destination.parent, suffix=".zip.part", delete=False) as stream:
                    temp = Path(stream.name)
                    shutil.copyfileobj(response, stream)
                size = response.headers.get("Content-Length", "")
            if (size.isdecimal() and temp.stat().st_size != int(size)) or not zipfile.is_zipfile(temp):
                raise OSError("Tệp ZIP tải về chưa hoàn chỉnh.")
            temp.replace(destination)
        except IncompleteRead as error:
            raise OSError("Kết nối đã ngắt trước khi tải hết ZIP.") from error
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
