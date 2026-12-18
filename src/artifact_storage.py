"""Content-addressed storage for batch inputs and results."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


def fingerprint(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        return hashlib.file_digest(stream, "sha256").hexdigest(), size


class ArtifactStore:
    def __init__(self, root: Path):
        self.directory = root / "objects"
        self.bucket = os.environ.get("R2_BUCKET", "")
        self.prefix = os.environ.get("R2_PREFIX", "telco-churn").strip("/")
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", self.prefix):
            raise ValueError("R2_PREFIX chứa ký tự không hợp lệ.")
        self.client = None
        if self.bucket:
            import boto3
            from botocore.config import Config

            endpoint = urlsplit(os.environ.get("R2_ENDPOINT", ""))
            if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.password
                    or endpoint.path not in {"", "/"} or endpoint.query or endpoint.fragment):
                raise ValueError("R2_ENDPOINT cần URL HTTPS của R2.")
            self.client = boto3.client("s3", endpoint_url=endpoint.geturl(), region_name="auto", config=Config(
                s3={"addressing_style": "path"}, request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ))

    def put(self, kind: str, path: Path) -> dict:
        digest, size = fingerprint(path)
        key = f"{self.prefix}/{kind}/{digest}/{path.name}"
        if self.client is None:
            dest = self.directory / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
                with TemporaryDirectory(prefix=".object-", dir=dest.parent) as stage:
                    temp = Path(stage) / "content"
                    shutil.copyfile(path, temp)
                    if fingerprint(temp) != (digest, size):
                        raise ValueError(f"Tệp nguồn đã thay đổi khi lưu {key}.")
                    temp.replace(dest)
            if fingerprint(dest) != (digest, size):
                raise ValueError(f"Object {key} khác manifest.")
            uri = f"local://objects/{key}"
        else:
            from botocore.exceptions import ClientError

            with path.open("rb") as stream:
                try:
                    self.client.put_object(Bucket=self.bucket, Key=key, Body=stream, ContentLength=size,
                                           Metadata={"sha256": digest}, IfNoneMatch="*")
                except ClientError as error:
                    if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                        raise
            saved = self.client.head_object(Bucket=self.bucket, Key=key)
            if saved["ContentLength"] != size or saved.get("Metadata", {}).get("sha256") != digest:
                raise ValueError(f"Object {key} trên R2 khác manifest.")
            uri = f"s3://{self.bucket}/{key}"
        return {"key": key, "uri": uri, "sha256": digest, "size": size}

    def verify(self, entry: dict) -> None:
        key = entry["key"]
        if self.client is None:
            actual = fingerprint(self.directory / key)
        else:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"]
            digest, size = hashlib.sha256(), 0
            try:
                for block in body.iter_chunks(chunk_size=1024 * 1024):
                    size += len(block)
                    digest.update(block)
            finally:
                body.close()
            actual = digest.hexdigest(), size
        if actual != (entry["sha256"], entry["size"]):
            raise ValueError(f"Object {key} không khớp SHA-256 hoặc kích thước.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="telco-storage-probe-") as temporary:
        path = Path(temporary) / "probe.txt"
        path.write_bytes(b"Telco Churn object storage probe\n")
        store = ArtifactStore(Path(os.environ["TELCO_ROOT"]))
        entry = store.put("checks", path)
        if store.put("checks", path) != entry:
            raise RuntimeError("Gửi lặp tạo bản lưu khác.")
        store.verify(entry)
        print(json.dumps(entry, ensure_ascii=False))
