"""Install the initial trusted release and reference CSV into the deployment volume."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from job_store import RELEASE_NAME, job_key
from local_worker import TRAIN_FILE, digest_file, initial_model_lease, load_model_release, read_csv_file, validate_and_prepare_batch
from mlops_registry import Registry


def seed(source: Path, target: Path, release: str):
    with initial_model_lease(target):
        return _seed(source, target, release)


def _seed(source: Path, target: Path, release: str):
    if not RELEASE_NAME.fullmatch(release) or source == target:
        raise ValueError("Cần release hợp lệ và thư mục nguồn riêng.")
    package = load_model_release(source, release)
    if not package["ok"]:
        raise ValueError(package["message"])
    source_model = source / "models" / release
    source_csv = source / "input" / TRAIN_FILE
    validate_and_prepare_batch(read_csv_file(source_csv))
    reference_sha = digest_file(source_csv)

    model = target / "models" / release
    reference = target / "input" / TRAIN_FILE
    if model.exists() and any(digest_file(model / name) != digest_file(source_model / name)
                              for name in ("model.joblib", "manifest.json")):
        raise ValueError(f"Release {release} đã có nội dung khác trong volume.")
    if reference.exists() and digest_file(reference) != reference_sha:
        raise ValueError("CSV mốc trong volume đã có nội dung khác.")

    model.parent.mkdir(parents=True, exist_ok=True)
    reference.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seed-", dir=target) as temporary:
        stage = Path(temporary)
        if not model.exists():
            shutil.copytree(source_model, stage / release)
            (stage / release).rename(model)
        if not reference.exists():
            shutil.copyfile(source_csv, stage / TRAIN_FILE)
            if digest_file(stage / TRAIN_FILE) != reference_sha:
                raise ValueError("CSV mốc đã thay đổi khi sao chép.")
            (stage / TRAIN_FILE).rename(reference)

    registry = Registry(target)
    version = registry.register(release, {"release": release, "reference_sha256": reference_sha}, "seed")
    registry.switch(version, None, job_key("seed", version))
    return registry.active()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    root = Path(os.environ["TELCO_ROOT"]).resolve()
    print(json.dumps(seed(args.source.resolve(), root, args.release), ensure_ascii=False))
