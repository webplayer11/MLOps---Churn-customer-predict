"""Tracking and Model Registry for the single-worker deployment."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from job_store import RELEASE_NAME, job_key
from local_worker import DEFAULT_ROOT, digest_file, get_env_versions, initial_model_lease, load_model_release
from model_switch import switch_once


def git_revision() -> str:
    revision = os.environ.get("TELCO_GIT_REVISION")
    if revision:
        return revision
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            encoding="utf-8", stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Registry:
    def __init__(self, root: Path):
        self.root = root
        self.name = os.environ.get("TELCO_MLFLOW_MODEL", "telco-churn")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name):
            raise ValueError("TELCO_MLFLOW_MODEL chỉ nhận chữ, số, dấu chấm, gạch ngang và gạch dưới.")
        store = root / "mlflow"
        store.mkdir(parents=True, exist_ok=True)
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        self.artifact_location = None if tracking_uri else (store / "artifacts").as_uri()
        self.client = MlflowClient(tracking_uri=tracking_uri or f"sqlite:///{(store / 'tracking.db').as_posix()}")
        self.transitions = root / "model_transitions" / f"mlflow-{self.name}"
        self.experiment_name = f"{self.name}-batch"

    def _experiment_id(self):
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if experiment:
            return experiment.experiment_id
        return self.client.create_experiment(self.experiment_name, artifact_location=self.artifact_location)

    def _run(self, operation, kind):
        experiment = self._experiment_id()
        existing = self.client.search_runs([experiment], f"tags.telco_event = '{operation}'", max_results=1)
        if existing:
            return existing[0].info.run_id
        return self.client.create_run(experiment, run_name=kind, tags={
            "telco_event": operation, "telco_kind": kind, "mlflow.source.git.commit": git_revision(),
        }).info.run_id

    def active_version(self) -> str | None:
        try:
            model = self.client.get_registered_model(self.name)
        except MlflowException as error:
            if error.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        version = model.aliases.get("champion")
        return str(version) if version is not None else None

    def model(self, version: str) -> dict:
        if not version.isdecimal():
            raise ValueError("MLflow cần số phiên bản cụ thể.")
        item = self.client.get_model_version(self.name, version)
        release = item.tags.get("telco_release", "")
        if not RELEASE_NAME.fullmatch(release) or not item.run_id or not item.tags.get("bundle_sha256"):
            raise ValueError(f"Phiên bản Registry {version} thiếu thông tin gói Telco.")
        folder = self.root / "models" / release
        model_path = folder / "model.joblib"
        if not folder.is_dir():
            folder.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".artifacts-", dir=folder.parent) as stage:
                package = Path(self.client.download_artifacts(item.run_id, "model/telco_bundle", stage))
                if digest_file(package / "model.joblib") != item.tags["bundle_sha256"]:
                    raise ValueError(f"SHA-256 của model Registry {version} không khớp.")
                try:
                    package.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
        if digest_file(model_path) != item.tags["bundle_sha256"]:
            raise ValueError(f"Model local {release} không khớp artifact Registry {version}.")
        return {"release": release, "version": str(item.version), "run_id": item.run_id}

    def active(self) -> dict | None:
        version = self.active_version()
        return self.model(version) if version else None

    def register(self, release: str, metadata: dict, kind: str) -> str:
        state = load_model_release(self.root, release)
        if not state["ok"]:
            raise ValueError(state["message"])
        local = self.root / "models" / release
        sha256 = digest_file(local / "model.joblib")
        try:
            self.client.create_registered_model(self.name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        for item in self.client.search_model_versions(f"name = '{self.name}'"):
            if item.tags.get("telco_release") == release:
                if item.tags.get("bundle_sha256") != sha256:
                    raise ValueError(f"Release Registry {release} đã có nội dung khác.")
                return str(item.version)

        run_id = self._run(job_key("register", release, sha256), kind)
        pipeline = state["bundle"]["model"]
        requirements = {**get_env_versions(), "mlflow": mlflow.__version__}
        with TemporaryDirectory(prefix="telco-registry-") as stage:
            path = Path(stage) / "model"
            mlflow.sklearn.save_model(
                pipeline, str(path), serialization_format="cloudpickle",
                pip_requirements=[f"{name}=={version}" for name, version in requirements.items()],
            )
            shutil.copytree(local, path / "telco_bundle")
            self.client.log_artifacts(run_id, str(path), artifact_path="model")
        self.client.log_dict(run_id, metadata, "training_manifest.json")
        self.client.log_param(run_id, "threshold", float(state["bundle"]["threshold"]))
        parameters = pipeline.named_steps["model"].get_params()
        for key in ("n_estimators", "num_leaves", "learning_rate", "random_state", "device_type"):
            self.client.log_param(run_id, key, parameters.get(key))
        for compared in ("current", "candidate"):
            for metric in ("AP", "recall"):
                value = (metadata.get(compared) or {}).get(metric)
                if value is not None:
                    self.client.log_metric(run_id, f"{compared}_{metric}", float(value))
        self.client.set_terminated(run_id)
        artifact_uri = self.client.get_run(run_id).info.artifact_uri
        item = self.client.create_model_version(
            self.name, f"{artifact_uri.rstrip('/')}/model", run_id=run_id,
            tags={"telco_release": release, "bundle_sha256": sha256},
        )
        return str(item.version)

    def switch(self, version, expected, operation):
        self.model(version)
        return switch_once(
            self.transitions, operation, expected, version,
            self.active_version, lambda value: self.client.set_registered_model_alias(self.name, "champion", value),
        )

    def promote(self, release, expected, operation, comparison):
        version = self.register(release, comparison, "retrain")
        result = self.switch(version, expected, operation)
        active = self.active()
        return result, active["release"] if active else None

    def record_job(self, manifest, summary, kind, report: Path | None = None):
        run_id = self._run(job_key("job", manifest["job_id"]), kind)
        metric_names = ("scored_count", "high_risk_count", "psi_alert_count", "coverage", "AP", "recall")
        metrics = summary.get("metrics", summary)
        for name in metric_names:
            if metrics.get(name) is not None:
                self.client.log_metric(run_id, name, float(metrics[name]))
        for name in ("model_version", "as_of", "score_run_id"):
            if manifest.get(name) is not None:
                self.client.log_param(run_id, name, manifest[name])
        if "threshold" in summary:
            self.client.log_param(run_id, "threshold", summary["threshold"])
        self.client.log_dict(run_id, {**manifest, "mlflow_run_id": run_id}, "job_manifest.json")
        if report:
            self.client.log_artifact(run_id, str(report))
        self.client.set_terminated(run_id)
        return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("TELCO_ROOT") or DEFAULT_ROOT))
    subcommands = parser.add_subparsers(dest="command", required=True)
    seed = subcommands.add_parser("seed")
    seed.add_argument("release")
    subcommands.add_parser("status")
    rollback = subcommands.add_parser("rollback")
    rollback.add_argument("version")
    rollback.add_argument("--expect", required=True)
    args = parser.parse_args()
    registry = Registry(args.root.resolve())
    if args.command == "seed":
        with initial_model_lease(registry.root):
            version = registry.register(args.release, {"release": args.release}, "seed")
            registry.switch(version, None, job_key("seed", version))
    elif args.command == "rollback":
        if registry.switch(args.version, args.expect, uuid4().hex) != "applied":
            parser.error("Champion hiện tại đã thay đổi. Kiểm tra status trước khi rollback.")
    print(json.dumps(registry.active(), ensure_ascii=False))


if __name__ == "__main__":
    main()
