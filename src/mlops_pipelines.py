"""ZenML entry points for executing durable batch jobs with the local stack."""

import logging
from datetime import datetime, timezone
from pathlib import Path

from zenml import get_step_context, pipeline, step

from job_store import queue_json
from local_worker import process_demo_job, write_atomic_json
from mlops_registry import Registry

LOGGER = logging.getLogger(__name__)


@step(enable_cache=False)
def read_request(root: str, job_id: str) -> dict:
    request = queue_json(Path(root) / "demo_jobs" / job_id / "request.json")
    if not request:
        raise ValueError(f"Job {job_id} has no completed request file.")
    return {"kind": request["kind"], "sha256": request["sha256"], "as_of": request["as_of"]}


def _process(root: str, job_id: str, request: dict, kind: str) -> dict:
    if request["kind"] != kind:
        raise ValueError(f"Job type {request['kind']} is not valid for the {kind} pipeline.")
    state = Path(root)
    job = state / "demo_jobs" / job_id
    context = get_step_context()
    process_demo_job(state, job, registry=Registry(state), zenml_run_id=str(context.pipeline_run.id))
    status = queue_json(job / "status.json")
    if status.get("state") != "done":
        raise RuntimeError(status.get("message", "Job did not reach the done state."))
    return queue_json(job / "manifest.json")


@step(enable_cache=False)
def score_and_monitor(root: str, job_id: str, request: dict) -> dict:
    return _process(root, job_id, request, "score")


@step(enable_cache=False)
def evaluate_train_and_release(root: str, job_id: str, request: dict) -> dict:
    return _process(root, job_id, request, "evaluate")


@step(enable_cache=False)
def init_train_and_release(root: str, job_id: str, request: dict) -> dict:
    return _process(root, job_id, request, "init_train")


@pipeline(enable_cache=False)
def telco_score(root: str, job_id: str):
    score_and_monitor(root, job_id, read_request(root, job_id))


@pipeline(enable_cache=False)
def telco_evaluate(root: str, job_id: str):
    evaluate_train_and_release(root, job_id, read_request(root, job_id))


@pipeline(enable_cache=False)
def telco_init_train(root: str, job_id: str):
    init_train_and_release(root, job_id, read_request(root, job_id))


def execute_job(root: Path, job: Path) -> bool:
    destination = job / "status.json"
    if queue_json(destination).get("state") in {"done", "error"}:
        return False
    request = queue_json(job / "request.json")
    if not request:
        return False
    pipelines = {"score": telco_score, "evaluate": telco_evaluate, "init_train": telco_init_train}
    try:
        pipelines[request["kind"]](root=str(root), job_id=job.name)
    except Exception as error:
        LOGGER.exception("ZenML job %s", job.name)
        previous = queue_json(destination)
        if previous.get("state") not in {"done", "error"}:
            write_atomic_json(destination, {
                **previous, "state": "error", "message": f"ZenML không hoàn tất job. {error}",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })
    return True
