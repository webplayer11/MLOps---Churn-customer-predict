"""Apply a champion transition once, including recovery after interruption."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from job_store import queue_json


def switch_once(directory: Path, operation: str, expected: str | None, target: str, get_active, set_active) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{operation}.json"

    def write_record(destination, record):
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(destination)

    # The lease coordinates all writers, including the rollback command. JSON records
    # survive an interrupted transaction between a Registry write and its acknowledgement.
    with closing(sqlite3.connect(directory / "writer.lock", timeout=60)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        current = get_active()
        for other in directory.glob("*.json"):
            record = queue_json(other)
            if other != path and record.get("state") == "pending":
                record["state"] = "applied" if current == record["target"] else "stale"
                write_record(other, record)

        record = queue_json(path)
        if record and (record["expected"], record["target"]) != (expected, target):
            raise ValueError("A model switch operation was reused with different versions.")
        if record.get("state") in {"applied", "stale"}:
            return record["state"]
        if not record and current != expected:
            write_record(path, {"expected": expected, "target": target, "state": "stale"})
            return "stale"
        record = {"expected": expected, "target": target, "state": "pending"}
        write_record(path, record)
        if current == expected and current != target:
            set_active(target)
            current = get_active()
            if current != target:
                raise RuntimeError("Could not verify the active model after the switch.")
        record["state"] = "applied" if current == target else "stale"
        write_record(path, record)
        return record["state"]
