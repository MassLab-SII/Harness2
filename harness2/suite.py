import hashlib
import json
from pathlib import Path


def load_suite(path):
    path = Path(path)
    suite = json.loads(path.read_text())
    ids = [row["id"] for row in suite["tasks"]]
    if len(set(ids)) != len(ids) or len(ids) != suite["task_count"]:
        raise ValueError("invalid suite count or duplicate IDs")
    return suite


def load_task(suite_path, row):
    root = Path(suite_path).resolve().parent
    path = (root / row["path"]).resolve()
    if root not in path.parents:
        raise ValueError("task path must be inside suite")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("task definition hash mismatch")
    task = json.loads(raw)
    if task["id"] != row["id"]:
        raise ValueError("task id mismatch")
    return task
