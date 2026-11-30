"""Score-blind deterministic 4-per-domain selection; freezes unchanged local task JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness2.runner import write_json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def urls(value):
    if isinstance(value, dict):
        return [u for v in value.values() for u in urls(v)]
    if isinstance(value, list):
        return [u for v in value for u in urls(v)]
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        return [value]
    return []


def select(inventory_path, task_root, output, overrides=None):
    inventory_path, task_root, output = Path(inventory_path), Path(task_root), Path(output)
    data = inventory_path.read_bytes(); inventory = json.loads(data)
    rows = inventory["osworld1"]["tasks"]
    domains = sorted({r["application_domain"] for r in rows})
    candidates = {}
    excluded = []
    for row in rows:
        path = task_root / row["relative_path"]
        raw = path.read_bytes()
        if sha(raw) != row["task_sha256"]:
            raise ValueError("source task hash mismatch: " + row["relative_path"])
        task = json.loads(raw)
        if task.get("id") != row["task_id"]:
            raise ValueError("task id mismatch")
        eligible = row["selection_bucket"] in ("static_candidate_pool", "development_exposed")
        if not eligible or row.get("possibility_of_env_change") not in (None, "low") or task.get("evaluator", {}).get("func") == "infeasible":
            excluded.append(row["task_id"]);continue
        deps = sorted(set(urls(task.get("config", [])) + urls(task.get("evaluator", {}))))
        external = [u for u in deps if not u.startswith("https://huggingface.co/")]
        risk = "live_external" if external else "unpinned_asset" if deps else "local"
        record = dict(row, dependency_urls=deps, dependency_risk=risk)
        candidates.setdefault(row["application_domain"], []).append((record, raw))
    chosen = []
    overrides = overrides or {}
    for domain in domains:
        pool = candidates.get(domain, [])
        if len(pool) < 4:
            raise ValueError("fewer than four eligible tasks in " + domain)
        remaining, seen = list(pool), set()
        if domain in overrides:
            ids = overrides[domain]
            if len(ids) != 4 or len(set(ids)) != 4:
                raise ValueError("manual domain selection must contain four unique tasks")
            by_id = {item[0]["task_id"]: item for item in pool}
            if any(i not in by_id for i in ids):
                raise ValueError("manual selection is not eligible: " + domain)
            chosen.extend(by_id[i] for i in ids)
            continue
        for slot in range(4):
            def rank(item):
                row, raw = item
                signature = (json.dumps(row.get("evaluator_functions"), sort_keys=True),
                             tuple(row.get("config_types", [])))
                # Never read historical scores. Prefer non-development and local dependencies, then diversity.
                return (bool(row.get("development_exposure")), {"local": 0, "unpinned_asset": 1, "live_external": 2}[row["dependency_risk"]],
                        signature in seen, sha(("factorial-v1:" + row["task_id"]).encode()))
            item = min(remaining, key=rank);remaining.remove(item)
            row, raw = item
            seen.add((json.dumps(row.get("evaluator_functions"), sort_keys=True), tuple(row.get("config_types", []))))
            chosen.append(item)
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for row, raw in chosen:
        relative = "definitions/%s/%s.json" % (row["application_domain"], row["task_id"])
        dest = output / relative;dest.parent.mkdir(parents=True, exist_ok=True);dest.write_bytes(raw)
        entries.append({"id": row["task_id"], "domain": row["application_domain"], "path": relative,
            "sha256": row["task_sha256"], "instruction": row["instruction"],
            "development_exposure": row.get("development_exposure", []),
            "dependency_risk": row["dependency_risk"], "dependency_urls": row["dependency_urls"],
            "runtime_verified": False, "asset_bytes_frozen": not bool(row["dependency_urls"])})
    manifest = {"suite_id": "osworld40-factorial-v1", "task_count": len(entries), "domains": domains,
        "per_domain": 4, "source_task_count": len(rows), "inventory_sha256": sha(data),
        "source_byte_identity": inventory["osworld1"]["source_identity"],
        "selection_policy": "score-blind; exclude upstream-infeasible/Google Drive/medium-high environment change; manually reviewed content/path/layer/cross-application selections for four domains; other domains prefer non-development exposure, then fewer declared setup/grader dependencies, then evaluator/config diversity; stable SHA tie-break",
        "manual_domain_overrides": overrides,
        "task_definitions_frozen": True, "official_release_commit_bound": False,
        "runtime_verified": False, "heldout_claim": False,
        "note": "Calc has only two non-development candidates; the remaining two retain explicit development-exposed labels. Dependency risk covers setup/grader URLs only, not all instruction-implied network use. External assets need setup verification before a formal run.",
        "tasks": entries}
    write_json(output / "suite.json", manifest)
    write_json(output / "selection_audit.json", {"source_count": len(rows), "selected": len(entries),
        "excluded_count": len(excluded), "historical_scores_read": False,
        "development_exposed_selected": [t["id"] for t in entries if t["development_exposure"]],
        "risk_counts": {risk: sum(t["dependency_risk"] == risk for t in entries) for risk in ("local", "unpinned_asset", "live_external")}})
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--task-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overrides", help="JSON file with reviewed per-domain four-task lists")
    args = parser.parse_args()
    result = select(args.inventory, args.task_root, args.output,
                    json.loads(Path(args.overrides).read_text()) if args.overrides else None)
    print(json.dumps({"tasks": result["task_count"], "domains": len(result["domains"])}, ensure_ascii=False))
