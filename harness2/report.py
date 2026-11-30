"""Aggregate only result records, compare identical model/task/repeat pairs."""
import json
import math
from pathlib import Path
from collections import defaultdict
from .records import validate_episode_record
from .metrics import summarize


def aggregate(root, reference, *, allow_synthetic=False):
    grouped = defaultdict(dict)
    model_scopes = {}
    benchmark_scope = None
    task_hashes = {}
    logical_results = set()
    for path in Path(root).rglob("result.json"):
        if not (path.parent / "manifest.json").is_file():
            raise ValueError('result has no manifest: ' + str(path))
        result = json.loads(path.read_text());manifest = json.loads((path.parent / "manifest.json").read_text())
        _, provenance, repeat = validate_episode_record(manifest, result, allow_synthetic=allow_synthetic)
        model = provenance['model']
        task = result['task_id']
        task_hash = manifest['task_sha256']
        if task in task_hashes and task_hashes[task] != task_hash:
            raise ValueError('conflicting task definitions in one report: ' + task)
        task_hashes[task] = task_hash
        logical = (model, result['harness_id'], task, repeat)
        if logical in logical_results:
            raise ValueError('duplicate model/harness/task/repeat result')
        logical_results.add(logical)
        scope = (provenance.get('source_manifest_sha256'), provenance.get('suite_sha256'),
                 json.dumps(provenance.get('provider_parameters', {}), sort_keys=True),
                 provenance.get('environment_config_sha256'), provenance.get('provider_endpoint_sha256'),
                 provenance.get('osworld_source_sha256'),
                 tuple(manifest.get('config', {}).get(k) for k in ('max_decisions', 'pause_seconds')),
                 provenance.get('reasoning_replay'),
                 json.dumps(provenance.get('provider_request', {}), sort_keys=True),
                 json.dumps(provenance.get('completion_judge'), sort_keys=True))
        # The completion judge is part of the benchmark's termination rule.
        shared_scope = (scope[0], scope[1], scope[3], scope[5], scope[6], scope[9])
        if benchmark_scope is not None and benchmark_scope != shared_scope:
            raise ValueError('incompatible benchmark versions/settings; use separate report scopes')
        benchmark_scope = shared_scope
        if model in model_scopes and model_scopes[model] != scope:
            raise ValueError('incompatible provider settings for one model; use separate report scopes')
        model_scopes[model] = scope
        # Full task and suite identity plus provider settings guard against mixing incomparable runs.
        identity = (task, repeat, manifest["task_sha256"], provenance.get("suite_sha256"),
                    json.dumps(provenance.get("provider_parameters", {}), sort_keys=True),
                    provenance.get("environment_config_sha256"), provenance.get("provider_endpoint_sha256"),
                    provenance.get("source_manifest_sha256"), provenance.get("osworld_source_sha256"),
                    tuple(manifest.get('config',{}).get(k) for k in ['max_decisions','pause_seconds']),
                    provenance.get('reasoning_replay'),
                    json.dumps(provenance.get('provider_request', {}), sort_keys=True))
        key = (model, result["harness_id"])
        if identity in grouped[key]:raise ValueError("duplicate task/repeat result; use a separate report scope")
        grouped[key][identity] = result
    summaries, pairs = [], []
    for (model, harness), rows in sorted(grouped.items()):
        valid = {k:r for k,r in rows.items() if r["status"] == "scored" and r["score"] is not None}
        summaries.append({"model": model, "harness": harness, "episodes": len(rows), "scored": len(valid),
                          "unknown": len(rows)-len(valid), "observed_score_mean": sum(r["score"] for r in valid.values())/len(valid) if valid else None,
                          "protocol_errors": sum(r["protocol_errors"] for r in rows.values()),
                          "format_retry_exhausted": sum(r.get("score_source") == "format_retry_exhausted" for r in valid.values()),
                          "completion_declarations": sum(r.get("terminal") == "completion_declaration" for r in valid.values()),
                          "judge_completion_declarations": sum(any(e.get("kind") == "completion_declaration" and e.get("rule") == "completion_judge" for e in r.get("events", [])) for r in valid.values()),
                          "completion_judge_errors": sum(r.get("status") == "completion_judge_error" for r in rows.values()),
                          "context_exhausted": sum(r.get("terminal") == "context_exhausted" for r in valid.values()),
                          "primitive_count": (sum(r.get("primitive_count",0) for r in rows.values()) if all(r.get("primitive_count") is not None for r in rows.values()) else None),
                          "static_gui_call_count": sum(r.get("static_gui_call_count",0) for r in rows.values()),
                          "provider_total_tokens": sum(r.get("usage",{}).get("total_tokens",0) for r in rows.values())})
        if harness == reference:continue
        ref = grouped.get((model, reference), {})
        common = [k for k in valid if k in ref and ref[k]["status"] == "scored" and ref[k]["score"] is not None]
        before, after = sum(ref[k]["score"] for k in common), sum(valid[k]["score"] for k in common)
        pairs.append({"model": model, "reference": reference, "target": harness, "common_episodes": len(common),
                      "before_points": before, "after_points": after,
                      "mean_change": (after-before)/len(common) if common else None,
                      "gains": sum(valid[k]["score"] > ref[k]["score"] for k in common),
                      "drops": sum(valid[k]["score"] < ref[k]["score"] for k in common)})
    return {"summaries": summaries, "paired_comparisons": pairs, "models": model_metrics(grouped)}


def model_metrics(grouped):
    """Paper metrics per model; only for a complete harness x task matrix (repeats are averaged)."""
    cells = defaultdict(lambda: defaultdict(list))
    for (model, harness), rows in grouped.items():
        for identity, r in rows.items():
            scores = cells[model][(harness, identity[0])]
            if r["status"] == "scored": scores.append(r["score"])
    out = []
    for model, by_cell in sorted(cells.items()):
        harnesses = sorted({h for h, _ in by_cell});tasks = sorted({t for _, t in by_cell})
        missing = len(harnesses) * len(tasks) - sum(1 for s in by_cell.values() if s)
        if missing:
            out.append({"model": model, "complete": False, "missing_cells": missing});continue
        matrix = [[sum(by_cell[(h, t)]) / len(by_cell[(h, t)]) for t in tasks] for h in harnesses]
        out.append({"model": model, "complete": True, **summarize(matrix)})
    return out
