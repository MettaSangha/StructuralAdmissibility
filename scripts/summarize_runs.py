#!/usr/bin/env python3
"""Print a compact, artifact-derived summary table for one or more runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _f(value: Any, digits: int = 6) -> str:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{out:.{digits}g}" if math.isfinite(out) else "NA"


def _block(mapping: Any, metric: str) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        return {}
    value = mapping.get(metric)
    if isinstance(value, dict) and any(k in value for k in ("ci_low", "ci_high", "p_value", "statistic")):
        return value
    if any(k in mapping for k in ("ci_low", "ci_high", "p_value", "statistic")):
        return mapping
    return {}


def _run_row(run_dir: Path) -> dict[str, str]:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    manifest = json.loads((run_dir / "run_manifest.json").read_text()) if (run_dir / "run_manifest.json").exists() else {}
    git_value = manifest.get("git")
    git_meta = git_value if isinstance(git_value, dict) else {}
    controls = json.loads((run_dir / "controls.json").read_text()) if (run_dir / "controls.json").exists() else {}
    primary = None
    acceptance_metric = (metrics.get("acceptance") or {}).get("checks", {}).get("effect_size", {}).get("metric")
    for item in metrics.get("primary_tests", []):
        if item.get("hypothesis") in {"H1", "H2", "H3"}:
            if acceptance_metric and item.get("metric") != acceptance_metric:
                continue
            primary = item
            break
    if primary is None and metrics.get("primary_tests"):
        for item in metrics["primary_tests"]:
            if item.get("hypothesis") in {"H1", "H2", "H3"}:
                primary = item
                break
    if primary is None:
        return {"run": run_dir.name, "status": "no primary test"}
    key = primary["key"]
    inc = metrics.get("incremental", {}).get(key, {})
    metric = primary.get("metric") or inc.get("primary_metric") or ""
    boot = _block(inc.get("bootstrap"), metric)
    perm = _block(inc.get("permutation"), metric)
    summary = inc.get("per_fold_summary") or {}
    sensitivity = metrics.get("sensitivity") or []
    sens_text = "; ".join(
        f"{e.get('id')}={_f(e.get('estimate'))}" for e in sensitivity if isinstance(e, dict) and e.get("estimate") is not None
    ) or "none"
    controls_status = controls.get("status", "NA")
    n_checks = controls.get("n_checks", len(controls.get("checks", [])))
    failures = len(controls.get("failures", []))
    deferred = len(controls.get("deferred", []))
    return {
        "run": run_dir.name,
        "head": str(git_meta.get("head", "NA"))[:8],
        "dirty": str(git_meta.get("dirty", "NA")),
        "hypothesis": str(primary.get("hypothesis", "NA")),
        "candidate_target_metric": f"{primary.get('candidate')} | {primary.get('target')} / {metric}",
        "pooled": _f(inc.get("estimate_pooled", inc.get("estimate"))),
        "ci": f"[{_f(boot.get('ci_low'))}, {_f(boot.get('ci_high'))}]",
        "p": _f(perm.get("p_value")),
        "bh": _f((metrics.get("bh", {}).get("adjusted") or {}).get(key)),
        "median": _f(summary.get("median")),
        "mean": _f(summary.get("mean")),
        "pos_unstable": f"{summary.get('n_positive')}/{summary.get('n_folds')}; unstable={summary.get('n_unstable')}",
        "sensitivity": sens_text,
        "controls": f"{controls_status}; {n_checks} checks, {failures} failures, {deferred} deferred",
        "acceptance": str((metrics.get("acceptance") or {}).get("status", "NA")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    for raw in args.runs:
        path = Path(raw)
        if path.is_file():
            candidates = [path]
        elif (path / "metrics.json").exists():
            candidates = [path]
        else:
            candidates = sorted(p for p in path.iterdir() if p.is_dir() and (p / "metrics.json").exists())
        for run_dir in candidates:
            try:
                rows.append(_run_row(run_dir))
            except Exception as exc:
                rows.append({"run": run_dir.name, "status": f"ERROR: {exc}"})

    fields = [
        "run", "head", "dirty", "hypothesis", "candidate_target_metric", "pooled",
        "ci", "p", "bh", "median", "mean", "pos_unstable", "sensitivity",
        "controls", "acceptance", "status",
    ]
    if args.csv:
        import csv

        with Path(args.csv).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")
    else:
        headers = [f for f in fields if f != "status"]
        print(" | ".join(headers))
        print(" | ".join("---" for _ in headers))
        for row in rows:
            print(" | ".join(str(row.get(f, "")) for f in headers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())