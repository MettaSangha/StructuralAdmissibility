#!/usr/bin/env python3
"""Generate deterministic evidence figures from run metrics/predictions.

This script reads stored run artifacts only.  It does not refit models and does
not create evidence that is not present in metrics.json / predictions.csv.

Usage:
    python3 scripts/generate_visuals.py --runs outputs_rerun/<run_id> ... \
        --output-dir docs/figures

Outputs per run:
    fold_deltas_<candidate>_<target>_<metric>.png
    primary_forest.png        (all incremental metrics in the run)
    sensitivity.png           (only if sensitivity entries exist)
    summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _metric_block(mapping: Any, metric: str) -> dict[str, Any]:
    """Accept both flat bootstrap/permutation blocks and per-metric blocks."""

    if not isinstance(mapping, dict):
        return {}
    value = mapping.get(metric)
    if isinstance(value, dict) and any(
        key in value for key in ("ci_low", "ci_high", "p_value", "statistic", "se")
    ):
        return value
    if any(key in mapping for key in ("ci_low", "ci_high", "p_value", "statistic", "se")):
        return mapping
    return {}


def _bh(metrics: dict[str, Any], key: str) -> float | None:
    adjusted = metrics.get("bh", {}).get("adjusted", {}) if isinstance(metrics.get("bh"), dict) else {}
    return _finite(adjusted.get(key))


def _run_dirs(runs: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for raw in runs:
        path = Path(raw)
        if path.is_dir():
            metrics = path / "metrics.json"
            if metrics.exists():
                out.append(path)
            else:
                out.extend(sorted(p for p in path.iterdir() if p.is_dir() and (p / "metrics.json").exists()))
        elif path.exists():
            out.append(path)
        else:
            print(f"skip missing run: {path}")
    return out


def _label(key: str, candidate: str, target: str, metric: str) -> str:
    return f"{candidate} | {target} ({metric})"


def _fold_rows(inc: dict[str, Any], metric: str) -> list[dict[str, Any]]:
    rows = []
    for row in inc.get("per_fold", []) or []:
        if metric in row and _finite(row.get(metric)) is not None:
            rows.append(row)
    return rows


def _fold_figure(inc: dict[str, Any], metric: str, out_path: Path) -> None:
    rows = _fold_rows(inc, metric)
    if not rows:
        return
    folds = [int(r["fold"]) for r in rows]
    values = np.asarray([float(r[metric]) for r in rows], dtype=float)
    base = np.asarray([_finite(r.get("base_metric")) or np.nan for r in rows], dtype=float)
    cand = np.asarray([_finite(r.get("cand_metric")) or np.nan for r in rows], dtype=float)
    unstable = (~np.isfinite(base)) | (~np.isfinite(cand)) | (base < 0) | (cand < 0)
    if inc.get("target") == "high_vol":
        unstable = unstable | (cand < 0.5)

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.16, 0.16, size=len(values))
    ax.scatter(folds + jitter, values, s=28, color="#1f4e79", alpha=0.85, label="fold delta")
    if np.any(unstable):
        ax.scatter(
            np.asarray(folds)[unstable],
            values[unstable],
            s=70,
            facecolors="none",
            edgecolors="#b23a2b",
            linewidths=1.8,
            label="unstable / undefined fold",
        )
    median = float(np.median(values))
    ax.axhline(0.0, color="#444444", linewidth=1.0)
    ax.axhline(median, color="#c58b2a", linewidth=1.6, linestyle="--", label=f"median = {median:.6g}")
    ax.set_xticks(sorted(set(folds)))
    ax.set_xlabel("walk-forward fold")
    ax.set_ylabel(f"candidate - baseline ({metric})")
    ax.set_title(f"{inc.get('candidate', '?')} | {inc.get('target', '?')} — per-fold out-of-sample delta")
    ax.grid(axis="y", alpha=0.25)
    summary = inc.get("per_fold_summary") or {}
    ax.text(
        0.01,
        0.98,
        f"n folds = {len(values)}\nmedian = {median:.6g}\nmean = {float(np.mean(values)):.6g}\npositive = {int(np.sum(values > 0))}\nunstable = {int(np.sum(unstable))}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _forest_figure(metrics: dict[str, Any], out_path: Path) -> None:
    entries: list[
        tuple[str, str, str, str, float, float, float, float | None, float | None]
    ] = []
    for key, inc in (metrics.get("incremental") or {}).items():
        if not isinstance(inc, dict):
            continue
        metric = str(inc.get("primary_metric") or "")
        if metric not in {"dr2", "dauc"}:
            continue
        estimate = _finite(inc.get("estimate_pooled"))
        if estimate is None:
            estimate = _finite(inc.get("estimate"))
        boot = _metric_block(inc.get("bootstrap"), metric)
        ci_low = _finite(boot.get("ci_low"))
        ci_high = _finite(boot.get("ci_high"))
        if estimate is None or ci_low is None or ci_high is None:
            continue
        perm = _metric_block(inc.get("permutation"), metric)
        p_value = _finite(perm.get("p_value"))
        bh = _bh(metrics, key)
        entries.append((key, str(inc.get("candidate", "?")), str(inc.get("target", "?")), metric, estimate, ci_low, ci_high, p_value, bh))

    if not entries:
        return
    entries = sorted(entries, key=lambda row: (row[1], row[2], row[3]))
    labels = [_label(*row[:4]) for row in entries]
    y = np.arange(len(entries))
    fig, ax = plt.subplots(figsize=(10.0, max(3.6, 0.42 * len(entries) + 1.8)))
    colors = ["#1f4e79" if row[3] == "dr2" else "#7a4b8f" for row in entries]
    ax.errorbar(
        [row[4] for row in entries],
        y,
        xerr=[np.asarray([row[4] - row[5] for row in entries]), np.asarray([row[6] - row[4] for row in entries])],
        fmt="o",
        color="#222222",
        ecolor="#555555",
        capsize=3,
        markersize=5,
    )
    ax.scatter([row[4] for row in entries], y, c=colors, s=34, zorder=3)
    ax.axvline(0.0, color="#444444", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("pooled out-of-sample candidate - baseline (95% block bootstrap CI)")
    ax.set_title("Primary incremental metrics by target")
    ax.grid(axis="x", alpha=0.25)
    annotations = []
    for row, yy in zip(entries, y):
        text = f"p={row[7]:.3g}" if row[7] is not None else "p=NA"
        if row[8] is not None:
            text += f", BH={row[8]:.3g}"
        annotations.append(text)
    for yy, text in zip(y, annotations):
        ax.text(1.01, float(yy), text, transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _sensitivity_figure(metrics: dict[str, Any], out_path: Path) -> None:
    entries = metrics.get("sensitivity")
    if not isinstance(entries, list) or not entries:
        return
    usable = [e for e in entries if isinstance(e, dict) and _finite(e.get("estimate")) is not None]
    if not usable:
        return
    labels = [f"{e.get('id', '?')} — {e.get('description', '')[:55]}" for e in usable]
    values = np.asarray([float(e["estimate"]) for e in usable], dtype=float)
    medians = np.asarray([_finite(e.get("per_fold_median")) or np.nan for e in usable], dtype=float)
    y = np.arange(len(usable))
    fig, ax = plt.subplots(figsize=(10.0, max(3.2, 0.65 * len(usable) + 1.6)))
    ax.scatter(values, y, color="#1f4e79", s=38, label="pooled sensitivity estimate")
    ax.scatter(medians, y, color="#c58b2a", marker="s", s=28, label="per-fold median")
    ax.axvline(0.0, color="#444444", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("candidate - baseline (primary metric)")
    ax.set_title("Sensitivity analyses (stored estimates)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _summary_rows(metrics: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    acceptance = metrics.get("acceptance") or {}
    for key, inc in (metrics.get("incremental") or {}).items():
        if not isinstance(inc, dict):
            continue
        metric = str(inc.get("primary_metric") or "")
        if metric not in {"dr2", "dauc"}:
            continue
        estimate = _finite(inc.get("estimate_pooled"))
        if estimate is None:
            estimate = _finite(inc.get("estimate"))
        boot = _metric_block(inc.get("bootstrap"), metric)
        perm = _metric_block(inc.get("permutation"), metric)
        summary = inc.get("per_fold_summary") or {}
        rows.append(
            {
                "run_dir": str(run_dir),
                "key": key,
                "candidate": inc.get("candidate"),
                "target": inc.get("target"),
                "metric": metric,
                "estimate": estimate,
                "estimate_per_fold_median": _finite(inc.get("estimate_per_fold_median")),
                "ci_low": _finite(boot.get("ci_low")),
                "ci_high": _finite(boot.get("ci_high")),
                "p_value": _finite(perm.get("p_value")),
                "bh_adjusted_p_value": _bh(metrics, key),
                "n_folds": summary.get("n_folds"),
                "n_positive": summary.get("n_positive"),
                "n_unstable": summary.get("n_unstable"),
                "per_fold_median": summary.get("median"),
                "per_fold_mean": summary.get("mean"),
                "acceptance_status": acceptance.get("status"),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="run dirs or parent dirs containing run dirs")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    generated: list[str] = []

    for run_dir in _run_dirs(args.runs):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        run_tag = run_dir.name
        for key, inc in (metrics.get("incremental") or {}).items():
            if not isinstance(inc, dict):
                continue
            metric = str(inc.get("primary_metric") or "")
            if metric not in {"dr2", "dauc"}:
                continue
            out_path = output_dir / f"fold_deltas_{run_tag}_{inc.get('candidate')}_{inc.get('target')}_{metric}.png"
            _fold_figure(inc, metric, out_path)
            generated.append(str(out_path))
        forest_path = output_dir / f"primary_forest_{run_tag}.png"
        _forest_figure(metrics, forest_path)
        if forest_path.exists():
            generated.append(str(forest_path))
        sensitivity_path = output_dir / f"sensitivity_{run_tag}.png"
        _sensitivity_figure(metrics, sensitivity_path)
        if sensitivity_path.exists():
            generated.append(str(sensitivity_path))
        all_rows.extend(_summary_rows(metrics, run_dir))

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()) if all_rows else ["run_dir"])
        writer.writeheader()
        writer.writerows(all_rows)
    generated.append(str(summary_path))

    manifest = {
        "generated_from": [str(p) for p in _run_dirs(args.runs)],
        "outputs": generated,
        "note": "Figures are derived only from stored metrics.json/predictions.csv; they are not new statistical evidence.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(generated)} artifacts to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())