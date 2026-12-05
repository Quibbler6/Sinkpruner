#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Collect LLaVA-NeXT-7B Table 15 sweep results into a paper-format markdown table."""
import argparse
import glob
import json
import os


def merge_results(sweep_dir):
    """Latest-by-mtime merge of results.json under each config dir."""
    out = {}
    for cfg in ["baseline", "retain320", "retain160"]:
        merged = {}
        for f in sorted(glob.glob(os.path.join(sweep_dir, cfg, "**", "results.json"), recursive=True),
                        key=os.path.getmtime):
            res = json.load(open(f)).get("results", {})
            for task, metrics in res.items():
                merged[task] = metrics
        out[cfg] = merged
    return out


def get(merged, task, key):
    m = merged.get(task, {})
    for k, v in m.items():
        if k.split(",")[0] == key and "stderr" not in k:
            try:
                return v
            except TypeError:
                return None
    return None


def extract(merged):
    """Return [GQA, VQAText, POPE] in percentage (0-100) for the latest-merged results."""
    gqa = get(merged, "gqa", "exact_match")
    tvqa = get(merged, "textvqa_val", "exact_match")
    pope = get(merged, "pope", "pope_accuracy")
    return [round(gqa * 100, 2), round(tvqa * 100, 2), round(pope * 100, 2)]


def avg_ratio(rows, base):
    return round(sum(r / b for r, b in zip(rows, base)) / len(rows) * 100, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", required=True)
    args = ap.parse_args()

    ours = {cfg: extract(m) for cfg, m in merge_results(args.sweep_dir).items()}
    base = ours["baseline"]
    if any(v is None for v in base):
        print("WARNING: baseline missing one or more benchmarks; Avg ratio will be skipped")
        base_safe = None
    else:
        base_safe = base

    PAPER_OURS = {
        "retain320": [60.21, 52.11, 87.37],
        "retain160": [58.57, 49.68, 84.71],
    }
    PAPER = {
        "Upper Bound, 2880 Tokens": [64.23, 64.80, 87.61],
        "retain320": {
            "FastV (ECCV24)":     [55.90, 55.70, 71.70, 84.9],
            "SparseVLM (ICML25)": [56.50, 52.40, 73.50, 84.2],
            "VisionZip (CVPR25)": [58.10, 55.30, 75.00, 87.1],
            "VisPruner (ICCV25)": [58.40, 57.60, 80.40, 90.5],
        },
        "retain160": {
            "FastV (ECCV24)":     [49.80, 51.90, 51.70, 72.2],
            "SparseVLM (ICML25)": [50.20, 45.10, 54.60, 70.0],
            "VisionZip (CVPR25)": [54.30, 54.70, 59.40, 78.9],
            "VisPruner (ICCV25)": [54.70, 56.00, 72.90, 84.9],
        },
    }

    def fmt(v, bold=False):
        s = f"{v:g}" if isinstance(v, float) else str(v)
        return f"**{s}**" if bold else s

    out = []
    out.append("### Table 15: LLaVA-NeXT-7B (SinkPruner row = our reproduction; other rows from paper)\n")
    out.append("| Methods | GQA | VQAText | POPE | Avg |")
    out.append("|:--|--:|--:|--:|--:|")
    out.append("| Upper Bound, 2880 Tokens | " +
               " | ".join(fmt(v) for v in PAPER["Upper Bound, 2880 Tokens"]) + " | 100.0% |")
    for cfg, label in [("retain320", "LLaVA-NeXT-7B  Retain 320 Tokens (Pruning Ratio ≈ 88.9%)"),
                       ("retain160", "LLaVA-NeXT-7B  Retain 160 Tokens (Pruning Ratio ≈ 94.4%)")]:
        out.append(f"| **{label}** | | | | |")
        rows = dict(PAPER[cfg])
        ours_row = ours[cfg] + ([avg_ratio(ours[cfg], base)] if base_safe else ["-"])
        rows["SinkPruner (Ours, reproduced)"] = ours_row
        best = []
        for j in range(3):
            vals = [r[j] for r in rows.values() if isinstance(r[j], (int, float))]
            best.append(max(vals) if vals else None)
        best_avg = max(r[3] for r in rows.values() if isinstance(r[3], (int, float)))
        for name, r in rows.items():
            is_ours = name.startswith("SinkPruner")
            cells = [fmt(r[j], bold=(isinstance(r[j], (int, float)) and r[j] == best[j])) for j in range(3)]
            cells.append(fmt(r[3], bold=(isinstance(r[3], (int, float)) and r[3] == best_avg)))
            prefix = "SinkPruner (Ours)" if is_ours else name
            out.append("| " + prefix + " | " + " | ".join(cells) + " |")
        out.append(f"| *paper's SinkPruner row* | " +
                   " | ".join(fmt(v) for v in PAPER_OURS[cfg]) + " |")
    text = "\n".join(out)
    print(text)
    p = os.path.join(args.sweep_dir, "TABLE15_REPORT.md")
    with open(p, "w") as f:
        f.write(text + "\n")
    print(f"\n[saved] {p}")


if __name__ == "__main__":
    main()
