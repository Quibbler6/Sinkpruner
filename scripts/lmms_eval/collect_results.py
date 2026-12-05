#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate SinkPruner sweep results into a comparison table (+ CSV/XLSX).

Reads the *_results.json under each config directory of a sweep root, prints a table
(rows = datasets, columns = pruning configs) with an average row, and saves CSV/XLSX.

Usage:
  python collect_results.py --sweep_dir <sweep_root> [--preset next|main]
"""
import argparse
import glob
import json
import os

import pandas as pd

PRESETS = {
    # LLaVA-NeXT-7B sweep: dir name -> (display column, RETAIN_TOKN)
    "next": [
        ("baseline", "Baseline no-prune (~2880 tok)", 2880),
        ("retain320", "retain 320 (LLM avg=320)", 320),
        ("retain160", "retain 160 (LLM avg=160)", 160),
    ],
    # LLaVA-1.5-7B main sweep
    "main": [
        ("baseline", "Baseline no-prune (576 tok)", 576),
        ("retain192", "retain 192", 192),
        ("retain128", "retain 128", 128),
        ("retain64", "retain 64", 64),
        ("retain32", "retain 32", 32),
    ],
}

TASKS = ["scienceqa_img", "gqa", "textvqa_val", "pope", "mme",
         "mmbench_en_dev", "mmbench_cn_dev", "vizwiz_vqa_val"]
TASK_LABEL = {
    "scienceqa_img": "ScienceQA-IMG (accuracy %)",
    "gqa": "GQA (accuracy %)",
    "textvqa_val": "TextVQA-val (accuracy %)",
    "pope": "POPE (accuracy %)",
    "mme": "MME (P+C, raw score)",
    "mmbench_en_dev": "MMBench-EN-dev (accuracy %)",
    "mmbench_cn_dev": "MMBench-CN-dev (accuracy %)",
    "vizwiz_vqa_val": "VizWiz-val (accuracy %)",
}


def _get(res, key_prefix):
    for k, v in res.items():
        if k == "alias" or "stderr" in k:
            continue
        if k.split(",")[0] == key_prefix:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def load_results(label_dir):
    cands = [p for p in glob.glob(os.path.join(label_dir, "**", "*results.json"), recursive=True)
             if "samples" not in os.path.basename(p)]
    if not cands:
        return None
    # Merge all results.json in the directory (possibly from multiple batches / task subsets):
    # ascending mtime, later entries override earlier ones with the same task name.
    merged = {}
    latest = None
    for p in sorted(cands, key=os.path.getmtime):
        try:
            res = json.load(open(p)).get("results", {})
        except Exception:
            continue
        if isinstance(res, dict) and res:
            merged.update(res)
            latest = p
    if not merged:
        return None
    return merged, latest


def score_for_task(results, task):
    """Return (display score, detail string)."""
    r = results.get(task, {})
    if not r:
        return None, None
    if task == "mme":
        p = _get(r, "mme_percetion_score")
        c = _get(r, "mme_cognition_score")
        if p is None and c is None:
            return None, None
        total = (p or 0) + (c or 0)
        return round(total, 2), f"P={p} C={c} Total={round(total, 2)}"
    if task == "pope":
        acc = _get(r, "pope_accuracy")
        f1 = _get(r, "pope_f1_score")
        if acc is None:
            return None, None
        return round(acc * 100, 2), f"acc={round(acc * 100, 2)}% f1={round((f1 or 0) * 100, 2)}%"
    if task in ("mmbench_en_dev", "mmbench_cn_dev"):
        # MMBench dev gpt_eval_score is already a percentage (overall_acc * 100).
        acc = _get(r, "gpt_eval_score")
        if acc is None:
            return None, None
        return round(acc, 2), f"acc={round(acc, 2)}%"
    em = _get(r, "exact_match")
    if em is None:
        return None, None
    return round(em * 100, 2), f"exact_match={round(em * 100, 2)}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_dir", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="next")
    args = ap.parse_args()
    settings = PRESETS[args.preset]

    loaded = {}
    for label, col, retain in settings:
        d = os.path.join(args.sweep_dir, label)
        out = load_results(d) if os.path.isdir(d) else None
        if out is None:
            print(f"[warn] no results found for {label} ({d})")
            loaded[label] = ({}, None)
        else:
            loaded[label] = out

    rows, detail_rows = [], []
    pct_acc = {col: [] for _, col, _ in settings}
    for task in TASKS:
        row = {"dataset": TASK_LABEL[task]}
        drow = {"dataset": TASK_LABEL[task]}
        for label, col, retain in settings:
            results = loaded[label][0]
            score, detail = score_for_task(results, task)
            row[col] = score if score is not None else "-"
            drow[col] = detail if detail is not None else "-"
            if score is not None and task != "mme":
                pct_acc[col].append(score)
        rows.append(row)
        detail_rows.append(drow)

    # Average row (mean over percentage tasks; MME excluded due to different unit)
    avg_row = {"dataset": "Average (SQA/GQA/TextVQA/POPE/MMB/MMB-CN/VizWiz, %)"}
    for _, col, _ in settings:
        vals = pct_acc[col]
        avg_row[col] = round(sum(vals) / len(vals), 2) if vals else "-"
    rows.append(avg_row)

    df = pd.DataFrame(rows).set_index("dataset")
    df_detail = pd.DataFrame(detail_rows).set_index("dataset")

    print("\n" + "=" * 96)
    print(f" SinkPruner sweep report (preset={args.preset}; sink = L2 top-1% percentile)")
    print("=" * 96)
    with pd.option_context("display.max_columns", None, "display.width", 220,
                           "display.unicode.east_asian_width", True):
        print(df.to_string())
    print("\n--- details ---")
    with pd.option_context("display.max_columns", None, "display.width", 220,
                           "display.unicode.east_asian_width", True):
        print(df_detail.to_string())
    print("=" * 96)

    xlsx = os.path.join(args.sweep_dir, f"sinkpruner_{args.preset}_report.xlsx")
    csv = os.path.join(args.sweep_dir, f"sinkpruner_{args.preset}_report.csv")
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="Summary")
            df_detail.to_excel(w, sheet_name="Details")
        print(f"[saved] Excel: {xlsx}")
    except Exception as e:
        print(f"[warn] Excel save failed: {e}")
    df.to_csv(csv, encoding="utf-8-sig")
    print(f"[saved] CSV:   {csv}")


if __name__ == "__main__":
    main()
