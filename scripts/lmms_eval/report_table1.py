#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Collect the Table-1 sweep results (multi-run merge per config) and emit a
paper-style markdown table. SinkPruner rows come from our runs; other methods are
copied verbatim from the paper's Table 1."""
import glob
import json
import os

ROOT = os.environ.get("SINKPRUNER_TABLE1_DIR",
                      os.path.join(os.environ.get("SINKPRUNER_DATA", "data"),
                                   "sinkpruner_logs", "table1"))
CONFIGS = ["baseline", "retain64", "retain32"]

# Paper Table 1 (LLaVA-1.5-7B) — other methods, copied verbatim from the paper.
PAPER = {
    "upper": [61.9, 64.7, 58.1, 1862, 85.9, 69.5, 58.2],
    "retain64": {
        "ToMe (ICLR23)":      [48.6, 43.7, None, 1138, 52.5, 50.0, 45.3, 59.7],
        "FastV (ECCV24)":     [46.1, 48.0, 52.7, 1256, 48.0, 51.1, 47.8, 74.1],
        "MustDrop (2024.11)": [53.1, 60.0, 53.1, 1612, 68.0, 63.4, 54.2, 88.6],
        "PDrop (CVPR25)":     [41.9, 33.3, 50.5, 1092, 55.9, 68.6, 45.9, 72.5],
        "VisionZip (CVPR25)": [55.1, 60.1, 55.4, 1690, 77.0, 69.0, 55.5, 93.2],
        "SparseVLM (ICML25)": [52.7, 56.2, 46.1, 1505, 75.1, 62.2, 51.8, 85.4],
        "Script (2025.11)":   [59.3, 61.9, 52.9, 1412, 86.9, 68.6, 55.2, 93.3],
        "HoloV (NeurIPS25)":  [55.3, 63.3, 55.1, 1715, 80.3, 69.5, 55.4, 94.7],
        "ApET (CVPR26)":      [56.9, 61.2, 54.4, 1714, 84.4, 68.9, 53.9, 94.6],
    },
    "retain32": {
        "ToMe (ICLR23)":        [43.6, 31.6, 28.1, 828, 39.0, 41.4, 38.3, 54.7],
        "FastV (ECCV24)":       [41.5, 37.8, 33.2, 885, 32.5, 42.6, 42.5, 57.5],
        "SparseVLM (ICML25)":   [48.3, 51.4, 40.6, 1047, 67.9, 57.3, 46.1, 74.9],
        "PruMerge+ (2024.05)":  [51.1, 56.8, 47.0, 941, 70.9, 68.5, 50.6, 81.4],
        "VisionZip (CVPR25)":   [51.8, 57.7, 50.3, 1247, 68.7, 68.8, 53.1, 85.2],
        "VisPruner (ICCV25)":   [52.2, 58.4, 52.7, 1271, 72.7, 69.2, 53.9, 87.2],
        "Script (2025.11)":     [57.5, 61.2, 50.3, 1338, 86.7, 68.7, 53.1, 90.9],
    },
}
PAPER_OURS = {"retain64": [57.4, 62.8, 56.9, 1754, 83.8, 70.0, 55.5, 96.5],
              "retain32": [55.1, 61.2, 55.3, 1363, 78.5, 69.9, 54.8, 91.2]}


def merge_results(cfg):
    """Latest-by-mtime merge of all results.json under <ROOT>/<cfg>/**."""
    merged = {}
    for f in sorted(glob.glob(os.path.join(ROOT, cfg, "**", "results.json"), recursive=True),
                    key=os.path.getmtime):
        res = json.load(open(f)).get("results", {})
        for task, metrics in res.items():
            merged[task] = metrics  # later runs override
    return merged


def extract(merged):
    def get(task, key):
        m = merged.get(task, {})
        for k, v in m.items():
            if k.split(",")[0] == key and "stderr" not in k:
                return v
        return None
    gqa = get("gqa", "exact_match")
    mmb_en = get("mmbench_en_dev", "gpt_eval_score")
    mmb_cn = get("mmbench_cn_dev", "gpt_eval_score")
    mme_p = get("mme", "mme_percetion_score")
    mme_c = get("mme", "mme_cognition_score")
    pope = get("pope", "pope_accuracy")
    sqa = get("scienceqa_img", "exact_match")
    tvqa = get("textvqa_val", "exact_match")
    row = [round(gqa * 100, 1), round(mmb_en, 1), round(mmb_cn, 1),
           round(mme_p + mme_c, 0), round(pope * 100, 1), round(sqa * 100, 1),
           round(tvqa * 100, 1)]
    return [int(x) if c == 3 else x for c, x in enumerate(row)]


def avg_ratio(rows, base):
    """Paper-style Avg: mean of per-benchmark ratios to the baseline (%)."""
    ratios = [r / b for r, b in zip(rows, base)]
    return round(sum(ratios) / len(ratios) * 100, 1)


def fmt(v, bold=False):
    if v is None:
        return "-"
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return f"**{s}**" if bold else s


def main():
    ours = {c: extract(merge_results(c)) for c in CONFIGS}
    base = ours["baseline"]

    lines = []
    lines.append("### Table 1: Performance comparison on LLaVA-1.5-7B "
                 "(SinkPruner rows: our lmms-eval reproduction; other methods copied from the paper)\n")
    header = "| Methods | GQA | MMB | MMBCN | MME | POPE | SQA | VQAText | Avg |"
    sep = "|:--|" + "--:|" * 8
    lines += [header, sep]
    lines.append("| Upper Bound, 576 Tokens | " + " | ".join(fmt(v) for v in PAPER["upper"]) + " | 100.0% |")

    for cfg, label in [("retain64", "LLaVA-1.5-7B  Retain 64 Tokens (Pruning Ratio = 88.9%)"),
                       ("retain32", "LLaVA-1.5-7B  Retain 32 Tokens (Pruning Ratio = 94.4%)")]:
        lines.append(f"| **{label}** | | | | | | | | |")
        rows = dict(PAPER[cfg])
        ours_row = ours[cfg] + [avg_ratio(ours[cfg], base)]
        rows["SinkPruner (Ours, reproduced)"] = ours_row
        # bold best per column (within this block)
        best = []
        for j in range(7):
            vals = [r[j] for r in rows.values() if r[j] is not None]
            best.append(max(vals) if vals else None)
        best_avg = max(r[7] for r in rows.values() if r[7] is not None)
        for name, r in rows.items():
            is_ours = name.startswith("SinkPruner")
            cells = [fmt(r[j], bold=(r[j] is not None and r[j] == best[j])) for j in range(7)]
            cells.append(fmt(r[7], bold=(r[7] == best_avg)))
            prefix = "SinkPruner (Ours)" if is_ours else name
            lines.append("| " + prefix + " | " + " | ".join(cells) + " |")
        lines.append(f"| *paper's SinkPruner row* | " +
                     " | ".join(fmt(v) for v in PAPER_OURS[cfg]) + " |")
    print("\n".join(lines))
    print()
    print("ours raw:", json.dumps(ours))


if __name__ == "__main__":
    main()
