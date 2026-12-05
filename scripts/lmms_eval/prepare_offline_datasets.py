#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline-dataset helper for air-gapped / mirror-unreachable environments.

When neither huggingface.co nor a mirror is reachable, `datasets.load_dataset("org/name")`
cannot resolve the hub metadata even with a populated cache. The robust workaround is to
point each lmms-eval task yaml at a LOCAL directory that holds the dataset files
(downloaded e.g. from ModelScope) laid out as `<dir>/data/<split>-*.parquet`, which
datasets loads directly without any hub interaction.

This script (idempotent):
  1. builds those local directories (as symlinks) from raw ModelScope downloads;
  2. rewrites `dataset_path:` (and drops `dataset_name:`) in the installed lmms-eval
     task yamls to point at them;
  3. patches the hardcoded hub load in tasks/gqa/utils.py.

Usage:
  python prepare_offline_datasets.py \
      --data_root /path/to/local_datasets \
      [--ms_root /path/to/ms_datasets] [--ocrbench_snapshot /path/to/snapshot]

`--data_root` must exist (build it with --ms_root first, or arrange the files yourself
as <data_root>/<Name>/data/<split>-*.parquet). Run with the eval venv's python.
"""
import argparse
import glob
import os
import re

# task yaml (relative to lmms_eval/tasks/) -> local subdir under data_root
# (a None subdir entry means the yaml keeps a hub path we cannot provide offline)
YAML_TO_LOCAL = {
    "pope/pope.yaml": "POPE",
    "mme/mme.yaml": "MME",
    "gqa/gqa.yaml": "GQA/testdev_balanced_instructions",
    "mmbench/_default_template_mmbench_en_yaml": "MMBench/en",
    "mmbench/_default_template_mmbench_cn_yaml": "MMBench/cn",
    "scienceqa/scienceqa_img.yaml": "ScienceQA/ScienceQA-IMG",
    "textvqa/_default_template_textvqa_yaml": "textvqa",
    "vizwiz_vqa/_default_template_vqa_yaml": "VizWiz-VQA",
    "vqav2/_default_template_vqav2_yaml": "VQAv2",
    "ai2d/ai2d.yaml": "ai2d",
    "mmmu/mmmu_val.yaml": "MMMU",
    "ocrbench/ocrbench.yaml": "OCRBench",
    "mmstar/mmstar.yaml": "MMStar",
}

# local dataset name -> {local subdir: (ms dataset dir, file glob)}
LOCAL_LAYOUT = {
    "POPE": {"data": ("POPE", "data/test-*.parquet")},
    "MME": {"data": ("MME", "data/test-*.parquet")},
    "GQA": {
        "testdev_balanced_instructions/data": ("GQA", "testdev_balanced_instructions/testdev-*.parquet"),
        "testdev_balanced_images/data": ("GQA", "testdev_balanced_images/testdev-*.parquet"),
    },
    "MMBench": {"en/data": ("MMBench", "en/dev-*.parquet"), "cn/data": ("MMBench", "cn/dev-*.parquet")},
    "ScienceQA": {"ScienceQA-IMG/data": ("ScienceQA", "ScienceQA-IMG/test-*.parquet")},
    "textvqa": {"data": ("textvqa", "data/validation-*.parquet")},
    "VizWiz-VQA": {"data": ("VizWiz-VQA", "data/val-*.parquet")},
    "VQAv2": {"data": ("VQAv2", "data/validation-*.parquet")},
    "ai2d": {"data": ("ai2d", "data/test-*.parquet")},
    "MMMU": {"data": ("MMMU", "data/validation-*.parquet")},
    "MMStar": {"data": ("MMStar", "data/val-*.parquet")},
    "OCRBench": {"data": ("OCRBench", "data/test-*.parquet")},
}


def build_local_dirs(data_root, ms_root, ocrbench_snapshot):
    for name, mapping in LOCAL_LAYOUT.items():
        for sub, (msd, pat) in mapping.items():
            dst_dir = os.path.join(data_root, name, sub)
            os.makedirs(dst_dir, exist_ok=True)
            if name == "OCRBench" and ocrbench_snapshot:
                files = glob.glob(os.path.join(ocrbench_snapshot, pat.replace("data/", "data/")))
                files = glob.glob(os.path.join(ocrbench_snapshot, "data", "test-*.parquet"))
            else:
                files = glob.glob(os.path.join(ms_root, msd, pat)) if ms_root else []
            n = 0
            for f in files:
                dst = os.path.join(dst_dir, os.path.basename(f))
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(f), dst)
                n += 1
            print(f"[link] {name}/{sub}: {n} files" + ("" if n else "  (source missing - skipped)"))


def patch_yamls(data_root):
    import lmms_eval
    tasks_root = os.path.join(os.path.dirname(os.path.abspath(lmms_eval.__file__)), "tasks")
    for rel, local_sub in YAML_TO_LOCAL.items():
        yaml_path = os.path.join(tasks_root, rel)
        if not os.path.exists(yaml_path):
            print(f"[skip] {rel} not found")
            continue
        local_path = os.path.join(data_root, local_sub)
        if not os.path.isdir(local_path):
            print(f"[skip] {rel}: local dir missing ({local_path})")
            continue
        s = open(yaml_path).read()
        orig = s
        # only touch yamls that still point at a hub repo id
        m = re.search(r"^dataset_path:\s*(\S+)\s*$", s, flags=re.M)
        if m and os.path.isabs(m.group(1)):
            print(f"[ok]   {rel} already local")
            continue
        s = re.sub(r"^dataset_path:.*$", f"dataset_path: {local_path}", s, count=1, flags=re.M)
        s = re.sub(r"^dataset_name:.*\n", "", s, count=1, flags=re.M)
        if s != orig:
            open(yaml_path, "w").write(s)
            print(f"[ok]   {rel} -> {local_path}")

    # gqa utils: load_dataset("lmms-lab/GQA", "testdev_balanced_images", ...)
    gqa_utils = os.path.join(tasks_root, "gqa", "utils.py")
    if os.path.exists(gqa_utils):
        s = open(gqa_utils).read()
        new = s.replace(
            'load_dataset("lmms-lab/GQA", "testdev_balanced_images"',
            f'load_dataset("{os.path.join(data_root, "GQA", "testdev_balanced_images")}"',
        )
        if new != s:
            open(gqa_utils, "w").write(new)
            print("[ok]   gqa/utils.py image dataset -> local")
        else:
            print("[ok]   gqa/utils.py already local or pattern absent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ms_root", default=None, help="ModelScope raw downloads root (optional)")
    ap.add_argument("--ocrbench_snapshot", default=None,
                    help="existing HF snapshot dir of echo840/OCRBench (optional)")
    args = ap.parse_args()
    if args.ms_root or args.ocrbench_snapshot:
        build_local_dirs(args.data_root, args.ms_root, args.ocrbench_snapshot)
    patch_yamls(os.path.abspath(args.data_root))
    print("Done.")


if __name__ == "__main__":
    main()
