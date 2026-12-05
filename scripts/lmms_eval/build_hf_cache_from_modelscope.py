#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a Hugging Face hub-cache entry from a ModelScope raw dataset download.

lmms-eval loads every benchmark via `datasets.load_dataset("org/name")`, which resolves
files from the HF hub cache ($HF_HOME/hub/datasets--org--name/...). When huggingface.co
(and its mirrors) are unreachable, you can fetch the identical repo files from ModelScope
(`modelscope download --dataset org/name --local_dir <dir>`) and use this script to turn
them into a valid local HF hub cache. With HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 the
pipeline then runs fully offline.

Usage:
  python build_hf_cache_from_modelscope.py \
      --src /path/to/ms_datasets/POPE --repo_id lmms-lab/POPE \
      --hf_home /path/to/datasets

Files are linked (not copied) into the snapshot directory to avoid duplicating data.
"""
import argparse
import hashlib
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="ModelScope raw download dir (repo file tree)")
    ap.add_argument("--repo_id", required=True, help="e.g. lmms-lab/POPE")
    ap.add_argument("--hf_home", required=True, help="HF_HOME whose hub/ subdir holds the cache")
    args = ap.parse_args()

    org, name = args.repo_id.split("/")
    # Deterministic pseudo commit hash from the repo id (only used as a directory key;
    # offline resolution only needs refs/<rev> -> snapshots/<key> consistency).
    commit = hashlib.sha1(args.repo_id.encode()).hexdigest()

    cache_root = os.path.join(args.hf_home, "hub", f"datasets--{org}--{name}")
    refs_dir = os.path.join(cache_root, "refs")
    snap_dir = os.path.join(cache_root, "snapshots", commit)
    os.makedirs(refs_dir, exist_ok=True)
    os.makedirs(snap_dir, exist_ok=True)

    n_linked = 0
    for dirpath, _dirnames, filenames in os.walk(args.src):
        for fn in filenames:
            src_file = os.path.join(dirpath, fn)
            rel = os.path.relpath(src_file, args.src)
            # skip ModelScope metadata / lock artifacts
            if rel.startswith(".msc") or rel.endswith(".lock") or "._____temp" in fn:
                continue
            dst = os.path.join(snap_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst) or os.path.exists(dst):
                continue
            os.symlink(os.path.abspath(src_file), dst)
            n_linked += 1

    with open(os.path.join(refs_dir, "main"), "w") as f:
        f.write(commit)

    print(f"[ok] {args.repo_id}: {n_linked} files linked -> {snap_dir}")
    print(f"[ok] refs/main -> {commit}")
    print("Now run with: HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1")


if __name__ == "__main__":
    main()
