#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Corpus-level statistics of high-norm tokens on MME with LLaVA-1.5's vision encoder
(CLIP ViT-L/14-336) -- the quantitative evidence behind the paper's attention-sink figure.

Definitions:
- high-norm token: its vision-encoder OUTPUT-layer feature L2 norm is in the image's
  Top `norm_top_pct` (default 1%) of the 576 patches; or use an absolute threshold
  --norm_thr (e.g. 60, the paper's tau=60).
- outlier token: satisfies BOTH
    (a) at the patch-embedding layer, its average cosine similarity with its 4 spatial
        neighbors (up/down/left/right) > cos_thr;
    (b) the CLS attention it receives at the OUTPUT layer is in the image's Top 10%.

CLIP ViT-L/14-336: 336/14 = 24 -> 24x24 = 576 patch tokens (+1 CLS at index 0).
Preprocessing matches LLaVA-1.5: expand2square(pad) then CLIPImageProcessor.

Usage (8-way sharding, ~80 s):
  for s in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$s python mme_outlier_probe.py \
      --clip_path <CLIP snapshot dir> --out /tmp/probe_$s.json \
      --shard_id $s --num_shards 8 --batch_size 16 --cos_thr 0.75 &
  done; wait
"""
import os, json, argparse, time
import torch
import torch.nn.functional as F
from PIL import Image


def expand2square(pil_img, background_color):
    w, h = pil_img.size
    if w == h:
        return pil_img
    elif w > h:
        res = Image.new(pil_img.mode, (w, w), background_color)
        res.paste(pil_img, (0, (w - h) // 2))
        return res
    else:
        res = Image.new(pil_img.mode, (h, h), background_color)
        res.paste(pil_img, ((h - w) // 2, 0))
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--norm_top_pct", type=float, default=0.01)   # high-norm Top 1% (when norm_thr<=0)
    ap.add_argument("--norm_thr", type=float, default=0.0)        # absolute L2 threshold (>0, e.g. 60)
    ap.add_argument("--cls_top_pct", type=float, default=0.10)    # CLS attn Top 10%
    ap.add_argument("--cos_thr", type=float, default=0.9)         # neighborhood similarity threshold
    args = ap.parse_args()

    from transformers import CLIPVisionModel, CLIPImageProcessor
    from datasets import load_dataset

    dev = "cuda:0"
    proc = CLIPImageProcessor.from_pretrained(args.clip_path)
    model = CLIPVisionModel.from_pretrained(args.clip_path, torch_dtype=torch.float16).to(dev).eval()
    bg = tuple(int(x * 255) for x in proc.image_mean)

    ds = load_dataset("lmms-lab/MME", split="test", cache_dir=os.environ.get("HF_DATASETS_CACHE"))
    n_total = len(ds)
    idxs = list(range(args.shard_id, n_total, args.num_shards))
    if args.limit > 0:
        idxs = idxs[:args.limit]

    grid = 24
    npatch = grid * grid          # 576
    k1 = max(1, round(npatch * args.norm_top_pct))   # 6
    k2 = max(1, round(npatch * args.cls_top_pct))    # 58

    acc = dict(n_images=0, n_patch_tokens=0,
               sum_high=0, sum_cos=0, sum_clstop=0, sum_outlier=0,
               sum_high_outlier=0, sum_high_cos=0, sum_high_clstop=0,
               k1=k1, k2=k2, npatch=npatch, cos_thr=args.cos_thr,
               norm_thr=args.norm_thr,
               high_mode=("norm_thr" if args.norm_thr > 0 else "top_pct"))

    t0 = time.time()
    B = args.batch_size
    for bstart in range(0, len(idxs), B):
        batch_idx = idxs[bstart:bstart + B]
        imgs = []
        for i in batch_idx:
            im = ds[i]["image"]
            if im.mode != "RGB":
                im = im.convert("RGB")
            imgs.append(expand2square(im, bg))
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, torch.float16)

        with torch.inference_mode():
            out = model(pix, output_hidden_states=True, output_attentions=True)
        emb = out.hidden_states[0][:, 1:, :].float()      # patch-embedding layer [b,576,C]
        outh = out.hidden_states[-1][:, 1:, :].float()    # vision-encoder output layer [b,576,C]
        attn = out.attentions[-1][:, :, 0, 1:].float().mean(dim=1)  # CLS->patch, head-mean [b,576]

        b, C = emb.shape[0], emb.shape[-1]

        # (1) output-layer L2 norm -> high-norm token
        norms = outh.norm(dim=-1)
        if args.norm_thr > 0:
            high_mask = norms > args.norm_thr             # absolute threshold (paper's tau=60)
        else:
            high_mask = torch.zeros_like(norms, dtype=torch.bool)
            high_mask.scatter_(1, norms.topk(k1, dim=1).indices, True)   # per-image Top-pct

        # (2) CLS attention -> per-image Top 10%
        clstop_mask = torch.zeros_like(attn, dtype=torch.bool)
        clstop_mask.scatter_(1, attn.topk(k2, dim=1).indices, True)

        # (3) patch-embedding layer 4-neighborhood mean cosine
        g = F.normalize(emb.reshape(b, grid, grid, C), dim=-1)
        sim_sum = torch.zeros(b, grid, grid, device=dev)
        cnt = torch.zeros(b, grid, grid, device=dev)
        sv = (g[:, 1:] * g[:, :-1]).sum(-1)
        sim_sum[:, 1:] += sv; cnt[:, 1:] += 1
        sim_sum[:, :-1] += sv; cnt[:, :-1] += 1
        sh = (g[:, :, 1:] * g[:, :, :-1]).sum(-1)
        sim_sum[:, :, 1:] += sh; cnt[:, :, 1:] += 1
        sim_sum[:, :, :-1] += sh; cnt[:, :, :-1] += 1
        neigh_sim = (sim_sum / cnt).reshape(b, npatch)
        cos_mask = neigh_sim > args.cos_thr

        outlier_mask = cos_mask & clstop_mask
        high_outlier = high_mask & outlier_mask

        acc["n_images"] += b
        acc["n_patch_tokens"] += b * npatch
        acc["sum_high"] += int(high_mask.sum())
        acc["sum_cos"] += int(cos_mask.sum())
        acc["sum_clstop"] += int(clstop_mask.sum())
        acc["sum_outlier"] += int(outlier_mask.sum())
        acc["sum_high_outlier"] += int(high_outlier.sum())
        acc["sum_high_cos"] += int((high_mask & cos_mask).sum())
        acc["sum_high_clstop"] += int((high_mask & clstop_mask).sum())

        if (bstart // B) % 20 == 0:
            done = bstart + b
            print(f"[shard {args.shard_id}] {done}/{len(idxs)}  "
                  f"{done / max(1e-9, time.time() - t0):.1f} img/s", flush=True)

    with open(args.out, "w") as f:
        json.dump(acc, f, indent=2)
    print(f"[shard {args.shard_id}] DONE n_images={acc['n_images']} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
