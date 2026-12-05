<div align="center">

# SinkPruner

**Sink-Free Visual Token Pruning for Multimodal Large Language Models**

*Findings of EMNLP 2026*

[![Paper](https://img.shields.io/badge/📖_Paper-ACL_Anthology-2f6f9f)](https://aclanthology.org/2026.findings-emnlp.657/)
[![License](https://img.shields.io/badge/📄_License-Apache_2.0-green)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab)](requirements.txt)

</div>

<img src="assets/pipeline.png" width="100%" alt="Overview of the SinkPruner framework">

---

## Overview

Multimodal LLMs spend most of their inference budget on visual tokens: LLaVA-1.5 feeds 576 tokens
per image, LLaVA-NeXT over 2,880. Existing pruning methods rank tokens by attention and implicitly
assume that *high attention ⇔ high information*. SinkPruner shows this assumption fails: a small
group of **high-norm outlier tokens** absorbs attention while being both spatially and feature-wise
redundant, so attention-based pruning wastes its budget on them and starves genuinely informative
low-norm tokens.

SinkPruner is a **training-free, coarse-to-fine** framework that fixes the input to the attention
mechanism rather than the ranking heuristic:

| Stage | Where | What it does |
| :-- | :-- | :-- |
| **① Visual Sanitizer** | CLIP vision tower | Isolate the top-ρ (ρ = 1%) patch tokens by ℓ2 norm, average-pool them into a single **sink token**, then pick the remaining budget by CLS attention (salience) plus a similarity-deduplication pass (diversity). |
| **② Text-Guided Pruner** | LLM decoder layers 2 / 6 / 15 | Accumulate text→vision attention over the purified sequence and keep only the top-K tokens aligned with the query. |

Because the outliers are removed upstream, the decoder's attention is no longer sunk, and stage ②
ranks tokens far more confidently. Both stages are inference-time only — no retraining, no
calibration, no per-model thresholds (ρ is a *relative* rank, so it transfers across encoders).

### Why high-norm tokens are the problem

The outliers are easy to detect: they are precisely the tokens with abnormally large feature norms,
and they sit at the very top of the attention ranking despite covering background regions.

<img src="assets/high_norm_tokens.png" width="92%" alt="Characterizing high-norm tokens">

They are also redundant, in both feature and spatial space — unlike low-norm tokens, which stay
diverse and carry the semantic detail.

<img src="assets/feature_redundancy.png" width="86%" alt="Feature redundancy analysis">

That combination is what makes attention-based pruning fail, and what the visual sanitizer removes.

## Results

<img src="assets/teaser.png" width="76%" alt="SinkPruner performance overview">

LLaVA-1.5-7B, average retention over 7 image benchmarks (GQA, MMB, MMB-CN, MME, POPE, SQA, VQA<sub>Text</sub>):

| Retained tokens | Pruning ratio | FastV | VisionZip | VisPruner | **SinkPruner** |
| :--: | :--: | :--: | :--: | :--: | :--: |
| 64 | 88.9% | 74.1 | 93.2 | — | **96.5** |
| 32 | 94.4% | 57.5 | 85.2 | 87.2 | **91.2** |

LLaVA-NeXT-7B (≈2,880 → 320 / 160 tokens): **94.2%** and **92.2%** retention, versus 88.7% / 80.5%
for VisionZip. The visual sanitizer is also plug-and-play: bolting it onto VisionZip lifts MMB from
60.1 → 61.4 at 64 tokens. Full tables, ablations, and the efficiency analysis are in the paper.

## Repository layout

```
llava/
├── model/language_model/
│   ├── score.py                  ★ Budget tables + attention-based token selection
│   ├── modelling_pruned_llama.py ★ Decoder that materializes text→vision attention and prunes
│   └── pruned_llava_llama.py     Model class registered as LlavaLlamaDynamicForCausalLM
└── vision/
    ├── clip_encoder.py           ★ Visual Sanitizer: high-norm masking, sink pooling, selection
    └── prune.py                  apply_vision_pruning(model, dominant, contextual) entry point
lmms_eval_integration/
├── sinkpruner.py                 lmms-eval model wrapper (registered as "sinkpruner")
├── install.py                    Idempotent patcher that installs the wrapper into lmms-eval
└── tasks/                        Task definitions missing from the lmms-eval 0.2.0 release
sinkpruner_fastv.py               FastV baseline (for controlled comparison)
scripts/lmms_eval/                Evaluation entry points
```

Files marked ★ implement the method; everything else is LLaVA plumbing.

## Installation

Requires a CUDA GPU (A800/A100-class for the paper's numbers) and Python 3.10.

```bash
git clone https://github.com/Quibbler6/Sinkpruner.git
cd Sinkpruner

conda create -n sinkpruner python=3.10 -y
conda activate sinkpruner
pip install -e .                            # installs the llava package
pip install -r requirements.txt             # torch 2.1.2 / transformers 4.37.2 / lmms-eval 0.2.0
pip install "datasets==3.6.0"               # required upgrade over lmms-eval's 2.16.1 pin
python lmms_eval_integration/install.py     # registers the wrapper + eval patches
```

`install.py` is idempotent. It copies the model wrapper into `site-packages/lmms_eval/models/`,
registers it, and applies a handful of compatibility patches (anonymous HF token fallback, a
deterministic offline `exact_match`, MMBench fail-fast, TextVQA OCR prompt). Verify with:

```bash
python -c "from lmms_eval.models import sinkpruner; print('ok')"
```

## Model weights

Use the **original** `liuhaotian` checkpoints — the `*-hf` conversions on the Hub are **not**
compatible, because SinkPruner needs the plain `LlavaLlamaDynamicForCausalLM` state dict.

| Model | Source | Default path |
| :-- | :-- | :-- |
| LLaVA-1.5-7B | [`liuhaotian/llava-v1.5-7b`](https://huggingface.co/liuhaotian/llava-v1.5-7b) | `data/models/llava-v1.5-7b` |
| LLaVA-NeXT-7B | [`liuhaotian/llava-v1.6-vicuna-7b`](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b) | `data/models/llava-v1.6-vicuna-7b` |
| CLIP ViT-L/14-336 (shared) | [`openai/clip-vit-large-patch14-336`](https://huggingface.co/openai/clip-vit-large-patch14-336) | HF cache |

Override the paths with `MODEL_LLAVA15` / `MODEL_LLAVA_NEXT` / `SINKPRUNER_DATA`. The eval scripts
run offline by default and point `HF_HOME` at `$SINKPRUNER_DATA/datasets`, so pre-populate the CLIP
tower *into that cache*:

```bash
export HF_HOME="$PWD/data/datasets"
huggingface-cli download openai/clip-vit-large-patch14-336
```

## Quick start

`RETAIN_TOKN` is the per-layer average number of visual tokens kept by the LLM decoder. Setting it
to the full token count (576 for LLaVA-1.5, 2,880 for NeXT) switches pruning off and gives the
upper bound.

```bash
# LLaVA-1.5-7B: 94.4% pruning, then the no-pruning baseline
RETAIN_TOKN=32  bash scripts/lmms_eval/llava15/pope.sh
RETAIN_TOKN=576 bash scripts/lmms_eval/llava15/pope.sh

# LLaVA-NeXT-7B: ≈94.4% pruning, then the no-pruning baseline
RETAIN_TOKN=160  bash scripts/lmms_eval/llavanext/pope.sh
RETAIN_TOKN=2880 bash scripts/lmms_eval/llavanext/pope.sh
```

Each per-task script evaluates one benchmark: `gqa`, `mmbench_en`, `mmbench_cn`, `mme`, `pope`,
`sqa`, `textvqa` (and `gqa` / `pope` / `textvqa` for NeXT). Common environment overrides:

```bash
NGPU=1 PORT=12920 MODEL_LLAVA15=/path/to/llava-v1.5-7b bash scripts/lmms_eval/llava15/pope.sh
```

### Reproducing the paper tables

The sweep scripts run every config in sequence and log to `$SINKPRUNER_DATA/sinkpruner_logs/`:

| Command | Reproduces |
| :-- | :-- |
| `bash scripts/lmms_eval/run_table1.sh` | Table 1 (LLaVA-1.5-7B, 7 benchmarks × 3 budgets) |
| `bash scripts/lmms_eval/run_table15.sh` | Table 15 (LLaVA-NeXT-7B, 3 benchmarks × 3 budgets) |
| `bash scripts/lmms_eval/run_main.sh` | Main sweep including the 192 / 128 budgets |
| `bash scripts/lmms_eval/run_method_cmp.sh` | VisionZip / FastV / SinkPruner at matched budgets |
| `bash scripts/lmms_eval/run_ablation_layers.sh` | Prune-layer position, iso-compute (Appendix G) |
| `bash scripts/lmms_eval/run_ablation_pools.sh` | Salience:diversity split (Appendix G) |

Smoke-test any sweep on one GPU with a few samples before committing to the full run:

```bash
bash scripts/lmms_eval/run_table1.sh "" 1 12888 4   # 4 samples per task
```

Aggregate the results into a paper-style table:

```bash
python scripts/lmms_eval/collect_results.py --sweep_dir <sweep_root> --preset main
```

## Configuration

All switches are **environment variables read at import time**, so they must be exported before
Python starts — the launch scripts handle this.

| Variable | Default in launch scripts | Meaning |
| :-- | :-- | :-- |
| `RETAIN_TOKN` | `32` (1.5) / `320` (NeXT) | Per-layer average visual-token budget. LLaVA-1.5: 576 / 192 / 128 / 64 / 32. NeXT: 2880 / 320 / 160. |
| `VERSION` | `3_2` | Vision-side algorithm. `3_2` = SinkPruner; `2_0` = original VisionZip (baselines only). |
| `PRUNE_METHOD` | `sinkpruner` | `sinkpruner` \| `visionzip` \| `fastv` \| `none`. |
| `HIGH_NORM_PCT` | `0.01` | ρ, the fraction of tokens treated as high-norm outliers. |
| `PRUNE_LOC` | `2,6,15` | LLM layers where the text-guided pruner fires. |
| `SPARSE_TOKENS` | from budget table | Per-stage retain counts, overriding `RETAIN_TOKN`'s schedule. |
| `VZ_DOMINANT` / `VZ_CONTEXTUAL` | budget-dependent | Direct control of the salience / diversity pool sizes. |
| `FASTV_KEEP` / `FASTV_LAYER` | — | FastV baseline: kept tokens and pruning layer. |

To add a budget outside the tables above, extend `sparse_token_dict` in
`llava/model/language_model/score.py` and the `_apply_visionzip` mapping in
`lmms_eval_integration/sinkpruner.py`.

## Citation

```bibtex
@inproceedings{li-etal-2026-sinkpruner,
    title = "{S}ink{P}runer: Sink-Free Visual Token Pruning for Multimodal Large Language Models",
    author = "Li, Shiyu  and
      Hu, Zi-Yuan  and
      Huang, Shijia  and
      Li, Yanyang  and
      Zhong, Yiwu  and
      Wang, Liwei",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.657/",
    doi = "10.18653/2026.findings-emnlp.657",
    pages = "13776--13799",
    ISBN = "979-8-89176-462-0"
}
```

## Acknowledgements

Built on [LLaVA](https://github.com/haotian-liu/LLaVA) and
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). The pruning baselines used for
comparison (FastV, VisionZip, SparseVLM, VisPruner) are reimplemented in this repository.
We thank the authors of all of these works.
