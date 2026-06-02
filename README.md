# NeRo-CLIP: Negation-Routed adapter for frozen CLIP

A rank-8 residual adapter (8,192 trainable parameters) at the final-EOS text embedding of a frozen CLIP backbone, applied only when an 11-marker regex router detects an explicit negation marker. Trained with a joint MCQ + retrieval objective on NegBench.

This is the minimum-reproduction package for the paper.

## Method

```
caption c ──► frozen CLIP text encoder ──► z (EOS embedding)
                                            │
            ┌──────────── regex router ϕ(c) ─┘
            │
   ϕ(c)=0   │   ϕ(c)=1
   z out    │   g_θ(z) = z + W_up · tanh(W_down · z)
```

When the router detects an explicit negation marker the adapter output `g_θ(z)` is used; otherwise the original CLIP embedding is left unchanged. Training uses a convex mixture of an MCQ contrastive loss and an in-batch retrieval InfoNCE loss:

```
L = λ · L_MCQ + (1 − λ) · L_retrieval
```

We sweep λ ∈ {0, 0.25, 0.5, 0.75, 1} and report λ = 0.75 as the recommended setting.

---

# Reproduce — step by step

Each step shows the command, the **expected output**, and a **✓ check** so you can confirm you are on track before moving on. All `python` commands run via `uv run` (the synced environment); without uv, activate a venv and drop the `uv run` prefix.

> Small deviations (±1 pp) across hardware are normal.

## 0. Hardware

A single dedicated GPU with **≥24 GB VRAM** (the judge needs ~16.5 GB), **CUDA 12.x**, driver ≥550, and **≥60 GB free disk**. The pinned cu128 wheels cover RTX 5090 (sm_120) / H100 (sm_90) / A100 / L4.

## 1. Install (~3 min)

```bash
# install uv if needed:
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env

git clone https://github.com/Algorythmsz/261RCOSE46101.git && cd 261RCOSE46101
uv sync                  # Python 3.13 + pinned deps from pyproject.toml / uv.lock
```

**✓ check** — GPU is visible:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
```
2.9.1+cu128 True NVIDIA GeForce RTX 5090
```
`cuda` must be `True`. (Don't have uv? `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then run commands without `uv run`.)

## 2. Data (~15–30 min, network-dependent)

```bash
bash scripts/download_data.sh
```
Downloads COCO **val2017** (~0.8 GB) + **captions** + **val2014** (~6.2 GB), **SimpleNeg**, and **N-COCO**. The two NegBench CSVs are **already in the repo** (`data/`), so no Google-Drive download is needed (see *Notes*).

**✓ check** — expected contents/counts:

```bash
ls data/val2017 | wc -l        # 5000
ls data/val2014 | wc -l        # 40504
wc -l data/COCO_val_mcq_llama3.1_rephrased.csv   # 5915  (5914 rows + header)
python3 -c "import json; print(len(json.load(open('data/simpleneg.json'))))"   # 900
ls data/N-COCO/N-COCO/metadata.csv data/captions_val2017.json
```
All present → ready to train.

## 3. Train (~15–25 min) → paper Table 1: MCQ-Neg, Retrieval-Neg

```bash
uv run python train.py \
    --mcq-csv data/COCO_val_mcq_llama3.1_rephrased.csv \
    --ret-csv data/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv \
    --image-dir data/val2017 \
    --out checkpoints/nero_lam0.75.pt
```
Defaults: CLIP ViT-B/32 (OpenAI, frozen), λ=0.75, r=8, AdamW lr=1e-3, batch 128, τ=50, seed 42, 30 epochs (patience 5).

**Expected output** (numbers ≈, ±1 pp):
```
[2/4] Splitting NegBench CSVs...
  MCQ: 4139 train_full, 1775 test
    -> 3726 train, 413 val
  Retrieval: 20010 train pairs, 5004 test pairs / 1000 test images
[4/4] Training rank-8 adapter
  (each epoch prints loss and validation MCQ accuracy; the best epoch is
   checkpointed and training early-stops, typically within ~15 epochs)
[done] Final test evaluation...
  MCQ-Neg test:           54.70
  Retrieval-Neg test R@1: 50.08
```
**✓ check** — the splits read **4139/1775** and **20010 / 5004 pairs / 1000 images**; final **MCQ-Neg ≈ 54.7** and **Retrieval-Neg R@1 ≈ 50.1**. Writes `checkpoints/nero_lam0.75.pt` (+ `.history.json`).

<details><summary>λ sweep (full paper Table 1 — optional, 5× train)</summary>

```bash
for L in 0.0 0.25 0.5 0.75 1.0; do
    uv run python train.py --lam $L \
        --mcq-csv data/COCO_val_mcq_llama3.1_rephrased.csv \
        --ret-csv data/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv \
        --image-dir data/val2017 --out checkpoints/nero_lam${L}.pt
done
```
</details>

## 4. COCO val2017 retention (~3 min) → paper Table 2

```bash
uv run python eval/eval_coco_retention.py \
    --ckpt checkpoints/nero_lam0.75.pt \
    --image-dir data/val2017 \
    --captions-json data/captions_val2017.json \
    --out results/coco_retention.json
```
**Expected output** (the script also prints R@5/R@10):
```
  router would fire on 260 / 25000 (1.04%) COCO captions
Method      R@1
clip       30.36
routed     30.37
```
**✓ check** — router fires on **1.04%**; **CLIP R@1 ≈ 30.36** and **routed ≈ 30.37** (Δ ≈ 0 → routing preserves general retrieval).

## 5. N-COCO (~1 min) → paper Table 1, N-COCO column

```bash
uv run python eval/eval_ncoco.py --method arc3_routed --backbone ViT-B-32 \
    --adapter_ckpt checkpoints/nero_lam0.75.pt --ncoco_dir data/N-COCO \
    --output_json results/ncoco_nero.json
uv run python eval/eval_ncoco.py --method clip --backbone ViT-B-32 \
    --ncoco_dir data/N-COCO --output_json results/ncoco_clip.json
```
**Expected output** (per run):
```
=== N-COCO Results ===
  R@1 = 0.600
```
**✓ check** — 10 queries loaded; **NeRo R@1 ≈ 0.6**, **CLIP R@1 ≈ 0.5** (NeRo beats CLIP by ≈ +0.1; absolute value can shift ±0.1 since there are only 10 queries).

## 6. SimpleNeg retrieval (~10–15 min)

```bash
uv run python eval/eval_simpleneg.py --method arc3_routed --backbone ViT-B-32 \
    --adapter_ckpt checkpoints/nero_lam0.75.pt --simpleneg_json data/simpleneg.json \
    --image_dir data/val2014 --output_json results/simpleneg_nero.json
# baseline (no adapter):
uv run python eval/eval_simpleneg.py --method clip --backbone ViT-B-32 \
    --simpleneg_json data/simpleneg.json --image_dir data/val2014 \
    --output_json results/simpleneg_clip.json
```
**Expected output:**
```
SimpleNeg: 900 queries loaded.
Image pool size: 25000 (target 25000)
...
Done. Retrieval results saved to results/simpleneg_nero.json
```
**✓ check** — **900 queries**, pool **25000**; for `arc3_routed` the printed `router_fire_rate` reflects that most SimpleNeg queries contain an explicit negation marker. Produces top-5 image filenames per query (scored next).

## 7. MLLM judge → paper Table 1, SimpleNeg Top-1 (longest step)

```bash
# sanity first (50 queries; downloads Qwen3-VL-8B ~16.5 GB on first run):
uv run python eval/mllm_judge.py --retrieval_json results/simpleneg_nero.json \
    --image_dir data/val2014 --judge qwen3vl_8b --n_queries 50 \
    --output_json results/_judge_sanity.json
# full run (all 900 queries):
uv run python eval/mllm_judge.py --retrieval_json results/simpleneg_nero.json \
    --image_dir data/val2014 --judge qwen3vl_8b \
    --output_json results/simpleneg_nero_judged.json
```
**Expected output:**
```
Loading judge: Qwen/Qwen3-VL-8B-Instruct (bfloat16, max_pixels=200704)
=== Results ===
  Retrieval         Top-1=...  Avg-5=...  Top-5=...
  Retr+Negation    Top-1=49.7  ...
```
**✓ check** — the judge loads and emits yes/no; on the full 900-query run **Retr+Negation Top-1 ≈ 49.7** (NeRo) / **≈ 45.6** (CLIP baseline, rerun with `results/simpleneg_clip.json`).

---

## Expected numbers (ViT-B/32, seed 42)

Paper Table 1 — negation benchmarks (higher is better):

| Method                           | MCQ-Neg  | Retrieval-Neg R@1 | SimpleNeg Top-1 | N-COCO R@1 |
|----------------------------------|---------:|------------------:|----------------:|-----------:|
| CLIP                             |    39.66 |             44.66 |            45.6 |       0.50 |
| ConCLIP                          |    25.07 |             44.86 |            31.8 |       0.70 |
| NegCLIP                          |    26.40 |         **60.77** |            47.8 |       0.20 |
| CLIP-CC12M                       |    55.13 |             49.58 |        **55.3** |       0.40 |
| Layerwise steering (Sammani)     |    41.60 |             36.17 |            52.6 |   **0.80** |
| NeRo-CLIP, λ=0.0                 |    37.80 |             49.06 |            49.2 |       0.60 |
| NeRo-CLIP, λ=0.25                |    42.08 |             51.66 |            48.9 |       0.60 |
| NeRo-CLIP, λ=0.5                 |    42.82 |             50.80 |            49.6 |       0.60 |
| **NeRo-CLIP, λ=0.75 (recommended)** | **54.70** |         50.08 |            49.7 |       0.60 |
| NeRo-CLIP, λ=1.0                 |    56.85 |             25.68 |            44.4 |       0.50 |

Paper Table 2 — COCO val2017 retention (text-to-image R@1, higher is better):

| Method                           | COCO R@1 | Δ vs. CLIP |
|----------------------------------|---------:|-----------:|
| CLIP (baseline)                  |    30.36 |          — |
| Layerwise steering (Sammani)     |    26.06 |      −4.30 |
| NeRo-CLIP (λ=0.75)               |    30.37 |      +0.01 |

Baseline rows (CLIP / ConCLIP / NegCLIP / CLIP-CC12M / Layerwise) are taken from their sources; this package trains and evaluates only the NeRo-CLIP adapter.

## Notes

- **NegBench CSVs** — the two evaluation CSVs (~4 MB total) are vendored under `data/` for a deterministic, offline-friendly setup. NegBench distributes them inside a single Google-Drive folder that also bundles large fine-tuned checkpoints, so fetching it with `gdown --folder` is slow and rate-limit-prone; only these two small CSVs are needed here. To re-fetch the originals from source: `uv run --no-project --with gdown gdown --folder 1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB -O data/_negbench_raw`, then copy `COCO_val_mcq_llama3.1_rephrased.csv` and `COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv` into `data/`.
- **Data sources** — `simpleneg.json` from [fawazsammani/negation-steering](https://github.com/fawazsammani/negation-steering); N-COCO from [`mrTzou/N-COCO`](https://huggingface.co/datasets/mrTzou/N-COCO); COCO from the official COCO site.
- **N-COCO layout** — `eval/eval_ncoco.py` reads the native layout (`metadata.csv` + `<query>/positive|distractor/`, including the double-nested `data/N-COCO/N-COCO/` form); a flat `queries.json` + `images/` is also accepted.
- **Judge** — `--max_pixels` caps the image resolution fed to Qwen3-VL, and `--n_queries N` runs a subset; scoring all 900 queries × 5 images is the longest step.
- **Aggregating tables** — `eval/build_comparison_tables.py` groups results by filenames like `simpleneg_<method>_<backbone>_judged_<judge>.json` and `ncoco_<method>_<backbone>.json`; rename the single-run outputs to match before aggregating.

## Repository layout

```
261RCOSE46101/
├── nero_clip/                  # core package
│   ├── adapter.py              # TextAdapter (rank-r residual)
│   ├── router.py               # 11-marker regex
│   ├── data.py                 # NegBench loaders + pre-encoding
│   ├── losses.py               # 4-way MCQ + symmetric InfoNCE
│   └── inference.py            # evaluation under per-caption routing
├── eval/
│   ├── eval_coco_retention.py  # step 4 — paper Table 2
│   ├── eval_simpleneg.py       # step 6 — paper Table 1, SimpleNeg
│   ├── eval_ncoco.py           # step 5 — paper Table 1, N-COCO
│   ├── mllm_judge.py           # step 7 — Qwen3-VL judge
│   └── build_comparison_tables.py
├── train.py                    # step 3 — joint-loss training
├── scripts/download_data.sh    # step 2 — dataset download
├── data/                       # the two NegBench CSVs ship here; rest is downloaded
├── pyproject.toml / uv.lock    # pinned environment (`uv sync`)
├── requirements.txt            # pip mirror of the pinned environment
├── LICENSE
└── README.md
```

## Citation

```bibtex
@misc{nero-clip-2026,
  title  = {NeRo-CLIP: Negation-Routed adapter for frozen CLIP},
  author = {Lee, Dasol and Kwak, Jaehyun and Park, Seungwon},
  year   = {2026},
  note   = {Korea University COSE461 Final Project}
}
```

## License

MIT.
