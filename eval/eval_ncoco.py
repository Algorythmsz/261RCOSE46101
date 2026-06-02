"""
eval_ncoco.py — Evaluate AR-C3 on Sammani's N-COCO benchmark.

N-COCO is a synthetic OOD negation benchmark from Sammani et al. (2026):
  - 200 images spanning 10 negated queries (uncommon scenes)
  - For each query: 10 positive images (satisfy the negation) + 10 distractor images
  - Recall@K = fraction of top-K retrieved images that are among the 10 positives
  - Sammani Table 4 reports R@1, R@2, R@3

This script uses ground-truth based evaluation (no MLLM judge needed) because the
benchmark has labeled positive/distractor splits.

Usage:
    python eval_ncoco.py \\
        --method arc3_routed \\
        --backbone ViT-B-32 \\
        --adapter_ckpt /path/to/adapter_state.pt \\
        --ncoco_dir /path/to/N-COCO/ \\
        --output_json results/ncoco_arc3_routed.json

Dataset structure (mrTzou/N-COCO on HuggingFace):
  /path/to/N-COCO/
    queries.json                  # list of {query: str, positives: [filenames], distractors: [filenames]}
    images/                       # all 200 images here
       q1_positive_01.jpg
       q1_distractor_01.jpg
       ...

If the actual HF dataset has a different schema, update load_ncoco() below.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import open_clip
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nero_clip import TextAdapter, is_negated


def compute_text_embedding(method, baseline_z, adapter, caption):
    if method == "clip":
        return baseline_z
    elif method == "arc3_routed":
        if is_negated(caption):
            return adapter(baseline_z)
        return baseline_z
    else:
        raise ValueError(f"Unknown method: {method}")


# -----------------------------------------------------------------------------
# N-COCO loader
# -----------------------------------------------------------------------------

def load_ncoco_from_local(ncoco_dir):
    """
    Returns (queries, image_root), where each query is
        {"query": str, "positives": [rel_path, ...], "distractors": [rel_path, ...]}
    and each rel_path is relative to image_root.

    Accepts the HuggingFace N-COCO layout (metadata.csv plus
    <query>/positive|distractor/, optionally nested one level as N-COCO/N-COCO/),
    or a flat queries.json + images/ directory.
    """
    root = ncoco_dir
    if not (os.path.exists(os.path.join(root, "metadata.csv"))
            or os.path.exists(os.path.join(root, "queries.json"))) \
            and os.path.isdir(os.path.join(root, "N-COCO")):
        root = os.path.join(root, "N-COCO")

    # (2) Flat queries.json + images/
    queries_path = os.path.join(root, "queries.json")
    if os.path.exists(queries_path):
        with open(queries_path) as f:
            queries = json.load(f)
        print(f"  loaded {len(queries)} queries from {queries_path}")
        return queries, os.path.join(root, "images")

    # (1) Native layout via metadata.csv (file_name, query, label)
    meta_path = os.path.join(root, "metadata.csv")
    if os.path.exists(meta_path):
        by_query = {}
        with open(meta_path, newline="") as f:
            for r in csv.DictReader(f):
                q = by_query.setdefault(
                    r["query"],
                    {"query": r["query"], "positives": [], "distractors": []})
                if r["label"] == "positive":
                    q["positives"].append(r["file_name"])
                elif r["label"] == "distractor":
                    q["distractors"].append(r["file_name"])
        queries = [q for q in by_query.values() if q["positives"] and q["distractors"]]
        print(f"  loaded {len(queries)} queries from {meta_path}")
        return queries, root

    # (1b) Native layout without metadata.csv — walk per-query positive/distractor dirs.
    query_dirs = [d for d in sorted(os.listdir(root))
                  if os.path.isdir(os.path.join(root, d, "positive"))
                  and os.path.isdir(os.path.join(root, d, "distractor"))]
    if query_dirs:
        queries = []
        for q in query_dirs:
            pos = sorted(os.listdir(os.path.join(root, q, "positive")))
            dist = sorted(os.listdir(os.path.join(root, q, "distractor")))
            queries.append({
                "query": q,
                "positives": [os.path.join(q, "positive", fn) for fn in pos],
                "distractors": [os.path.join(q, "distractor", fn) for fn in dist],
            })
        print(f"  loaded {len(queries)} queries by directory walk from {root}")
        return queries, root

    return None


# -----------------------------------------------------------------------------
# Recall@K
# -----------------------------------------------------------------------------

def recall_at_k(retrieved_indices, positive_indices, k):
    """
    Did at least one of the top-k retrieved indices appear in positive_indices?
    """
    top_k_retrieved = set(retrieved_indices[:k])
    return len(top_k_retrieved & set(positive_indices)) > 0


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True,
                        choices=["clip", "arc3_routed"])
    parser.add_argument("--backbone", default="ViT-B-32",
                        choices=["ViT-B-32", "ViT-B-16", "ViT-L-14"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--adapter_ckpt", required=False)
    parser.add_argument("--ncoco_dir", required=True,
                        help="Local N-COCO dir. Accepts the native Sammani/HF layout "
                             "(metadata.csv + <query>/positive|distractor/), including the "
                             "double-nested N-COCO/N-COCO/, or a flat queries.json + images/.")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    # Load N-COCO
    loaded = load_ncoco_from_local(args.ncoco_dir)
    if loaded is None:
        raise RuntimeError(
            f"Cannot load N-COCO from --ncoco_dir={args.ncoco_dir!r}.\n"
            "Expected one of:\n"
            "  (a) native Sammani/HF layout: metadata.csv + <query>/positive|distractor/ "
            "(e.g. `git clone https://huggingface.co/datasets/mrTzou/N-COCO`), OR\n"
            "  (b) flat layout: queries.json + images/.\n"
            "Point --ncoco_dir at the directory that directly contains metadata.csv "
            "(or its parent — the nested N-COCO/N-COCO/ form is handled automatically)."
        )
    queries, image_dir = loaded

    # Load CLIP
    print(f"Loading CLIP {args.backbone}...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.backbone, pretrained="openai", force_quick_gelu=True
    )
    tokenizer = open_clip.get_tokenizer(args.backbone)
    model = model.to(args.device).eval()
    dim = model.text_projection.shape[1]

    # Load adapter
    adapter = None
    if args.method == "arc3_routed":
        if args.adapter_ckpt is None:
            raise ValueError("--adapter_ckpt is required for arc3_routed")
        ckpt = torch.load(args.adapter_ckpt, map_location=args.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state, ckpt_dim, ckpt_rank = ckpt["state_dict"], ckpt.get("dim", dim), ckpt.get("rank", args.rank)
        elif isinstance(ckpt, dict) and "adapter_state" in ckpt:
            state, ckpt_dim, ckpt_rank = ckpt["adapter_state"], dim, args.rank
        else:
            state, ckpt_dim, ckpt_rank = ckpt, dim, args.rank
        adapter = TextAdapter(ckpt_dim, rank=ckpt_rank).to(args.device).eval()
        adapter.load_state_dict(state)
        print(f"  loaded adapter from {args.adapter_ckpt} (dim={ckpt_dim}, rank={ckpt_rank})")

    # -------------------------------------------------------------------------
    # Per-query retrieval — for N-COCO, image pool = 20 images (10 pos + 10 dist)
    # -------------------------------------------------------------------------
    per_query = []
    r1_count = r2_count = r3_count = 0

    for q in tqdm(queries, desc="Queries"):
        query = q["query"]
        positives = q["positives"]
        distractors = q["distractors"]
        pool = positives + distractors  # 20 images total
        n_pos = len(positives)

        # Encode all 20 images
        imgs = []
        for fn in pool:
            img = Image.open(os.path.join(image_dir, fn)).convert("RGB")
            imgs.append(preprocess(img))
        batch = torch.stack(imgs).to(args.device)
        with torch.no_grad():
            img_f = F.normalize(model.encode_image(batch), dim=-1)  # (20, d)

        # Encode text
        with torch.no_grad():
            tokens = tokenizer([query]).to(args.device)
            base_z = model.encode_text(tokens)
            final_z = compute_text_embedding(args.method, base_z, adapter, query)
            txt_f = F.normalize(final_z, dim=-1)

        # Rank
        sims = (txt_f @ img_f.T).squeeze(0).cpu()  # (20,)
        ranking = torch.argsort(sims, descending=True).tolist()
        positive_indices = list(range(n_pos))  # 0..9 are positives

        rec1 = recall_at_k(ranking, positive_indices, 1)
        rec2 = recall_at_k(ranking, positive_indices, 2)
        rec3 = recall_at_k(ranking, positive_indices, 3)
        rec5 = recall_at_k(ranking, positive_indices, 5)

        per_query.append({
            "query": query,
            "ranking": ranking,
            "positive_indices": positive_indices,
            "R@1": int(rec1), "R@2": int(rec2), "R@3": int(rec3), "R@5": int(rec5),
            "router_fired": (args.method == "arc3_routed") and is_negated(query),
        })

        if rec1: r1_count += 1
        if rec2: r2_count += 1
        if rec3: r3_count += 1

    metrics = {
        "n_queries": len(queries),
        "R@1": r1_count / len(queries),
        "R@2": r2_count / len(queries),
        "R@3": r3_count / len(queries),
    }

    payload = {
        "method": args.method,
        "backbone": args.backbone,
        "metrics": metrics,
        "per_query": per_query,
    }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== N-COCO Results ===")
    print(f"  Method:   {args.method}")
    print(f"  Backbone: {args.backbone}")
    print(f"  R@1 = {metrics['R@1']:.3f}")
    print(f"  R@2 = {metrics['R@2']:.3f}")
    print(f"  R@3 = {metrics['R@3']:.3f}")
    print(f"\nSaved to {args.output_json}")


if __name__ == "__main__":
    main()
