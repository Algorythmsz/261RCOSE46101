"""
eval_simpleneg.py — Evaluate AR-C3 on Sammani's SimpleNeg benchmark.

This script reproduces Sammani et al. (2026) Table 3 protocol with AR-C3 added:
- Image pool: 25K images from COCO 2014 val (Sammani's setup)
- 900 SimpleNeg negated text queries
- For each query: retrieve top-5 images, then ask MLLM-as-judge two questions:
    (qr) "Is the retrieved image contextually correct?"  (ground-truth: yes)
    (qn) "Is the negated object present in the image?"  (ground-truth: no)
- Metrics: Top-1, Avg-5, Top-5 for both "Retrieval only" and "Retrieval+Negation"

Usage:
    python eval_simpleneg.py \\
        --method arc3_routed \\
        --backbone ViT-B-32 \\
        --adapter_ckpt /path/to/adapter_state.pt \\
        --simpleneg_json /path/to/simpleneg.json \\
        --image_dir /path/to/coco_val2014/ \\
        --judge qwen3vl_8b \\
        --output_json results/simpleneg_arc3_routed.json

The judge step is separate (see mllm_judge.py) so you can re-run with different judges
on the same retrieval results without re-running CLIP forward passes.
"""

import argparse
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


# -----------------------------------------------------------------------------
# Method application: how to compute text embedding under each method
# -----------------------------------------------------------------------------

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
# Image embedding cache
# -----------------------------------------------------------------------------

def build_image_pool_embeddings(image_dir, image_files, model, preprocess, device, batch_size=64):
    """
    Encode all images in image_files (relative to image_dir) using CLIP image encoder.
    Returns (N, d) tensor of L2-normalized image embeddings.
    """
    embeds = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(image_files), batch_size), desc="Encoding images"):
            batch_files = image_files[i:i + batch_size]
            imgs = []
            for fn in batch_files:
                img = Image.open(os.path.join(image_dir, fn)).convert("RGB")
                imgs.append(preprocess(img))
            batch = torch.stack(imgs).to(device)
            f = model.encode_image(batch)
            f = F.normalize(f, dim=-1)
            embeds.append(f.cpu())
    return torch.cat(embeds, dim=0)


# -----------------------------------------------------------------------------
# Retrieval
# -----------------------------------------------------------------------------

def retrieve_top_k(text_embed, image_embeds_norm, k=5):
    """
    text_embed:        (1, d) — L2-normalize first
    image_embeds_norm: (N, d) already L2-normalized
    Returns: top-k image indices and their cosine sims, both (k,)
    """
    text_norm = F.normalize(text_embed, dim=-1)
    sims = (text_norm @ image_embeds_norm.T).squeeze(0)  # (N,)
    topk = torch.topk(sims, k=k)
    return topk.indices.tolist(), topk.values.tolist()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True,
                        choices=["clip", "arc3_routed"],
                        help="Which method to evaluate.")
    parser.add_argument("--backbone", default="ViT-B-32",
                        choices=["ViT-B-32", "ViT-B-16", "ViT-L-14"])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--adapter_ckpt", required=False,
                        help="Path to adapter_state.pt; required for arc3_routed.")
    parser.add_argument("--simpleneg_json", required=True,
                        help="Path to simpleneg.json (Sammani GitHub).")
    parser.add_argument("--image_dir", required=True,
                        help="Path to COCO val2014 image directory.")
    parser.add_argument("--n_images", type=int, default=25000,
                        help="Image pool size (Sammani uses 25K).")
    parser.add_argument("--output_json", required=True,
                        help="Output JSON path for retrieval results.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load CLIP
    # -------------------------------------------------------------------------
    print(f"Loading CLIP {args.backbone} (open_clip OpenAI weights, force_quick_gelu)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.backbone, pretrained="openai", force_quick_gelu=True
    )
    tokenizer = open_clip.get_tokenizer(args.backbone)
    model = model.to(args.device).eval()
    dim = model.text_projection.shape[1]
    print(f"  text/image embedding dim = {dim}")

    # -------------------------------------------------------------------------
    # Load AR-C3 adapter if needed
    # -------------------------------------------------------------------------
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
    # Load SimpleNeg
    # -------------------------------------------------------------------------
    with open(args.simpleneg_json) as f:
        simpleneg = json.load(f)
    print(f"SimpleNeg: {len(simpleneg)} queries loaded.")
    # Sanity check: first entry should be [query, qn, qr]
    print(f"  example: {simpleneg[0]}")

    # -------------------------------------------------------------------------
    # Build image pool
    # -------------------------------------------------------------------------
    image_files = sorted([f for f in os.listdir(args.image_dir)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    if len(image_files) > args.n_images:
        # Take the first n_images deterministically (sorted)
        image_files = image_files[:args.n_images]
    print(f"Image pool size: {len(image_files)} (target {args.n_images})")

    cache_path = Path(args.output_json).parent / f"image_embeds_{args.backbone}_n{len(image_files)}.pt"
    if cache_path.exists():
        print(f"Loading cached image embeddings from {cache_path}")
        image_embeds = torch.load(cache_path)
    else:
        image_embeds = build_image_pool_embeddings(
            args.image_dir, image_files, model, preprocess, args.device, args.batch_size
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(image_embeds, cache_path)
        print(f"Saved cached image embeddings to {cache_path}")

    image_embeds = image_embeds.to(args.device)

    # -------------------------------------------------------------------------
    # Retrieval per query
    # -------------------------------------------------------------------------
    results = []
    n_routed = 0
    for entry in tqdm(simpleneg, desc=f"Retrieving with {args.method}"):
        query, qn, qr = entry  # [text, negation question, semantic question]

        # Encode text
        with torch.no_grad():
            text_tokens = tokenizer([query]).to(args.device)
            baseline_z = model.encode_text(text_tokens)  # (1, d) un-normalized
            final_z = compute_text_embedding(args.method, baseline_z, adapter, query)

        # Did the router fire? (only for arc3_routed)
        router_fired = (args.method == "arc3_routed") and is_negated(query)
        if router_fired:
            n_routed += 1

        # Retrieve top-k
        topk_indices, topk_sims = retrieve_top_k(final_z, image_embeds, k=args.top_k)
        topk_filenames = [image_files[i] for i in topk_indices]

        results.append({
            "query": query,
            "qn": qn,
            "qr": qr,
            "router_fired": router_fired,
            "topk_filenames": topk_filenames,
            "topk_sims": topk_sims,
        })

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------
    payload = {
        "method": args.method,
        "backbone": args.backbone,
        "n_queries": len(results),
        "n_images_pool": len(image_files),
        "router_fire_rate": n_routed / len(results) if args.method == "arc3_routed" else None,
        "results": results,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nDone. Retrieval results saved to {args.output_json}")
    print(f"  router_fire_rate = {payload['router_fire_rate']}")
    print(f"\nNext step: run MLLM judge on the top-k results:")
    print(f"  python mllm_judge.py --retrieval_json {args.output_json} --judge qwen3vl_8b --image_dir {args.image_dir} --output_json {args.output_json.replace('.json', '_judged.json')}")


if __name__ == "__main__":
    main()
