"""Measure NeRo-CLIP COCO val2017 retrieval retention (paper Table 2).

Compares text-to-image R@1/R@5/R@10 on COCO val2017 for:
    1. CLIP baseline       (no adapter)
    2. NeRo-CLIP routed    (adapter applied only on negation captions)

Only ~1.04% of COCO val2017 captions contain a negation marker, so the
adapter rarely fires and routed retrieval is held at the CLIP baseline.

Requires COCO val2017 captions annotation file. Get it from:
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip

Example:
    python eval/eval_coco_retention.py \
        --ckpt checkpoints/nero_lam0.75.pt \
        --image-dir data/val2017 \
        --captions-json data/captions_val2017.json \
        --out results/coco_retention.json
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


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Trained adapter checkpoint")
    ap.add_argument("--image-dir", required=True, help="COCO val2017 image dir")
    ap.add_argument("--captions-json", required=True,
                    help="COCO captions_val2017.json (from coco annotations)")
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument("--n-images", type=int, default=5000,
                    help="Image pool size (default: full val2017)")
    ap.add_argument("--n-captions", type=int, default=25000,
                    help="Max captions to evaluate (default: 5 per image)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def encode_text_method(model, tokenizer, captions, adapter, method, device):
    """Returns L2-normalized text embeddings under method in {'clip', 'routed'}."""
    tokens = tokenizer(captions).to(device)
    with torch.no_grad():
        z = model.encode_text(tokens).float()                # (N, d)

    if method == "clip":
        pass
    elif method == "routed":
        adapted = adapter(z)
        fires = torch.tensor([is_negated(c) for c in captions], device=z.device)
        z = torch.where(fires.unsqueeze(-1), adapted, z)
    else:
        raise ValueError(method)

    return F.normalize(z, dim=-1)


@torch.no_grad()
def main():
    args = parse_args()

    # Load checkpoint + CLIP
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    clip_model = ckpt.get("clip_model", "ViT-B-32")
    clip_pretrained = ckpt.get("clip_pretrained", "openai")
    print(f"[clip] {clip_model} / {clip_pretrained}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, force_quick_gelu=True,
    )
    tokenizer = open_clip.get_tokenizer(clip_model)
    model = model.to(args.device).eval()
    for p in model.parameters():
        p.requires_grad = False

    adapter = TextAdapter(dim=ckpt["dim"], rank=ckpt["rank"]).to(args.device).eval()
    state = ckpt.get("state_dict", ckpt.get("adapter_state", ckpt))
    adapter.load_state_dict(state)

    # Build (caption, image_id) pairs
    print("[data] loading COCO captions_val2017.json")
    coco = json.load(open(args.captions_json))
    img_id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
    avail = set(os.listdir(args.image_dir))
    img_id_to_file = {i: f for i, f in img_id_to_file.items() if f in avail}

    unique_ids = sorted(img_id_to_file.keys())[:args.n_images]
    keep = set(unique_ids)
    pairs = []
    for ann in coco["annotations"]:
        if ann["image_id"] in keep:
            pairs.append((ann["caption"], ann["image_id"]))
        if len(pairs) >= args.n_captions:
            break
    print(f"  pool: {len(unique_ids)} images, {len(pairs)} captions")

    # Encode image pool
    print("[encode] image pool (one-shot)")
    id_to_idx = {iid: k for k, iid in enumerate(unique_ids)}
    paths = [os.path.join(args.image_dir, img_id_to_file[i]) for i in unique_ids]
    img_embs = []
    for s in tqdm(range(0, len(paths), args.batch_size), desc="images"):
        batch = [preprocess(Image.open(p).convert("RGB")) for p in paths[s:s + args.batch_size]]
        imgs = torch.stack(batch).to(args.device)
        f = model.encode_image(imgs).float()
        img_embs.append(F.normalize(f, dim=-1).cpu())
    img_embs = torch.cat(img_embs, dim=0).to(args.device)            # (P, d)

    captions = [p[0] for p in pairs]
    gt = torch.tensor([id_to_idx[p[1]] for p in pairs], device=args.device)
    n_routed_in_pool = sum(is_negated(c) for c in captions)
    print(f"  router would fire on {n_routed_in_pool} / {len(captions)} "
          f"({100.0 * n_routed_in_pool / len(captions):.2f}%) COCO captions")

    # Two methods
    results = {}
    for method in ["clip", "routed"]:
        print(f"\n[eval] method={method}")
        text_embs = []
        for s in tqdm(range(0, len(captions), args.batch_size), desc="text", leave=False):
            batch = captions[s:s + args.batch_size]
            z = encode_text_method(model, tokenizer, batch, adapter, method, args.device)
            text_embs.append(z.cpu())
        text_embs = torch.cat(text_embs, dim=0).to(args.device)      # (Q, d)

        sims = text_embs @ img_embs.t()                              # (Q, P)
        topk = sims.topk(10, dim=-1).indices                         # (Q, 10)
        r1  = (topk[:, :1]  == gt.unsqueeze(1)).any(-1).float().mean().item() * 100
        r5  = (topk[:, :5]  == gt.unsqueeze(1)).any(-1).float().mean().item() * 100
        r10 = (topk[:, :10] == gt.unsqueeze(1)).any(-1).float().mean().item() * 100
        results[method] = {"R@1": r1, "R@5": r5, "R@10": r10}
        print(f"  R@1={r1:.2f}  R@5={r5:.2f}  R@10={r10:.2f}")

    base = results["clip"]["R@1"]
    print(f"\n{'Method':<14} {'R@1':>7} {'R@5':>7} {'R@10':>7}  delta R@1 vs CLIP")
    print("-" * 62)
    for m, r in results.items():
        print(f"{m:<14} {r['R@1']:>7.2f} {r['R@5']:>7.2f} {r['R@10']:>7.2f}  "
              f"{r['R@1'] - base:+.2f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({
                "ckpt": args.ckpt,
                "n_images": len(unique_ids),
                "n_captions": len(captions),
                "router_fire_count": n_routed_in_pool,
                "results": results,
            }, f, indent=2)
        print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
