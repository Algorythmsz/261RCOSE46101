"""Joint-loss training of the NeRo-CLIP adapter.

Adapted from train_rank_sweep_joint_paper.py with absolute paths replaced by
argparse flags. Implements paper Sec 3.3 protocol:

    L = lam * L_MCQ + (1-lam) * L_retrieval
        - L_MCQ:        per-row 4-way softmax NCE
        - L_retrieval:  symmetric in-batch InfoNCE

Best epoch is chosen by validation MCQ accuracy on a 10% slice carved from
training (paper's `v6_c3_negbench.py` convention), with patience 5.
At end-of-training the adapter is evaluated on the
held-out MCQ test split and the image-level retrieval test pool.

Example:
    python train.py \\
        --mcq-csv data/COCO_val_mcq_llama3.1_rephrased.csv \\
        --ret-csv data/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv \\
        --image-dir data/val2017 \\
        --out checkpoints/nero_lam0.75.pt
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import open_clip

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nero_clip import (
    TextAdapter,
    load_mcq_split, load_retrieval_split,
    encode_text, encode_images,
    mcq_loss, retrieval_loss,
    eval_mcq_routed, eval_retrieval_routed, eval_mcq_val,
)


# Paper-canonical hyperparameters (Sec 3.3)
SEED      = 42
LAMBDA    = 0.75
TAU       = 50.0
BATCH     = 128
EPOCHS    = 30
PATIENCE  = 5
LR        = 1e-3
WD        = 0.0
VAL_SPLIT = 0.10


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq-csv", required=True, help="NegBench MCQ-Neg CSV")
    ap.add_argument("--ret-csv", required=True, help="NegBench Retrieval-Neg CSV")
    ap.add_argument("--image-dir", required=True, help="COCO val2017 directory")
    ap.add_argument("--out", required=True, help="Adapter checkpoint output (.pt)")

    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lam", type=float, default=LAMBDA)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--batch-size", type=int, default=BATCH)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WD)
    ap.add_argument("--val-frac", type=float, default=VAL_SPLIT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    image_dir = Path(args.image_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}")
    print(f"Backbone: {args.clip_model} / {args.clip_pretrained}")
    print(f"lam={args.lam}  tau={args.tau}  rank={args.rank}")

    # ── CLIP backbone (frozen) ───────────────────────────────────────────────
    print(f"\n[1/4] Loading CLIP {args.clip_model} (force_quick_gelu=True)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, force_quick_gelu=True,
    )
    tokenizer = open_clip.get_tokenizer(args.clip_model)
    model = model.to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ── Splits ───────────────────────────────────────────────────────────────
    print("\n[2/4] Splitting NegBench CSVs...")
    mcq_tr_full, mcq_te = load_mcq_split(args.mcq_csv, image_dir, seed=args.seed)
    print(f"  MCQ: {len(mcq_tr_full)} train_full, {len(mcq_te)} test")

    # Carve VAL_SPLIT (10%) val from train for best-epoch selection.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(mcq_tr_full))
    n_val = int(args.val_frac * len(mcq_tr_full))
    val_idx = perm[:n_val].tolist()
    train_idx = perm[n_val:].tolist()
    mcq_tr = [mcq_tr_full[i] for i in train_idx]
    mcq_val = [mcq_tr_full[i] for i in val_idx]
    print(f"    -> {len(mcq_tr)} train, {len(mcq_val)} val")

    ret_tr, ret_te, te_img_id_to_idx, te_image_paths = \
        load_retrieval_split(args.ret_csv, image_dir, seed=args.seed)
    print(f"  Retrieval: {len(ret_tr)} train pairs, "
          f"{len(ret_te)} test pairs / {len(te_image_paths)} test images")

    # ── Pre-encode everything once with frozen CLIP ─────────────────────────
    print("\n[3/4] Pre-encoding...")

    def enc_mcq(rows):
        caps = [c for r in rows for c in r["captions"]]
        text = encode_text(model, tokenizer, caps, args.device).reshape(len(rows), 4, -1)
        img  = encode_images(model, preprocess, [r["image_path"] for r in rows], args.device)
        correct = torch.tensor([r["correct_idx"] for r in rows])
        return text, img, correct

    tr_text,  tr_img,  tr_correct  = enc_mcq(mcq_tr)
    val_text, val_img, val_correct = enc_mcq(mcq_val)
    te_text,  te_img,  te_correct  = enc_mcq(mcq_te)
    te_captions = [r["captions"] for r in mcq_te]
    print(f"  MCQ shapes: tr={tr_text.shape}, val={val_text.shape}, te={te_text.shape}")

    ret_tr_text = encode_text(model, tokenizer,
                              [p["caption"] for p in ret_tr], args.device)
    ret_tr_img  = encode_images(model, preprocess,
                                [p["image_path"] for p in ret_tr], args.device)
    ret_te_text = encode_text(model, tokenizer,
                              [p["caption"] for p in ret_te], args.device)
    ret_te_img  = encode_images(model, preprocess, te_image_paths, args.device)
    ret_te_caps = [p["caption"] for p in ret_te]
    ret_te_text_to_img = [te_img_id_to_idx[p["image_id"]] for p in ret_te]
    print(f"  Retrieval shapes: tr_text={ret_tr_text.shape}, te_text={ret_te_text.shape}")

    # Move everything to device once.
    tr_text, tr_img, tr_correct = tr_text.to(args.device), tr_img.to(args.device), tr_correct.to(args.device)
    val_text, val_img, val_correct = val_text.to(args.device), val_img.to(args.device), val_correct.to(args.device)
    te_text, te_img, te_correct = te_text.to(args.device), te_img.to(args.device), te_correct.to(args.device)
    ret_tr_text, ret_tr_img = ret_tr_text.to(args.device), ret_tr_img.to(args.device)
    ret_te_text, ret_te_img = ret_te_text.to(args.device), ret_te_img.to(args.device)

    # ── Train ────────────────────────────────────────────────────────────────
    print(f"\n[4/4] Training rank-{args.rank} adapter")
    print(f"      L = {args.lam} * L_MCQ + {1 - args.lam:.2f} * L_retrieval")

    dim = tr_text.size(-1)
    adapter = TextAdapter(dim=dim, rank=args.rank).to(args.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    N_mcq = tr_text.size(0)
    N_ret = ret_tr_text.size(0)
    best_val = -1.0
    best_state = None
    bad = 0
    history = []

    for epoch in range(args.epochs):
        adapter.train()
        rng_e = np.random.default_rng(args.seed + epoch)
        mcq_perm = rng_e.permutation(N_mcq)
        ret_perm = rng_e.permutation(N_ret)
        n_steps = max(N_mcq // args.batch_size, N_ret // args.batch_size)
        losses = []

        for step in range(n_steps):
            mi_lo = (step * args.batch_size) % N_mcq
            mi = mcq_perm[mi_lo:mi_lo + args.batch_size]
            if len(mi) < args.batch_size:
                mi = np.concatenate([mi, mcq_perm[:args.batch_size - len(mi)]])
            mi_t = torch.tensor(mi.tolist(), device=args.device)
            l_mcq = mcq_loss(adapter, tr_text[mi_t], tr_img[mi_t],
                             tr_correct[mi_t], args.tau)

            if args.lam < 1.0:
                ri_lo = (step * args.batch_size) % N_ret
                ri = ret_perm[ri_lo:ri_lo + args.batch_size]
                if len(ri) < args.batch_size:
                    ri = np.concatenate([ri, ret_perm[:args.batch_size - len(ri)]])
                ri_t = torch.tensor(ri.tolist(), device=args.device)
                l_ret = retrieval_loss(adapter, ret_tr_text[ri_t], ret_tr_img[ri_t], args.tau)
            else:
                l_ret = torch.zeros((), device=args.device)

            loss = args.lam * l_mcq + (1 - args.lam) * l_ret
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        adapter.eval()
        val_acc = eval_mcq_val(adapter, val_text, val_img, val_correct)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_mcq_acc": val_acc})
        improved = val_acc > best_val
        mark = " *" if improved else ""
        print(f"  ep{epoch + 1:2d}  loss={np.mean(losses):.4f}  "
              f"val_MCQ={val_acc:.2f}  (best={best_val:.2f}){mark}")

        if improved:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stop at epoch {epoch + 1}")
                break

    adapter.load_state_dict(best_state)
    adapter.eval()

    # ── Test eval ────────────────────────────────────────────────────────────
    print("\n[done] Final test evaluation...")
    test_mcq = eval_mcq_routed(adapter, te_text, te_img, te_correct,
                               te_captions)
    test_ret = eval_retrieval_routed(adapter, ret_te_text, ret_te_img,
                                     ret_te_caps, ret_te_text_to_img)
    print(f"  MCQ-Neg test:           {test_mcq:.2f}")
    print(f"  Retrieval-Neg test R@1: {test_ret:.2f}")

    # ── Save ─────────────────────────────────────────────────────────────────
    torch.save({
        "state_dict": adapter.state_dict(),
        "dim": dim, "rank": args.rank,
        "lam": args.lam, "tau": args.tau,
        "seed": args.seed,
        "clip_model": args.clip_model, "clip_pretrained": args.clip_pretrained,
        "best_val_acc": best_val,
        "test_mcq_acc": test_mcq, "test_ret_r1": test_ret,
        "history": history,
    }, out_path)
    print(f"[save] {out_path}")

    with open(out_path.with_suffix(".history.json"), "w") as f:
        json.dump({"args": vars(args), "history": history,
                   "test_mcq": test_mcq, "test_ret_r1": test_ret,
                   "best_val_acc": best_val}, f, indent=2)


if __name__ == "__main__":
    main()
