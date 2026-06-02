"""NegBench MCQ + Retrieval CSV loaders, and frozen-CLIP pre-encoding.

Splits (paper Sec 4.1):
  MCQ:       row-level 70/30  (seed=42, deterministic)
  Retrieval: image-level 80/20  (seed=42, deterministic)

CSV expectations:
  MCQ (COCO_val_mcq_llama3.1_rephrased.csv):
    image_path, caption_0..caption_3, correct_answer
  Retrieval (COCO_val_negated_retrieval_*.csv):
    image_id, captions  (Python list literal)
"""
import ast
import csv
import os
import random
import re
from pathlib import Path
from typing import List

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


def load_mcq_split(mcq_csv, image_dir, seed: int = 42, train_frac: float = 0.7):
    """Returns (train_rows, test_rows). Each row is a dict with keys
    image_path, captions, correct_idx."""
    rows = []
    with open(mcq_csv) as f:
        for r in csv.DictReader(f):
            caps = [r.get(f"caption_{i}", "").strip() for i in range(4)]
            if not all(caps):
                continue
            fn = os.path.basename(r["image_path"])
            full = os.path.join(image_dir, fn)
            if not os.path.exists(full):
                # NegBench occasionally encodes ID without zero-padding; try 12-digit form.
                m = re.search(r"(\d+)\.jpg", fn)
                if m:
                    iid = int(m.group(1))
                    fn = "%012d.jpg" % iid
                    full = os.path.join(image_dir, fn)
            if not os.path.exists(full):
                continue
            rows.append({
                "image_path": full,
                "captions": caps,
                "correct_idx": int(r["correct_answer"]),
            })
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_train = int(train_frac * len(rows))
    return rows[:n_train], rows[n_train:]


def load_retrieval_split(ret_csv, image_dir, seed: int = 42, train_frac: float = 0.8):
    """Image-level split. Returns:
        train_pairs, test_pairs, te_img_id_to_idx, te_image_paths
    """
    df = pd.read_csv(ret_csv)
    df["captions_list"] = df["captions"].apply(ast.literal_eval)
    available = set(os.listdir(image_dir))
    image_paths_dict = {}
    for iid in df["image_id"].unique():
        fn = f"{int(iid):012d}.jpg"
        if fn in available:
            image_paths_dict[int(iid)] = os.path.join(image_dir, fn)

    all_image_ids = sorted(image_paths_dict.keys())
    random.seed(seed)
    random.shuffle(all_image_ids)
    n_train = int(train_frac * len(all_image_ids))
    train_ids = set(all_image_ids[:n_train])
    test_ids = set(all_image_ids[n_train:])

    train_pairs, test_pairs = [], []
    for _, row in df.iterrows():
        iid = int(row["image_id"])
        if iid not in image_paths_dict:
            continue
        path = image_paths_dict[iid]
        for cap in row["captions_list"]:
            d = {"image_id": iid, "image_path": path, "caption": str(cap).strip()}
            if iid in train_ids:
                train_pairs.append(d)
            elif iid in test_ids:
                test_pairs.append(d)

    test_ids_list = sorted(test_ids)
    return (train_pairs, test_pairs,
            {iid: i for i, iid in enumerate(test_ids_list)},
            [image_paths_dict[iid] for iid in test_ids_list])


@torch.no_grad()
def encode_text(model, tokenizer, captions: List[str], device, batch: int = 256):
    """Returns (N, d) UN-normalized text embeddings."""
    feats = []
    for s in range(0, len(captions), batch):
        toks = tokenizer(captions[s:s + batch]).to(device)
        z = model.encode_text(toks).float()
        feats.append(z.cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def encode_images(model, preprocess, paths: List[str], device, batch: int = 64):
    """Returns (N, d) UN-normalized image embeddings."""
    feats = []
    for s in tqdm(range(0, len(paths), batch), desc="encode_images", leave=False):
        imgs = torch.stack([
            preprocess(Image.open(p).convert("RGB"))
            for p in paths[s:s + batch]
        ]).to(device)
        z = model.encode_image(imgs).float()
        feats.append(z.cpu())
    return torch.cat(feats, dim=0)
