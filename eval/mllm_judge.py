"""
mllm_judge.py — Score retrieval results with an MLLM as judge.

Implements Sammani et al. (2026) §3 evaluation protocol:
  For each (query, retrieved_image) pair:
    1. Ask qr (semantic correctness, ground-truth: yes).
       If "no", count as incorrect.
    2. If qr correct, ask qn (negation satisfaction, ground-truth: no).
       If "yes", count as semantically correct but negation-violating.
       If "no", count as fully correct (Retrieval+Negation).

Metrics computed:
  - Retrieval Top-1, Avg-5, Top-5  (only qr correctness)
  - Retrieval+Negation Top-1, Avg-5, Top-5  (qr AND qn correct)

Where:
  Top-1: top-1 retrieved image is correct
  Top-5: any of top-5 retrieved images is correct
  Avg-5: average over top-5 retrieved images

Supported judges:
  - qwen3vl_8b   (Qwen/Qwen3-VL-8B-Instruct via HF transformers)
  - qwen3vl_32b  (Qwen/Qwen3-VL-32B-Instruct via HF transformers)
  - qwen3vl_4b   (Qwen/Qwen3-VL-4B-Instruct via HF transformers)

Usage:
    python mllm_judge.py \\
        --retrieval_json results/simpleneg_arc3_routed.json \\
        --image_dir /path/to/coco_val2014/ \\
        --judge qwen3vl_8b \\
        --output_json results/simpleneg_arc3_routed_judged.json

NOTE: Qwen3-VL-32B requires ~70GB VRAM (multi-GPU recommended).
      Qwen3-VL-8B requires ~16-20GB VRAM (single A100 / H100 / RTX 4090).
      Qwen3-VL-4B requires ~10GB VRAM.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm


JUDGE_MODELS = {
    "qwen3vl_4b":  "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3vl_8b":  "Qwen/Qwen3-VL-8B-Instruct",
    "qwen3vl_32b": "Qwen/Qwen3-VL-32B-Instruct",
}


class QwenVLJudge:
    """Qwen3-VL multimodal judge wrapper."""

    def __init__(self, model_name, device="cuda", torch_dtype="bfloat16", max_pixels=200704):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        dtype = dtype_map.get(torch_dtype, torch.bfloat16)

        print(f"Loading judge: {model_name} ({torch_dtype}, max_pixels={max_pixels})")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype=dtype, attn_implementation="sdpa",
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.device = device
        self.max_pixels = max_pixels

    def _load(self, image_path):
        image = Image.open(image_path).convert("RGB")
        if self.max_pixels and image.width * image.height > self.max_pixels:
            import math
            s = math.sqrt(self.max_pixels / (image.width * image.height))
            image = image.resize((max(1, int(image.width * s)), max(1, int(image.height * s))))
        return image

    def ask_batch(self, image_paths, question):
        """Ask the same yes/no question about N images in one batched generate.
        Returns a list of 'yes'/'no'/'unknown', one per image."""
        images = [self._load(p) for p in image_paths]
        prompt = (f"Look at this image and answer with one word only: 'yes' or 'no'.\n"
                  f"Question: {question}\nAnswer:")
        texts = []
        for im in images:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                      pad_token_id=self.processor.tokenizer.pad_token_id)
        in_len = inputs["input_ids"].shape[1]
        answers = []
        for i in range(len(images)):
            txt = self.processor.tokenizer.decode(out[i][in_len:], skip_special_tokens=True).strip().lower()
            answers.append("yes" if txt.startswith("yes") else "no" if txt.startswith("no") else "unknown")
        return answers

    def ask(self, image_path: str, question: str) -> str:
        """
        Ask one yes/no question about one image. Returns the model's first-token answer
        normalized to 'yes' or 'no' (or 'unknown' if neither is detected).
        """
        image = Image.open(image_path).convert("RGB")
        if self.max_pixels and image.width * image.height > self.max_pixels:
            import math
            s = math.sqrt(self.max_pixels / (image.width * image.height))
            image = image.resize((max(1, int(image.width * s)), max(1, int(image.height * s))))

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": (
                    f"Look at this image and answer with one word only: 'yes' or 'no'.\n"
                    f"Question: {question}\nAnswer:"
                )},
            ]}
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=8, do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        text_out = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip().lower()

        # Normalize
        if text_out.startswith("yes"):
            return "yes"
        elif text_out.startswith("no"):
            return "no"
        else:
            return "unknown"


# -----------------------------------------------------------------------------
# Score one (query, retrieved_image) — return (qr_correct, qn_correct, ranking_correct)
# -----------------------------------------------------------------------------

def judge_one_image(judge, image_path, qr, qn):
    """
    qr: "is there a kitchen?" (ground-truth: yes)
    qn: "is there a fridge in the kitchen?" (ground-truth: no for negated query)
    Returns:
        qr_ans: 'yes' | 'no' | 'unknown'
        qn_ans: 'yes' | 'no' | 'unknown' | None (None if qr=='no', skipped)
        retrieval_correct: bool (qr=='yes')
        full_correct: bool (qr=='yes' AND qn=='no')
    """
    qr_ans = judge.ask(image_path, qr)
    retrieval_correct = (qr_ans == "yes")

    if not retrieval_correct:
        return qr_ans, None, False, False

    qn_ans = judge.ask(image_path, qn)
    full_correct = (qn_ans == "no")
    return qr_ans, qn_ans, True, full_correct


def judge_query_batched(judge, image_paths, qr, qn):
    """Batched scoring for one query's top-k images. Same protocol as
    judge_one_image (qr first; qn only if qr=='yes') but batched across images:
    one ask_batch for qr over all images, one for qn over the qr=='yes' subset.
    Returns a list of (qr_ans, qn_ans, retrieval_correct, full_correct) per image."""
    qr_ans = judge.ask_batch(image_paths, qr)
    yes_idx = [i for i, a in enumerate(qr_ans) if a == "yes"]
    qn_ans = [None] * len(image_paths)
    if yes_idx:
        sub = judge.ask_batch([image_paths[i] for i in yes_idx], qn)
        for j, i in enumerate(yes_idx):
            qn_ans[i] = sub[j]
    out = []
    for i in range(len(image_paths)):
        rc = (qr_ans[i] == "yes")
        out.append((qr_ans[i], qn_ans[i], rc, rc and (qn_ans[i] == "no")))
    return out


# -----------------------------------------------------------------------------
# Aggregate metrics from per-result judgements
# -----------------------------------------------------------------------------

def compute_metrics(judged_results):
    """
    judged_results: list of dicts, each with 'topk_judgements' field
                    each judgement: {'retrieval_correct': bool, 'full_correct': bool}

    Returns dict with Top-1, Avg-5, Top-5 for both "retrieval" and "retrieval+negation".
    """
    n = len(judged_results)
    retrieval_top1 = 0
    retrieval_top5 = 0
    retrieval_avg5_sum = 0.0
    full_top1 = 0
    full_top5 = 0
    full_avg5_sum = 0.0

    for r in judged_results:
        judgements = r["topk_judgements"]
        k = len(judgements)
        if k == 0:
            continue

        # Retrieval-only
        rt = [j["retrieval_correct"] for j in judgements]
        if rt[0]:
            retrieval_top1 += 1
        if any(rt):
            retrieval_top5 += 1
        retrieval_avg5_sum += sum(rt) / k

        # Full (retrieval AND negation)
        full = [j["full_correct"] for j in judgements]
        if full[0]:
            full_top1 += 1
        if any(full):
            full_top5 += 1
        full_avg5_sum += sum(full) / k

    return {
        "n": n,
        "retrieval": {
            "top1": retrieval_top1 / n * 100,
            "avg5": retrieval_avg5_sum / n * 100,
            "top5": retrieval_top5 / n * 100,
        },
        "retrieval_and_negation": {
            "top1": full_top1 / n * 100,
            "avg5": full_avg5_sum / n * 100,
            "top5": full_top5 / n * 100,
        },
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval_json", required=True,
                        help="Output of eval_simpleneg.py (contains topk_filenames per query).")
    parser.add_argument("--image_dir", required=True,
                        help="Where the retrieved image files live.")
    parser.add_argument("--judge", default="qwen3vl_8b", choices=list(JUDGE_MODELS.keys()))
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--n_queries", type=int, default=None,
                        help="Limit number of queries (for debugging / partial runs).")
    parser.add_argument("--max_pixels", type=int, default=200704,
                        help="Cap image resolution fed to the judge (default 200704 ~= 448x448). "
                             "Bounds Qwen3-VL vision tokens; keeps the full 900-query run tractable.")
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load retrieval results
    # -------------------------------------------------------------------------
    with open(args.retrieval_json) as f:
        retrieval = json.load(f)
    results = retrieval["results"]
    if args.n_queries is not None:
        results = results[:args.n_queries]
    print(f"Judging {len(results)} queries × {len(results[0]['topk_filenames'])} top-k images each.")

    # -------------------------------------------------------------------------
    # Load judge
    # -------------------------------------------------------------------------
    model_name = JUDGE_MODELS[args.judge]
    judge = QwenVLJudge(model_name, device=args.device, torch_dtype=args.dtype, max_pixels=args.max_pixels)

    # -------------------------------------------------------------------------
    # Score each (query, retrieved_image)
    # -------------------------------------------------------------------------
    judged_results = []
    for r in tqdm(results, desc=f"Judging with {args.judge}"):
        qr = r["qr"]
        qn = r["qn"]
        image_paths = [os.path.join(args.image_dir, fn) for fn in r["topk_filenames"]]
        per_image = judge_query_batched(judge, image_paths, qr, qn)
        topk_judgements = []
        for fn, (qr_ans, qn_ans, retrieval_correct, full_correct) in zip(r["topk_filenames"], per_image):
            topk_judgements.append({
                "filename": fn,
                "qr_answer": qr_ans,
                "qn_answer": qn_ans,
                "retrieval_correct": retrieval_correct,
                "full_correct": full_correct,
            })
        judged_results.append({**r, "topk_judgements": topk_judgements})

    # -------------------------------------------------------------------------
    # Compute aggregate metrics
    # -------------------------------------------------------------------------
    metrics = compute_metrics(judged_results)

    payload = {
        "judge": args.judge,
        "judge_model": model_name,
        "method": retrieval.get("method"),
        "backbone": retrieval.get("backbone"),
        "n_queries": len(judged_results),
        "metrics": metrics,
        "judged_results": judged_results,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== Results ===")
    print(f"  Method:   {retrieval.get('method')}")
    print(f"  Backbone: {retrieval.get('backbone')}")
    print(f"  Judge:    {args.judge}")
    print(f"  n = {metrics['n']}")
    print(f"  Retrieval         Top-1={metrics['retrieval']['top1']:.1f}  Avg-5={metrics['retrieval']['avg5']:.1f}  Top-5={metrics['retrieval']['top5']:.1f}")
    print(f"  Retr+Negation    Top-1={metrics['retrieval_and_negation']['top1']:.1f}  Avg-5={metrics['retrieval_and_negation']['avg5']:.1f}  Top-5={metrics['retrieval_and_negation']['top5']:.1f}")
    print(f"\nSaved to {args.output_json}")


if __name__ == "__main__":
    main()
