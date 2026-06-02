"""
build_comparison_tables.py — Combine evaluation results into Sammani-style tables.

Reads multiple *_judged.json files (from mllm_judge.py) for SimpleNeg, and
ncoco_*.json files (from eval_ncoco.py), and produces:

(1) A markdown table mirroring Sammani Table 3 (SimpleNeg, 3 judges)
(2) A markdown table mirroring Sammani Table 4 (N-COCO Recall@K)
(3) A LaTeX-ready table for the paper

Usage:
    python build_comparison_tables.py \\
        --simpleneg_dir results/simpleneg/ \\
        --ncoco_dir results/ncoco/ \\
        --output_md results/comparison_tables.md \\
        --output_tex results/comparison_tables.tex

Expected filename pattern (so the script can group by method × judge × backbone):
    SimpleNeg:  simpleneg_<method>_<backbone>_judged_<judge>.json
    N-COCO:     ncoco_<method>_<backbone>.json

Example filenames:
    simpleneg_clip_ViT-B-32_judged_qwen3vl_8b.json
    simpleneg_arc3_routed_ViT-B-32_judged_qwen3vl_8b.json
    ncoco_clip_ViT-B-32.json
    ncoco_arc3_routed_ViT-B-32.json
"""

import argparse
import json
import os
import re
from pathlib import Path


METHOD_LABELS = {
    "clip":         "CLIP",
    "arc3_routed":  "AR-C3 routed (ours)",
    "sammani":      "Sammani steering",
    "conclip":      "ConCLIP",
    "negclip":      "NegCLIP",
    "cc12m":        "CLIP-CC12M",
}

JUDGE_LABELS = {
    "qwen3vl_4b":  "Qwen3-VL-4B",
    "qwen3vl_8b":  "Qwen3-VL-8B",
    "qwen3vl_32b": "Qwen3-VL-32B",
}


def parse_filename(fn):
    """
    Parses filenames like:
      simpleneg_arc3_routed_ViT-B-32_judged_qwen3vl_8b.json
      ncoco_arc3_routed_ViT-B-32.json
    Returns (kind, method, backbone, judge)
    """
    name = fn.replace(".json", "")
    if name.startswith("simpleneg_"):
        # remove prefix
        rest = name[len("simpleneg_"):]
        # find _judged_ separator
        m = re.match(r"(.+?)_(ViT-[BL]-\d+)_judged_(qwen3vl_\d+b)$", rest)
        if m:
            method, backbone, judge = m.groups()
            return ("simpleneg", method, backbone, judge)
        return None
    elif name.startswith("ncoco_"):
        rest = name[len("ncoco_"):]
        m = re.match(r"(.+?)_(ViT-[BL]-\d+)$", rest)
        if m:
            method, backbone = m.groups()
            return ("ncoco", method, backbone, None)
        return None
    return None


def collect_simpleneg(simpleneg_dir):
    """
    Returns dict[(method, backbone, judge)] = metrics dict
    """
    out = {}
    for fn in sorted(os.listdir(simpleneg_dir)):
        if not fn.endswith("_judged_qwen3vl_4b.json") and not fn.endswith("_judged_qwen3vl_8b.json") and not fn.endswith("_judged_qwen3vl_32b.json"):
            continue
        parsed = parse_filename(fn)
        if parsed is None or parsed[0] != "simpleneg":
            continue
        _, method, backbone, judge = parsed
        with open(os.path.join(simpleneg_dir, fn)) as f:
            d = json.load(f)
        out[(method, backbone, judge)] = d["metrics"]
    return out


def collect_ncoco(ncoco_dir):
    """
    Returns dict[(method, backbone)] = metrics dict
    """
    out = {}
    for fn in sorted(os.listdir(ncoco_dir)):
        if not fn.startswith("ncoco_"):
            continue
        parsed = parse_filename(fn)
        if parsed is None or parsed[0] != "ncoco":
            continue
        _, method, backbone, _ = parsed
        with open(os.path.join(ncoco_dir, fn)) as f:
            d = json.load(f)
        out[(method, backbone)] = d["metrics"]
    return out


# -----------------------------------------------------------------------------
# Markdown table builders
# -----------------------------------------------------------------------------

def md_simpleneg_table(simpleneg_results, backbone="ViT-B-32", judges=None):
    if judges is None:
        # Discover judges present in data
        judges = sorted({k[2] for k in simpleneg_results if k[1] == backbone})

    # Method ordering: baselines first, ours last (Sammani convention)
    method_order = ["clip", "conclip", "negclip", "cc12m", "sammani", "arc3_routed"]
    methods_present = sorted({k[0] for k in simpleneg_results if k[1] == backbone},
                             key=lambda m: method_order.index(m) if m in method_order else 999)

    # Build header
    lines = []
    lines.append(f"\n## SimpleNeg ({backbone}) — Sammani Table 3 with AR-C3 added\n")

    header = ["Method"]
    for j in judges:
        header += [f"{JUDGE_LABELS.get(j, j)} Top-1",
                   f"{JUDGE_LABELS.get(j, j)} Avg-5",
                   f"{JUDGE_LABELS.get(j, j)} Top-5"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    for m in methods_present:
        row = [METHOD_LABELS.get(m, m)]
        for j in judges:
            mtr = simpleneg_results.get((m, backbone, j))
            if mtr is None:
                row += ["—", "—", "—"]
            else:
                r = mtr["retrieval_and_negation"]
                row += [f"{r['top1']:.1f}", f"{r['avg5']:.1f}", f"{r['top5']:.1f}"]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n*Retrieval-only (qr only) metrics are in a separate table below.*\n")

    # Retrieval-only sub-table
    lines.append(f"\n### SimpleNeg — Retrieval only (qr correctness) for reference\n")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for m in methods_present:
        row = [METHOD_LABELS.get(m, m)]
        for j in judges:
            mtr = simpleneg_results.get((m, backbone, j))
            if mtr is None:
                row += ["—", "—", "—"]
            else:
                r = mtr["retrieval"]
                row += [f"{r['top1']:.1f}", f"{r['avg5']:.1f}", f"{r['top5']:.1f}"]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def md_ncoco_table(ncoco_results, backbone="ViT-B-32"):
    method_order = ["clip", "conclip", "negclip", "cc12m", "sammani", "arc3_routed"]
    methods_present = sorted({k[0] for k in ncoco_results if k[1] == backbone},
                             key=lambda m: method_order.index(m) if m in method_order else 999)

    lines = []
    lines.append(f"\n## N-COCO ({backbone}) — Sammani Table 4 with AR-C3 added\n")
    lines.append("| Method | R@1 | R@2 | R@3 |")
    lines.append("|---|---|---|---|")

    for m in methods_present:
        mtr = ncoco_results.get((m, backbone))
        if mtr is None:
            lines.append(f"| {METHOD_LABELS.get(m, m)} | — | — | — |")
        else:
            lines.append(
                f"| {METHOD_LABELS.get(m, m)} | "
                f"{mtr['R@1']:.2f} | {mtr['R@2']:.2f} | {mtr['R@3']:.2f} |"
            )

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# LaTeX table builders
# -----------------------------------------------------------------------------

def tex_simpleneg(simpleneg_results, backbone="ViT-B-32"):
    judges = sorted({k[2] for k in simpleneg_results if k[1] == backbone})
    method_order = ["clip", "conclip", "negclip", "cc12m", "sammani", "arc3_routed"]
    methods_present = sorted({k[0] for k in simpleneg_results if k[1] == backbone},
                             key=lambda m: method_order.index(m) if m in method_order else 999)

    n_judges = len(judges)
    col_spec = "l" + ("c" * (3 * n_judges))

    lines = [
        r"% SimpleNeg comparison — Sammani Table 3 + AR-C3",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        f"\\caption{{SimpleNeg results on {backbone}, Retrieval+Negation metric (Sammani Table~3 protocol). "
        f"Top-1 / Avg-5 / Top-5 reported per MLLM judge.}}",
        r"\label{tab:simpleneg_comparison}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]

    # Header row 1 (judges)
    h1 = [r"\multirow{2}{*}{\textbf{Method}}"]
    for j in judges:
        h1.append(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{JUDGE_LABELS.get(j, j)}}}}}")
    lines.append(" & ".join(h1) + r" \\")
    lines.append(r"\cmidrule(lr){2-" + str(1 + 3 * n_judges) + "}")

    # Header row 2
    h2 = [""]
    for _ in judges:
        h2 += ["Top-1", "Avg-5", "Top-5"]
    lines.append(" & ".join(h2) + r" \\")
    lines.append(r"\midrule")

    # Data rows
    for m in methods_present:
        if m in ("arc3_routed") and methods_present.index(m) == len(methods_present) - 2:
            lines.append(r"\midrule")  # rule before our methods
        cells = [METHOD_LABELS.get(m, m)]
        if m in ("arc3_routed"):
            cells[0] = "\\textbf{" + cells[0] + "}"
        for j in judges:
            mtr = simpleneg_results.get((m, backbone, j))
            if mtr is None:
                cells += ["—", "—", "—"]
            else:
                r = mtr["retrieval_and_negation"]
                cells += [f"{r['top1']:.1f}", f"{r['avg5']:.1f}", f"{r['top5']:.1f}"]
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def tex_ncoco(ncoco_results, backbone="ViT-B-32"):
    method_order = ["clip", "conclip", "negclip", "cc12m", "sammani", "arc3_routed"]
    methods_present = sorted({k[0] for k in ncoco_results if k[1] == backbone},
                             key=lambda m: method_order.index(m) if m in method_order else 999)

    lines = [
        r"% N-COCO comparison — Sammani Table 4 + AR-C3",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{N-COCO Recall@K on {backbone} (Sammani Table~4 protocol). "
        f"200 images, 10 negated queries; for each query 10 positive + 10 distractor images.}}",
        r"\label{tab:ncoco_comparison}",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"\textbf{Method} & \textbf{R@1} & \textbf{R@2} & \textbf{R@3} \\",
        r"\midrule",
    ]
    for m in methods_present:
        mtr = ncoco_results.get((m, backbone))
        cells = [METHOD_LABELS.get(m, m)]
        if m in ("arc3_routed"):
            cells[0] = r"\textbf{" + cells[0] + "}"
        if mtr is None:
            cells += ["—", "—", "—"]
        else:
            cells += [f"{mtr['R@1']:.2f}", f"{mtr['R@2']:.2f}", f"{mtr['R@3']:.2f}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simpleneg_dir", required=False)
    parser.add_argument("--ncoco_dir", required=False)
    parser.add_argument("--output_md", default="results/comparison_tables.md")
    parser.add_argument("--output_tex", default="results/comparison_tables.tex")
    parser.add_argument("--backbone", default="ViT-B-32")
    args = parser.parse_args()

    md_parts = []
    tex_parts = []

    if args.simpleneg_dir and os.path.exists(args.simpleneg_dir):
        sneg = collect_simpleneg(args.simpleneg_dir)
        print(f"SimpleNeg: found {len(sneg)} (method, backbone, judge) combos")
        if sneg:
            md_parts.append(md_simpleneg_table(sneg, backbone=args.backbone))
            tex_parts.append(tex_simpleneg(sneg, backbone=args.backbone))

    if args.ncoco_dir and os.path.exists(args.ncoco_dir):
        nc = collect_ncoco(args.ncoco_dir)
        print(f"N-COCO: found {len(nc)} (method, backbone) combos")
        if nc:
            md_parts.append(md_ncoco_table(nc, backbone=args.backbone))
            tex_parts.append(tex_ncoco(nc, backbone=args.backbone))

    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_md, "w") as f:
        f.write("\n\n".join(md_parts))
    with open(args.output_tex, "w") as f:
        f.write("\n\n".join(tex_parts))

    print(f"\nSaved markdown:  {args.output_md}")
    print(f"Saved LaTeX:     {args.output_tex}")
    print("\n=== Markdown preview ===")
    print("\n\n".join(md_parts))


if __name__ == "__main__":
    main()
