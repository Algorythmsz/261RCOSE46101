#!/usr/bin/env bash
# Download the public data needed to reproduce NeRo-CLIP.
#
# This script fetches only the parts with stable public URLs (COCO images +
# annotations). The dataset-specific files (NegBench CSVs, SimpleNeg, N-COCO)
# come from third-party repos whose exact paths the authors must confirm —
# see the TODO blocks below.
#
# Usage:
#   bash scripts/download_data.sh        # downloads into ./data
#   DATA_DIR=/path/to/data bash scripts/download_data.sh
set -euo pipefail

DATA_DIR="${DATA_DIR:-data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "==> COCO val2017 images -> $DATA_DIR/val2017/"
if [ ! -d val2017 ]; then
    # COCO official, with an ultralytics-mirror fallback if cocodataset.org is unreachable.
    if wget -c -T 30 -t 2 http://images.cocodataset.org/zips/val2017.zip; then
        unzip -q val2017.zip && rm -f val2017.zip
    else
        echo "    cocodataset.org unreachable -> ultralytics mirror"
        wget -c https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017val.zip
        unzip -q coco2017val.zip -d _ulv && rm -f coco2017val.zip
        mv "$(find _ulv -type d -name val2017 | head -1)" val2017 && rm -rf _ulv
    fi
else
    echo "    val2017/ already present, skipping."
fi

echo "==> COCO val2017 captions -> $DATA_DIR/captions_val2017.json"
if [ ! -f captions_val2017.json ]; then
    wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    unzip -j annotations_trainval2017.zip 'annotations/captions_val2017.json' -d .
    rm -f annotations_trainval2017.zip
else
    echo "    captions_val2017.json already present, skipping."
fi

echo "==> COCO val2014 images (SimpleNeg 25K pool) -> $DATA_DIR/val2014/"
if [ ! -d val2014 ]; then
    if wget -c -T 30 -t 2 http://images.cocodataset.org/zips/val2014.zip; then
        unzip -q val2014.zip && rm -f val2014.zip
    else
        echo "    !! cocodataset.org unreachable and there is no public mirror"
        echo "    !! for val2014 (ultralytics hosts only val2017)."
        echo "    !! val2014 is needed ONLY for SimpleNeg. Obtain COCO 2014 val images"
        echo "    !! (40504 jpgs named COCO_val2014_*.jpg) from any source reachable in"
        echo "    !! your environment and place them in $DATA_DIR/val2014/. Skipping."
    fi
else
    echo "    val2014/ already present, skipping."
fi

echo "==> SimpleNeg query set -> $DATA_DIR/simpleneg.json"
if [ ! -f simpleneg.json ]; then
    tmp=$(mktemp -d)
    git clone --depth 1 https://github.com/fawazsammani/negation-steering "$tmp"
    cp "$tmp/data/simpleneg.json" .
    rm -rf "$tmp"
else
    echo "    simpleneg.json already present, skipping."
fi

echo "==> N-COCO -> $DATA_DIR/N-COCO/ (native HF layout: metadata.csv + <query>/positive|distractor/)"
if [ ! -e N-COCO/metadata.csv ] && [ ! -e N-COCO/N-COCO/metadata.csv ]; then
    # huggingface_hub snapshot (a bare `git clone` without git-lfs only fetches
    # pointer files, not the images). Runs in the project environment (`uv sync`),
    # which provides huggingface_hub — avoids touching the system Python.
    uv run python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id="mrTzou/N-COCO", repo_type="dataset", local_dir="N-COCO"))
PY
else
    echo "    N-COCO already present, skipping."
fi

echo "==> NegBench CSVs"
if [ -f COCO_val_mcq_llama3.1_rephrased.csv ] && [ -f COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv ]; then
    echo "    already present (committed in the repo) — nothing to do."
else
    cat <<'EOF'
    !! NegBench CSVs missing. They normally ship with the repo under data/. To re-fetch
       from the NegBench Google Drive bundle (~5.7GB; only the two ~4MB CSVs are used):
         uv run --no-project --with gdown gdown --folder 1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB -O _negbench_raw
         find _negbench_raw -name 'COCO_val_mcq_llama3.1_rephrased.csv' -exec cp {} . \;
         find _negbench_raw -name 'COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv' -exec cp {} . \;
EOF
fi
echo "Done."
