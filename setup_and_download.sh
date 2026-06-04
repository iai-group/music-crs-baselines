#!/bin/bash
# Run on the login node (gorina11) which has internet access.
# Creates the venv, installs the package, and pre-downloads all HF
# datasets + models into the shared HF cache so the GPU job can run offline.
set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
export PATH="$HOME/.local/bin:$PATH"

echo "=== [1] venv ==="
# Python 3.11: 3.10 lacks prebuilt wheels for current (mid-2026) pyarrow/libcst/etc,
# forcing slow/failing source builds (Rust, Arrow C++). 3.11 resolves to wheels.
if [ ! -d .venv ]; then
    uv venv .venv --python=3.11
fi
source .venv/bin/activate

# pyproject declares readme="README.md" but repo ships lowercase readme.md
[ -e README.md ] || ln -s readme.md README.md

echo "=== [2] install package + deps ==="
uv pip install -e .
uv pip install huggingface_hub

echo "=== [3] download datasets + models ==="
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download

datasets = {
    "Blind A (test)":  ("talkpl-ai/TalkPlayData-Challenge-Blind-A", "test"),
    "Dev/Test set":    ("talkpl-ai/TalkPlayData-Challenge-Dataset", "test"),
    "Track metadata":  ("talkpl-ai/TalkPlayData-Challenge-Track-Metadata", None),
    "User metadata":   ("talkpl-ai/TalkPlayData-Challenge-User-Metadata", None),
}
for label, (name, split) in datasets.items():
    print(f"--- downloading dataset: {label} ({name}, split={split}) ---", flush=True)
    try:
        ds = load_dataset(name, split=split) if split else load_dataset(name)
        n = len(ds) if hasattr(ds, "__len__") else sum(len(v) for v in ds.values())
        print(f"    OK: {n} rows", flush=True)
    except Exception as e:
        print(f"    FAILED: {e}", flush=True)
        raise

for repo in ["meta-llama/Llama-3.2-1B-Instruct", "bert-base-uncased"]:
    print(f"--- downloading model: {repo} ---", flush=True)
    snapshot_download(repo_id=repo)
    print("    OK", flush=True)

print("ALL DOWNLOADS COMPLETE", flush=True)
PY

echo "=== DONE ==="
