#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
##SBATCH --nodelist=gorina9
#SBATCH --mem=300G
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcrs-dev
#SBATCH --output=logs/mcrs_dev_%j.out

set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy

echo "=================================================="
echo "Node : $(hostname) | Date : $(date)"
echo "GPUs : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "=================================================="
nvidia-smi || true

# 1. Python env (reuse the 3.11 venv built by run_blindset_A.slurm)
RECREATE=1
if [ -d .venv ]; then
    PYV=$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo none)
    [ "$PYV" = "3.11" ] && RECREATE=0 || echo "existing venv is Python $PYV -> recreating"
fi
[ "$RECREATE" = 1 ] && { rm -rf .venv; uv venv .venv --python=3.11; }
source .venv/bin/activate
[ -e README.md ] || ln -s readme.md README.md
uv pip install -e . >/dev/null
uv pip install huggingface_hub >/dev/null

# 2. Fetch dev/test dataset (+ metadata, models) before inference
echo ">>> Fetching dev dataset + models ..."
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for label, name, split in [
    ("Dev set",        "talkpl-ai/TalkPlayData-Challenge-Dataset", "test"),
    ("Track metadata", "talkpl-ai/TalkPlayData-Challenge-Track-Metadata", None),
    ("User metadata",  "talkpl-ai/TalkPlayData-Challenge-User-Metadata", None),
]:
    ds = load_dataset(name, split=split) if split else load_dataset(name)
    n = len(ds) if hasattr(ds, "__len__") else sum(len(v) for v in ds.values())
    print(f"  OK {label}: {n} rows", flush=True)
for repo in ["meta-llama/Llama-3.2-1B-Instruct", "bert-base-uncased"]:
    snapshot_download(repo_id=repo); print(f"  OK model: {repo}", flush=True)
print("DATA READY", flush=True)
PY

# 3. Attention impl: flash-attn only if a CUDA toolkit exists, else sdpa
ATTN="sdpa"
if python -c "import flash_attn" 2>/dev/null; then
    ATTN="flash_attention_2"
elif command -v nvcc >/dev/null 2>&1; then
    uv pip install ninja
    export MAX_JOBS=${SLURM_CPUS_PER_TASK:-16}
    uv pip install flash-attn --no-build-isolation && python -c "import flash_attn" 2>/dev/null && ATTN="flash_attention_2" || echo "flash-attn build failed -> sdpa"
else
    echo "No CUDA toolkit (nvcc) -> using sdpa"
fi
echo ">>> attn_implementation = $ATTN"
sed -i -E "s|^attn_implementation:.*|attn_implementation: \"$ATTN\"|" \
    config/llama1b_bm25_devset.yaml config/llama1b_bert_devset.yaml

# 4. Inference on dev set (BM25 then BERT) -> exp/inference/devset/
echo ">>> [1/2] BM25 baseline on dev set ..."
python run_inference_devset.py --tid llama1b_bm25_devset --batch_size 16

echo ">>> [2/2] BERT baseline on dev set ..."
python run_inference_devset.py --tid llama1b_bert_devset --batch_size 16

echo "=================================================="
echo "DONE @ $(date). Dev-set inference files:"
ls -la exp/inference/devset/ || true
echo "=================================================="
