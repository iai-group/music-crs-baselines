#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
##SBATCH --nodelist=gorina9
#SBATCH --mem=300G
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcrs-rerank-dev
#SBATCH --output=logs/mcrs_rerank_dev_%j.out

set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy

echo "Node : $(hostname) | Date : $(date) | GPUs : ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

# 1. Reuse the 3.11 venv (editable mcrs install -> picks up rerank_modules)
RECREATE=1
if [ -d .venv ]; then
    PYV=$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo none)
    [ "$PYV" = "3.11" ] && RECREATE=0 || echo "recreating venv (was $PYV)"
fi
[ "$RECREATE" = 1 ] && { rm -rf .venv; uv venv .venv --python=3.11; }
source .venv/bin/activate
[ -e README.md ] || ln -s readme.md README.md
uv pip install -e . >/dev/null
uv pip install huggingface_hub >/dev/null

# 2. Fetch dataset + all models/embeddings used by the reranker (fail fast)
echo ">>> Fetching dev dataset + embeddings + encoders ..."
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for label, name, split in [
    ("Dev set",          "talkpl-ai/TalkPlayData-Challenge-Dataset", "test"),
    ("Track metadata",   "talkpl-ai/TalkPlayData-Challenge-Track-Metadata", None),
    ("User metadata",    "talkpl-ai/TalkPlayData-Challenge-User-Metadata", None),
    ("Track embeddings", "talkpl-ai/TalkPlayData-Challenge-Track-Embeddings", None),
    ("User embeddings",  "talkpl-ai/TalkPlayData-Challenge-User-Embeddings", None),
]:
    ds = load_dataset(name, split=split) if split else load_dataset(name)
    print(f"  OK {label}", flush=True)
for repo in ["meta-llama/Llama-3.2-1B-Instruct",
             "naver/splade-cocondenser-ensembledistil",
             "Qwen/Qwen3-Embedding-0.6B",
             "laion/clap-htsat-unfused"]:
    snapshot_download(repo_id=repo); print(f"  OK model: {repo}", flush=True)
print("DATA READY", flush=True)
PY

# 3. Isolated working dir (hardcoded `rm -rf cache` + exp/ must not collide)
RUNDIR="$REPO/.rerank_run"
rm -rf "$RUNDIR"; mkdir -p "$RUNDIR"
cp "$REPO/run_inference_devset.py" "$RUNDIR/"
cp -r "$REPO/config" "$RUNDIR/config"
sed -i -E "s|^attn_implementation:.*|attn_implementation: \"sdpa\"|" "$RUNDIR/config/llama1b_splade_rerank_devset.yaml"
cd "$RUNDIR"

# 4. SPLADE first stage + hybrid fusion reranker on the dev set
echo ">>> SPLADE + fusion-rerank inference on dev set ..."
python run_inference_devset.py --tid llama1b_splade_rerank_devset --batch_size 16

mkdir -p "$REPO/exp/inference/devset"
cp "$RUNDIR/exp/inference/devset/llama1b_splade_rerank_devset.json" "$REPO/exp/inference/devset/"
echo "DONE @ $(date)."
ls -la "$REPO/exp/inference/devset/llama1b_splade_rerank_devset.json"
