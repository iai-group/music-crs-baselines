#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=300G
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcrs-smoke
#SBATCH --output=logs/mcrs_smoke_%j.out

# Fast end-to-end smoke test for a config, before launching a full run.
# Usage: TID=<config_name> sbatch run_smoke.slurm
set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy
TID="${TID:-llama1b_splade_rerank_devset}"

echo "Node : $(hostname) | Date : $(date) | TID=$TID"
nvidia-smi || true

# venv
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

# prefetch a superset of models/embeddings so smoke works for any current config
echo ">>> Fetching datasets + models ..."
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for name, split in [
    ("talkpl-ai/TalkPlayData-Challenge-Dataset", "test"),
    ("talkpl-ai/TalkPlayData-Challenge-Track-Metadata", None),
    ("talkpl-ai/TalkPlayData-Challenge-User-Metadata", None),
    ("talkpl-ai/TalkPlayData-Challenge-Track-Embeddings", None),
    ("talkpl-ai/TalkPlayData-Challenge-User-Embeddings", None),
]:
    load_dataset(name, split=split) if split else load_dataset(name)
for repo in ["meta-llama/Llama-3.2-1B-Instruct", "naver/splade-cocondenser-ensembledistil",
             "Qwen/Qwen3-Embedding-0.6B", "laion/clap-htsat-unfused"]:
    try:
        snapshot_download(repo_id=repo)
    except Exception as e:
        print(f"  (prefetch skip {repo}: {e})", flush=True)
print("DATA READY", flush=True)
PY

# isolated dir (hardcoded `rm -rf cache` in nothing here, but the reranker/splade
# build caches under ./cache; keep it separate from full runs)
RUNDIR="$REPO/.smoke_run_${SLURM_JOB_ID:-$$}"
rm -rf "$RUNDIR"; mkdir -p "$RUNDIR"
cp "$REPO/smoke_test.py" "$RUNDIR/"
cp -r "$REPO/config" "$RUNDIR/config"
sed -i -E "s|^attn_implementation:.*|attn_implementation: \"sdpa\"|" "$RUNDIR"/config/*.yaml
cd "$RUNDIR"

echo ">>> SMOKE TEST: $TID"
python smoke_test.py --tid "$TID" --n "${N:-50}" --out "$REPO/exp/scores/smoke/${TID}.json"
echo ">>> smoke finished @ $(date)"
echo "--- smoke score json ---"; cat "$REPO/exp/scores/smoke/${TID}.json" 2>/dev/null; echo
