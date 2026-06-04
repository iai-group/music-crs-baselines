#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
##SBATCH --nodelist=gorina9
#SBATCH --mem=300G
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcrs-splade-tags
#SBATCH --output=logs/mcrs_splade_tags_dev_%j.out

set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy

echo "Node : $(hostname) | Date : $(date) | GPUs : ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

# 1. Reuse the 3.11 venv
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

# 2. Fetch dev dataset + models
echo ">>> Fetching dev dataset + models ..."
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for label, name, split in [
    ("Dev set",        "talkpl-ai/TalkPlayData-Challenge-Dataset", "test"),
    ("Track metadata", "talkpl-ai/TalkPlayData-Challenge-Track-Metadata", None),
    ("User metadata",  "talkpl-ai/TalkPlayData-Challenge-User-Metadata", None),
]:
    load_dataset(name, split=split) if split else load_dataset(name)
    print(f"  OK {label}", flush=True)
for repo in ["meta-llama/Llama-3.2-1B-Instruct", "naver/splade-cocondenser-ensembledistil"]:
    snapshot_download(repo_id=repo); print(f"  OK model: {repo}", flush=True)
print("DATA READY", flush=True)
PY

# 3. Isolated working dir (avoid `rm -rf cache` / exp collisions with other jobs)
RUNDIR="$REPO/.splade_tags_run"
rm -rf "$RUNDIR"; mkdir -p "$RUNDIR"
cp "$REPO/run_inference_devset.py" "$RUNDIR/"
cp -r "$REPO/config" "$RUNDIR/config"
sed -i -E "s|^attn_implementation:.*|attn_implementation: \"sdpa\"|" "$RUNDIR/config/llama1b_splade_tags_devset.yaml"
cd "$RUNDIR"

# 4. SPLADE first stage with tag_list added to the indexed fields
echo ">>> SPLADE(+tag_list) inference on dev set ..."
python run_inference_devset.py --tid llama1b_splade_tags_devset --batch_size 16

mkdir -p "$REPO/exp/inference/devset"
cp "$RUNDIR/exp/inference/devset/llama1b_splade_tags_devset.json" "$REPO/exp/inference/devset/"
echo "DONE @ $(date)."
ls -la "$REPO/exp/inference/devset/llama1b_splade_tags_devset.json"
