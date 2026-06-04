#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
##SBATCH --nodelist=gorina9
#SBATCH --mem=300G
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcrs-blindA
#SBATCH --output=logs/mcrs_%j.out

set -euo pipefail

REPO=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
cd "$REPO"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"   # uv

echo "=================================================="
echo "Node : $(hostname) | Date : $(date)"
echo "GPUs : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "=================================================="
nvidia-smi || true

# ---------------------------------------------------------------
# 1. CUDA toolkit (nvcc) for compiling flash-attn
# ---------------------------------------------------------------
source /etc/profile.d/modules.sh 2>/dev/null || true
for m in cuda cuda12 cuda/12.4 cuda/12.2 cuda/12.1 CUDA; do
    module load "$m" 2>/dev/null && { echo "Loaded module: $m"; break; } || true
done
if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda /usr/local/cuda-12.* /usr/local/cuda-*; do
        [ -x "$d/bin/nvcc" ] && { export CUDA_HOME="$d"; export PATH="$d/bin:$PATH"; echo "CUDA toolkit: $d"; break; }
    done
fi
echo "nvcc: $(command -v nvcc || echo MISSING)"
nvcc --version 2>/dev/null | tail -2 || echo "WARNING: nvcc not found"

# ---------------------------------------------------------------
# 2. Python env (uv, Python 3.11 -> prebuilt wheels, no source builds)
# ---------------------------------------------------------------
RECREATE=1
if [ -d .venv ]; then
    PYV=$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo none)
    [ "$PYV" = "3.11" ] && RECREATE=0 || echo "existing venv is Python $PYV -> recreating"
fi
[ "$RECREATE" = 1 ] && { rm -rf .venv; uv venv .venv --python=3.11; }
source .venv/bin/activate

# pyproject declares readme="README.md" but repo ships lowercase readme.md
[ -e README.md ] || ln -s readme.md README.md

echo ">>> Installing package + deps ..."
uv pip install -e .
uv pip install huggingface_hub

# ---------------------------------------------------------------
# 3. Fail fast: fetch datasets + models BEFORE the long build
#    (uses HF cache if already present; needs internet otherwise)
# ---------------------------------------------------------------
echo ">>> Fetching datasets + models ..."
python - <<'PY'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for label, name, split in [
    ("Blind A",        "talkpl-ai/TalkPlayData-Challenge-Blind-A", "test"),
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

# ---------------------------------------------------------------
# 4. Attention impl: flash-attn if a CUDA toolkit is available to
#    compile it, otherwise fall back to sdpa so the submission still
#    completes. (GPU nodes here ship no nvcc / CUDA toolkit.)
# ---------------------------------------------------------------
ATTN="sdpa"
if python -c "import flash_attn" 2>/dev/null; then
    ATTN="flash_attention_2"; echo "flash-attn already installed -> using flash_attention_2"
elif command -v nvcc >/dev/null 2>&1; then
    echo ">>> nvcc found -> attempting flash-attn build ..."
    uv pip install ninja
    export MAX_JOBS=${SLURM_CPUS_PER_TASK:-16}
    if uv pip install flash-attn --no-build-isolation && python -c "import flash_attn" 2>/dev/null; then
        ATTN="flash_attention_2"
    else
        echo "WARNING: flash-attn build failed -> falling back to sdpa"
    fi
else
    echo "No CUDA toolkit (nvcc) on this node -> using sdpa attention"
fi
echo ">>> attn_implementation = $ATTN"
sed -i -E "s|^attn_implementation:.*|attn_implementation: \"$ATTN\"|" \
    config/llama1b_bm25_blindset_A.yaml config/llama1b_bert_blindset_A.yaml
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.is_available())"

# ---------------------------------------------------------------
# 5. Inference on Blind A  (BM25 then BERT)
# ---------------------------------------------------------------
echo ">>> [1/2] BM25 baseline on Blind A ..."
python run_inference_blindset.py --tid llama1b_bm25_blindset_A --eval_dataset blindset_A --batch_size 16

echo ">>> [2/2] BERT baseline on Blind A ..."
python run_inference_blindset.py --tid llama1b_bert_blindset_A --eval_dataset blindset_A --batch_size 16

echo "=================================================="
echo "DONE @ $(date). Submission files:"
ls -la exp/inference/blindset_A/ || true
echo "=================================================="
