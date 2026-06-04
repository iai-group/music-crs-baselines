#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=mcrs-eval
#SBATCH --output=logs/mcrs_eval_%j.out

set -euo pipefail

BASE=/mnt/beegfs/home/vsetty/repos/music-crs-baselines
EVAL=/mnt/beegfs/home/vsetty/repos/music-crs-evaluator
mkdir -p "$BASE/logs"
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy

echo "Node: $(hostname) | Date: $(date)"
cd "$EVAL"

# 1. Evaluator venv (Python 3.11 -> prebuilt wheels)
RECREATE=1
if [ -d .venv ]; then
    PYV=$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo none)
    [ "$PYV" = "3.11" ] && RECREATE=0 || echo "recreating venv (was $PYV)"
fi
[ "$RECREATE" = 1 ] && { rm -rf .venv; uv venv .venv --python=3.11; }
source .venv/bin/activate
# Install only the deps actually used by evaluate_devset.py / metrics.
# (requirments.txt also lists google-genai, but NO file imports it -- there is
#  no LLM-as-judge in this repo; all metrics are deterministic.)
uv pip install datasets pandas numpy scipy tqdm

# 2. Ground truth for the dev set
echo ">>> Building ground truth ..."
python make_ground_truth.py

# 3. Pull in the dev predictions produced by the baseline runs
mkdir -p exp/inference/devset
for tid in llama1b_bm25_devset llama1b_bert_devset llama1b_splade_devset llama1b_splade_tags_devset llama1b_splade_rerank_devset; do
    if [ -f "$BASE/exp/inference/devset/$tid.json" ]; then
        cp "$BASE/exp/inference/devset/$tid.json" exp/inference/devset/
        echo "  staged $tid"
    else
        echo "  (skip $tid - not produced yet)"
    fi
done

# 4. Evaluate each available prediction file
for tid in llama1b_bm25_devset llama1b_bert_devset llama1b_splade_devset llama1b_splade_tags_devset llama1b_splade_rerank_devset; do
    [ -f "exp/inference/devset/$tid.json" ] || continue
    echo ">>> Evaluating $tid ..."
    python evaluate_devset.py --eval_dataset devset --tid "$tid"
done

# 5. Print the scores
echo "=================================================="
echo "DEV-SET SCORES"
for tid in llama1b_bm25_devset llama1b_bert_devset llama1b_splade_devset llama1b_splade_tags_devset llama1b_splade_rerank_devset; do
    [ -f "exp/scores/devset/$tid.json" ] || continue
    echo "--- $tid ---"; cat "exp/scores/devset/$tid.json"; echo
done
echo "=================================================="
