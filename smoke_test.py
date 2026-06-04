"""Fast smoke test + retrieval mini-eval for a config.

Samples the first N dev sessions (all 8 turns), builds the CRS (LM + retrieval
index / reranker embedding store -> exercises the crash-prone paths), then runs
first-stage retrieval and (if configured) the reranker, and reports nDCG@{1,10,20}
+ catalog diversity for BOTH the first-stage and reranked orders on the SAME
sample. Generation is skipped (nDCG doesn't need it), so this is quick.

Usage:
    python smoke_test.py --tid <config> --n 50 [--out exp/scores/smoke/<tid>.json]
Exits non-zero on any crash; prints "SMOKE OK" on success.
"""
import argparse
import json
import math
import os

import pandas as pd
import torch
from omegaconf import OmegaConf
from datasets import load_dataset
from mcrs import load_crs_baseline


def ndcg_at_k(preds, gt, k):
    """nDCG@k for a single relevant item (matches the official evaluator)."""
    dcg = 0.0
    for i, p in enumerate(preds[:k], start=1):
        if p == gt:
            dcg += 1.0 / math.log2(i + 1)
    idcg = 1.0 / math.log2(2)  # one relevant item
    return dcg / idcg


def build_turns(item, music_crs):
    """Yield (retrieval_input, gt_track_id, user_id) for each of the 8 turns."""
    conv = pd.DataFrame(item["conversations"])
    for turn in range(1, 9):
        hist = conv[conv["turn_number"] < turn]
        cur = conv[conv["turn_number"] == turn]
        if len(cur) < 2:
            continue
        memory = []
        for row in hist.to_dict(orient="records"):
            role, content = row["role"], row["content"]
            if role == "music":
                role, content = "assistant", music_crs.item_db.id_to_metadata(content)
            memory.append({"role": role, "content": content})
        user_query = cur.iloc[0]["content"]          # user utterance
        gt_track = cur.iloc[1]["content"]            # ground-truth track id (music row)
        memory.append({"role": "user", "content": user_query})
        retrieval_input = "\n".join(f"{m['role']}: {m['content']}" for m in memory)
        yield retrieval_input, gt_track, item["user_id"]


def score(name, ordered_lists, gts, catalog_size):
    rows = {f"ndcg@{k}": sum(ndcg_at_k(p, g, k) for p, g in zip(ordered_lists, gts)) / len(gts)
            for k in (1, 10, 20)}
    recs = {t for lst in ordered_lists for t in lst}
    rows["catalog_diversity"] = len(recs) / catalog_size
    print(f"  {name:<22} " + "  ".join(f"{k}={v:.4f}" for k, v in rows.items()), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tid", required=True)
    ap.add_argument("--n", type=int, default=50, help="number of sessions to sample")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = OmegaConf.load(f"config/{args.tid}.yaml")
    reranker_cfg = OmegaConf.to_container(config.reranker, resolve=True) if config.get("reranker") else None
    print(f">>> [smoke] tid={args.tid} retrieval={config.retrieval_type} "
          f"reranker={'on' if reranker_cfg else 'off'} n_sessions={args.n}", flush=True)
    crs = load_crs_baseline(
        lm_type=config.lm_type, retrieval_type=config.retrieval_type,
        item_db_name=config.item_db_name, user_db_name=config.user_db_name,
        track_split_types=config.track_split_types, user_split_types=config.user_split_types,
        corpus_types=config.corpus_types, cache_dir=config.cache_dir, device=config.device,
        attn_implementation=config.attn_implementation, dtype=torch.bfloat16,
        reranker=reranker_cfg, rerank_pool=config.get("rerank_pool", 100),
        final_topk=config.get("final_topk", 20),
    )

    db = load_dataset(config.test_dataset_name, split="test")
    retrieval_inputs, gts, user_ids = [], [], []
    for item in list(db)[:args.n]:
        for rinput, gt, uid in build_turns(item, crs):
            retrieval_inputs.append(rinput); gts.append(gt); user_ids.append(uid)
    print(f">>> [smoke] {len(gts)} turns from {args.n} sessions; running retrieval ...", flush=True)

    pooled = crs.retrieval.batch_text_to_item_retrieval(retrieval_inputs, topk=crs.first_stage_topk)
    first_stage = [p[:crs.final_topk] for p in pooled]

    catalog_size = len(crs.retrieval.track_ids) if hasattr(crs.retrieval, "track_ids") else 47071
    print(">>> [smoke] mini-eval (same sample):", flush=True)
    out = {"tid": args.tid, "n_sessions": args.n, "n_turns": len(gts)}
    out["first_stage"] = score(f"{config.retrieval_type} (1st stage)", first_stage, gts, catalog_size)
    if crs.reranker is not None:
        reranked = crs.reranker.batch_rerank(retrieval_inputs, pooled, user_ids, topk=crs.final_topk)
        out["reranked"] = score("+ fusion rerank", reranked, gts, catalog_size)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
    print("SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
