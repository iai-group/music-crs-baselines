"""Hybrid multi-signal fusion reranker (second stage).

Reorders a first-stage candidate pool by fusing complementary signals:

  - lexical     : first-stage rank (no retrieval-API change needed)
  - dense_text  : Qwen3 query embedding vs precomputed track text embeddings
                  (lyrics / metadata / attributes)
  - audio_text  : CLAP text query vs precomputed audio embeddings ("sounds like")
  - cf          : user cf-bpr embedding vs track cf-bpr embedding (personalization)

Fusion is either per-query min-max-normalized weighted sum (default) or RRF.
Every signal degrades gracefully: if its model can't load or its dimension does
not match the track field, it is dropped and the remaining weights renormalize,
so the reranker never crashes a run (worst case it preserves first-stage order).
"""
from typing import Dict, List, Optional, Any

import torch
import torch.nn.functional as F

from .embedding_store import TrackEmbeddingStore, UserEmbeddingStore


class FusionReranker:
    def __init__(self, config: Dict[str, Any], cache_dir: str = "./cache", device: str = "cpu"):
        self.device = device
        self.cache_dir = cache_dir
        self.fusion = config.get("fusion", "weighted_sum")
        self.rrf_k = int(config.get("rrf_k", 60))
        self.track_split_types = config.get("track_split_types", ["all_tracks"])

        raw_signals = config.get("signals", [{"name": "lexical", "kind": "lexical", "weight": 1.0}])
        # which track-embedding fields we actually need to load
        track_fields = sorted({s["field"] for s in raw_signals
                               if s["kind"] in ("dense_text", "audio_text", "cf")})
        self.track_store = None
        if track_fields:
            self.track_store = TrackEmbeddingStore(
                config["embeddings_dataset"], track_fields,
                split_types=self.track_split_types, cache_dir=cache_dir, device=device,
            )
        self.user_store = None
        self._encoders: Dict[str, Any] = {}   # model_name -> encoder (shared)
        self.signals: List[Dict[str, Any]] = []

        for s in raw_signals:
            kind, name, w = s["kind"], s["name"], float(s.get("weight", 1.0))
            if w <= 0:
                continue
            if kind == "lexical":
                self.signals.append({"name": name, "kind": kind, "weight": w})
            elif kind in ("dense_text", "audio_text"):
                enc = self._get_encoder(kind, s.get("model"), device)
                if enc is None:
                    continue
                if enc.dim != self.track_store.dim(s["field"]):
                    print(f"[reranker] skip '{name}': query dim {enc.dim} != "
                          f"track field '{s['field']}' dim {self.track_store.dim(s['field'])}")
                    continue
                self.signals.append({"name": name, "kind": kind, "weight": w,
                                     "field": s["field"], "encoder": enc})
            elif kind == "cf":
                if self.user_store is None:
                    try:
                        self.user_store = UserEmbeddingStore(
                            config["user_embeddings_dataset"], field=s["field"],
                            cache_dir=cache_dir, device=device)
                    except Exception as e:
                        print(f"[reranker] skip '{name}': user embeddings unavailable ({e})")
                        continue
                if self.user_store.dim != self.track_store.dim(s["field"]):
                    print(f"[reranker] skip '{name}': user dim {self.user_store.dim} != "
                          f"track dim {self.track_store.dim(s['field'])}")
                    continue
                self.signals.append({"name": name, "kind": kind, "weight": w, "field": s["field"]})
        print(f"[reranker] active signals: {[s['name'] for s in self.signals]} | fusion={self.fusion}")

    def _get_encoder(self, kind: str, model_name: Optional[str], device: str):
        key = model_name or kind
        if key in self._encoders:
            return self._encoders[key]
        try:
            if kind == "dense_text":
                from .query_encoders import Qwen3TextEncoder
                enc = Qwen3TextEncoder(model_name or "Qwen/Qwen3-Embedding-0.6B", device=device)
            else:
                from .query_encoders import ClapTextEncoder
                enc = ClapTextEncoder(model_name or "laion/clap-htsat-unfused", device=device)
        except Exception as e:
            print(f"[reranker] failed to load {kind} encoder '{model_name}': {e}")
            enc = None
        self._encoders[key] = enc
        return enc

    def _fuse(self, comp: Dict[str, torch.Tensor], weights: Dict[str, float], n: int) -> torch.Tensor:
        device = next(iter(comp.values())).device if comp else self.device
        if self.fusion == "rrf":
            acc = torch.zeros(n, device=device)
            for name, raw in comp.items():
                order = torch.argsort(raw, descending=True)
                rank = torch.empty(n, device=device)
                rank[order] = torch.arange(n, dtype=torch.float32, device=device)
                acc += weights[name] / (self.rrf_k + rank + 1.0)
            return acc
        # weighted sum of per-signal min-max normalized scores
        acc = torch.zeros(n, device=device)
        total_w = 0.0
        for name, raw in comp.items():
            mn, mx = raw.min(), raw.max()
            norm = (raw - mn) / (mx - mn) if mx > mn else torch.zeros(n, device=device)
            acc += weights[name] * norm
            total_w += weights[name]
        return acc / total_w if total_w > 0 else acc

    @torch.no_grad()
    def batch_rerank(self, queries: List[str], batch_candidates: List[List[str]],
                     user_ids: List[Optional[str]], topk: int = 20) -> List[List[str]]:
        weights = {s["name"]: s["weight"] for s in self.signals}
        # pre-encode queries once per text encoder
        q_emb: Dict[str, torch.Tensor] = {}
        for s in self.signals:
            if s["kind"] in ("dense_text", "audio_text"):
                q_emb[s["name"]] = s["encoder"].encode(queries).to(self.device)

        results: List[List[str]] = []
        for b, cands in enumerate(batch_candidates):
            n = len(cands)
            if n == 0:
                results.append([])
                continue
            comp: Dict[str, torch.Tensor] = {}
            for s in self.signals:
                name, kind = s["name"], s["kind"]
                if kind == "lexical":
                    # higher score for better (earlier) first-stage rank
                    comp[name] = torch.arange(n, 0, -1, dtype=torch.float32, device=self.device)
                elif kind in ("dense_text", "audio_text"):
                    rows = F.normalize(self.track_store.gather(s["field"], cands), p=2, dim=1)
                    comp[name] = rows @ q_emb[name][b]
                elif kind == "cf":
                    uv = self.user_store.get(user_ids[b])
                    if uv is None:
                        continue  # unknown user -> signal absent, weights renormalize
                    rows = self.track_store.gather(s["field"], cands)
                    comp[name] = rows @ uv
            fused = self._fuse(comp, weights, n)
            order = torch.argsort(fused, descending=True)[:topk].tolist()
            results.append([cands[i] for i in order])
        return results
