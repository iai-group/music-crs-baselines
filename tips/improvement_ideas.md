# Improvement Ideas — Leveraging Precomputed Embeddings & Reranking

Notes on how to push the Music-CRS baseline beyond first-stage BM25/BERT/SPLADE
retrieval, using the assets the challenge already ships. These are design
sketches / a backlog — not all implemented yet.

---

## Available assets

The challenge provides a parallel embeddings dataset keyed by the same
`track_id` as the catalogue, plus per-user collaborative embeddings:

**`talkpl-ai/TalkPlayData-Challenge-Track-Embeddings`** (47,071 `all_tracks`, 7,405 `test_tracks`):

| Field | Modality | Query-side encoder available |
|---|---|---|
| `lyrics-qwen3_embedding_0.6b` | text (lyrics) | `Qwen/Qwen3-Embedding-0.6B` |
| `metadata-qwen3_embedding_0.6b` | text (metadata) | `Qwen/Qwen3-Embedding-0.6B` |
| `attributes-qwen3_embedding_0.6b` | text (tags/attrs) | `Qwen/Qwen3-Embedding-0.6B` |
| `audio-laion_clap` | audio | CLAP text tower (`laion/clap-htsat-*`) |
| `image-siglip2` | album-art image | SigLIP2 text tower |
| `cf-bpr` | collaborative filtering | — (pair with user `cf-bpr`) |

**`talkpl-ai/TalkPlayData-Challenge-User-Embeddings`**: `cf-bpr` per user
(`train` 8,591, `test_warm` 371, `test_cold` 129).

Also unused in the current `corpus_types`: `tag_list`, `popularity`, `duration`.

**Key property:** the *track side is already encoded*. Unlike BM25/BERT/SPLADE
there is **no 47k-catalogue indexing step** — you only encode the *query* into
the matching space and dot-product against the precomputed matrix. This makes
all of the ideas below cheap to add.

---

## Idea 1 — kNN candidate-set expansion (recall booster)

**Problem:** first-stage retrieval (lexical or single-vector dense) can miss
relevant tracks that are *similar in sound or lyrical content* but worded
differently in metadata.

**Idea:** after first-stage retrieval returns the top-`k` tracks, **expand the
candidate set with the nearest neighbours of those tracks** in embedding space
before reranking:

```
seeds      = first_stage.retrieve(query, topk=k)          # e.g. k=20
neighbours = []
for t in seeds:
    neighbours += knn(track_emb[t], track_emb_matrix, n=10)   # lyrics + audio spaces
candidates = dedup(seeds + neighbours)                    # e.g. ~100-200 tracks
final      = reranker.rerank(query, candidates, topk=20)
```

- Use **`lyrics-qwen3_embedding_0.6b`** (and/or `audio-laion_clap`) for the kNN
  — "more songs like these, by lyrical theme / by sound".
- Neighbours can be precomputed once: a single `[47071 x 47071]` cosine top-N
  table, or an on-the-fly FAISS / `torch.topk` over the matrix (47k is tiny).
- Tunable: number of seeds, neighbours per seed, which embedding space(s),
  whether to union across spaces.
- **Why it helps:** raises recall@k of the candidate pool so the reranker has
  better material to work with — addresses the "static list" limitation the
  challenge calls out.
- **Risk:** topical drift / lower precision if expanded too aggressively; gate
  neighbour count and let the reranker prune.

---

## Idea 2 — Hybrid multi-signal fusion reranker (second stage)

Rerank the candidate pool by **fusing complementary signals**, none of which is
sufficient alone:

| Signal | Source | Captures |
|---|---|---|
| Lexical | first-stage SPLADE/BM25 score | exact term / entity matches |
| Dense text | `Qwen3-Embedding-0.6B` query · `lyrics/metadata` track emb | semantic / lyrical relevance |
| Audio | CLAP text tower · `audio-laion_clap` | "sounds like" |
| Personalization | user `cf-bpr` · track `cf-bpr` | taste fit for this user |

**Fusion options:**
- **RRF** (Reciprocal Rank Fusion): `sum_s 1/(60 + rank_s(t))` — rank-based,
  scale-free, robust, no per-signal normalization needed.
- **Weighted sum** of min-max-normalized per-signal scores — interpretable,
  tunable weights per signal (set in config).

**Integration:** keep the first stage for recall (retrieve top-`pool`, e.g.
100), then rerank to top-20. Add a reranker hook in `CRS_BASELINE.batch_chat()`
after retrieval; make it config-driven and modular like `retrieval_type`.
cf-bpr only contributes when the `user_id` has an embedding (warm/cold test
users); otherwise redistribute its weight.

---

## Idea 3 — Cross-encoder reranker (text relevance, second stage)

A **cross-encoder** scores each `(query, track-text)` pair jointly (full
attention over both), which is more accurate than bi-encoder cosine for the
*textual* relevance signal.

- **Models (already in the local HF cache):** `BAAI/bge-reranker-v2-m3`,
  `BAAI/bge-reranker-v2-gemma`. Also viable: `Qwen3-Reranker`, `mxbai-rerank`.
- **Doc text:** the stringified track metadata (`track_name`, `artist_name`,
  `album_name`, `release_date`, + optionally `tag_list` / a lyrics snippet).
- **Where it fits:** as the *text* component of the fusion reranker (Idea 2) —
  replace or augment the dense-text signal with the cross-encoder score. It is
  the most accurate text signal but **cannot** consume audio / cf-bpr / image
  embeddings, so it complements rather than replaces multimodal fusion.
- **Cost:** `pool` forward passes per turn (e.g. 100 candidates). Fine on an
  A100 for `pool <= 100`; batch the pairs. Heavier than bi-encoder cosine, so
  keep the candidate pool bounded (pairs nicely with kNN expansion capped at
  ~100-200).
- **Recipe:**
  ```
  cands = first_stage.retrieve(query, topk=pool)
  pairs = [(query_text, track_text(t)) for t in cands]
  scores = cross_encoder(pairs)            # [pool]
  final  = [t for t,_ in sorted(zip(cands, scores), key=score, reverse=True)][:20]
  ```

---

## Suggested ordering

1. Qwen3 dense retriever over precomputed `lyrics`/`metadata` embeddings
   (biggest single win, near-zero indexing cost).
2. Cross-encoder reranker (Idea 3) on top — strong text reranking, models cached.
3. kNN candidate expansion (Idea 1) to feed the reranker better recall.
4. Fuse in `cf-bpr` personalization + CLAP audio (Idea 2) for the multimodal lift.

All should be implemented as modular, config-selectable components (like the
`retrieval_type: "splade"` backend) so they work for the dev set and Blind A /
Blind B without code changes.
