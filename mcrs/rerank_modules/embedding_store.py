"""Precomputed embedding stores for reranking.

Loads the challenge-provided track and user embeddings into aligned matrices so
the reranker can score candidates without re-encoding the catalogue. Per-field
matrices are cached to disk (as fp32 tensors) for fast reuse across runs.

Track embeddings: `talkpl-ai/TalkPlayData-Challenge-Track-Embeddings`
  fields: audio-laion_clap, image-siglip2, cf-bpr,
          attributes-qwen3_embedding_0.6b, lyrics-qwen3_embedding_0.6b,
          metadata-qwen3_embedding_0.6b
User embeddings: `talkpl-ai/TalkPlayData-Challenge-User-Embeddings` (cf-bpr)
"""
import os
import json
from typing import Dict, List, Optional

import torch
from datasets import load_dataset, concatenate_datasets


def _stack_embeddings(column) -> torch.Tensor:
    """Stack a dataset column of variable-length vectors into a [N, dim] fp32
    tensor. Some tracks have missing/empty embeddings for a given modality
    (e.g. no audio); those rows are filled with zeros (they score 0)."""
    dim = next((len(v) for v in column if v is not None and len(v) > 0), 0)
    mat = torch.zeros(len(column), dim, dtype=torch.float32)
    if dim == 0:
        return mat
    for i, v in enumerate(column):
        if v is not None and len(v) == dim:
            mat[i] = torch.tensor(v, dtype=torch.float32)
    return mat


class TrackEmbeddingStore:
    """Holds precomputed per-field track-embedding matrices aligned by track_id.

    For each requested field, exposes a [num_tracks, dim] fp32 tensor (on the
    chosen device) plus a track_id -> row-index map, so the reranker can gather
    candidate rows by id.
    """
    def __init__(self,
        dataset_name: str,
        fields: List[str],
        split_types: List[str] = ["all_tracks"],
        cache_dir: str = "./cache",
        device: str = "cpu",
    ) -> None:
        self.dataset_name = dataset_name
        self.fields = list(fields)
        self.split_types = split_types
        self.cache_dir = cache_dir
        self.device = device
        self.index_dir = os.path.join(cache_dir, "rerank_emb", "_".join(split_types))
        self.track_ids: List[str] = []
        self.row_of: Dict[str, int] = {}
        self.matrices: Dict[str, torch.Tensor] = {}
        self._load()

    def _load(self) -> None:
        ids_path = os.path.join(self.index_dir, "track_ids.json")
        have_cache = os.path.exists(ids_path) and all(
            os.path.exists(os.path.join(self.index_dir, f"field__{f}.pt")) for f in self.fields
        )
        if have_cache:
            self.track_ids = json.load(open(ids_path))
            for f in self.fields:
                self.matrices[f] = torch.load(
                    os.path.join(self.index_dir, f"field__{f}.pt"), map_location=self.device
                )
        else:
            self._build_and_cache()
        self.row_of = {tid: i for i, tid in enumerate(self.track_ids)}

    def _build_and_cache(self) -> None:
        ds = load_dataset(self.dataset_name)
        ds = concatenate_datasets([ds[s] for s in self.split_types])
        self.track_ids = list(ds["track_id"])
        os.makedirs(self.index_dir, exist_ok=True)
        with open(os.path.join(self.index_dir, "track_ids.json"), "w") as fh:
            json.dump(self.track_ids, fh)
        for f in self.fields:
            mat = _stack_embeddings(ds[f])
            torch.save(mat, os.path.join(self.index_dir, f"field__{f}.pt"))
            self.matrices[f] = mat.to(self.device)

    def dim(self, field: str) -> int:
        return self.matrices[field].shape[1]

    def gather(self, field: str, track_ids: List[str]) -> torch.Tensor:
        """Return [len(track_ids), dim] matrix of rows for the given ids.

        Rows for unknown ids are zero vectors (they simply score 0).
        """
        mat = self.matrices[field]
        rows = torch.zeros(len(track_ids), mat.shape[1], dtype=mat.dtype, device=mat.device)
        for i, tid in enumerate(track_ids):
            j = self.row_of.get(tid)
            if j is not None:
                rows[i] = mat[j]
        return rows


class UserEmbeddingStore:
    """Holds precomputed per-user embeddings (e.g. cf-bpr), keyed by user_id."""
    def __init__(self,
        dataset_name: str,
        field: str = "cf-bpr",
        split_types: Optional[List[str]] = None,
        cache_dir: str = "./cache",
        device: str = "cpu",
    ) -> None:
        self.dataset_name = dataset_name
        self.field = field
        self.cache_dir = cache_dir
        self.device = device
        self.user_vec: Dict[str, torch.Tensor] = {}
        self.dim: Optional[int] = None
        self._load(split_types)

    def _load(self, split_types: Optional[List[str]]) -> None:
        ds = load_dataset(self.dataset_name)
        if split_types is None:
            split_types = list(ds.keys())
        ds = concatenate_datasets([ds[s] for s in split_types if s in ds])
        ids = ds["user_id"]
        mat = _stack_embeddings(ds[self.field])
        self.dim = mat.shape[1]
        for i, uid in enumerate(ids):
            # skip users whose embedding is missing (all-zero row)
            if mat[i].abs().sum() > 0:
                self.user_vec[str(uid)] = mat[i].to(self.device)

    def get(self, user_id: Optional[str]) -> Optional[torch.Tensor]:
        if user_id is None:
            return None
        return self.user_vec.get(str(user_id))
