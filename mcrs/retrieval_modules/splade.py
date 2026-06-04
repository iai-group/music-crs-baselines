"""SPLADE v2 sparse-embedding retrieval for music track metadata.

This module encodes selected metadata fields into SPLADE sparse term-importance
vectors (over the encoder vocabulary) using a masked-language-model head,
caches the document matrix to disk, and retrieves items for a query via the
SPLADE dot-product score.

SPLADE representation for a piece of text:
    logits  = MLM(text).logits                      # [seq_len, vocab]
    weights = log(1 + relu(logits)) * attention_mask # gated, non-negative
    vector  = max over the sequence dimension        # [vocab]
Relevance(query, doc) = <vector_query, vector_doc>.

The module mirrors the BERT_MODEL interface (same constructor signature and the
same `text_to_item_retrieval` / `batch_text_to_item_retrieval` methods), so it
is a drop-in retrieval backend selectable via `retrieval_type: "splade"` for any
dataset — dev set or Blind A alike.
"""
import os
import json
from typing import List, Tuple, Dict

import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForMaskedLM


class SPLADE_MODEL:
    """SPLADE v2 sparse-embedding retriever over track metadata.

    Builds a sparse-vector index from the configured corpus fields and provides
    text-to-item retrieval via the SPLADE dot-product score. The document matrix
    is held on the compute device for fast scoring; the catalogue (~47k tracks)
    fits comfortably in GPU memory at fp16.
    """
    def __init__(self,
        dataset_name,
        split_types,
        corpus_types,
        cache_dir: str = "./cache",
        model_name: str = "naver/splade-cocondenser-ensembledistil",
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 256,
    ) -> None:
        """Initialize the SPLADE retriever.
        Args:
            dataset_name: Hugging Face dataset name containing track metadata.
            split_types: Dataset splits to load and concatenate.
            corpus_types: Metadata fields to include in the text corpus.
            cache_dir: Directory to cache the SPLADE index and artifacts.
            model_name: Hugging Face model id for the SPLADE (MLM) encoder.
                Any SPLADE v2 / v2++ checkpoint works (e.g.
                `naver/splade_v2_max`, `naver/splade_v2_distil`,
                `naver/splade-cocondenser-ensembledistil`).
            device: Torch device string. If None, chooses CUDA if available else CPU.
            batch_size: Batch size for encoding documents when building the index.
            max_length: Max sequence length for tokenization.
        """
        self.dataset_name = dataset_name
        self.split_types = split_types
        self.corpus_types = corpus_types
        self.corpus_name = "_".join(corpus_types)
        self.cache_dir = cache_dir
        # include the model in the cache key so different checkpoints don't collide
        model_tag = model_name.split("/")[-1]
        self.index_dir = os.path.join(self.cache_dir, "splade", f"{model_tag}__{self.corpus_name}")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.metadata_dict = self._load_corpus()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        self.model.to(self.device).eval()

        if os.path.exists(os.path.join(self.index_dir, "doc_vectors.pt")) and \
           os.path.exists(os.path.join(self.index_dir, "track_ids.json")):
            self.doc_vectors, self.track_ids = self._load_index()
        else:
            self.build_index()
            self.doc_vectors, self.track_ids = self._load_index()

    def _load_index(self) -> Tuple[torch.Tensor, List[str]]:
        """Load the cached SPLADE document matrix and track id list.
        Returns:
            A tuple of (doc_vectors [num_items, vocab] on self.device, track_ids).
        """
        doc_vectors = torch.load(os.path.join(self.index_dir, "doc_vectors.pt"), map_location="cpu")
        doc_vectors = doc_vectors.to(self.device)
        track_ids = json.load(open(os.path.join(self.index_dir, "track_ids.json"), "r"))
        return doc_vectors, track_ids

    def _load_corpus(self) -> Dict[str, Dict]:
        """Load and combine metadata splits from the configured dataset.
        Returns:
            A mapping from `track_id` to its metadata dictionary.
        """
        metadata_dataset = load_dataset(self.dataset_name)
        metadata_concat_dataset = concatenate_datasets([metadata_dataset[split_type] for split_type in self.split_types])
        metadata_dict = {item["track_id"]: item for item in metadata_concat_dataset}
        return metadata_dict

    def _stringify_metadata(self, metadata: Dict[str, object]) -> str:
        """Convert a metadata dict into a multi-line string for indexing.
        Args:
            metadata: Track metadata with fields listed in `self.corpus_types`.
        Returns:
            A newline-separated string with `field: value` per selected field.
        """
        metadata_str = ""
        for corpus_type in self.corpus_types:
            entity = metadata[corpus_type]
            if isinstance(entity, list):
                entity = ", ".join(entity)
            metadata_str += f"{corpus_type}: {entity}\n"
        return metadata_str

    def _splade_encode(self, texts: List[str]) -> torch.Tensor:
        """Encode texts into SPLADE sparse vectors.
        Args:
            texts: List of input strings.
        Returns:
            A [batch, vocab] float tensor of non-negative term weights, on self.device.
        """
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        logits = self.model(**batch).logits  # [b, seq_len, vocab]
        weights = torch.log1p(torch.relu(logits))  # gated, non-negative
        weights = weights * batch["attention_mask"].unsqueeze(-1)  # mask padding
        vectors, _ = torch.max(weights, dim=1)  # SPLADE max-pool -> [b, vocab]
        return vectors

    def build_index(self) -> None:
        """Build and persist a SPLADE document matrix over the loaded corpus."""
        track_ids = list(self.metadata_dict.keys())
        corpus_texts = [self._stringify_metadata(self.metadata_dict[tid]) for tid in track_ids]
        os.makedirs(self.index_dir, exist_ok=True)
        vectors: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(corpus_texts), self.batch_size):
                batch_texts = corpus_texts[start:start + self.batch_size]
                vec = self._splade_encode(batch_texts)  # [b, vocab]
                vectors.append(vec.half().cpu())  # fp16 keeps the 47k x vocab matrix small
        doc_matrix = torch.cat(vectors, dim=0).contiguous()  # [N, vocab]
        torch.save(doc_matrix, os.path.join(self.index_dir, "doc_vectors.pt"))
        with open(os.path.join(self.index_dir, "track_ids.json"), "w") as f:
            json.dump(track_ids, f, indent=2)

    def text_to_item_retrieval(self, query: str, topk: int) -> List[str]:
        """Retrieve top-k track IDs for a query via the SPLADE dot-product score.
        Args:
            query: The user text query to encode and score against the corpus.
            topk: Number of items to retrieve.
        Returns:
            A list of track IDs ordered by decreasing SPLADE score.
        """
        with torch.no_grad():
            query_vec = self._splade_encode([query]).to(self.doc_vectors.dtype)  # [1, vocab]
            scores = torch.matmul(self.doc_vectors, query_vec.squeeze(0))  # [N]
        topk = min(topk, scores.shape[0])
        top_indices = torch.topk(scores, k=topk).indices.tolist()
        return [self.track_ids[i] for i in top_indices]

    def batch_text_to_item_retrieval(self, queries: List[str], topk: int) -> List[List[str]]:
        """Retrieve top-k track IDs for multiple queries via the SPLADE dot-product score.
        Args:
            queries: List of user text queries to encode and score against the corpus.
            topk: Number of items to retrieve per query.
        Returns:
            A list of lists, each containing track IDs ordered by decreasing SPLADE score.
        """
        with torch.no_grad():
            query_vecs = self._splade_encode(queries).to(self.doc_vectors.dtype)  # [batch, vocab]
            scores = torch.matmul(self.doc_vectors, query_vecs.T)  # [N, batch]
        results = []
        topk = min(topk, scores.shape[0])
        for i in range(len(queries)):
            top_indices = torch.topk(scores[:, i], k=topk).indices.tolist()
            results.append([self.track_ids[idx] for idx in top_indices])
        return results
