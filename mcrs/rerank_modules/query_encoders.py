"""Query-side encoders for the fusion reranker.

These map the conversation query text into the SAME space as a precomputed
track-embedding field, so candidates can be scored by cosine similarity:

- Qwen3TextEncoder   -> matches `*-qwen3_embedding_0.6b` track fields
- ClapTextEncoder    -> matches `audio-laion_clap` track field (cross-modal)

Both are loaded lazily and only when their signal is enabled. Each exposes
`.encode(list[str]) -> [n, dim]` L2-normalized tensor and a `.dim` property so
the reranker can verify the dimension matches the track field (and skip the
signal gracefully if not).
"""
from typing import List

import torch
import torch.nn.functional as F


def _last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Last-token pooling, robust to left/right padding (Qwen3-Embedding style)."""
    left_padded = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padded:
        return last_hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return last_hidden[torch.arange(last_hidden.shape[0], device=last_hidden.device), lengths]


class Qwen3TextEncoder:
    """Qwen3-Embedding text encoder (query side) with the retrieval instruction."""
    INSTRUCT = ("Instruct: Given a music listening conversation, retrieve songs "
                "that match the user's preferences\nQuery: ")

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B",
                 device: str = "cpu", max_length: int = 512, dtype=torch.float32):
        from transformers import AutoTokenizer, AutoModel
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        texts = [self.INSTRUCT + (t or "") for t in texts]
        batch = self.tokenizer(texts, padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
        out = self.model(**batch).last_hidden_state
        emb = _last_token_pool(out, batch["attention_mask"])
        return F.normalize(emb.float(), p=2, dim=1)


class ClapTextEncoder:
    """LAION-CLAP text tower (query side) for cross-modal audio retrieval."""
    def __init__(self, model_name: str = "laion/clap-htsat-unfused",
                 device: str = "cpu", max_length: int = 128):
        from transformers import ClapModel, AutoProcessor
        self.device = device
        self.max_length = max_length
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = ClapModel.from_pretrained(model_name).to(device).eval()

    @property
    def dim(self) -> int:
        return self.model.config.projection_dim

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        texts = [t or "" for t in texts]
        batch = self.processor(text=texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=self.max_length).to(self.device)
        feats = self.model.get_text_features(**batch)
        if not isinstance(feats, torch.Tensor):
            # version-stable path: text_model pooled output -> joint CLAP space
            # (same projected space as the precomputed audio embeddings).
            text_out = self.model.text_model(input_ids=batch["input_ids"],
                                             attention_mask=batch.get("attention_mask"))
            pooled = text_out.pooler_output if getattr(text_out, "pooler_output", None) is not None \
                else text_out.last_hidden_state[:, 0]
            feats = self.model.text_projection(pooled)
        return F.normalize(feats.float(), p=2, dim=1)
