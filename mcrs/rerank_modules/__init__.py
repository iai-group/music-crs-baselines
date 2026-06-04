"""Second-stage rerankers for the CRS pipeline."""
from typing import Any, Dict, Optional

from .fusion import FusionReranker


def load_reranker(reranker_config: Optional[Dict[str, Any]],
                  cache_dir: str = "./cache",
                  device: str = "cpu"):
    """Build a reranker from config, or return None if reranking is disabled.

    reranker_config["type"] selects the reranker (currently only "fusion").
    """
    if not reranker_config:
        return None
    rtype = reranker_config.get("type", "fusion")
    if rtype == "fusion":
        return FusionReranker(reranker_config, cache_dir=cache_dir, device=device)
    raise ValueError(f"Unsupported reranker type: {rtype}")
