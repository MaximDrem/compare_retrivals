from __future__ import annotations

import math
from typing import Sequence

from retrieval_eval.config import EvalConfig
from retrieval_eval.types import DocumentScore


class JinaReranker:
    def __init__(self, config: EvalConfig, model=None):
        self.config = config
        self.model = model

    def _initialize(self) -> None:
        if self.model is not None:
            return
        from huggingface_hub import snapshot_download
        from transformers import AutoModel

        snapshot = snapshot_download(
            repo_id=self.config.reranker_model,
            revision=self.config.reranker_revision,
            local_files_only=self.config.local_files_only,
        )
        model = AutoModel.from_pretrained(
            snapshot,
            dtype=self.config.reranker_dtype,
            trust_remote_code=True,
            local_files_only=True,
        )
        model.to(self.config.reranker_device)
        model.eval()
        model._ensure_tokenizer()
        model._tokenizer.model_max_length = self.config.reranker_max_context_tokens
        self.model = model

    def initialize(self) -> None:
        self._initialize()

    def rerank(self, query: str, documents: Sequence[str]) -> list[DocumentScore]:
        if not documents:
            return []
        self._initialize()
        results = self.model.rerank(
            query, list(documents), top_n=len(documents), return_embeddings=False
        )
        if len(results) != len(documents):
            raise ValueError("Jina reranker did not return every input document")
        scores = []
        seen = set()
        for result in results:
            index = int(result["index"])
            score = float(result["relevance_score"])
            if index < 0 or index >= len(documents) or index in seen:
                raise ValueError("Jina reranker returned an invalid document permutation")
            if not math.isfinite(score):
                raise ValueError("Jina reranker returned a non-finite score")
            seen.add(index)
            scores.append(DocumentScore(index, score))
        scores.sort(key=lambda item: (-item.score, item.index))
        return scores
