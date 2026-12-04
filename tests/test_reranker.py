import pytest

from retrieval_eval.config import EvalConfig
from retrieval_eval.reranker import JinaReranker


class FakeModel:
    def __init__(self, results):
        self.results = results

    def rerank(self, query, documents, top_n, return_embeddings):
        return self.results


def test_jina_adapter_uses_indices_and_stable_score_order() -> None:
    model = FakeModel(
        [
            {"index": 1, "relevance_score": 0.5},
            {"index": 0, "relevance_score": 0.5},
        ]
    )
    result = JinaReranker(EvalConfig(), model=model).rerank("q", ["a", "b"])
    assert [item.index for item in result] == [0, 1]


def test_jina_adapter_rejects_invalid_permutation() -> None:
    model = FakeModel([{"index": 0, "relevance_score": 1.0}])
    with pytest.raises(ValueError, match="every input"):
        JinaReranker(EvalConfig(), model=model).rerank("q", ["a", "b"])


def test_jina_model_and_tokenizer_share_pinned_offline_snapshot(monkeypatch) -> None:
    calls = {}

    class LoadedModel:
        def __init__(self, path):
            self.name_or_path = path

        def eval(self):
            return self

        def to(self, device):
            calls["device"] = device

        def _ensure_tokenizer(self):
            self._tokenizer = type("Tokenizer", (), {"model_max_length": 131072})()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["model"] = (path, kwargs)
            return LoadedModel(path)

    def fake_snapshot_download(**kwargs):
        calls["snapshot"] = kwargs
        return "/resolved/snapshot"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr("transformers.AutoModel", FakeAutoModel)
    config = EvalConfig(reranker_revision="fixed-revision", local_files_only=True)
    reranker = JinaReranker(config)
    reranker.initialize()
    assert calls["snapshot"] == {
        "repo_id": "jinaai/jina-reranker-v3.5",
        "revision": "fixed-revision",
        "local_files_only": True,
    }
    assert calls["model"][0] == "/resolved/snapshot"
    assert calls["model"][1]["local_files_only"] is True
    assert reranker.model.name_or_path == "/resolved/snapshot"
    assert reranker.model._tokenizer.model_max_length == 32768
