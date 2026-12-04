# Retrieval evaluation

## Запуск

Требуются Python 3.12, JDK 21 и зависимости из `requirements.txt`. JDK нужен Pyserini/Anserini; одной установки Python-пакетов для Lucene недостаточно. Reference config использует CUDA для Dense-Jina и reranker; на CPU-only машине оба `*_device` нужно явно сменить на `cpu`.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m retrieval_eval.run --config configs/retrieval_eval.yaml --systems BM25,Dense-Jina,B1W --limit 32
```

`--limit` ограничивает число unique-query answerable groups, а не число исходных строк benchmark. Без `--limit` обрабатываются все группы. Необязательный `--run-id NAME` задаёт имя нового каталога в `output_dir`; существующий каталог не перезаписывается.

Модели загружаются из Hugging Face при первом использовании. Reference config фиксирует immutable `dense_revision` и `reranker_revision`; менять их следует только как отдельную смену экспериментального протокола. Для offline-запуска с заполненным cache установите `local_files_only: true`.

## Reference systems

- `BM25`: Pyserini/Lucene, BM25 `k1=0.9`, `b=0.4`, один общий Lucene index и `org.apache.lucene.analysis.ru.RussianAnalyzer` при индексации и поиске. Если `lucene_index_path` отсутствует, runner создаёт новый индекс из текущего chunk store одним потоком. Существующие `bm25_index.pkl`, FAISS, chunks и benchmark не изменяются. Sidecar `retrieval_eval.json` связывает Lucene index с corpus hash.
- `Dense-Jina`: существующий FAISS в порядке `chunks.pkl`, `jinaai/jina-embeddings-v5-text-small`, prompt `query`, task `retrieval`, normalized embeddings и inner product. Зафиксированный `dense_revision` соответствует cached source model существующего индекса; его нельзя менять без отдельного восстановления совместимого FAISS. Runner также проверяет metric, размерность, число векторов и optional revision/corpus fields, если они присутствуют в metadata.
- `B1W`: независимые BM25 и Dense-Jina rankings, затем Reciprocal Rank Fusion. Для 1-based rank вклад равен `1 / (rrf_k + rank)`, по умолчанию `rrf_k=60`. Равные RRF scores упорядочиваются по chunk ID. Возвращаются не более 60 IDs.

Каждая система передаёт runner только final chunk IDs своего первого этапа. Runner проверяет тип, уникальность, существование и лимит IDs, извлекает тексты из общего `ChunkDatabase` и передаёт все системы через один общий `jinaai/jina-reranker-v3.5`. Reranker работает на GPU в eval mode и возвращает полную перестановку кандидатов; окончательный список ограничен 60. `reranker_max_context_tokens: 32768` уменьшает tokenizer context cap с 131072 и заставляет модель разбивать список на меньшие listwise-блоки; тексты и существующие chunks не изменяются.

## Evaluation

В выборку входят только `coverage.question_status == "answerable"`. Запросы группируются после `casefold` и нормализации whitespace. Для дубликатов qrels объединяются по `question_id`; все метрики усредняются с равным весом по уникальным группам.

- Primary `Final_Recall@60`: доля всех положительных qrels в final ranking после общего reranker.
- `Recall@10`: тот же recall в первых 10 final IDs.
- `nDCG@10`: graded DCG с gain `2^relevance - 1`, нормированный на идеальный ranking всех qrels группы.
- `Hit@10`: 1, если в первых 10 есть хотя бы один положительный chunk.
- Technical failures: ошибки retrieval, validation и rerank фиксируются отдельно; failed group получает нулевые retrieval-метрики, обработка остальных групп продолжается.
- Latency: retrieval, rerank и total в миллисекундах; summary содержит mean, p50, p95 и max. Индексы и модели инициализируются один раз до timed evaluation; setup ошибки завершают запуск до обработки групп.
- Output sizes: число возвращённых candidate, принятых validation candidate и final IDs с той же агрегацией.

Retriever не получает qrels, coverage или relevance: его интерфейс содержит только query и `top_k`, а built-in systems получают retriever-specific settings без benchmark paths. Frozen hashes `questions.jsonl`, `coverage.jsonl` и `qrels.jsonl` проверяются до запуска. Scorer получает final IDs отдельно от retrieval.

## Artifacts

Каждый run создаёт отдельный каталог:

- `predictions.jsonl`: query/group, candidate IDs и final chunk IDs со scores и ranks для каждой системы.
- `traces.jsonl`: technical failure, latency и output sizes.
- `per_query_metrics.jsonl`: четыре метрики для каждой system/group.
- `metrics.json`: unique-query macro summary и технические показатели.
- `config.yaml`: побайтовая копия исходного CLI config.
- `manifest.json`: модели и параметры, версии пакетов, git revision и dirty flag, hashes всех Python source files, corpus/input/config/artifact SHA-256. Поэтому untracked или modified executable source не маскируется под HEAD.

Predictions, per-query metrics и semantic metrics детерминированы при неизменных моделях, индексах и config. Latency и `created_at` естественно различаются между повторами.

## Подключение следующего retriever

Минимальный контракт находится в `retrieval_eval.types.Retriever`:

```python
class CustomRetriever:
    def retrieve(self, query: str, top_k: int) -> list[str]:
        return ranked_chunk_ids[:top_k]
```

Требования:

1. Возвращать ordered `Sequence[str]`, не текст, scores или документы.
2. Возвращать не более `top_k` уникальных IDs, присутствующих в `var/data/chunks.pkl`.
3. Не читать qrels и не использовать relevance для ranking.
4. Обеспечить фиксированный tie-breaking и отсутствие случайности либо явно зафиксировать seed.
5. Зарегистрировать экземпляр в `build_systems()` в `src/retrieval_eval/systems.py`, добавить публичное имя в `SYSTEM_NAMES` в `src/retrieval_eval/runner.py` и передать это имя через `--systems`.
6. При необходимости добавить только специфичные настройки в `EvalConfig` и `configs/retrieval_eval.yaml`.

Общий reranker, scorer, macro aggregation, traces и artifacts подключаются автоматически. Для интеграционных тестов `run_evaluation()` принимает `system_registry` и `reranker`, поэтому тяжёлые модели можно заменить deterministic fakes без изменения production pipeline.

## Проверки без полного запуска

```bash
PYTHONPATH=src python -m compileall -q src
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m retrieval_eval.run --help
```
