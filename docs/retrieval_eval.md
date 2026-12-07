# Retrieval evaluation

## Запуск

Требуются Python 3.12, JDK 21 и зависимости из `requirements.txt`. JDK нужен Pyserini/Anserini; одной установки Python-пакетов для Lucene недостаточно. JDK 21 хранится локально в `jdk21/`; перед CLI-запуском используйте `JAVA_HOME="$PWD/jdk21"` и `PATH="$PWD/jdk21/bin:$PATH"`. Reference config использует CUDA для Dense-Jina и reranker; на CPU-only машине оба `*_device` нужно явно сменить на `cpu`.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m retrieval_eval.run --config configs/retrieval_eval.yaml --systems BM25,BM25+RM3,Query2doc,CSQE,ADORE,MuGI,Dense-Jina,HyDE,B1W --limit 32
```

`--limit` ограничивает число unique-query answerable groups, а не число исходных строк benchmark. Без `--limit` обрабатываются все группы. Необязательный `--run-id NAME` задаёт имя нового каталога в `output_dir`; существующий каталог не перезаписывается.

Модели загружаются из Hugging Face при первом использовании. Reference config фиксирует immutable `dense_revision` и `reranker_revision`; менять их следует только как отдельную смену экспериментального протокола. Для offline-запуска с заполненным cache установите `local_files_only: true`.

## Reference systems

Для всех пяти LLM-ретриверов зафиксирован артефакт `/home/maksi/models/Qwen3.6-35B-A3B-MTP/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`: `size_bytes=18209036576`, SHA-256 `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf`, served ID `qwen36-35b`. Путь, размер и хеш задаются полями `llm_artifact_*` в `configs/retrieval_eval.yaml` и копируются в `manifest.json` каждого нового прогона. Эталонный режим: Instruct/non-thinking, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `enable_thinking=false`.

- `BM25`: Pyserini/Lucene, BM25 `k1=0.9`, `b=0.4`, один общий Lucene index и `org.apache.lucene.analysis.ru.RussianAnalyzer` при индексации и поиске. Если `lucene_index_path` отсутствует, runner создаёт новый индекс из текущего chunk store одним потоком. Существующие `bm25_index.pkl`, FAISS, chunks и benchmark не изменяются. Sidecar `retrieval_eval.json` связывает Lucene index с corpus hash.
- `BM25+RM3`: независимый searcher над тем же `lucene_index_path`, тем же `RussianAnalyzer` и теми же BM25 `k1=0.9`, `b=0.4`. Первый BM25 search возвращает до 10 feedback documents; Pyserini `RM3Reranker` строит expanded Lucene query с 10 feedback terms и `original_query_weight=0.5`, затем второй search возвращает до 60 IDs. `filter_terms=false`; параметры зафиксированы в config и не подбираются по smoke. Document vectors для feedback вычисляются тем же RussianAnalyzer из уже связанных с индексом chunk texts, поскольку существующий индекс не содержит term vectors. Индекс, chunks и dataset при retrieval не изменяются.
- `Query2doc`: локальная `Qwen3.6-35B` (served ID `qwen36-35b`, GGUF `IQ4_XS - 4.25 bpw`, 35.5B parameters) через llama.cpp OpenAI-compatible endpoint `http://127.0.0.1:8070/v1/chat/completions`. По Wang et al. (2023) генерируется один pseudo-document с четырьмя фиксированными few-shot примерами из Table 11 статьи, происходящими из MS-MARCO train; benchmark questions, coverage и qrels в prompt не попадают. Доменная адаптация просит связный фрагмент нормативного документа на русском языке, сохраняет названия, номера, даты, термины и исходные сокращения, запрещает выдумывать расшифровки, но разрешает полную форму при однозначном смысле. System prompt, instruction и полные few-shot passages заданы в `src/retrieval_eval/query2doc.py`, их SHA-256 записывается в manifest. Generation parameters: `n=1`, `max_tokens=2048`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `dry_multiplier=0`, `dry_base=1.75`, `dry_allowed_length=2`, `seed=0`, `enable_thinking=false`, `timeout=120`. Все sampler parameters явно передаются в каждом запросе и не зависят от llama.cpp defaults. llama.cpp использует `--reasoning-format deepseek`; клиент читает только `message.content`, а отдельное `reasoning_content` в retrieval не попадает. Только `finish_reason=length` является failed case из-за truncated generation; языковое содержимое не фильтруется, retry и fallback отсутствуют. Для BM25 исходный query повторяется пять раз и объединяется с pseudo-document; search выполняется над общим Lucene index с общими analyzer/BM25 parameters и возвращает не более 60 ranked IDs.
- `CSQE`: адаптация Lei et al. (2024), а не точное воспроизведение оригинального GPT-3.5-эксперимента. Общий BM25 сначала возвращает top-10 документов; каждый текст обрезается до 128 токенов Russian spaCy tokenizer и не более 1280 символов. Без qrels или benchmark relevance локальная `Qwen3.6-35B` (`qwen36-35b`, llama.cpp port 8070) выполняет два KEQE generations и два одношаговых corpus-originated generations: LLM определяет частично или полностью релевантные документы и извлекает ключевые предложения. KEQE/CSQE prompts и фиксированный TREC DL19 one-shot example из Appendix A.1/reference code переведены на русский; добавлены требования отвечать только по-русски, выводить только записи `Документ N` с дословными цитатами в ASCII double quotes и не добавлять рассуждения, переводы или заключения. SHA-256 prompts, источник one-shot и список адаптаций записываются в manifest. Оба запроса используют `n=2`, `max_tokens=4096`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `enable_thinking=false`, `timeout=120`; KEQE seed равен 0, corpus extraction seed равен 1. Из каждого corpus response извлекаются фрагменты в ASCII double quotes, как в `extract_key_sentences` авторов. Исходный query повторяется дважды, затем добавляются KEQE generations и corpus sentences; объединённый lowercase query проходит финальный search на том же Lucene/BM25 и возвращает не более 60 ranked IDs. Заменены LLM (`GPT-3.5-Turbo-0301` на Qwen), язык prompts и one-shot, tokenizer для русского корпуса и sampling parameters; поэтому результат нельзя интерпретировать как точное воспроизведение paper metrics. В `SYSTEM_NAMES` зарегистрирована только одна система `CSQE` с русским prompt; English-prompt runs использовались исключительно для диагностического сравнения и отдельной системой не регистрируются.
- `ADORE`: отдельная адаптация опубликованного iterative retrieval-feedback метода Bigdeli et al. (2026), paper v2 и official code commit `288e9897af910f18934adb924034318406ea680e`. Сохранён цикл Adapt → Observe → Relevance Evaluate: в первом раунде пять zero-shot pseudo-passages, в следующих — пять feedback-conditioned passages на основе graded evidence предыдущего раунда. Каждый раунд использует только свои последние passages в MuGI alpha-repetition query (`alpha=5`), общий Lucene/BM25 возвращает observation pool глубины 1000, а LLM-ассессор без qrels оценивает новые документы из top-10 по исходному запросу с UMBRELA labels 0–3 и неизменным output `##final score: N`. Сохранены quality saturation (все оценки 3), coverage saturation (нет новых top-10 два раунда подряд), round budget 5 и отдельный финальный BM25 search по последним passages; runner получает не более 60 IDs. Русские round-1, iterative и judge prompts являются единственной основной конфигурацией `russian-reference-v1`; их тексты, individual SHA-256 и общий SHA-256 фиксируются в manifest без выбора по smoke. Structured labels `[score N]` и output schema сохранены. Model-facing observations содержат canonical chunk IDs и полные неизменённые raw texts без BM25 scores, truncation или read tool; BM25 scores сохраняются только во внутреннем `retriever_trace`. Оба LLM roles используют локальную Qwen3.6-35B IQ4_XS через порт 8070 с `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `enable_thinking=false`; within-round fan-out ограничен тремя одновременными requests под три llama.cpp slots, query groups обрабатываются последовательно; это заменяет GPT-4.1 и исходные temperatures 1.0/0.0. Относительно reference также изменены общий RussianAnalyzer BM25/final candidate cap, reformulator `max_tokens=512` вместо 128 и judge `max_tokens=2048` вместо 256 для предотвращения обрезки generations локальной Qwen, убраны truncation evidence, OpenAI disk cache и network retries; parse retry сохранён. При generation или judge-parse failure используется ranking последнего completed round, если он есть; без completed round ошибка остаётся technical failure, а `retriever_trace.fallback` содержит source/failed round и причину. Quality/coverage stopping rules при этом не изменены. Каждый LLM call получает deterministic 31-bit seed из SHA-256 identity `(query, round_idx, role, call_index, retry, chunk_id)`; все identities и seeds записываются в `manifest.retrieval.adore.generation.call_seeds`. Полный список отличий зафиксирован в `manifest.json`.
- `MuGI`: sparse-вариант Zhang et al. (2024), разделы 3.2.1 и 4.1, с задокументированной русской доменной адаптацией. Локальная `Qwen3.6-35B` (тот же served ID `qwen36-35b`, GGUF `IQ4_XS - 4.25 bpw`) через тот же llama.cpp endpoint создаёт пять pseudo-references. Zero-shot system/user prompt в `src/retrieval_eval/mugi.py` требует связный фрагмент нормативного документа только на русском языке, задаёт домен НПА и национальных проектов, сохраняет термины и сокращения запроса и запрещает выдумывать названия, номера, даты, полномочия и расшифровки. Assistant prefix из исходного кода убран, поскольку llama.cpp повторял его в каждом ответе. SHA-256 prompt и идентификатор `russian-npa-no-assistant-prefix` записываются в manifest. Generation parameters: пять последовательных запросов с `n=1`, seed `0…4` (`seed + reference_index`), `max_tokens=2048` (верхний лимит для исключения обрезков, а не целевая длина), `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `enable_thinking=false`, `timeout=120` на запрос. Все references объединяются пробелами; исходный query повторяется `floor((floor(len(refs) / len(query))) / 4)` раз, как в equations (3)–(4) и реализации авторов. BM25 search выполняется над общим Lucene index с общими analyzer/BM25 parameters и возвращает не более 60 ranked IDs; отдельный scorer не используется.
- `Dense-Jina`: существующий FAISS в порядке `chunks.pkl`, `jinaai/jina-embeddings-v5-text-small`, prompt `query`, task `retrieval`, normalized embeddings и inner product. Зафиксированный `dense_revision` соответствует cached source model существующего индекса; его нельзя менять без отдельного восстановления совместимого FAISS. Runner также проверяет metric, размерность, число векторов и optional revision/corpus fields, если они присутствуют в metadata.
- `HyDE`: controlled Russian-domain adaptation Gao et al. (2023), а не точное воспроизведение оригинального InstructGPT/Contriever-эксперимента. Локальная `Qwen3.6-35B` (`qwen36-35b`) через llama.cpp endpoint `http://127.0.0.1:8070/v1/chat/completions` восемью последовательными zero-shot запросами с `n=1` создаёт восемь hypothetical documents. Русский system/user prompt в `src/retrieval_eval/hyde.py` задаёт домен НПА и национальных проектов и требует вывести только связный фрагмент на русском языке; его SHA-256 и адаптация `russian-npa-zero-shot` записываются в manifest. Generation parameters: восемь запросов с `n=1`, seed `0…7` (`seed + document_index`), `max_tokens=512`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`, `seed=0`, `enable_thinking=false`, `timeout=120` на запрос; retry, fallback и фильтрация содержимого отсутствуют, truncated или пустой документ является failed case. Тот же экземпляр Jina и тот же существующий FAISS, что у Dense-Jina, кодируют исходный query и восемь hypothetical documents с prompt `query`, task `retrieval` и L2 normalization каждого embedding. Девять embeddings объединяются арифметическим средним без повторной нормализации, как в reference implementation (`[query] + hypothesis_documents`); масштаб averaged vector не меняет inner-product ranking. Единый averaged embedding используется для одного FAISS search, возвращающего не более 60 ranked IDs. Индекс, corpus и Dense-Jina baseline не изменяются.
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
PYTHONPATH=src python -m pytest -q tests/test_csqe.py
PYTHONPATH=src python -m pytest -q tests/test_adore.py
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m retrieval_eval.run --help
PYTHONPATH=src python -m retrieval_eval.run --config configs/retrieval_eval.yaml --systems CSQE --limit 1 --run-id csqe_smoke
PYTHONPATH=src python -m retrieval_eval.run --config configs/retrieval_eval.yaml --systems ADORE --limit 1 --run-id adore_smoke
```
