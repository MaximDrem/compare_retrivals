# Задания кодинг-агенту для compare_retrivals

Проверенная версия репозитория: `06fcd8fb22066511856b1ba06e8c0b973ae53f6e` (`add Q2D Mugi HyDE CSQE ADORE`, 2026-12-07).

В этом HEAD уже реализованы `BM25`, `BM25+RM3`, `Query2doc`, `CSQE`, `ADORE`, `MuGI`, `Dense-Jina`, `HyDE`, `B1W`. Модель, её SHA-256 и sampling уже зафиксированы для всех пяти существующих LLM-систем. Не нужно повторно заменять модель или переписывать принятые реализации.

## Как использовать документ

Для каждой новой системы открывай отдельный чат и передавай:

1. общий блок ниже;
2. ровно одно системное задание;
3. при необходимости ссылку на этот документ как контекст, но не как разрешение менять другие системы.

Задания 1–7 сохранены как актуализированные задания для воспроизведения уже реализованных систем. Для продолжения работы используй новые задания 7A–7D, затем 8–12. Задание 7E опционально.

## Общий блок для каждого чата

```text
Работай в актуальной версии https://github.com/MaximDrem/compare_retrivals после pull. Сначала проверь git status и не перезаписывай чужие изменения. Реализуй только одну систему из отдельного задания; остальные системы, их prompts, backends и принятые результаты не изменяй.

Единый внешний контракт:
original question → internal retrieval без qrels → 0..60 final canonical chunk IDs → common Jina reranker → общий scorer.

Подключи систему к существующему runner:
PYTHONPATH=src python -m retrieval_eval.run --config configs/retrieval_eval.yaml

Зарегистрируй публичное имя в build_systems() и SYSTEM_NAMES. Используй существующие chunks, canonical IDs, BM25/Dense-Jina indexes и common scorer. Не создавай отдельный несовместимый evaluation pipeline.

Модель уже зафиксирована в configs/retrieval_eval.yaml. Используй config как единственный источник model/runtime configuration, без per-system overrides в коде:

Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
size_bytes: 18209036576
SHA-256: df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf
served ID: qwen36-35b
endpoint: http://127.0.0.1:8070/v1/chat/completions

Sampling для всех LLM-систем:
temperature=0.7
top_p=0.8
top_k=20
min_p=0.0
presence_penalty=1.5
repeat_penalty=1.0
enable_thinking=false

Не заменяй модель, квантование, sampler или reasoning mode автоматически. Проверяй artifact path/size/SHA-256 и копируй fingerprint в manifest нового прогона. При несовпадении останови запуск. Method-specific max_tokens, число generations и seeds сохраняй из config; для новой системы зафиксируй их до smoke и не подбирай по метрикам.

Для stochastic LLM calls используй deterministic per-call seeds с явной call identity: query, step/round, role, call_index, retry и chunk_id, где применимо. Сохраняй identities и seeds в traces/manifest. Не используй глобальный одинаковый seed как единственную запись воспроизводимости.

Все новые model-facing prompts и генерируемые поисковые тексты — на русском языке. Названия, номера, даты, сокращения, идентификаторы, допустимые латинские обозначения и дословные цитаты сохраняй в исходной форме. Raw text chunks не переводи и не изменяй. Structured labels и output schemas не меняй ради русского языка.

Не передавай retriever или любой LLM-компонент qrels, coverage, benchmark relevance или правильные chunk IDs. Numeric retrieval scores запрещены во всех model-facing observations и межкомпонентных LLM payloads. Их можно сохранять только во внутренних technical traces.

Для agentic systems отдельного read tool нет: search сразу возвращает canonical IDs и полный raw text chunks. QA/worker/arbiter/peer payloads также содержат полный raw text оцениваемых chunks. Не подменяй raw text summaries или facts.

Основные метрики: Final Recall@60, Recall@10, nDCG@10, Hit@10. Strict evaluation сохраняет technical failures в denominator с нулевым score. Качество и стоимость анализируются отдельно; Recall/latency, Recall/tokens и Recall/LLM calls не являются primary metrics.

Добавь unit/integration tests, а для agentic systems ещё behavior tests. После тестов выполни один target-only diagnostic smoke на стандартных 32 unique-query answerable groups. Выведи четыре метрики, technical failures, latency, candidate/final sizes и системные diagnostics. Full не запускай. Не выбирай prompt, модель, sampler, stopping rule или backend по лучшему smoke.

Сохраняй config.yaml, manifest.json, predictions.jsonl, traces.jsonl, per_query_metrics.jsonl и metrics.json через общий runner. Добавь prompt/config SHA-256, model fingerprint, backend и все adaptations в manifest. Старые predictions/metrics/traces не выдавай за результат новой реализации.

Секреты и API keys хранить только в `.env`.
Не записывать секреты в config, logs, artifacts, manifests, публикации или ответ пользователю.
Платный запуск выполнять только после отдельного подтверждения пользователя.
Не подгонять benchmark/qrels под желаемый результат.
Не выдавать повторное использование development benchmark за независимый test.
Не менять документы, chunking, индексы, вопросы и qrels ради улучшения метрик.
```

## 1. Базовые BM25, Dense-Jina и B1W — уже реализовано

```text
Реализуй deterministic baselines BM25, Dense-Jina и B1W с общим candidate_k=60 и common Jina scorer.

BM25 использует Pyserini/Lucene RussianAnalyzer, k1=0.9, b=0.4. Dense-Jina использует существующий FAISS index и зафиксированные dense_model/dense_revision. B1W объединяет BM25 и Dense-Jina rankings через существующий RRF с config rrf_k, без LLM.

Не изменяй indexes и chunks. Добавь tests и target-only smoke.

References:
Pyserini: https://github.com/castorini/pyserini
RRF: https://dl.acm.org/doi/10.1145/1571941.1572114
```

## 2. BM25+RM3 — уже реализовано

```text
Реализуй BM25+RM3 поверх общего Lucene index и тех же analyzer/BM25 parameters. Используй Pyserini RM3Reranker и параметры только из config: fb_docs=10, fb_terms=10, original_query_weight=0.5, filter_terms=false.

Первый search формирует pseudo-relevance feedback, второй возвращает до 60 IDs. Не меняй index и не подбирай feedback parameters по smoke. Добавь tests и target-only smoke.

Reference: https://github.com/castorini/pyserini
```

## 3. Query2doc — уже реализовано

```text
Реализуй Query2doc по статье и официальному коду как BM25 query-expansion system. Сохрани принятый русскоязычный domain-adapted prompt, фиксированные few-shot examples из статьи, один pseudo-document и интеграцию из config: исходный query повторяется пять раз и объединяется с pseudo-document.

Используй зафиксированную LLM-конфигурацию из общего блока, существующий prompt SHA-256 и max_tokens из config. Не меняй accepted prompt и не заменяй систему генерацией нескольких pseudo-documents.

Paper: https://aclanthology.org/2023.emnlp-main.585/
```

## 4. MuGI — уже реализовано

```text
Реализуй MuGI по статье и официальному коду как самостоятельный метод, а не несколько Query2doc-текстов с простой склейкой. Сохрани пять pseudo-references и принятую BM25-интеграцию integrate_query с repetition_beta из config.

Используй зафиксированную LLM-конфигурацию, accepted prompt и seed + reference_index. Зафиксируй отличия локальной адаптации в manifest. Не меняй generation/integration strategy по smoke.

Paper: https://aclanthology.org/2024.findings-emnlp.103/
Code: https://github.com/lezhang7/Retrieval_MuGI
```

## 5. HyDE — уже реализовано

```text
Реализуй HyDE как zero-shot dense retrieval: восемь hypothetical documents, encode_queries([query, *documents]), усреднение embeddings по принятой average_hyde_embeddings и search в существующем Dense-Jina FAISS index.

Используй исходный accepted zero-shot prompt и зафиксированную LLM-конфигурацию. Не включай russian-npa-grounded-zero-shot как вторую основную систему. Сохрани max_tokens=512 и seed + document_index из существующей реализации.

Paper: https://aclanthology.org/2023.acl-long.99/
Code: https://github.com/texttron/hyde
```

## 6. CSQE — уже реализовано

```text
Реализуй CSQE по статье и официальному коду: initial BM25 top-10, KEQE и corpus-steered extraction, формирование expanded query и финальный BM25 search.

Сохрани accepted Russian prompt с дословными corpus-цитатами, переведённый one-shot example, tokenizer/document limits, число expansions и max_tokens из актуального config. Не возвращайся к English prompt и не выбирай язык по Recall. Qrels relevance assessor недоступны.

Paper: https://aclanthology.org/2024.eacl-short.34/
Code: https://github.com/Yibin-Lei/CSQE
```

## 7. ADORE — уже реализовано

```text
Реализуй ADORE как published iterative retrieval-feedback system: Adapt → Observe → Relevance Evaluate, reformulation, retrieval observations, relevance judging и финальный ranked list. Не заменяй метод ReAct-агентом.

Сохрани общий BM25 backend, official termination rules, accepted prompts, fallback на последний completed round и deterministic per-call seeds. Не меняй quality/coverage saturation ради метрик. Fallback не выполняет дополнительный BM25 search; без completed rounds ошибка остаётся technical failure.

Paper: https://arxiv.org/abs/2606.13905
Code: https://github.com/aminbigdeli/ADORE
```

## 7A. Query2doc-Dense-Jina — новая backend ablation

```text
Добавь систему Query2doc-Dense-Jina как dense backend ablation уже принятого Query2doc, не как новый prompt или новый generation method.

Используй ровно те же accepted pseudo-documents, что и в paired Query2doc BM25 run. Загружай generations из явно указанного local artifact и проверяй query identity, prompt SHA-256, model fingerprint, sampler и seeds. Если сохранённые generations отсутствуют или неполны, остановись и сообщи, какого artifact не хватает; не заменяй их новой генерацией молча.

Реализуй dense integration по Query2doc paper: исходный query и pseudo-document объединяются через [SEP], затем полученный текст кодируется тем же Dense-Jina encoder и ищется в существующем FAISS index. Не используй пятикратное BM25-повторение query для dense-варианта и не заменяй формулу усреднением embeddings от себя.

Верни до 60 ranked IDs через общий runner. Используй существующие DenseJinaRetriever.encode_queries/search_embedding. Не меняй accepted Query2doc BM25, Dense-Jina baseline, prompt или generation code.

Добавь tests на paired generation identity, [SEP]-интеграцию, отсутствие новых LLM calls, canonical IDs и output cap. В manifest запиши source generation artifact и его hashes. После тестов выполни один target-only smoke на 32 группах.

Paper: https://aclanthology.org/2023.emnlp-main.585/
```

## 7B. MuGI-Dense-Jina — новая native dense-конфигурация

```text
Добавь MuGI-Dense-Jina как native dense configuration MuGI по статье и официальному коду. Это backend ablation, а не разрешение свести dense MuGI к текстовой склейке pseudo-references.

Используй ровно те же accepted pseudo-references, что и в paired MuGI BM25 run. Проверяй query identity, prompt SHA-256, model fingerprint, sampler и seeds. При отсутствии полного generation artifact остановись и сообщи об этом; не создавай новые generations без явного указания пользователя.

Изучи dense integration в paper/code и воспроизведи её с Dense-Jina: feature pooling/calibration и способ формирования contextualized query embedding должны соответствовать методу. Не передавай BM25 expanded query в эмбеддер и не заменяй MuGI обычным Query2doc-Dense. Зафиксируй замену оригинального dense encoder на Dense-Jina как adaptation.

Используй существующий FAISS index, candidate_k=60 и common scorer. Не меняй accepted MuGI BM25. Добавь tests на embedding shapes, finite values, pooling/calibration, paired generation identity и отсутствие LLM calls. В manifest запиши формулу integration, source generations и dense revision. После тестов выполни один target-only smoke.

Paper: https://aclanthology.org/2024.findings-emnlp.103/
Code: https://github.com/lezhang7/Retrieval_MuGI
```

## 7C. CSQE-Dense-Jina — новая backend ablation

```text
Добавь CSQE-Dense-Jina по dense-варианту из CSQE paper. Initial retrieval остаётся общим BM25 top-10, accepted Russian KEQE/corpus prompts и extraction не меняются. Меняется только финальная retrieval integration.

Используй ровно те же accepted expanded queries, что и в paired CSQE BM25 run. Проверяй query identity, prompt SHA-256, model fingerprint, sampler, seeds и initial document IDs. Если полные expansions не сохранены, остановись и сообщи об этом, не запуская новую генерацию молча.

По dense-варианту статьи кодируй исходный query и каждое расширение отдельно и формируй финальный embedding предусмотренным авторами усреднением. Используй тот же Dense-Jina encoder и существующий FAISS index. Не склеивай expansions в BM25-текст перед dense encoding и не выдумывай веса.

Верни до 60 IDs через общий runner. Не меняй accepted CSQE BM25. Добавь tests на paired expansion identity, отдельное кодирование, усреднение, embedding shapes и output cap. В manifest укажи BM25 initial + Dense-Jina final backend. После тестов выполни один target-only smoke.

Paper: https://aclanthology.org/2024.eacl-short.34/
Code: https://github.com/Yibin-Lei/CSQE
```

## 7D. RAG-Fusion-Dense-Jina — новая published system

```text
Реализуй RAG-Fusion-Dense-Jina как published non-agentic multi-query retrieval system по статье и reference code.

LLM формирует несколько поисковых queries на русском языке. Для каждого query выполните реальный Dense-Jina vector search в существующем FAISS index, затем объедините rankings через Reciprocal Rank Fusion. Обработку original/generated queries, число queries и retrieval depth зафиксируй по reference и config до smoke; не подбирай их по результатам.

RAG-Fusion не является ReAct-агентом: не добавляй evidence-reading loop, QA, relevance judge или agentic selection. Внутренний RRF формирует до 60 candidate IDs, после чего общий runner применяет common Jina scorer. Не используй дополнительный BM25 или hybrid branch: эта система нужна как dense multi-query baseline.

Используй зафиксированную Qwen3.6 configuration и deterministic per-call seeds. Зафиксируй русский prompt и его SHA-256 в manifest. Добавь tests на число фактических Dense calls, RRF, deterministic dedup/tie-breaking, seeds, parse failures и output cap. После тестов выполни один target-only smoke.

Paper: https://arxiv.org/abs/2402.03367
Code: https://github.com/Raudaschl/RAG-Fusion
RRF: https://dl.acm.org/doi/10.1145/1571941.1572114
```

## 7E. BGE-M3-Hybrid — опциональный encoder-robustness baseline

```text
Добавь BGE-M3-Hybrid как отдельный non-LLM multilingual dense+sparse baseline по официальным paper/code. Не начинай эту задачу без отдельного решения пользователя включить optional baseline.

Используй те же chunks и canonical IDs, но создай отдельные BGE-M3 artifacts/index; существующие BM25 и Dense-Jina indexes не изменяй. Зафиксируй model revision, файлы/хеши, encoding parameters, sparse/dense fusion formula и weights до smoke.

Используй native BGE-M3 dense и lexical/sparse representations и официальный способ hybrid scoring. Не заменяй BGE-M3 sparse часть обычным BM25 и не называй систему BGE-M3-Hybrid, если фактически используется только dense.

Верни до 60 IDs в общий runner и common Jina scorer. Добавь tests на corpus/index identity, canonical IDs, fusion и deterministic tie-breaking. После тестов выполни один target-only smoke. Не подбирай fusion weights по 32 группам.

Paper: https://arxiv.org/abs/2402.03216
Code: https://github.com/FlagOpen/FlagEmbedding
```

## 8. Собственный AR-1

```text
Разработай AR-1 — одиночный ReAct retrieval-agent без QA и без дополнительных агентов. Название системы в runner: AR-1.

Агент сам формирует search query, получает результаты, оценивает evidence по тексту, выбирает targeted follow-up или finish и возвращает ranked selected chunk IDs. Сохраняй историю actions и observations внутри episode. ReAct — design reference, а не готовая retrieval-реализация.

Search использует тот же BM25 + Dense-Jina hybrid, что и B1W, с существующим RRF. Не увеличивай per-search backend depth относительно зафиксированной agent config. Отдельно зафиксируй technical safety limits episode и raw-hit budget до smoke; это не обязательное число searches. Простой вопрос может завершиться после одного search.

Отдельного read tool нет: search сразу возвращает canonical IDs и полный raw text chunks. Numeric retrieval scores агенту не передаются. Агент оценивает релевантность по вопросу и содержимому chunks.

Не задавай обязательное число searches или selected chunks. Не передавай автоматически все discovered chunks в reranker и не делай backfill. Финальный selection выполняет агент: только observed canonical IDs, без дублей, 0..60 IDs в выбранном агентом порядке.

Добавь behavior tests на one-search finish, targeted follow-up, сохранение истории, отсутствие read tool/scores, selected != discovered при filtering, invalid IDs, output cap и deterministic seeds. Сохраняй raw hits/discovered/observed/selected IDs, stop reason, searches, LLM calls и latency. После tests выполни один target-only smoke.

Design reference:
Paper: https://arxiv.org/abs/2210.03629
Code: https://github.com/ysymyth/ReAct
```

## 9. Собственный AR-1-QA

```text
Разработай AR-1-QA: одиночный hybrid ReAct retrieval-agent плюс отдельный внешний QA sufficiency loop. Название системы в runner: AR-1-QA. Это отдельная система, а не модификация AR-1.

Retrieval-agent использует тот же BM25 + Dense-Jina hybrid и RRF, ищет, получает полные тексты через search, оценивает evidence и отбирает IDs. QA не генерирует эталонный ответ и не оценивает answer correctness. Его задача — проверять полноту существенных evidence aspects исходного вопроса.

QA получает original question, полный raw text оцениваемых chunks, canonical IDs, историю missing facets и предыдущих follow-ups. Numeric scores и qrels отсутствуют. При неполном покрытии QA формирует targeted follow-up; при достаточном покрытии разрешает finish. QA не добавляет непросмотренные IDs и не подменяет финальный agent selection.

Read tool отсутствует. Не своди QA к проверке «можно ли кратко ответить» и не требуй исчерпания всех найденных chunks. Сохрани адаптивную остановку без обязательного числа searches; простой вопрос может пройти без дополнительных раундов. Не передавай весь discovered pool вместо agentic selection.

Добавь behavior tests на missing-facet follow-up, передачу полной истории QA, one-round finish, отсутствие scores/read tool, запрет QA-only IDs и deterministic seeds. Сохраняй QA assessments и причины остановки в traces. После tests выполни один target-only smoke.

References:
ReAct: https://arxiv.org/abs/2210.03629
Completeness pattern: https://arxiv.org/abs/2506.16988
```

## 10. Собственный AR-2

```text
Разработай AR-2 — multi-agent retriever с отдельными lexical BM25 и dense Dense-Jina ReAct-агентами, без QA и без arbiter. Название системы в runner: AR-2.

Каждый агент имеет собственный цикл: формирует запросы, получает canonical IDs и полные тексты через search, оценивает evidence, выбирает targeted follow-up или finish и отбирает собственный ranked list IDs. Lexical-роль ориентирована на точные термины, названия, даты и номера; dense-роль — на смысловые формулировки. Ни одна роль не вызывает backend другой роли.

Предусмотри peer report с canonical IDs и полным raw text выбранных observations. Peer report не содержит numeric scores и не заменяет собственную оценку другой роли. Не задавай обязательное число searches; роли могут завершаться независимо и после разного числа шагов.

Финальный ranked list формируется только из двух agent-selected rankings через заранее зафиксированный deterministic rank-based fusion и dedup. Не используй все discovered chunks, скрытый backfill или дополнительный LLM-arbiter. Итог — не более 60 canonical observed IDs, затем common scorer.

Добавь behavior tests на независимость backends, разные stopping decisions, полные peer payloads, deterministic fusion/dedup, отсутствие read tool/scores, selected != discovered и seeds. Сохраняй role-specific raw/discovered/observed/selected diagnostics. После tests выполни один target-only smoke.

References:
ReAct: https://arxiv.org/abs/2210.03629
MA-RAG как architectural reference: https://arxiv.org/abs/2505.20096
```

## 11. Собственный AR-2-QA

```text
Разработай AR-2-QA: независимые lexical BM25 и dense Dense-Jina ReAct retrieval-агенты плюс QA-controlled outer loop. Название системы в runner: AR-2-QA. Не удаляй QA и не превращай систему в AR-2 или фиксированный двухраундовый pipeline.

Каждая роль самостоятельно ищет, читает полные тексты через search, оценивает evidence и формирует agent-selected ranking. Peer reports содержат canonical IDs и полный raw text. Numeric scores и read tool отсутствуют.

QA получает original question, полные тексты релевантных observations, историю missing facets, QA assessments и предыдущих follow-ups. При неполном покрытии QA инициирует targeted дополнительный retrieval конкретной роли или обеих ролей. QA проверяет полноту существенных evidence aspects, а не наличие краткого ответа. QA не добавляет IDs самостоятельно.

Сохрани адаптивную независимую остановку ролей без обязательного expansion. Финальный список формируется из agent-selected rankings тем же заранее зафиксированным deterministic fusion, что и AR-2, без всего discovered pool и backfill.

Добавь behavior tests на role-targeted QA follow-up, обе роли, полную QA history, one-round finish, deterministic fusion/dedup, отсутствие scores/read tool и seeds. Сохраняй role/QA traces и stop reasons. После tests выполни один target-only smoke.

References:
ReAct: https://arxiv.org/abs/2210.03629
MA-RAG: https://arxiv.org/abs/2505.20096
Completeness checking: https://arxiv.org/abs/2506.16988
```

## 12. Собственный Coordinated

```text
Разработай Coordinated multi-agent retriever: planner, BM25/Dense workers, optional targeted expansion, peer reports и arbiter. Название системы в runner: Coordinated. QA-компонент не добавляй.

Planner определяет evidence aspects и targeted queries. Каждый заявленный planned/follow-up query должен реально выполняться соответствующим backend; запрещено генерировать queries, но искать только исходный вопрос. BM25 worker специализируется на точной лексике, Dense-Jina worker — на смысловом поиске.

Workers получают canonical IDs и полный raw text через search, самостоятельно оценивают evidence и отбирают worker-selected candidates. Peer reports и arbiter payloads содержат canonical IDs и полный raw text оцениваемых chunks, без numeric scores и summaries вместо raw text.

При непокрытых аспектах выполняется targeted expansion. Не делай expansion обязательным для простых вопросов и не задавай обязательное число searches. Arbiter изучает worker-selected candidate evidence и формирует финальный ranked list 0..60 IDs. Не передавай весь discovered pool автоматически в common reranker и не делай backfill. Не добавляй отдельный read tool.

Добавь coordination tests на фактическое выполнение каждого planned query нужным backend, optional no-expansion finish, targeted follow-up, полные worker/arbiter payloads, deterministic dedup, arbiter selection, invalid IDs и seeds. Сохраняй planner/worker/arbiter traces, executed queries, stop reasons и raw/discovered/observed/selected diagnostics. После tests выполни один target-only smoke.

Architectural reference:
MA-RAG paper: https://arxiv.org/abs/2505.20096
MA-RAG code: https://github.com/thangylvp/MA-RAG
```

## Рекомендуемый порядок выполнения

1. `Query2doc-Dense-Jina` — наиболее простая paired dense ablation.
2. `MuGI-Dense-Jina` — строго по native dense integration.
3. `CSQE-Dense-Jina` — на тех же expansions.
4. `RAG-Fusion-Dense-Jina` — новая dense multi-query system.
5. `AR-1`.
6. `AR-1-QA`.
7. `AR-2`.
8. `AR-2-QA`.
9. `Coordinated`.
10. `BGE-M3-Hybrid` — только после отдельного решения включить optional baseline.

Для backend ablations не выбирай лучший backend как единственный результат метода. Сохраняй paired BM25/Dense строки как ablation, а основные выводы делай внутри backend-matched сравнений:

- BM25 methods против BM25;
- Dense-Jina methods против Dense-Jina;
- AR-1/AR-1-QA и hybrid coordinated configurations против B1W;
- разные backends между собой — только как сравнение полных систем, а не изолированный эффект алгоритма.
