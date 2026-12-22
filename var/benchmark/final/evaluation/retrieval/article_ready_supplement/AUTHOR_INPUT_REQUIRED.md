# Author input required

Этот файл разделяет сведения, подтверждённые пользователем, и остающиеся ограничения. Неподтверждённые детали не следует выводить из названий файлов, числа annotation packs, model prompts или метрик.

## Resolved: сведения, подтверждённые пользователем

См. согласованное описание в [dataset_construction.md](dataset_construction.md).

- **Источник корпуса — resolved:** 65 нормативных правовых актов получены из открытых источников. Это не утверждение о подтверждённом официальном URL для каждого документа.
- **Дата формирования корпуса — resolved:** документы были актуальны на момент формирования набора в сентябре 2026 года.
- **Происхождение вопросов — resolved:** 630 вопросов собраны вручную от экспертов предметной области. Дата сбора вопросов и число экспертов этим не устанавливаются.
- **Способ аннотации — resolved:** LLM использовались для формирования и оценки кандидатов, после чего выполнялся ручной аудит evidence и покрытия вопросов, пересмотр кандидатов и дополнительный поиск evidence. Ручной аудит не описывается как независимая повторная разметка всех qrels.

## Оставшиеся ограничения и открытые сведения

### Вопросы и аннотация

1. **Число экспертов и точная квалификация:** требуются число участников, их роли, обучение и точная предметная квалификация. Число annotation-pack partitions не является доказательством числа экспертов или аннотаторов.
2. **Период сбора вопросов:** дата или период сбора вопросов не подтверждены и не должны выводиться из даты формирования корпуса или даты frozen benchmark.
3. **Детальная инструкция аннотации:** остаются открытыми полные decision rules для relevance 1/2, sufficient/partial/insufficient coverage, multi-chunk evidence, adversarial review и no-GT review. ADORE judge prompt не является инструкцией разметки датасета.
4. **Независимая двойная разметка и inter-annotator agreement:** независимая двойная человеческая разметка с измеренным межаннотаторским согласием отсутствует. Не следует приписывать ручному аудиту независимость, повторное аннотирование всех qrels или измеренное agreement.
5. **Разрешение споров:** детальные правила adjudication и разрешения разногласий не подтверждены.
6. **Исторические pooling archives:** полный перечень retriever/run/depth/query variants, deduplication rules, reviewer workloads, candidate pools, rejected pairs и per-review decisions не сохранён в пакете. Aggregate arithmetic не восстанавливает эти archives и не позволяет оценивать annotation-pool recall или false-negative rate.

### Документы и duplicates

7. **Официальные URL по каждому документу:** для каждой строки `document_inventory.csv` остаются открытыми официальный URL, официальная дата публикации и подтверждение авторитетной revision. Filename dates и generic links в parsed text не являются таким подтверждением.
8. **Ручной semantic-duplicate review:** необходимо вручную проверить exact normalized-text clusters из `chunk_qrels_audit.json`, их объяснение и qrel coverage. Для semantic near-duplicates нужен отдельный review protocol; embedding similarity сама по себе не доказывает семантическое дублирование.

### Reproducibility и внешняя проверка

9. **Upstream revision Qwen GGUF:** требуется upstream repository/distribution и immutable source revision локального GGUF. Filename, byte size и SHA-256 уже зафиксированы.
10. **Dense-Jina max context:** требуется явно подтвердить effective maximum sequence/context для document/index и query encoding, если этот параметр задавался. Saved config фиксирует reranker context 32,768 tokens, но не отдельный dense-encoder context.
11. **Независимый external held-out test:** отсутствует. Группы из уже оценённого набора не должны переупаковываться как новый external test.
