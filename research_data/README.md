# Supporting material / Дополнительные материалы

## Data and methods / Данные и методика

The CSV and JSON files preserve the numerical aggregates used in the manuscripts. No runs were added for this revision.
Числовые агрегаты CSV и JSON совпадают с использованными в рукописях. Новые прогоны для этой версии не проводились.

- `research_data/csv/` — all 11 master tables / все 11 итоговых таблиц.
- `research_data/*results.json` and `unified_a_add_results.json` — saved summaries for A–E / сохранённые сводки.
- `research_data/scripts/` — available experiment scripts. The Series E script contains the synthetic records, prompts, ten configurations and scoring function. The original Colab orchestration requires the project-specific `colab_runner` and a prepared Colab environment. / Доступные скрипты экспериментов. Скрипт E содержит синтетические записи, инструкции, десять конфигураций и оценщик. Исходная оркестрация требует проектного модуля `colab_runner` и подготовленного окружения Colab.
- `research_data/figures/` — graphics used in the full versions, plus the Series B1 chart used in the INJOIT version / рисунки из полных версий и график серии B1 для версии INJOIT.
- `research_data/task_suite.json` — diagnostic task set / диагностический набор задач.
- `research_data/manuscript_*` and `injoit_ru.txt` — text sources for this revision / текстовые исходники редакции.

## Metric dictionary / Словарь показателей

- **Prompt processing time, D1/E.** Historical archive fields `Avg_TTFT_ms` and `avg_ttft_ms` contain server `timings.prompt_ms` values. End-to-end latency uses request wall time plus measured compression overhead where applicable.
- **Время обработки промпта, D1/E.** В исторических полях `Avg_TTFT_ms` / `avg_ttft_ms` записаны значения `timings.prompt_ms`. Полная задержка складывается из времени запроса и замеренного времени сжатия, если сжатие применялось.
- **D1 QA.** The scorer checks for a case-insensitive substring match against the reference answer. `Summary_ROUGEL_vs_1x` uses each configuration's 1x summary as its reference.
- **D1 QA.** Оценщик ищет эталонную подстроку без учёта регистра. `Summary_ROUGEL_vs_1x` сравнивает резюме с вариантом 1x той же конфигурации.
- **C unknown.** `Unknown_Preds` combines outcomes without a recognized label and, in GGUF evaluation, request exceptions.
- **C unknown.** `Unknown_Preds` учитывает исходы без распознанной метки. При оценке GGUF сюда также входят исключения при запросе.
- **E JSON check success.** Historical `JSON_Valid_Rate` counts cases where JSON decoding, object field access and numeric coercion finish without exceptions. `Exact_Match_Count` further requires the name to match and both numeric fields to fall inside the declared tolerances.
- **E проверка JSON.** Историческое поле `JSON_Valid_Rate` показывает долю ответов, для которых разбор, обращение к полям объекта и числовое преобразование не вызвали исключения. Для `Exact_Match_Count` дополнительно проверяются имя узла и два числовых допуска.

The archived D1 aggregates omit per-request completion counts. Per-document responses and the final daemon stdout for the ten-profile Series E run were not retained.
В агрегатах D1 отсутствуют счётчики выходных токенов. Отдельные ответы и сырой вывод финального десятипрофильного прогона серии E не сохранились.

Primary dataset records / Публикации наборов данных
- WikiText-2 — https://arxiv.org/abs/1609.07843
- RuSentiTweet — https://doi.org/10.7717/peerj-cs.1039
