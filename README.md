# End-to-end оптимизация компактной LLM: материалы исследования

Этот каталог содержит manuscript, таблицы результатов, графики, протоколы измерений и документы для исследования Baseline, LoRA и QLoRA на модели `Qwen/Qwen2.5-0.5B-Instruct`.

Эксперимент выполнен на датасете RuSentiTweet для трёхклассовой классификации тональности русскоязычных сообщений:

- `positive`;
- `neutral`;
- `negative`.

Основная аппаратная среда — Kaggle Tesla T4. Test-качество оценивалось на 2 211 сообщениях. Инференс-бенчмарки выполнялись на validation-подвыборке из 200 сообщений.

## Быстрый порядок чтения

1. `manuscript_ru_v2.md` — актуальная полная версия статьи.
2. `research_results_summary.md` — техническая сводка чисел и ограничений.
3. `conclusion.md` — финальный раздел Conclusion.
4. `methodology_experimental_setup.md` — методология на английском языке.
5. `figures/` — графики для статьи.
6. `test_quality.csv`, `inference_batchsize.csv`, `quality_bootstrap.csv` — основные числовые таблицы.
7. `sources_manifest.json` — хеши и происхождение артефактов.

## Основные документы статьи

### `manuscript_ru_v2.md`

Актуальный русский manuscript draft. Включает:

- аннотацию;
- ключевые слова;
- список сокращений;
- введение;
- обзор связанных работ;
- цель и исследовательские вопросы;
- методологию;
- результаты;
- анализ ошибок;
- обсуждение;
- ограничения;
- заключение;
- список литературы по рабочему ГОСТ-формату;
- приложения.

Это основной файл для дальнейшей редакторской работы и переноса в Word или LaTeX.

### `manuscript_draft_ru.md`

Предыдущая рабочая версия полного manuscript. Используется для сравнения редакционных изменений. Актуальной считается `manuscript_ru_v2.md`.

### `methodology_experimental_setup.md`

Англоязычная версия методологии и Experimental Setup. Содержит подробное описание:

- датасета и разбиения;
- конфигураций LoRA и QLoRA;
- процедуры генерации;
- test-оценки;
- bootstrap-анализа;
- последовательного и пакетного инференса;
- аудита адаптеров;
- программной и аппаратной среды.

### `conclusion.md`

Финальная русскоязычная версия раздела Conclusion, согласованная с результатами эксперимента.

### `conclusion_draft.md`

Более ранняя рабочая версия Conclusion. Для итоговой статьи использовать `conclusion.md`.

### `discussion_draft.md`

Развёрнутый рабочий черновик раздела Discussion. В нём подробнее обсуждаются Baseline, LoRA, QLoRA, batch size, ошибки, ограничения и ответы на исследовательские вопросы.

### `editorial_checks.md`

Список редакционных проверок перед подачей статьи. Включает:

- статус ГОСТ-оформления;
- состояние библиографии;
- ограничения онлайн-проверки источников;
- сведения о Dettmers et al.;
- роли статьи PeerJ и GitHub-репозитория RuSentiTweet;
- открытые формальные задачи перед подачей.

### `introduction_related_work_sources.md`

Рабочая карта источников для Introduction и Related Work. Указывает, какой источник использовать для PEFT, LoRA, QLoRA, Qwen2.5 и RuSentiTweet.

## Таблицы качества

### `test_quality.csv`

Основные test-метрики Baseline, LoRA и QLoRA на 2 211 сообщениях:

- Accuracy;
- Macro-F1;
- число правильных ответов;
- интервалы bootstrap там, где они рассчитывались;
- источник предсказаний.

### `test_class_metrics.csv`

Метрики по каждому классу и каждой модели:

- support;
- precision;
- recall;
- F1.

Используется для анализа того, какие классы наиболее сложны и как меняется Recall `neutral`.

### `test_confusion_matrices.csv`

Long-format таблица confusion matrices на test. Каждая строка содержит:

- модель;
- истинный класс;
- предсказанный класс;
- количество сообщений.

### `quality_bootstrap.csv`

Результаты парного bootstrap для LoRA и QLoRA:

- Accuracy каждой модели;
- Macro-F1 каждой модели;
- разность LoRA − QLoRA;
- 95%-е percentile-интервалы;
- bootstrap standard error.

Bootstrap выполнен на 20 000 выборок с общими индексами для обеих моделей и seed 42. Интервалы относятся к фиксированным обученным моделям и не учитывают вариативность обучения.

### `historical_training.csv`

Исторические показатели обучения LoRA и QLoRA:

- время `trainer.train()`;
- train loss;
- validation loss;
- peak allocated/reserved memory;
- число шагов в сохранённом логе.

Эти данные описывают конкретные исторические запуски. Они не являются таким же стандартизированным бенчмарком, как поздние измерения инференса.

### `adapter_storage.csv`

Размеры сохранённых LoRA- и QLoRA-адаптеров:

- число параметров;
- формат хранения;
- размер файла весов в байтах, MB и MiB;
- размер полного комплекта файлов без `.DS_Store`;
- SHA-256 файла весов.

Размер адаптера не равен размеру полной модели и не равен потреблению VRAM.

## Таблицы инференса

### `inference_bs1_initial.csv`

Первоначальный стандартизированный benchmark при batch size 1:

- 20 запросов прогрева;
- 5 измеряемых проходов;
- 200 validation-сообщений;
- среднее время;
- медиана;
- стандартное отклонение;
- throughput;
- allocated/reserved memory.

Эта серия хранится отдельно от последующей batch-size серии, поскольку использовалась другая реализация функции измерения.

### `inference_batchsize.csv`

Итоговая сводка отдельной серии для всех моделей и batch size 1, 4 и 8. Для каждой из 9 конфигураций указаны:

- среднее, медиана и SD времени;
- амортизированное время на сообщение;
- throughput;
- ускорение относительно BS=1;
- peak allocated/reserved memory;
- изменения предсказаний;
- Accuracy и Macro-F1 на validation-подвыборке.

### `benchmark_source_archive/`

Архив исходных файлов batch-size benchmark. Содержит:

- `inference_batchsize_all_runs.csv` — все 45 измерений: 3 модели × 3 batch size × 5 повторов;
- `inference_batchsize_lora_all_runs.csv` — отдельная копия 15 измерений LoRA;
- `inference_batchsize_predictions.csv` — 1 800 сохранённых предсказаний: 9 конфигураций × 200 сообщений;
- `inference_batchsize_protocol.json` — протокол измерения;
- `inference_batchsize_summary.csv` — исходная сводка;
- `batchsize_audit_report.md` — аудит и интерпретация benchmark;
- `validation_results.json` — результаты проверки согласованности 45 измерений;
- `manifest.json` — размеры и SHA-256 файлов архива.

### `benchmark_source_archive/inference_batchsize_protocol.json`

Фиксирует условия batch-size эксперимента:

- GPU и устройство;
- порядок запуска моделей;
- batch size;
- число повторов и прогревов;
- prompt и параметры генерации;
- padding;
- CUDA synchronization;
- версии библиотек;
- QLoRA quantization settings;
- ID validation-подвыборки.

## Графики

Каталог `figures/` содержит графики, подготовленные из сохранённых CSV без новых запусков:

### `figures/test_quality.png` и `figures/test_quality.svg`

Accuracy и Macro-F1 Baseline, LoRA и QLoRA на test. PNG предназначен для быстрого просмотра и вставки в документы; SVG — для редактирования и публикации без потери качества.

### `figures/confusion_matrices_test.png` и `figures/confusion_matrices_test.svg`

Три confusion matrix на test. Числа показывают количество сообщений, цвет показывает долю внутри истинного класса.

### `figures/throughput_batch_size.png` и `figures/throughput_batch_size.svg`

Throughput Baseline, LoRA и QLoRA при batch size 1, 4 и 8. Вертикальные отрезки показывают SD throughput по пяти проходам.

### `figures/memory_batch8.png` и `figures/memory_batch8.svg`

Peak allocated GPU-память при batch size 8. Это счётчик PyTorch allocator для процесса, а не полный расход VRAM устройства.

## Проверка и воспроизводимость

### `sources_manifest.json`

Машиночитаемый список:

- исходных файлов;
- deliverables;
- размеров;
- SHA-256;
- статуса проверки;
- даты редакционной сборки.

Используется для проверки целостности архива.

### `article_v2_checks.json`

Результаты финальных редакционных проверок:

- наличие manuscript;
- количество рисунков;
- наличие PNG и SVG;
- наличие сокращений;
- количество приложений;
- количество библиографических записей;
- отсутствие новых экспериментов при сборке версии.

## Источники экспериментальных данных

Вне этого каталога, в папке эксперимента, хранятся:

- `rusentitweet_experiments.ipynb` — исходный Kaggle/Jupyter Notebook;
- `baseline/` — Baseline test/validation predictions и первоначальный Baseline benchmark;
- `lora_test_predictions.csv` — test-предсказания LoRA;
- `lora_validation_predictions.csv` — validation-предсказания LoRA;
- `qlora_test_predictions_recovered.csv` — восстановленные test-предсказания QLoRA;
- `qlora_validation_predictions.csv` — validation-предсказания QLoRA;
- `qwen_lora_adapter/` — сохранённый LoRA-адаптер;
- `qwen_qlora_adapter/` — сохранённый QLoRA-адаптер.

Исторический QLoRA test CSV отсутствовал, поэтому `qlora_test_predictions_recovered.csv` был получен повторной оценкой сохранённого адаптера без повторного обучения. Его aggregate metrics и confusion matrix совпали с историческим отчётом; побайтовое совпадение каждого исторического предсказания не подтверждено.

## Статус проекта

Научная часть исследования завершена в согласованном объёме. В комплекте зафиксированы:

- результаты Baseline, LoRA и QLoRA;
- class-wise анализ и ошибки;
- paired bootstrap;
- стандартизированный инференс при BS=1;
- batch-size benchmark;
- аудит размеров адаптеров;
- ограничения методологии;
- русскоязычный manuscript draft;
- графики и приложения.

Перед подачей статьи остаются формальные задачи:

1. добавить данные авторов, университета и научного руководителя;
2. проверить шаблон кафедры или журнала;
3. подтвердить даты обращения и финальные реквизиты онлайн-источников;
4. при необходимости перенести manuscript в Word или LaTeX;
5. проверить итоговый PDF после верстки.

## Ограничения интерпретации

Результаты относятся к одной модели, одному корпусу, одному prompt-сценарию и аппаратной среде Kaggle Tesla T4. Вариативность обучения по нескольким seed не измерялась. CPU-инференс, пользовательский ноутбук и другие GPU не проверялись. Исторические показатели обучения измерены менее строго, чем поздние inference benchmarks.

Размер адаптера, peak allocated, peak reserved, throughput и время обработки — разные характеристики. Ни одна из них отдельно не является универсальной оценкой эффективности модели.
