# Обновление источников для Introduction и Related Work

## Основные первичные источники

[1] Hu E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models*. 2021. Локальная копия: `Lora. Low-rank adaption of llm.pdf`. Внешняя запись: https://arxiv.org/abs/2106.09685.

[2] Dettmers T. et al. *QLoRA: Efficient Finetuning of Quantized LLMs*. 2023. arXiv:2305.14314. Внешняя запись: https://arxiv.org/abs/2305.14314. Используется как первичный источник для NF4, double quantization и QLoRA.

[3] Qwen Team. *Qwen2.5-0.5B-Instruct*. Hugging Face model card. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct. Используется как источник идентичности и описания базовой модели, применённой в эксперименте.

[4] Qwen Team. *Qwen2.5 Technical Report*. 2024. arXiv:2412.15115. Используется как дополнительный источник семейства Qwen2.5 и его общей технической характеристики.

[5] Sismetanin. *RuSentiTweet*. GitHub repository. https://github.com/sismetanin/rusentitweet. Используется как источник корпуса, файлов train/test и исходных категорий разметки.

## Источники по PEFT и контексту

[6] Ding N. et al. *Parameter-Efficient Fine-Tuning of Large-Scale Pre-Trained Language Models*. Nature Machine Intelligence, 2023. DOI: 10.1038/s42256-023-00626-4. Локальная копия: `Parameter-efficient fine-tuning of large-scale pre-trained language models.pdf`.

[7] Han Z. et al. *Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey*. Локальная копия: `Parameter-Efficient Fine-Tuning for Large Models..pdf`.

[8] Xu L. et al. *Parameter-Efficient Fine-Tuning Methods for Pretrained Language Models: A Critical Review and Assessment*. IEEE TPAMI, 2026. DOI указан в локальном PDF. Локальная копия: `Parameter-Efficient Fine-Tuning Methods.pdf`.

[9] Mao Y. et al. *A Survey on LoRA of Large Language Models*. 2024. Локальная копия: `A survey on LoRA of large language models.pdf`.

[10] Zhang X. et al. *Machine Translation with Large Language Models: Prompting, Few-shot Learning, and Fine-tuning with QLoRA*. Proceedings of WMT 2023, pp. 468–481. Локальная копия: `QLoRA. Machine Translation with LLM. Promting, Few-shot learning, fine-tuning.pdf`. Используется как прикладной пример QLoRA, а не как первоисточник метода.

## Как обновить ссылки в текстах

В Introduction:

- утверждение о PEFT ссылать на [6–8];
- описание LoRA — на [1];
- описание QLoRA — на [2];
- описание Qwen2.5 — на [3–4];
- описание RuSentiTweet — на [5].

В Related Work:

- раздел PEFT — [6–9];
- раздел LoRA — [1, 9];
- раздел QLoRA — [2, 10];
- описание прикладной задачи и корпуса — [3, 5].

## Важное правило интерпретации

Локальная работа Zhang et al. показывает применение QLoRA в машинном переводе. Её результаты нельзя переносить на классификацию тональности без оговорок. Основное методологическое обоснование QLoRA должно опираться на Dettmers et al. [2].
