# Methodology and Experimental Setup

## Research design

The study compares three configurations of Qwen/Qwen2.5-0.5B-Instruct for three-class sentiment classification of Russian-language tweets:

1. Baseline: the pretrained instruct model without additional fine-tuning or adapter;
2. LoRA: the FP16 base model with a trained Low-Rank Adaptation adapter;
3. QLoRA: a LoRA adapter trained on a 4-bit quantized base model.

The design separates classification quality from computational efficiency. Quality is evaluated on the held-out test set. Inference efficiency is evaluated with dedicated measurements using identical examples and runtime conditions. Historical training measurements are reported separately because their recording procedure was less controlled than the later inference benchmark.

## Dataset and preprocessing

The RuSentiTweet dataset was loaded from the sismetanin/rusentitweet GitHub repository using rusentitweet_train.csv and rusentitweet_test.csv. The original labels were positive, neutral, negative, skip, and speech. The skip and speech categories were excluded.

After filtering, the train portion contained 8,842 examples and the test portion contained 2,211 examples. A stratified 10% validation split was created from filtered train with random_state=42:

| Split | Examples |
|---|---:|
| Train | 7,957 |
| Validation | 885 |
| Test | 2,211 |

The test distribution was 1,068 neutral, 660 negative, and 483 positive examples. The original train and test portions were checked for overlaps by ID and by normalized text using strip() and lower(); none were found. Test was not passed to the training Trainer or used to select the reported configuration. The supplied notebook does not preserve a separate train-validation overlap check beyond the fact that validation was generated as a split from train.

The system prompt was:

Classify the sentiment of a Russian tweet. Reply with exactly one label: positive, neutral, or negative.

The Qwen chat template was used for training and inference. During training, prompt tokens were replaced with -100 in labels, so loss was calculated on the target answer and terminating template tokens. The implementation checked the target label and rejected sequences longer than MAX_LENGTH=160 during dataset encoding.

## Model adaptation

LoRA and QLoRA used the same adapter configuration:

| Parameter | Value |
|---|---|
| Task type | CAUSAL_LM |
| Rank r | 8 |
| lora_alpha | 16 |
| lora_dropout | 0.05 |
| Bias | none |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |

The adapter contains 4,399,104 trainable parameters, or 0.8826% of the model with the recorded adapter configuration. Historical common training settings were one epoch, per-device training batch size 4, gradient accumulation 4, learning rate 2e-4, weight decay 0.01, 25 warmup steps, FP16, no gradient checkpointing, adamw_torch, seed 42, and data_seed 42.

QLoRA used 4-bit NF4 quantization, FP16 compute dtype, double quantization, and prepare_model_for_kbit_training. The saved QLoRA adapter itself contains FP32 LoRA tensors; the 4-bit setting applies to the base model used with the adapter.

Historical logs show 249 optimizer steps for both adapter runs. The supplied notebook does not preserve enough information to determine whether this reflects a different global batch size or the use of more than one GPU. This ambiguity is documented and is not resolved by the later single-GPU inference benchmark.

## Generation and classification procedure

Generation was deterministic: max_new_tokens=5, do_sample=False, KV-cache enabled, and pad_token_id set to the tokenizer EOS token. The answer was decoded, lowercased, stripped of selected punctuation, and accepted only if it matched positive, neutral, or negative. Other outputs were recorded as INVALID.

All reported validation and test evaluations had zero INVALID outputs. The full test evaluation used the same prompt, template, generation settings, and 2,211 examples for all three models. Accuracy, per-class precision/recall/F1, Macro-F1, and confusion matrices were computed with class order positive, neutral, negative.

The maximum tokenized test message length was 91, with a 95th percentile of 50 and a 99th percentile of 59 under the notebook length check. No test message exceeded 160 tokens. The original inference function did not explicitly enable truncation; therefore, the accurate statement is that no observed test message required truncation under the recorded check.

## Test evaluation and paired analysis

The test set was evaluated for each model and predictions were saved with message IDs. The LoRA CSV was directly verified. The original QLoRA prediction CSV was unavailable, so QLoRA test predictions were regenerated from the saved adapter without retraining. The regenerated aggregate metrics and confusion matrix exactly matched the historical QLoRA report; exact identity of every historical QLoRA prediction cannot be established without the original file.

To quantify uncertainty in the fixed-model LoRA-QLoRA comparison, a paired percentile bootstrap was performed on 2,211 aligned examples. Each of 20,000 resamples drew 2,211 examples with replacement using the same indices for both models. NumPy default_rng with seed 42 was used. The primary statistic was Macro-F1 difference, defined as LoRA minus QLoRA; Accuracy difference was secondary. The intervals are 95% percentile intervals. They do not account for training-seed variability, author/thread clustering, or hyperparameter search uncertainty.

## Standardized inference benchmark

The first inference benchmark used a fixed validation subset of 200 examples selected with random_state=42. The same IDs and order were used for all models. It ran on one Tesla T4 at cuda:0; the second available GPU was not used.

For each model, 20 requests were used for warm-up and five measured passes of 200 examples were performed at batch size 1. Timing covered tokenization, transfer to GPU, generation, decoding, and label parsing. Model loading, CSV writing, and analysis were excluded. CUDA synchronization was performed before and after each timed pass. Reported time is the mean and sample standard deviation across five passes. Throughput was computed for each pass as N/T and averaged across passes. Peak allocated and reserved memory were read from PyTorch CUDA counters after resetting peak statistics before each pass.

This measured the complete sequential classification function, not GPU kernel time alone. The fixed order of model runs and absence of separate-session repetitions leave possible effects from GPU frequency, temperature, allocator state, and runtime drift.

## Batch-size benchmark

The batch-size study used the same 200-message validation subset and one T4. Baseline, LoRA, and QLoRA were measured at batch sizes 1, 4, and 8. Each configuration used 20 warm-up messages and five timed passes of all 200 messages. The batch implementation used left padding, PAD equal to EOS, deterministic generation, KV-cache, evaluation mode, inference mode, and CUDA synchronization before and after each timed pass.

Timing included tokenization, transfer, batched generation, decoding, and parsing. Amortized time was total pass time divided by 200; it is not latency of an individual request and does not include queueing time needed to accumulate a batch. The first measured pass per configuration was saved for prediction comparison. Prediction changes relative to batch size 1 were counted on the full 200-example subset.

The 45 raw measurements, nine summary rows, 1,800 saved predictions, and protocol were checked for consistent IDs, labels, generated-token counts, timing formulas, and summary statistics. This benchmark is reported separately from the earlier sequential batch-size-1 benchmark because the implementations and session conditions differ.

## Adapter storage audit

The saved LoRA and QLoRA directories were inspected without loading the base model. Each adapter_model.safetensors file contains 336 FP32 tensors and 4,399,104 parameters. The tensors cover A/B matrices for seven target modules across 24 layers. Header offsets are contiguous and consistent with tensor shapes; no NaN, Inf, or completely zero tensor was found. Each adapter weight file is 17,640,136 bytes, or 16.822945 MiB. The full directory size excluding the macOS .DS_Store file is 27.724854 MiB.

The two adapters have identical configuration and tokenizer files but different parameter values. The measured adapter file size does not include the base model and is not a substitute for full model size or GPU memory.

## Hardware and software

The historical notebook recorded Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 5.20.2, Datasets 4.8.5, Accelerate 1.15.0, PEFT 0.21.2, bitsandbytes 0.50.2, and Tesla T4 GPUs with approximately 14.56 GiB each. The later inference benchmark used the same core software versions and one T4 at cuda:0. The dataset was loaded from the repository main URL; dataset and model revisions were not recorded.

Historical training wall time and memory are reported separately from the controlled inference benchmark. Training time included trainer.train() and end-of-epoch validation; there were no repeated training runs and the notebook history does not fully establish process-level memory isolation. These values are descriptive observations of the recorded runs, not definitive causal comparisons of LoRA and QLoRA training efficiency.
