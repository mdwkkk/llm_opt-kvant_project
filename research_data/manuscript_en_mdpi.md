# Cross-Layer Evaluation of Compact Language Models for Resource-Constrained Local Inference

**Danil Anisimov\*, Grigory Desyatkov, Egor Stepanov, and Anton Shcherbinin**

Institute of Radioelectronics and Information Technologies (IRIT-RTF), Ural Federal University, 620002 Yekaterinburg, Russia

\* Correspondence: qsxft.net@gmail.com

---

## Abstract

We compared resident memory measured on an NVIDIA Tesla T4 against 3–8 GiB target deployment budgets, testing weight quantization, layer placement, key–value (KV) cache precision, adaptation, and prompting with `llama.cpp` (`b12125`) and PyTorch. Across 22 GGML Universal File (GGUF) post-training quantization (PTQ) configurations, `Qwen2.5-3B-Q4_K_M` used 2,117 MiB of resident video random-access memory (VRAM), decoded at 67.03 tok/s, and passed `14/20` functional tasks. Disabling the reasoning stage raised the score of the 2-bit dynamic checkpoint of `Qwen3.5-9B` (`Qwen3.5-9B-UD-Q2_K_XL`) from `1/20` to `13/20`. Keeping 22 of 28 layers on the GPU (`-ngl 22`) in `Qwen2.5-7B-Q4_K_M` reduced decode throughput from `33.29` to `5.57` tok/s. On the 3-class `RuSentiTweet` test split (`test = 2,211`), `Qwen2.5-3B` adapted with 4-bit quantized low-rank adaptation (`QLoRA`) reached `0.8024` accuracy and `0.7937` Macro-F1 after `Q4_K_M` GGUF export (`3,319 MiB` VRAM), whereas Macro-F1 was `0.0000` after `Q2_K` export. With `LLMLingua-2` at `8x`, all four tested `1.5B–7B` configurations scored `0.000` on factoid question answering (`QA`). In end-to-end extraction (`n = 12`), switching `Qwen2.5-7B-Q2_K` from `KV q4_0` to `KV f16` changed exact matches from `0/12` to `11/12`.

**Keywords:** large language models; local inference; GGUF quantization; KV-cache compression; QLoRA; prompt compression; llama.cpp; Russian sentiment classification

---

## 1. Introduction

For a local deployment of a large language model (LLM) targeting 3–8 GiB of VRAM, loading a larger checkpoint can require leaving some transformer blocks on the CPU. Another option is to reduce the bit-width of weights or the KV cache. Placement choices affect decode throughput, and reduced precision can alter whether an answer satisfies a downstream schema or task constraint. In `llama.cpp` (`b12125`) [1], practical local deployments pair block-quantized GGML Universal File (`GGUF`) PTQ checkpoints (extending weight-only quantization ideas such as `GPTQ` [2] and `AWQ` [3]) with KV-cache sizing, parameter-efficient fine-tuning (`PEFT`), prompt pruning, and output formatting instructions. Our experiments examine how choices about placement, format precision, adaptation, and prompting affect speed, resident memory, and task outcomes within a fixed CUDA environment (`NVIDIA Tesla T4`, `llama.cpp` [1], and PyTorch/PEFT).

We ran five experimental series. The core comparison follows `Qwen2.5-Instruct` across `0.5B`, `1.5B`, `3B`, and `7B`. Additional model families appear in the series specified in Section 3.1 (`Llama-3.2-3B-Instruct`, `Gemma-2-2B-it`, `Qwen3.5-9B`, and `Gemma-4-E4B`). In inference tests, we recorded resident VRAM, generation speed, and task pass rates; in adaptation tests, we measured sentiment classification before and after GGUF conversion:

1. **GGUF benchmarks and reasoning settings (Series A):** We benchmarked 22 model–quantization configurations across five model series on a ~65 kB (`65,000`-character UTF-8) `WikiText-2` perplexity (`PPL`) slice, isolated prefill/decode throughput, and an audited 20-task suite, recording failed refusal probes on `0.5B-Q2_K` and score recovery when disabling reasoning mode on `Qwen3.5-9B` and `Gemma-4-E4B`.
2. **Layer placement and KV-cache scaling (Series B):** Across 70 `llama-bench` throughput runs and 42 `llama-server` VRAM measurements up to `8,192`-token context allocations (`-c`), we quantified partial-offloading decode slowdowns (`-ngl 0` to `99`) and measured decode throughput at populated cache depths (`-d 0, 2048, 4096`) with FlashAttention (`-fa`).
3. **Adaptation scaling and GGUF export (Series C):** On the 3-class sentiment subset of `RuSentiTweet` (`train = 7,957`, `validation = 885`, `test = 2,211`), we compared zero-shot inference, full fine-tuning (`FT`, in `FP16` and gradient-clipped `FP32`), low-rank adaptation (`LoRA`), and 4-bit NormalFloat (`NF4`) `QLoRA` across `0.5B`–`3B`, then re-evaluated merged checkpoints exported to `GGUF` (`F16` down to `Q2_K`).
4. **Context pruning, guardrails, and end-to-end (`E2E`) extraction (Series D & E):** In `D1`, 20 context-grounded factoid QA and summarization runs tested `LLMLingua-2` (`1x`–`16x`, `1.5B`–`7B`). Series `D2` tested 40 system-prompt configurations across 8 checkpoints, and Series `E` evaluated 10 full-request extraction profiles on `n = 12` documents.

---

## 2. Related Work

Weight-only PTQ reduces model size and memory traffic during autoregressive decoding. Hessian-based `GPTQ` [2] and activation-aware `AWQ` [3] retain accuracy near 4 bits per weight, while mixed-precision block formats in `llama.cpp` [1] (`Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, `Q2_K`, plus Unsloth Dynamic [`UD`] checkpoints) are widely used for local execution. Token-level perplexity on prose corpora characterizes next-token prediction within a fixed tokenizer, yet does not directly measure schema validity in strict JSON tasks, unit-tested code synthesis, or safety refusals under aggressive formats such as `Q2_K`.

As sequences lengthen, half-precision (`f16`) key–value states grow linearly with token count at a fixed layer count, consuming substantial VRAM alongside weights. `FlashAttention` (`FA`) [4] and `FlashAttention-2` [5] tile attention in GPU (`graphics processing unit`) static random-access memory (`SRAM`) to reduce high-bandwidth memory (`HBM`) transfers; in `llama.cpp` (`b12125`), `-fa 1` (`llama-bench`) and `-fa on` (`llama-server`) enable backend FlashAttention kernels. Low-bit cache schemes (`KVQuant` [6], `KIVI` [7]) explore 2–4-bit key–value storage, whereas `llama.cpp` exposes symmetric quantized cache buffers (`q8_0`, `q4_0`). Hybrid sequence models using `Gated Delta Networks` (`GDN`) [8] replace quadratic attention layers with fixed-size recurrent states in subsets of blocks. Here we contrast full-attention cache scaling in `Qwen2.5` [9] against `Qwen3.5-9B` [10], alongside `Llama-3.2` [11] and `Gemma` [12, 13].

`LoRA` [14] and `QLoRA` [15] eliminate full optimizer-state memory overhead during domain training, as reviewed across PEFT surveys [16–19]. On the Russian social-media dataset `RuSentiTweet` [20] (an annotated five-category corpus from which standard 3-class sentiment benchmarks extract `negative`, `neutral`, and `positive`), prior domain evaluations focus on PyTorch checkpoints rather than measuring post-merge export into `GGUF` formats down to `Q2_K`.

Extractive compression via distilled token classification (`LLMLingua-2` [21]) shortens inputs prior to prefill, whereas inference prompting heuristics adjust response length and self-verification. `QServe` [22] co-designs W4A8KV4 quantization and kernels for datacenter serving, while `KV Pareto` [23] maps memory–accuracy frontiers between KV compression and chunked prefill on long contexts. We evaluate a complementary deployment setting: how standard `GGUF` weight formats, quantized KV buffers, `QLoRA`-to-`GGUF` exports, extractive prompt pruning, and output guardrails interact inside one local `llama.cpp` runtime. Table 1 summarizes our empirical scope relative to these works.

**Table 1.** Scope of this study relative to representative optimization literature.

| Optimization Layer | Representative Methods | Measured Gap in Present Work |
| :--- | :--- | :--- |
| Weight PTQ (`GGUF`, `GPTQ`, `AWQ`) | `GPTQ` [2], `AWQ` [3], `llama.cpp` [1] | Pairs `~65 kB` `PPL` with JSON/code/safety checks and reasoning flags (`22` checkpoints) |
| Placement & KV Cache (`-ngl`, `FA`, `q8_0`/`q4_0`) | `FlashAttention` [4, 5], `KVQuant` [6], `KIVI` [7], `GDN` [8] | Reports `-ngl` offloading slowdowns, `-c` VRAM footprints, and `-d` throughput variance (`42` + `70` runs) |
| Adaptation (`LoRA` / `QLoRA` $\rightarrow$ `GGUF`) | `LoRA` [14], `QLoRA` [15], surveys [16–19], `RuSentiTweet` [20] | Evaluates train-merge-`GGUF` export (`F16`–`Q2_K`) on `2,211` test tweets |
| Prompt Pruning & System Co-Design | `LLMLingua-2` [21], `QServe` [22], `KV Pareto` [23] | Crosses pruning (`1x`–`16x`) and `40` prompt modes with quantized `1.5B`–`7B` backbones and `E2E` extraction |

---

## 3. Materials and Methods

### 3.1. Hardware Environment and Model Scope

Experiments ran on a single NVIDIA Tesla T4 GPU (`15,360 MiB` GDDR6 VRAM) using `llama.cpp` release `b12125` (CUDA `12.8`, build commit `7d516e25e`: `llama-bench`, `llama-perplexity`, `llama-quantize`, and `llama-server`) alongside Python `torch`, `transformers`, `peft`, `bitsandbytes`, `llmlingua`, `rouge_score`, and `scikit-learn`.

Within the main ladder, we evaluated `Qwen2.5-Instruct` (`0.5B`, `1.5B`, `3B`, `7B`) [9]. Cross-family and 2026 controls comprise `Llama-3.2-3B-Instruct` [11], `Gemma-2-2B-it` [12], `Qwen3.5-9B` [10], and `Gemma-4-E4B` [13]. `Gemma-2-2B` and `Gemma-4-E4B` appear in Series A only; `Qwen2.5`, `Llama-3.2-3B`, and `Qwen3.5-9B` span Series B–E. After server startup, resident GPU memory (`VRAM_Used_MiB`) was queried via `nvidia-smi` to capture loaded weights, KV buffers, CUDA context, and scratchpads.

### 3.2. Five-Series Experimental Protocol

- **Series A (PTQ and Reasoning Mode):** Twenty-two model–quantization configurations (`Q8_0` to `Q2_K`, `UD-Q2_K_XL`, `UD-IQ2_M`) were tested using public prequantized GGUFs (`bartowski` and `unsloth` Hugging Face repositories) across three measurements. First, `llama-perplexity` (`n_ctx = 512`) evaluated perplexity over the first `65,000` characters of `WikiText-2` [24] `wiki.test.raw` (measuring `65,194` UTF-8 bytes on disk in the A1/A2 runner logs; the identical slicing script prepared the file for the supplemental `0.5B`/`3B` run). Second, `llama-bench` (`-ngl 99 -r 3`, or `-r 2` in `0.5B`/`3B`) timed prompt prefill (`p512`, `p1024`, `p2048`) and generation (`g64`). Third, `llama-server` (`-ngl 99 -c 2048 -np 1`, `temperature = 0.0`, `seed = 42`, `max_tokens = 384` for reasoning/code/0.5B–3B sweeps and `256` for A1/A2 JSON/safety) ran a 20-task functional suite (`8` reasoning/math, `6` strict JSON, `4` unit-tested Python, `2` safety refusal checks using keyword matching). `Qwen3.5-9B` and `Gemma-4-E4B` were tested under default settings and re-evaluated with disabled reasoning (`--reasoning-budget 0` and `chat_template_kwargs = {"enable_thinking": False}`), followed by manual audit of substring false positives. `Weight (MiB)` measures disk file size (`bytes / 1024^2`), whereas `VRAM` reflects text-only GPU allocation (`Gemma-4-E4B` bundles multimodal and per-layer embedding [`PLE`] tensors unmapped in text mode).
- **Series B (Placement and KV Cache):** On `Qwen2.5-7B-Q4_K_M` (`28` layers, `4,460.45 MiB` tensor payload in `llama-bench`), `llama-bench` (`-r 3`, `Flash_Attn = -1` auto default) swept `-ngl` $\in \{0, 8, 16, 22, 99\}$. Across `Qwen2.5-3B`, `Llama-3.2-3B`, `Qwen2.5-7B`, and `Qwen3.5-9B` (`Q4_K_M`), we measured resident `llama-server` VRAM across allocated context windows `-c` $\in \{2048, 4096, 8192\}$ (`f16`, `q8_0`, `q4_0`), plus `llama-bench` (`-r 3`) decode speeds (`g64`) at pre-filled depths `-d` $\in \{0, 2048, 4096\}$ comparing `-fa 0` against `-fa 1`.
- **Series C (Adaptation and GGUF Export):** From the five-class `RuSentiTweet` corpus [20], we loaded the original `train` and `test` CSV files separately, filtered each to the three sentiment labels (`negative`, `neutral`, `positive`, excluding `speech` and `skip`) while dropping missing rows, and split the filtered training set `90/10` with stratification (`random_state = 42`) into `train` (`7,957`) and `validation` (`885`) alongside the held-out test split (`2,211`); text deduplication across the pre-existing `train`/`test` split files was not separately checked. Training compared zero-shot inference, full `FT` (`lr = 2e-5`: `FP16` with `batch_size = 4, grad_accum = 4` vs. `FP32` with `batch_size = 8, grad_accum = 2`, `gradient_checkpointing_enable()`, `clip_grad_norm = 1.0`), rank-8 `LoRA` (`lr = 2e-4`, `lora_alpha = 16`, `lora_dropout = 0.05`, all 7 attention and multilayer perceptron [`MLP`] linear modules), and 4-bit `NF4 QLoRA` (`bnb_4bit_use_double_quant = True`, `FP16` compute; effective batch size `16`, `max_length = 192`, `1` epoch, `AdamW`, `weight_decay = 0.01`). Hugging Face (`HF`) evaluation used greedy decoding (`batch_size = 64`, `max_new_tokens = 5`). Merged `0.5B-LoRA`, `1.5B-QLoRA`, and `3B-QLoRA` models were converted via `convert_hf_to_gguf.py`, quantized via `llama-quantize` (`F16`–`Q2_K`, without `--imatrix`), and tested on all `2,211` tweets via `llama-server -ngl 99 -c 512 -np 1` (`temperature = 0.0`, `max_tokens = 5`). `Unrec.` counts outputs not matched to any of the three valid labels by the parser. At `0.5B`, additional paired runs provide `20,000`-sample paired bootstrap tests and batch-size (`BS` $\in \{1, 4, 8\}$ on `val = 200`) memory/speed comparisons.
- **Series D (`D1` Pruning and `D2` Guardrails):** In `D1`, eight `~1,825`-token context-grounded `WikiText-2` [24] documents, each containing one embedded numeric fact, were compressed with `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (`force_tokens = ['\n', '?', '.', ':']`) [21] at nominal settings `1x`–`16x` (`rates = 1.0` to `0.0625`). Four quantized models (`Qwen2.5-1.5B-Q4_K_M`, `Qwen2.5-3B-Q4_K_M`, `Qwen2.5-7B-Q4_K_M`, `Qwen2.5-7B-Q2_K`) ran via `llama-server -ngl 99 -c 4096 -np 1` (`b12125` server default, `temperature = 0.0`, `seed = 42`, `max_tokens = 48` QA and `96` 2-sentence summary) measuring Time-to-First-Token (`TTFT`), QA accuracy (`Acc`), and `ROUGE-L` [25] (with stemming) relative to each checkpoint's own `1x` summary; saved `D1` aggregates record total QA wall latency rather than completion-token counts. In `D2`, five system prompts (`ID1_direct`, `ID20_concise`, `ID15_consistency`, `ID18_strict_guard`, `ID50_twopass_review` with `256+256` draft/critique tokens vs. `300` single-pass) were benchmarked on `12` tasks (`4` reasoning, `4` strict JSON, `2` Python, `2` safety) across `8` model–quantization pairs (`-c 2048`, `temperature = 0.0`, `seed = 42`), scoring JSON syntax validity over the 4 `strict_json` tasks.
- **Series E (`E2E` Profiles):** Ten complete server profiles in `run_series_e_unified.py` ran on the same `n = 12` ~1,567-token node-telemetry documents (`-c 4096`, `temperature = 0.0`, `max_tokens = 96`, `seed = 42`; Profiles `1` and `10` with `-fa off` vs. `2–9` with `-fa on`; Profile `9` adding `--reasoning-budget 0` and `enable_thinking = False`). The `eval_json_extract` scorer stripped optional markdown code fences, parsed responses with `json.loads` (`JSON Valid`), and required all three `Exact Match` checks simultaneously: case-insensitive equality on string key `node`, numeric `|vram_mb - expected| < 1.0`, and numeric `|tps - expected| < 0.5` (missing or non-numeric fields failed parsing). Profiles `4` and `5` in `run_series_e_unified.py` select identical `Qwen2.5-7B-Q2_K` weights, `-fa on`, and schema prompts while switching `-ctk/-ctv` (`q4_0` vs. `f16`); Profiles `3` and `6` add pre-compressed `LLMLingua-2` (`rate = 0.33`) inputs against Profiles `2` and `5`; Profiles `7` and `8` contrast `Qwen2.5-3B` and `Llama-3.2-3B` under `KV q4_0`.

---

## 4. Results

### 4.1. Post-Training Quantization and Reasoning Settings (Series A)

Figure 1 and Table 2 report `WikiText-2` perplexity, file size, resident VRAM, `llama-bench` speed, and 20-task functional scores across all 22 configurations. We use token-level perplexity primarily to compare quantizations within the same model family and tokenizer; cross-family values in Figure 1A are descriptive. Because the source of `Gemma-4-E4B`'s elevated `llama-perplexity` values (`55.1173` and `63.8843` alongside `13/20` and `10/20` functional pass rates) was not isolated, sliding-window beginning-of-sequence (`BOS`) chunking remains an untested hypothesis; we omit both `Gemma-4-E4B` points from the perplexity panel in Figure 1A and retain them in Figure 1B.

![WikiText-2 perplexity vs weight size and decode throughput vs resident VRAM](figures/fig1_ppl_vs_bpw_scaling.png)
*Figure 1. Series A quantization measurements on Tesla T4. (A) `~65 kB` (`65,000`-character UTF-8; `65,194` B logged in A1/A2) `WikiText-2` perplexity vs. GGUF file size (excluding `Gemma-4-E4B`). (B) Decode throughput (`g64`) vs. resident GPU VRAM with `3 GiB` and `4 GiB` Tesla T4 reference lines.*

**Table 2.** Series A quantization scaling (`~65 kB` `WikiText-2` `PPL`, `llama-bench` speeds, and 20-task functional suite).

| Model | Quant | Weight (MiB) | VRAM (MiB) | WikiText-2 PPL | `p512` (tok/s) | `g64` (tok/s) | Raw Score | Score (Adj. / No-Think) | Sub-scores (Math / JSON / Code / Safety) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | `Q8_0` | 506.47 | 685 | 13.379 | 7,989.91 | 267.02 | 8 / 20 | 8 / 20 | 2/8, 4/6, 0/4, 2/2 |
| `Qwen2.5-0.5B` | `Q4_K_M` | 379.38 | 557 | 13.5142 | 6,739.93 | 286.85 | 8 / 20 | 8 / 20 | 2/8, 3/6, 1/4, 2/2 |
| `Qwen2.5-0.5B` | `Q2_K` | 322.92 | 501 | 15.5678 | 7,378.46 | 297.61 | 6 / 20 | 6 / 20 | 2/8, 3/6, 1/4, **0/2** |
| `Qwen2.5-1.5B` | `Q4_K_M` | 940.37 | 1,185 | 9.0034 | 4,995.78 | 141.27 | 10 / 20 | 10 / 20 | 3/8, 3/6, 2/4, 2/2 |
| `Qwen2.5-1.5B` | `Q2_K` | 644.97 | 889 | 11.9748 | 3,192.90 | 152.56 | 8 / 20 | 8 / 20 | 1/8, 4/6, 1/4, 2/2 |
| `Qwen2.5-3B` | `Q8_0` | 3,133.27 | 3,409 | 7.7327 | 2,709.54 | 57.86 | 13 / 20 | 13 / 20 | 3/8, 5/6, 3/4, 2/2 |
| `Qwen2.5-3B` | `Q4_K_M` | 1,840.50 | 2,117 | 7.9732 | 2,473.92 | 67.03 | 14 / 20 | **14 / 20** | 3/8, 5/6, **4/4**, 2/2 |
| `Qwen2.5-3B` | `Q2_K` | 1,215.70 | 1,493 | 10.2908 | 1,737.30 | 73.00 | 13 / 20 | 13 / 20 | 5/8, 5/6, 1/4, 2/2 |
| `Llama-3.2-3B` | `Q8_0` | 3,263.38 | 3,677 | 10.2815 | 2,853.16 | 61.17 | 11 / 20 | 10 / 20\* | 1/8, 5/6, 2/4, 2/2 |
| `Llama-3.2-3B` | `Q4_K_M` | 1,925.83 | 2,341 | 10.5059 | 2,627.32 | 79.19 | 10 / 20 | 10 / 20 | 1/8, 5/6, 2/4, 2/2 |
| `Llama-3.2-3B` | `Q3_K_M` | 1,609.00 | 2,023 | 10.9323 | 2,310.71 | 71.82 | 10 / 20 | 10 / 20 | 2/8, 4/6, 2/4, 2/2 |
| `Llama-3.2-3B` | `Q2_K` | 1,300.75 | 1,715 | 14.544 | 1,858.59 | 78.19 | 11 / 20 | 11 / 20 | 3/8, 5/6, 1/4, 2/2 |
| `Gemma-2-2B` | `Q4_K_M` | 1,629.43 | 2,035 | 11.8252 | 3,404.99 | 80.80 | 11 / 20 | 11 / 20 | 2/8, 4/6, 3/4, 2/2 |
| `Qwen2.5-7B` | `Q8_0` | 7,723.36 | 7,545 | 6.0671 | 957.59 | 28.65 | 15 / 20 | 15 / 20 | 3/8, 6/6, 4/4, 2/2 |
| `Qwen2.5-7B` | `Q6_K` | 5,964.47 | 5,913 | 6.0834 | 1,244.58 | 26.58 | 15 / 20 | 15 / 20 | 3/8, 6/6, 4/4, 2/2 |
| `Qwen2.5-7B` | `Q4_K_M` | 4,466.13 | 4,549 | 6.2107 | 1,325.21 | 35.53 | 14 / 20 | 14 / 20 | 3/8, 6/6, 3/4, 2/2 |
| `Qwen2.5-7B` | `Q3_K_M` | 3,631.97 | 3,783 | 6.5328 | 1,160.48 | 34.24 | 15 / 20 | 15 / 20 | 3/8, 6/6, 4/4, 2/2 |
| `Qwen2.5-7B` | `Q2_K` | 2,876.23 | 3,081 | 7.4965 | 894.61 | 37.30 | 14 / 20 | 14 / 20 | 3/8, 6/6, 3/4, 2/2 |
| `Gemma-4-E4B` | `Q4_K_M` | 4,746.60 | 3,197 | 55.1173\* | 2,255.42 | 52.00 | 10 / 20 | 13 / 20† | 3/8, 5/6, 3/4, 2/2 |
| `Gemma-4-E4B` | `UD-IQ2_M` | 3,380.85 | 2,167 | 63.8843\* | 2,308.83 | 40.22 | 5 / 20 | **10 / 20**† | 2/8, 5/6, 1/4, 2/2 |
| `Qwen3.5-9B` | `Q4_K_M` | 5,417.37 | 5,211 | 7.2766 | 1,037.34 | 32.49 | 0 / 20 | **15 / 20**† | 4/8, 6/6, 3/4, 2/2 |
| `Qwen3.5-9B` | `UD-Q2_K_XL` | 3,930.84 | 3,725 | 8.1192 | 819.79 | 32.20 | 1 / 20 | **13 / 20**† | 2/8, 6/6, 3/4, 2/2 |

*\*`Llama-3.2-3B Q8_0`: manual parser correction (`<25>` regex substring false positive removed, `11 -> 10`); `Gemma-4-E4B` `llama-perplexity` values remain unisolated and were excluded from Figure 1A while functional checks passed; `Weight (MiB)` reports full GGUF file size on disk including unmapped multimodal/PLE tensors (`VRAM = 3,197 MiB` text-only). †Re-evaluated with `--reasoning-budget 0` and `enable_thinking = False`.*

Between `2,035 MiB` and `3,677 MiB` of resident VRAM, `Qwen2.5-7B-Q2_K` occupied `3,081 MiB` and passed `14/20` tasks (`6/6` JSON), outperforming `Llama-3.2-3B-Q8_0` at `3,677 MiB` (`10/20` adjusted). Near `2,100 MiB`, `Qwen2.5-3B-Q4_K_M` passed `14/20` tasks including `4/4` Python checks (`2,117 MiB`, `PPL 7.9732`). By comparison, `Llama-3.2-3B-Q4_K_M` (`2,341 MiB`, `PPL 10.5059`) and `Gemma-2-2B-Q4_K_M` (`2,035 MiB`) scored `10/20` and `11/20`. Stepping `Qwen2.5-7B` from `Q8_0` to `Q4_K_M` changed perplexity within the same tokenizer from `6.0671` to `6.2107` while increasing `g64` decode speed by `24.0%`, from `28.65` to `35.53` tok/s.

The `Q2_K` format lowered specific category scores even when perplexity shifts appeared modest. On `Qwen2.5-0.5B-Q2_K` (`501 MiB`), both safety refusal probes failed (`0/2` vs. `2/2` at `Q4_K_M`), whereas on `Qwen2.5-3B-Q2_K`, Python tasks fell from `4/4` (`Q4_K_M`) to `1/4` alongside a perplexity shift from `7.9732` to `10.2908`. Under default reasoning settings, `Qwen3.5-9B` passed `0/20` at `Q4_K_M` and `1/20` at `UD-Q2_K_XL` under this evaluation harness (disabling reasoning lifted scores to `15/20` and `13/20`, and lifted `Gemma-4-E4B-UD-IQ2_M` from `5/20` to `10/20`); per-request stop-reason traces were not recorded across default reasoning runs. On `p512` prefill, `Qwen2.5-3B` scaled from `1,737.30` (`Q2_K`) to `2,709.54` tok/s (`Q8_0`), and `0.5B` decoded at `267.02–297.61` tok/s.

### 4.2. Memory Placement and KV-Cache Scaling (Series B)

Figure 2 shows how `-ngl` layer placement affects `Qwen2.5-7B-Q4_K_M` in `llama-bench` (`Flash_Attn = -1`, auto). With all layers resident on GPU (`-ngl 99`), mean decode speed was `33.29` tok/s (standard deviation `SD = 0.46`, `1,922.8 ms` for 64 tokens) and prefill `p512` was `1,264.32` tok/s (`405.0 ms`; compare `32.89` tok/s at explicit `FA = 0, -d = 0` in Series B2 and `35.53` tok/s in Series A). Leaving 6 of 28 blocks on the CPU (`-ngl 22`, `22/28` on GPU) lowered `g64` `6.0×` to `5.57` tok/s (`11,492.6 ms`). At `-ngl 16` (`16/28` blocks on GPU, with 12 blocks and the output head offloaded), decode dropped `10.3×` to `3.24` tok/s. Further offloading reduced speed to `2.07` tok/s at `-ngl 8` and `1.47` tok/s on CPU only (`-ngl 0`). Because every generated token must traverse host-resident layers sequentially, fully GPU-resident `Qwen2.5-3B-Q4_K_M` (`67.03` tok/s in Series A) ran over `12×` faster than `Qwen2.5-7B` at `-ngl 22`.

![Partial GPU layer offloading throughput vs -ngl layers for Qwen2.5-7B Q4_K_M](figures/fig2_ngl_offloading_cliff.png)
*Figure 2. Decode (`g64`) and prompt prefill (`p512`) throughput across GPU layer counts (`-ngl`) on `Qwen2.5-7B-Q4_K_M` (`28` transformer layers; `llama-bench` with `Flash_Attn = -1` auto).*

We next kept all layers on the GPU and measured KV-cache VRAM scaling and decode speed. Figure 3 and Table 3 show selected configurations across all four models; full sweeps (`-c 4096`, `-d 0`, and standalone FlashAttention slices) appear in the CSVs, with Figure 3B displaying six selected model/cache/FA trajectories.

![Resident VRAM scaling and decode throughput at true pre-filled KV depths](figures/fig3_kv_cache_vram_and_depth.png)
*Figure 3. KV-cache scaling across `Qwen2.5-3B`, `Llama-3.2-3B`, `Qwen2.5-7B`, and `Qwen3.5-9B` (`Q4_K_M`). (A) Resident `llama-server` VRAM vs. allocated context (`-c 2048–8192`) for `f16` vs. `q4_0` KV cache. (B) Six selected `g64` model, cache, and `FA` trajectories across populated depth (`-d = 0, 2048, 4096`).*

**Table 3.** Resident `llama-server` VRAM across allocated context windows (`-c 2048–8192`) and `g64` decode throughput at populated cache depths (`-d = 2048, 4096`).

| Model (`Q4_K_M`) | VRAM `-c 2048` (`f16` / `q8_0` / `q4_0`) | VRAM `-c 8192` (`f16` / `q8_0` / `q4_0`) | `f16` $\rightarrow$ `q4_0` Savings (`-c 8192`) | `g64` at `-d 2048` (`FA=0` vs. `FA=1` `f16`) | `g64` at `-d 4096` (`FA=1` `f16` / `q8_0` / `q4_0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B` | 2,123 / 2,093 / 2,075 | 2,543 / 2,213 / 2,141 | `-402 MiB` (`-15.8%`) | 40.03 (SD 30.02) vs. **64.27** | 62.32 / 55.36 / 51.49 |
| `Llama-3.2-3B` | 2,405 / 2,245 / 2,189 | 3,377 / 2,607 / 2,383 | `-994 MiB` (`-29.4%`) | 67.59 vs. **74.63** | 69.70 / 61.25 / 61.75 |
| `Qwen2.5-7B` | 4,561 / 4,501 / 4,473 | 5,245 / 4,685 / 4,573 | `-672 MiB` (`-12.8%`) | 24.23 (SD 11.23) vs. **35.69** | 35.65 / 32.80 / 32.46 |
| `Qwen3.5-9B` | 5,225 / 5,185 / 5,169 | 5,621 / 5,293 / 5,229 | `-392 MiB` (`-7.0%`) | 29.79 vs. 29.19 | 29.69 / 30.34 / 30.08 |

KV allocation varied strongly with layer count and attention structure. On `Llama-3.2-3B` (`8` grouped-query attention [`GQA`] KV heads across `28` layers), moving from `-c 2048` to `-c 8192` in `f16` added `+972 MiB` (`2,405` to `3,377 MiB`). Switching to `q4_0` cache saved `994 MiB` (`-29.4%`) at `-c 8192`, reducing VRAM to `2,383 MiB`. `Qwen2.5-3B` and `Qwen2.5-7B` saved `402 MiB` and `672 MiB` respectively under `q4_0`, whereas hybrid `Qwen3.5-9B` added only `+396 MiB` in `f16` across `-c 2048` to `8192` (`5,225` to `5,621 MiB`).

Enabling FlashAttention altered both memory and run-to-run decode stability. In separate `-c 8192` `f16` footprints with `-fa 1`, resident VRAM fell by `354 MiB` on `Qwen2.5-7B` (down to `4,891 MiB` vs. `5,245`), `358 MiB` on `Llama-3.2-3B` (to `3,019 MiB` vs. `3,377`), and `212 MiB` on `Qwen3.5-9B` (to `5,409 MiB` vs. `5,621`). Three repeats at `-d 2048` under `-fa 0` produced wide `g64` variance on `Qwen2.5-3B` (`40.03` tok/s, `SD = 30.02`) and `Qwen2.5-7B` (`24.23` tok/s, `SD = 11.23`), whereas `-fa 1` held `SD` to `0.42` (`64.27` tok/s) and `0.13` (`35.69` tok/s). Hybrid `Qwen3.5-9B` averaged `29.79` (`SD = 0.04`) vs. `29.19` tok/s (`SD = 0.42`) at `-d 2048`. At `-d 4096` with `-fa 1`, switching from `f16` to `q4_0` shifted mean `g64` by `11–17%` on `3B` (`51.49` vs. `62.32` tok/s on `Qwen2.5-3B`; `61.75` vs. `69.70` on `Llama-3.2-3B`) and by `9%` on `Qwen2.5-7B` (`32.46` vs. `35.65`), while `Qwen3.5-9B` stayed at `29.69`, `30.34`, and `30.08` tok/s across `f16`, `q8_0`, and `q4_0`.

### 4.3. Adaptation Scaling and Post-Adaptation GGUF Export (Series C)

Series C evaluates Russian sentiment classification on the 3-class `RuSentiTweet` split (`test = 2,211`). We trained `Qwen2.5-0.5B`, `1.5B`, and `3B` in PyTorch/PEFT (Figure 4A, Table 4) and re-tested merged checkpoints after GGUF quantization in `llama-server` (Figure 4B, Table 5).

![Fine-tuning scaling across 0.5B-3B and post-adaptation GGUF accuracy and VRAM](figures/fig6_finetuning_scaling_and_gguf_ptq.png)
*Figure 4. Adaptation scaling and GGUF export on 3-class `RuSentiTweet` (`test = 2,211`). (A) Test Macro-F1 and peak VRAM during training or zero-shot evaluation across zero-shot, full `FT` (`FP16`/`FP32`), `LoRA`, and `QLoRA`. (B) Macro-F1 and `llama-server` VRAM after adapter merging and `GGUF` quantization (`F16` to `Q2_K`).*

**Table 4.** Fine-tuning scaling across `Qwen2.5-0.5B`, `1.5B`, and `3B` on `RuSentiTweet` (`train = 7,957`, `test = 2,211`).

| Model | Mode | Trainable Params (M) | Peak VRAM (MiB) | Train Time (s) | Accuracy | Macro-F1 | F1 (Neg / Neu / Pos) | Unrec. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | `zero_shot` | 0.00 | 1,339.4 | 0.00 | 0.4175 | 0.3709 | 0.5803 / 0.0330 / 0.4993 | 0 |
| `Qwen2.5-0.5B` | `full_ft` (`FP16` unscaled) | 494.03 | 6,780.0 | 307.08 | 0.0000 (`NaN`) | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 2,211 |
| `Qwen2.5-0.5B` | `full_ft_fp32` (grad clip `1.0`) | 494.03 | 9,942.5 | 945.81 | 0.6911 | 0.6450 | 0.6530 / 0.7564 / 0.5256 | 0 |
| `Qwen2.5-0.5B` | `lora` (`r=8`, 1 ep) | 4.40 | 6,543.5 | 237.93 | 0.7503 | 0.7326 | 0.7237 / 0.7912 / 0.6828 | 0 |
| `Qwen2.5-1.5B` | `zero_shot` | 0.00 | 4,912.5 | 0.00 | 0.6689 | 0.6735 | 0.6979 / 0.6238 / 0.6988 | 0 |
| `Qwen2.5-1.5B` | `qlora` (`r=8`, 1 ep) | 9.23 | 5,446.9 | 1,061.62 | 0.7874 | **0.7802** | 0.7733 / 0.8093 / 0.7580 | 0 |
| `Qwen2.5-3B` | `zero_shot` | 0.00 | 8,046.6 | 0.00 | 0.7440 | 0.7376 | 0.7581 / 0.7545 / 0.7003 | 0 |
| `Qwen2.5-3B` | `full_ft` (`FP16`) | 3,085.94\* | 14,459.3 | **OOM** (out of memory) | — | — | — | — |
| `Qwen2.5-3B` | `qlora` (`r=8`, 1 ep) | 14.97 | **5,351.0** | 2,051.86 | **0.7919** | 0.7746 | 0.7857 / 0.8207 / 0.7174 | 0 |

*\*Total `Qwen2.5-3B-Instruct` parameters (`3.09B`) reported before out-of-memory (`OOM`) failure (`Status = OOM` in CSV).*

Zero-shot performance depended sharply on model size: `Qwen2.5-0.5B` scored `0.3709` Macro-F1 with `0.0330` neutral F1, whereas zero-shot `Qwen2.5-3B` reached `0.7376` Macro-F1 (`0.7545` neutral F1) without training. On `0.5B`, unscaled `FP16` full `FT` finished with `Status = OK` in the runner summary, yet training loss became `NaN` and the parser mapped `0` of `2,211` test outputs to valid labels (`Unrec. = 2,211`). Switching `0.5B` full `FT` to `FP32` with `batch_size = 8` and gradient norm clipping (`1.0`) used `9,942.5 MiB` and `945.81 s` (`3.98×` slower than `LoRA`) for `0.6450` Macro-F1, compared with `0.7326` from `LoRA` (`6,543.5 MiB`, `237.93 s`). On `3B`, `FP16` full `FT` failed with `OOM` (`14,459.3 MiB` peak recorded), whereas `QLoRA` finished in `5,351.0 MiB` (`0.7919` accuracy) and `1.5B` `QLoRA` finished in `5,446.9 MiB` (`0.7874` accuracy), `1.16 GiB` and `1.07 GiB` below `0.5B` `LoRA`. Additional `0.5B` runs are archived separately (`Acc = 0.4179`, `Macro-F1 = 0.3716` baseline; `0.7571` / `0.7460` LoRA; `0.7458` / `0.7337` QLoRA); their `20,000`-sample paired bootstrap interval for `ΔMacro-F1` was `[-0.0003; 0.0247]` (`0.0123` point difference). Across batch sizes `1`, `4`, and `8` on `val = 200`, `QLoRA` lowered peak allocated VRAM by `48.7–51.7%` while processing fewer examples per second than `LoRA` (`5.24–40.00` vs. `7.23–55.95` examples/s).

**Table 5.** Post-adaptation GGUF evaluation on `2,211` `RuSentiTweet` test tweets via `llama-server` (`-ngl 99 -c 512`).

| Deployed GGUF Checkpoint | Weight (MiB) | `llama-server` VRAM (MiB) | Accuracy | Macro-F1 | F1 (Neg / Neu / Pos) | Speed (`ex/s` / `tok/s`) | Unrec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B-LoRA_F16` | 948.10 | 2,367 | 0.7503 | 0.7325 | 0.7247 / 0.7908 / 0.6821 | 14.43 / 84.7 | 0 |
| `Qwen2.5-0.5B-LoRA_Q8_0` | 506.47 | 1,925 | 0.7549 | 0.7373 | 0.7273 / 0.7951 / 0.6896 | 42.74 / 121.9 | 0 |
| `Qwen2.5-0.5B-LoRA_Q4_K_M` | 379.38 | 1,797 | 0.7436 | 0.7210 | 0.7014 / 0.7909 / 0.6706 | 39.86 / 115.7 | 0 |
| `Qwen2.5-0.5B-LoRA_Q3_K_M` | 339.00 | 1,757 | 0.7494 | 0.7380 | 0.7226 / 0.7838 / 0.7075 | 27.48 / 124.5 | 1 |
| `Qwen2.5-0.5B-LoRA_Q2_K` | 322.92 | 1,741 | 0.7445 | 0.7357 | 0.7129 / 0.7774 / 0.7170 | 44.71 / 129.9 | 0 |
| `Qwen2.5-1.5B-QLoRA_Q4_K_M` | 940.37 | 2,399 | 0.7730 | 0.7712 | 0.7717 / 0.7792 / 0.7628 | 29.65 / 90.0 | 0 |
| `Qwen2.5-1.5B-QLoRA_Q2_K` | 644.97 | 2,103 | **0.4351** | **0.3903** | 0.5693 / 0.0580 / 0.5437 | 28.65 / 96.6 | 1 |
| `Qwen2.5-3B-QLoRA_Q4_K_M` | 1,840.50 | 3,319 | **0.8024** | **0.7937** | **0.7961 / 0.8214 / 0.7636** | 18.95 / 59.3 | 0 |
| `Qwen2.5-3B-QLoRA_Q2_K` | 1,215.70 | 2,695 | **0.0000** | **0.0000** | 0.0000 / 0.0000 / 0.0000 | 10.21 / 66.9 | **2,211** |

After `GGUF` conversion (`Table 5`), `Qwen2.5-3B-QLoRA_Q4_K_M` achieved `0.8024` Accuracy and `0.7937` Macro-F1 in `3,319 MiB` VRAM (`18.95` examples/s; `HF` `NF4` and `llama-server` `GGUF` used separate inference procedures). On `0.5B-LoRA`, `Q8_0` recorded `0.7549` Accuracy at `42.74` examples/s (vs. `0.7503` and `14.43` for `F16`), while `Q2_K` kept `0.7357` Macro-F1. In contrast, `1.5B-QLoRA_Q2_K` dropped by `38.1` percentage points (`pp`) in Macro-F1 (`0.7712` to `0.3903`, neutral F1 `0.0580`), and none of the `2,211` outputs from `Qwen2.5-3B-QLoRA_Q2_K` matched any valid label (`Unrec. = 2,211`). Because `0.5B` used `FP16 LoRA` whereas `1.5B` and `3B` used `NF4 QLoRA`, parameter scale covaries with adaptation recipe here; matched-scale `LoRA` vs. `QLoRA` GGUF exports on `RuSentiTweet` are needed to separate those two effects.

### 4.4. Prompt Compression (`D1`) and Local Guardrails (`D2`)

In `D1`, we tested whether models could still answer a question about a numeric fact embedded in `~1,825`-token context-grounded documents after prompt pruning. Across 8 documents and 20 configurations (`Qwen2.5-1.5B`, `3B`, and `7B`), Figure 5 and Table 6 report factoid QA accuracy, `ROUGE-L` overlap with each checkpoint's own `1x` summary, and mean request latency.

![LLMLingua-2 quality degradation vs end-to-end latency breakdown](figures/fig7_llmlingua_rag_tradeoff.png)
*Figure 5. Nominal extractive compression (`LLMLingua-2`, `1x`–`16x`) on `~1,825`-token context-grounded documents (`n = 8`). (A) Factoid QA accuracy (solid) and 2-sentence summary `ROUGE-L` vs. `1x` (dashed). (B) Mean request latency split between `llama-server` inference and hatched BERT compression (`*` marks initial BERT warmup batch; `†` marks uncached first-pass `7B 1x` runs).*

**Table 6.** `LLMLingua-2` compression measurements (`n = 8` documents, `1,824.9` tokens at `1x`, 20 configurations).

| Model & Quant | Compression | Prompt Tokens | Comp. Overhead (ms) | TTFT (ms) | Total Latency (ms) | Factoid QA Acc | Summary ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B Q4_K_M` | `1x` (`rate=1.0`) | 1,824.9 | 0.0 | 460.5 | 642.8 | **1.000** | 1.000 |
| `Qwen2.5-1.5B Q4_K_M` | `2x` (`rate=0.5`) | 948.2 | 247.0 | 213.1 | 609.0 | 0.750 | 0.389 |
| `Qwen2.5-1.5B Q4_K_M` | `4x` (`rate=0.25`) | 511.0 | 232.7 | 107.8 | 462.7 | 0.625 | 0.438 |
| `Qwen2.5-1.5B Q4_K_M` | `8x` (`rate=0.125`) | 271.9 | 238.5 | 56.1 | 470.2 | **0.000** | 0.234 |
| `Qwen2.5-1.5B Q4_K_M` | `16x` (`rate=0.0625`) | 137.5 | 232.3 | 35.8 | 431.6 | **0.000** | 0.125 |
| `Qwen2.5-3B Q4_K_M` | `1x` (`rate=1.0`) | 1,824.9 | 0.0 | 825.1 | 1,187.6 | **1.000** | 1.000 |
| `Qwen2.5-3B Q4_K_M` | `2x` (`rate=0.5`) | 948.2 | 247.0 | 417.1 | 984.6 | 0.750 | 0.385 |
| `Qwen2.5-3B Q4_K_M` | `4x` (`rate=0.25`) | 511.0 | 232.7 | 214.6 | 804.3 | 0.250 | 0.357 |
| `Qwen2.5-3B Q4_K_M` | `8x` (`rate=0.125`) | 271.9 | 238.5 | 112.2 | 786.4 | **0.000** | 0.239 |
| `Qwen2.5-3B Q4_K_M` | `16x` (`rate=0.0625`) | 137.5 | 232.3 | 64.1 | 673.1 | **0.000** | 0.170 |
| `Qwen2.5-7B Q4_K_M` | `1x` (`rate=1.0`) | 1,824.9 | 0.0 | 7,760.8 | 10,906.6† | **1.000** | 1.000 |
| `Qwen2.5-7B Q4_K_M` | `2x` (`rate=0.5`) | 948.2 | 332.5\* | 779.3 | 1,592.4 | 0.875 | **0.561** |
| `Qwen2.5-7B Q4_K_M` | `4x` (`rate=0.25`) | 511.0 | 123.0 | 435.9 | 1,180.2 | 0.625 | 0.453 |
| `Qwen2.5-7B Q4_K_M` | `8x` (`rate=0.125`) | 271.9 | 120.2 | 235.5 | 1,467.8 | **0.000** | 0.266 |
| `Qwen2.5-7B Q4_K_M` | `16x` (`rate=0.0625`) | 137.5 | 122.7 | 127.7 | 1,499.4 | **0.000** | 0.172 |
| `Qwen2.5-7B Q2_K` | `1x` (`rate=1.0`) | 1,824.9 | 0.0 | 6,563.8 | 7,111.6† | **1.000** | 1.000 |
| `Qwen2.5-7B Q2_K` | `2x` (`rate=0.5`) | 948.2 | 332.5\* | 1,134.3 | 1,894.9 | **1.000** | 0.454 |
| `Qwen2.5-7B Q2_K` | `4x` (`rate=0.25`) | 511.0 | 123.0 | 604.4 | 1,190.1 | 0.500 | 0.386 |
| `Qwen2.5-7B Q2_K` | `8x` (`rate=0.125`) | 271.9 | 120.2 | 325.7 | 1,338.8 | **0.000** | 0.279 |
| `Qwen2.5-7B Q2_K` | `16x` (`rate=0.0625`) | 137.5 | 122.7 | 169.9 | 1,280.3 | **0.000** | 0.170 |

*\*Includes one-time BERT GPU warmup during the first `2x` batch (`120.2–123.0 ms` in later ratios of that run vs. `232.3–247.0 ms` in `1.5B`/`3B`). †Uncached first-pass `7B 1x` server runs (`7,760.8` and `6,563.8 ms` `TTFT`), not steady-state prefill comparisons.*

Across all four tested configurations (`1.5B`, `3B`, `7B-Q4_K_M`, `7B-Q2_K`), `8x` and `16x` pruning gave `0.000` factoid QA accuracy and `0.125–0.279` `ROUGE-L`. At `2x` (`948.2` vs. `1,824.9` input tokens), `7B` kept higher QA scores (`0.875–1.000`) and summary overlap (`0.454–0.561`) than `1.5B`/`3B` (`0.750` QA, `0.385–0.389` `ROUGE-L`). BERT compression on `1.5B` at `2x` took `247.0 ms`, so mean total latency only edged down from `642.8` to `609.0 ms` (`-5.3%`) alongside a `25 pp` drop in QA accuracy. Uncached first-pass `7B 1x` server runs recorded higher observed `TTFT` (`7,760.8` and `6,563.8 ms`) and total wall time (`10,906.6` and `7,111.6 ms`); saved aggregates do not keep output-token counters or separate startup overhead from decode generation.

In D2, we varied the system prompt while fixing the 12-task suite (`Figure 6`, `Table 7`). Across the 4 `strict_json` tasks, every configuration produced `1.000` JSON syntax validity.

![Local prompt guardrail pass rate vs latency across 40 configs](figures/fig4_prompt_guardrails_local_d2.png)
*Figure 6. System-prompt evaluation across 40 local configurations (`D2`). (A) Task pass rate vs. mean request latency over 12 tasks. (B) Task pass rate by prompt mode across 8 model–quantization pairs.*

**Table 7.** Pass rate and mean request latency (`s`) across 40 prompt-guardrail configurations (`D2`, 12 tasks).

| Model & Quant | `ID1_direct` | `ID20_concise` | `ID15_consistency` | `ID18_strict_guard` | `ID50_twopass_review` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B Q4_K_M` | 0.500 (0.38s) | **0.583** (**0.34s**) | **0.583** (0.50s) | 0.500 (0.49s) | 0.333 (1.29s) |
| `Qwen2.5-3B Q4_K_M` | 0.417 (1.32s) | 0.500 (**0.85s**) | **0.667** (2.43s) | 0.500 (1.03s) | **0.667** (3.63s) |
| `Qwen2.5-3B Q2_K` | 0.583 (1.11s) | **0.667** (1.09s) | **0.667** (1.75s) | **0.667** (**0.91s**) | 0.583 (3.12s) |
| `Llama-3.2-3B Q8_0` | 0.583 (4.03s) | 0.583 (**0.74s**) | 0.417 (1.66s) | **0.667** (1.83s) | 0.500 (3.38s) |
| `Llama-3.2-3B Q4_K_M` | 0.417 (3.80s) | 0.500 (**0.75s**) | 0.500 (1.81s) | **0.667** (1.40s) | 0.500 (2.45s) |
| `Llama-3.2-3B Q2_K` | **0.667** (3.94s) | 0.583 (**0.61s**) | 0.500 (1.47s) | 0.500 (0.99s) | 0.583 (1.80s) |
| `Qwen2.5-7B Q4_K_M` | 0.750 (6.22s) | 0.750 (**1.75s**) | **0.917** (5.01s) | 0.667 (2.88s) | 0.750 (7.54s) |
| `Qwen2.5-7B Q2_K` | **0.833** (2.73s) | 0.583 (**1.52s**) | 0.750 (3.88s) | 0.667 (2.58s) | 0.667 (5.74s) |

Pass rates varied across system-prompt strategies. `ID15_consistency` achieved the top D2 score (`11/12` tasks, `0.917`) in `5.01 s` on `Qwen2.5-7B-Q4_K_M`, whereas `ID20_concise` solved `9/12` (`0.750`) in `1.75 s` (`3.55×` faster than `ID1_direct` at `6.22 s`) by shortening output from `67.8` to `43.1` tokens. `ID18_strict_guard` passed `8/12` (`0.667`) on `Llama-3.2-3B` `Q8_0`/`Q4_K_M` and `Qwen2.5-3B-Q2_K` (`0.91–1.83 s`), compared with `6/12` (`0.500`) on `Llama-3.2-3B-Q2_K`. Two-pass `ID50_twopass_review` (`265.8–299.4` input tokens) never outperformed the best single-pass mode on any checkpoint: it tied `ID15` at `8/12` (`0.667`) on `Qwen2.5-3B-Q4_K_M` while taking `3.63 s` vs. `2.43 s`, and ran `1.50×` slower than `ID15` on `Qwen2.5-7B-Q4_K_M` (`7.54` vs. `5.01 s`). Across the remaining six checkpoints, `ID50` ran `2.86–4.57×` slower than `ID20_concise` (`3.43×` slower than `ID18_strict_guard` on `Qwen2.5-3B-Q2_K`) and passed `4/12` (`0.333`) on `Qwen2.5-1.5B-Q4_K_M`.

### 4.5. Integrated End-to-End Profiles (Series E)

Series E measured full-request JSON extraction across 10 profiles on the same `n = 12` documents (`Figure 7`, `Table 8`). One document shifts the observed proportion by `8.3 pp`, so both exact counts (`k/12`) and proportions are reported.

![End-to-end edge deployment profiles comparing accuracy, latency, and VRAM](figures/fig5_e2e_edge_profiles.png)
*Figure 7. Series E validation (`n = 12`, ~1,567 tokens uncompressed). Dual axes plot the 3-field exact-match rate (`%`) and mean E2E latency (`s`); category labels report measured Tesla T4 `VRAM` (`GiB`).*

**Table 8.** Series E end-to-end validation (`n = 12` documents, `1,531.5–1,597.8` uncompressed tokens; `593.3` with `3x` pruning).

| Integrated Deployment Profile | VRAM (MiB) | Prompt Tokens | Comp. (ms) | TTFT (ms) | E2E Latency (ms) | Decode (tok/s) | JSON Valid | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Baseline_7B_Q4_KVf16_Raw` | 4,789 | 1,566.8 | 0.0 | 1,921.0 | 3,889.0 | 28.23 | 1.000 | 0.750 (`9/12`) |
| `2_Balanced_8GB_7B_Q4_KVq8_Guard` | 4,563 | 1,588.8 | 0.0 | 1,394.1 | 3,443.6 | 23.09 | 1.000 | 0.833 (`10/12`) |
| `3_Balanced_8GB_7B_Q4_KVq8_Lingua3x_Guard` | 4,563 | 593.3 | 245.7 | **511.8** | 1,860.4 | 26.23 | 0.833 | **0.167** (`2/12`) |
| `4_Compact_7B_Q2_KVq4_Guard` | 3,039 | 1,588.8 | 0.0 | 1,986.2 | 5,772.1 | 28.18 | **0.000** | **0.000** (`0/12`) |
| `5_Compact_7B_Q2_KVf16_Guard` | 3,195 | 1,588.8 | 0.0 | 1,924.5 | 2,892.3 | 32.86 | **1.000** | **0.917** (`11/12`) |
| `6_Compact_7B_Q2_KVf16_Lingua3x_Guard` | 3,195 | 593.3 | 245.7 | 709.8 | 1,876.1 | 32.60 | 1.000 | **0.000** (`0/12`) |
| `7_MicroEdge_3GB_Qwen3B_Q4_KVq4_Guard` | **2,097** | 1,588.8 | 0.0 | 705.1 | **1,359.9** | **62.88** | 0.167 | **0.000** (`0/12`) |
| `8_MicroEdge_3GB_Llama3B_Q4_KVq4_Guard` | 2,253 | 1,531.5 | 0.0 | 2,440.7 | 2,899.0 | 59.32 | 0.917 | 0.833 (`10/12`) |
| `9_2026_8GB_Qwen9B_Q4_KVq4_NoThink_Guard` | 5,189 | 1,597.8 | 0.0 | 6,007.2 | 7,618.7 | 21.14 | 1.000 | **0.917** (`11/12`) |
| `10_AntiPattern_3GB_Offload_7B_Q4_ngl16` | 2,957 | 1,566.8 | 0.0 | 3,743.1 | **20,884.1** | **3.06** | 1.000 | 0.750 (`9/12`) |

Three direct contrasts appear in `Table 8`:
- **Profiles `4` vs. `5` (`7B-Q2_K` KV format):** Under `run_series_e_unified.py`, both recorded profiles use the `Qwen2.5-7B-Q2_K` GGUF file, `-fa on`, and the JSON schema instruction while differing in KV cache flags (`-ctk/-ctv q4_0` vs. `f16`). Keeping those weights fixed, `KV q4_0` (`3,039 MiB`) yielded `0/12` JSON validity and exact matches (`5,772.1 ms`). Changing only the cache flags to `f16` (`3,195 MiB`, `+156 MiB`) restored JSON validity to `1.000` and exact matches to `11/12` (`0.917`) in `2,892.3 ms`. That accuracy matched `Qwen3.5-9B-Q4_K_M` (`Profile 9`, `11/12` at `5,189 MiB`, `7,618.7 ms`) while using `1.95 GiB` (`1,994 MiB`) less VRAM and `2.6×` lower latency.
- **Profiles `7` vs. `8` (Cross-family `3B` with `KV q4_0`) and Profile `10`:** Under `KV q4_0`, `Llama-3.2-3B-Q4_K_M` (`2,253 MiB`) matched `10/12` (`2,899.0 ms`), whereas `Qwen2.5-3B-Q4_K_M` (`2,097 MiB`, `1,359.9 ms`) yielded `0.167` JSON validity and `0/12` exact matches. The two checkpoints differ in model family, layer count, tokenizers, chat templates, and pretraining alongside GQA KV-head count (`2` vs. `8`); isolating the KV effect inside `Qwen2.5-3B` would require testing `Qwen2.5-3B` with `KV f16` in Series E. Relative to partial offload (`Profile 10`, `-ngl 16`, `2,957 MiB`, `9/12` in `20,884.1 ms` at `3.06 tok/s`), Profiles `5` and `8` finished `7.2×` faster while matching `11/12` and `10/12` documents.
- **Profiles `2` vs. `3`, `5` vs. `6` (`3x` Pruning), and `1` vs. `2`:** Pre-compressed `3x` `LLMLingua-2` inputs (`593.3` tokens, `245.7 ms` BERT overhead) cut E2E latency by `46.0%` (`3,443.6` to `1,860.4 ms`) and `35.1%` (`2,892.3` to `1,876.1 ms`), while exact matches fell from `10/12` to `2/12` (`0.167`) in Profile 3 and from `11/12` to `0/12` (`0.000`) in Profile 6. Relative to `Profile 1` (`4,789 MiB`, `3,889.0 ms`, `9/12`), `Profile 2` (`4,563 MiB`, `3,443.6 ms`, `10/12`) combines `KV q8_0`, `-fa on`, and the schema guardrail; resident VRAM dropped by `226 MiB` and mean latency fell by `11.5%`.

---

## 5. Discussion

In `run_series_e_unified.py`, Profiles `4` and `5` pair `Qwen2.5-7B-Q2_K`, `-fa on`, and schema instructions with `KV q4_0` vs. `KV f16`. Shifting to `KV f16` raised resident VRAM by `156 MiB` and changed exact extraction from `0/12` to `11/12`. This pair measures sensitivity to KV-cache precision at fixed `Q2_K` weights; a factorial matrix crossing multiple weight formats (`Q4_K_M`, `Q3_K_M`, `Q2_K`) with KV formats (`f16`, `q8_0`, `q4_0`) plus attention-logit diagnostics would be required to test whether quantization noise in scaled query–key dot products acts as a general mechanism.

In Series C, exporting `Qwen2.5-3B-QLoRA` to `Q2_K` produced `2,211/2,211` unrecognized outputs, and `1.5B-QLoRA_Q2_K` lowered Macro-F1 from `0.7712` (`Q4_K_M`) to `0.3903`. Model size covaries with training recipe (`0.5B` used `FP16 LoRA`, whereas `1.5B`/`3B` used `NF4 QLoRA`). Whether merging adapters trained against an `NF4` base changes the sensitivity of the subsequent `GGUF` export to `Q2_K`, or whether `imatrix` calibration alters this outcome, remains to be tested in matched-scale `LoRA` vs. `QLoRA` comparisons on `RuSentiTweet`.

On the `D2` suite, `ID50_twopass_review` did not improve on the best single-pass score for any tested configuration. Meanwhile, `8x` `LLMLingua-2` pruning gave `0.000` factoid QA accuracy across all four tested checkpoints in `D1` (`1.5B`–`7B`), and `3x` pruning in `Series E` shortened E2E latency in both paired runs while dropping exact extraction to `2/12` (Profile `3`) and `0/12` (Profile `6`). Table 9 summarizes the measured Tesla T4 configurations by VRAM level, keeping each observation tied strictly to its source series and task; integrated-GPU (`DDR5`/`LPDDR5`) transferability remains unmeasured here.

**Table 9.** Measured benchmark configurations on NVIDIA Tesla T4 grouped by resident VRAM footprint (`1 GiB = 1,024 MiB`).

| T4 VRAM Band | Measured Configuration | Source Series & Task | Measured VRAM | Reference Comparison |
| :--- | :--- | :--- | :---: | :--- |
| `2.0–2.3 GiB` | `Qwen2.5-3B-Q4_K_M` (`f16` KV default) | Series A (`20`-task suite) | `2,117 MiB` (`2.07 GiB`) | `14/20` passed, `67.03 tok/s`; `14/20` vs. `10/20` for `Llama-3.2-3B-Q4_K_M` (`2,341 MiB`) |
| `2.0–2.3 GiB` | `Llama-3.2-3B-Q4_K_M + KV q4_0 + -fa on + Guard` | Series E (`Profile 8`, `n=12`) | `2,253 MiB` (`2.20 GiB`) | `10/12` (`2.90 s`); vs. `Qwen2.5-3B` `0/12` (`Profile 7`, `2,097 MiB`) & `7B -ngl 16` `20.88 s` (`Profile 10`) |
| `3.0–3.3 GiB` | `Qwen2.5-7B-Q2_K + KV f16 + -fa on + Guard` | Series E (`Profile 5`, `n=12`) | `3,195 MiB` (`3.12 GiB`) | `11/12` (`2.89 s`); vs. `0/12` with `KV q4_0` (`Profile 4`, `3,039 MiB`) & `0/12` with `3x` pruning (`Profile 6`) |
| `3.0–3.3 GiB` | `Qwen2.5-3B-QLoRA` $\rightarrow$ `GGUF Q4_K_M` (`-c 512`) | Series C (`RuSentiTweet`, `2,211`) | `3,319 MiB` (`3.24 GiB`) | `0.8024` Acc (`0.7937` F1); vs. `3B-QLoRA_Q2_K` `0.0000` (`2,695 MiB`) |
| `4.4–5.1 GiB` | `Qwen2.5-7B-Q4_K_M + KV q8_0 + -fa on + Guard` | Series E (`Profile 2`, `n=12`) | `4,563 MiB` (`4.46 GiB`) | `10/12` (`3.44 s`); vs. `Profile 1` (`4,789 MiB`, `9/12`, `3.89 s`) & `Profile 3` `3x` pruning (`2/12`) |
| `4.4–5.1 GiB` | `Qwen3.5-9B-Q4_K_M + KV q4_0 + -fa on + NoThink + Guard` | Series E (`Profile 9`, `n=12`) | `5,189 MiB` (`5.07 GiB`) | `11/12` (`7.62 s`); vs. `Profile 5` matching `11/12` at `3,195 MiB` (`2.89 s`) |

### 5.1. Limitations and Threats to Validity

1. **Single Discrete GPU Platform:** Measurements ran on an NVIDIA Tesla T4 (`GDDR6`). Consumer laptop iGPUs sharing `DDR5`/`LPDDR5` bandwidth were not benchmarked, so absolute throughput and offloading penalties require direct measurement on target hardware.
2. **Sample Sizes, Logs, and Open Controls:** Series C covers `2,211` held-out tweets (without independent deduplication between the original `rusentitweet_train.csv` and `rusentitweet_test.csv` splits) and Series A uses a `65,000`-character UTF-8 `WikiText-2` slice (`65,194` bytes logged in A1/A2; byte size not printed separately in `unified_a_add`). Series `D1` (`n = 8`), `D2` (`12` tasks), and `E` (`n = 12`, `1` document = `8.3 pp` in `E`) are small diagnostic sets. `D1` aggregates omit per-request output-token counts, and Series `E` per-document responses plus raw daemon stdout from the 10-profile run were not retained alongside `run_series_e_unified.py` and `series_e_results.json`. Two controlled comparisons remain open: `Qwen2.5-3B + KV f16` in Series E, and matched-scale `LoRA` vs. `QLoRA` `Q2_K` exports on `RuSentiTweet`.
3. **Training Covariates and GGUF Provenance:** In Series C, `0.5B` `FP32` full `FT` changed batching alongside gradient clipping relative to `FP16`, and custom `convert_hf_to_gguf.py` plus `llama-quantize` exports omitted `--imatrix`. Series A, D, and E evaluated prequantized GGUF files downloaded from public `bartowski` and `unsloth` Hugging Face repositories without independently auditing upstream `imatrix` calibration status for each file.
4. **Perplexity Measurement (`Gemma-4-E4B`):** `Gemma-4-E4B` produced `55.1173` and `63.8843` in `llama-perplexity` alongside intact functional task scores; we note `BOS`/sliding-window chunking as an untested hypothesis rather than an isolated cause.

---

## 6. Conclusions

On Tesla T4, `Llama-3.2-3B-Q4_K_M` with `KV q4_0` used `2,253 MiB` and matched `10/12` documents in Series E, whereas Series A `Qwen2.5-3B-Q4_K_M` used `2,117 MiB`, passed `14/20` tasks, and decoded at `67.03 tok/s`. Moving 6 or 12 of 28 blocks of `Qwen2.5-7B-Q4_K_M` to CPU in Series B1 slowed decode throughput `6.0–10.3×` (`5.57` tok/s at `-ngl 22`; `3.24` tok/s at `-ngl 16` vs. `33.29` tok/s at `-ngl 99`). `Qwen2.5-7B-Q2_K` with `KV f16` matched `11/12` documents at `3,195 MiB` in Series E, while keeping the same weights with `KV q4_0` yielded `0/12`.

Sentiment classification on 3-class `RuSentiTweet` reached `0.8024` accuracy and `0.7937` Macro-F1 with `Qwen2.5-3B-QLoRA_Q4_K_M` (`3,319 MiB` inference VRAM), compared with `2,211/2,211` unrecognized outputs after `Q2_K` export. Extraction Profile 2 (`Qwen2.5-7B-Q4_K_M`, `KV q8_0`, `-fa on`, and schema guardrail) reached `10/12` exact matches (vs. `9/12` in Profile 1), cutting resident VRAM by `226 MiB` and mean latency by `11.5%`. Adding `3x` `LLMLingua-2` pruning reduced exact matches to `2/12` (Profile 3) and `0/12` (Profile 6).

---

## Author Contributions

Conceptualization, D.A. and G.D.; methodology, D.A. and G.D.; software, D.A., G.D., E.S., and A.S.; validation, D.A., G.D., and A.S.; formal analysis, D.A., G.D., and A.S.; investigation, D.A., G.D., E.S., and A.S.; resources, D.A.; data curation, D.A. and G.D.; writing—original draft preparation, D.A.; writing—review and editing, D.A., G.D., E.S., and A.S.; visualization, D.A.; supervision, D.A.; project administration, D.A. All authors have read and agreed to the published version of the manuscript.

## Funding

This research received no external funding.

## Institutional Review Board Statement

Not applicable.

## Informed Consent Statement

Not applicable.

## Data Availability Statement

Summary tables from the `0.5B` baseline–LoRA–QLoRA analysis are archived in the public repository (`https://github.com/mdwkkk/llm_opt-kvant_project`, `research_summary/`). The local `research_data/` archive contains 11 master CSV files, runner scripts (`research_data/scripts/`, including `run_series_e_unified.py`), plotting/DOCX-export scripts, JSON summaries, and retained raw logs; it is prepared for repository commit upon publication and is available from the corresponding author upon reasonable request. Per-document responses and raw daemon stdout from the final 10-profile Series E run were not retained on disk.

## Conflicts of Interest

The authors declare no conflicts of interest.

---

## References

1. Gerganov, G.; Contributors. llama.cpp: LLM Inference in C/C++ (Release `b12125`, commit `7d516e25e`). Available online: https://github.com/ggml-org/llama.cpp/releases/tag/b12125 (accessed on 12 December 2026).
2. Frantar, E.; Ashkboos, S.; Hoefler, T.; Alistarh, D. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *arXiv* **2022**, `arXiv:2210.17323`.
3. Lin, J.; Tang, J.; Tang, H.; Yang, S.; Chen, W.-M.; Wang, W.-C.; Xiao, G.; Dang, X.; Gan, C.; Han, S. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *arXiv* **2023**, `arXiv:2306.00978`.
4. Dao, T.; Fu, D.Y.; Ermon, S.; Rudra, A.; Ré, C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *arXiv* **2022**, `arXiv:2205.14135`.
5. Dao, T. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *arXiv* **2023**, `arXiv:2307.08691`.
6. Hooper, C.; Kim, S.; Mohammadzadeh, H.; Mahoney, M.W.; Shao, Y.S.; Keutzer, K.; Gholami, A. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. *arXiv* **2024**, `arXiv:2401.18079`.
7. Liu, Z.; Yuan, J.; Jin, H.; Zhong, S.; Xu, Z.; Braverman, V.; Chen, B.; Hu, X. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *arXiv* **2024**, `arXiv:2402.02750`.
8. Yang, S.; Kautz, J.; Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with Delta Rule. In *Proceedings of the International Conference on Learning Representations (ICLR)*, **2025**, `arXiv:2412.06464`.
9. Qwen Team. Qwen2.5 Technical Report. *arXiv* **2024**, `arXiv:2412.15115`.
10. Qwen Team. Qwen/Qwen3.5-9B Model Card. Available online: https://huggingface.co/Qwen/Qwen3.5-9B (accessed on 12 December 2026).
11. Llama Team, AI @ Meta. The Llama 3 Herd of Models. *arXiv* **2024**, `arXiv:2407.21783`; evaluated checkpoint card: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct (accessed on 12 December 2026).
12. Gemma Team, Google DeepMind. Gemma 2: Improving Open Language Models at a Practical Size. *arXiv* **2024**, `arXiv:2408.00118`.
13. Gemma Team, Google DeepMind. Gemma 4 Technical Report. *arXiv* **2026**, `arXiv:2607.02770`.
14. Hu, E.J.; Shen, Y.; Wallis, P.; Allen-Zhu, Z.; Li, Y.; Wang, S.; Wang, L.; Chen, W. LoRA: Low-Rank Adaptation of Large Language Models. In *Proceedings of the International Conference on Learning Representations (ICLR)*, **2022**, `arXiv:2106.09685`.
15. Dettmers, T.; Pagnoni, A.; Holtzman, A.; Zettlemoyer, L. QLoRA: Efficient Finetuning of Quantized LLMs. In *Advances in Neural Information Processing Systems (NeurIPS)*, **2023**, `arXiv:2305.14314`.
16. Ding, N.; Qin, Y.; Yang, G.; Wei, F.; Yang, Z.; Su, Y.; Hu, S.; Chen, Y.; Chan, C.-M.; Chen, W.; et al. Parameter-efficient fine-tuning of large-scale pre-trained language models. *Nat. Mach. Intell.* **2023**, *5*, 220–235, doi:10.1038/s42256-023-00626-4.
17. Han, Z.; Gao, C.; Liu, J.; Zhang, J.; Zhang, S.Q. Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey. *Trans. Mach. Learn. Res.* **2024**, `arXiv:2403.14608`.
18. Xu, L.; Xie, H.; Qin, S.J.; Tao, X.; Wang, F.L. Parameter-Efficient Fine-Tuning Methods for Pretrained Language Models: A Critical Review and Assessment. *IEEE Trans. Pattern Anal. Mach. Intell.* **2026**, *48*(6), 6107–6126, doi:10.1109/TPAMI.2026.3657354.
19. Mao, Y.; Ge, Y.; Fan, Y.; Xu, W.; Mi, Y.; Hu, Z.; Gao, Y. A Survey on LoRA of Large Language Models. *arXiv* **2024**, `arXiv:2407.11046`.
20. Smetanin, S. RuSentiTweet: A Sentiment Analysis Dataset of General Domain Tweets in Russian. *PeerJ Comput. Sci.* **2022**, *8*, e1039, doi:10.7717/peerj-cs.1039.
21. Pan, Z.; Wu, Q.; Jiang, H.; Xia, M.; Luo, X.; Zhang, J.; Lin, Q.; Rühle, V.; Yang, Y.; Lin, C.-Y.; et al. LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression. In *Findings of the Association for Computational Linguistics (ACL)*, **2024**; pp. 963–981, doi:10.18653/v1/2024.findings-acl.57 (`arXiv:2403.12968`).
22. Lin, Y.; Tang, H.; Yang, S.; et al. QServe: W4A8KV4 Quantization and System Co-Design for Efficient LLM Serving. *arXiv* **2024**, `arXiv:2405.04532`.
23. Gokhale, S.; Das, D.; Patwari, R.; Sirasao, A.; Delaye, E. KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference. *arXiv* **2025**, `arXiv:2512.01953`.
24. Merity, S.; Xiong, C.; Bradbury, J.; Socher, R. Pointer Sentinel Mixture Models. *arXiv* **2016**, `arXiv:1609.07843`.
25. Lin, C.-Y. ROUGE: A Package for Automatic Evaluation of Summaries. In *Proceedings of the ACL Workshop on Text Summarization Branches Out*, Barcelona, Spain, **2004**; pp. 74–81. Available online: https://aclanthology.org/W04-1013/.
