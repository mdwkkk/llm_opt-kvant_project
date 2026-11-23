import json
from colab_runner import submit_code, wait_for_job

# Series C Unified (Grisha Bridge + Scale 0.5B -> 1.5B -> 3B):
# Matches Grisha's exact 3-class RuSentiTweet setup (positive, neutral, negative; train=7957, val=885, test=2211)
# 1. Runs 0.5B Full FT vs LoRA vs GGUF (F16, Q8_0, Q4_K_M, Q3_K_M, Q2_K) on ALL 2,211 test tweets via llama.cpp
# 2. Runs 1.5B Zero-shot vs QLoRA -> GGUF Q4_K_M on ALL 2,211 test tweets
# 3. Runs 3B Zero-shot vs Full FT OOM check vs QLoRA -> GGUF Q4_K_M on ALL 2,211 test tweets

colab_code = """
import os, sys, time, json, gc, subprocess, signal, http.client
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
import tqdm, tqdm.auto, tqdm.notebook
class _DummyTqdm:
    def __init__(self, iterable=None, *a, **kw): self.iterable = iterable
    def __iter__(self): return iter(self.iterable) if self.iterable is not None else iter([])
    def update(self, *a, **kw): pass
    def close(self): pass
    def set_description(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
tqdm.tqdm = _DummyTqdm
tqdm.auto.tqdm = _DummyTqdm
tqdm.notebook.tqdm = _DummyTqdm
import transformers, huggingface_hub
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()

bin_dir = "/content/llama_bin/llama-b12125"
cuda_dir = "/content/llama_bin/cudart-llama-b12125-bin-ubuntu-cuda-12.8-x64"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{bin_dir}:{cuda_dir}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
os.system("pkill -9 llama-server || true")
os.makedirs("/content/models", exist_ok=True)
os.makedirs("/content/results", exist_ok=True)

# 1. Prepare exact 3-class RuSentiTweet dataset matching Grisha's split
train_raw = pd.read_csv("/content/data/rusentitweet_gh/rusentitweet_train.csv")
test_raw = pd.read_csv("/content/data/rusentitweet_gh/rusentitweet_test.csv")

VALID_LABELS = ["negative", "neutral", "positive"]
train_clean = train_raw[train_raw["label"].isin(VALID_LABELS)].dropna(subset=["text", "label"]).reset_index(drop=True)
test_df = test_raw[test_raw["label"].isin(VALID_LABELS)].dropna(subset=["text", "label"]).reset_index(drop=True)
train_df, val_df = train_test_split(train_clean, test_size=0.1, stratify=train_clean["label"], random_state=42)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
print(f"RuSentiTweet 3-class splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)

SYS_PROMPT = "Classify the sentiment of a Russian tweet. Reply with exactly one label: positive, neutral, or negative."

def build_prompt_ids(tokenizer, tweet_text, label=None):
    msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": str(tweet_text)}
    ]
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    if label is None:
        return p_ids
    full_msgs = msgs + [{"role": "assistant", "content": str(label).strip()}]
    full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
    f_ids = tokenizer.encode(full_str, add_special_tokens=False)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    if len(labels) < len(f_ids):
        labels += [-100] * (len(f_ids) - len(labels))
    return f_ids[:192], labels[:192]

class SFTDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.samples = [build_prompt_ids(tokenizer, r["text"], r["label"]) for _, r in df.iterrows()]
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]

def make_collate(pad_id):
    def collate(batch):
        max_len = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for ids, lbs in batch:
            pad_n = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attn_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbs + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate

def parse_label(txt):
    low = txt.strip().lower()
    for lbl in VALID_LABELS:
        if lbl in low:
            return lbl
    return "unknown"

@torch.no_grad()
def evaluate_hf(model, tokenizer, df, batch_size=64):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    y_true = [str(x).strip() for x in df["label"]]
    y_pred = []
    prompts = []
    for txt in df["text"]:
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": str(txt)}]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i:i+batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=192).to(model.device)
        out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        gen_only = out[:, enc["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        for d in decoded:
            y_pred.append(parse_label(d))
    dt = time.time() - t0
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=VALID_LABELS, average="macro", zero_division=0)
    unk = sum(1 for x in y_pred if x == "unknown")
    per_cls = f1_score(y_true, y_pred, labels=VALID_LABELS, average=None, zero_division=0)
    return {
        "n_test": len(y_true),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(mf1), 4),
        "f1_neg": round(float(per_cls[0]), 4),
        "f1_neu": round(float(per_cls[1]), 4),
        "f1_pos": round(float(per_cls[2]), 4),
        "eval_sec": round(dt, 2),
        "unknown_preds": unk
    }

def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

ft_results = []
def run_ft(model_id, mode, rank=8, epochs=1, lr=2e-4, batch_size=4, grad_accum=4, save_adapter_dir=None, save_merged_dir=None):
    cleanup_gpu()
    print(f"\\n>>> FT [{mode}] on {model_id} (r={rank}, ep={epochs})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    status = "OK"
    peak_vram_mb = 0.0
    train_sec = 0.0
    trainable_params, total_params = 0, 0
    eval_res = {}
    model, opt, ds, dl = None, None, None, None
    try:
        if mode == "qlora":
            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto")
            model = prepare_model_for_kbit_training(model)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

        if mode in ("lora", "qlora"):
            lcfg = LoraConfig(r=rank, lora_alpha=16, lora_dropout=0.05, bias="none",
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                              task_type="CAUSAL_LM")
            model = get_peft_model(model, lcfg)

        if mode == "zero_shot":
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            eval_res = evaluate_hf(model, tokenizer, test_df, batch_size=64)
            peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / 1024**2, 1))
        else:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            ds = SFTDataset(train_df, tokenizer)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=make_collate(tokenizer.pad_token_id))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            model.train()
            t0 = time.time()
            for ep in range(epochs):
                tot_loss = 0.0
                opt.zero_grad()
                for step, batch in enumerate(dl):
                    batch = {k: v.to(model.device) for k, v in batch.items()}
                    out = model(**batch)
                    loss = out.loss / grad_accum
                    loss.backward()
                    tot_loss += out.loss.item()
                    del out, loss, batch
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(dl):
                        opt.step()
                        opt.zero_grad()
                    if (step + 1) % 250 == 0:
                        print(f"    step {step+1}/{len(dl)} avg_loss={tot_loss/(step+1):.4f}", flush=True)
                print(f"  Epoch {ep+1} loss: {tot_loss/len(dl):.4f}", flush=True)
            train_sec = round(time.time() - t0, 2)
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            eval_res = evaluate_hf(model, tokenizer, test_df, batch_size=64)
            if save_adapter_dir:
                os.makedirs(save_adapter_dir, exist_ok=True)
                model.save_pretrained(save_adapter_dir)
                tokenizer.save_pretrained(save_adapter_dir)
            if save_merged_dir and mode == "lora":
                os.makedirs(save_merged_dir, exist_ok=True)
                merged = model.merge_and_unload()
                merged.save_pretrained(save_merged_dir)
                tokenizer.save_pretrained(save_merged_dir)
                del merged
    except torch.cuda.OutOfMemoryError:
        status = "OOM"
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        print(f"  OOM ERROR during {mode} on {model_id}! Peak: {peak_vram_mb} MiB", flush=True)
    except Exception as e:
        status = f"ERR: {str(e)[:120]}"
        print(f"  ERR: {status}", flush=True)
    finally:
        for obj_ref in (opt, dl, ds, model):
            try: del obj_ref
            except Exception: pass
        model, opt, ds, dl = None, None, None, None
        sys.last_traceback = None
        cleanup_gpu()
    rec = {"model": model_id.split("/")[-1], "mode": mode, "rank": rank if "lora" in mode else None,
           "status": status, "trainable_params": trainable_params, "total_params": total_params,
           "peak_vram_mb": peak_vram_mb, "train_sec": train_sec, **eval_res}
    print("  Result:", rec, flush=True)
    ft_results.append(rec)

# 1. Qwen2.5-0.5B: Full FT + LoRA (Grisha exact config -> saved merged for GGUF bridge!)
run_ft("Qwen/Qwen2.5-0.5B-Instruct", "full_ft", epochs=1, lr=2e-5, batch_size=4, grad_accum=4)
run_ft("Qwen/Qwen2.5-0.5B-Instruct", "lora", rank=8, epochs=1, lr=2e-4, batch_size=8, grad_accum=2, save_merged_dir="/content/models/qwen05b_lora_merged")

# 2. Qwen2.5-1.5B: Zero-shot + QLoRA (save adapter -> merge on FP16 -> GGUF Q4_K_M!)
run_ft("Qwen/Qwen2.5-1.5B-Instruct", "zero_shot")
run_ft("Qwen/Qwen2.5-1.5B-Instruct", "qlora", rank=8, epochs=1, lr=2e-4, batch_size=8, grad_accum=2, save_adapter_dir="/content/models/qwen15b_qlora_adapter")

# 3. Qwen2.5-3B: Zero-shot + Full FT (OOM test) + QLoRA (save adapter -> merge -> GGUF Q4_K_M!)
run_ft("Qwen/Qwen2.5-3B-Instruct", "zero_shot")
run_ft("Qwen/Qwen2.5-3B-Instruct", "full_ft", epochs=1, lr=2e-5, batch_size=4, grad_accum=1)
run_ft("Qwen/Qwen2.5-3B-Instruct", "qlora", rank=8, epochs=1, lr=2e-4, batch_size=4, grad_accum=4, save_adapter_dir="/content/models/qwen3b_qlora_adapter")

# Merge QLoRA adapters cleanly onto FP16 bases for GGUF conversion (1.5B & 3B)
for base_id, adp_dir, out_dir in [
    ("Qwen/Qwen2.5-1.5B-Instruct", "/content/models/qwen15b_qlora_adapter", "/content/models/qwen15b_qlora_merged"),
    ("Qwen/Qwen2.5-3B-Instruct", "/content/models/qwen3b_qlora_adapter", "/content/models/qwen3b_qlora_merged"),
]:
    if os.path.exists(adp_dir):
        cleanup_gpu()
        print(f"Merging {adp_dir} onto FP16 base {base_id}...", flush=True)
        tok = AutoTokenizer.from_pretrained(base_id)
        base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="cpu")
        pm = PeftModel.from_pretrained(base, adp_dir)
        mg = pm.merge_and_unload()
        os.makedirs(out_dir, exist_ok=True)
        mg.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        del mg, pm, base
        gc.collect()

# Download convert_hf_to_gguf.py
conv_script = "/content/llama_bin/convert_hf_to_gguf.py"
if not os.path.exists(conv_script):
    subprocess.run(f"wget -q -O {conv_script} https://raw.githubusercontent.com/ggml-org/llama.cpp/b12125/convert_hf_to_gguf.py", shell=True)
    if not os.path.exists(conv_script) or os.path.getsize(conv_script) < 1000:
        subprocess.run(f"wget -q -O {conv_script} https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py", shell=True)

def eval_gguf_rusentitweet(label, qpath):
    size_mb = round(os.path.getsize(qpath) / (1024*1024), 2)
    srv = subprocess.Popen(f"{bin_dir}/llama-server -m '{qpath}' -ngl 99 -c 512 -np 1 --port 18082",
                           shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, preexec_fn=os.setsid)
    ok = False
    t0 = time.time()
    while time.time() - t0 < 45:
        if srv.poll() is not None: break
        try:
            c = http.client.HTTPConnection("127.0.0.1", 18082, timeout=2)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                ok = True; c.close(); break
            c.close()
        except Exception:
            time.sleep(0.5)
    rec = {"label": label, "size_mb": size_mb, "loaded": ok}
    if ok:
        vram_mb = int(subprocess.getoutput("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").strip().splitlines()[0])
        y_true = [str(x).strip() for x in test_df["label"]]
        y_pred, speeds = [], []
        conn = http.client.HTTPConnection("127.0.0.1", 18082, timeout=20)
        t_ev0 = time.time()
        for txt in test_df["text"]:
            body = json.dumps({
                "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": str(txt)}],
                "temperature": 0.0, "max_tokens": 5
            })
            try:
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                res = json.loads(conn.getresponse().read().decode("utf-8"))
                ans = res["choices"][0]["message"]["content"]
                sp = res.get("timings", {}).get("predicted_per_second")
                if sp: speeds.append(sp)
                y_pred.append(parse_label(ans))
            except Exception:
                y_pred.append("unknown")
                try: conn.close(); conn = http.client.HTTPConnection("127.0.0.1", 18082, timeout=20)
                except Exception: pass
        conn.close()
        dt_ev = round(time.time() - t_ev0, 2)
        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        mf1 = round(float(f1_score(y_true, y_pred, labels=VALID_LABELS, average="macro", zero_division=0)), 4)
        per_cls = f1_score(y_true, y_pred, labels=VALID_LABELS, average=None, zero_division=0)
        rec.update({
            "vram_mb": vram_mb, "n_test": len(y_true), "accuracy": acc, "macro_f1": mf1,
            "f1_neg": round(float(per_cls[0]), 4), "f1_neu": round(float(per_cls[1]), 4), "f1_pos": round(float(per_cls[2]), 4),
            "avg_tps": round(float(np.mean(speeds)), 1) if speeds else None,
            "throughput_ex_s": round(len(y_true) / dt_ev, 2),
            "eval_sec": dt_ev, "unknown_preds": sum(1 for x in y_pred if x == "unknown")
        })
        print(f"  GGUF {label}: Acc={acc} MacroF1={mf1} VRAM={vram_mb} MiB {rec['throughput_ex_s']} ex/s ({dt_ev}s)", flush=True)
    try: os.killpg(os.getpgid(srv.pid), signal.SIGTERM); srv.wait(timeout=5)
    except Exception: os.system("pkill -9 llama-server || true")
    time.sleep(0.7)
    return rec

gguf_bridge_results = []
print("\\n=== CONVERTING 0.5B / 1.5B / 3B ADAPTED MODELS TO GGUF & EVALUATING ON ALL 2,211 TEST ===", flush=True)

# 0.5B full PTQ ladder after LoRA
if os.path.exists("/content/models/qwen05b_lora_merged"):
    f16_05 = "/content/models/qwen05b_lora_F16.gguf"
    subprocess.run(f"python3 {conv_script} /content/models/qwen05b_lora_merged --outfile {f16_05} --outtype f16", shell=True, check=False)
    if os.path.exists(f16_05):
        gguf_bridge_results.append(eval_gguf_rusentitweet("Qwen2.5-0.5B-LoRA_F16", f16_05))
        for q in ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]:
            qp = f"/content/models/qwen05b_lora_{q}.gguf"
            subprocess.run(f"{bin_dir}/llama-quantize {f16_05} {qp} {q}", shell=True, capture_output=True, env=env)
            if os.path.exists(qp):
                gguf_bridge_results.append(eval_gguf_rusentitweet(f"Qwen2.5-0.5B-LoRA_{q}", qp))
                os.remove(qp)
        os.remove(f16_05)

# 1.5B & 3B QLoRA merged -> GGUF Q4_K_M + Q2_K
for mtag, mdir in [("Qwen2.5-1.5B-QLoRA", "/content/models/qwen15b_qlora_merged"), ("Qwen2.5-3B-QLoRA", "/content/models/qwen3b_qlora_merged")]:
    if os.path.exists(mdir):
        f16_p = f"/content/models/{mtag}_F16.gguf"
        subprocess.run(f"python3 {conv_script} {mdir} --outfile {f16_p} --outtype f16", shell=True, check=False)
        if os.path.exists(f16_p):
            for q in ["Q4_K_M", "Q2_K"]:
                qp = f"/content/models/{mtag}_{q}.gguf"
                subprocess.run(f"{bin_dir}/llama-quantize {f16_p} {qp} {q}", shell=True, capture_output=True, env=env)
                if os.path.exists(qp):
                    gguf_bridge_results.append(eval_gguf_rusentitweet(f"{mtag}_{q}", qp))
                    os.remove(qp)
            os.remove(f16_p)

payload_c = {"ft_experiments": ft_results, "gguf_after_ft": gguf_bridge_results}
with open("/content/results/series_c_results.json", "w", encoding="utf-8") as f:
    json.dump(payload_c, f, indent=2, ensure_ascii=False)
print("===JSON_C_START===", flush=True)
print(json.dumps(payload_c, ensure_ascii=False), flush=True)
print("===JSON_C_END===", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(colab_code)
print("Submitted Series C Unified job:", jid)
out = wait_for_job(jid, timeout_seconds=2400, poll_interval=5, stall_timeout_seconds=360)
with open("research_data/colab_series_c_raw.txt", "w", encoding="utf-8") as f:
    f.write(out)

s_idx = out.find("===JSON_C_START===")
e_idx = out.find("===JSON_C_END===")
if s_idx >= 0 and e_idx > s_idx:
    data = json.loads(out[s_idx + len("===JSON_C_START==="):e_idx].strip())
    with open("research_data/series_c_results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("SUCCESS: Saved Series C Unified results!")
else:
    print("WARNING: No markers in Series C output!")
