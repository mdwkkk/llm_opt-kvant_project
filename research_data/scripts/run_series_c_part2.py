import json
import os
from colab_runner import submit_code, wait_for_job

with open("research_data/series_c_results.json", "r", encoding="utf-8") as f:
    existing_c = json.load(f)

colab_code = r"""
import os, gc, time, json, signal, subprocess, http.client, shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

class _DummyTqdm:
    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = iterable
    def __iter__(self):
        return iter(self.iterable) if self.iterable is not None else iter([])
    def update(self, *args, **kwargs): pass
    def close(self): pass
    def set_description(self, *args, **kwargs): pass
    def set_postfix(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass
    @classmethod
    def write(cls, s, *args, **kwargs): print(s, flush=True)

import tqdm, tqdm.auto, tqdm.notebook
tqdm.tqdm = _DummyTqdm
tqdm.auto.tqdm = _DummyTqdm
tqdm.notebook.tqdm = _DummyTqdm
import transformers, huggingface_hub
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
from transformers import AutoTokenizer, AutoModelForCausalLM

def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

os.system("pkill -9 llama-server || true")
cleanup_gpu()

bin_dir = "/content/llama_bin/llama-b12125"
cuda_dir = "/content/llama_bin/cudart-llama-b12125-bin-ubuntu-cuda-12.8-x64"
env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{cuda_dir}:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"}
conv_script = "/content/llama_repo/convert_hf_to_gguf.py"

gguf_bridge_results = []
extra_ft = []

try:
    print("=== SERIES C PART 2 START ===", flush=True)
    if not os.path.exists(conv_script):
        subprocess.run("git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama_repo", shell=True, check=True)
    print("Converter ready:", conv_script, "llama-server exists:", os.path.exists(f"{bin_dir}/llama-server"), flush=True)

    train_raw = pd.read_csv("/content/data/rusentitweet_gh/rusentitweet_train.csv")
    test_raw = pd.read_csv("/content/data/rusentitweet_gh/rusentitweet_test.csv")
    VALID_LABELS = ["negative", "neutral", "positive"]
    train_clean = train_raw[train_raw["label"].isin(VALID_LABELS)].dropna(subset=["text", "label"]).reset_index(drop=True)
    test_df = test_raw[test_raw["label"].isin(VALID_LABELS)].dropna(subset=["text", "label"]).reset_index(drop=True)
    train_df, val_df = train_test_split(train_clean, test_size=0.1, stratify=train_clean["label"], random_state=42)
    train_df = train_df.reset_index(drop=True)
    print(f"Dataset loaded: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)

    SYS_PROMPT = "Classify the sentiment of a Russian tweet. Reply with exactly one label: positive, neutral, or negative."

    def parse_label(txt):
        low = str(txt).strip().lower()
        for lbl in VALID_LABELS:
            if lbl in low:
                return lbl
        return "unknown"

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
            for idx, txt in enumerate(test_df["text"]):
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
                if (idx + 1) % 550 == 0:
                    print(f"    [{label}] {idx+1}/{len(y_true)} ({round(time.time()-t_ev0,1)}s)", flush=True)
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
        else:
            print(f"  GGUF {label}: FAILED TO START llama-server", flush=True)
        try: os.killpg(os.getpgid(srv.pid), signal.SIGTERM); srv.wait(timeout=5)
        except Exception: os.system("pkill -9 llama-server || true")
        time.sleep(0.7)
        return rec

    def convert_to_f16(src_dir, f16_out):
        print(f"  Converting {src_dir} -> {f16_out}...", flush=True)
        res = subprocess.run(f"python3 {conv_script} {src_dir} --outfile {f16_out} --outtype f16", shell=True, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(f16_out):
            last_line = res.stderr.strip().splitlines()[-1] if res.stderr else "unknown error"
            print(f"  CONVERSION FAILED for {src_dir} rc={res.returncode}: {last_line}", flush=True)
            return False
        print(f"  Converted OK ({round(os.path.getsize(f16_out)/1024**2, 1)} MiB)", flush=True)
        return True

    print("\n=== PART 1: GGUF CONVERSION & EVALUATION ON ALL 2,211 TEST ===", flush=True)
    if os.path.exists("/content/models/qwen05b_lora_merged"):
        f16_05 = "/content/models/qwen05b_lora_F16.gguf"
        if convert_to_f16("/content/models/qwen05b_lora_merged", f16_05):
            gguf_bridge_results.append(eval_gguf_rusentitweet("Qwen2.5-0.5B-LoRA_F16", f16_05))
            for q in ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]:
                qp = f"/content/models/qwen05b_lora_{q}.gguf"
                subprocess.run(f"{bin_dir}/llama-quantize {f16_05} {qp} {q}", shell=True, capture_output=True, env=env)
                if os.path.exists(qp):
                    gguf_bridge_results.append(eval_gguf_rusentitweet(f"Qwen2.5-0.5B-LoRA_{q}", qp))
                    os.remove(qp)
            os.remove(f16_05)

    for mtag, mdir in [("Qwen2.5-1.5B-QLoRA", "/content/models/qwen15b_qlora_merged"), ("Qwen2.5-3B-QLoRA", "/content/models/qwen3b_qlora_merged")]:
        if os.path.exists(mdir):
            f16_p = f"/content/models/{mtag}_F16.gguf"
            if convert_to_f16(mdir, f16_p):
                for q in ["Q4_K_M", "Q2_K"]:
                    qp = f"/content/models/{mtag}_{q}.gguf"
                    subprocess.run(f"{bin_dir}/llama-quantize {f16_p} {qp} {q}", shell=True, capture_output=True, env=env)
                    if os.path.exists(qp):
                        gguf_bridge_results.append(eval_gguf_rusentitweet(f"{mtag}_{q}", qp))
                        os.remove(qp)
                os.remove(f16_p)

    # Cleanup merged/adapter dirs to free disk before FT / Series D / E
    for d in ["/content/models/qwen05b_lora_merged", "/content/models/qwen15b_qlora_adapter", "/content/models/qwen15b_qlora_merged", "/content/models/qwen3b_qlora_adapter", "/content/models/qwen3b_qlora_merged"]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)

    # Part 2: Unified 0.5B Zero-shot + Converged FP32 Full FT baseline
    def build_prompt_ids(tok, tweet_text, label=None):
        msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": str(tweet_text)}]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        if label is None: return p_ids
        full_msgs = msgs + [{"role": "assistant", "content": str(label).strip()}]
        full_str = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        f_ids = tok.encode(full_str, add_special_tokens=False)
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        if len(labels) < len(f_ids):
            labels += [-100] * (len(f_ids) - len(labels))
        return f_ids[:192], labels[:192]

    class SFTDataset(Dataset):
        def __init__(self, df, tok):
            self.samples = [build_prompt_ids(tok, r["text"], r["label"]) for _, r in df.iterrows()]
        def __len__(self): return len(self.samples)
        def __getitem__(self, i): return self.samples[i]

    def make_collate(pad_id):
        def collate(batch):
            mx = max(len(x[0]) for x in batch)
            ids, msk, lbs = [], [], []
            for x0, x1 in batch:
                p = mx - len(x0)
                ids.append(x0 + [pad_id]*p)
                msk.append([1]*len(x0) + [0]*p)
                lbs.append(x1 + [-100]*p)
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(msk), "labels": torch.tensor(lbs)}
        return collate

    @torch.no_grad()
    def evaluate_hf(model, tok, df, batch_size=64):
        model.eval()
        old_s = tok.padding_side
        tok.padding_side = "left"
        y_true = [str(x).strip() for x in df["label"]]
        y_pred = []
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": str(t)}], tokenize=False, add_generation_prompt=True) for t in df["text"]]
        t0 = time.time()
        for i in range(0, len(prompts), batch_size):
            bp = prompts[i:i+batch_size]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=192).to(model.device)
            out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
            for d in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
                y_pred.append(parse_label(d))
        tok.padding_side = old_s
        dt = round(time.time() - t0, 2)
        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        mf1 = round(float(f1_score(y_true, y_pred, labels=VALID_LABELS, average="macro", zero_division=0)), 4)
        pc = f1_score(y_true, y_pred, labels=VALID_LABELS, average=None, zero_division=0)
        return {"n_test": len(y_true), "accuracy": acc, "macro_f1": mf1, "f1_neg": round(float(pc[0]), 4), "f1_neu": round(float(pc[1]), 4), "f1_pos": round(float(pc[2]), 4), "eval_sec": dt, "unknown_preds": sum(1 for x in y_pred if x == "unknown")}

    print("\n=== PART 2: 0.5B ZERO-SHOT & CONVERGED FP32 FULL FT ===", flush=True)
    cleanup_gpu()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    mdl_zs = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float16, device_map="auto")
    zs_peak = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    zs_ev = evaluate_hf(mdl_zs, tok, test_df, batch_size=64)
    zs_rec = {"model": "Qwen2.5-0.5B-Instruct", "mode": "zero_shot", "rank": None, "status": "OK", "trainable_params": 0, "total_params": 0, "peak_vram_mb": max(zs_peak, round(torch.cuda.max_memory_allocated()/1024**2, 1)), "train_sec": 0.0, **zs_ev}
    print("  0.5B Zero-shot:", zs_rec, flush=True)
    extra_ft.append(zs_rec)
    del mdl_zs
    cleanup_gpu()

    try:
        mdl = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32, device_map="auto")
        mdl.gradient_checkpointing_enable()
        mdl.enable_input_require_grads()
        ds = SFTDataset(train_df, tok)
        dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=make_collate(tok.pad_token_id))
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01)
        mdl.train()
        t0 = time.time(); tot_loss = 0.0; opt.zero_grad()
        for step, batch in enumerate(dl):
            batch = {k: v.to(mdl.device) for k, v in batch.items()}
            out = mdl(**batch)
            loss = out.loss / 2
            loss.backward()
            tot_loss += out.loss.item()
            del out, loss, batch
            if (step + 1) % 2 == 0 or (step + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step(); opt.zero_grad()
            if (step + 1) % 200 == 0:
                print(f"    [0.5B FP32 Full FT] step {step+1}/{len(dl)} avg_loss={tot_loss/(step+1):.4f}", flush=True)
        tr_sec = round(time.time() - t0, 2)
        pk = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        ev = evaluate_hf(mdl, tok, test_df, batch_size=64)
        fp32_rec = {"model": "Qwen2.5-0.5B-Instruct", "mode": "full_ft_fp32", "rank": None, "status": "OK",
                    "trainable_params": sum(p.numel() for p in mdl.parameters()), "total_params": sum(p.numel() for p in mdl.parameters()),
                    "peak_vram_mb": pk, "train_sec": tr_sec, **ev}
        print("  0.5B FP32 Full FT:", fp32_rec, flush=True)
        extra_ft.append(fp32_rec)
        del mdl, opt, ds, dl
    except Exception as e:
        print("  0.5B FP32 Full FT failed:", type(e).__name__, str(e)[:150], flush=True)
        extra_ft.append({"model": "Qwen2.5-0.5B-Instruct", "mode": "full_ft_fp32", "rank": None, "status": f"ERR: {str(e)[:100]}"})
    cleanup_gpu()
except Exception as e:
    print("FATAL_SAFE:", type(e).__name__, str(e)[:250], flush=True)

payload = {"extra_ft": extra_ft, "gguf_after_ft": gguf_bridge_results}
print("===JSON_C2_START===", flush=True)
print(json.dumps(payload, ensure_ascii=False), flush=True)
print("===JSON_C2_END===", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(colab_code)
print("Submitted Series C Part 2 job:", jid, flush=True)
out = wait_for_job(jid, timeout_seconds=2100, poll_interval=5, stall_timeout_seconds=480)
with open("research_data/colab_series_c2_raw.txt", "w", encoding="utf-8") as f:
    f.write(out)

s_idx = out.find("===JSON_C2_START===")
e_idx = out.find("===JSON_C2_END===")
if s_idx >= 0 and e_idx > s_idx:
    d2 = json.loads(out[s_idx + len("===JSON_C2_START==="):e_idx].strip())
    existing_modes = {(x["model"], x["mode"]) for x in existing_c["ft_experiments"]}
    for item in d2.get("extra_ft", []):
        if (item["model"], item["mode"]) in existing_modes:
            existing_c["ft_experiments"] = [x for x in existing_c["ft_experiments"] if not (x["model"] == item["model"] and x["mode"] == item["mode"])]
        existing_c["ft_experiments"].append(item)
    existing_c["gguf_after_ft"] = d2.get("gguf_after_ft", [])
    with open("research_data/series_c_results.json", "w", encoding="utf-8") as f:
        json.dump(existing_c, f, indent=2, ensure_ascii=False)
    print(f"SUCCESS: Updated Series C Unified results! ft={len(existing_c['ft_experiments'])}, gguf={len(existing_c['gguf_after_ft'])}")
else:
    print("WARNING: No markers in Series C2 output! Tail:")
    print(out[-800:])
