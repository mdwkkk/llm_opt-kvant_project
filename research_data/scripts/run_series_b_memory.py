import json
from colab_runner import submit_code, wait_for_job

# Series B (Artem's block: Dynamic memory management, partial GPU layer offloading -ngl, Flash Attention, true KV-cache depth -d 2048/4096)
colab_code = """
import os, subprocess, time, json, re

bin_dir = "/content/llama_bin/llama-b12125"
cuda_dir = "/content/llama_bin/cudart-llama-b12125-bin-ubuntu-cuda-12.8-x64"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{bin_dir}:{cuda_dir}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")

os.makedirs("/content/results", exist_ok=True)
qwen7b_q4 = "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
qwen7b_q2 = "/content/models/Qwen2.5-7B-Instruct-Q2_K.gguf"
qwen9b_q4 = "/content/models/Qwen3.5-9B-Q4_K_M.gguf"
llama3b_q4 = "/content/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"

def run_bench(args, label):
    cmd = f"{bin_dir}/llama-bench {args} -o json"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    idx = r.stdout.find("[")
    if idx >= 0:
        try:
            items = json.loads(r.stdout[idx:])
            out = []
            for it in items:
                out.append({
                    "label": label,
                    "model_type": it.get("model_type"),
                    "size_mb": round(it.get("model_size", 0) / (1024*1024), 2),
                    "n_gpu_layers": it.get("n_gpu_layers"),
                    "type_k": it.get("type_k"),
                    "type_v": it.get("type_v"),
                    "flash_attn": it.get("flash_attn"),
                    "n_prompt": it.get("n_prompt"),
                    "n_gen": it.get("n_gen"),
                    "n_depth": it.get("n_depth"),
                    "avg_ts": round(it.get("avg_ts", 0), 2),
                    "stddev_ts": round(it.get("stddev_ts", 0), 2),
                    "avg_ms": round(it.get("avg_ns", 0) / 1e6, 2),
                })
            return out
        except Exception as e:
            print(f"Parse err for {label}: {e}", flush=True)
    print(f"Bench failed for {label}: {r.stderr[-300:]}", flush=True)
    return []

all_records = []

print("=== SERIES B1: PARTIAL GPU OFFLOADING (-ngl sweep on Qwen2.5-7B Q4_K_M, 28 layers + head) ===", flush=True)
if os.path.exists(qwen7b_q4):
    # Simulate tight VRAM budgets: 0 (CPU only), 8 (~1.5GB), 16 (~2.8GB iGPU/3GB limit!), 22 (~3.6GB 4GB limit!), 99 (full GPU)
    for ngl in [0, 8, 16, 22, 99]:
        print(f"  Testing -ngl {ngl}...", flush=True)
        recs = run_bench(f"-m '{qwen7b_q4}' -p 512 -n 64 -ngl {ngl} -r 2", f"offload_ngl_{ngl}")
        for x in recs:
            print(f"    p={x['n_prompt']} g={x['n_gen']} -> {x['avg_ts']} +/- {x['stddev_ts']} t/s ({x['avg_ms']} ms)", flush=True)
        all_records.extend(recs)

print("\\n=== SERIES B2: TRUE KV-CACHE DEPTH BENCHMARK (-d 0,2048,4096) & FLASH ATTENTION ===", flush=True)
# Note: in llama-bench, -d sets context depth BEFORE generation, exposing real KV cache bandwidth/latency impact!
target_kv_models = [("Qwen2.5-7B-Q4_K_M", qwen7b_q4), ("Qwen2.5-7B-Q2_K", qwen7b_q2), ("Llama-3.2-3B-Q4_K_M", llama3b_q4)]
if os.path.exists(qwen9b_q4):
    target_kv_models.append(("Qwen3.5-9B-Q4_K_M", qwen9b_q4))

for mlabel, mpath in target_kv_models:
    if not os.path.exists(mpath):
        continue
    for kv_type in ["f16", "q8_0", "q4_0"]:
        for fa in [0, 1]:
            if kv_type != "f16" and fa == 0:
                # quantized KV requires flash attention in llama.cpp on CUDA
                continue
            print(f"  KV test: {mlabel} | kv={kv_type} | fa={fa} | depths=0,2048,4096...", flush=True)
            recs = run_bench(f"-m '{mpath}' -p 0 -n 64 -d 0,2048,4096 -ngl 99 -ctk {kv_type} -ctv {kv_type} -fa {fa} -r 2", f"kv_{mlabel}_{kv_type}_fa{fa}")
            for x in recs:
                print(f"    d={x['n_depth']} -> {x['avg_ts']} t/s ({x['avg_ms']} ms)", flush=True)
            all_records.extend(recs)

print("\\n=== SERIES B3: REAL VRAM FOOTPRINT MEASUREMENT VIA LLAMA-SERVER AT CTX=2048,4096,8192 ===", flush=True)
import signal, urllib.request
vram_records = []
if os.path.exists(qwen7b_q4):
    for ctx in [2048, 4096, 8192]:
        for kv_type in ["f16", "q8_0", "q4_0"]:
            fa_flag = "-fa on" if kv_type != "f16" else "-fa off"
            # Measure baseline free/used VRAM
            p = subprocess.Popen(
                f"{bin_dir}/llama-server -m '{qwen7b_q4}' -ngl 99 -c {ctx} -ctk {kv_type} -ctv {kv_type} {fa_flag} -np 1 --port 18081",
                shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, preexec_fn=os.setsid
            )
            used_mb = None
            ok = False
            try:
                t0 = time.time()
                while time.time() - t0 < 30:
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=2) as r:
                            if r.status == 200:
                                ok = True
                                break
                    except Exception:
                        time.sleep(0.8)
                if ok:
                    nv = subprocess.getoutput("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
                    used_mb = int(nv.strip().splitlines()[0])
                    print(f"  VRAM Qwen2.5-7B-Q4 | ctx={ctx} | kv={kv_type} -> {used_mb} MiB", flush=True)
            except Exception as e:
                print(f"  VRAM probe err ctx={ctx} kv={kv_type}: {e}", flush=True)
            finally:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                    p.wait(timeout=5)
                except Exception:
                    os.system("pkill -9 llama-server || true")
                time.sleep(1)
            vram_records.append({"model": "Qwen2.5-7B-Q4_K_M", "ctx": ctx, "kv_type": kv_type, "vram_used_mib": used_mb, "loaded": ok})

payload = {"bench_records": all_records, "vram_records": vram_records}
with open("/content/results/series_b_results.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)

print("===JSON_B_START===", flush=True)
print(json.dumps(payload, ensure_ascii=False), flush=True)
print("===JSON_B_END===", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(colab_code)
print("Submitted Series B job:", jid)
out = wait_for_job(jid, timeout_seconds=1200, poll_interval=4)
with open("research_data/colab_series_b_raw.txt", "w", encoding="utf-8") as f:
    f.write(out)

s_idx = out.find("===JSON_B_START===")
e_idx = out.find("===JSON_B_END===")
if s_idx >= 0 and e_idx > s_idx:
    data = json.loads(out[s_idx + len("===JSON_B_START==="):e_idx].strip())
    with open("research_data/series_b_results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("SUCCESS: Saved Series B results!")
else:
    print("WARNING: Could not find JSON markers in Series B output!")
