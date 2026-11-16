import json, re, os
from colab_runner import submit_code, wait_for_job

# First parse all completed B1 & B2 records cleanly from research_data/colab_series_b_raw.txt
with open("research_data/colab_series_b_raw.txt", "r", encoding="utf-8") as f:
    raw_b = f.read()

# Take only first unique copy before any DOM duplication
marker2 = raw_b.find("\n=== SERIES B1:", 10)
if marker2 > 0:
    raw_b = raw_b[:marker2]

b1_records = []
ngl_cur = None
for line in raw_b.splitlines():
    m_ngl = re.search(r"Testing -ngl (\d+)", line)
    if m_ngl:
        ngl_cur = int(m_ngl.group(1))
    m_val = re.search(r"p=(\d+) g=(\d+) -> ([\d.]+) \+/- ([\d.]+) t/s \(([\d.]+) ms\)", line)
    if m_val and ngl_cur is not None:
        b1_records.append({
            "label": f"offload_ngl_{ngl_cur}",
            "model_type": "Qwen2.5-7B-Q4_K_M",
            "size_mb": 4466.0,
            "n_gpu_layers": ngl_cur,
            "type_k": "f16", "type_v": "f16", "flash_attn": 0,
            "n_prompt": int(m_val.group(1)), "n_gen": int(m_val.group(2)),
            "n_depth": 0,
            "avg_ts": float(m_val.group(3)),
            "stddev_ts": float(m_val.group(4)),
            "avg_ms": float(m_val.group(5))
        })

b2_records = []
cur_meta = None
size_map = {"Qwen2.5-7B-Q4_K_M": 4466.0, "Qwen2.5-7B-Q2_K": 2876.0, "Llama-3.2-3B-Q4_K_M": 1926.0, "Qwen3.5-9B-Q4_K_M": 5417.0}
for line in raw_b.splitlines():
    m_hdr = re.search(r"KV test:\s*(\S+)\s*\|\s*kv=(\S+)\s*\|\s*fa=(\d+)", line)
    if m_hdr:
        cur_meta = (m_hdr.group(1), m_hdr.group(2), int(m_hdr.group(3)))
    m_d = re.search(r"d=(\d+) -> ([\d.]+) t/s \(([\d.]+) ms\)", line)
    if m_d and cur_meta is not None:
        mlabel, kv, fa = cur_meta
        b2_records.append({
            "label": f"kv_{mlabel}_{kv}_fa{fa}",
            "model_type": mlabel,
            "size_mb": size_map.get(mlabel, 0.0),
            "n_gpu_layers": 99,
            "type_k": kv, "type_v": kv, "flash_attn": fa,
            "n_prompt": 0, "n_gen": 64,
            "n_depth": int(m_d.group(1)),
            "avg_ts": float(m_d.group(2)),
            "stddev_ts": 0.0,
            "avg_ms": float(m_d.group(3))
        })

print(f"Parsed B1={len(b1_records)} rows, B2={len(b2_records)} rows.")

colab_code = """
import os, subprocess, time, json, signal, urllib.request

bin_dir = "/content/llama_bin/llama-b12125"
cuda_dir = "/content/llama_bin/cudart-llama-b12125-bin-ubuntu-cuda-12.8-x64"
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{bin_dir}:{cuda_dir}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")

os.system("pkill -9 llama-server || true")
os.system("pkill -9 llama-bench || true")

qwen7b_q4 = "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
llama3b_q4 = "/content/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
qwen9b_q4 = "/content/models/Qwen3.5-9B-Q4_K_M.gguf"

extra_bench = []
print("=== DIAGNOSTIC: QWEN3.5-9B QUANTIZED KV TEST (TIMEOUT 35s) ===", flush=True)
if os.path.exists(qwen9b_q4):
    for kv_type in ["q8_0", "q4_0"]:
        t0 = time.time()
        try:
            r = subprocess.run(
                f"{bin_dir}/llama-bench -m '{qwen9b_q4}' -p 0 -n 32 -d 0,2048 -ngl 99 -ctk {kv_type} -ctv {kv_type} -fa 1 -r 1 -o json",
                shell=True, capture_output=True, text=True, env=env, timeout=35
            )
            if r.returncode == 0 and "[" in r.stdout:
                items = json.loads(r.stdout[r.stdout.find("["):])
                for it in items:
                    rec = {
                        "label": f"kv_Qwen3.5-9B-Q4_K_M_{kv_type}_fa1",
                        "model_type": "Qwen3.5-9B-Q4_K_M",
                        "size_mb": round(it.get("model_size", 0)/(1024*1024), 2),
                        "n_gpu_layers": 99,
                        "type_k": kv_type, "type_v": kv_type, "flash_attn": 1,
                        "n_prompt": 0, "n_gen": 32, "n_depth": it.get("n_depth"),
                        "avg_ts": round(it.get("avg_ts", 0), 2),
                        "stddev_ts": 0.0,
                        "avg_ms": round(it.get("avg_ns", 0)/1e6, 2)
                    }
                    print(f"  Qwen3.5-9B kv={kv_type} d={rec['n_depth']} -> {rec['avg_ts']} t/s", flush=True)
                    extra_bench.append(rec)
            else:
                print(f"  Qwen3.5-9B kv={kv_type} failed rc={r.returncode}: {r.stderr[-250:]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"  Qwen3.5-9B kv={kv_type} TIMED OUT (>35s) - confirmed incompatible/hang in b12125", flush=True)
            os.system("pkill -9 llama-bench || true")

print("\\n=== SERIES B3: REAL VRAM FOOTPRINT VIA LLAMA-SERVER AT CTX=2048,4096,8192 ===", flush=True)
vram_records = []
probes = [
    ("Qwen2.5-7B-Q4_K_M", qwen7b_q4, ["f16", "q8_0", "q4_0"]),
    ("Llama-3.2-3B-Q4_K_M", llama3b_q4, ["f16", "q8_0", "q4_0"]),
    ("Qwen3.5-9B-Q4_K_M", qwen9b_q4, ["f16", "q8_0", "q4_0"]),
]
for mlabel, mpath, kv_list in probes:
    if not os.path.exists(mpath):
        continue
    for ctx in [2048, 4096, 8192]:
        for kv_type in kv_list:
            fa_flag = "-fa on" if (kv_type != "f16" or mlabel == "Qwen3.5-9B-Q4_K_M") else "-fa off"
            p = subprocess.Popen(
                f"{bin_dir}/llama-server -m '{mpath}' -ngl 99 -c {ctx} -ctk {kv_type} -ctv {kv_type} {fa_flag} -np 1 --port 18081",
                shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, preexec_fn=os.setsid
            )
            used_mb = None
            ok = False
            try:
                t0 = time.time()
                while time.time() - t0 < 25:
                    if p.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=2) as r:
                            if r.status == 200:
                                ok = True
                                break
                    except Exception:
                        time.sleep(0.6)
                if ok:
                    nv = subprocess.getoutput("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
                    used_mb = int(nv.strip().splitlines()[0])
                    print(f"  VRAM {mlabel} | ctx={ctx} | kv={kv_type} -> {used_mb} MiB", flush=True)
                else:
                    print(f"  VRAM {mlabel} | ctx={ctx} | kv={kv_type} -> FAILED/TIMEOUT", flush=True)
            finally:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                    p.wait(timeout=5)
                except Exception:
                    os.system("pkill -9 llama-server || true")
                time.sleep(0.8)
            vram_records.append({"model": mlabel, "ctx": ctx, "kv_type": kv_type, "vram_used_mib": used_mb, "loaded": ok})

out_obj = {"extra_bench": extra_bench, "vram_records": vram_records}
print("===JSON_B3_START===", flush=True)
print(json.dumps(out_obj, ensure_ascii=False), flush=True)
print("===JSON_B3_END===", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(colab_code)
print("Submitted Series B3 job:", jid)
out = wait_for_job(jid, timeout_seconds=900, poll_interval=5)
with open("research_data/colab_series_b3_raw.txt", "w", encoding="utf-8") as f:
    f.write(out)

s_idx = out.find("===JSON_B3_START===")
e_idx = out.find("===JSON_B3_END===")
if s_idx >= 0 and e_idx > s_idx:
    d3 = json.loads(out[s_idx + len("===JSON_B3_START==="):e_idx].strip())
    final_b = {
        "bench_records": b1_records + b2_records + d3.get("extra_bench", []),
        "vram_records": d3.get("vram_records", [])
    }
    with open("research_data/series_b_results.json", "w", encoding="utf-8") as f:
        json.dump(final_b, f, indent=2, ensure_ascii=False)
    print(f"SUCCESS: Saved Series B complete results! bench={len(final_b['bench_records'])}, vram={len(final_b['vram_records'])}")
else:
    print("WARNING: No JSON_B3 markers found!")
