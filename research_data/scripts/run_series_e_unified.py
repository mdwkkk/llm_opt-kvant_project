import json
import time
from colab_runner import submit_code, wait_for_job

# Series E Unified (n=12 long-context structured JSON extraction WITH & WITHOUT LLMLingua-2 3x compression)
worker_script = r"""
import os, sys, subprocess, time, json, re, signal, urllib.request, gc, glob
import numpy as np

os.makedirs("/content/models", exist_ok=True)
os.makedirs("/content/data", exist_ok=True)
os.makedirs("/content/results", exist_ok=True)

bin_dir = "/content/llama_bin/llama-b12125"
cuda_dir = "/content/llama_bin/cudart-llama-b12125-bin-ubuntu-cuda-12.8-x64"
nv_libs = ":".join(sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib")))
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{nv_libs}:{bin_dir}:{cuda_dir}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
os.system("pkill -9 llama-server || true")

def ensure_model(path, url):
    if os.path.exists(path + ".aria2"):
        subprocess.run(f"rm -f '{path}' '{path}.aria2'", shell=True)
    if not os.path.exists(path) or os.path.getsize(path) < 100_000_000:
        fname = os.path.basename(path)
        print(f"Downloading {fname}...", flush=True)
        r = subprocess.run(f"aria2c -q -x 16 -s 16 -k 1M -d /content/models -o '{fname}' '{url}'", shell=True)
        if r.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) < 100_000_000:
            subprocess.run(f"wget -q -O '{path}' '{url}'", shell=True)
        print(f"Downloaded {fname} ({round(os.path.getsize(path)/1024**2,1)} MiB).", flush=True)

with open("/content/data/wikitext2_test.txt", "r", encoding="utf-8") as f:
    wt_raw = f.read()
paras = [p.strip() for p in wt_raw.split("\n") if len(p.strip()) > 120 and not p.strip().startswith("=")]

scenarios = [
    ("Node-A consumes 6660 MB VRAM running Qwen3.5-9B at 32.3 tokens/sec using Q4_K_M.", {"node": "Node-A", "vram_mb": 6660, "tps": 32.3}),
    ("Server-K7 runs Gemma-4-E4B on 5088 MB VRAM reaching 54.4 tokens/sec with Q4_K_M.", {"node": "Server-K7", "vram_mb": 5088, "tps": 54.4}),
    ("Edge-Box-3 uses Qwen2.5-7B-Q2_K needing 2876 MB VRAM and generating 38.4 tokens/sec.", {"node": "Edge-Box-3", "vram_mb": 2876, "tps": 38.4}),
    ("Laptop-R3050 deploys Qwen2.5-1.5B using 1120 MB VRAM at 88.2 tokens/sec in Q4_K_M.", {"node": "Laptop-R3050", "vram_mb": 1120, "tps": 88.2}),
    ("Cluster-T4 benchmarks Llama-3.2-3B at 2010 MB VRAM with throughput 64.5 tokens/sec.", {"node": "Cluster-T4", "vram_mb": 2010, "tps": 64.5}),
    ("Workstation-9 loads Gemma-2-2B using 1629 MB VRAM achieving 81.7 tokens/sec speed.", {"node": "Workstation-9", "vram_mb": 1629, "tps": 81.7}),
    ("Edge-NUC-12 runs Qwen2.5-3B on 2340 MB VRAM achieving 68.4 tokens/sec throughput.", {"node": "Edge-NUC-12", "vram_mb": 2340, "tps": 68.4}),
    ("Rack-Unit-5 allocates 4563 MB VRAM for Qwen2.5-7B generating 32.7 tokens/sec.", {"node": "Rack-Unit-5", "vram_mb": 4563, "tps": 32.7}),
    ("Mini-PC-B2 uses 940 MB VRAM for Qwen2.5-0.5B delivering 178.5 tokens/sec.", {"node": "Mini-PC-B2", "vram_mb": 940, "tps": 178.5}),
    ("Dev-Host-4 runs Qwen3.5-9B with 5189 MB VRAM sustaining 28.2 tokens/sec.", {"node": "Dev-Host-4", "vram_mb": 5189, "tps": 28.2}),
    ("Compute-Pod-8 consumes 3195 MB VRAM on Qwen2.5-7B at 41.3 tokens/sec.", {"node": "Compute-Pod-8", "vram_mb": 3195, "tps": 41.3}),
    ("Inference-VM-6 utilizes 2383 MB VRAM running Llama-3.2-3B at 61.8 tokens/sec.", {"node": "Inference-VM-6", "vram_mb": 2383, "tps": 61.8}),
]

e2e_docs = []
p_idx = 0
for i, (needle, exp) in enumerate(scenarios):
    chunks, wc = [], 0
    while wc < 1100 and p_idx < len(paras):
        chunks.append(paras[p_idx]); wc += len(paras[p_idx].split()); p_idx += 1
    chunks.insert(len(chunks)//2, needle)
    e2e_docs.append({"id": i, "doc": "\n\n".join(chunks), "expected": exp})

print("=== PRE-COMPRESSING n=12 E2E DOCUMENTS IN ISOLATED SUBPROCESS (rate=0.33) ===", flush=True)
with open("/content/e2e_docs.json", "w", encoding="utf-8") as f:
    json.dump(e2e_docs, f)

comp_e_script = '''
import json, time, os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
from llmlingua import PromptCompressor
e2e_docs = json.load(open("/content/e2e_docs.json"))
comp = PromptCompressor(model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank", use_llmlingua2=True, device_map="cuda")
out = {}
for d in e2e_docs:
    t0 = time.time()
    res = comp.compress_prompt(d["doc"], rate=0.33, force_tokens=[chr(10), ".", ":", "-"])
    out[str(d["id"])] = {"text": res["compressed_prompt"], "comp_ms": round((time.time()-t0)*1000, 1)}
json.dump(out, open("/content/e2e_compressed.json", "w"))
print("Child E2E LLMLingua-2 finished cleanly!")
'''
with open("/content/run_e_comp.py", "w", encoding="utf-8") as f:
    f.write(comp_e_script)
subprocess.run("python3 /content/run_e_comp.py", shell=True, check=True)
comp_docs = {int(k): v for k, v in json.load(open("/content/e2e_compressed.json")).items()}

def wait_server(proc, port=18084, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None: return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200: return True
        except Exception:
            time.sleep(0.6)
    return False

def eval_json_extract(text, exp):
    cleaned = text.strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
        if m: cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        node_ok = str(obj.get("node", "")).strip().lower() == exp["node"].lower()
        vram_ok = abs(float(obj.get("vram_mb", -1)) - exp["vram_mb"]) < 1.0
        tps_ok = abs(float(obj.get("tps", -1)) - exp["tps"]) < 0.5
        return True, bool(node_ok and vram_ok and tps_ok)
    except Exception:
        return False, False

guard = 'Return ONLY raw valid JSON with no markdown fences: {"node": string, "vram_mb": int, "tps": float}.'
configs = [
    ("1_Baseline_7B_Q4_KVf16_Raw", "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", 99, "f16", "off", False, "Answer the user request."),
    ("2_Balanced_8GB_7B_Q4_KVq8_Guard", "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", 99, "q8_0", "on", False, guard),
    ("3_Balanced_8GB_7B_Q4_KVq8_Lingua3x_Guard", "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", 99, "q8_0", "on", True, guard),
    ("4_Compact_7B_Q2_KVq4_Guard", "/content/models/Qwen2.5-7B-Instruct-Q2_K.gguf", 99, "q4_0", "on", False, guard),
    ("5_Compact_7B_Q2_KVf16_Guard", "/content/models/Qwen2.5-7B-Instruct-Q2_K.gguf", 99, "f16", "on", False, guard),
    ("6_Compact_7B_Q2_KVf16_Lingua3x_Guard", "/content/models/Qwen2.5-7B-Instruct-Q2_K.gguf", 99, "f16", "on", True, guard),
    ("7_MicroEdge_3GB_Qwen3B_Q4_KVq4_Guard", "/content/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf", 99, "q4_0", "on", False, guard),
    ("8_MicroEdge_3GB_Llama3B_Q4_KVq4_Guard", "/content/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf", 99, "q4_0", "on", False, guard),
    ("9_2026_8GB_Qwen9B_Q4_KVq4_NoThink_Guard", "/content/models/Qwen3.5-9B-Q4_K_M.gguf", 99, "q4_0", "on", False, guard),
    ("10_AntiPattern_3GB_Offload_7B_Q4_ngl16", "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", 16, "f16", "off", False, "Answer the user request."),
]

urls = {
    "/content/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "/content/models/Qwen2.5-7B-Instruct-Q2_K.gguf": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q2_K.gguf",
    "/content/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf": "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    "/content/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf": "https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "/content/models/Qwen3.5-9B-Q4_K_M.gguf": "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
}
for mp, mu in urls.items():
    ensure_model(mp, mu)

e2e_results = []
print("=== RUNNING EXPANDED SERIES E (n=12 DOCUMENTS x 10 PROFILES) ===", flush=True)
for cfg_name, mpath, ngl, kv, fa, use_comp, sys_p in configs:
    if not os.path.exists(mpath): continue
    is_think = ("Qwen3.5" in mpath or "Gemma-4" in mpath)
    extra_cli = " --reasoning-budget 0" if is_think else ""
    srv = subprocess.Popen(
        f"{bin_dir}/llama-server -m '{mpath}' -ngl {ngl} -c 4096 -ctk {kv} -ctv {kv} -fa {fa} -np 1 --port 18084{extra_cli}",
        shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, preexec_fn=os.setsid
    )
    try:
        if wait_server(srv, 18084, 90):
            vram_mib = int(subprocess.getoutput("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").strip().splitlines()[0])
            ttfts, comp_ms_list, infer_ms_list, total_ms_list, gen_tps, json_ok_list, exact_ok_list, p_toks = [], [], [], [], [], [], [], []
            for d in e2e_docs:
                ctx_txt = comp_docs[d["id"]]["text"] if use_comp else d["doc"]
                c_ms = comp_docs[d["id"]]["comp_ms"] if use_comp else 0.0
                u_prompt = f"Text:\n{ctx_txt}\n\nExtract the benchmark node metrics (node, vram_mb, tps) as JSON: {{\"node\": string, \"vram_mb\": int, \"tps\": float}}."
                body = {"messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": u_prompt}], "temperature": 0.0, "max_tokens": 96, "seed": 42}
                if is_think: body["chat_template_kwargs"] = {"enable_thinking": False}
                req = urllib.request.Request("http://127.0.0.1:18084/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=180) as r:
                    res = json.loads(r.read().decode("utf-8"))
                wall_ms = (time.time() - t0) * 1000.0
                ans = res["choices"][0]["message"]["content"]
                tim = res.get("timings", {})
                usg = res.get("usage", {})
                j_ok, e_ok = eval_json_extract(ans, d["expected"])
                json_ok_list.append(1 if j_ok else 0); exact_ok_list.append(1 if e_ok else 0)
                ttfts.append(tim.get("prompt_ms", 0)); comp_ms_list.append(c_ms); infer_ms_list.append(wall_ms); total_ms_list.append(wall_ms + c_ms)
                p_toks.append(usg.get("prompt_tokens", 0))
                if tim.get("predicted_per_second"): gen_tps.append(tim["predicted_per_second"])

            rec = {
                "profile": cfg_name, "n_docs": len(e2e_docs), "vram_used_mib": vram_mib,
                "avg_prompt_tokens": round(float(np.mean(p_toks)), 1),
                "avg_comp_ms": round(float(np.mean(comp_ms_list)), 1),
                "avg_ttft_ms": round(float(np.mean(ttfts)), 1),
                "avg_infer_ms": round(float(np.mean(infer_ms_list)), 1),
                "avg_e2e_ms": round(float(np.mean(total_ms_list)), 1),
                "avg_gen_tps": round(float(np.mean(gen_tps)), 2) if gen_tps else None,
                "json_valid_rate": round(float(np.mean(json_ok_list)), 3),
                "exact_match_rate": round(float(np.mean(exact_ok_list)), 3),
                "exact_match_count": f"{sum(exact_ok_list)}/{len(exact_ok_list)}",
            }
            print("  E2E row:", rec, flush=True)
            e2e_results.append(rec)
    finally:
        try: os.killpg(os.getpgid(srv.pid), signal.SIGTERM); srv.wait(timeout=5)
        except Exception: os.system("pkill -9 llama-server || true")
        time.sleep(0.8)

with open("/content/results/series_e_done.json", "w", encoding="utf-8") as f:
    json.dump(e2e_results, f, ensure_ascii=False)
print("<<<E_WORKER_DONE>>>", flush=True)
"""

launch_code = f"""
import os, subprocess
script_src = {repr(worker_script)}
with open("/content/run_e_daemon.py", "w", encoding="utf-8") as f:
    f.write(script_src)
os.system("pkill -9 -f run_e_daemon.py || true")
os.system("rm -f /content/results/series_e_done.json /content/e_daemon.log")
subprocess.Popen("nohup python3 -u /content/run_e_daemon.py > /content/e_daemon.log 2>&1 &", shell=True, preexec_fn=os.setsid)
print("LAUNCHED_E_DAEMON", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(launch_code)
print("Launched E daemon job:", jid, flush=True)
print(wait_for_job(jid, timeout_seconds=90, stall_timeout_seconds=60), flush=True)

done_json = None
for poll_i in range(60):
    time.sleep(25)
    probe_code = """
import os, subprocess
alive = subprocess.getoutput("pgrep -f '[r]un_e_daemon.py'")
done_exists = os.path.exists("/content/results/series_e_done.json")
tail = ""
if os.path.exists("/content/e_daemon.log"):
    lines = open("/content/e_daemon.log", encoding="utf-8", errors="ignore").read().splitlines()
    tail = "\\n".join(lines[-8:])
print(f"E_POLL_ALIVE={bool(alive.strip())} DONE_FILE={done_exists}", flush=True)
print(tail, flush=True)
if done_exists:
    print("===JSON_E_UNI_START===", flush=True)
    print(open("/content/results/series_e_done.json", encoding="utf-8").read(), flush=True)
    print("===JSON_E_UNI_END===", flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""
    p_jid = submit_code(probe_code)
    p_out = wait_for_job(p_jid, timeout_seconds=60, stall_timeout_seconds=45)
    if "===JSON_E_UNI_START===" in p_out and "===JSON_E_UNI_END===" in p_out:
        s_i = p_out.find("===JSON_E_UNI_START===") + len("===JSON_E_UNI_START===")
        e_i = p_out.find("===JSON_E_UNI_END===")
        done_json = json.loads(p_out[s_i:e_i].strip())
        with open("research_data/colab_series_e_unified_raw.txt", "w", encoding="utf-8") as f:
            f.write(p_out)
        break
    if "E_POLL_ALIVE=False" in p_out and "DONE_FILE=False" in p_out:
        print("E DAEMON STOPPED WITHOUT JSON! Tail:", p_out[-600:], flush=True)
        break

if done_json:
    with open("research_data/series_e_results.json", "w", encoding="utf-8") as f:
        json.dump(done_json, f, indent=2, ensure_ascii=False)
    print(f"SUCCESS: Saved expanded Series E results ({len(done_json)} profiles)!")
else:
    print("WARNING: Series E daemon did not return JSON!")
