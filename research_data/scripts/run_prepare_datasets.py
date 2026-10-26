from colab_runner import submit_code, wait_for_job
import os

code = """
import os, subprocess, zipfile, urllib.request
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

print("=== FAST PREPARING DATASETS (NO TQDM WIDGETS) ===", flush=True)
os.makedirs("/content/data", exist_ok=True)

# 1. Direct download of WikiText-2 raw (standard llama.cpp benchmark corpus)
wt_zip = "/content/data/wikitext-2-raw-v1.zip"
wt_txt = "/content/data/wikitext2_test.txt"
if not os.path.exists(wt_txt):
    print("[1/3] Downloading official wikitext-2-raw-v1.zip...", flush=True)
    urllib.request.urlretrieve("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", wt_zip)
    with zipfile.ZipFile(wt_zip, 'r') as zf:
        zf.extractall("/content/data/")
    raw_test = "/content/data/wikitext-2-raw/wiki.test.raw"
    with open(raw_test, "r", encoding="utf-8") as fin, open(wt_txt, "w", encoding="utf-8") as fout:
        fout.write(fin.read())
    # Create a 65KB fast slice (~15-20 chunks at ctx=512) and full (~1.2MB)
    with open(wt_txt, "r", encoding="utf-8") as fin:
        data = fin.read()
    with open("/content/data/wikitext2_test_65k.txt", "w", encoding="utf-8") as fout:
        fout.write(data[:65000])
print(f"WikiText-2 test ready: {os.path.getsize(wt_txt)} bytes (65k slice ready)", flush=True)

# 2. Download RuSentiTweet from sismetanin GitHub & check files
print("[2/3] Cloning sismetanin/rusentitweet...", flush=True)
if not os.path.exists("/content/data/rusentitweet_gh"):
    subprocess.run("git clone --depth 1 https://github.com/sismetanin/rusentitweet.git /content/data/rusentitweet_gh", shell=True, check=False)
if os.path.exists("/content/data/rusentitweet_gh"):
    print("RuSentiTweet files:", os.listdir("/content/data/rusentitweet_gh"), flush=True)
    for fn in os.listdir("/content/data/rusentitweet_gh"):
        if fn.endswith(".csv"):
            p = os.path.join("/content/data/rusentitweet_gh", fn)
            with open(p, encoding="utf-8", errors="ignore") as f:
                lines = [next(f, "").strip() for _ in range(3)]
            print(f"  {fn} ({os.path.getsize(p)} B) head:", lines[:2], flush=True)

# 3. Check llama.cpp binaries
print("[3/3] llama.cpp binaries:", sorted(os.listdir("/content/llama_bin/llama-b12125")), flush=True)
print("<<<ANTIGRAVITY_JOB_DONE>>>", flush=True)
"""

jid = submit_code(code)
out = wait_for_job(jid, timeout_seconds=120, poll_interval=2)
with open("research_data/colab_datasets_check.txt", "w", encoding="utf-8") as f:
    f.write(out)
print("Done! Len:", len(out))
