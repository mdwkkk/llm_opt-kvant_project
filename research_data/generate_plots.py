import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("research_data/figures", exist_ok=True)
if os.path.exists("research_data/figures/fig4_mikhail_54_and_local_d2.png"):
    os.remove("research_data/figures/fig4_mikhail_54_and_local_d2.png")

plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.28


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(p):
    with open(p, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------
# FIG 1: WikiText-2 Perplexity & Throughput across Unified Quantization Ladder
# ------------------------------------------------------------------
q_rows = load_csv("research_data/csv/quantization_bench_master.csv")

bpw_map = {
    "Q8_0": 8.5, "Q6_K": 6.56, "Q4_K_M": 4.85,
    "Q3_K_M": 3.91, "Q2_K": 3.05, "UD-Q2_K_XL": 2.85, "UD-IQ2_M": 2.7
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
series_cfg = [
    ("Qwen2.5-0.5B", "#7f7f7f", "P"),
    ("Qwen2.5-1.5B", "#ff7f0e", "^"),
    ("Qwen2.5-3B", "#17becf", "*"),
    ("Qwen2.5-7B", "#1f77b4", "o"),
    ("Llama-3.2-3B", "#d62728", "s"),
    ("Gemma-2-2B", "#9467bd", "v"),
    ("Qwen3.5-9B", "#2ca02c", "D"),
]

for mname, col, mk in series_cfg:
    rows = [r for r in q_rows if r["Model"] == mname and r["WikiText2_PPL"] and float(r["WikiText2_PPL"]) < 30]
    rows.sort(key=lambda x: bpw_map.get(x["Quant"], 0), reverse=True)
    if not rows:
        continue
    xs = [float(r["Size_MiB"]) / 1024.0 for r in rows]
    ys = [float(r["WikiText2_PPL"]) for r in rows]
    ax1.plot(xs, ys, marker=mk, color=col, linewidth=1.8, markersize=6.5, label=mname)
    for r in rows:
        if r["Quant"] in ("Q8_0", "Q4_K_M", "Q2_K", "UD-Q2_K_XL"):
            dx, dy = (0, 5)
            if mname == "Qwen2.5-0.5B" and r["Quant"] == "Q4_K_M":
                dx, dy = (22, 2)
            elif mname == "Qwen2.5-0.5B" and r["Quant"] == "Q8_0":
                dx, dy = (14, -10)
            elif mname == "Llama-3.2-3B" and r["Quant"] == "Q4_K_M":
                dx, dy = (10, 6)
            elif mname == "Qwen2.5-3B" and r["Quant"] == "Q8_0":
                dx, dy = (13, 3)
            elif mname == "Qwen2.5-7B" and r["Quant"] == "Q2_K":
                dx, dy = (-14, -11)
            ax1.annotate(r["Quant"], (float(r["Size_MiB"]) / 1024.0, float(r["WikiText2_PPL"])),
                         textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=6.8)

ax1.set_xlabel("GGUF Weight File Size (GiB)")
ax1.set_ylabel("WikiText-2 Perplexity (lower is better)")
ax1.set_title("A) Perplexity vs Weight File Size (excludes Gemma-4-E4B; ~65 kB slice)")
ax1.legend(fontsize=7.5, loc="upper right", ncol=2)

# Explicit non-overlapping offsets (dx, dy) for Panel B crowded clusters
offset_map = {
    ("Qwen2.5-0.5B", "Q2_K"): (4, 4),
    ("Qwen2.5-0.5B", "Q4_K_M"): (-4, -10),
    ("Qwen2.5-0.5B", "Q8_0"): (4, -6),
    ("Qwen2.5-1.5B", "Q2_K"): (5, 3),
    ("Qwen2.5-1.5B", "Q4_K_M"): (5, -4),
    ("Qwen2.5-3B", "Q2_K"): (-18, -10),
    ("Qwen2.5-3B", "Q4_K_M"): (-26, -12),
    ("Qwen2.5-3B", "Q8_0"): (6, -9),
    ("Llama-3.2-3B", "Q2_K"): (-12, 8),
    ("Llama-3.2-3B", "Q4_K_M"): (6, 7),
    ("Llama-3.2-3B", "Q8_0"): (5, 4),
    ("Gemma-2-2B", "Q4_K_M"): (-22, 10),
    ("Gemma-4-E4B", "UD-IQ2_M"): (5, -8),
    ("Gemma-4-E4B", "Q4_K_M"): (-4, 18),
    ("Qwen2.5-7B", "Q2_K"): (5, -10),
    ("Qwen2.5-7B", "Q4_K_M"): (5, 4),
    ("Qwen2.5-7B", "Q8_0"): (-6, 6),
    ("Qwen3.5-9B", "UD-Q2_K_XL"): (5, -8),
    ("Qwen3.5-9B", "Q4_K_M"): (5, 4),
}

for mname, col, mk in series_cfg + [("Gemma-4-E4B", "#8c564b", "X")]:
    rows = [r for r in q_rows if r["Model"] == mname and r["VRAM_Used_MiB"] and r["Gen64_tps"]]
    if not rows:
        continue
    xs = [float(r["VRAM_Used_MiB"]) / 1024.0 for r in rows]
    ys = [float(r["Gen64_tps"]) for r in rows]
    ax2.scatter(xs, ys, marker=mk, color=col, s=55, label=mname)
    for r in rows:
        if r["Quant"] in ("Q8_0", "Q4_K_M", "Q2_K", "UD-Q2_K_XL", "UD-IQ2_M"):
            dx, dy = offset_map.get((mname, r["Quant"]), (4, 3))
            ax2.annotate(r["Quant"], (float(r["VRAM_Used_MiB"]) / 1024.0, float(r["Gen64_tps"])),
                         textcoords="offset points", xytext=(dx, dy), fontsize=6.4,
                         arrowprops=dict(arrowstyle="-", lw=0.45, color="#888888") if abs(dx) > 10 or abs(dy) > 7 else None)

ax2.axvline(3.0, color="#666666", linestyle="--", linewidth=1.2, label="3 GiB VRAM (T4)")
ax2.axvline(4.0, color="#999999", linestyle=":", linewidth=1.2, label="4 GiB VRAM (T4)")
ax2.set_xlabel("Measured Resident GPU VRAM (GiB)")
ax2.set_ylabel("Decode Speed (tok/s, Tesla T4)")
ax2.set_title("B) Decode Throughput vs Resident VRAM")
ax2.legend(fontsize=7.5, loc="upper right", ncol=2)

fig.tight_layout()
fig.savefig("research_data/figures/fig1_ppl_vs_bpw_scaling.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 2: Partial GPU Offloading Cliff (-ngl sweep)
# ------------------------------------------------------------------
b_bench = load_csv("research_data/csv/memory_offload_kv_master.csv")
off_rows = [r for r in b_bench if r["Label"].startswith("offload_ngl_")]
ngls = sorted(list({int(r["NGL"]) for r in off_rows}))
p512_vals = [next(float(r["Avg_tps"]) for r in off_rows if int(r["NGL"]) == n and int(r["N_Prompt"]) == 512) for n in ngls]
g64_vals = [next(float(r["Avg_tps"]) for r in off_rows if int(r["NGL"]) == n and int(r["N_Gen"]) == 64) for n in ngls]

fig, ax1 = plt.subplots(figsize=(8.8, 4.8))
x = np.arange(len(ngls))
labels = [f"-ngl {n}\n({'CPU' if n==0 else ('Full GPU' if n==99 else f'{n}/28 GPU')})" for n in ngls]
bars1 = ax1.bar(x - 0.18, g64_vals, width=0.35, color="#d62728", label="Decode Speed g64 (tok/s)")
ax1.set_ylabel("Decode Speed (tok/s)", color="#d62728")
ax1.tick_params(axis="y", labelcolor="#d62728")
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
for b in bars1:
    h = b.get_height()
    ax1.annotate(f"{h:.2f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#b01e1e")

ax2 = ax1.twinx()
bars2 = ax2.bar(x + 0.18, p512_vals, width=0.35, color="#1f77b4", alpha=0.82, label="Prompt Prefill p512 (tok/s)")
ax2.set_ylabel("Prompt Prefill Speed (tok/s)", color="#1f77b4")
ax2.tick_params(axis="y", labelcolor="#1f77b4")
ax2.grid(False)
for b in bars2:
    h = b.get_height()
    ax2.annotate(f"{h:.0f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color="#1f77b4")

ax1.set_title("Partial GPU Offloading Cliff: Qwen2.5-7B Q4_K_M (-ngl sweep; llama-bench Flash_Attn = -1 auto)\n6/28 layers on CPU (-ngl 22): g64 drops 33.29 -> 5.57 tok/s")
lines1, l1 = ax1.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, l1 + l2, loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig("research_data/figures/fig2_ngl_offloading_cliff.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 3: KV-Cache Real VRAM Scaling & Depth Throughput (includes Qwen2.5-3B)
# ------------------------------------------------------------------
vram_rows = [v for v in load_csv("research_data/csv/vram_footprints.csv") if v["VRAM_Used_MiB"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

for mlabel, col in [
    ("Qwen2.5-3B-Q4_K_M", "#17becf"),
    ("Llama-3.2-3B-Q4_K_M", "#d62728"),
    ("Qwen2.5-7B-Q4_K_M", "#1f77b4"),
    ("Qwen3.5-9B-Q4_K_M", "#2ca02c"),
]:
    for kv, ls, mk in [("f16", "-", "o"), ("q4_0", "--", "s")]:
        sub = sorted([v for v in vram_rows if v["Model"] == mlabel and v["KV_Type"] == kv], key=lambda z: int(z["Ctx"]))
        if sub:
            ax1.plot([int(s["Ctx"]) for s in sub], [float(s["VRAM_Used_MiB"])/1024.0 for s in sub],
                     linestyle=ls, marker=mk, color=col, linewidth=1.7, label=f"{mlabel.replace('-Q4_K_M','')} KV={kv}")

ax1.axhline(3.0, color="#666666", linestyle=":", linewidth=1.1)
ax1.axhline(5.0, color="#999999", linestyle=":", linewidth=1.1)
ax1.set_xticks([2048, 4096, 8192])
ax1.set_xlabel("Context Window (-c)")
ax1.set_ylabel("Resident GPU VRAM (GiB)")
ax1.set_title("A) Resident VRAM vs Context Length (f16 vs q4_0 KV)")
ax1.legend(fontsize=7.2, loc="center right", ncol=2)

kv_targets = [
    ("Qwen2.5-3B FA=0 f16", "kv_Qwen2.5-3B-Q4_K_M_f16_fa0", "#17becf", "--", "x"),
    ("Qwen2.5-3B FA=1 f16", "kv_Qwen2.5-3B-Q4_K_M_f16_fa1", "#17becf", "-", "o"),
    ("Llama-3.2-3B FA=1 f16", "kv_Llama-3.2-3B-Q4_K_M_f16_fa1", "#d62728", "-", "s"),
    ("Qwen2.5-7B FA=0 f16", "kv_Qwen2.5-7B-Q4_K_M_f16_fa0", "#1f77b4", "--", "x"),
    ("Qwen2.5-7B FA=1 f16", "kv_Qwen2.5-7B-Q4_K_M_f16_fa1", "#1f77b4", "-", "o"),
    ("Qwen3.5-9B FA=1 q4_0", "kv_Qwen3.5-9B-Q4_K_M_q4_0_fa1", "#2ca02c", "-", "D"),
]
for name, lbl, col, ls, mk in kv_targets:
    sub = sorted([r for r in b_bench if r["Label"] == lbl], key=lambda z: int(z["N_Depth"]))
    if sub:
        ax2.plot([int(s["N_Depth"]) for s in sub], [float(s["Avg_tps"]) for s in sub],
                 linestyle=ls, marker=mk, color=col, linewidth=1.8, label=name)

ax2.set_xticks([0, 2048, 4096])
ax2.set_xlabel("Pre-filled KV Context Depth (-d)")
ax2.set_ylabel("Decode Speed (tok/s)")
ax2.set_ylim(20, 95)
ax2.set_title("B) Decode Throughput at Populated Depth (6 Selected Combinations)")
ax2.legend(fontsize=7.3, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig("research_data/figures/fig3_kv_cache_vram_and_depth.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 4: Local Quantized Prompt & Guardrail Matrix (Series D2, 40 configs)
# ------------------------------------------------------------------
d2 = load_csv("research_data/csv/prompt_guardrails_local.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

mode_labels = {
    "ID1_direct": ("Direct", "#1f77b4", "o"),
    "ID20_concise": ("Concise", "#2ca02c", "^"),
    "ID15_consistency": ("Self-Check", "#ff7f0e", "s"),
    "ID18_strict_guard": ("Strict Guard", "#9467bd", "D"),
    "ID50_twopass_review": ("Two-Pass", "#d62728", "X"),
}

for md, (mshort, col, mk) in mode_labels.items():
    sub = [r for r in d2 if r["Prompt_Mode"] == md]
    ax1.scatter([float(r["Avg_Latency_s"]) for r in sub], [float(r["Pass_Rate"]) * 100 for r in sub],
                color=col, marker=mk, s=68, alpha=0.88, label=mshort)
    for r in sub:
        m_str = r["Model"]
        if "Qwen2.5-7B" in m_str:
            mtag = "Q7B"
        elif "Qwen2.5-3B" in m_str:
            mtag = "Q3B"
        elif "Qwen2.5-1.5B" in m_str:
            mtag = "Q1.5B"
        else:
            mtag = "L3B"
        tag = f"{mtag}-{r['Quant'].replace('_K_M','').replace('_0','')}"
        if float(r["Pass_Rate"]) >= 0.70 or (float(r["Pass_Rate"]) <= 0.35):
            ax1.annotate(tag, (float(r["Avg_Latency_s"]), float(r["Pass_Rate"]) * 100),
                         textcoords="offset points", xytext=(4, 3), fontsize=6.5)

ax1.set_xlabel("Mean Request Latency (s)")
ax1.set_ylabel("Objective Task Pass Rate (%)")
ax1.set_xlim(0.1, 8.4)
ax1.set_ylim(25, 102)
ax1.set_title("A) Task Pass Rate vs Mean Request Latency (40 Configs)")
ax1.legend(fontsize=8, loc="lower right")

modes = ["ID1_direct", "ID20_concise", "ID15_consistency", "ID18_strict_guard", "ID50_twopass_review"]
mode_short = ["Direct", "Concise", "Self-Check", "Strict Guard", "Two-Pass"]
x = np.arange(len(modes))
w = 0.095
models_d2 = [
    ("Qwen2.5-1.5B", "Q4_K_M", "#bcbd22"),
    ("Qwen2.5-3B", "Q4_K_M", "#9467bd"),
    ("Qwen2.5-3B", "Q2_K", "#c5b0d5"),
    ("Llama-3.2-3B", "Q8_0", "#ff9896"),
    ("Llama-3.2-3B", "Q4_K_M", "#d62728"),
    ("Llama-3.2-3B", "Q2_K", "#8c564b"),
    ("Qwen2.5-7B", "Q4_K_M", "#1f77b4"),
    ("Qwen2.5-7B", "Q2_K", "#17becf"),
]
for idx, (mn, qn, col) in enumerate(models_d2):
    vals = []
    for md in modes:
        match = [r for r in d2 if r["Model"] == mn and r["Quant"] == qn and r["Prompt_Mode"] == md]
        vals.append(float(match[0]["Pass_Rate"]) * 100 if match else 0.0)
    short_m = mn.replace("Qwen2.5-", "Q").replace("Llama-3.2-", "L")
    ax2.bar(x + (idx - 3.5) * w, vals, width=w, color=col, label=f"{short_m} {qn}")

ax2.set_xticks(x)
ax2.set_xticklabels(mode_short, fontsize=8.5)
ax2.set_ylabel("Objective Task Pass Rate (%)")
ax2.set_ylim(0, 118)
ax2.set_title("B) Prompt Guardrail Strategy x Model & Quantization")
ax2.legend(fontsize=7.0, ncol=4, loc="upper center")
fig.tight_layout()
fig.savefig("research_data/figures/fig4_prompt_guardrails_local_d2.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 5: Series E End-to-End Edge Deployment Profiles (10 profiles, n=12)
# ------------------------------------------------------------------
e_rows = load_csv("research_data/csv/e2e_edge_profiles.csv")
fig, ax1 = plt.subplots(figsize=(13.8, 5.4))
short_map = {
    "1_Baseline_7B_Q4_KVf16_Raw": "1. Baseline\n7B Q4\nKV f16",
    "2_Balanced_8GB_7B_Q4_KVq8_Guard": "2. Balanced\n7B Q4\nKV q8",
    "3_Balanced_8GB_7B_Q4_KVq8_Lingua3x_Guard": "3. Bal+Ling\n7B Q4\nKV q8 + 3x",
    "4_Compact_7B_Q2_KVq4_Guard": "4. Compact\n7B Q2\nKV q4",
    "5_Compact_7B_Q2_KVf16_Guard": "5. Compact\n7B Q2\nKV f16",
    "6_Compact_7B_Q2_KVf16_Lingua3x_Guard": "6. Cmp+Ling\n7B Q2\nKV f16 + 3x",
    "7_MicroEdge_3GB_Qwen3B_Q4_KVq4_Guard": "7. Micro\nQwen-3B\nKV q4",
    "8_MicroEdge_3GB_Llama3B_Q4_KVq4_Guard": "8. Micro\nLlama-3B\nKV q4",
    "9_2026_8GB_Qwen9B_Q4_KVq4_NoThink_Guard": "9. 2026 8GB\nQwen-9B\nNoThink",
    "10_AntiPattern_3GB_Offload_7B_Q4_ngl16": "10. Anti\n7B Q4\n-ngl 16",
}
profs = [short_map.get(r["Profile"], r["Profile"]) for r in e_rows]
e2e_s = [float(r["Avg_E2E_ms"]) / 1000.0 for r in e_rows]
acc = [float(r["Exact_Match_Rate"]) * 100 for r in e_rows]
vram = [float(r["VRAM_Used_MiB"]) / 1024.0 for r in e_rows]

x = np.arange(len(profs))
b1 = ax1.bar(x - 0.19, acc, width=0.37, color="#2ca02c", label="Exact-Match Rate (3 Fields, %)")
ax1.set_ylabel("Exact-Match Rate (%)", color="#2ca02c")
ax1.set_ylim(0, 118)
ax1.set_xticks(x)
ax1.set_xticklabels([f"{p}\n({v:.2f} GiB)" for p, v in zip(profs, vram)], fontsize=7.6)
for b in b1:
    h = b.get_height()
    ax1.annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.4, fontweight="bold", color="#1e7b1e")

ax2 = ax1.twinx()
b2 = ax2.bar(x + 0.19, e2e_s, width=0.37, color="#ff7f0e", alpha=0.85, label="Mean E2E Latency (s)")
ax2.set_ylabel("Mean E2E Request Latency (s)", color="#cc5500")
ax2.set_ylim(0, 24.5)
ax2.grid(False)
for b in b2:
    h = b.get_height()
    ax2.annotate(f"{h:.2f}s", (b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.3, color="#cc5500")

ax1.set_title("Series E: End-to-End Edge Deployment Profiles (~1,567-Token Structured Extraction, n=12)")
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig("research_data/figures/fig5_e2e_edge_profiles.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 6: Series C Fine-Tuning Scaling (0.5B->3B) & GGUF PTQ Bridge (test=2,211)
# ------------------------------------------------------------------
ft_rows = load_csv("research_data/csv/finetuning_master.csv")
gg_rows = load_csv("research_data/csv/gguf_after_ft.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

ft_order = [
    ("0.5B\nZero-shot", "Qwen2.5-0.5B-Instruct", "zero_shot", "#999999"),
    ("0.5B\nFull FP16\n(NaN)", "Qwen2.5-0.5B-Instruct", "full_ft", "#d62728"),
    ("0.5B\nFull FP32", "Qwen2.5-0.5B-Instruct", "full_ft_fp32", "#ff7f0e"),
    ("0.5B\nLoRA r=8", "Qwen2.5-0.5B-Instruct", "lora", "#1f77b4"),
    ("1.5B\nZero-shot", "Qwen2.5-1.5B-Instruct", "zero_shot", "#999999"),
    ("1.5B\nQLoRA r=8", "Qwen2.5-1.5B-Instruct", "qlora", "#2ca02c"),
    ("3B\nZero-shot", "Qwen2.5-3B-Instruct", "zero_shot", "#999999"),
    ("3B\nFull FP16\n(OOM)", "Qwen2.5-3B-Instruct", "full_ft", "#d62728"),
    ("3B\nQLoRA r=8", "Qwen2.5-3B-Instruct", "qlora", "#17becf"),
]
x1 = np.arange(len(ft_order))
mf1_vals, vram_vals, cols1 = [], [], []
for _, mdl, mode, col in ft_order:
    match = [r for r in ft_rows if r["Model"] == mdl and r["Mode"] == mode][0]
    mf1_vals.append(float(match["Macro_F1"]) * 100 if match["Macro_F1"] else 0.0)
    vram_vals.append(float(match["Peak_VRAM_MiB"]) / 1024.0)
    cols1.append(col)

bars_f1 = ax1.bar(x1 - 0.18, mf1_vals, width=0.35, color=cols1, label="Test Macro-F1 (%)")
ax1.set_ylabel("RuSentiTweet Macro-F1 (%, n=2,211)")
ax1.set_ylim(0, 95)
ax1.set_xticks(x1)
ax1.set_xticklabels([it[0] for it in ft_order], fontsize=7.5)
for b, (_, mdl, mode, _) in zip(bars_f1, ft_order):
    h = b.get_height()
    lbl = "NaN" if (mdl.endswith("0.5B-Instruct") and mode == "full_ft") else ("OOM" if mode == "full_ft" and "3B" in mdl else f"{h:.1f}")
    ax1.annotate(lbl, (b.get_x() + b.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.2, fontweight="bold")

ax1_v = ax1.twinx()
bars_vr = ax1_v.bar(x1 + 0.18, vram_vals, width=0.35, color="#bbbbbb", alpha=0.65, edgecolor="#555555", label="Peak VRAM (GiB)")
ax1_v.set_ylabel("Peak Training/Eval VRAM (GiB)", color="#555555")
ax1_v.set_ylim(0, 16.5)
ax1_v.grid(False)
for b in bars_vr:
    h = b.get_height()
    ax1_v.annotate(f"{h:.1f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.8, color="#444444")

ax1.set_title("A) Fine-Tuning Method x Model Scale (train=7,957, test=2,211)")
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax1_v.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8)

gg_labels = [
    ("0.5B LoRA\nF16", "Qwen2.5-0.5B-LoRA_F16", "#1f77b4"),
    ("0.5B LoRA\nQ8_0", "Qwen2.5-0.5B-LoRA_Q8_0", "#1f77b4"),
    ("0.5B LoRA\nQ4_K_M", "Qwen2.5-0.5B-LoRA_Q4_K_M", "#1f77b4"),
    ("0.5B LoRA\nQ3_K_M", "Qwen2.5-0.5B-LoRA_Q3_K_M", "#1f77b4"),
    ("0.5B LoRA\nQ2_K", "Qwen2.5-0.5B-LoRA_Q2_K", "#1f77b4"),
    ("1.5B QLoRA\nQ4_K_M", "Qwen2.5-1.5B-QLoRA_Q4_K_M", "#2ca02c"),
    ("1.5B QLoRA\nQ2_K", "Qwen2.5-1.5B-QLoRA_Q2_K", "#d62728"),
    ("3B QLoRA\nQ4_K_M", "Qwen2.5-3B-QLoRA_Q4_K_M", "#17becf"),
    ("3B QLoRA\nQ2_K", "Qwen2.5-3B-QLoRA_Q2_K", "#d62728"),
]
x2 = np.arange(len(gg_labels))
gg_mf1 = [float(next(r for r in gg_rows if r["Label"] == lbl)["Macro_F1"]) * 100 for _, lbl, _ in gg_labels]
gg_vram = [float(next(r for r in gg_rows if r["Label"] == lbl)["VRAM_MiB"]) / 1024.0 for _, lbl, _ in gg_labels]
bars_g = ax2.bar(x2 - 0.18, gg_mf1, width=0.35, color=[c for _, _, c in gg_labels], label="GGUF Macro-F1 (%)")
ax2.set_ylabel("Deployed GGUF Macro-F1 (%, n=2,211)")
ax2.set_ylim(0, 95)
ax2.set_xticks(x2)
ax2.set_xticklabels([t for t, _, _ in gg_labels], fontsize=7.5)
for b in bars_g:
    h = b.get_height()
    ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.2, fontweight="bold")

ax2_v = ax2.twinx()
bars_gv = ax2_v.bar(x2 + 0.18, gg_vram, width=0.35, color="#bbbbbb", alpha=0.65, edgecolor="#555555", label="Runtime VRAM (GiB)")
ax2_v.set_ylabel("llama-server Resident VRAM (GiB)", color="#555555")
ax2_v.set_ylim(0, 5.0)
ax2_v.grid(False)
for b in bars_gv:
    h = b.get_height()
    ax2_v.annotate(f"{h:.2f}", (b.get_x() + b.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.6, color="#444444")

ax2.set_title("B) Post-Adaptation GGUF Macro-F1 & VRAM (test = 2,211)")
lg1, lbg1 = ax2.get_legend_handles_labels()
lg2, lbg2 = ax2_v.get_legend_handles_labels()
ax2.legend(lg1 + lg2, lbg1 + lbg2, loc="upper left", fontsize=7.8)

fig.tight_layout()
fig.savefig("research_data/figures/fig6_finetuning_scaling_and_gguf_ptq.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------
# FIG 7: Series D1 LLMLingua-2 Long-Context RAG Trade-Off (20 configs, 1.5B-7B)
# ------------------------------------------------------------------
d1_rows = load_csv("research_data/csv/llmlingua_master.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
ratios = ["1x", "2x", "4x", "8x", "16x"]
xr = np.arange(len(ratios))

d1_configs = [
    ("Qwen2.5-1.5B", "Q4_K_M", "#ff7f0e", "^", "1.5B Q4"),
    ("Qwen2.5-3B",   "Q4_K_M", "#17becf", "o", "3B Q4"),
    ("Qwen2.5-7B",   "Q4_K_M", "#1f77b4", "s", "7B Q4"),
    ("Qwen2.5-7B",   "Q2_K",   "#d62728", "D", "7B Q2"),
]

for mname, qname, col, mk, lbl in d1_configs:
    sub = [next(r for r in d1_rows if r["Model"] == mname and r["Quant"] == qname and r["Compression_Ratio"] == rt) for rt in ratios]
    ax1.plot(xr, [float(s["QA_Accuracy"]) * 100 for s in sub], marker=mk, color=col, linewidth=2.2, label=f"{lbl} QA Acc")
    ax1.plot(xr, [float(s["Summary_ROUGEL_vs_1x"]) * 100 for s in sub], marker=mk, linestyle="--", color=col, linewidth=1.2, alpha=0.55, label=f"{lbl} ROUGE-L")

ax1.set_xticks(xr)
ax1.set_xticklabels([f"{rt}\n({round(float(next(r for r in d1_rows if r['Model']=='Qwen2.5-1.5B' and r['Compression_Ratio']==rt)['Avg_Prompt_Tokens'])):,} tok)" for rt in ratios], fontsize=8.3)
ax1.set_ylabel("QA Accuracy / ROUGE-L vs. 1x (%)")
ax1.set_ylim(-5, 112)
ax1.set_title("A) Long-Context QA (Solid) & ROUGE-L (Dashed) across 1.5B-7B")
ax1.legend(fontsize=6.9, ncol=2, loc="upper right")

w2 = 0.20
bar_colors = [
    ("Qwen2.5-1.5B", "Q4_K_M", "#fdae6b", "#e6550d", "1.5B Q4"),
    ("Qwen2.5-3B",   "Q4_K_M", "#9ecae1", "#17becf", "3B Q4"),
    ("Qwen2.5-7B",   "Q4_K_M", "#6baed6", "#1f77b4", "7B Q4"),
    ("Qwen2.5-7B",   "Q2_K",   "#fc9272", "#d62728", "7B Q2"),
]
for idx, (mname, qname, col_comp, col_inf, lbl) in enumerate(bar_colors):
    sub = [next(r for r in d1_rows if r["Model"] == mname and r["Quant"] == qname and r["Compression_Ratio"] == rt) for rt in ratios]
    comp_s = np.array([float(s["Avg_Comp_ms"]) / 1000.0 for s in sub])
    tot_s = np.array([float(s["Avg_Total_Latency_ms"]) / 1000.0 for s in sub])
    inf_s = tot_s - comp_s
    pos = xr + (idx - 1.5) * w2
    ax2.bar(pos, inf_s, width=w2, color=col_inf, label=f"{lbl} Inf")
    ax2.bar(pos, comp_s, bottom=inf_s, width=w2, color=col_comp, hatch="//", edgecolor="#555555")
    for p, t, rt in zip(pos, tot_s, ratios):
        star = "†" if (idx >= 2 and rt == "1x") else ("*" if (idx >= 2 and rt == "2x") else "")
        lbl_str = f"{t:.1f}s{star}" if t >= 2.0 else f"{t:.2f}s{star}"
        ax2.annotate(lbl_str, (p, t), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.2, rotation=45 if t < 2.5 else 0)

ax2.set_xticks(xr)
ax2.set_xticklabels(ratios, fontsize=9)
ax2.set_xlabel("Nominal LLMLingua-2 Compression Setting (~1,825 -> 138 tokens)")
ax2.set_ylabel("Mean End-to-End Request Latency (s)")
ax2.set_ylim(0, 12.6)
ax2.set_title("B) E2E Latency (Inference + Hatched BERT; *warmup, †uncached)")
ax2.legend(fontsize=7.3, ncol=2, loc="upper right")

fig.tight_layout()
fig.savefig("research_data/figures/fig7_llmlingua_rag_tradeoff.png", dpi=300)
plt.close(fig)

print("Generated all 7 unified 300 DPI figures cleanly in research_data/figures/!")
