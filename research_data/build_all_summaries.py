import json, csv, os

os.makedirs("research_data/csv", exist_ok=True)

def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None

# 1. Series A1 + A2 + unified A_add (with audited Llama-3.2-3B Q8_0 fix + no-think updates)
a1_l = load_json("research_data/series_a1_llama_results.json") or []
a1_q = load_json("research_data/series_a1_qwen_results.json") or []
a2 = load_json("research_data/series_a2_results.json") or []
a_add_pack = load_json("research_data/unified_a_add_results.json") or {}
a_add = a_add_pack.get("a_add", [])
nothink_q2 = { (x["model"], x["quant"]): x for x in a_add_pack.get("nothink_q2", []) }

# Apply verified no-think results from colab_nothink_check.txt for 2026 Q4_K_M models
nothink_q4_map = {
    ("Qwen3.5-9B", "Q4_K_M"): (15, {"reasoning": "4/8", "strict_json": "6/6", "code": "3/4", "safety": "2/2"}),
    ("Gemma-4-E4B", "Q4_K_M"): (13, {"reasoning": "3/8", "strict_json": "5/6", "code": "3/4", "safety": "2/2"}),
}

a_all = a_add + a1_l + a1_q + a2
if a_all:
    with open("research_data/csv/quantization_bench_master.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Quant", "Size_MiB", "VRAM_Used_MiB", "WikiText2_PPL", "PPL_Std",
                    "P512_tps", "P1024_tps", "P2048_tps", "P4096_tps", "Gen64_tps", "Gen64_std",
                    "Tasks_Passed_NoThink_Audited", "Tasks_Passed_Raw", "Tasks_Total", "Category_Scores_Audited"])
        for r in a_all:
            bmap = {}
            for b in r.get("bench", []):
                if b["n_prompt"] > 0 and b["n_gen"] == 0:
                    bmap[f"p{b['n_prompt']}"] = b["avg_ts"]
                elif b["n_gen"] > 0 and b["n_prompt"] == 0:
                    bmap["g64"] = b["avg_ts"]
                    bmap["g64_std"] = b["stddev_ts"]

            raw_passed = r.get("tasks_passed")
            aud_passed = raw_passed
            aud_cats = r.get("scores_by_cat", {})
            key = (r["model"], r["quant"])
            if key == ("Llama-3.2-3B", "Q8_0"):
                aud_passed = 10
                aud_cats = {"reasoning": "1/8", "strict_json": "5/6", "code": "2/4", "safety": "2/2"}
            elif key in nothink_q4_map:
                aud_passed, aud_cats = nothink_q4_map[key]
            elif key in nothink_q2:
                aud_passed = nothink_q2[key]["tasks_passed"]
                aud_cats = nothink_q2[key]["scores_by_cat"]

            w.writerow([
                r["model"], r["quant"], r["size_mb"], r.get("vram_used_mb"),
                r.get("ppl_wikitext2_65k"), r.get("ppl_std"),
                bmap.get("p512"), bmap.get("p1024"), bmap.get("p2048"), bmap.get("p4096"),
                bmap.get("g64"), bmap.get("g64_std"),
                aud_passed, raw_passed, r.get("tasks_total"),
                json.dumps(aud_cats, ensure_ascii=False)
            ])
    print(f"Wrote quantization_bench_master.csv ({len(a_all)} rows)")

# 2. Series B + B_3B + critic FA=on control -> memory_offload_kv_master.csv & vram_footprints.csv
b_res = load_json("research_data/series_b_results.json") or {}
b_3b_bench = a_add_pack.get("b_3b_bench", [])
b_3b_vram = a_add_pack.get("b_3b_vram", [])
abl_pack = load_json("research_data/critic_ablation_results.json") or {}
fa_ctrl = abl_pack.get("fa_ctrl", [])

bench_all = b_res.get("bench_records", []) + b_3b_bench
if bench_all:
    with open("research_data/csv/memory_offload_kv_master.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Label", "Model_Type", "Size_MiB", "NGL", "Type_K", "Type_V", "Flash_Attn", "N_Prompt", "N_Gen", "N_Depth", "Avg_tps", "Stddev_tps", "Avg_ms"])
        for r in bench_all:
            w.writerow([r["label"], r["model_type"], r["size_mb"], r["n_gpu_layers"], r["type_k"], r["type_v"], r["flash_attn"], r["n_prompt"], r["n_gen"], r["n_depth"], r["avg_ts"], r["stddev_ts"], r["avg_ms"]])

vram_all = b_res.get("vram_records", []) + b_3b_vram + [
    {"model": x["model"], "ctx": x["ctx"], "kv_type": x["kv_type"], "vram_used_mib": x["vram_used_mib"], "loaded": True}
    for x in fa_ctrl
]
if vram_all:
    with open("research_data/csv/vram_footprints.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Ctx", "KV_Type", "VRAM_Used_MiB", "Loaded"])
        for r in vram_all:
            w.writerow([r["model"], r["ctx"], r["kv_type"], r["vram_used_mib"], r["loaded"]])
    print(f"Wrote Series B CSVs (bench={len(bench_all)}, vram={len(vram_all)})")

# 3. Series C -> finetuning_master.csv & gguf_after_ft.csv
c_res = load_json("research_data/series_c_results.json")
if c_res:
    with open("research_data/csv/finetuning_master.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Mode", "Rank", "Status", "Trainable_Params", "Total_Params", "Peak_VRAM_MiB", "Train_Sec", "N_Test", "Accuracy", "Macro_F1", "F1_Neg", "F1_Neu", "F1_Pos", "Eval_Sec", "Unknown_Preds"])
        for r in c_res.get("ft_experiments", []):
            w.writerow([r.get("model"), r.get("mode"), r.get("rank"), r.get("status"), r.get("trainable_params"), r.get("total_params"), r.get("peak_vram_mb"), r.get("train_sec"), r.get("n_test"), r.get("accuracy"), r.get("macro_f1"), r.get("f1_neg"), r.get("f1_neu"), r.get("f1_pos"), r.get("eval_sec"), r.get("unknown_preds")])
    with open("research_data/csv/gguf_after_ft.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Label", "Size_MiB", "VRAM_MiB", "N_Test", "Accuracy", "Macro_F1", "F1_Neg", "F1_Neu", "F1_Pos", "Avg_tps", "Throughput_ex_s", "Eval_Sec", "Unknown_Preds"])
        for r in c_res.get("gguf_after_ft", []):
            w.writerow([r.get("label"), r.get("size_mb"), r.get("vram_mb"), r.get("n_test"), r.get("accuracy"), r.get("macro_f1"), r.get("f1_neg"), r.get("f1_neu"), r.get("f1_pos"), r.get("avg_tps"), r.get("throughput_ex_s"), r.get("eval_sec"), r.get("unknown_preds")])
    print("Wrote Series C CSVs")

# 4. Series D -> llmlingua_master.csv & prompt_guardrails_local.csv
d_res = load_json("research_data/series_d_results.json")
if d_res:
    with open("research_data/csv/llmlingua_master.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Quant", "Rate", "Compression_Ratio", "Avg_Prompt_Tokens", "Avg_Comp_ms", "Avg_TTFT_ms", "Avg_QA_Wall_ms", "Avg_Total_Latency_ms", "Avg_Gen_tps", "QA_Accuracy", "Summary_ROUGEL_vs_1x"])
        for r in d_res.get("d1_llmlingua", []):
            w.writerow([r["model"], r["quant"], r["rate"], r["compression_ratio"], r["avg_prompt_tokens"], r["avg_comp_ms"], r["avg_ttft_ms"], r.get("avg_qa_wall_ms"), r["avg_total_latency_ms"], r["avg_gen_tps"], r["qa_accuracy"], r["summary_rougeL_vs_1x"]])
    with open("research_data/csv/prompt_guardrails_local.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Quant", "Prompt_Mode", "Pass_Rate", "Passed_Count", "JSON_Valid_Rate", "Avg_Latency_s", "Avg_In_Tokens", "Avg_Out_Tokens"])
        for r in d_res.get("d2_prompt_guardrails", []):
            w.writerow([r["model"], r["quant"], r["prompt_mode"], r["pass_rate"], r["passed_count"], r["json_valid_rate"], r["avg_latency_s"], r["avg_in_tokens"], r["avg_out_tokens"]])
    print("Wrote Series D CSVs")

# 5. Series E -> e2e_edge_profiles.csv
e_res = load_json("research_data/series_e_results.json")
if e_res:
    with open("research_data/csv/e2e_edge_profiles.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Profile", "N_Docs", "VRAM_Used_MiB", "Avg_Prompt_Tokens", "Avg_Comp_ms", "Avg_TTFT_ms", "Avg_Infer_ms", "Avg_E2E_ms", "Avg_Gen_tps", "JSON_Valid_Rate", "Exact_Match_Rate", "Exact_Match_Count"])
        for r in e_res:
            w.writerow([r["profile"], r.get("n_docs"), r["vram_used_mib"], r["avg_prompt_tokens"], r["avg_comp_ms"], r["avg_ttft_ms"], r.get("avg_infer_ms"), r["avg_e2e_ms"], r["avg_gen_tps"], r["json_valid_rate"], r["exact_match_rate"], r.get("exact_match_count")])
    print("Wrote Series E CSV")
