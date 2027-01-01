import json
import time
from pathlib import Path
from rag.pipeline import answer_question

BENCHMARK_QUESTIONS = [
    "What were NovaCore's three main strategic priorities during FY2026?",
    "What was NovaCore's FY2026 revenue, and how did it compare with FY2025?",
    "What were the year-end 2026 targets and achieved results for European expansion, support speed, facility utilization, and product profitability?",
    "Compare NovaCore's FY2025 and FY2026 operating income and operating margin.",
    "Which region recorded the highest year-over-year revenue growth in 2026?",
    "What percentage of the Penang facility's electricity came from solar?",
    "What percentage of the Penang facility's electricity came from solar, and where is the critical quality-control point in the supply chain?",
]

K_VALUES = [3, 5, 8, 10]
NAMESPACE = "fy2026-demo-chunked"

def main():
    print("==================================================")
    print("STARTING CONTROLLED RETRIEVAL EXPERIMENT (k=3, 5, 8, 10)")
    print(f"Namespace: {NAMESPACE}")
    print(f"Total benchmark questions: {len(BENCHMARK_QUESTIONS)}")
    print("==================================================")

    answers_log = {}

    for k in K_VALUES:
        metrics_filename = f"rag_metrics_chunked_k{k}.jsonl"
        metrics_file = Path(__file__).parent / metrics_filename
        if metrics_file.exists():
            metrics_file.unlink() # ensure clean fresh run

        answers_log[k] = {}
        print(f"\n>>> Running Benchmark for k={k} -> {metrics_filename}")

        for idx, q in enumerate(BENCHMARK_QUESTIONS, 1):
            print(f"[{idx}/{len(BENCHMARK_QUESTIONS)}] (k={k}) Query: {q}")
            res = answer_question(
                question=q,
                namespace=NAMESPACE,
                k=k,
                metrics_filename=metrics_filename
            )
            answers_log[k][q] = res["answer"]
            time.sleep(2) # rate limit safety

    # Save answer comparison
    with open("answers_comparison_k.json", "w", encoding="utf-8") as f:
        json.dump(answers_log, f, indent=2)

    print("\n==================================================")
    print("ALL RUNS COMPLETE. COMPUTING SUMMARY METRICS...")
    print("==================================================")

    summary = {}
    for k in K_VALUES:
        filename = f"rag_metrics_chunked_k{k}.jsonl"
        records = []
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line.strip()))

        n = len(records)
        avg_retrieval_lat = sum(r["retrieval_latency_ms"] for r in records) / n
        avg_llm_lat = sum(r["llm_latency_ms"] for r in records) / n
        avg_total_lat = sum(r["total_latency_ms"] for r in records) / n
        avg_context_tokens = sum(r["estimated_context_tokens"] for r in records) / n
        avg_prompt_tokens = sum(r["estimated_final_prompt_tokens"] for r in records) / n
        token_safety_triggers = sum(1 for r in records if r.get("token_safety_triggered", False))
        avg_retrieved_chunks = sum(r["retrieved_chunks"] for r in records) / n
        avg_selected_chunks = sum(r["selected_chunks"] for r in records) / n
        vision_llm_calls = sum(1 for r in records if r.get("used_vision_llm", False))
        text_llm_calls = sum(1 for r in records if not r.get("used_vision_llm", False))

        summary[k] = {
            "queries_count": n,
            "avg_retrieval_latency_ms": avg_retrieval_lat,
            "avg_llm_latency_ms": avg_llm_lat,
            "avg_total_latency_ms": avg_total_lat,
            "avg_context_tokens": avg_context_tokens,
            "avg_prompt_tokens": avg_prompt_tokens,
            "token_safety_triggers": token_safety_triggers,
            "avg_retrieved_chunks": avg_retrieved_chunks,
            "avg_selected_chunks": avg_selected_chunks,
            "vision_llm_calls": vision_llm_calls,
            "text_llm_calls": text_llm_calls,
        }

    with open("experiment_summary_k.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSUMMARY METRICS TABLE:")
    print(f"{'Metric':<35} | {'k=3':<10} | {'k=5':<10} | {'k=8':<10} | {'k=10':<10}")
    print("-" * 80)
    print(f"{'Average retrieval latency (ms)':<35} | {summary[3]['avg_retrieval_latency_ms']:<10.2f} | {summary[5]['avg_retrieval_latency_ms']:<10.2f} | {summary[8]['avg_retrieval_latency_ms']:<10.2f} | {summary[10]['avg_retrieval_latency_ms']:<10.2f}")
    print(f"{'Average LLM latency (ms)':<35} | {summary[3]['avg_llm_latency_ms']:<10.2f} | {summary[5]['avg_llm_latency_ms']:<10.2f} | {summary[8]['avg_llm_latency_ms']:<10.2f} | {summary[10]['avg_llm_latency_ms']:<10.2f}")
    print(f"{'Average total latency (ms)':<35} | {summary[3]['avg_total_latency_ms']:<10.2f} | {summary[5]['avg_total_latency_ms']:<10.2f} | {summary[8]['avg_total_latency_ms']:<10.2f} | {summary[10]['avg_total_latency_ms']:<10.2f}")
    print(f"{'Average context tokens':<35} | {summary[3]['avg_context_tokens']:<10.1f} | {summary[5]['avg_context_tokens']:<10.1f} | {summary[8]['avg_context_tokens']:<10.1f} | {summary[10]['avg_context_tokens']:<10.1f}")
    print(f"{'Average prompt tokens':<35} | {summary[3]['avg_prompt_tokens']:<10.1f} | {summary[5]['avg_prompt_tokens']:<10.1f} | {summary[8]['avg_prompt_tokens']:<10.1f} | {summary[10]['avg_prompt_tokens']:<10.1f}")
    print(f"{'Token safety trigger count':<35} | {summary[3]['token_safety_triggers']:<10} | {summary[5]['token_safety_triggers']:<10} | {summary[8]['token_safety_triggers']:<10} | {summary[10]['token_safety_triggers']:<10}")
    print(f"{'Average retrieved chunks':<35} | {summary[3]['avg_retrieved_chunks']:<10.1f} | {summary[5]['avg_retrieved_chunks']:<10.1f} | {summary[8]['avg_retrieved_chunks']:<10.1f} | {summary[10]['avg_retrieved_chunks']:<10.1f}")
    print(f"{'Average selected chunks':<35} | {summary[3]['avg_selected_chunks']:<10.1f} | {summary[5]['avg_selected_chunks']:<10.1f} | {summary[8]['avg_selected_chunks']:<10.1f} | {summary[10]['avg_selected_chunks']:<10.1f}")
    print(f"{'Vision LLM call count':<35} | {summary[3]['vision_llm_calls']:<10} | {summary[5]['vision_llm_calls']:<10} | {summary[8]['vision_llm_calls']:<10} | {summary[10]['vision_llm_calls']:<10}")
    print(f"{'Text LLM call count':<35} | {summary[3]['text_llm_calls']:<10} | {summary[5]['text_llm_calls']:<10} | {summary[8]['text_llm_calls']:<10} | {summary[10]['text_llm_calls']:<10}")

if __name__ == "__main__":
    main()
