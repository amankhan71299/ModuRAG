import json
import time
from datetime import datetime
from pathlib import Path
from rag.retrieval import get_retriever
from rag.llm import (
    rag_prompt,
    text_llm,
    format_context,
    build_bounded_context,
    estimate_tokens
)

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
NUM_RUNS = 3
NAMESPACE = "fy2026-demo-chunked"

def parse_reset_time(val):
    if not val:
        return 5.0
    val = val.strip().lower()
    if val.endswith('ms'):
        try:
            return float(val[:-2]) / 1000.0
        except:
            return 1.0
    elif val.endswith('s'):
        try:
            if 'm' in val:
                parts = val.split('m')
                minutes = float(parts[0])
                seconds = float(parts[1].rstrip('s'))
                return minutes * 60 + seconds
            else:
                return float(val.rstrip('s'))
        except:
            return 5.0
    return 5.0

def main():
    print("==================================================")
    print("RATE-LIMIT-CONTROLLED VALIDATION EXPERIMENT")
    print(f"K Values: {K_VALUES}")
    print(f"Runs per K: {NUM_RUNS} (Total runs: {len(K_VALUES) * NUM_RUNS})")
    print(f"Queries per run: {len(BENCHMARK_QUESTIONS)}")
    print(f"Total benchmark queries: {len(K_VALUES) * NUM_RUNS * len(BENCHMARK_QUESTIONS)}")
    print("==================================================")

    # Attach event hook to httpx to capture HTTP status codes and headers
    current_http_responses = []
    current_http_headers = {}

    def on_response(response):
        current_http_responses.append(response.status_code)
        current_http_headers.clear()
        current_http_headers.update(dict(response.headers))

    # Safely attach hook to Groq httpx client
    try:
        text_llm.client._client._client.event_hooks['response'].append(on_response)
        print("Successfully attached HTTP response hook to Groq client.")
    except Exception as e:
        print(f"Warning: could not attach HTTP response hook: {e}")

    llm_chain = rag_prompt | text_llm
    project_root = Path(__file__).parent

    all_results = []

    for k in K_VALUES:
        for run_idx in range(1, NUM_RUNS + 1):
            out_filename = f"validation_k{k}_run{run_idx}.jsonl"
            out_path = project_root / out_filename
            if out_path.exists():
                out_path.unlink() # clean fresh run

            print(f"\n==================================================")
            print(f">>> STARTING: k={k} | Run {run_idx}/{NUM_RUNS} -> {out_filename}")
            print(f"==================================================")

            run_records = []

            for q_idx, question in enumerate(BENCHMARK_QUESTIONS, 1):
                # Clear hook tracking for this query
                current_http_responses.clear()
                current_http_headers.clear()

                t0 = time.perf_counter()

                # 1. Retrieval
                retriever = get_retriever(NAMESPACE, k=k)
                retrieved_docs = retriever.invoke(question)
                t1 = time.perf_counter()
                retrieval_latency_ms = (t1 - t0) * 1000

                # 2. Context Building
                selected_docs, _ = build_bounded_context(retrieved_docs, max_tokens=2800)
                context = format_context(selected_docs)
                ctx_tokens = estimate_tokens(context)
                
                # Format prompt to measure prompt tokens
                prompt_text = f"You are a helpful assistant answering questions about an uploaded document.\nUse ONLY the retrieved context below.\nIf the answer is not available in the context, say:\n\"I could not find enough information in the uploaded document to answer this question.\"\nMention page numbers when possible.\nCONTEXT:\n{context}\nQUESTION:\n{question}\nANSWER:"
                final_prompt_tokens = estimate_tokens(prompt_text)

                t2 = time.perf_counter()
                context_building_latency_ms = (t2 - t1) * 1000

                # 3. LLM Generation
                t3 = time.perf_counter()
                ai_message = llm_chain.invoke({
                    "context": context,
                    "question": question
                })
                t4 = time.perf_counter()
                llm_latency_ms = (t4 - t3) * 1000
                total_latency_ms = (t4 - t0) * 1000

                answer_text = ai_message.content
                resp_meta = getattr(ai_message, "response_metadata", {})
                token_usage = resp_meta.get("token_usage", {})

                groq_queue_time_ms = token_usage.get("queue_time", 0.0) * 1000
                groq_prompt_time_ms = token_usage.get("prompt_time", 0.0) * 1000
                groq_completion_time_ms = token_usage.get("completion_time", 0.0) * 1000
                groq_total_time_ms = token_usage.get("total_time", 0.0) * 1000
                groq_completion_tokens = token_usage.get("completion_tokens", 0)
                groq_prompt_tokens = token_usage.get("prompt_tokens", 0)
                groq_reasoning_tokens = token_usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0) if token_usage.get("completion_tokens_details") else 0

                # Check Query 7 specific facts in retrieved context
                q7_solar = False
                q7_qc = False
                if q_idx == 7:
                    ctx_lower = context.lower()
                    q7_solar = ("solar" in ctx_lower and "34" in ctx_lower) or ("solar" in ctx_lower and "electricity" in ctx_lower)
                    q7_qc = ("quality lab" in ctx_lower or "singapore" in ctx_lower) and ("critical" in ctx_lower or "control point" in ctx_lower)

                record = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "k": k,
                    "run": run_idx,
                    "question_idx": q_idx,
                    "question": question,
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "context_building_latency_ms": context_building_latency_ms,
                    "llm_latency_ms": llm_latency_ms,
                    "total_latency_ms": total_latency_ms,
                    "retrieved_chunks": len(retrieved_docs),
                    "selected_chunks": len(selected_docs),
                    "estimated_context_tokens": ctx_tokens,
                    "estimated_final_prompt_tokens": final_prompt_tokens,
                    "groq_reported_prompt_tokens": groq_prompt_tokens,
                    "groq_completion_tokens": groq_completion_tokens,
                    "groq_reasoning_tokens": groq_reasoning_tokens,
                    "groq_queue_time_ms": groq_queue_time_ms,
                    "groq_prompt_time_ms": groq_prompt_time_ms,
                    "groq_completion_time_ms": groq_completion_time_ms,
                    "groq_total_time_ms": groq_total_time_ms,
                    "http_status_codes": list(current_http_responses),
                    "http_retries_detected": len(current_http_responses) > 1,
                    "x_ratelimit_remaining_tokens": current_http_headers.get("x-ratelimit-remaining-tokens"),
                    "x_ratelimit_reset_tokens": current_http_headers.get("x-ratelimit-reset-tokens"),
                    "x_ratelimit_remaining_requests": current_http_headers.get("x-ratelimit-remaining-requests"),
                    "output_chars": len(answer_text),
                    "answer": answer_text,
                    "q7_solar_present": q7_solar if q_idx == 7 else None,
                    "q7_qc_present": q7_qc if q_idx == 7 else None,
                }

                run_records.append(record)
                all_results.append(record)

                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                print(f"[{q_idx}/7] (k={k}, run={run_idx}) LLM Lat: {llm_latency_ms:6.1f}ms (Groq on-chip: {groq_total_time_ms:5.1f}ms, queue: {groq_queue_time_ms:5.1f}ms) | Retr: {retrieval_latency_ms:6.1f}ms | HTTP: {current_http_responses} | RemTok: {record['x_ratelimit_remaining_tokens']}")

                # Controlled Cooldown based on remaining tokens and reset time
                remaining_tokens = int(current_http_headers.get("x-ratelimit-remaining-tokens", 8000) or 8000)
                reset_sec = parse_reset_time(current_http_headers.get("x-ratelimit-reset-tokens", "5s"))

                # Ensure remaining tokens stay above 3500 for safety
                if remaining_tokens < 3500:
                    cooldown = max(reset_sec, (3500 - remaining_tokens) / 133.3) + 2.0
                else:
                    cooldown = max(7.0, reset_sec + 1.0)

                print(f"    --> Cooldown sleeping {cooldown:.1f}s to avoid throttling (Remaining tokens: {remaining_tokens})...")
                time.sleep(cooldown)

    # Save summary
    with open("validation_all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n==================================================")
    print("ALL 12 RUNS FINISHED. COMPUTING METRICS SUMMARY...")
    print("==================================================")

if __name__ == "__main__":
    main()
