import json
from datetime import datetime

k_vals = [3, 5, 8, 10]
for k in k_vals:
    print(f"\n=== TIMESTAMPS FOR k={k} ===")
    with open(f'rag_metrics_chunked_k{k}.jsonl', 'r', encoding='utf-8') as f:
        records = [json.loads(line.strip()) for line in f if line.strip()]
    for i, r in enumerate(records):
        ts = r['timestamp']
        llm_lat = r['llm_latency_ms']
        tot_lat = r['total_latency_ms']
        q = r['question'][:40]
        print(f"Q{i+1}: {ts} | LLM Lat: {llm_lat:8.2f} ms | Tot Lat: {tot_lat:8.2f} ms | {q}")
