import json
from rag.llm import estimate_tokens

k_vals = [3, 5, 8, 10]
data = {}
for k in k_vals:
    with open(f'rag_metrics_chunked_k{k}.jsonl', 'r', encoding='utf-8') as f:
        data[k] = [json.loads(line.strip()) for line in f if line.strip()]

with open('answers_comparison_k.json', 'r', encoding='utf-8') as f:
    answers = json.load(f)

print(f"{'Q#':<3} | {'k':<3} | {'LLM Lat (ms)':<12} | {'Retr Lat (ms)':<13} | {'Tot Lat (ms)':<12} | {'CtxTok':<7} | {'PrmTok':<7} | {'OutLen':<7} | {'OutTok':<7}")
print("-" * 90)

for i in range(7):
    q = data[3][i]['question']
    for k in k_vals:
        m = data[k][i]
        ans = answers[str(k)][q]
        ans_tok = estimate_tokens(ans)
        print(f"Q{i+1:<2} | {k:<3} | {m['llm_latency_ms']:<12.2f} | {m['retrieval_latency_ms']:<13.2f} | {m['total_latency_ms']:<12.2f} | {m['estimated_context_tokens']:<7} | {m['estimated_final_prompt_tokens']:<7} | {len(ans):<7} | {ans_tok:<7}")
    print("-" * 90)
