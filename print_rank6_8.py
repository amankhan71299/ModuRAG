from rag.retrieval import get_retriever

q7 = "What percentage of the Penang facility's electricity came from solar, and where is the critical quality-control point in the supply chain?"
docs = get_retriever('fy2026-demo-chunked', k=10).invoke(q7)

print("=== RANK 6 (0-indexed 5) ===")
print("Page:", docs[5].metadata.get("page"), "Modality:", docs[5].metadata.get("modality"))
print(docs[5].page_content)

print("\n=== RANK 8 (0-indexed 7) ===")
print("Page:", docs[7].metadata.get("page"), "Modality:", docs[7].metadata.get("modality"))
print(docs[7].page_content)
