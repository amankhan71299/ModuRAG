from rag.retrieval import get_retriever

q7 = "What percentage of the Penang facility's electricity came from solar, and where is the critical quality-control point in the supply chain?"
retriever = get_retriever(namespace="fy2026-demo-chunked", k=10)
docs = retriever.invoke(q7)

print(f"Total retrieved docs for Query 7 with k=10: {len(docs)}")
for rank, doc in enumerate(docs, 1):
    meta = doc.metadata
    text = doc.page_content
    page = meta.get("page")
    modality = meta.get("modality")
    chunk_idx = meta.get("chunk_index")
    has_solar = "solar" in text.lower() or "electricity" in text.lower() or "penang" in text.lower()
    has_qc = "quality" in text.lower() or "singapore" in text.lower() or "supply" in text.lower()
    print(f"\n--- Rank {rank} | Page: {page} | Modality: {modality} | ChunkIdx: {chunk_idx} ---")
    print(f"Flags: has_penang/solar={has_solar}, has_qc/singapore={has_qc}")
    print(f"Content Preview: {text[:200]}...")
