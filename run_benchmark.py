import json
import time
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.config import PINECONE_API_KEY, CHUNK_SIZE, CHUNK_OVERLAP, PINECONE_INDEX_NAME
from pinecone import Pinecone
from rag.indexing import index_documents
from rag.pipeline import answer_question

def main():
    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)
    
    # 1. Fetch old baseline docs
    print("Fetching documents from fy2026-demo namespace...")
    res = index.query(vector=[0]*384, top_k=100, namespace='fy2026-demo', include_metadata=True)
    
    documents = []
    text_chunks_before = 0
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    
    for match in res['matches']:
        meta = match['metadata']
        text = meta.get('text', '')
        modality = meta.get('modality', '')
        
        # We don't want to re-process tables or visual
        if modality == 'text':
            text_chunks_before += 1
            chunks = text_splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                new_meta = meta.copy()
                new_meta['chunk_index'] = i
                documents.append(Document(page_content=chunk, metadata=new_meta))
        else:
            documents.append(Document(page_content=text, metadata=meta.copy()))

    text_chunks_after = sum(1 for d in documents if d.metadata.get('modality') == 'text')
    
    print(f"Text chunks before: {text_chunks_before}")
    print(f"Text chunks after: {text_chunks_after}")
    
    # 2. Upload to new namespace
    new_namespace = "fy2026-demo-chunked"
    print(f"Indexing new documents to namespace: {new_namespace}...")
    index_documents(documents, new_namespace)
    print("Indexing complete.")
    
    # 3. Extract questions from rag_metrics_optimized.jsonl
    questions = []
    seen = set()
    with open('rag_metrics_optimized.jsonl', 'r', encoding='utf-8') as f:
        content = f.read()
        lines = content.replace('\\n', '\n').split('\n')
        for line in lines:
            if not line.strip(): continue
            try:
                data = json.loads(line.strip())
                q = data.get('question')
                if q and q not in seen:
                    if "What is the text about?" in q or "What does the chart show?" in q:
                        continue
                    seen.add(q)
                    questions.append(q)
            except Exception as e:
                pass
                
    print(f"Found {len(questions)} unique benchmark questions.")
    
    # 4. Run Benchmark
    print("Running Benchmark...")
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q.strip()}")
        answer_question(q, new_namespace)
        time.sleep(2) # rate limit safety
    
    print("Benchmark complete. See rag_metrics_chunked.jsonl for results.")

if __name__ == "__main__":
    main()
