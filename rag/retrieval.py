from langchain_pinecone import PineconeVectorStore
from rag.indexing import embeddings
from utils.config import PINECONE_INDEX_NAME, RETRIEVAL_K

def get_retriever(namespace, k=None):
    if k is None:
        k = RETRIEVAL_K
    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        namespace=namespace,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})
