
from langchain_community.retrievers import BM25Retriever


def create_bm25_retriever(vector_store, k=50):

    # Fetch all stored documents from Chroma
    stored_data = vector_store.get(
        include=["documents", "metadatas"]
    )

    # Convert stored records into LangChain Documents
    from langchain_core.documents import Document

    documents = []

    for content, metadata in zip(
        stored_data["documents"],
        stored_data["metadatas"]
    ):
        documents.append(
            Document(
                page_content=content,
                metadata=metadata
            )
        )

    # Build BM25 keyword-search index
    bm25_retriever = BM25Retriever.from_documents(
        documents,
        k=k
    )

    return bm25_retriever
