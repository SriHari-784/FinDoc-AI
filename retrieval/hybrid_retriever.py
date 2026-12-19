
def retrieve_hybrid_documents(
    vector_store,
    bm25_retriever,
    query,
    k=8,
    candidate_k=50,
    vector_weight=4,
    bm25_weight=1
):

    # Retrieve candidates using vector search
    vector_results = vector_store.similarity_search(
        query,
        k=candidate_k
    )

    # Retrieve candidates using BM25
    bm25_results = bm25_retriever.invoke(query)

    scores = {}
    documents = {}

    # Combine vector search rankings using RRF
    for rank, doc in enumerate(vector_results, start=1):

        key = doc.metadata["chunk_id"]

        scores[key] = scores.get(key, 0) + (
            vector_weight / (60 + rank)
        )

        documents[key] = doc

    # Combine BM25 rankings using RRF
    for rank, doc in enumerate(bm25_results, start=1):

        key = doc.metadata["chunk_id"]

        scores[key] = scores.get(key, 0) + (
            bm25_weight / (60 + rank)
        )

        documents[key] = doc

    # Rank documents using combined RRF scores
    ranked_documents = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    # Return top-k documents
    final_documents = [
        documents[key]
        for key in ranked_documents[:k]
    ]

    return final_documents
