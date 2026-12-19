from sentence_transformers import CrossEncoder


def load_reranker():

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    )

    return reranker

def rerank_documents(
    query,
    documents,
    reranker,
    top_k=8
):

    # Create query-document pairs
    pairs = [
        [query, document.page_content]
        for document in documents
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Sort documents by relevance score
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Return the top-ranked documents
    reranked_documents = [
        document
        for document, score in ranked_results[:top_k]
    ]

    return reranked_documents