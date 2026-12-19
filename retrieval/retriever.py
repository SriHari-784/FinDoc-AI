
def retrieve_documents(vector_store, query, k=8):

    results = vector_store.max_marginal_relevance_search(
        query,
        k=k,
        fetch_k=20,
        lambda_mult=0.5
    )

    for document in results:
        print(f"Source page: {document.metadata.get('page', 'Unknown')}")
        print("-" * 50)

    print(f"Retrieved documents: {len(results)}")

    return results
