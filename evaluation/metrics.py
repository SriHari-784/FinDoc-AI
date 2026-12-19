
def get_unique_chunks(retrieved_documents, k):

    chunks = []
    seen_ids = set()

    for document in retrieved_documents:

        chunk_id = document.metadata.get("chunk_id")

        if chunk_id is None:
            continue

        if chunk_id not in seen_ids:
            chunks.append(chunk_id)
            seen_ids.add(chunk_id)

        if len(chunks) == k:
            break

    return chunks


def precision_at_k(retrieved_documents, relevant_chunk_ids, k):

    retrieved_chunks = get_unique_chunks(
        retrieved_documents, k
    )

    relevant_count = sum(
        1 for chunk_id in retrieved_chunks
        if chunk_id in relevant_chunk_ids
    )

    if not retrieved_chunks:
        return 0

    return relevant_count / len(retrieved_chunks)


def recall_at_k(retrieved_documents, relevant_chunk_ids, k):

    retrieved_chunks = get_unique_chunks(
        retrieved_documents, k
    )

    relevant_count = sum(
        1 for chunk_id in retrieved_chunks
        if chunk_id in relevant_chunk_ids
    )

    if not relevant_chunk_ids:
        return 0

    return relevant_count / len(relevant_chunk_ids)


def hit_rate_at_k(retrieved_documents, relevant_chunk_ids, k):

    retrieved_chunks = get_unique_chunks(
        retrieved_documents, k
    )

    return int(
        any(
            chunk_id in relevant_chunk_ids
            for chunk_id in retrieved_chunks
        )
    )


def mean_reciprocal_rank(retrieved_documents, relevant_chunk_ids):

    retrieved_chunks = get_unique_chunks(
        retrieved_documents,
        len(retrieved_documents)
    )

    for rank, chunk_id in enumerate(retrieved_chunks, start=1):

        if chunk_id in relevant_chunk_ids:
            return 1 / rank

    return 0
