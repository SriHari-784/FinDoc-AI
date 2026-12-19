
import hashlib

from langchain_chroma import Chroma


def create_vector_store(chunks, embeddings):

    ids = []

    for chunk in chunks:

        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "unknown")
        content = chunk.page_content

        unique_text = f"{source}-{page}-{content}"

        chunk_id = hashlib.md5(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)
        chunk.metadata["chunk_id"] = chunk_id

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="findoc_documents",
        persist_directory="chroma_db",
        ids=ids
    )

    return vector_store
