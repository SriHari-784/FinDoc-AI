
import re


def generate_answer(query, retrieved_documents, llm):

    # Build context with unique source identifiers
    context = ""

    for index, document in enumerate(retrieved_documents, start=1):

        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page += 1

        context += f"""
        [Source {index}]
        Document: {source}
        Page: {page}

        Content:
        {document.page_content}

        """

    # Generate answer using retrieved context
    prompt = f"""
    You are a financial document assistant.

    Answer the user's question using only the
    information provided in the context.

    Instructions:
    1. Do not make up information.
    2. If the answer is unavailable in the context,
       clearly say so.
    3. Do not generate source identifiers that are
       not present in the context.
    4. After each factual claim, cite its supporting
       source using [Source X].
    5. Cite a source only if its content directly
   supports the specific factual claim.
    6. If part of the question is unanswerable,
       answer the available part and explain what is missing.
    7. Provide a clear and concise answer.
    8.Do not cite sources merely because they discuss
   the same company or general topic.
   9.If only one source directly supports a claim,
   cite only that source.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = llm.invoke(prompt)

    print("LLM response received")
    print("Response content:", response.content)

    if isinstance(response.content, list):

        answer = "\n".join(
            block["text"]
            for block in response.content
            if block.get("type") == "text"
        )

    else:
        answer = response.content
        if not isinstance(answer, str) or not answer.strip():
             raise ValueError("LLM returned an empty answer.")

    # Extract source identifiers cited by the LLM
    cited_source_ids = set(
    re.findall(r"Source\s+(\d+)", answer)
)
    sources = []

    for source_id in sorted(cited_source_ids, key=int):

        index = int(source_id) - 1

        # Validate source identifier
        if index < 0 or index >= len(retrieved_documents):
            continue

        document = retrieved_documents[index]

        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page += 1

        source_info = {
            "source": source,
            "page": page
        }

        if source_info not in sources:
            sources.append(source_info)

    return {
        "answer": answer,
        "sources": sources[:3]
    }
