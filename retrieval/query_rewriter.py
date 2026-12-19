def rewrite_query(query, llm, chat_history):

    conversation = ""

    for user_message, assistant_message in chat_history:

        conversation += f"""
        User: {user_message}
        Assistant: {assistant_message}
        """

    prompt = f"""
    You are a query rewriting assistant for a
    financial document question-answering system.

    Rewrite the latest user question into ONE clear,
    standalone search query.

    Use the conversation history to resolve references
    such as "it", "its", "they", and "that".

    Instructions:
    1. Preserve the intent of the latest question.
    2. Use previous conversation only when relevant.
    3. Do not introduce unsupported financial metrics,
       dates, entities, or assumptions.
    4. Do not answer the question.
    5. Do not convert the question into keywords.
    6. If the question is already clear, return it unchanged.
    7. Return only the rewritten query.

    Conversation History:
    {conversation}

    Latest User Question:
    {query}

    Rewritten Query:
    """

    response = llm.invoke(prompt)

    rewritten_query = response.content

    if isinstance(rewritten_query, list):
        rewritten_query = "\n".join(
            block["text"]
            for block in rewritten_query
            if block.get("type") == "text"
        )

    return rewritten_query.strip()