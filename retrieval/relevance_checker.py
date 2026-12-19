def check_query_relevance(query, llm):

    prompt = f"""
    You are a relevance classifier for a financial
    document assistant containing Microsoft's
    2025 annual report.

    Determine whether the user's question is relevant
    to Microsoft's business, financial performance,
    operations, products, leadership, or corporate activities.

    Instructions:
    1. Return "RELEVANT" if the question concerns Microsoft.
    2. Return "IRRELEVANT" if it is completely unrelated
       to Microsoft.
    3. Do not determine whether the answer is present
       in the document.
    4. Return only one of the two labels.

    User Question:
    {query}

    Classification:
    """

    response = llm.invoke(prompt)

    result = response.content

    if isinstance(result, list):
        result = "\n".join(
            block["text"]
            for block in result
            if block.get("type") == "text"
        )

    result = result.strip().upper()

    if "RELEVANT" in result and "IRRELEVANT" not in result:
        return True

    return False