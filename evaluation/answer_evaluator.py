
import json
import re


def evaluate_answer(
    query,
    generated_answer,
    reference_answer,
    retrieved_documents,
    llm
):

    # Combine retrieved documents into context
    context = "\n\n".join(
        document.page_content
        for document in retrieved_documents
    )

    prompt = f"""
    You are an expert evaluator assessing a RAG system.

    Evaluate the generated answer using these criteria.

    1. Correctness:
    Compare the generated answer with the reference answer.
    Score 1 if correct, 0.5 if partially correct, and 0 if incorrect.

    2. Faithfulness:
    Check whether the claims in the generated answer
    are supported by the retrieved context.
    Score 1 if fully supported, 0.5 if partially supported,
    and 0 if unsupported.

    3. Relevance:
    Check whether the generated answer directly addresses
    the user's question.
    Score 1 if fully relevant, 0.5 if partially relevant,
    and 0 if irrelevant.

    User Question:
    {query}

    Reference Answer:
    {reference_answer}

    Generated Answer:
    {generated_answer}

    Retrieved Context:
    {context}

    Return ONLY a valid JSON object.
    Do not include Markdown fences or explanatory text.

    Required format:
    {{
        "correctness": 1,
        "faithfulness": 1,
        "relevance": 1,
        "reason": "Brief explanation"
    }}
    """

    response = llm.invoke(prompt)

    response_text = response.content

    if isinstance(response_text, list):
        response_text = "\n".join(
            block["text"]
            for block in response_text
            if block.get("type") == "text"
        )

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError(
            "Gemini returned an empty evaluation response."
        )

    # Remove Markdown JSON code fences if present
    response_text = re.sub(
        r"```(?:json)?",
        "",
        response_text,
        flags=re.IGNORECASE
    ).strip()

    # Extract JSON object if additional text is present
    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            f"Gemini did not return a JSON object. "
            f"Response: {response_text}"
        )

    response_text = response_text[start:end + 1]

    # Parse JSON response
    result = json.loads(response_text, strict=False)

    # Validate required fields
    required_keys = [
        "correctness",
        "faithfulness",
        "relevance",
        "reason"
    ]

    if not all(key in result for key in required_keys):
        raise ValueError(
            "Evaluation response is missing required fields."
        )

    # Validate scores
    for metric in ["correctness", "faithfulness", "relevance"]:

        if result[metric] not in [0, 0.5, 1]:
            raise ValueError(
                f"Invalid {metric} score: {result[metric]}"
            )

    return result
