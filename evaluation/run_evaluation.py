
import json

from config.embeddings import get_embedding_model
from config.llm import get_llm

from langchain_chroma import Chroma

from retrieval.bm25_retriever import create_bm25_retriever
from retrieval.hybrid_retriever import retrieve_hybrid_documents
from retrieval.answer_generator import generate_answer

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank
)

from evaluation.answer_evaluator import evaluate_answer


# Configuration
TOP_K = 8
VECTOR_WEIGHT = 3
BM25_WEIGHT = 1

# Load ground-truth dataset
with open("evaluation/ground_truth.json", "r") as file:
    evaluation_data = json.load(file)


# Initialize components
print("\nInitializing evaluation components...")

embeddings = get_embedding_model()

vector_store = Chroma(
    collection_name="findoc_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)

bm25_retriever = create_bm25_retriever(vector_store)

llm = get_llm()


# Validate ground-truth chunk IDs
stored_data = vector_store.get(
    include=["metadatas"]
)

stored_chunk_ids = {
    metadata.get("chunk_id")
    for metadata in stored_data["metadatas"]
}

print("\nGround-Truth Validation:")

invalid_ids = []

for item in evaluation_data:

    print(f"\nQuestion: {item['question']}")

    for chunk_id in item["relevant_chunk_ids"]:

        if chunk_id in stored_chunk_ids:
            print(f"VALID: {chunk_id}")
        else:
            print(f"INVALID: {chunk_id}")
            invalid_ids.append(chunk_id)


if invalid_ids:

    raise ValueError(
        f"Evaluation stopped. "
        f"{len(invalid_ids)} invalid ground-truth chunk IDs found."
    )

print("\nAll ground-truth chunk IDs are valid.")


# Store evaluation results
results = []


# Evaluate each question
for item in evaluation_data:

    query = item["question"]
    relevant_chunk_ids = item["relevant_chunk_ids"]
    reference_answer = item["reference_answer"]

    print("\n" + "=" * 70)
    print("Question:", query)

    # Step 1: Retrieve documents
    retrieved_documents = retrieve_hybrid_documents(
    vector_store,
    bm25_retriever,
    query,
    k=TOP_K,
    vector_weight=VECTOR_WEIGHT,
    bm25_weight=BM25_WEIGHT
)
    # Step 2: Evaluate retrieval
    precision = precision_at_k(
        retrieved_documents,
        relevant_chunk_ids,
        TOP_K
    )

    recall = recall_at_k(
        retrieved_documents,
        relevant_chunk_ids,
        TOP_K
    )

    hit_rate = hit_rate_at_k(
        retrieved_documents,
        relevant_chunk_ids,
        TOP_K
    )

    mrr = mean_reciprocal_rank(
        retrieved_documents,
        relevant_chunk_ids
    )

    # Step 3: Generate answer
    generated_answer = generate_answer(
        query,
        retrieved_documents,
        llm
    )

    print("\nGenerated Answer:")
    print(generated_answer)

    # Step 4: Evaluate generated answer
    answer_scores = evaluate_answer(
        query=query,
        generated_answer=generated_answer,
        reference_answer=reference_answer,
        retrieved_documents=retrieved_documents,
        llm=llm
    )

    # Step 5: Store results
    results.append({
        "question": query,
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "correctness": answer_scores["correctness"],
        "faithfulness": answer_scores["faithfulness"],
        "relevance": answer_scores["relevance"]
    })

    # Display retrieval results
    print("\nRetrieval Evaluation:")
    print(f"Precision@{TOP_K}: {precision:.2f}")
    print(f"Recall@{TOP_K}: {recall:.2f}")
    print(f"Hit Rate@{TOP_K}: {hit_rate:.2f}")
    print(f"MRR: {mrr:.2f}")

    # Display answer results
    print("\nAnswer Evaluation:")
    print(f"Correctness: {answer_scores['correctness']:.2f}")
    print(f"Faithfulness: {answer_scores['faithfulness']:.2f}")
    print(f"Relevance: {answer_scores['relevance']:.2f}")
    print(f"Reason: {answer_scores['reason']}")


# Calculate average metrics
total_questions = len(results)

if total_questions > 0:

    metric_names = [
        "precision",
        "recall",
        "hit_rate",
        "mrr",
        "correctness",
        "faithfulness",
        "relevance"
    ]

    averages = {
        metric: sum(
            result[metric] for result in results
        ) / total_questions
        for metric in metric_names
    }

    # Display retrieval performance
    print("\n" + "=" * 70)
    print("OVERALL RETRIEVAL PERFORMANCE")
    print("=" * 70)

    print(f"Total Questions: {total_questions}")
    print(f"Average Precision@{TOP_K}: {averages['precision']:.2f}")
    print(f"Average Recall@{TOP_K}: {averages['recall']:.2f}")
    print(f"Average Hit Rate@{TOP_K}: {averages['hit_rate']:.2f}")
    print(f"Average MRR: {averages['mrr']:.2f}")

    # Display answer performance
    print("\n" + "=" * 70)
    print("OVERALL ANSWER GENERATION PERFORMANCE")
    print("=" * 70)

    print(f"Average Correctness: {averages['correctness']:.2f}")
    print(f"Average Faithfulness: {averages['faithfulness']:.2f}")
    print(f"Average Relevance: {averages['relevance']:.2f}")



# Save evaluation results
    output = {
    "total_questions": total_questions,
    "retrieval_metrics": {
        "precision_at_8": averages["precision"],
        "recall_at_8": averages["recall"],
        "hit_rate_at_8": averages["hit_rate"],
        "mrr": averages["mrr"]
    },
    "answer_metrics": {
        "correctness": averages["correctness"],
        "faithfulness": averages["faithfulness"],
        "relevance": averages["relevance"]
    },
    "individual_results": results
}

    with open("evaluation/evaluation_results.json", "w") as file:

        json.dump(output, file, indent=4)

    print("\nEvaluation results saved to evaluation/evaluation_results.json")





