import json

from config.embeddings import get_embedding_model
from langchain_chroma import Chroma

from retrieval.bm25_retriever import create_bm25_retriever
from retrieval.hybrid_retriever import retrieve_hybrid_documents
from retrieval.reranker import load_reranker, rerank_documents

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank
)


# Configuration
TOP_K = 8
CANDIDATE_K = 50

VECTOR_WEIGHT = 3
BM25_WEIGHT = 1


# Load ground-truth dataset
with open("evaluation/ground_truth.json", "r") as file:
    evaluation_data = json.load(file)


# Initialize components
print("\nInitializing reranking evaluation...")

embeddings = get_embedding_model()

vector_store = Chroma(
    collection_name="findoc_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)

bm25_retriever = create_bm25_retriever(
    vector_store,
    k=CANDIDATE_K
)

reranker = load_reranker()

print("All components initialized.")
# Validate ground-truth chunk IDs
stored_data = vector_store.get(
    include=["metadatas"]
)

stored_chunk_ids = {
    metadata.get("chunk_id")
    for metadata in stored_data["metadatas"]
}

invalid_ids = []

for item in evaluation_data:
    for chunk_id in item["relevant_chunk_ids"]:
        if chunk_id not in stored_chunk_ids:
            invalid_ids.append(chunk_id)

if invalid_ids:
    raise ValueError(
        f"Invalid ground-truth chunk IDs found: {invalid_ids}"
    )

print("All ground-truth chunk IDs are valid.")  
# Store evaluation results
experiment_results = []


# Run evaluation
for item in evaluation_data:

    query = item["question"]
    relevant_chunk_ids = item["relevant_chunk_ids"]

    print("\n" + "=" * 60)
    print(f"Question: {query}")
    print("=" * 60)

    # Step 1: Hybrid retrieval
    retrieved_documents = retrieve_hybrid_documents(
        vector_store,
        bm25_retriever,
        query,
        k=TOP_K,
        candidate_k=CANDIDATE_K,
        vector_weight=VECTOR_WEIGHT,
        bm25_weight=BM25_WEIGHT
    )

    # Evaluate hybrid retrieval
    baseline_metrics = {
        "precision": precision_at_k(
            retrieved_documents, relevant_chunk_ids, TOP_K
        ),
        "recall": recall_at_k(
            retrieved_documents, relevant_chunk_ids, TOP_K
        ),
        "hit_rate": hit_rate_at_k(
            retrieved_documents, relevant_chunk_ids, TOP_K
        ),
        "mrr": mean_reciprocal_rank(
            retrieved_documents, relevant_chunk_ids
        )
    }

    # Step 2: Rerank retrieved documents
    reranked_documents = rerank_documents(
        query,
        retrieved_documents,
        reranker,
        top_k=TOP_K
    )

    # Evaluate reranked retrieval
    reranked_metrics = {
        "precision": precision_at_k(
            reranked_documents, relevant_chunk_ids, TOP_K
        ),
        "recall": recall_at_k(
            reranked_documents, relevant_chunk_ids, TOP_K
        ),
        "hit_rate": hit_rate_at_k(
            reranked_documents, relevant_chunk_ids, TOP_K
        ),
        "mrr": mean_reciprocal_rank(
            reranked_documents, relevant_chunk_ids
        )
    }

    experiment_results.append({
        "question": query,
        "baseline": baseline_metrics,
        "reranked": reranked_metrics
    })

    print("\nHybrid Retrieval:")
    for metric, score in baseline_metrics.items():
        print(f"{metric}: {score:.3f}")

    print("\nAfter Reranking:")
    for metric, score in reranked_metrics.items():
        print(f"{metric}: {score:.3f}")


# Calculate average metrics
total_questions = len(experiment_results)

metrics = [
    "precision",
    "recall",
    "hit_rate",
    "mrr"
]

baseline_averages = {}
reranked_averages = {}

for metric in metrics:

    baseline_averages[metric] = sum(
        result["baseline"][metric]
        for result in experiment_results
    ) / total_questions

    reranked_averages[metric] = sum(
        result["reranked"][metric]
        for result in experiment_results
    ) / total_questions


# Display comparison
print("\n" + "=" * 60)
print("OVERALL RETRIEVAL PERFORMANCE")
print("=" * 60)

print("\nHybrid Retrieval:")
for metric, score in baseline_averages.items():
    print(f"{metric}: {score:.3f}")

print("\nHybrid Retrieval + Reranking:")
for metric, score in reranked_averages.items():
    print(f"{metric}: {score:.3f}")


# Save results
output = {
    "total_questions": total_questions,
    "baseline_metrics": baseline_averages,
    "reranked_metrics": reranked_averages,
    "individual_results": experiment_results
}

with open(
    "evaluation/reranking_evaluation_results.json",
    "w"
) as file:

    json.dump(output, file, indent=4)

print("\nResults saved to evaluation/reranking_evaluation_results.json")