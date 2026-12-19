
import json

from config.embeddings import get_embedding_model
from langchain_chroma import Chroma

from retrieval.bm25_retriever import create_bm25_retriever
from retrieval.hybrid_retriever import retrieve_hybrid_documents

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank
)


# Configuration
# Configuration
TOP_K = 8

EXPERIMENTS = [
    {
        "name": "Candidate_20",
        "candidate_k": 20
    },
    {
        "name": "Candidate_30",
        "candidate_k": 30
    },
    {
        "name": "Candidate_50",
        "candidate_k": 50
    }
]

# Load ground-truth dataset
with open("evaluation/ground_truth.json", "r") as file:
    evaluation_data = json.load(file)


# Initialize components
print("\nInitializing retrieval evaluation...")

embeddings = get_embedding_model()

vector_store = Chroma(
    collection_name="findoc_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)

bm25_retriever = None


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


# Store experiment results
experiment_results = []


# Run each experiment
for experiment in EXPERIMENTS:

    name = experiment["name"]
    candidate_k = experiment["candidate_k"]

    bm25_retriever = create_bm25_retriever(
    vector_store,
    k=candidate_k
)

    print(f"Candidate size: {candidate_k}")
    print("Vector weight: 3")
    print("BM25 weight: 1")

    individual_results = []

    for item in evaluation_data:

        query = item["question"]
        relevant_chunk_ids = item["relevant_chunk_ids"]

        retrieved_documents = retrieve_hybrid_documents(
    vector_store,
    bm25_retriever,
    query,
    k=TOP_K,
    candidate_k=candidate_k,
    vector_weight=3,
    bm25_weight=1
)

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

        individual_results.append({
            "question": query,
            "precision": precision,
            "recall": recall,
            "hit_rate": hit_rate,
            "mrr": mrr
        })

    total_questions = len(individual_results)

    averages = {
        metric: sum(
            result[metric]
            for result in individual_results
        ) / total_questions
        for metric in [
            "precision",
            "recall",
            "hit_rate",
            "mrr"
        ]
    }

    experiment_results.append({
    "experiment": name,
    "candidate_k": candidate_k,
    "vector_weight": 3,
    "bm25_weight": 1,
    "average_metrics": averages,
    "individual_results": individual_results
})

    print(f"\nAverage Precision@{TOP_K}: {averages['precision']:.3f}")
    print(f"Average Recall@{TOP_K}: {averages['recall']:.3f}")
    print(f"Average Hit Rate@{TOP_K}: {averages['hit_rate']:.3f}")
    print(f"Average MRR: {averages['mrr']:.3f}")


# Save all experiment results
with open(
    "evaluation/retrieval_experiment_results.json",
    "w"
) as file:

    json.dump(
        experiment_results,
        file,
        indent=4
    )


print("\nAll experiments completed.")
print("Results saved to evaluation/retrieval_experiment_results.json")
