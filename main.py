

from ingest import main as run_ingestion
from config.embeddings import get_embedding_model
from config.llm import get_llm
from langchain_chroma import Chroma

from retrieval.bm25_retriever import create_bm25_retriever
from retrieval.query_rewriter import rewrite_query
from retrieval.hybrid_retriever import retrieve_hybrid_documents
from retrieval.relevance_checker import check_query_relevance
from retrieval.answer_generator import generate_answer
from retrieval.reranker import load_reranker, rerank_documents


def initialize_pipeline():
    run_ingestion()

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name="findoc_documents",
        embedding_function=embeddings,
        persist_directory="chroma_db"
    )

    bm25_retriever = create_bm25_retriever(vector_store)

    llm = get_llm()

    reranker = load_reranker()

    return {
        "vector_store": vector_store,
        "bm25_retriever": bm25_retriever,
        "llm": llm,
        "reranker": reranker
    }


def process_question(query, chat_history, pipeline):

    llm = pipeline["llm"]

    # Rewrite the user's query
    rewritten_query = rewrite_query(
        query,
        llm,
        chat_history
    )
    print("Rewritten Query:", rewritten_query)
    # Check query relevance
    is_relevant = check_query_relevance(
        rewritten_query,
        llm
    )

    if not is_relevant:
        return {
            "status": "irrelevant",
            "rewritten_query": rewritten_query
        }

    # Hybrid retrieval
    retrieved_documents = retrieve_hybrid_documents(
        pipeline["vector_store"],
        pipeline["bm25_retriever"],
        rewritten_query,
        k=8,
        candidate_k=50,
        vector_weight=3,
        bm25_weight=1
    )

    # Cross-encoder reranking
    retrieved_documents = rerank_documents(
        rewritten_query,
        retrieved_documents,
        pipeline["reranker"],
        top_k=8
    )

    if not retrieved_documents:
        return {
            "status": "no_results",
            "rewritten_query": rewritten_query
        }

    # Generate answer and source attribution
    result = generate_answer(
        query,
        retrieved_documents,
        llm
    )

    return {
        "status": "success",
        "rewritten_query": rewritten_query,
        "answer": result["answer"],
        "sources": result["sources"]
    }
