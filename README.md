
# FinDoc AI – Financial Document Assistant

FinDoc AI is a Retrieval-Augmented Generation (RAG) application that answers questions about Microsoft's 2025 Annual Report.

It combines semantic search, keyword-based retrieval, hybrid search, cross-encoder reranking, and query rewriting to retrieve relevant financial information and generate context-grounded answers using Google Gemini.

## Key Features

- PDF document ingestion and text chunking
- Local text embeddings using Hugging Face
- ChromaDB vector database
- Hybrid retrieval using vector search and BM25
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Conversational query rewriting
- Query relevance checking
- Source attribution with page references
- Streamlit chat interface
- Retrieval and answer evaluation



## System Architecture

FinDoc AI follows a modular RAG architecture.

### Processing Pipeline

1. **Document Ingestion:** Extracts text and metadata from the Microsoft Annual Report PDF using PyMuPDF.
2. **Text Chunking:** Splits extracted content into overlapping chunks.
3. **Embedding Generation:** Generates 384-dimensional embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
4. **Vector Storage:** Stores document chunks and embeddings in ChromaDB.
5. **Query Rewriting:** Converts conversational questions into standalone search queries using Gemini.
6. **Hybrid Retrieval:** Combines semantic vector search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
7. **Reranking:** Uses a Cross-Encoder to improve the ranking of retrieved documents.
8. **Answer Generation:** Uses Google Gemini to generate answers grounded in retrieved document context.
9. **Source Attribution:** Identifies cited sources and displays document page references.

### Architecture Flow

PDF Document
    ↓
Document Loading
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
ChromaDB

User Query
    ↓
Query Rewriting
    ↓
Hybrid Retrieval (Vector Search + BM25)
    ↓
Reciprocal Rank Fusion
    ↓
Cross-Encoder Reranking
    ↓
Gemini Answer Generation
    ↓
Answer with Source Attribution



## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FinDoc-AI.git
cd FinDoc-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```powershell
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Replace the placeholder with your Google Gemini API key.

### 5. Add the Financial Report

Place the Microsoft 2025 Annual Report PDF inside:

```text
data/documents/
```

### 6. Build the Vector Database

Run:

```bash
python ingest.py
```

This processes the PDF, generates embeddings, and stores document chunks in ChromaDB.

### 7. Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.




## Evaluation Results

FinDoc AI was evaluated using a ground-truth dataset of 10 financial questions from Microsoft's 2025 Annual Report.

### Retrieval Evaluation

| Metric | Score |
|---|---:|
| Precision@8 | 0.150 |
| Recall@8 | 1.000 |
| Hit Rate@8 | 1.000 |
| Mean Reciprocal Rank (MRR) | 0.570 |

### Answer Evaluation

| Metric | Score |
|---|---:|
| Correctness | 1.000 |
| Faithfulness | 1.000 |
| Relevance | 1.000 |

### Reranking Experiment

Compared hybrid retrieval against hybrid retrieval with Cross-Encoder reranking.

| Metric | Hybrid | With Reranking |
|---|---:|---:|
| Precision@8 | 0.150 | 0.150 |
| Recall@8 | 1.000 | 1.000 |
| Hit Rate@8 | 1.000 | 1.000 |
| MRR | 0.570 | 0.643 |

Cross-Encoder reranking improved MRR by approximately 12.8%, indicating better ranking of relevant documents.

**Evaluation Note:** These results are preliminary and based on a 10-question benchmark. Answer-quality scores were assessed using an LLM-based evaluator and should not be interpreted as proof of perfect accuracy.




## Project Structure

FinDoc-AI/
│
├── config/
│   ├── embeddings.py
│   └── llm.py
│
├── data/
│   ├── documents/
│   └── ingestion_manifest.json
│
├── ingestion/
│   ├── document_loader.py
│   └── text_splitter.py
│
├── retrieval/
│   ├── answer_generator.py
│   ├── bm25_retriever.py
│   ├── hybrid_retriever.py
│   ├── query_rewriter.py
│   ├── relevance_checker.py
│   ├── reranker.py
│   ├── retriever.py
│   └── vector_store.py
│
├── evaluation/
│   ├── ground_truth.json
│   ├── metrics.py
│   ├── answer_evaluator.py
│   ├── run_evaluation.py
│   ├── run_retrieval_experiments.py
│   └── run_reranking_experiments.py
│
├── app.py
├── main.py
├── ingest.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
