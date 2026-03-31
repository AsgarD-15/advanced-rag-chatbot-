# Advanced RAG Chatbot

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.7+-purple.svg)](https://qdrant.tech)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A production-ready Retrieval-Augmented Generation chatbot that goes beyond naive RAG with **hybrid search**, **cross-encoder re-ranking**, **multi-query expansion**, **context compression**, and **RAGAS-style evaluation** -- all wrapped in a clean FastAPI backend and Streamlit UI.

---

## Architecture

```
                          +------------------+
                          |   Streamlit UI   |
                          |  (Chat + Upload) |
                          +--------+---------+
                                   |
                                   v
                          +------------------+
                          |   FastAPI API    |
                          |  /query /ingest  |
                          +--------+---------+
                                   |
                    +--------------+--------------+
                    |                             |
                    v                             v
          +-----------------+           +------------------+
          | Document Loader |           |  RAG Pipeline    |
          | PDF/TXT/MD/DOCX |           |                  |
          +--------+--------+           |  1. Multi-Query  |
                   |                    |  2. Hybrid Search|
                   v                    |  3. Re-Rank      |
          +-----------------+           |  4. Compress     |
          |    Chunker      |           |  5. Generate     |
          | Fixed/Recursive |           +--------+---------+
          |    /Semantic     |                    |
          +--------+--------+         +----------+----------+
                   |                  |                     |
                   v                  v                     v
          +-----------------+  +------------+    +------------------+
          |   Embeddings    |  | BM25 Index |    | Cross-Encoder    |
          | OpenAI + Cache  |  | (Keyword)  |    | Re-Ranker        |
          +--------+--------+  +------------+    +------------------+
                   |
                   v
          +-----------------+
          |     Qdrant      |
          | (Vector Store)  |
          +-----------------+

          +-----------------+
          |   Evaluation    |
          | RAGAS-Style     |
          | Metrics         |
          +-----------------+
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Hybrid Search** | Combines BM25 keyword search with dense vector similarity via Reciprocal Rank Fusion |
| **Multi-Query Expansion** | LLM generates multiple query variations to improve recall |
| **Cross-Encoder Re-Ranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores retrieved chunks for precision |
| **Context Compression** | Extracts only the relevant sentences from each chunk before prompting the LLM |
| **Citation Tracking** | Every answer includes source references with chunk metadata |
| **Multiple Chunking Strategies** | Fixed-size, recursive character splitting, and semantic (sentence-similarity) chunking |
| **RAGAS-Style Evaluation** | Faithfulness, answer relevancy, context precision, and context recall metrics |
| **Embedding Cache** | LRU cache avoids redundant embedding API calls |
| **Async API** | FastAPI with async endpoints for high throughput |
| **Streamlit Chat UI** | Upload documents, chat, view sources and scores interactively |

## Tech Stack

- **LLM**: OpenAI GPT-4o / GPT-3.5-turbo
- **Embeddings**: OpenAI `text-embedding-3-small`
- **Vector DB**: Qdrant (local Docker or Qdrant Cloud)
- **Re-Ranker**: sentence-transformers CrossEncoder
- **Keyword Search**: rank-bm25
- **Backend**: FastAPI + Uvicorn
- **Frontend**: Streamlit
- **Document Parsing**: PyMuPDF, python-docx
- **Evaluation**: Custom RAGAS-style metrics via LLM-as-judge
- **Containerization**: Docker + Docker Compose

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for Qdrant)
- OpenAI API key

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/advanced-rag-chatbot.git
cd advanced-rag-chatbot

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Start Qdrant

```bash
docker compose up -d qdrant
```

### 4. Run the API

```bash
uvicorn app.api:app --reload --port 8000
```

### 5. Run the Streamlit UI

```bash
streamlit run streamlit_app.py
```

### Or run everything with Docker Compose

```bash
docker compose up --build
```

Then open:
- **API docs**: http://localhost:8000/docs
- **Streamlit UI**: http://localhost:8501

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Upload and ingest a document (PDF, TXT, MD, DOCX) |
| `POST` | `/query` | Ask a question -- returns answer + citations |
| `POST` | `/evaluate` | Run RAGAS-style evaluation on test queries |
| `GET`  | `/health` | Health check |
| `GET`  | `/collections` | List all Qdrant collections |

### Example: Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main benefits of retrieval-augmented generation?",
    "collection_name": "documents",
    "top_k": 5,
    "use_reranker": true
  }'
```

**Response:**

```json
{
  "answer": "The main benefits of retrieval-augmented generation include...",
  "citations": [
    {
      "text": "RAG reduces hallucination by grounding responses...",
      "source": "rag_paper.pdf",
      "page": 3,
      "score": 0.92
    }
  ],
  "metadata": {
    "num_chunks_retrieved": 10,
    "num_chunks_after_rerank": 5,
    "model": "gpt-4o",
    "latency_ms": 1823
  }
}
```

## Evaluation

The project includes RAGAS-style evaluation metrics computed via LLM-as-judge:

| Metric | What It Measures |
|--------|-----------------|
| **Faithfulness** | Is the answer grounded in the retrieved context? (0-1) |
| **Answer Relevancy** | Does the answer address the question? (0-1) |
| **Context Precision** | Are the top-ranked chunks actually relevant? (0-1) |
| **Context Recall** | Does the context cover the ground-truth answer? (0-1) |

Run evaluation:

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "test_cases": [
      {
        "question": "What is RAG?",
        "ground_truth": "RAG combines retrieval with generation to produce grounded answers."
      }
    ],
    "collection_name": "documents"
  }'
```

## Screenshots

> **Chat Interface**
>
> *Screenshot placeholder -- add a screenshot of the Streamlit chat UI here.*

> **Source Citations**
>
> *Screenshot placeholder -- add a screenshot showing expandable citation panels.*

> **Evaluation Dashboard**
>
> *Screenshot placeholder -- add a screenshot of evaluation results.*

## Project Structure

```
advanced-rag-chatbot/
├── app/
│   ├── __init__.py
│   ├── api.py              # FastAPI endpoints
│   ├── config.py           # Pydantic settings
│   ├── chunker.py          # Chunking strategies
│   ├── document_loader.py  # PDF/TXT/MD/DOCX loader
│   ├── embeddings.py       # Embedding service + cache
│   ├── evaluation.py       # RAGAS-style metrics
│   ├── rag_pipeline.py     # Core RAG orchestration
│   ├── reranker.py         # Cross-encoder re-ranking
│   └── vector_store.py     # Qdrant wrapper + BM25 hybrid
├── tests/
│   ├── test_chunker.py
│   └── test_rag_pipeline.py
├── streamlit_app.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## License

MIT License. See [LICENSE](LICENSE) for details.

---

Built by [Your Name](https://github.com/<your-username>) -- AI/GenAI Engineer
