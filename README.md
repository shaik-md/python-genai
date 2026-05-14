# RAG Chatbot — PDF Q&A using ChromaDB + Groq (Llama 3.1)

A production-ready RAG (Retrieval-Augmented Generation) chatbot that allows you to upload PDF documents and ask questions about them. This project uses **FastAPI** for the backend, **ChromaDB** for vector storage, and **Groq (Llama 3.1)** for high-speed, free-tier AI responses.

## 🚀 Features
- **Instant Ingestion**: Extract and chunk PDF text using PyMuPDF.
- **Local Embeddings**: Uses `sentence-transformers` locally (Free, no API calls needed for embedding).
- **Fast Inference**: Powered by Groq's LPU (Language Processing Unit) for near-instant answers.
- **Streaming Support**: Real-time token streaming using Server-Sent Events (SSE).
- **Persistence**: ChromaDB saves your document embeddings to disk locally.

---

## 🏗 Architecture

### 1. Ingestion Pipeline
┌─────────────────────────────────────────────────────────────┐
│  PDF File ──► PyMuPDF ──► Chunker ──► sentence-transformers │
│                Extract      Split        Embed (local)      │
│                text         text          384-dim           │
│                              ▼            vectors           │
│                          ChromaDB ◄───────────────────────  │
│                         (persisted                          │
│                          to disk)                           │
└─────────────────────────────────────────────────────────────┘

### 2. Query Pipeline
┌─────────────────────────────────────────────────────────────┐
│  User Query ──► sentence-transformers (Embed Query)         │
│      │                                                      │
│      ▼                                                      │
│  ChromaDB (Cosine Similarity Search) ──► Top-5 Chunks       │
│      │                                                      │
│      ▼                                                      │
│  Prompt Builder ([System] + [Context] + [Question])         │
│      │                                                      │
│      ▼                                                      │
│  Groq (Llama-3.1-8b-instant) ──────────► Final Answer       │
└─────────────────────────────────────────────────────────────┘

---

## 🛠 Tech Stack
| Component | Technology | Why |
| :--- | :--- | :--- |
| **Web framework** | FastAPI | Native async support, auto-generated docs, high performance |
| **Vector DB** | ChromaDB | Zero infra setup, persists to disk, easy to swap for pgvector |
| **Embeddings** | sentence-transformers | **Free**, local, fast (all-MiniLM-L6-v2) |
| **LLM** | Llama 3.1 (via Groq) | **Free tier**, ultra-fast inference (500+ tokens/sec) |
| **PDF parsing** | PyMuPDF (fitz) | Fastest Python library for PDF text extraction |
| **Streaming** | SSE | Simple HTTP/1.1 compatible real-time streaming |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd python-genai
```
2. Install dependencies
It is recommended to use a virtual environment:

```Bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Configure Environment Variables
Get your free API key at console.groq.com.
Create a .env file in the root directory:

```Bash
GROQ_API_KEY=gsk_your_actual_key_here
```

4. Start the Server
```Bash
uvicorn main:app --reload --port 8000
```

API Documentation: http://localhost:8000/docs

📡 API Reference

Method,   Endpoint,                Description

GET,      /health,         Check if API and Vector DB are active

POST,     /upload,         Upload a PDF and ingest into the DB

POST,     /chat,           Get a full JSON answer to a question

POST,     /chat/stream,    Stream the answer token-by-token (SSE)

GET,      /documents,      List all ingested PDF filenames

DELETE,   /documents/{id}, Delete a specific document from the DB
