"""
rag_engine.py - Updated for Groq (Free LLM)
Uses Llama 3 via Groq for high-speed, free RAG.
"""

import os
import re
from pathlib import Path
from typing import Optional, List, Dict

import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI  # Groq is OpenAI-compatible
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
COLLECTION_NAME = "pdf_docs"
CHROMA_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are a helpful document assistant. You answer questions 
strictly based on the provided context excerpts from a PDF document.

Rules:
- Only use information from the context provided below.
- If the context doesn't contain enough information to answer, say so clearly.
- Be concise but complete.
"""

class RAGEngine:
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

        # Local embeddings (Free, runs on your CPU)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

        # Initialize Groq Client (using OpenAI compatibility)
        # Get your free key at: https://console.groq.com/
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ.get("GROQ_API_KEY")
        )
        # Llama 3 8B is free, incredibly fast, and great for RAG
        self.model_name = "llama-3.3-70b-versatile"

        print(f"RAG Engine (Groq/Llama3) initialized.")

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        pages = []
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            text = re.sub(r'\n{3,}', '\n\n', text).strip()
            if text:
                pages.append({"page": page_num + 1, "text": text})
        doc.close()
        return pages

    def chunk_text(self, text: str, page_num: int) -> List[Dict]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            if end < len(text):
                boundary = max(text.rfind('. ', start, end), text.rfind('\n', start, end))
                if boundary > start + CHUNK_SIZE // 2:
                    end = boundary + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page_num})
            start = end - CHUNK_OVERLAP
        return chunks

    def ingest_pdf(self, pdf_path: str, doc_id: Optional[str] = None) -> Dict:
        pdf_name = Path(pdf_path).name
        doc_id = doc_id or pdf_name

        existing = self.collection.get(where={"source": doc_id})
        if existing["ids"]:
            return {"status": "already_exists", "chunks": len(existing["ids"])}

        pages = self.extract_text_from_pdf(pdf_path)
        all_chunks = []
        for page_data in pages:
            all_chunks.extend(self.chunk_text(page_data["text"], page_data["page"]))

        ids, documents, metadatas = [], [], []
        for i, chunk in enumerate(all_chunks):
            ids.append(f"{doc_id}_{i}")
            documents.append(chunk["text"])
            metadatas.append({"source": doc_id, "page": chunk["page"]})

        BATCH_SIZE = 50
        for i in tqdm(range(0, len(ids), BATCH_SIZE), desc="Ingesting"):
            self.collection.add(
                ids=ids[i:i+BATCH_SIZE],
                documents=documents[i:i+BATCH_SIZE],
                metadatas=metadatas[i:i+BATCH_SIZE]
            )
        return {"status": "success", "document": doc_id, "pages": len(pages), "chunks": len(all_chunks)}

    def retrieve(self, query: str, source_filter: Optional[str] = None, top_k: int = TOP_K) -> List[Dict]:
        where_clause = {"source": source_filter} if source_filter else None
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            where=where_clause,
            include=["documents", "metadatas", "distances"]
        )
        chunks = []
        if not results["documents"] or not results["documents"][0]: return []
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            chunks.append({"text": doc, "page": meta["page"], "score": round(1 - dist, 4)})
        return chunks

    def query(self, question: str, source_filter: Optional[str] = None) -> Dict:
        chunks = self.retrieve(question, source_filter=source_filter)
        if not chunks:
            return {"answer": "No documents found.", "sources": [], "chunks_used": 0}

        context = "\n\n".join([f"[Page {c['page']}] {c['text']}" for c in chunks])

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ]
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": [{"page": c["page"], "score": c["score"]} for c in chunks],
            "chunks_used": len(chunks)
        }

    def query_stream(self, question: str, source_filter: Optional[str] = None):
        chunks = self.retrieve(question, source_filter=source_filter)
        context = "\n\n".join([f"[Page {c['page']}] {c['text']}" for c in chunks])

        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            stream=True
        )
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content

    def list_documents(self):
        if self.collection.count() == 0: return []
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return list({m["source"] for m in metas})

    def delete_document(self, doc_id: str):
        self.collection.delete(where={"source": doc_id})
        return {"deleted": doc_id}

    def clear_all(self):
        count = self.collection.count()
        self.chroma_client.delete_collection(COLLECTION_NAME)
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn
        )
        return {"deleted_chunks": count}