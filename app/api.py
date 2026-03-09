"""
api.py
------
REST API backend untuk RAG Chatbot menggunakan FastAPI.

Cara menjalankan:
    uvicorn app.api:app --reload --port 8000

Dokumentasi interaktif (Swagger):
    http://localhost:8000/docs
"""

import logging
import time
import sys
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent.parent))
from app.rag_pipeline import RAGChatbot


# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# INISIALISASI APP
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "RAG Chatbot API",
    description = """
## RAG Chatbot — LangChain + Ollama + ChromaDB

API ini memungkinkan kamu untuk:
- **POST /index** → Index dokumen PDF/TXT ke vector store
- **POST /ask**   → Tanya jawab berdasarkan dokumen
- **GET /health** → Cek status API

> Dibangun untuk portofolio AI/ML Engineer Intern
    """,
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc"
)

# Izinkan akses dari semua origin (untuk development)
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# State global
chatbot    : Optional[RAGChatbot] = None
is_indexing: bool                 = False


# ─────────────────────────────────────────────────────────────
# SCHEMA — struktur request dan response
# ─────────────────────────────────────────────────────────────
class IndexRequest(BaseModel):
    docs_dir     : str  = Field(default="./data",      description="Path folder dokumen")
    chroma_dir   : str  = Field(default="./chroma_db", description="Path penyimpanan ChromaDB")
    force_reindex: bool = Field(default=False,         description="Paksa buat index ulang")

    class Config:
        json_schema_extra = {
            "example": {
                "docs_dir"     : "./data",
                "chroma_dir"   : "./chroma_db",
                "force_reindex": False
            }
        }


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Pertanyaan untuk chatbot")

    class Config:
        json_schema_extra = {
            "example": {"question": "Apa isi utama dari dokumen ini?"}
        }


class SourceDocument(BaseModel):
    source : str
    page   : str
    snippet: str


class AnswerResponse(BaseModel):
    question   : str
    answer     : str
    sources    : List[SourceDocument]
    latency_ms : float


class StatusResponse(BaseModel):
    status : str
    indexed: bool
    message: str


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model = StatusResponse,
    tags           = ["System"],
    summary        = "Cek status API"
)
def health_check():
    """Mengembalikan status API dan apakah chatbot sudah siap."""
    return StatusResponse(
        status  = "ok",
        indexed = chatbot is not None,
        message = "Chatbot siap digunakan" if chatbot else "Belum diindeks — panggil POST /index"
    )


@app.post(
    "/index",
    response_model = StatusResponse,
    tags           = ["Indexing"],
    summary        = "Index dokumen ke ChromaDB"
)
def index_documents(req: IndexRequest):
    """
    Memproses semua dokumen PDF/TXT di `docs_dir` dan
    menyimpan embeddings ke ChromaDB di `chroma_dir`.

    Jika index sudah ada dan `force_reindex=False`,
    index yang lama akan dimuat (lebih cepat).
    """
    global chatbot, is_indexing

    if is_indexing:
        raise HTTPException(status_code=409,
                            detail="Indexing sedang berjalan, harap tunggu.")

    is_indexing = True
    try:
        bot = RAGChatbot(docs_dir=req.docs_dir, chroma_dir=req.chroma_dir)

        if req.force_reindex:
            log.info("Force re-indexing ...")
            bot.index_documents()
        else:
            try:
                bot.load_existing_index()
                log.info("Index lama berhasil dimuat.")
            except FileNotFoundError:
                log.info("Index belum ada, membuat baru ...")
                bot.index_documents()

        chatbot = bot
        return StatusResponse(
            status  = "ok",
            indexed = True,
            message = f"Berhasil mengindeks dokumen dari '{req.docs_dir}'"
        )
    except Exception as e:
        log.error(f"Indexing gagal: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        is_indexing = False


@app.post(
    "/ask",
    response_model = AnswerResponse,
    tags           = ["Chat"],
    summary        = "Ajukan pertanyaan ke chatbot"
)
def ask_question(req: QuestionRequest):
    """
    Mengirim pertanyaan ke RAG pipeline.
    Chatbot akan mencari chunk relevan dari ChromaDB,
    lalu mengirimkannya ke Llama3 untuk dijawab.
    """
    if chatbot is None:
        raise HTTPException(
            status_code = 400,
            detail      = "Chatbot belum siap. Panggil POST /index terlebih dahulu."
        )

    try:
        t0     = time.time()
        result = chatbot.ask(req.question)
        ms     = round((time.time() - t0) * 1000, 2)

        log.info(f"Q: {req.question[:50]}... | {ms}ms")

        return AnswerResponse(
            question   = result["question"],
            answer     = result["answer"],
            sources    = [SourceDocument(**s) for s in result["sources"]],
            latency_ms = ms
        )
    except Exception as e:
        log.error(f"Error menjawab pertanyaan: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# JALANKAN LANGSUNG
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)