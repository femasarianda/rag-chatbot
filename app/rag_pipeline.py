"""
rag_pipeline.py
---------------
Core module untuk Retrieval-Augmented Generation (RAG).
Tech Stack: LangChain, Ollama (Llama3), ChromaDB

Alur kerja:
  1. Load dokumen (PDF / TXT)
  2. Pecah teks menjadi chunks
  3. Buat embeddings → simpan ke ChromaDB
  4. Saat ada pertanyaan → cari chunk relevan → kirim ke LLM → jawab
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document


# ─────────────────────────────────────────────────────────────
# KONFIGURASI — ubah sesuai kebutuhan
# ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL       = os.getenv("LLM_MODEL",       "llama3")
EMBED_MODEL     = os.getenv("EMBED_MODEL",      "nomic-embed-text")
CHROMA_DIR      = os.getenv("CHROMA_DIR",       "./chroma_db")
DOCS_DIR        = os.getenv("DOCS_DIR",         "./data")

CHUNK_SIZE      = 1000   # karakter per chunk
CHUNK_OVERLAP   = 200    # tumpang tindih antar chunk


# ─────────────────────────────────────────────────────────────
# PROMPT — instruksi ke LLM
# ─────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""Kamu adalah asisten AI yang menjawab pertanyaan berdasarkan dokumen.

Gunakan HANYA informasi dari konteks di bawah untuk menjawab.
Jika jawabannya tidak ada dalam konteks, katakan:
"Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia."

Konteks:
{context}

Pertanyaan: {question}

Jawaban (gunakan Bahasa Indonesia yang jelas dan ringkas):"""
)


# ─────────────────────────────────────────────────────────────
# 1. LOAD DOKUMEN
# ─────────────────────────────────────────────────────────────
def load_documents(docs_path: str) -> List[Document]:
    """
    Membaca semua file PDF dan TXT dari sebuah folder.
    Mengembalikan list of LangChain Document objects.
    """
    path = Path(docs_path)

    if not path.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {docs_path}")

    documents = []

    # --- PDF ---
    for pdf in path.glob("**/*.pdf"):
        try:
            loader = PyPDFLoader(str(pdf))
            docs   = loader.load()
            documents.extend(docs)
            print(f"  [OK] PDF  : {pdf.name}  ({len(docs)} halaman)")
        except Exception as e:
            print(f"  [GAGAL] {pdf.name}: {e}")

    # --- TXT ---
    for txt in path.glob("**/*.txt"):
        try:
            loader = TextLoader(str(txt), encoding="utf-8")
            docs   = loader.load()
            documents.extend(docs)
            print(f"  [OK] TXT  : {txt.name}")
        except Exception as e:
            print(f"  [GAGAL] {txt.name}: {e}")

    print(f"\n  Total dokumen dimuat : {len(documents)}")
    return documents


# ─────────────────────────────────────────────────────────────
# 2. PECAH TEKS
# ─────────────────────────────────────────────────────────────
def split_documents(documents: List[Document]) -> List[Document]:
    """
    Memecah dokumen panjang menjadi potongan (chunks) kecil.
    Chunk kecil = embedding lebih akurat = jawaban lebih relevan.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators    = ["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"  Total chunks : {len(chunks)}")
    return chunks


# ─────────────────────────────────────────────────────────────
# 3. VECTOR STORE (ChromaDB)
# ─────────────────────────────────────────────────────────────
def build_vectorstore(chunks: List[Document],
                      persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Membuat embeddings dari setiap chunk dan menyimpannya ke ChromaDB.
    Embeddings = representasi angka dari teks (dipakai untuk pencarian semantik).
    """
    print(f"\n  Membuat embeddings dengan model : {EMBED_MODEL}")
    embeddings = OllamaEmbeddings(
        model    = EMBED_MODEL,
        base_url = OLLAMA_BASE_URL
    )

    vectorstore = Chroma.from_documents(
        documents         = chunks,
        embedding         = embeddings,
        persist_directory = persist_dir
    )
    vectorstore.persist()
    print(f"  Vector store disimpan di : {persist_dir}")
    return vectorstore


def load_vectorstore(persist_dir: str = CHROMA_DIR) -> Optional[Chroma]:
    """
    Memuat vector store yang sudah ada dari disk
    sehingga tidak perlu membuat ulang embeddings.
    """
    if not Path(persist_dir).exists():
        return None

    embeddings = OllamaEmbeddings(
        model    = EMBED_MODEL,
        base_url = OLLAMA_BASE_URL
    )
    vs = Chroma(
        persist_directory  = persist_dir,
        embedding_function = embeddings
    )
    print(f"  Vector store dimuat dari : {persist_dir}")
    return vs


# ─────────────────────────────────────────────────────────────
# 4. RAG CHAIN
# ─────────────────────────────────────────────────────────────
def build_rag_chain(vectorstore: Chroma) -> RetrievalQA:
    """
    Merangkai Retriever + LLM menjadi satu pipeline RAG.
    Retriever  → cari 4 chunk paling relevan dari ChromaDB
    LLM        → Ollama Llama3 lokal
    """
    llm = Ollama(
        model       = LLM_MODEL,
        base_url    = OLLAMA_BASE_URL,
        temperature = 0.1,   # rendah = jawaban lebih konsisten
        num_ctx     = 4096,
    )

    retriever = vectorstore.as_retriever(
        search_type   = "similarity",
        search_kwargs = {"k": 4}
    )

    chain = RetrievalQA.from_chain_type(
        llm                  = llm,
        chain_type           = "stuff",
        retriever            = retriever,
        return_source_documents = True,
        chain_type_kwargs    = {"prompt": RAG_PROMPT}
    )
    return chain


# ─────────────────────────────────────────────────────────────
# 5. KELAS UTAMA
# ─────────────────────────────────────────────────────────────
class RAGChatbot:
    """
    Kelas utama yang menggabungkan semua langkah RAG.

    Penggunaan:
        bot = RAGChatbot()
        bot.index_documents()          # pertama kali
        result = bot.ask("Apa itu AI?")
        print(result["answer"])
    """

    def __init__(self,
                 docs_dir   : str = DOCS_DIR,
                 chroma_dir : str = CHROMA_DIR):
        self.docs_dir    = docs_dir
        self.chroma_dir  = chroma_dir
        self.chain       = None
        self.vectorstore = None

    # ----------------------------------------------------------
    def index_documents(self):
        """Load, split, embed, simpan dokumen ke ChromaDB."""
        print("=" * 55)
        print("  Memulai indexing dokumen ...")
        print("=" * 55)

        docs = load_documents(self.docs_dir)
        if not docs:
            raise ValueError("Tidak ada dokumen yang berhasil dimuat!")

        chunks           = split_documents(docs)
        self.vectorstore = build_vectorstore(chunks, self.chroma_dir)
        self.chain       = build_rag_chain(self.vectorstore)

        print("\n  Indexing selesai! Chatbot siap digunakan.")

    # ----------------------------------------------------------
    def load_existing_index(self):
        """Muat index yang sudah ada tanpa proses ulang."""
        self.vectorstore = load_vectorstore(self.chroma_dir)
        if self.vectorstore is None:
            raise FileNotFoundError(
                "Index belum ada. Jalankan index_documents() terlebih dahulu."
            )
        self.chain = build_rag_chain(self.vectorstore)
        print("  Index berhasil dimuat!")

    # ----------------------------------------------------------
    def ask(self, question: str) -> dict:
        """
        Ajukan pertanyaan ke chatbot.

        Returns:
            dict dengan key: question, answer, sources
        """
        if self.chain is None:
            raise RuntimeError(
                "Chain belum siap. Panggil index_documents() atau load_existing_index()."
            )

        result = self.chain({"query": question})

        # Kumpulkan referensi sumber
        sources = []
        for doc in result.get("source_documents", []):
            sources.append({
                "source" : doc.metadata.get("source", "Unknown"),
                "page"   : doc.metadata.get("page", "N/A"),
                "snippet": doc.page_content[:200] + "..."
            })

        return {
            "question" : question,
            "answer"   : result["result"],
            "sources"  : sources
        }