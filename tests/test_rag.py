"""
test_rag.py
-----------
Unit tests untuk RAG Chatbot Pipeline.

Cara menjalankan:
    pytest tests/ -v
    pytest tests/ -v --tb=short    (ringkas jika ada error)
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))


# ─────────────────────────────────────────────────────────────
# FIXTURES — data / objek yang dipakai ulang di banyak test
# ─────────────────────────────────────────────────────────────
@pytest.fixture
def sample_txt_dir(tmp_path):
    """Membuat folder sementara berisi satu file TXT untuk testing."""
    content = (
        "Kecerdasan Buatan (AI) adalah simulasi kecerdasan manusia oleh mesin.\n"
        "Machine Learning memungkinkan sistem belajar dari data tanpa diprogram eksplisit.\n"
        "Deep Learning menggunakan neural network berlapis untuk tugas kompleks.\n"
        "LangChain adalah framework untuk membangun aplikasi berbasis LLM.\n"
        "ChromaDB adalah vector database open-source untuk menyimpan embeddings.\n"
        "Ollama memungkinkan menjalankan model LLM secara lokal di komputer sendiri.\n"
    )
    (tmp_path / "ai_intro.txt").write_text(content, encoding="utf-8")
    return str(tmp_path)


@pytest.fixture
def empty_dir(tmp_path):
    """Folder kosong untuk menguji kondisi edge case."""
    return str(tmp_path)


# ─────────────────────────────────────────────────────────────
# TEST GROUP 1 — Document Loading
# ─────────────────────────────────────────────────────────────
class TestDocumentLoading:

    def test_berhasil_load_file_txt(self, sample_txt_dir):
        """File TXT harus berhasil dimuat."""
        from app.rag_pipeline import load_documents
        docs = load_documents(sample_txt_dir)
        assert len(docs) > 0

    def test_setiap_doc_punya_page_content(self, sample_txt_dir):
        """Setiap dokumen harus punya konten teks."""
        from app.rag_pipeline import load_documents
        docs = load_documents(sample_txt_dir)
        for doc in docs:
            assert doc.page_content.strip() != ""

    def test_folder_tidak_ada_raise_error(self):
        """Folder tidak ada harus raise FileNotFoundError."""
        from app.rag_pipeline import load_documents
        with pytest.raises(FileNotFoundError):
            load_documents("/folder/tidak/ada/sama/sekali")

    def test_folder_kosong_return_list_kosong(self, empty_dir):
        """Folder kosong harus menghasilkan list kosong."""
        from app.rag_pipeline import load_documents
        docs = load_documents(empty_dir)
        assert docs == []


# ─────────────────────────────────────────────────────────────
# TEST GROUP 2 — Text Splitting
# ─────────────────────────────────────────────────────────────
class TestTextSplitting:

    def test_jumlah_chunks_lebih_banyak_dari_docs(self, sample_txt_dir):
        """Jumlah chunks harus >= jumlah dokumen asli."""
        from app.rag_pipeline import load_documents, split_documents
        docs   = load_documents(sample_txt_dir)
        chunks = split_documents(docs)
        assert len(chunks) >= len(docs)

    def test_chunks_tidak_melebihi_batas_ukuran(self, sample_txt_dir):
        """Ukuran setiap chunk tidak boleh jauh melebihi CHUNK_SIZE."""
        from app.rag_pipeline import load_documents, split_documents, CHUNK_SIZE
        docs   = load_documents(sample_txt_dir)
        chunks = split_documents(docs)
        for chunk in chunks:
            # Toleransi 1.5x karena ada overlap
            assert len(chunk.page_content) <= CHUNK_SIZE * 1.5

    def test_setiap_chunk_punya_metadata_source(self, sample_txt_dir):
        """Setiap chunk harus punya metadata 'source'."""
        from app.rag_pipeline import load_documents, split_documents
        docs   = load_documents(sample_txt_dir)
        chunks = split_documents(docs)
        for chunk in chunks:
            assert "source" in chunk.metadata


# ─────────────────────────────────────────────────────────────
# TEST GROUP 3 — RAGChatbot Class
# ─────────────────────────────────────────────────────────────
class TestRAGChatbot:

    def test_inisialisasi_default(self):
        """RAGChatbot harus bisa dibuat tanpa argumen."""
        from app.rag_pipeline import RAGChatbot
        bot = RAGChatbot()
        assert bot.chain is None
        assert bot.vectorstore is None

    def test_inisialisasi_dengan_path_custom(self):
        """RAGChatbot harus menyimpan path yang diberikan."""
        from app.rag_pipeline import RAGChatbot
        bot = RAGChatbot(docs_dir="./dokumen", chroma_dir="./db")
        assert bot.docs_dir   == "./dokumen"
        assert bot.chroma_dir == "./db"

    def test_ask_sebelum_init_raise_error(self):
        """ask() sebelum index harus raise RuntimeError."""
        from app.rag_pipeline import RAGChatbot
        bot = RAGChatbot()
        with pytest.raises(RuntimeError):
            bot.ask("Apa itu machine learning?")

    def test_load_index_tidak_ada_raise_error(self):
        """load_existing_index() jika folder tidak ada harus raise error."""
        from app.rag_pipeline import RAGChatbot
        bot = RAGChatbot(chroma_dir="./db_yang_tidak_ada_12345")
        with pytest.raises(FileNotFoundError):
            bot.load_existing_index()

    @patch("app.rag_pipeline.load_vectorstore")
    @patch("app.rag_pipeline.build_rag_chain")
    def test_load_existing_index_berhasil(self, mock_chain, mock_vs):
        """load_existing_index() dengan mock harus berhasil."""
        from app.rag_pipeline import RAGChatbot
        mock_vs.return_value    = MagicMock()
        mock_chain.return_value = MagicMock()

        bot = RAGChatbot()
        bot.load_existing_index()

        assert bot.vectorstore is not None
        assert bot.chain       is not None

    @patch("app.rag_pipeline.load_vectorstore")
    @patch("app.rag_pipeline.build_rag_chain")
    def test_ask_mengembalikan_dict_lengkap(self, mock_chain, mock_vs):
        """ask() harus mengembalikan dict dengan key question, answer, sources."""
        from app.rag_pipeline import RAGChatbot

        # Setup mock chain
        mock_chain_instance = MagicMock()
        mock_chain_instance.return_value = {
            "result"          : "Machine Learning adalah cabang AI.",
            "source_documents": []
        }
        mock_chain.return_value = mock_chain_instance
        mock_vs.return_value    = MagicMock()

        bot = RAGChatbot()
        bot.load_existing_index()
        bot.chain = mock_chain_instance

        result = bot.ask("Apa itu Machine Learning?")

        assert "question" in result
        assert "answer"   in result
        assert "sources"  in result
        assert isinstance(result["sources"], list)


# ─────────────────────────────────────────────────────────────
# TEST GROUP 4 — FastAPI Endpoints
# ─────────────────────────────────────────────────────────────
class TestAPI:

    @pytest.fixture
    def client(self):
        """Membuat test client FastAPI."""
        from fastapi.testclient import TestClient
        from app.api import app
        return TestClient(app)

    def test_health_check_status_ok(self, client):
        """GET /health harus mengembalikan status ok."""
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_indexed_false_saat_belum_index(self, client):
        """GET /health indexed harus False sebelum index."""
        r = client.get("/health")
        assert r.json()["indexed"] == False

    def test_ask_sebelum_index_return_400(self, client):
        """POST /ask sebelum index harus return 400."""
        r = client.post("/ask", json={"question": "Apa itu AI?"})
        assert r.status_code == 400

    def test_ask_pertanyaan_terlalu_pendek_return_422(self, client):
        """POST /ask dengan pertanyaan < 3 karakter harus return 422."""
        r = client.post("/ask", json={"question": "ab"})
        assert r.status_code == 422

    def test_ask_tanpa_field_question_return_422(self, client):
        """POST /ask tanpa field question harus return 422."""
        r = client.post("/ask", json={})
        assert r.status_code == 422

    def test_docs_endpoint_tersedia(self, client):
        """GET /docs (Swagger UI) harus tersedia."""
        r = client.get("/docs")
        assert r.status_code == 200


# ─────────────────────────────────────────────────────────────
# JALANKAN LANGSUNG
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])