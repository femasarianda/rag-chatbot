# 🤖 RAG Chatbot — LangChain + Ollama + ChromaDB

Chatbot AI yang menjawab pertanyaan dari dokumen PDF/TXT kamu,
berjalan **100% lokal** menggunakan Ollama (Llama3) — tanpa biaya API, tanpa internet.

---

## 🎯 Fitur

| Fitur | Keterangan |
|---|---|
| 📄 Multi-format | Mendukung PDF dan TXT |
| 🔍 Semantic Search | Pencarian berbasis makna, bukan sekadar kata kunci |
| 🏠 Fully Local | Semua proses di komputer sendiri, data tidak keluar |
| 📚 Source Citation | Setiap jawaban disertai sumber halaman dokumen |
| 🌐 REST API | FastAPI dengan Swagger docs interaktif |
| 🎈 Web UI | Antarmuka chat via Streamlit |
| 🧪 Unit Tests | Dilengkapi test suite dengan pytest |

---

## 🏗️ Arsitektur

```
┌──────────────────────────────────────────────────┐
│               User Interface                     │
│     Streamlit UI    │    FastAPI REST API         │
└─────────┬───────────┴──────────┬─────────────────┘
          ▼                      ▼
┌──────────────────────────────────────────────────┐
│               RAG Pipeline                       │
│                                                  │
│  Pertanyaan                                      │
│      │                                           │
│      ▼                                           │
│  [Embeddings] ──► [ChromaDB Search]              │
│                        │                         │
│                   4 chunk relevan                │
│                        │                         │
│                        ▼                         │
│              [Ollama Llama3 LLM]                 │
│                        │                         │
│                        ▼                         │
│              Jawaban + Sumber                    │
└──────────────────────────────────────────────────┘
```

---

## ⚙️ Tech Stack

| Komponen | Teknologi |
|---|---|
| LLM | Ollama + Llama3 |
| Embeddings | nomic-embed-text (via Ollama) |
| Vector Store | ChromaDB |
| Orkestrasi | LangChain |
| REST API | FastAPI + Pydantic |
| Web UI | Streamlit |
| Testing | Pytest |

---

## 🚀 Cara Menjalankan

### 1. Install dan jalankan Ollama

```bash
# Download dari https://ollama.ai lalu:
ollama pull llama3
ollama pull nomic-embed-text
```

### 2. Clone dan install dependencies

```bash
git clone https://github.com/[username]/rag-chatbot.git
cd rag-chatbot

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### 3. Siapkan dokumen

```bash
# Taruh file PDF atau TXT ke folder data/
mkdir data
# Salin dokumen kamu ke sini
```

### 4A. Jalankan Web UI (Streamlit)

```bash
streamlit run app/streamlit_app.py
# Buka: http://localhost:8501
```

### 4B. Jalankan REST API (FastAPI)

```bash
uvicorn app.api:app --reload --port 8000
# Swagger: http://localhost:8000/docs
```

### Contoh penggunaan API

```bash
# Index dokumen
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"docs_dir": "./data"}'

# Tanya chatbot
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Apa isi utama dari dokumen ini?"}'
```

---

## 🧪 Menjalankan Tests

```bash
pytest tests/ -v
```

---

## 📁 Struktur Project

```
rag-chatbot/
├── app/
│   ├── __init__.py
│   ├── rag_pipeline.py    ← Core RAG (LangChain + Ollama + ChromaDB)
│   ├── streamlit_app.py   ← Web chat interface
│   └── api.py             ← FastAPI REST backend
├── tests/
│   ├── __init__.py
│   └── test_rag.py        ← Unit tests (pytest)
├── data/                  ← Taruh dokumen PDF/TXT di sini
├── chroma_db/             ← Vector store (auto-generated)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 👤 Author

**[Nama Kamu]**
📧 email@example.com
🔗 [LinkedIn](https://linkedin.com/in/username) | [GitHub](https://github.com/username)