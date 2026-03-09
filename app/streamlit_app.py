"""
streamlit_app.py
----------------
Antarmuka web untuk RAG Chatbot menggunakan Streamlit.

Cara menjalankan:
    streamlit run app/streamlit_app.py
Lalu buka browser: http://localhost:8501
"""

import streamlit as st
import time
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from app.rag_pipeline import RAGChatbot


# ─────────────────────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "RAG Chatbot",
    page_icon  = "🤖",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# CSS tambahan
st.markdown("""
<style>
    /* Tombol utama */
    .stButton > button {
        background-color : #0057B8;
        color            : white;
        border-radius    : 8px;
        font-weight      : 600;
    }
    .stButton > button:hover {
        background-color : #003f8a;
    }
    /* Kartu sumber referensi */
    .source-card {
        background    : #f0f4ff;
        border-left   : 4px solid #0057B8;
        padding       : 0.6rem 1rem;
        margin        : 0.4rem 0;
        border-radius : 0 6px 6px 0;
        font-size     : 0.85rem;
    }
    /* Badge status */
    .status-aktif   { color: #22c55e; font-weight: 700; }
    .status-nonaktif{ color: #ef4444; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SESSION STATE — menyimpan data selama aplikasi berjalan
# ─────────────────────────────────────────────────────────────
if "chatbot"      not in st.session_state: st.session_state.chatbot      = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "indexed"      not in st.session_state: st.session_state.indexed      = False
if "doc_count"    not in st.session_state: st.session_state.doc_count    = 0


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Pengaturan")
    st.markdown("---")

    docs_dir   = st.text_input("📁 Folder Dokumen",  value="./data",
                               help="Path ke folder berisi file PDF/TXT")
    chroma_dir = st.text_input("🗄️ Folder ChromaDB", value="./chroma_db",
                               help="Tempat menyimpan vector store")

    st.markdown("---")
    st.markdown("**Langkah Pertama:**")

    # Tombol Index
    if st.button("🔄 Index Dokumen", use_container_width=True,
                 help="Proses dan simpan dokumen ke vector store"):
        with st.spinner("Sedang mengindeks... harap tunggu ⏳"):
            try:
                bot = RAGChatbot(docs_dir=docs_dir, chroma_dir=chroma_dir)
                bot.index_documents()
                st.session_state.chatbot = bot
                st.session_state.indexed = True
                st.success("✅ Indexing selesai!")
            except FileNotFoundError as e:
                st.error(f"❌ Folder tidak ditemukan:\n{e}")
            except ValueError as e:
                st.error(f"❌ {e}")
            except Exception as e:
                st.error(f"❌ Error tidak terduga:\n{e}")

    # Tombol Load Index
    if st.button("📂 Muat Index Lama", use_container_width=True,
                 help="Muat index yang sudah ada tanpa proses ulang"):
        with st.spinner("Memuat index..."):
            try:
                bot = RAGChatbot(docs_dir=docs_dir, chroma_dir=chroma_dir)
                bot.load_existing_index()
                st.session_state.chatbot = bot
                st.session_state.indexed = True
                st.success("✅ Index dimuat!")
            except FileNotFoundError as e:
                st.error(f"❌ {e}")
            except Exception as e:
                st.error(f"❌ {e}")

    st.markdown("---")

    # Indikator status
    if st.session_state.indexed:
        st.markdown('<p class="status-aktif">🟢 Chatbot Aktif</p>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-nonaktif">🔴 Belum Diinisialisasi</p>',
                    unsafe_allow_html=True)
        st.caption("Klik 'Index Dokumen' atau 'Muat Index Lama' untuk memulai.")

    st.markdown("---")

    # Hapus riwayat chat
    if st.button("🗑️ Hapus Riwayat Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Tech Stack:**")
    st.markdown("🦜 LangChain &nbsp;·&nbsp; 🦙 Ollama (Llama3)")
    st.markdown("🗃️ ChromaDB &nbsp;·&nbsp; 🎈 Streamlit")


# ─────────────────────────────────────────────────────────────
# HALAMAN UTAMA
# ─────────────────────────────────────────────────────────────
st.title("🤖 RAG Chatbot")
st.caption("Tanya apapun dari dokumen kamu — dijawab oleh AI lokal (Ollama + Llama3), tanpa internet.")
st.markdown("---")

# ── Tampilkan riwayat chat ──────────────────────────────────
if not st.session_state.chat_history:
    st.info(
        "💡 **Cara Pakai:**\n\n"
        "1. Taruh file PDF/TXT ke folder `data/`\n"
        "2. Klik **Index Dokumen** di sidebar kiri\n"
        "3. Ketik pertanyaan di kolom bawah\n\n"
        "Contoh pertanyaan: *'Apa isi utama dokumen ini?'*"
    )

for entry in st.session_state.chat_history:
    # Pesan pengguna
    with st.chat_message("user"):
        st.markdown(entry["question"])

    # Jawaban bot
    with st.chat_message("assistant"):
        st.markdown(entry["answer"])

        # Tampilkan sumber jika ada
        if entry.get("sources"):
            with st.expander(f"📚 Sumber Referensi ({len(entry['sources'])} dokumen)", expanded=False):
                for src in entry["sources"]:
                    nama_file = Path(src["source"]).name
                    st.markdown(f"""
<div class="source-card">
📄 <b>{nama_file}</b> — Halaman {src['page']}<br>
<span style="color:#555">{src['snippet']}</span>
</div>""", unsafe_allow_html=True)

        # Tampilkan waktu respons
        if entry.get("elapsed"):
            st.caption(f"⏱️ Waktu respons: {entry['elapsed']}")


# ── Input pertanyaan ────────────────────────────────────────
question = st.chat_input("Ketik pertanyaan kamu di sini...")

if question:
    if not st.session_state.indexed or st.session_state.chatbot is None:
        st.warning("⚠️ Harap klik **Index Dokumen** atau **Muat Index Lama** di sidebar terlebih dahulu.")
    else:
        with st.spinner("🔍 Sedang mencari jawaban..."):
            try:
                t0     = time.time()
                result = st.session_state.chatbot.ask(question)
                result["elapsed"] = f"{time.time() - t0:.1f} detik"
                st.session_state.chat_history.append(result)
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {e}")