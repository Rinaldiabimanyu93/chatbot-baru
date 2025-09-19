import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI  # Untuk interaksi dengan Google Gemini
from langgraph.prebuilt import create_react_agent  # Untuk membuat ReAct agent
from langchain_core.messages import HumanMessage, AIMessage  # Untuk pemformatan pesan

# --- 1. Konfigurasi Halaman dan Judul ---
st.set_page_config(page_title="AI Chatbot", page_icon="💬", layout="wide")
st.title("💬 LangGraph ReAct Chatbot dengan Gemini Flash 2.5")
st.caption("Interaksi lebih pintar dan cepat dengan Gemini dan LangGraph")

# --- 2. Sidebar untuk Pengaturan ---
with st.sidebar:
    st.subheader("Pengaturan")
    
    # Menambahkan API key dengan input yang lebih rapi
    google_api_key = st.text_input("API Key Google AI", type="password")
    
    # Styling custom untuk slider Temperature
    st.markdown("""
    <style>
        .css-1kyxreq {
            font-size: 14px;
        }
        .stSlider input {
            display: block;
            margin: 10px 0;
        }
        .stTextInput input {
            font-size: 14px;
            border-radius: 8px;
        }
        .stTextInput label {
            font-size: 14px;
            color: #5c5c5c;
        }
        .stButton button {
            background-color: #5E81AC;
            color: white;
            border-radius: 8px;
            border: none;
        }
        .stButton button:hover {
            background-color: #4C6D91;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Temperature slider yang lebih rapi
    temperature = st.slider("Temperature (0.0 - 1.0)", 0.0, 1.0, 0.7, 0.1)

    # Tombol Reset Percakapan
    reset_button = st.button("Reset Percakapan", help="Hapus pesan sebelumnya dan mulai baru")

# --- 3. Inisialisasi API dan Agen ---
if not google_api_key:
    st.info("Silakan masukkan API Key Google AI di sidebar untuk memulai percakapan.", icon="🗝️")
    st.stop()

if ("agent" not in st.session_state) or (getattr(st.session_state, "_last_key", None) != google_api_key):
    try:
        # Inisialisasi LLM dengan API Key dan temperature
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            google_api_key=google_api_key, 
            temperature=temperature
        )
        
        # Membuat agen ReAct
        st.session_state.agent = create_react_agent(
            model=llm,
            tools=[],  # Tidak menggunakan tools eksternal di contoh ini
            prompt="Anda adalah asisten yang ramah dan membantu. Tanggapi secara jelas dan singkat."
        )
        
        # Simpan API key untuk perbandingan di kemudian waktu
        st.session_state._last_key = google_api_key
        st.session_state.pop("messages", None)  # Hapus riwayat pesan lama
    except Exception as e:
        st.error(f"Kesalahan API Key atau konfigurasi: {e}")
        st.stop()

# --- 4. Pengelolaan Riwayat Pesan ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if reset_button:
    # Menghapus riwayat pesan dan agen
    st.session_state.pop("agent", None)
    st.session_state.pop("messages", None)
    st.rerun()

# --- 5. Menampilkan Pesan Lama ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(f"<div style='background-color: #f0f4f8; padding: 10px; border-radius: 10px; max-width: 60%;'>{msg['content']}</div>", unsafe_allow_html=True)

# --- 6. Menangani Input Pengguna dan Komunikasi Agen ---
prompt = st.chat_input("Tanyakan sesuatu...")

if prompt:
    # Menambahkan pesan pengguna ke riwayat pesan
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Menampilkan pesan pengguna secara langsung
    with st.chat_message("user"):
        st.markdown(f"<div style='background-color: #cce7ff; padding: 10px; border-radius: 10px; max-width: 60%;'>{prompt}</div>", unsafe_allow_html=True)
    
    # Menampilkan indikator berpikir
    with st.spinner("Assistant is thinking..."):
        try:
            # Mengubah riwayat pesan ke format yang diharapkan oleh agen
            messages = []
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

            # Mengirim pesan ke agen untuk mendapatkan respons
            response = st.session_state.agent.invoke({"messages": messages})
            
            # Ambil jawaban dari respons agen
            if "messages" in response and len(response["messages"]) > 0:
                answer = response["messages"][-1].content
            else:
                answer = "Maaf, saya tidak dapat menghasilkan respons."

        except Exception as e:
            answer = f"Terjadi kesalahan: {e}"

    # --- 7. Verifikasi Jawaban untuk Mengurangi Halusinasi ---
    def verify_answer(answer):
        """Fungsi untuk memverifikasi jawaban dan meminimalkan halusinasi."""
        if "halusinasi" in answer.lower():  # Deteksi halusinasi sederhana
            return "Saya rasa jawaban ini tidak akurat, mari kita coba lagi."
        return answer

    # Terapkan verifikasi jawaban setelah mendapatkan respons agen
    final_answer = verify_answer(answer)

    # Menampilkan respons agen yang sudah diverifikasi
    with st.chat_message("assistant"):
        st.markdown(f"<div style='background-color: #d5f5e3; padding: 10px; border-radius: 10px; max-width: 60%;'>{final_answer}</div>", unsafe_allow_html=True)

    # Menambahkan respons agen ke riwayat pesan
    st.session_state.messages.append({"role": "assistant", "content": final_answer})
