# ============================================
# PROJECT NLP: Aplikasi Terjemahan Dua Arah 🇮🇩↔️🇬🇧
# --------------------------------------------
# Dibuat oleh: Eko Widyantoro HS
# Untuk: Tugas Mata Kuliah Natural Language Processing (NLP)
# Teknologi: Python + Hugging Face + Streamlit
# ============================================

import streamlit as st
from transformers import MarianMTModel, MarianTokenizer

# ============================================
# PENTING: set_page_config harus di sini, sebelum Streamlit command lainnya
# ============================================
st.set_page_config(
    page_title="Aplikasi Terjemahan NLP Dua Arah",
    page_icon="🌐",
    layout="centered"
)

# ==============================
# 1. Load Model & Tokenizer
# ==============================
@st.cache_resource
def load_translation_models():
    # Model Indonesia -> Inggris
    model_name_id_en = "Helsinki-NLP/opus-mt-id-en"
    tokenizer_id_en = MarianTokenizer.from_pretrained(model_name_id_en)
    model_id_en = MarianMTModel.from_pretrained(model_name_id_en)

    # Model Inggris -> Indonesia
    model_name_en_id = "Helsinki-NLP/opus-mt-en-id"
    tokenizer_en_id = MarianTokenizer.from_pretrained(model_name_en_id)
    model_en_id = MarianMTModel.from_pretrained(model_name_en_id)

    return model_id_en, tokenizer_id_en, model_en_id, tokenizer_en_id

model_id_en, tokenizer_id_en, model_en_id, tokenizer_en_id = load_translation_models()

# ==============================
# 2. Fungsi Terjemahan
# ==============================
def translate_text(text, direction):
    if not text.strip():
        return "⚠️ Silakan masukkan teks terlebih dahulu."

    if direction == "id-en":
        tokenizer, model = tokenizer_id_en, model_id_en
    else:
        tokenizer, model = tokenizer_en_id, model_en_id

    batch = tokenizer([text], return_tensors="pt", padding=True)
    gen = model.generate(**batch, max_length=256)
    result = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
    return result

# ==============================
# 3. Tampilan Aplikasi Streamlit
# ==============================
st.markdown("""
# 🌐 Aplikasi Terjemahan NLP Dua Arah 🇮🇩 ↔️ 🇬🇧  
Dibuat dengan model **MarianMT (Helsinki-NLP)** menggunakan dataset **OPUS100**.  
Cocok untuk tugas kuliah NLP 🎓.
""")

direction = st.radio(
    "Pilih arah terjemahan:",
    ["Indonesia ➜ Inggris", "Inggris ➜ Indonesia"]
)

text_input = st.text_area("Masukkan teks di sini:", height=150, placeholder="Contoh: Saya sangat lapar hari ini.")

if st.button("Terjemahkan 🔄"):
    with st.spinner("Menerjemahkan... Mohon tunggu sebentar ⏳"):
        if direction == "Indonesia ➜ Inggris":
            result = translate_text(text_input, "id-en")
        else:
            result = translate_text(text_input, "en-id")

    st.success("✅ Hasil Terjemahan:")
    st.write(f"**{result}**")

# ==============================
# 4. Info Tambahan di Sidebar
# ==============================
st.sidebar.title("📘 Tentang Project")
st.sidebar.info("""
**Nama Project:**  
Aplikasi Terjemahan Dua Arah (NLP)

**Teknologi:**  
- Python  
- Hugging Face Transformers  
- Streamlit

**Model yang digunakan:**  
- `Helsinki-NLP/opus-mt-id-en`  
- `Helsinki-NLP/opus-mt-en-id`

**Dosen Pengampu:**  
[Dr. Sadjarwo, S.ST, MT]

**Dibuat oleh:**  
[Eko Widyantoro HS & 241012000013]
""")
