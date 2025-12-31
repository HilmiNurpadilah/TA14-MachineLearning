import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Housing Price Predictor | TA-14",
    page_icon="🏠",
    layout="wide",
)

# =========================
# CUSTOM CSS (ESTETIK)
# =========================
CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1, h2, h3 { letter-spacing: -0.3px; }
.card {
  background: rgba(255,255,255,0.85);
  border-radius: 18px;
  padding: 20px;
  box-shadow: 0 10px 25px rgba(0,0,0,0.08);
  margin-bottom: 1rem;
}
.big-number {
  font-size: 2.4rem;
  font-weight: 800;
  margin-top: 0.3rem;
}
.muted { color: rgba(0,0,0,0.6); }
.badge {
  display: inline-block;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  background: rgba(0,0,0,0.08);
  font-size: 0.85rem;
  margin-right: 0.35rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================
# HELPERS
# =========================
def format_price(x: float, multiplier: float = 1.0) -> str:
    x = float(x) * float(multiplier)
    return "{:,.0f}".format(x).replace(",", ".")

def load_model(path: str):
    p = Path(path)
    if not p.exists():
        return None
    return joblib.load(p)

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("⚙️ Pengaturan")

    model_path = st.text_input(
        "Path model (.joblib)",
        value="xgb_housing_model.joblib"
    )

    scale_label = st.selectbox(
        "Skala tampilan harga",
        ["x1 (dataset)", "x1.000", "x1.000.000"],
        index=1
    )

    scale_map = {
        "x1 (dataset)": 1,
        "x1.000": 1_000,
        "x1.000.000": 1_000_000
    }
    price_multiplier = scale_map[scale_label]

    st.caption("Gunakan skala agar harga terlihat realistis sesuai konteks.")

    st.divider()
    st.subheader("ℹ️ Tentang Model")
    st.write(
        "Model menggunakan **XGBoost Regressor** "
        "dengan preprocessing OneHotEncoder "
        "sesuai dataset Housing (TA-14)."
    )
    st.caption("Prediksi adalah estimasi berbasis data latih.")

# =========================
# LOAD MODEL
# =========================
model = load_model(model_path)
if model is None:
    st.error("❌ Model tidak ditemukan. Pastikan file `.joblib` tersedia.")
    st.stop()

# =========================
# HEADER
# =========================
st.title("🏠 Housing Price Predictor")
st.markdown(
    '<span class="badge">TA-14</span>'
    '<span class="badge">XGBoost</span>'
    '<span class="badge">Streamlit</span>',
    unsafe_allow_html=True
)
st.write("Masukkan spesifikasi rumah, lalu klik **Prediksi Harga**.")

# =========================
# LAYOUT
# =========================
left, right = st.columns([1.1, 0.9], gap="large")

# =========================
# INPUT
# =========================
with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧾 Spesifikasi Rumah")

    c1, c2 = st.columns(2)
    with c1:
        area = st.number_input("Luas bangunan (area)", 500, 30000, 4600, step=50)
        bedrooms = st.number_input("Kamar tidur", 1, 10, 3)
        bathrooms = st.number_input("Kamar mandi", 1, 10, 1)
    with c2:
        stories = st.number_input("Jumlah lantai", 1, 10, 2)
        parking = st.number_input("Kapasitas parkir", 0, 10, 1)

    st.markdown("#### Fasilitas")

    d1, d2, d3 = st.columns(3)
    with d1:
        mainroad = st.selectbox("Akses jalan utama", ["yes", "no"])
        guestroom = st.selectbox("Ruang tamu", ["no", "yes"])
    with d2:
        basement = st.selectbox("Basement", ["no", "yes"])
        hotwaterheating = st.selectbox("Pemanas air", ["no", "yes"])
    with d3:
        airconditioning = st.selectbox("AC", ["no", "yes"])
        prefarea = st.selectbox("Area favorit", ["no", "yes"])

    furnishingstatus = st.selectbox(
        "Status furnitur",
        ["semi-furnished", "furnished", "unfurnished"]
    )

    input_df = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus,
    }])

    st.markdown("#### Ringkasan Input")
    st.dataframe(input_df, use_container_width=True, hide_index=True)

    predict = st.button("🚀 Prediksi Harga", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# OUTPUT
# =========================
with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Hasil Prediksi")

    if predict:
        pred = model.predict(input_df)[0]

        st.markdown(
            f'<div class="big-number">{format_price(pred, price_multiplier)}</div>',
            unsafe_allow_html=True
        )
        st.caption("Harga ditampilkan tanpa mata uang, mengikuti skala yang dipilih.")

        low, high = pred * 0.9, pred * 1.1
        st.markdown(
            f"<span class='muted'>Rentang indikatif:</span> "
            f"<b>{format_price(low, price_multiplier)}</b> — "
            f"<b>{format_price(high, price_multiplier)}</b>",
            unsafe_allow_html=True
        )

        st.divider()
        st.markdown("#### Interpretasi Singkat")
        st.write(
            "- Prediksi dipengaruhi kuat oleh **bathrooms**, **area**, dan **fasilitas AC**.\n"
            "- RMSE model sekitar **±1.04 juta (skala dataset)**.\n"
            "- Gunakan hasil sebagai **estimasi**, bukan harga final."
        )
    else:
        st.info("Isi spesifikasi di kiri lalu klik **Prediksi Harga**.")
        st.caption("Coba ubah *area* atau *bathrooms* untuk melihat dampaknya.")

    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.caption("© TA-14 | Hilmi Nurpadilah — XGBoost Housing Price Predictor")