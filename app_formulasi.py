import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.optimize import linprog

st.set_page_config(
    page_title="SmartFeed Malang | Formulasi Pakan Sapi",
    layout="wide"
)

st.markdown("""
<style>
    @keyframes auroraDrift {
        0% { background-position: 0% 50%; }
        25% { background-position: 50% 100%; }
        50% { background-position: 100% 50%; }
        75% { background-position: 50% 0%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }

    html, body, [class*="css"], p, h1, h2, h3, h4, label, input, textarea, select, button,
    div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"],
    div[data-testid="stMetricDelta"], div[data-testid="stCaptionContainer"],
    span[data-baseweb="tag"] {
        font-family: 'Times New Roman', Times, serif !important;
    }

    .stApp {
        background: linear-gradient(
            -45deg,
            #FFF6F9,
            #F4EFFC,
            #ECF6FD,
            #EFF8F4,
            #F8EFFA
        );
        background-size: 400% 400%;
        animation: auroraDrift 18s ease infinite;
        color: #36323B;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F1F8F5 0%, #F1F4FC 50%, #FCF2F7 100%);
        border-right: 1px solid #E3DCEB;
    }

    .hero-box {
        background: linear-gradient(
            -45deg,
            #F7D6E4,
            #E4D7F5,
            #D5E9F8,
            #D4ECE1,
            #EAD8F4
        );
        background-size: 400% 400%;
        animation: auroraDrift 11s ease infinite, fadeInUp 0.6s ease-out;
        padding: 1.8rem 2.1rem;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.9);
        box-shadow: 0 10px 30px rgba(176, 156, 204, 0.16);
        margin-bottom: 1.4rem;
    }
    .hero-title {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #364B5E;
    }
    .hero-sub {
        margin: 0.45rem 0 0.8rem 0;
        font-size: 1rem;
        color: #574E63;
    }
    .hero-group {
        display: inline-block;
        background: rgba(255, 255, 255, 0.82);
        color: #463D52;
        font-size: 0.92rem;
        font-weight: 700;
        padding: 0.35rem 0.95rem;
        border-radius: 8px;
        border: 1px solid #DDD2EA;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.82) !important;
        backdrop-filter: blur(10px);
        border: 1px solid #E5DFEE !important;
        border-radius: 18px !important;
        box-shadow: 0 6px 20px rgba(162, 150, 189, 0.08);
        animation: fadeInUp 0.65s ease-out;
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 26px rgba(148, 172, 212, 0.18);
        border-color: #C9D9EE !important;
    }

    div[data-testid="stMetricLabel"] {
        color: #695B78 !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        color: #3B5F58 !important;
    }

    span[data-baseweb="tag"] {
        background-color: #EFE2F7 !important;
        color: #4F3A61 !important;
        border-radius: 10px !important;
        border: 1px solid #DEC9EB !important;
    }

    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #E598B8 0%, #B49CE0 35%, #89BFE6 70%, #7FB69E 100%) !important;
        border-radius: 99px;
        transition: width 0.6s ease;
    }

    div.stDownloadButton > button {
        background: linear-gradient(135deg, #DF92B2 0%, #AD98DC 50%, #83B8DC 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 99px !important;
        padding: 0.55rem 1.45rem !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        box-shadow: 0 4px 14px rgba(173, 152, 220, 0.35);
        transition: all 0.25s ease !important;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 8px 20px rgba(131, 184, 220, 0.42);
    }

    button[data-baseweb="tab"] {
        border-radius: 12px 12px 0 0 !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        color: #62586E !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #364B5E !important;
        border-bottom-color: #B49CE0 !important;
    }
</style>
""", unsafe_allow_html=True)
pin = st.sidebar.text_input("Masukkan PIN Akses", type="password")
if pin != st.secrets["PIN_AKSES"]:
    st.markdown("""
    <div class="hero-box">
        <h1 class="hero-title">SmartFeed Malang: Akses Terbatas</h1>
        <p class="hero-sub">Masukkan PIN Akses pada panel di sebelah kiri untuk membuka sistem formulasi ransum.</p>
        <div class="hero-group">Kelompok B3 IPC Praktikum Nutrisi</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

@st.cache_resource
def load_and_train():
    df_sapi = pd.read_excel("dataset_pakan_sapi_malang.xlsx", sheet_name="Dataset_Sapi_100")
    df_pakan = pd.read_excel("dataset_pakan_sapi_malang.xlsx", sheet_name="Data_Pakan_Malang")

    X = df_sapi[["Bobot_Badan_kg", "Gen", "Lingkungan"]]
    y = df_sapi[["Kebutuhan_BK_kg", "Kebutuhan_PK_kg", "Kebutuhan_TDN_kg"]]

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Gen", "Lingkungan"])],
        remainder="passthrough"
    )
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    model.fit(X, y)
    return df_sapi, df_pakan, model

df_sapi, df_pakan, model = load_and_train()

with st.sidebar:
    st.markdown("### Parameter Ternak")
    bobot = st.slider("Bobot Badan Sapi (kg)", 150, 800, 400, step=10)
    gen = st.selectbox("Gen / Bangsa Sapi", sorted(df_sapi["Gen"].unique()))
    lingkungan = st.selectbox("Wilayah Malang Raya", sorted(df_sapi["Lingkungan"].unique()))
    jumlah_sapi = st.number_input("Jumlah Sapi di Kandang (ekor)", min_value=1, max_value=500, value=1)

    st.divider()
    st.markdown("### Stok Pakan Lokal")
    pakan_tersedia = st.multiselect(
        "Pilih minimal 1 Hijauan dan 1 Konsentrat:",
        df_pakan["Nama_Pakan"].tolist(),
        default=[
            "Rumput Gajah / Odot",
            "Tebon Jagung Segar",
            "Dedak Padi Halus",
            "Ampas Tahu Segar",
            "Onggok / Ampas Singkong"
        ]
    )

    st.divider()
    st.caption("Kelompok B3 IPC Praktikum Nutrisi")

st.markdown("""
<div class="hero-box">
    <h1 class="hero-title">SmartFeed Malang: Formulasi Ransum Presisi</h1>
    <p class="hero-sub">Optimasi nutrisi dan biaya pakan sapi pedaging berbasis Machine Learning untuk wilayah Malang, Jawa Timur.</p>
    <div class="hero-group">Kelompok B3 IPC Praktikum Nutrisi</div>
</div>
""", unsafe_allow_html=True)

input_df = pd.DataFrame([{"Bobot_Badan_kg": float(bobot), "Gen": gen, "Lingkungan": lingkungan}])
bk_req, pk_req, tdn_req = model.predict(input_df)[0]

sub = df_pakan[df_pakan["Nama_Pakan"].isin(pakan_tersedia)].reset_index(drop=True)

tab1, tab2 = st.tabs(["Formulasi Ransum", "Database Pakan Malang"])

with tab1:
    if sub.empty or not {"Hijauan", "Konsentrat"}.issubset(set(sub["Kategori"])):
        st.warning("Pilih minimal 1 bahan Hijauan dan 1 bahan Konsentrat pada panel sebelah kiri.")
    else:
        c = (sub["Harga_Rp_kg_Segar"] / (sub["BK_Persen"] / 100.0)).values
        pk = (sub["PK_Persen_BK"] / 100.0).values
        tdn = (sub["TDN_Persen_BK"] / 100.0).values
        hijauan = (sub["Kategori"] == "Hijauan
