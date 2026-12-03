import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.optimize import linprog

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="SmartFeed Malang | Formulasi Pakan Sapi",
    layout="wide"
)

# 2. Custom CSS: Soft Pastel Aurora (Pink, Lavender, Sky Blue, Sage) + Times New Roman
st.markdown("""
<style>
    /* Keyframe Animasi Aurora */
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

    /* Font Times New Roman (aman untuk ikon sistem Streamlit) */
    html, body, [class*="css"], p, h1, h2, h3, h4, label, input, textarea, select, button,
    div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"],
    div[data-testid="stMetricDelta"], div[data-testid="stCaptionContainer"],
    span[data-baseweb="tag"] {
        font-family: 'Times New Roman', Times, serif !important;
    }

    /* Latar Belakang Utama Aurora Lembut Bergerak */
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

    /* Sidebar Aurora Pastel Vertikal */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F1F8F5 0%, #F1F4FC 50%, #FCF2F7 100%);
        border-right: 1px solid #E3DCEB;
    }

    /* Hero Banner Aurora Mengalir */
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

    /* Kartu Glassmorphism Lembut */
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

    /* Metric Styling */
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

    /* Tag Multiselect Soft Lavender-Pink */
    span[data-baseweb="tag"] {
        background-color: #EFE2F7 !important;
        color: #4F3A61 !important;
        border-radius: 10px !important;
        border: 1px solid #DEC9EB !important;
    }

    /* Progress Bar Gradasi Aurora */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #E598B8 0%, #B49CE0 35%, #89BFE6 70%, #7FB69E 100%) !important;
        border-radius: 99px;
        transition: width 0.6s ease;
    }

    /* Tombol Download Aurora Pill */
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

    /* Tab Styling */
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
# Keamanan PIN Akses
pin = st.sidebar.text_input("Masukkan PIN Akses", type="password")
if pin != st.secrets["PIN_AKSES"]:
    st.markdown("""
    <div class="hero-box">
        <h1 class="hero-title">SmartFeed Malang: Akses Terbatas</h1>
        <p class="hero-sub">Masukkan PIN Akses pada panel di sebelah kiri untuk membuka sistem formulasi ransum.</p>
        <div class="hero-group">Kelompok B4 IPC Praktikum Nutrisi</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# 3. Load Dataset & Latih Model ML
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

# 4. Sidebar: Panel Input Peternak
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
    st.caption("Kelompok B4 IPC Praktikum Nutrisi")

# 5. Hero Header dengan Animasi Aurora
st.markdown("""
<div class="hero-box">
    <h1 class="hero-title">SmartFeed Malang: Formulasi Ransum Presisi</h1>
    <p class="hero-sub">Optimasi nutrisi dan biaya pakan sapi pedaging berbasis Machine Learning untuk wilayah Malang, Jawa Timur.</p>
    <div class="hero-group">Kelompok B4 IPC Praktikum Nutrisi</div>
</div>
""", unsafe_allow_html=True)

# 6. Prediksi Kebutuhan Nutrisi (Machine Learning)
input_df = pd.DataFrame([{"Bobot_Badan_kg": float(bobot), "Gen": gen, "Lingkungan": lingkungan}])
bk_req, pk_req, tdn_req = model.predict(input_df)[0]

# 7. Optimasi Takaran & Biaya Termurah (Linear Programming)
sub = df_pakan[df_pakan["Nama_Pakan"].isin(pakan_tersedia)].reset_index(drop=True)

tab1, tab2 = st.tabs(["Formulasi Ransum", "Database Pakan Malang"])

with tab1:
    if sub.empty or not {"Hijauan", "Konsentrat"}.issubset(set(sub["Kategori"])):
        st.warning("Pilih minimal 1 bahan Hijauan dan 1 bahan Konsentrat pada panel sebelah kiri.")
    else:
        c = (sub["Harga_Rp_kg_Segar"] / (sub["BK_Persen"] / 100.0)).values
        pk = (sub["PK_Persen_BK"] / 100.0).values
        tdn = (sub["TDN_Persen_BK"] / 100.0).values
        hijauan = (sub["Kategori"] == "Hijauan").astype(float).values

        A_ub = [-np.ones(len(sub)), np.ones(len(sub)), -pk, -tdn, -hijauan, hijauan]
        b_ub = [-0.95 * bk_req, 1.05 * bk_req, -pk_req, -tdn_req, -0.40 * bk_req, 0.70 * bk_req]
        bounds = [(0, 0.70 * bk_req) if k == "Hijauan" else (0, 0.60 * bk_req) for k in sub["Kategori"]]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if res.success:
            sub["Takaran_BK_kg"] = np.round(res.x, 2)
            sub["Takaran_Segar_kg"] = np.round(res.x / (sub["BK_Persen"] / 100.0), 2)
            sub["Biaya_Rp"] = np.round(sub["Takaran_Segar_kg"] * sub["Harga_Rp_kg_Segar"]).astype(int)

            hasil = sub[sub["Takaran_BK_kg"] > 0.05].copy()
            total_segar = hasil["Takaran_Segar_kg"].sum()
            total_biaya = hasil["Biaya_Rp"].sum()
            hasil["Porsi_%"] = np.round((hasil["Takaran_Segar_kg"] / total_segar) * 100, 1)

            # Baris Kartu KPI
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                with st.container(border=True):
                    st.metric("Target Bahan Kering", f"{bk_req:.2f} kg", "per ekor / hari")
            with k2:
                with st.container(border=True):
                    st.metric("Target Protein Kasar", f"{pk_req:.2f} kg", f"{(pk_req/bk_req)*100:.1f}% dari BK")
            with k3:
                with st.container(border=True):
                    st.metric("Target Energi (TDN)", f"{tdn_req:.2f} kg", f"{(tdn_req/bk_req)*100:.1f}% dari BK")
            with k4:
                with st.container(border=True):
                    st.metric(
                        "Biaya Pakan / Hari",
                        f"Rp {total_biaya:,}",
                        f"Total {jumlah_sapi} ekor: Rp {total_biaya * jumlah_sapi:,}"
                    )

            col_kiri, col_kanan = st.columns([1.35, 1])

            with col_kiri:
                with st.container(border=True):
                    st.subheader("Takaran Pakan Harian (Siap Timbang)")
                    tampil = hasil[["Nama_Pakan", "Kategori", "Takaran_Segar_kg", "Takaran_BK_kg", "Porsi_%", "Biaya_Rp"]]
                    st.dataframe(
                        tampil,
                        hide_index=True,
                        column_config={
                            "Nama_Pakan": "Bahan Pakan",
                            "Takaran_Segar_kg": st.column_config.NumberColumn("Segar (kg)", format="%.2f kg"),
                            "Takaran_BK_kg": st.column_config.NumberColumn("BK (kg)", format="%.2f kg"),
                            "Porsi_%": st.column_config.ProgressColumn("Porsi Ransum", format="%.1f%%", min_value=0, max_value=100),
                            "Biaya_Rp": st.column_config.NumberColumn("Biaya", format="Rp %d"),
                        }
                    )
                    st.caption(f"Total berat pakan segar: {total_segar:.2f} kg / ekor / hari")

                    csv_data = tampil.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Unduh Jadwal Takaran (CSV)",
                        data=csv_data,
                        file_name=f"ransum_{gen.split()[0]}_{bobot}kg.csv",
                        mime="text/csv"
                    )

            with col_kanan:
                with st.container(border=True):
                    st.subheader("Visualisasi Komposisi (kg)")
                    chart_df = hasil.set_index("Nama_Pakan")[["Takaran_Segar_kg", "Takaran_BK_kg"]]
                    chart_df.columns = ["Berat Segar (kg)", "Bahan Kering (kg)"]
                    st.bar_chart(chart_df, color=["#E295B5", "#8AC0E4"])

                with st.container(border=True):
                    st.subheader("Cek Kecukupan Nutrisi")
                    bk_akt = hasil["Takaran_BK_kg"].sum()
                    pk_akt = (hasil["Takaran_BK_kg"] * (hasil["PK_Persen_BK"] / 100.0)).sum()
                    tdn_akt = (hasil["Takaran_BK_kg"] * (hasil["TDN_Persen_BK"] / 100.0)).sum()

                    st.write(f"Bahan Kering (BK): {bk_akt:.2f} / {bk_req:.2f} kg")
                    st.progress(min(bk_akt / bk_req, 1.0))
                    st.write(f"Protein Kasar (PK): {pk_akt:.2f} / {pk_req:.2f} kg")
                    st.progress(min(pk_akt / pk_req, 1.0))
                    st.write(f"Energi (TDN): {tdn_akt:.2f} / {tdn_req:.2f} kg")
                    st.progress(min(tdn_akt / tdn_req, 1.0))
        else:
            st.error("Kombinasi bahan pakan terpilih belum cukup memenuhi kebutuhan PK/TDN sapi ini. Tambahkan sumber protein tinggi seperti Ampas Tahu Segar, Pollard Gandum, atau Bungkil Kopra.")

with tab2:
    with st.container(border=True):
        st.subheader("Referensi Kandungan Nutrisi dan Harga Pakan Lokal Malang")
        st.dataframe(
            df_pakan,
            hide_index=True,
            column_config={
                "BK_Persen": st.column_config.NumberColumn("BK (%)", format="%.1f%%"),
                "PK_Persen_BK": st.column_config.NumberColumn("PK (% BK)", format="%.1f%%"),
                "TDN_Persen_BK": st.column_config.NumberColumn("TDN (% BK)", format="%.1f%%"),
                "SK_Persen_BK": st.column_config.NumberColumn("SK (% BK)", format="%.1f%%"),
                "Harga_Rp_kg_Segar": st.column_config.NumberColumn("Harga Segar", format="Rp %d/kg"),
            }
        )
