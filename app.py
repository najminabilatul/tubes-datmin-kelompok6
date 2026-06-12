
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
scaler    = joblib.load("models/scaler.pkl")
km        = joblib.load("models/kmeans.pkl")
gnb       = joblib.load("models/naive_bayes.pkl")
label_map = joblib.load("models/label_map.pkl")

st.title("🥗 Klasifikasi Kategori Gizi Makanan")
st.subheader("Analisis Kandungan Nutrisi Menggunakan Gaussian Naive Bayes")

st.markdown("""
Aplikasi ini menganalisis kandungan gizi makanan dan mengklasifikasikannya
ke dalam empat kategori: **Low-Calorie**, **Moderate**, **High-Calorie**, dan **Very High-Cal**.
""")

st.sidebar.header("Masukkan Data Nutrisi Makanan")
calories     = st.sidebar.number_input("Kalori (kkal)", min_value=0.0, value=200.0)
proteins     = st.sidebar.number_input("Protein (g)",  min_value=0.0, value=10.0)
fat          = st.sidebar.number_input("Lemak (g)",    min_value=0.0, value=5.0)
carbohydrate = st.sidebar.number_input("Karbohidrat (g)", min_value=0.0, value=30.0)

if st.sidebar.button("Prediksi Kategori"):
    input_data = np.array([[calories, proteins, fat, carbohydrate]])
    cluster_id = gnb.predict(input_data)[0]
    kategori   = label_map.get(cluster_id, "Unknown")

    st.success(f"✅ Kategori Gizi: **{kategori}**")
    st.info(f"Cluster ID: {cluster_id}")

    st.markdown("### Ringkasan Input")
    st.dataframe(pd.DataFrame({
        "Kalori": [calories], "Protein": [proteins],
        "Lemak": [fat], "Karbohidrat": [carbohydrate]
    }))
