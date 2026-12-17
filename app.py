
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from eda import tampilkan_eda, missing_values
from model import latih_model

st.set_page_config(
    page_title="Ames Housing Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Ames Housing Price Prediction")

st.write(
    "Aplikasi prediksi harga rumah di Ames, Iowa, Amerika Serikat "
    "menggunakan Machine Learning."
)

st.sidebar.title("Menu Utama")

menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "Dashboard",
        "Exploratory Data Analysis",
        "Model Performance",
        "Prediksi Harga Rumah"
    ]
)

dataset_path = Path(__file__).with_name("AmesHousing(2).xlsx")

try:
    df = pd.read_excel(dataset_path)
except FileNotFoundError:
    st.error(f"Dataset tidak ditemukan: {dataset_path}")
    st.stop()
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

try:
    hasil = latih_model(df)
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()


if menu == "Dashboard":

    hero_text, hero_image = st.columns([1.35, 1])

    with hero_text:
        st.header("Selamat Datang")
        st.subheader("Prediksi Harga Rumah Ames dengan Machine Learning")
        st.write(
            "Gunakan data properti untuk melihat estimasi harga rumah "
            "secara cepat, akurat, dan mudah dipahami."
        )
        st.info(
            "Pilih data rumah pada menu **Prediksi Harga Rumah** "
            "untuk melihat karakteristik dan estimasi harganya."
        )

    with hero_image:
        house_image = Path(__file__).with_name("assets") / "house.svg"
        st.image(house_image, width="stretch")

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", len(df))
    col2.metric("Jumlah Kolom", len(df.columns))
    col3.metric("Algoritma", "Random Forest")

    st.divider()

    feature1, feature2, feature3 = st.columns(3)

    feature1.markdown(
        "### 📊 Analisis Data\n"
        "Lihat statistik, distribusi harga, dan korelasi fitur."
    )
    feature2.markdown(
        "### 🤖 Model Prediksi\n"
        "Random Forest dilatih dari 82 fitur properti Ames."
    )
    feature3.markdown(
        "### 🏡 Estimasi Harga\n"
        "Pilih rumah dan dapatkan perkiraan harga secara instan."
    )

    st.subheader("Preview Dataset")

    st.dataframe(df.head(10), width="stretch")

    st.subheader("Informasi Dataset")

    st.write("Jumlah baris:", df.shape[0])
    st.write("Jumlah kolom:", df.shape[1])


elif menu == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Statistik Deskriptif")

    st.dataframe(df.describe(), width="stretch")

    st.subheader("Distribusi Harga Rumah")

    fig = tampilkan_eda(df, "SalePrice")

    st.pyplot(fig)

    st.subheader("Missing Values")

    st.dataframe(missing_values(df))

    st.subheader("Korelasi Fitur Numerik")

    numeric_df = df.select_dtypes(include="number")

    fig, ax = plt.subplots(figsize=(12, 8))

    import seaborn as sns

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)


elif menu == "Model Performance":

    st.header("Evaluasi Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"${hasil['MAE']:,.2f}")
    col2.metric("RMSE", f"${hasil['RMSE']:,.2f}")
    col3.metric("R² Score", f"{hasil['R2']:.4f}")

    st.subheader("Aktual vs Prediksi")

    perbandingan = pd.DataFrame({
        "Harga Aktual": hasil["y_test"].values,
        "Harga Prediksi": hasil["prediksi"]
    })

    st.dataframe(perbandingan.head(20))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        hasil["y_test"],
        hasil["prediksi"],
        alpha=0.6
    )

    ax.set_xlabel("Harga Aktual")
    ax.set_ylabel("Harga Prediksi")
    ax.set_title("Actual vs Predicted")

    st.pyplot(fig)


elif menu == "Prediksi Harga Rumah":

    st.header("Prediksi Harga Rumah")

    X_test = hasil["X_test"]

    nomor = st.selectbox(
        "Pilih data rumah",
        range(len(X_test))
    )

    rumah = X_test.iloc[[nomor]]

    st.subheader("Karakteristik Rumah")

    st.dataframe(rumah)

    if st.button("Prediksi Harga", type="primary"):

        prediksi = hasil["model"].predict(rumah)[0]

        st.success("Prediksi Berhasil!")

        st.metric(
            "Estimasi Harga Rumah",
            f"${prediksi:,.2f}"
        )

        st.write(
            "Harga aktual:",
            f"${hasil['y_test'].iloc[nomor]:,.2f}"
        )


st.divider()

st.caption("Ames Housing Prediction | Python Machine Learning")
