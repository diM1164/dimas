
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def tampilkan_eda(df, target):

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(df[target], kde=True, ax=ax)

    ax.set_title("Distribusi Harga Rumah di Ames, Iowa")
    ax.set_xlabel("Harga Rumah ($)")
    ax.set_ylabel("Jumlah Rumah")

    return fig


def missing_values(df):

    missing = df.isnull().sum()

    return missing[missing > 0].sort_values(
        ascending=False
    )
