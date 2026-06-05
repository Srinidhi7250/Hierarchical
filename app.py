import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Customer Segmentation App",
    page_icon="🛍️",
    layout="wide"
)

# -----------------------------
# LOAD CSS
# -----------------------------
def load_css(file_path):
    with open(file_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "📊 Data Exploration", "🌳 Dendrogram", "📈 Clustering", "📌 Insights"]
)

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/Mall_Customers.csv")

df = load_data()

# -----------------------------
# FEATURE PREP
# -----------------------------
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# MODEL FUNCTION
# -----------------------------
def get_clusters(k):
    model = AgglomerativeClustering(
        n_clusters=k,
        metric='euclidean',
        linkage='ward'
    )
    return model.fit_predict(X_scaled)

# =============================
# HOME PAGE
# =============================
if page == "🏠 Home":
    st.title("🛍️ Mall Customers Segmentation")

    st.markdown("""
    ### 📊 Project Overview
    This app performs **Hierarchical Clustering** to segment customers based on:
    - Annual Income
    - Spending Score

    ### 🎯 Goal
    Identify meaningful customer groups for business insights.
    """)

    st.image(
        "https://miro.medium.com/v2/resize:fit:1400/1*1y8Y9k9JZ2q1Q.png",
        use_container_width=True
    )

# =============================
# DATA EXPLORATION
# =============================
elif page == "📊 Data Exploration":
    st.title("📊 Dataset Overview")

    st.subheader("Sample Data")
    st.dataframe(df.head())

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

    st.subheader("Gender Distribution")

    fig, ax = plt.subplots()
    df["Gender"].value_counts().plot(kind="bar", ax=ax)
    ax.set_title("Gender Distribution")

    st.pyplot(fig)

# =============================
# DENDROGRAM
# =============================
elif page == "🌳 Dendrogram":
    st.title("🌳 Hierarchical Clustering Dendrogram")

    fig = plt.figure(figsize=(10, 5))
    linked = linkage(X_scaled, method='ward')
    dendrogram(linked)

    plt.title("Dendrogram")
    plt.xlabel("Customers")
    plt.ylabel("Distance")

    st.pyplot(fig)

    st.info("👉 Use this to decide optimal number of clusters")

# =============================
# CLUSTERING
# =============================
elif page == "📈 Clustering":
    st.title("📈 Customer Clustering")

    k = st.slider("Select Number of Clusters", 2, 10, 5)

    labels = get_clusters(k)
    df["Cluster"] = labels

    fig = plt.figure(figsize=(8, 5))
    plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="rainbow",
        s=60
    )

    plt.title("Customer Segments")
    plt.xlabel("Annual Income (scaled)")
    plt.ylabel("Spending Score (scaled)")

    st.pyplot(fig)

# =============================
# INSIGHTS
# =============================
elif page == "📌 Insights":
    st.title("📌 Cluster Insights")

    k = st.slider("Select Clusters for Analysis", 2, 10, 5)

    labels = get_clusters(k)
    df["Cluster"] = labels

    st.subheader("Cluster Summary")
    st.dataframe(df.groupby("Cluster").mean(numeric_only=True))

    st.subheader("Cluster Distribution")
    st.bar_chart(df["Cluster"].value_counts())