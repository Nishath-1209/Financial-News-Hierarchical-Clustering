import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


st.set_page_config(page_title="Financial News Topic Clustering", layout="wide")

st.title("📰 Financial News Topic Discovery using Hierarchical Clustering")
st.write("Upload a dataset and discover hidden news topics using TF-IDF + Dendrogram + Agglomerative Clustering.")

# Upload file
uploaded_file = st.file_uploader("Upload CSV File (all-data.csv)", type=["csv"])

if uploaded_file is not None:
    dataset = pd.read_csv(uploaded_file, header=None, encoding="latin1")
    dataset.columns = ["Sentiment", "News Headline"]

    st.subheader("📌 Dataset Preview")
    st.dataframe(dataset.head(10))

    news_text = dataset["News Headline"]

    st.subheader("⚙️ TF-IDF Feature Extraction")
    max_features = st.slider("Select number of TF-IDF features", 500, 2000, 1000)

    tfidf = TfidfVectorizer(stop_words="english", max_features=max_features)
    x = tfidf.fit_transform(news_text)

    st.write("TF-IDF Matrix Shape:", x.shape)

    # Dendrogram
    st.subheader("🌳 Dendrogram Construction (Subset)")

    subset_size = st.slider("Subset size for dendrogram (smaller = faster)", 50, 500, 200)

    x_subset = x[:subset_size].toarray()

    fig, ax = plt.subplots(figsize=(12, 5))
    sch.dendrogram(sch.linkage(x_subset, method="ward"), ax=ax)
    ax.set_title("Dendrogram (Subset of Articles)")
    ax.set_xlabel("News Articles")
    ax.set_ylabel("Euclidean Distance")
    st.pyplot(fig)

    # Clustering
    st.subheader("🔍 Agglomerative Hierarchical Clustering")

    n_clusters = st.slider("Choose number of clusters", 2, 10, 5)

    x_dense = x.toarray()

    hc = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
    y_hc = hc.fit_predict(x_dense)

    st.write("Cluster labels generated successfully!")

    # Silhouette Score
    st.subheader("📊 Clustering Quality (Silhouette Score)")
    score = silhouette_score(x_dense, y_hc)
    st.write("Silhouette Score:", score)

    # Show cluster distribution
    st.subheader("📌 Cluster Distribution")
    cluster_counts = pd.Series(y_hc).value_counts().sort_index()
    st.bar_chart(cluster_counts)

    # Top keywords per cluster
    st.subheader("🗝️ Top Keywords in Each Cluster")

    feature_names = tfidf.get_feature_names_out()

    for cluster in range(n_clusters):
        cluster_data = x_dense[y_hc == cluster]
        mean_tfidf = cluster_data.mean(axis=0)

        top_indices = mean_tfidf.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_indices]

        st.write(f"### Cluster {cluster+1}")
        st.write("Top Keywords:", ", ".join(top_words))

else:
    st.warning("Please upload the dataset file to continue.")
