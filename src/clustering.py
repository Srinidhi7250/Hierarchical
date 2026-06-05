import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering


def perform_clustering(X, df, n_clusters=5):
    """
    Apply Hierarchical (Agglomerative) Clustering
    """

    # Create model
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="euclidean",
        linkage="ward"
    )

    # Fit model and get cluster labels
    labels = model.fit_predict(X)

    # Add cluster labels to dataframe
    df["Cluster"] = labels

    return df, model