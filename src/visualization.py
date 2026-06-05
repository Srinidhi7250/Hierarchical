import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage


def plot_dendrogram(X):
    """
    Plot dendrogram for hierarchical clustering
    """

    plt.figure(figsize=(10, 6))

    # Create linkage matrix
    linked = linkage(X, method='ward')

    # Plot dendrogram
    dendrogram(linked)

    plt.title("Dendrogram (Hierarchical Clustering)")
    plt.xlabel("Customers")
    plt.ylabel("Euclidean Distance")

    plt.tight_layout()
    plt.savefig("outputs/dendrogram.png")
    plt.show()


def plot_clusters(X, df):
    """
    Visualize clustered data
    """

    plt.figure(figsize=(8, 6))

    # Scatter plot for clusters
    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=df["Cluster"],
        cmap="rainbow",
        s=60
    )

    plt.title("Customer Segments (Hierarchical Clustering)")
    plt.xlabel("Feature 1 (Scaled Income)")
    plt.ylabel("Feature 2 (Scaled Spending Score)")

    plt.tight_layout()
    plt.savefig("outputs/clusters_visualization.png")
    plt.show()