# main.py

from src.data_preprocessing import load_and_preprocess
from src.clustering import perform_clustering
from src.visualization import plot_dendrogram, plot_clusters


def main():
    print("🚀 Starting Hierarchical Clustering Project...")

    # Step 1: Load and preprocess data
    X, df = load_and_preprocess("data/Mall_Customers.csv")

    # Step 2: Plot dendrogram
    print("📊 Generating Dendrogram...")
    plot_dendrogram(X)

    # Step 3: Apply Hierarchical Clustering
    print("🔗 Performing Clustering...")
    df, model = perform_clustering(X, df)

    # Step 4: Visualize clusters
    print("📈 Visualizing Clusters...")
    plot_clusters(X, df)

    print("✅ Project Completed Successfully!")


if __name__ == "__main__":
    main()