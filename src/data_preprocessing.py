import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(file_path):
    """
    Load dataset and preprocess it for hierarchical clustering
    """

    # Load dataset
    df = pd.read_csv(file_path)

    # Check required columns exist
    required_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Select features for clustering
    X = df[required_cols].values

    # Feature Scaling (important for clustering)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, df