import os
import numpy as np
import pandas as pd


def create_folder(folder_path):
    """
    Create folder if it does not exist
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def save_csv(df, file_path):
    """
    Save dataframe to CSV file
    """
    df.to_csv(file_path, index=False)
    print(f"✅ Saved CSV at: {file_path}")


def get_cluster_summary(df):
    """
    Return summary of clusters
    """
    summary = df.groupby("Cluster").mean(numeric_only=True)
    return summary