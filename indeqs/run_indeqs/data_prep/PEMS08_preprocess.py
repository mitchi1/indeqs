import os
import numpy as np
import pandas as pd


def preprocess_pems08(data_dir="data", output_dir="data/PEMS08"):
    """
    Preprocesses the PEMS08 dataset: extracts traffic flow data and
    computes a Gaussian-kernel adjacency matrix.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # ==========================================
    # 1. Process Traffic Flow Data
    # ==========================================
    print("Processing traffic flow data...")
    data_path = os.path.join(data_dir, "PEMS08.npz")

    # Load and extract only the first dimension (traffic flow)
    data_pems = np.load(data_path)["data"][:, :, 0]
    print(f"Traffic flow data shape: {data_pems.shape}")

    # Save processed sequence data
    out_data_path = os.path.join(output_dir, "PEMS08_data.npz")
    np.savez(out_data_path, data=data_pems)
    print(f"Saved processed data to: {out_data_path}\n")

    # ==========================================
    # 2. Process Adjacency Matrix
    # ==========================================
    print("Processing adjacency matrix...")
    csv_path = os.path.join(data_dir, "PEMS08.csv")

    # Read edges and costs
    adj_df = pd.read_csv(csv_path, dtype={"from": int, "to": int, "cost": float})

    # Define matrix dimensions based on data
    N = data_pems.shape[1]
    print(f"Number of nodes: {N}")

    # Compute sigma (standard deviation of all distances)
    sigma = adj_df["cost"].std()
    print(f"Sigma (std of distances): {sigma:.4f}")

    # Initialize variables
    A = np.zeros((N, N), dtype=np.float64)
    r = 0.01  # Sparsity threshold

    # Fill adjacency matrix using Gaussian kernel weight
    for _, row in adj_df.iterrows():
        i = int(row["from"])
        j = int(row["to"])
        d = row["cost"]

        weight = np.exp(-(d**2) / (sigma**2))

        if weight >= r:
            A[i, j] = weight
            # A[j, i] = weight  # Uncomment if an undirected/symmetric graph is needed

    print(f"Adjacency matrix shape: {A.shape}")
    print(f"Non-zero elements: {np.sum(A != 0)}")

    # Create node IDs array (strings 0 to 169)
    node_ids = np.array([str(i) for i in range(N)])

    # Save adjacency matrix and node IDs
    out_adj_path = os.path.join(output_dir, "PEMS08_adj.npz")
    np.savez(out_adj_path, rtg=A, nodes=node_ids)
    print(f"Saved adjacency matrix to: {out_adj_path}")


if __name__ == "__main__":
    # You can change these paths via arguments if needed in the future
    preprocess_pems08()
