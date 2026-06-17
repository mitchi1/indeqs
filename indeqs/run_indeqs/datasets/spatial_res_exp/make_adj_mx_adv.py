#!/usr/bin/env python3

import os
import pickle

import numpy as np


def build_adj_mx_adv(npz_path: str):
    """Load adjacency_original.npz and build [nodes, mapping, adjacency]."""
    npz_data = np.load(npz_path, allow_pickle=True)

    adjacency_matrix = npz_data["A"]
    node_ids = npz_data["node_ids"]

    # Convert node IDs to strings matching the example format, e.g. "['6337508']".
    node_labels = [str([str(node_id)]) for node_id in node_ids.tolist()]

    node_to_index = {label: index for index, label in enumerate(node_labels)}

    return [node_labels, node_to_index, adjacency_matrix]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    npz_filenames = ("adjacency_original.npz", "adj_original.npz")

    for root, _dirs, files in os.walk(base_dir):
        npz_name = None
        for candidate in npz_filenames:
            if candidate in files:
                npz_name = candidate
                break

        if npz_name is None:
            continue

        npz_path = os.path.join(root, npz_name)
        output_path = os.path.join(root, "adj_mx_adv.pkl")

        adj_data = build_adj_mx_adv(npz_path)

        with open(output_path, "wb") as file_obj:
            pickle.dump(adj_data, file_obj, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
