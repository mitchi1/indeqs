import numpy as np


def only_keep_negative_entries(matrix: np.array) -> np.array:
    return np.where(matrix < 0, -matrix, 0)


def only_keep_positive_entries(matrix: np.array) -> np.array:
    return np.where(matrix > 0, matrix, 0)


def make_incidence_matrix_conservative(matrix):
    return np.where(matrix > 0, 1, matrix)
