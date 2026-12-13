"""Cosine neighbour search shared by the batch and serving APIs."""

import numpy as np

from ml.rankers.base import reciprocal_rank_fusion


class CosineIndex:
    """Search already L2-normalized features or model embeddings."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors

    def rank_vectors(self, queries: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        # Do not make a per-request copy of the large document feature matrix.
        similarities = queries @ self.vectors.T
        top = reciprocal_rank_fusion((row[candidates] for row in similarities), len(candidates), k)
        return candidates[top]

    def rank_rows(self, queries: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        return self.rank_vectors(self.vectors[queries], candidates, k)
