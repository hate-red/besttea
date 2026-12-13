from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Protocol

import numpy as np
import pandas as pd


class BaseRanker(ABC):
    """Base ranker class."""
    @abstractmethod
    def rank(self, queries: pd.DataFrame, documents: pd.DataFrame, k: int = 5) -> np.ndarray:
        """Rank documents by their similarity to the queries; return document row positions."""


class PreparedIndex(Protocol):
    """Rank nonempty sets of corpus row positions; return the top k candidate positions."""

    def rank_rows(self, queries: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray: ...


def reciprocal_rank_fusion(similarities: Iterable[np.ndarray], size: int, k: int) -> np.ndarray:
    """Fuse the top k *eligible* neighbours of each query (RRF constant 60).

    Each similarity vector is in the same candidate order. Ties keep that order.
    """
    k = max(0, min(k, size))
    scores = np.zeros(size)
    weights = 1 / (60 + np.arange(1, k + 1))
    for row in similarities:
        neighbours = np.argsort(-row, kind='stable')[:k]
        scores[neighbours] += weights
    return np.argsort(-scores, kind='stable')[:k]
