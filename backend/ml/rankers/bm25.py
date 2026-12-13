from collections.abc import Iterable

import bm25s
import numpy as np
import pandas as pd

from ml.rankers.base import BaseRanker, reciprocal_rank_fusion


class BM25Index:
    def __init__(self, texts: list[str]) -> None:
        tokens = bm25s.tokenize(texts, show_progress=False)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens, show_progress=False)
        self.token_ids = tokens.ids

    def rank_tokens(self, queries: Iterable[list[int]], candidates: np.ndarray, k: int) -> np.ndarray:
        scores = (self.retriever.get_scores_from_ids(tokens)[candidates] for tokens in queries)
        return candidates[reciprocal_rank_fusion(scores, len(candidates), k)]

    def rank_rows(self, queries: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        return self.rank_tokens((self.token_ids[i] for i in queries), candidates, k)


class BM25Ranker(BaseRanker):
    """Rank cleaned rows as full field/value documents using BM25 and rank fusion."""

    @staticmethod
    def _texts(rows: pd.DataFrame) -> list[str]:
        return rows.apply(lambda row: '\n'.join(f'{k}\n {v}' for k, v in row.items()), axis=1).to_list()

    def prepare(self, documents: pd.DataFrame) -> BM25Index:
        return BM25Index(self._texts(documents))

    def rank(self, queries: pd.DataFrame, documents: pd.DataFrame, k: int = 5) -> np.ndarray:
        if k <= 0 or queries.empty or documents.empty:
            return np.empty(0, dtype=np.intp)
        index = self.prepare(documents)
        terms = bm25s.tokenize(self._texts(queries), return_ids=False, show_progress=False)
        return index.rank_tokens(map(index.retriever.get_tokens_ids, terms), np.arange(len(documents)), k)


if __name__ == '__main__':
    from ml.config import dataset_cleaned_name, dataset_dir
    predictor = BM25Ranker()

    df: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_cleaned_name)
    
    import time
    start_time = time.time()

    result = predictor.rank(df.loc[['472027']], df.drop('472027'))
    print(df.iloc[result]['title'].head())
