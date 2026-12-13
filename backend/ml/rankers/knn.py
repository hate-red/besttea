import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from ml.dataset import FilmsDataset, df_to_numpy
from ml.rankers.base import BaseRanker
from ml.rankers.cosine import CosineIndex

FilmEntries = pd.DataFrame | FilmsDataset | np.ndarray


class KNNRanker(BaseRanker):
    """Find cosine neighbours directly on concatenated film features."""

    def _feature_matrix(self, entries: FilmEntries) -> np.ndarray:
        if isinstance(entries, FilmsDataset):
            return entries.data

        if isinstance(entries, pd.DataFrame):
            return df_to_numpy(entries)

        return np.atleast_2d(entries)


    def rank(
        self,
        queries: FilmEntries,
        documents: FilmEntries,
        k: int = 5,
    ) -> np.ndarray:
        """Return document row positions, combining each query's neighbours by rank.

        Accepts preprocessed frames, FilmsDataset instances, or their feature vectors.
        A single vector is treated as one film.
        """
        if k <= 0 or len(queries) == 0 or len(documents) == 0:
            return np.empty(0, dtype=np.intp)

        query_features = normalize(self._feature_matrix(queries))
        vectors = normalize(self._feature_matrix(documents))
        return CosineIndex(vectors).rank_vectors(query_features, np.arange(len(vectors)), k)


if __name__ == '__main__':
    import time

    from ml.config import dataset_cleaned_name, dataset_dir, dataset_preprocessed_name

    predictor = KNNRanker()

    df: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_preprocessed_name)
    df_cleaned: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_cleaned_name)
    
    start_time = time.time()

    result = predictor.rank(df.loc[['472027']], df.drop('472027'))

    print(df_cleaned.iloc[result]['title'].head())

    print(time.time() - start_time)