import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from ml.rankers.base import BaseRanker


@dataclass
class WeightedIndex:
    numeric: np.ndarray        # L2-normalized
    text: csr_matrix           # L2-normalized TF-IDF
    tags: csr_matrix           # binary genre/keyword membership

    def rank_rows(self, queries: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        # For cosine, mean(dot(doc, query)) == dot(doc, mean(query)).
        numeric = self.numeric @ self.numeric[queries].mean(axis=0)
        text = self.text @ np.asarray(self.text[queries].mean(axis=0)).ravel()

        intersections = (self.tags @ self.tags[queries].T).toarray()
        counts = np.diff(self.tags.indptr)
        unions = counts[:, None] + counts[queries] - intersections
        jaccard = np.divide(intersections, unions, where=unions != 0, out=np.ones(unions.shape))

        scores = 0.2 * numeric + 0.5 * text + 0.3 * jaccard.mean(axis=1)
        return candidates[np.argsort(-scores[candidates], kind='stable')[:k]]


class WeightedRanker(BaseRanker):
    """Combine numeric and text cosines with Jaccard similarity over tags."""

    def __init__(self) -> None:
        self.numeric_columns = [
            'budget_log1p_norm', 'popularity_log1p_norm', 'release_year_norm',
            'revenue_log1p_norm', 'vote_average_norm', 'vote_count_log1p_norm',
        ]

    def prepare(self, films: pd.DataFrame) -> WeightedIndex:
        numeric = normalize(films[self.numeric_columns].to_numpy())
        # Keep the original ranker's overview + title concatenation and tokenization.
        text = (films['overview'] + films['title']).map(
            lambda s: ' '.join(re.sub(r'[^\w\s]', '', s.lower()).split())
        )
        vectorizer = TfidfVectorizer()
        if any(map(vectorizer.build_analyzer(), text)):
            tfidf = vectorizer.fit_transform(text)
        else:  # no text signal, e.g. a tiny catalog with only one-letter titles
            tfidf = csr_matrix((len(films), 0))
        tag_sets = (set(keywords).union(genres) for keywords, genres in zip(films['keywords'], films['genres']))
        tags = MultiLabelBinarizer(sparse_output=True).fit_transform(tag_sets)
        return WeightedIndex(numeric, tfidf, tags)

    def rank(self, queries: pd.DataFrame, documents: pd.DataFrame, k: int = 5) -> np.ndarray:
        if k <= 0 or queries.empty or documents.empty:
            return np.empty(0, dtype=np.intp)
        films = pd.concat([documents, queries], ignore_index=True)
        return self.prepare(films).rank_rows(
            np.arange(len(documents), len(films)), np.arange(len(documents)), k,
        )


if __name__ == '__main__':
    from ml.config import dataset_concatenated_name, dataset_dir

    predictor = WeightedRanker()

    df: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_concatenated_name)
    
    import time
    start_time = time.time()

    result = predictor.rank(df.loc[['472027']], df.drop('472027'))
    print(df.iloc[result]['title'].head())
