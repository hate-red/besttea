"""Compare film rankers on one sample. Run with: python -m ml.run_rankers"""

from time import perf_counter

import pandas as pd
import torch

from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
from ml.autoencoders.vanilla import VanillaAutoEncoder
from ml.config import dataset_dir, dataset_cleaned_name, dataset_preprocessed_name
from ml.dataset import df_to_numpy
from ml.rankers.autoencoder import AutoEncoderRanker
from ml.rankers.base import BaseRanker
from ml.rankers.bm25 import BM25Ranker
from ml.rankers.knn import KNNRanker
from ml.rankers.weighted import WeightedRanker


query_count = 3
document_count = 200
top_k = 5


def run_ranker(
    name: str,
    ranker: BaseRanker,
    films: pd.DataFrame,
    titles: pd.Series,
) -> None:
    queries = films.iloc[:query_count]
    documents = films.iloc[query_count:]

    start = perf_counter()
    positions = ranker.rank(queries, documents, k=top_k)
    elapsed = perf_counter() - start

    top_titles = titles.loc[documents.index[positions]]

    print(f'\n{name} ({elapsed:.3f}s):')
    for number, title in enumerate(top_titles, start=1):
        print(f'  {number}. {title}')


def main() -> None:
    films = pd.read_pickle(dataset_dir / dataset_cleaned_name)
    films = films.sample(n=query_count + document_count, random_state=42)

    features = pd.read_pickle(dataset_dir / dataset_preprocessed_name).loc[films.index]
    titles = films['title']

    print('Query films (ranked together):')
    for title in titles.iloc[:query_count]:
        print(f'  {title}')

    run_ranker('BM25', BM25Ranker(), films, titles)
    run_ranker('Weighted', WeightedRanker(), films.join(features), titles)
    run_ranker('KNN', KNNRanker(), features, titles)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim = df_to_numpy(features.iloc[:1]).shape[1]

    for model_class in [VanillaAutoEncoder, HypersphericalAutoencoder]:
        ranker = AutoEncoderRanker(
            model_class=model_class,
            device=device,
            latent_dim=256,
            input_dim=input_dim,
        )

        run_ranker(f'AutoEncoderRanker ({model_class.__name__})', ranker, features, titles)


if __name__ == '__main__':
    main()
