"""Catalog adapters for the offline rankers. Resolving a name does not load a model."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from ml.rankers.base import PreparedIndex
from ml.rankers.cosine import CosineIndex

DEFAULT_RANKER = 'hyperspherical'


class IndexBuilder[T]:
    """Optionally transform each batch as it arrives, then fit a searchable catalog."""

    def __init__(self, fit: Callable[[list[T]], PreparedIndex], transform: Callable[[T], T] | None = None):
        self._fit = fit
        self._transform = transform
        self._batches: list[T] = []

    def add_batch(self, batch: T) -> None:
        self._batches.append(batch if self._transform is None else self._transform(batch))

    def finish(self) -> PreparedIndex:
        return self._fit(self._batches)


@dataclass(frozen=True)
class CatalogRanker:
    view: str  # selects the catalog representation (e.g. "features")
    new_builder: Callable[[], IndexBuilder]


def _cosine_builder(name: str) -> IndexBuilder[np.ndarray]:
    from sklearn.preprocessing import normalize

    def fit(batches: list[np.ndarray]) -> CosineIndex:
        return CosineIndex(np.concatenate(batches))

    if name == 'knn':
        return IndexBuilder(fit, normalize)

    import torch

    from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
    from ml.autoencoders.vanilla import VanillaAutoEncoder
    from ml.rankers.autoencoder import AutoEncoderRanker

    models = {'hyperspherical': HypersphericalAutoencoder, 'vanilla': VanillaAutoEncoder}
    encoder = AutoEncoderRanker(models[name], device=torch.device('cpu'), input_dim=2411, latent_dim=256)
    # Retain only the small latent vectors, never the entire 2411-D input matrix.
    return IndexBuilder(fit, lambda batch: normalize(encoder.encode(batch), copy=False))


def _bm25_builder() -> IndexBuilder[pd.DataFrame]:
    from ml.rankers.bm25 import BM25Ranker

    return IndexBuilder(lambda frames: BM25Ranker().prepare(pd.concat(frames, ignore_index=True)))


def _weighted_builder() -> IndexBuilder[pd.DataFrame]:
    from ml.rankers.weighted import WeightedRanker

    return IndexBuilder(lambda frames: WeightedRanker().prepare(pd.concat(frames, ignore_index=True)))


# Extending a supported view needs only a new builder and registration here.
CATALOG_RANKERS = {
    'hyperspherical': CatalogRanker('features', partial(_cosine_builder, 'hyperspherical')),
    'vanilla': CatalogRanker('features', partial(_cosine_builder, 'vanilla')),
    'knn': CatalogRanker('features', partial(_cosine_builder, 'knn')),
    'bm25': CatalogRanker('cleaned', _bm25_builder),
    'weighted': CatalogRanker('weighted', _weighted_builder),
}


def catalog_ranker(name: str) -> CatalogRanker:
    try:
        return CATALOG_RANKERS[name]
    except KeyError:
        raise ValueError(f'Unknown FILM_RANKER {name!r}; choose from {", ".join(CATALOG_RANKERS)}') from None
