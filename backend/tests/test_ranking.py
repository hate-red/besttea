"""Serving contract tests (no DB, no pickle, real CPU checkpoints)."""

import asyncio
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import bm25s
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from app import ranking
from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
from ml.autoencoders.vanilla import VanillaAutoEncoder
from ml.rankers.autoencoder import AutoEncoderRanker
from ml.rankers.bm25 import BM25Ranker
from ml.rankers.cosine import CosineIndex
from ml.rankers.registry import CATALOG_RANKERS, CatalogRanker, IndexBuilder
from ml.rankers.weighted import WeightedRanker


def batches(ids, values, view, size=3):
    """Use unrelated DataFrame indices and non-contiguous DB primary keys."""
    async def stream(session, requested_view):
        assert requested_view == view
        for start in range(0, len(ids), size):
            rows = slice(start, start + size)
            batch = values.iloc[rows] if isinstance(values, pd.DataFrame) else values[rows]
            yield np.array(ids[rows], dtype=np.int64), batch

    return patch.object(ranking, 'ranking_batches', wraps=stream)


class RecommendationTests(unittest.IsolatedAsyncioTestCase):
    async def test_knn_rrf_exclusions_id_mapping_and_shared_lazy_load(self):
        ids = [7, 11, 17, 29, 53, 71, 91, 105, 117]
        # 29 / 53 win for individual seeds; their mean vector would pick 105.
        features = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [0, 1],
                             [.96, .28], [.28, .96], [1, 1], [0, 1]], dtype=np.float32)
        engine = ranking.RecommendationEngine('knn')
        event_loop_thread = threading.get_ident()
        original_search = CosineIndex.rank_rows

        def search(index, *args):
            self.assertNotEqual(threading.get_ident(), event_loop_thread)
            return original_search(index, *args)

        with batches(ids, features, 'features') as source, patch.object(CosineIndex, 'rank_rows', search):
            self.assertEqual(await engine.rank(None, [], set(), 10), [])
            self.assertEqual(await engine.rank(None, [7], set(), 0), [])
            source.assert_not_called()
            # Both excluded near-duplicates would win if filtering happened after top-k.
            results = await asyncio.gather(*(
                engine.rank(None, [117, 7, 999, 7], {11, 17, 117, 7, 999}, 2) for _ in range(4)
            ))
            self.assertEqual(results, [[29, 53]] * 4)
            # Now 105 is the second neighbour of *both* seeds: 2/62 beats 1/61.
            self.assertEqual(await engine.rank(None, [117, 7], {11, 17, 71, 91}, 2), [105, 29])
            self.assertEqual(await engine.rank(None, [999], set(), 9), [])
            self.assertEqual(await engine.rank(None, [7], set(ids) - {105}, 50), [105])
            self.assertEqual(await engine.rank(None, [7], set(ids), 10), [])
            source.assert_called_once()

    async def test_new_registry_entry_needs_no_serving_changes(self):
        class NewestIndex:
            def __init__(self, frames):
                self.years = pd.concat(frames)['release_year'].to_numpy()

            def rank_rows(self, queries, candidates, k):
                return candidates[np.argsort(-self.years[candidates], kind='stable')[:k]]

        factory = Mock(side_effect=lambda: IndexBuilder(NewestIndex))
        entry = CatalogRanker('cleaned', factory)
        frame = pd.DataFrame({'release_year': [1970, 2019, 2024, 2000]})
        with patch.dict(CATALOG_RANKERS, newest=entry), batches([10, 70, 83, 100], frame, 'cleaned'):
            engine = ranking.RecommendationEngine('newest')
            factory.assert_not_called()
            self.assertEqual(await engine.rank(None, [10], {83}, 2), [70, 100])
            factory.assert_called_once_with()

    async def test_empty_and_failed_catalog_are_not_published(self):
        engine = ranking.RecommendationEngine('knn')
        features = np.ones((2, 2), dtype=np.float32)
        with batches([], features[:0], 'features'):
            self.assertEqual(await engine.rank(None, [5], set(), 1), [])
        with batches([5, 5], features, 'features'), self.assertRaisesRegex(ValueError, 'Duplicate Film.id'):
            await engine.rank(None, [5], set(), 1)
        with batches([5, 19], features, 'features'):
            self.assertEqual(await engine.rank(None, [5], set(), 1), [19])

    async def test_bm25_indexes_all_cleaned_fields_once(self):
        ids = [5, 9, 21, 33, 75]
        frame = pd.DataFrame({
            'title': ['same'] * 5,
            'overview': ['same'] * 5,
            # Evidence is *only* in a non-title/overview cleaned field.
            'tagline': ['arctic observatory', 'arctic observatory', 'traffic', 'arctic observatory', 'jungle'],
        }, index=[4, 3, 0, 2, 1])
        engine = ranking.RecommendationEngine('bm25')
        with (
            batches(ids, frame, 'cleaned'),
            patch.object(bm25s.BM25, 'index', autospec=True, side_effect=bm25s.BM25.index) as build,
        ):
            self.assertEqual(await engine.rank(None, [5], {5, 9}, 1), [33])
            self.assertEqual(await engine.rank(None, [9], {5, 9, 21, 75}, 20), [33])
            build.assert_called_once()
        # The offline entry point still accepts DataFrames and returns local positions.
        self.assertEqual(BM25Ranker().rank(frame.iloc[:1], frame.iloc[2:], 20)[0], 1)

    async def test_weighted_uses_original_components_and_fits_once(self):
        ids = [5, 9, 21, 33, 75, 92]
        frame = pd.DataFrame({
            'title': ['galaxy', 'galaxy', 'dinner', 'galaxy', 'pizza', 'pasta'],
            'overview': [''] * 6,
            'genres': [['ice'], ['ice'], [], [], ['ice'], []],
            'keywords': [['night'], ['night'], ['ice'], [], ['night'], []],
        })
        numeric = np.eye(6)[[0, 0, 0, 1, 1, 0]]
        for col, values in zip(WeightedRanker().numeric_columns, numeric.T):
            frame[col] = values
        engine = ranking.RecommendationEngine('weighted')
        with (
            batches(ids, frame, 'weighted'),
            patch.object(TfidfVectorizer, 'fit_transform', autospec=True, side_effect=TfidfVectorizer.fit_transform) as fit,
        ):
            # 33: text .5; 21: numeric .2 + half tag overlap .15; 75: tags .3; 92: numeric .2.
            self.assertEqual(await engine.rank(None, [5], {5, 9}, 10), [33, 21, 75, 92])
            self.assertEqual(await engine.rank(None, [5], {5, 9, 33}, 1), [21])
            # Mean over two seeds; empty vs. empty tag sets have Jaccard similarity 1.
            self.assertEqual(await engine.rank(None, [5, 33], {5, 9, 33}, 3), [75, 92, 21])
            fit.assert_called_once()
        np.testing.assert_array_equal(WeightedRanker().rank(frame.iloc[:1], frame.iloc[2:]), [1, 0, 2, 3])

    async def test_default_and_vanilla_use_the_real_checkpoints_once_on_cpu(self):
        ids = [11, 20, 33, 34, 49, 56, 70, 127, 154]
        features = np.random.default_rng(42).standard_normal((len(ids), 2411), dtype=np.float32)
        # Exercise the original experiment API (array columns, nontrivial DataFrame index).
        frame = pd.DataFrame({'value': features[:, 0], 'array': list(features[:, 1:])}, index=ids)
        candidates = [0, 2, 3, 5, 6, 8]
        event_loop_thread = threading.get_ident()
        original_encode = AutoEncoderRanker.encode

        for name, model_class in [('hyperspherical', HypersphericalAutoencoder), ('vanilla', VanillaAutoEncoder)]:
            with self.subTest(name=name):
                offline = AutoEncoderRanker(model_class, torch.device('cpu'), latent_dim=256, input_dim=2411)
                positions = offline.rank(frame.iloc[[1, 7]], frame.iloc[candidates], k=4)
                expected = frame.iloc[candidates].index[positions].tolist()
                encoded_rows = []

                def encode(ranker, batch, cls=model_class, rows=encoded_rows):
                    self.assertIsInstance(ranker.model, cls)
                    self.assertEqual(ranker.device.type, 'cpu')
                    self.assertNotEqual(threading.get_ident(), event_loop_thread)
                    rows.append(len(batch))
                    return original_encode(ranker, batch)

                engine = ranking.RecommendationEngine() if name == 'hyperspherical' else ranking.RecommendationEngine(name)
                with batches(ids, features, 'features') as source, patch.object(AutoEncoderRanker, 'encode', encode):
                    self.assertEqual(await engine.rank(None, [20, 127], {20, 49, 127}, 4), expected)
                    self.assertEqual(await engine.rank(None, [70], set(ids) - {11}, 10), [11])
                    self.assertEqual(encoded_rows, [3, 3, 3])
                    source.assert_called_once()

    async def test_configuration_and_missing_model_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'FILM_RANKER'):
            ranking.RecommendationEngine('not-a-ranker')
        with (
            TemporaryDirectory() as tmp,
            patch('ml.rankers.autoencoder.pretrained_dir', Path(tmp)),
            batches([1], np.zeros((1, 2411), dtype=np.float32), 'features'),
            self.assertRaises(FileNotFoundError),
        ):
            await ranking.RecommendationEngine().rank(None, [1], set(), 1)
