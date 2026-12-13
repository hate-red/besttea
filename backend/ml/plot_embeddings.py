"""Plot autoencoder embeddings, or save a spinning genre globe with --output tour.mp4."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
from ml.autoencoders.vanilla import VanillaAutoEncoder
from ml.config import dataset_dir, dataset_cleaned_name, dataset_preprocessed_name
from ml.dataset import df_to_numpy
from ml.globe import draw_globe, save_genre_video, sphere_xyz
from ml.rankers.autoencoder import AutoEncoderRanker


models = {
    'hyperspherical': HypersphericalAutoencoder,
    'vanilla': VanillaAutoEncoder,
}


def genre_labels(genres: pd.Series, highlight: str | None = None) -> pd.Series:
    """Highlight a tag, or pick each film's most frequent genre across the catalog."""
    if highlight is not None:
        labels = genres.map(
            lambda tags: highlight if highlight in tags else 'Other films',
            na_action='ignore',
        )
        return labels.fillna('Other films')

    counts = genres.explode().value_counts().to_dict()

    def most_popular(film_genres: list[str]) -> str:
        return max(film_genres, key=lambda genre: counts[genre], default='No genre')

    return genres.map(most_popular, na_action='ignore').fillna('No genre')


def spherical_umap(embeddings: np.ndarray) -> np.ndarray:
    from umap import UMAP

    print(f'Fitting spherical UMAP on {len(embeddings):,} films...')

    mapper = UMAP(
        metric='cosine',
        output_metric='haversine',
        n_components=2,
        n_neighbors=min(15, len(embeddings) - 1),
        random_state=42,
        n_jobs=1,
        compatibility_layout=True,
    )

    # UMAP's spherical layout uses polar angle and longitude, in radians.
    polar, longitude = mapper.fit_transform(embeddings).T
    return np.column_stack(sphere_xyz(polar, longitude))


def scatter_films(
    ax: Axes3D,
    coordinates: np.ndarray,
    labels: pd.Series,
    highlight: str | None,
) -> None:
    counts = labels.value_counts().sort_index()
    genre_codes = pd.Categorical(labels, categories=counts.index).codes

    if highlight is None:
        palette = 'tab20'
        alpha = 0.6
    else:
        colors = [
            'tab:orange' if name == highlight else (0.55, 0.55, 0.55, 0.22)
            for name in counts.index
        ]
        palette = ListedColormap(colors)
        alpha = None

    points = ax.scatter(
        *coordinates.T,
        c=genre_codes,
        cmap=palette,
        s=5,
        alpha=alpha,
        linewidths=0,
        depthshade=False,
    )

    handles, _ = points.legend_elements(num=None)
    names = [f'{genre} ({count:,})' for genre, count in counts.items()]

    ax.legend(
        handles, names,
        title='Most common genre' if highlight is None else 'Genre tag',
        loc='center left',
        bbox_to_anchor=(1, 0.5),
    )


def plot_embeddings(
    embeddings: np.ndarray,
    labels: pd.Series,
    model_name: str,
    *,
    projection: str = 'pca',
    highlight: str | None = None,
) -> Figure:
    figure = plt.figure(figsize=(12, 8), layout='constrained')
    ax = figure.add_subplot(projection='3d')

    if projection == 'pca':
        pca = PCA(n_components=3, random_state=42)
        coordinates = pca.fit_transform(embeddings)
        variance = pca.explained_variance_ratio_

        ax.set_title(
            f'{model_name} embeddings\n'
            f'First three PCs explain {variance.sum():.1%} of variance'
        )
        ax.set_xlabel(f'PC1 ({variance[0]:.1%})')
        ax.set_ylabel(f'PC2 ({variance[1]:.1%})')
        ax.set_zlabel(f'PC3 ({variance[2]:.1%})')

    elif projection == 'umap':
        coordinates = spherical_umap(embeddings)

        ax.set_title(f'{model_name} embeddings\nSpherical UMAP · cosine neighbours')
        draw_globe(ax)

    else:
        raise ValueError(f'Unknown projection: {projection}')

    scatter_films(ax, coordinates, labels, highlight)
    if projection == 'pca':
        ax.set_aspect('equal')

    return figure


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=models, default='hyperspherical')
    parser.add_argument(
        '--projection', choices=['pca', 'umap'],
        help='Defaults to PCA for images and spherical UMAP for MP4.',
    )
    parser.add_argument('--genre', help='Highlight every film tagged with this genre, e.g. Horror.')
    parser.add_argument('--sample-size', type=int, help='Fit on a seeded sample instead of all films.')
    parser.add_argument('--output', type=Path, help='Save an image or a rotating .mp4 genre tour.')
    args = parser.parse_args()

    video = args.output is not None and args.output.suffix.lower() == '.mp4'
    projection = args.projection or ('umap' if video else 'pca')

    if video:
        if projection != 'umap' or args.genre is not None:
            parser.error('MP4 export cycles through all genres. Omit --genre and --projection pca.')
        if not FFMpegWriter.isAvailable():
            parser.error('MP4 export needs ffmpeg on PATH.')

    features = pd.read_pickle(dataset_dir / dataset_preprocessed_name)
    films = pd.read_pickle(dataset_dir / dataset_cleaned_name)
    genres = films['genres']

    if args.sample_size is not None:
        minimum = 4 if projection == 'umap' else 3
        if not minimum <= args.sample_size <= len(features):
            parser.error(f'--sample-size must be between {minimum} and {len(features)}.')

        features = features.sample(n=args.sample_size, random_state=42)

    sample_genres = genres.loc[features.index]
    highlight = None
    if args.genre is not None:
        names = {name.casefold(): name for name in genres.explode().dropna().unique()}
        highlight = names.get(args.genre.strip().casefold())

        if highlight is None:
            available = ', '.join(sorted(names.values()))
            parser.error(f'Unknown genre {args.genre!r}. Choose from: {available}')

        if highlight not in sample_genres.explode().dropna().unique():
            parser.error(f'No films tagged {highlight!r} in this sample. Try a larger --sample-size.')

    model_class = models[args.model]
    ranker = AutoEncoderRanker(
        model_class=model_class,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        input_dim=df_to_numpy(features.iloc[:1]).shape[1],
        latent_dim=256,
    )

    embeddings = ranker.encode(features)

    if video:
        coordinates = spherical_umap(embeddings)
        save_genre_video(args.output, coordinates, sample_genres, model_class.__name__)
        print(f'Saved {args.output}')
        return

    labels = genre_labels(genres, highlight).loc[features.index]
    figure = plot_embeddings(
        embeddings, labels, model_class.__name__,
        projection=projection,
        highlight=highlight,
    )

    if args.output is None and plt.get_backend().lower() != 'agg':
        plt.show()
        return

    parts = [args.model, projection]
    if highlight is not None:
        parts.append(highlight.lower().replace(' ', '_'))
    if args.sample_size is not None:
        parts.append(str(args.sample_size))

    output = args.output or Path('_'.join(parts) + '.png')
    figure.savefig(output, dpi=150)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
