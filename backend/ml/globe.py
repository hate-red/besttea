"""Draw the embedding globe and export a rotating tour of its genre tags."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import colormaps
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D


def sphere_xyz(
    polar: np.ndarray,
    longitude: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.sin(polar) * np.cos(longitude)
    y = np.sin(polar) * np.sin(longitude)
    z = np.cos(polar)
    return x, y, z


def set_globe_view(ax: Axes3D, turn: float = 0) -> None:
    # Orbit the camera backwards: the globe turns counterclockwise from the north pole.
    ax.view_init(elev=18, azim=-60 - turn, roll=-12)


def draw_globe(ax: Axes3D) -> None:
    polar, longitude = np.meshgrid(
        np.linspace(0, np.pi, 25),
        np.linspace(0, 2 * np.pi, 49),
    )

    ax.plot_wireframe(
        *sphere_xyz(polar, longitude),
        rstride=6, cstride=4,
        color='0.65', linewidth=0.5, alpha=0.3,
    )

    pole = 1.2
    ax.plot([0, 0], [0, 0], [-pole, pole], color='#384858', linewidth=1.4, zorder=5)
    ax.text(0, 0, pole, 'N', ha='center', va='bottom', color='#384858')
    ax.text(0, 0, -pole, 'S', ha='center', va='top', color='#384858')

    limits = (-pole, pole)
    ax.set(xlim=limits, ylim=limits, zlim=limits)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.set_axis_off()
    set_globe_view(ax)


@dataclass
class GenreLayer:
    caption: str
    accent: tuple[float, float, float, float]
    point_colors: np.ndarray


def genre_layers(genres: pd.Series) -> list[GenreLayer]:
    names = sorted(genres.explode().dropna().unique())
    palette = colormaps['tab10']
    layers = []

    for index, name in enumerate(names):
        matches = genres.map(lambda tags: name in tags, na_action='ignore')
        mask = matches.fillna(False).to_numpy(dtype=bool)

        accent = palette(index % palette.N)
        colors = np.full((len(genres), 4), (0.5, 0.53, 0.56, 0.2), dtype=np.float32)
        colors[mask] = accent

        caption = f'{name}\n{mask.sum():,} films'
        layers.append(GenreLayer(caption, accent, colors))

    return layers


def fade_fraction(step: int, fps: int) -> float:
    """Hold for one second, then ease into the next genre over one second."""
    t = max(0, step - fps + 1) / fps
    return t * t * (3 - 2 * t)


def save_genre_video(
    output: Path,
    coordinates: np.ndarray,
    genres: pd.Series,
    model_name: str,
) -> None:
    layers = genre_layers(genres)
    if not layers:
        raise ValueError('The selected films have no genre tags to animate.')

    fps = 120
    frames_per_genre = 2 * fps
    total_frames = len(layers) * frames_per_genre

    figure = Figure(figsize=(12.8, 7.2))
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.01, 0.02, 0.65, 0.96), projection='3d')
    draw_globe(ax)

    points = ax.scatter(*coordinates.T, s=8, linewidths=0, depthshade=False)

    # figure.text(0.66, 0.75, 'Film genres', fontsize=28, weight='bold')
    # figure.text(0.66, 0.68, f'{len(genres):,} films  ·  Spherical UMAP', color='0.35', fontsize=13)
    # figure.text(0.66, 0.22, model_name, color='0.4', fontsize=12)

    # outgoing = figure.text(0.66, 0.5, '', fontsize=22, va='center')
    # incoming = figure.text(0.66, 0.5, '', fontsize=22, va='center')

    outgoing = figure.text(0.5, 0.66, '', fontsize=22, va='center', ha='center')
    incoming = figure.text(0.5, 0.66, '', fontsize=22, va='center', ha='center')

    writer = FFMpegWriter(
        fps=fps,
        codec='libx264',
        extra_args=['-pix_fmt', 'yuv420p', '-crf', '19', '-movflags', '+faststart'],
    )

    print(f'Rendering {len(layers)} genres ({total_frames // fps}s) to {output}...')
    with writer.saving(figure, output, dpi=100):
        for frame in range(total_frames):
            index, step = divmod(frame, frames_per_genre)
            current = layers[index]
            following = layers[(index + 1) % len(layers)]
            mix = fade_fraction(step, fps)

            colors = (1 - mix) * current.point_colors + mix * following.point_colors
            points.set_facecolors(colors)
            set_globe_view(ax, turn=360 * frame / total_frames)

            outgoing.set(
                text=current.caption, color=current.accent,
                # alpha=1 - mix, y=0.5 + 0.15 * mix,
                alpha=1 - mix, y=0.66 + 0.15 * mix,
            )
            incoming.set(
                text=following.caption, color=following.accent,
                # alpha=mix, y=0.5 - 0.15 * (1 - mix),
                alpha=mix, y=0.66 - 0.15 * (1 - mix),
            )

            writer.grab_frame()
