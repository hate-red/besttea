from datetime import datetime
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, Text, false, func
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import EMBEDDING_LENGTH
from app.database import Base


FEATURE_DIM = 2411


class Genre(Base):
    __tablename__ = 'genres'

    id:                    Mapped[int] = mapped_column(primary_key=True)
    name:                  Mapped[str] = mapped_column(unique=True)


    def __str__(self) -> str:
        return f'Name: {self.name}'


class Film(Base):
    __tablename__ = 'films'

    id:                    Mapped[int] = mapped_column(primary_key=True)
    # The old integer pickle index is not by itself proof of a TMDB identity.
    source_id:             Mapped[int | None] = mapped_column(unique=True)
    tmdb_id:               Mapped[str | None] = mapped_column(unique=True)

    title:                 Mapped[str]
    original_title:        Mapped[str]
    overview:              Mapped[str] = mapped_column(Text)
    original_language:     Mapped[str] = mapped_column(String(2))

    genres:                Mapped[list[Genre]] = relationship(
                                secondary='film_genres',
                            )

    popularity:            Mapped[float]
    vote_average:          Mapped[float]
    vote_count:            Mapped[int]

    release_year:          Mapped[int]
    runtime:               Mapped[int | None]
    poster_path:           Mapped[str | None]

    # Retain old vectors, but never load them in a regular SELECT of a Film.
    embedding:             Mapped[list[float] | None] = mapped_column(
                                Vector(EMBEDDING_LENGTH), deferred=True,
                            )


    def __str__(self) -> str:
        return f'Title: {self.title} | Vote avg: {self.vote_average}'


class FilmGenres(Base):
    __tablename__ = 'film_genres'

    film_id:               Mapped[int] = mapped_column(ForeignKey('films.id'), primary_key=True)
    genre_id:              Mapped[int] = mapped_column(ForeignKey('genres.id'), primary_key=True)

    catalog_managed:       Mapped[bool] = mapped_column(server_default=false())


    def __str__(self) -> str:
        return f'Film ID: {self.film_id} | Genre ID: {self.genre_id}'


class FilmFeatures(Base):
    """A row exists exactly while this film belongs to the rankable catalog."""

    __tablename__ = 'film_features'
    __table_args__ = (
        CheckConstraint('cardinality(weighted_numeric) = 6', name='ck_film_features_weighted_size'),
    )

    film_id: Mapped[int] = mapped_column(ForeignKey('films.id', ondelete='CASCADE'), primary_key=True)
    features: Mapped[list[float]] = mapped_column(Vector(FEATURE_DIM))
    cleaned: Mapped[dict] = mapped_column(JSONB)
    # In app.catalog.WEIGHTED_NUMERIC order, at the original float64 precision.
    weighted_numeric: Mapped[list[float]] = mapped_column(ARRAY(DOUBLE_PRECISION))


class Profile(Base):
    __tablename__ = 'profiles'

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=func.gen_random_uuid())


class RecommendationFeed(Base):
    __tablename__ = 'recommendation_feeds'

    profile_id: Mapped[UUID] = mapped_column(ForeignKey('profiles.id', ondelete='CASCADE'), primary_key=True)
    version: Mapped[UUID] = mapped_column(unique=True)
    film_ids: Mapped[list[int]] = mapped_column(ARRAY(Integer))


class LibraryEntry(Base):
    __tablename__ = 'library_entries'
    __table_args__ = (
        CheckConstraint("status IN ('to_watch', 'watched')", name='ck_library_entries_status'),
    )

    profile_id: Mapped[UUID] = mapped_column(ForeignKey('profiles.id', ondelete='CASCADE'), primary_key=True)
    film_id: Mapped[int] = mapped_column(ForeignKey('films.id', ondelete='CASCADE'), primary_key=True)
    status: Mapped[str]
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(),
    )
