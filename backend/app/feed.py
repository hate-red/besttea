"""Durable recommendation order; only film metadata and library status are live."""
from base64 import b64decode, urlsafe_b64encode
from dataclasses import dataclass
from typing import Self
from uuid import UUID, uuid4

from sqlalchemy import Integer, func, select
from sqlalchemy.dialects.postgresql import aggregate_order_by, array, insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.films import Film, FilmFeatures, LibraryEntry, Profile, RecommendationFeed
from app.ranking import RecommendationEngine
from app.repositories.films import recommendation_films
from app.schemas.films import RecommendationFilm

MAX_SEED_FILMS = 32
_MAX_SUBSCRIPT = 2**31 - 1  # PostgreSQL array indexes are signed integers.


class InvalidCursor(ValueError):
    """Not a well-formed next-page position, or outside this feed."""


class StaleCursor(ValueError):
    """The version is not current for the requesting profile."""


@dataclass(frozen=True)
class _Cursor:
    version: UUID
    offset: int  # number of film ids consumed; independent of page size

    def encode(self) -> str:
        raw = self.version.bytes + self.offset.to_bytes(4, 'big')
        return urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')

    @classmethod
    def decode(cls, token: str) -> Self:
        # Exactly 20 bytes (UUID + uint32), unpadded URL-safe base64. Never
        # put the profile id in a cursor: that id is the browser's credential.
        if len(token) != 27:
            raise InvalidCursor
        try:
            raw = b64decode(token + '=', altchars=b'-_', validate=True)
        except ValueError:
            raise InvalidCursor from None
        if len(raw) != 20:
            raise InvalidCursor
        cursor = cls(UUID(bytes=raw[:16]), int.from_bytes(raw[16:], 'big'))
        if not 0 < cursor.offset < _MAX_SUBSCRIPT or cursor.encode() != token:
            raise InvalidCursor
        return cursor


def _popular_ids(profile_id: UUID):
    # Construct the cold-start array in Postgres rather than transmitting the
    # entire catalog to the API worker and straight back on every first visit.
    ordered_ids = func.array_agg(aggregate_order_by(
        Film.id, Film.popularity.desc(), Film.vote_count.desc(), Film.id,
    ))
    library_ids = select(LibraryEntry.film_id).where(LibraryEntry.profile_id == profile_id)
    return (select(func.coalesce(ordered_ids, array([], type_=Integer))).select_from(Film)
            .join(FilmFeatures, FilmFeatures.film_id == Film.id).where(Film.id.not_in(library_ids))
            .scalar_subquery())


async def _replace(db: AsyncSession, profile_id: UUID, engine: RecommendationEngine, limit: int):
    # One view of both lists: unrankable/retired films are not seeds, but
    # exclusions include them and the history older than the seed window.
    history = (select(LibraryEntry.film_id, FilmFeatures.film_id.is_not(None)).select_from(LibraryEntry)
               .outerjoin(FilmFeatures, FilmFeatures.film_id == LibraryEntry.film_id)
               .where(LibraryEntry.profile_id == profile_id)
               .order_by(LibraryEntry.updated_at.desc(), LibraryEntry.film_id))
    seeds, excluded = [], set()
    for film_id, rankable in await db.execute(history):
        excluded.add(film_id)
        if rankable and len(seeds) < MAX_SEED_FILMS:
            seeds.append(film_id)
    ids = await engine.rank(db, seeds, excluded, limit=None) if seeds else _popular_ids(profile_id)
    row = insert(RecommendationFeed).values(profile_id=profile_id, version=uuid4(), film_ids=ids)
    replace = row.on_conflict_do_update(
        index_elements=[RecommendationFeed.profile_id],
        set_={'version': row.excluded.version, 'film_ids': row.excluded.film_ids, 'updated_at': func.now()},
    ).returning(RecommendationFeed.version, RecommendationFeed.film_ids[1:limit + 1])
    return (await db.execute(replace)).one()


async def _read_slice(db: AsyncSession, profile_id: UUID, limit: int, cursor: _Cursor | None):
    offset = cursor.offset if cursor else 0
    # PG slices are one-based and inclusive. Read just one extra id, not a
    # count or the whole array; this detects exhaustion even on a full page.
    end = min(offset + limit + 1, _MAX_SUBSCRIPT)
    query = select(RecommendationFeed.version, RecommendationFeed.film_ids[offset + 1:end]).where(
        RecommendationFeed.profile_id == profile_id,
    )
    if cursor:
        query = query.where(RecommendationFeed.version == cursor.version)
    return (await db.execute(query)).one_or_none()


async def page(db: AsyncSession, profile_id: UUID, engine: RecommendationEngine, limit: int,
               token: str | None = None, *, refresh: bool = False) -> tuple[list[RecommendationFilm], str | None]:
    cursor = _Cursor.decode(token) if token is not None else None
    batch = None if refresh else await _read_slice(db, profile_id, limit, cursor)
    if batch is None:
        if cursor:
            raise StaleCursor  # never initialize or replace a feed on a cursor read
        # Serialize builders across workers, including the absent-row case.
        # Double-check after the lock: another transaction may have just built
        # this feed. Existing-feed reads need no lock (version + ids read together).
        await db.execute(select(Profile.id).where(Profile.id == profile_id).with_for_update(key_share=True))
        if not refresh:
            batch = await _read_slice(db, profile_id, limit, None)
        if batch is None:
            batch = await _replace(db, profile_id, engine, limit)

    version, ids = batch
    if cursor and not ids:
        raise InvalidCursor
    items = await recommendation_films(db, profile_id, ids[:limit])
    next_token = None
    if len(ids) > limit:
        next_token = _Cursor(version, (cursor.offset if cursor else 0) + limit).encode()
    return items, next_token
