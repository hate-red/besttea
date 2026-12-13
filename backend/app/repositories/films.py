from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only, selectinload

from app.models.films import Film, Genre, LibraryEntry
from app.schemas.films import FilmResponse, LibraryStatus, RecommendationFilm

# Explicit projection: a list request should never fetch embeddings or ranker inputs.
_PUBLIC = (
    Film.id, Film.title, Film.original_title, Film.release_year, Film.runtime,
    Film.overview, Film.original_language, Film.vote_average, Film.vote_count, Film.poster_path,
)


def _films():
    return select(Film).options(load_only(*_PUBLIC), selectinload(Film.genres).load_only(Genre.name))


def _public_fields(film: Film) -> dict:
    return {**{field.key: getattr(film, field.key) for field in _PUBLIC},
            'genres': sorted(g.name for g in film.genres)}


async def films_in_order(db: AsyncSession, ids: list[int]) -> list[FilmResponse]:
    if not ids:
        return []
    rows = await db.scalars(_films().where(Film.id.in_(ids)))
    films = {row.id: FilmResponse(**_public_fields(row)) for row in rows}
    return [films[i] for i in ids if i in films]


async def recommendation_films(db: AsyncSession, profile_id: UUID, ids: list[int]) -> list[RecommendationFilm]:
    if not ids:
        return []
    query = (_films().add_columns(LibraryEntry.status)
             .outerjoin(LibraryEntry, (LibraryEntry.film_id == Film.id) & (LibraryEntry.profile_id == profile_id))
             .where(Film.id.in_(ids)))
    by_id = {film.id: RecommendationFilm(**_public_fields(film), library_status=status)
             for film, status in await db.execute(query)}
    return [by_id[i] for i in ids if i in by_id]


async def library(db: AsyncSession, profile_id: UUID, status: LibraryStatus,
                  limit: int, offset: int) -> list[FilmResponse]:
    query = (_films().join(LibraryEntry, LibraryEntry.film_id == Film.id)
             .where(LibraryEntry.profile_id == profile_id, LibraryEntry.status == status)
             .order_by(LibraryEntry.updated_at.desc(), Film.id).offset(offset).limit(limit))
    return [FilmResponse(**_public_fields(row)) for row in await db.scalars(query)]


async def set_status(db: AsyncSession, profile_id: UUID, film_id: int, status: LibraryStatus) -> bool:
    if await db.scalar(select(Film.id).where(Film.id == film_id)) is None:
        return False
    entry = insert(LibraryEntry).values(profile_id=profile_id, film_id=film_id, status=status)
    await db.execute(entry.on_conflict_do_update(
        index_elements=[LibraryEntry.profile_id, LibraryEntry.film_id],
        set_={'status': entry.excluded.status, 'updated_at': func.now()},
        where=LibraryEntry.status != entry.excluded.status,
    ))
    return True


async def remove_status(db: AsyncSession, profile_id: UUID, film_id: int) -> None:
    await db.execute(delete(LibraryEntry).where(LibraryEntry.profile_id == profile_id,
                                                LibraryEntry.film_id == film_id))
