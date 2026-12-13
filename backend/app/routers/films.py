from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app import feed
from app.profiles import PROFILE_CACHE_CONTROL, BrowserProfile, Session
from app.repositories import films
from app.schemas.films import FilmResponse, LibraryChange, LibraryStatus, RecommendationFilm

router = APIRouter(tags=['films'])
FilmID = Annotated[int, Path(ge=1, le=2**31 - 1)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=2**31 - 1)]


@router.get('/films/{film_id}')
async def get_film(film_id: FilmID, db: Session) -> FilmResponse:
    found = await films.films_in_order(db, [film_id])
    if not found:
        raise HTTPException(404, 'Film not found')
    return found[0]


async def _feed_page(request: Request, response: Response, profile: UUID, db: AsyncSession, limit: int,
                     cursor: str | None = None, *, refresh: bool = False) -> list[RecommendationFilm]:
    try:
        items, next_cursor = await feed.page(db, profile, request.app.state.recommender, limit, cursor, refresh=refresh)
    except feed.InvalidCursor:
        raise HTTPException(422, 'Invalid recommendation cursor', headers={'Cache-Control': PROFILE_CACHE_CONTROL}) from None
    except feed.StaleCursor:
        raise HTTPException(409, 'Recommendation cursor no longer current', headers={'Cache-Control': PROFILE_CACHE_CONTROL}) from None
    if next_cursor is not None:
        response.headers['X-Next-Cursor'] = next_cursor
    return items


@router.get('/recommendations')
async def recommendations(request: Request, response: Response, profile: BrowserProfile, db: Session,
                          limit: Limit = 20, cursor: str | None = None) -> list[RecommendationFilm]:
    return await _feed_page(request, response, profile, db, limit, cursor)


@router.post('/recommendations/refresh')
async def refresh_recommendations(request: Request, response: Response, profile: BrowserProfile, db: Session,
                                  limit: Limit = 20) -> list[RecommendationFilm]:
    return await _feed_page(request, response, profile, db, limit, refresh=True)


@router.get('/library')
async def library(status: LibraryStatus, profile: BrowserProfile, db: Session,
                  limit: Limit = 20, offset: Offset = 0) -> list[FilmResponse]:
    return await films.library(db, profile, status, limit, offset)


@router.put('/library/{film_id}', status_code=204, response_model=None)
async def update_library(film_id: FilmID, change: LibraryChange, profile: BrowserProfile,
                         db: Session) -> None:
    if not await films.set_status(db, profile, film_id, change.status):
        raise HTTPException(404, 'Film not found')


@router.delete('/library/{film_id}', status_code=204, response_model=None)
async def remove_from_library(film_id: FilmID, profile: BrowserProfile, db: Session) -> None:
    await films.remove_status(db, profile, film_id)
