from typing import Literal

from pydantic import BaseModel

LibraryStatus = Literal['to_watch', 'watched']


class LibraryChange(BaseModel):
    status: LibraryStatus


class FilmResponse(BaseModel):
    id: int
    title: str
    original_title: str
    release_year: int
    runtime: int | None
    genres: list[str]
    overview: str
    original_language: str
    vote_average: float
    vote_count: int
    poster_path: str | None


class RecommendationFilm(FilmResponse):
    library_status: LibraryStatus | None
