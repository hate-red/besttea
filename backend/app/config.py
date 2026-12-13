from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / '.env', extra='ignore'
    )

    DB_HOST: str
    DB_PORT: int
    DB_NAME: str
    DB_USER: str
    DB_PASSWORD: str
    FILM_RANKER: str = 'hyperspherical'
    COOKIE_SECURE: bool = False  # Enable when serving the site over HTTPS.


settings = Settings()


def get_db_url() -> str:
    return URL.create(
        'postgresql+asyncpg', username=settings.DB_USER, password=settings.DB_PASSWORD,
        host=settings.DB_HOST, port=settings.DB_PORT, database=settings.DB_NAME,
    ).render_as_string(hide_password=False)


# Dimension of the optional embedding in the legacy catalog, not the trained rankers.
EMBEDDING_LENGTH = 128
