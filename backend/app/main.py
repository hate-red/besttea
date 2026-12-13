from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.database import engine
from app.ranking import RecommendationEngine
from app.routers.films import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = RecommendationEngine(settings.FILM_RANKER)
    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(title='Besttea Films', lifespan=lifespan)
app.include_router(router)


@app.get('/health')
async def health() -> dict[str, str]:
    return {'status': 'ok'}
