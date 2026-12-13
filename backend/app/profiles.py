from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, Request, Response
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_session
from app.models.films import Profile

# Finish the transaction before sending the HTTP response (including Set-Cookie).
Session = Annotated[AsyncSession, Depends(get_session, scope='function')]
PROFILE_COOKIE = 'besttea_profile'
PROFILE_CACHE_CONTROL = 'private, no-store'


async def browser_profile(request: Request, response: Response, db: Session) -> UUID:
    response.headers['Cache-Control'] = PROFILE_CACHE_CONTROL
    token = request.cookies.get(PROFILE_COOKIE)
    if token:
        try:
            profile_id = UUID(token)
        except ValueError:
            pass
        else:
            if await db.scalar(select(Profile.id).where(Profile.id == profile_id)) is not None:
                return profile_id

    # Never adopt an unknown client-supplied ID. The cookie itself is the credential.
    profile_id = uuid4()
    await db.execute(insert(Profile).values(id=profile_id))
    response.set_cookie(
        PROFILE_COOKIE, str(profile_id), max_age=365 * 24 * 3600,
        httponly=True, secure=settings.COOKIE_SECURE, samesite='lax', path='/',
    )
    return profile_id


BrowserProfile = Annotated[UUID, Depends(browser_profile)]
