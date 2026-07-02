"""FastAPI dependency providers shared by API route modules."""

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session_factory


async def get_session() -> AsyncIterator[AsyncSession]:
    """Yield one request-scoped database session from the configured factory."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        yield session
