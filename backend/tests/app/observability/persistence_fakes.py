from __future__ import annotations


class BrokenSessionFactory:
    def __call__(self):
        raise RuntimeError("database unavailable")


class CommitFailingSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback

    def add(self, instance) -> None:
        del instance

    async def flush(self) -> None:
        return None

    async def commit(self) -> None:
        raise RuntimeError("commit unavailable")


class CommitFailingSessionFactory:
    def __call__(self) -> CommitFailingSession:
        return CommitFailingSession()


class FlushFailingSession:
    def add(self, instance) -> None:
        del instance

    async def flush(self) -> None:
        raise RuntimeError("flush unavailable")
