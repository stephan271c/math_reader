"""Requests transport adapter for the historical arXiv CLI."""

from __future__ import annotations

import asyncio

import requests

from .acquisition import collect_bounded
from .contracts import ArxivDownloadLimitError, ArxivTransportError, HttpResult


class RequestsArxivTransport:
    def __init__(self, session: requests.Session, *, timeout_seconds: float) -> None:
        self.session = session
        self.timeout_seconds = timeout_seconds

    async def request(self, url: str, *, max_bytes: int) -> HttpResult:
        return await asyncio.to_thread(self._request_sync, url, max_bytes)

    def _request_sync(self, url: str, max_bytes: int) -> HttpResult:
        try:
            with self.session.get(
                url,
                timeout=self.timeout_seconds,
                stream=True,
                allow_redirects=False,
            ) as response:
                headers = {
                    name.lower(): value for name, value in response.headers.items()
                }
                if response.status_code != 200:
                    return HttpResult(response.status_code, None, headers)
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise ArxivDownloadLimitError()
                    except ValueError:
                        pass
                payload = collect_bounded(
                    response.iter_content(chunk_size=64 * 1024),
                    max_bytes=max_bytes,
                )
                return HttpResult(200, payload, headers)
        except ArxivDownloadLimitError:
            raise
        except requests.RequestException as exc:
            raise ArxivTransportError("request_failed") from exc


__all__ = ["RequestsArxivTransport"]
