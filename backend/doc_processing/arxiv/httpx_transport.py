"""HTTPX transport adapter for canonical arXiv acquisition."""

from __future__ import annotations

import httpx

from .acquisition import collect_bounded_async
from .contracts import (
    ArxivDownloadLimitError,
    ArxivTransportError,
    HttpResult,
)


class HttpxArxivTransport:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def request(self, url: str, *, max_bytes: int) -> HttpResult:
        try:
            async with self.client.stream(
                "GET", url, follow_redirects=False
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
                payload = await collect_bounded_async(
                    response.aiter_bytes(chunk_size=64 * 1024),
                    max_bytes=max_bytes,
                )
                return HttpResult(200, payload, headers)
        except ArxivDownloadLimitError:
            raise
        except httpx.HTTPError as exc:
            raise ArxivTransportError("request_failed") from exc


__all__ = ["HttpxArxivTransport"]
