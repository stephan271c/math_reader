"""Async HTTP client for the narrow host-tool agent."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import logging
from threading import Event
from typing import Literal
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from host_tool_wire import MAX_AUTH_TOKEN_LENGTH, MAX_HTTP_BYTES, MIN_AUTH_TOKEN_LENGTH

from .contracts import (
    CancelJobRequest,
    CancelJobResponse,
    HOST_TOOL_AUTH_HEADER,
    HOST_TOOL_CANCEL_PATH,
    HOST_TOOL_CAPABILITIES_PATH,
    HOST_TOOL_HEALTH_PATH,
    HOST_TOOL_MINERU_PATH,
    HOST_TOOL_TEX_PATH,
    HostToolCapabilities,
    HostToolHealth,
    HostToolJobResponse,
    MineruJobRequest,
    TexJobRequest,
)


_ResponseModel = TypeVar("_ResponseModel", bound=BaseModel)
_MAX_HTTP_RESPONSE_BYTES = MAX_HTTP_BYTES
_JOB_REAP_AND_PUBLICATION_MARGIN_SECONDS = 45.0
logger = logging.getLogger(__name__)


class HostToolClientError(RuntimeError):
    """The local agent transport or its typed response was unavailable."""


class HostToolProtocolError(HostToolClientError):
    """The local agent did not speak this process's exact protocol."""


@dataclass(frozen=True, slots=True)
class AvailableHostToolSnapshot:
    capabilities: HostToolCapabilities


@dataclass(frozen=True, slots=True)
class UnavailableHostToolSnapshot:
    reason: Literal["unreachable", "incompatible"]


type HostToolCapabilitySnapshot = (
    AvailableHostToolSnapshot | UnavailableHostToolSnapshot
)


class HostToolClient:
    """Reuse one bounded HTTPX pool and one process-boot capability snapshot."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        connect_timeout_seconds: float = 2.0,
        request_timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        parsed_url = httpx.URL(base_url)
        if (
            parsed_url.scheme != "http"
            or not parsed_url.host
            or bool(parsed_url.username)
            or bool(parsed_url.password)
            or parsed_url.query
            or parsed_url.fragment
            or parsed_url.path not in {"", "/"}
        ):
            raise ValueError("host-tool base URL must be one plain HTTP origin")
        if not MIN_AUTH_TOKEN_LENGTH <= len(token) <= MAX_AUTH_TOKEN_LENGTH or any(
            ord(character) < 0x21 or ord(character) > 0x7E for character in token
        ):
            raise ValueError("host-tool authentication token is invalid")
        if connect_timeout_seconds <= 0 or request_timeout_seconds <= 0:
            raise ValueError("host-tool HTTP timeouts must be positive")
        self._owns_client = http_client is None
        self._headers = {HOST_TOOL_AUTH_HEADER: f"Bearer {token}"}
        self._client = http_client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=self._headers,
            timeout=httpx.Timeout(
                connect=connect_timeout_seconds,
                read=request_timeout_seconds,
                write=request_timeout_seconds,
                pool=connect_timeout_seconds,
            ),
            trust_env=False,
        )
        self._snapshot_lock = asyncio.Lock()
        self._snapshot: HostToolCapabilitySnapshot | None = None

    async def __aenter__(self) -> HostToolClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _request_model(
        self,
        method: str,
        path: str,
        model_type: type[_ResponseModel],
        *,
        json_body: dict[str, object] | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> _ResponseModel:
        try:
            async with self._client.stream(
                method,
                path,
                headers=self._headers,
                json=json_body,
                timeout=timeout,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise HostToolClientError(
                        f"host-tool agent returned HTTP {response.status_code}"
                    ) from exc
                length = response.headers.get("content-length")
                if length is not None:
                    try:
                        if int(length) > _MAX_HTTP_RESPONSE_BYTES:
                            raise HostToolProtocolError(
                                "host-tool agent response exceeded its byte limit"
                            )
                    except ValueError as exc:
                        raise HostToolProtocolError(
                            "host-tool agent returned an invalid content length"
                        ) from exc
                payload = bytearray()
                async for chunk in response.aiter_bytes():
                    payload.extend(chunk)
                    if len(payload) > _MAX_HTTP_RESPONSE_BYTES:
                        raise HostToolProtocolError(
                            "host-tool agent response exceeded its byte limit"
                        )
        except HostToolClientError:
            raise
        except httpx.HTTPError as exc:
            raise HostToolClientError("host-tool agent is unreachable") from exc
        try:
            return model_type.model_validate_json(payload)
        except ValidationError as exc:
            raise HostToolProtocolError(
                "host-tool agent returned an incompatible typed response"
            ) from exc

    async def health(self) -> HostToolHealth:
        return await self._request_model("GET", HOST_TOOL_HEALTH_PATH, HostToolHealth)

    async def capture_capability_snapshot(self) -> HostToolCapabilitySnapshot:
        """Retain the first typed success or failure for this OS process."""

        if self._snapshot is not None:
            return self._snapshot
        async with self._snapshot_lock:
            if self._snapshot is not None:
                return self._snapshot
            try:
                capabilities = await self._request_model(
                    "GET",
                    HOST_TOOL_CAPABILITIES_PATH,
                    HostToolCapabilities,
                )
            except HostToolProtocolError:
                self._snapshot = UnavailableHostToolSnapshot("incompatible")
            except HostToolClientError:
                self._snapshot = UnavailableHostToolSnapshot("unreachable")
            else:
                self._snapshot = AvailableHostToolSnapshot(capabilities)
            return self._snapshot

    async def capture_capabilities(self) -> HostToolCapabilities:
        snapshot = await self.capture_capability_snapshot()
        if isinstance(snapshot, UnavailableHostToolSnapshot):
            raise HostToolClientError(
                f"host-tool capability snapshot is {snapshot.reason}"
            )
        return snapshot.capabilities

    @property
    def captured_capabilities(self) -> HostToolCapabilities | None:
        if isinstance(self._snapshot, AvailableHostToolSnapshot):
            return self._snapshot.capabilities
        return None

    @property
    def capability_snapshot(self) -> HostToolCapabilitySnapshot | None:
        return self._snapshot

    async def run_mineru(self, request: MineruJobRequest) -> HostToolJobResponse:
        return await self._post_job(HOST_TOOL_MINERU_PATH, request)

    async def run_tex(self, request: TexJobRequest) -> HostToolJobResponse:
        return await self._post_job(HOST_TOOL_TEX_PATH, request)

    async def _post_job(
        self,
        path: str,
        request: MineruJobRequest | TexJobRequest,
    ) -> HostToolJobResponse:
        timeout_seconds = (
            request.timeout_seconds + _JOB_REAP_AND_PUBLICATION_MARGIN_SECONDS
        )
        request_task = asyncio.create_task(
            self._request_model(
                "POST",
                path,
                HostToolJobResponse,
                json_body=request.model_dump(mode="json"),
                timeout=httpx.Timeout(
                    connect=min(5.0, timeout_seconds),
                    read=timeout_seconds,
                    write=min(30.0, timeout_seconds),
                    pool=min(5.0, timeout_seconds),
                ),
            )
        )
        try:
            result = await asyncio.shield(request_task)
        except asyncio.CancelledError:
            cancel_task = asyncio.create_task(self.cancel(request.job_id))
            while not cancel_task.done():
                with suppress(BaseException):
                    await asyncio.shield(cancel_task)
            try:
                cancel_task.result()
            except BaseException:
                logger.warning(
                    "Host-tool cancellation transport failed; owned request was "
                    "awaited through settlement.",
                    exc_info=True,
                )
            while not request_task.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(request_task)
            with suppress(BaseException):
                request_task.result()
            raise
        if result.job_id != request.job_id:
            raise HostToolProtocolError(
                "host-tool response did not match the requested job"
            )
        return result

    async def cancel(self, job_id: str) -> CancelJobResponse:
        from .spool import is_opaque_job_id

        if not is_opaque_job_id(job_id):
            raise ValueError("host-tool cancellation requires an opaque job ID")
        path = HOST_TOOL_CANCEL_PATH.format(job_id=job_id)
        result = await self._request_model(
            "POST",
            path,
            CancelJobResponse,
            json_body=CancelJobRequest().model_dump(mode="json"),
        )
        if result.job_id != job_id:
            raise HostToolProtocolError(
                "host-tool cancellation response did not match the requested job"
            )
        return result


class HostToolSyncClient:
    """Blocking adapter for compiler work already isolated in ``to_thread``."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        connect_timeout_seconds: float = 2.0,
        request_timeout_seconds: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        parsed_url = httpx.URL(base_url)
        if (
            parsed_url.scheme != "http"
            or not parsed_url.host
            or bool(parsed_url.username)
            or bool(parsed_url.password)
            or parsed_url.query
            or parsed_url.fragment
            or parsed_url.path not in {"", "/"}
        ):
            raise ValueError("host-tool base URL must be one plain HTTP origin")
        if not MIN_AUTH_TOKEN_LENGTH <= len(token) <= MAX_AUTH_TOKEN_LENGTH or any(
            ord(character) < 0x21 or ord(character) > 0x7E for character in token
        ):
            raise ValueError("host-tool authentication token is invalid")
        self._owns_client = http_client is None
        self._headers = {HOST_TOOL_AUTH_HEADER: f"Bearer {token}"}
        self._client = http_client or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=self._headers,
            timeout=httpx.Timeout(
                connect=connect_timeout_seconds,
                read=request_timeout_seconds,
                write=request_timeout_seconds,
                pool=connect_timeout_seconds,
            ),
            trust_env=False,
        )

    def __enter__(self) -> HostToolSyncClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request_model(
        self,
        method: str,
        path: str,
        model_type: type[_ResponseModel],
        *,
        json_body: dict[str, object] | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> _ResponseModel:
        try:
            with self._client.stream(
                method,
                path,
                headers=self._headers,
                json=json_body,
                timeout=timeout,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise HostToolClientError(
                        f"host-tool agent returned HTTP {response.status_code}"
                    ) from exc
                payload = bytearray()
                for chunk in response.iter_bytes():
                    payload.extend(chunk)
                    if len(payload) > _MAX_HTTP_RESPONSE_BYTES:
                        raise HostToolProtocolError(
                            "host-tool agent response exceeded its byte limit"
                        )
        except HostToolClientError:
            raise
        except httpx.HTTPError as exc:
            raise HostToolClientError("host-tool agent is unreachable") from exc
        try:
            return model_type.model_validate_json(payload)
        except ValidationError as exc:
            raise HostToolProtocolError(
                "host-tool agent returned an incompatible typed response"
            ) from exc

    def run_mineru(
        self,
        request: MineruJobRequest,
        *,
        cancellation_event: Event | None = None,
    ) -> HostToolJobResponse:
        return self._run_job(
            HOST_TOOL_MINERU_PATH,
            request,
            cancellation_event=cancellation_event,
        )

    def run_tex(
        self,
        request: TexJobRequest,
        *,
        cancellation_event: Event | None = None,
    ) -> HostToolJobResponse:
        return self._run_job(
            HOST_TOOL_TEX_PATH,
            request,
            cancellation_event=cancellation_event,
        )

    def _run_job(
        self,
        path: str,
        request: MineruJobRequest | TexJobRequest,
        *,
        cancellation_event: Event | None,
    ) -> HostToolJobResponse:
        timeout_seconds = (
            request.timeout_seconds + _JOB_REAP_AND_PUBLICATION_MARGIN_SECONDS
        )

        def post() -> HostToolJobResponse:
            return self._request_model(
                "POST",
                path,
                HostToolJobResponse,
                json_body=request.model_dump(mode="json"),
                timeout=httpx.Timeout(
                    connect=min(5.0, timeout_seconds),
                    read=timeout_seconds,
                    write=min(30.0, timeout_seconds),
                    pool=min(5.0, timeout_seconds),
                ),
            )

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(post)
            cancel_sent = False
            while True:
                try:
                    result = future.result(timeout=0.05)
                    break
                except FutureTimeoutError:
                    if (
                        cancellation_event is not None
                        and cancellation_event.is_set()
                        and not cancel_sent
                    ):
                        cancel_sent = True
                        try:
                            self.cancel(request.job_id)
                        except HostToolClientError:
                            logger.warning(
                                "Host-tool cancellation transport failed; owned "
                                "request is still awaiting settlement.",
                                exc_info=True,
                            )
        if result.job_id != request.job_id:
            raise HostToolProtocolError(
                "host-tool response did not match the requested job"
            )
        return result

    def cancel(self, job_id: str) -> CancelJobResponse:
        from .spool import is_opaque_job_id

        if not is_opaque_job_id(job_id):
            raise ValueError("host-tool cancellation requires an opaque job ID")
        result = self._request_model(
            "POST",
            HOST_TOOL_CANCEL_PATH.format(job_id=job_id),
            CancelJobResponse,
            json_body=CancelJobRequest().model_dump(mode="json"),
        )
        if result.job_id != job_id:
            raise HostToolProtocolError(
                "host-tool cancellation response did not match the requested job"
            )
        return result
