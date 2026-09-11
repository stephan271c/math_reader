from __future__ import annotations

import asyncio

import httpx
import litellm
from openai import RateLimitError
import pytest
import pytest_asyncio
from redis.asyncio import Redis

from app.llm_request_admission import RedisRequestAdmission
from doc_processing.llm_io.client_config import build_client_config
from doc_processing.llm_io.request_scheduling import (
    RateLimitRecoveryTimeout,
    RequestScheduler,
    retry_after_seconds,
)
from doc_processing.llm_io.text_generation import generate_text
from tests.redis_support import redis_server_url as redis_server_url

pytestmark = pytest.mark.toolchain


@pytest_asyncio.fixture
async def redis(redis_server_url):
    async with Redis.from_url(redis_server_url, decode_responses=True) as client:
        yield client


def gate(redis, *, concurrency=7, model="glm-test", api_key="test-key"):
    return RedisRequestAdmission(
        redis,
        provider="zai",
        base_url="https://provider.example/v1",
        api_key=api_key,
        model=model,
        concurrency=concurrency,
        delay_seconds=0,
        request_timeout_seconds=60,
    )


def rate_limit(*, code="1302", headers=None):
    body = {"error": {"code": code, "message": "Rate limit reached for requests"}}
    response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://provider.example"),
        json=body,
        headers=headers,
    )
    return RateLimitError("Rate limited", response=response, body=body)


async def advance_gate(redis, admission):
    # Exercise the real Lua transitions after their persisted deadlines pass.
    # This changes Redis deadlines, never production clocks or sleep functions.
    await redis.hset(admission.keys[0], mapping={"next_start": 0, "next_ramp": 0})


async def test_atomic_capacity_is_shared_and_scoped(redis):
    first, second = gate(redis, concurrency=3), gate(redis, concurrency=3)
    results = await asyncio.gather(
        *[(first if i % 2 else second).acquire(str(i)) for i in range(20)]
    )
    assert sum(r.acquired for r in results) == 3
    assert (await gate(redis, model="other-model").acquire("other")).acquired
    assert (await gate(redis, api_key="other-key").acquire("other")).acquired
    assert all("test-key" not in key for key in first.keys)


async def test_throttle_drains_old_requests_and_requires_new_probe_success(redis):
    first, second = gate(redis), gate(redis)
    a, b, c = [await first.acquire(token) for token in ["a", "b", "c"]]
    stopped = await first.settle("a", a.epoch, "throttled")
    assert stopped.status.concurrency == 1
    assert 3 <= stopped.wait_seconds <= 3.6
    await advance_gate(redis, first)
    # New work must not steal the failed request's recovery slot.
    assert not (await second.acquire("new")).acquired
    assert not (await second.acquire("a")).acquired
    stale_success = await first.settle("b", b.epoch, "success")
    assert stale_success.status.mode == "throttled"
    assert not (await second.acquire("a")).acquired
    await first.settle("c", c.epoch, "success")
    probe = await second.acquire("a")
    assert probe.acquired and probe.epoch > a.epoch
    recovered = await second.settle("a", probe.epoch, "success")
    assert recovered.status.mode == "recovering"
    assert recovered.status.concurrency == 1
    assert 59 <= recovered.wait_seconds <= 60
    assert not (await first.acquire("new")).acquired
    for expected in range(2, 8):
        await advance_gate(redis, first)
        admitted = await first.acquire(f"ramp-{expected}")
        assert admitted.acquired
        assert admitted.status.concurrency == expected
        if expected < 7:
            assert admitted.status.mode == "recovering"
            # Capacity is available, but starts remain a minute apart.
            assert not (await second.acquire("burst")).acquired
        else:
            assert admitted.status.mode == "normal"


async def test_repeated_limits_restart_recovery_and_late_burst_errors_coalesce(redis):
    admission = gate(redis)
    a = await admission.acquire("a")
    b = await admission.acquire("b")
    first = await admission.settle("a", a.epoch, "throttled")
    late = await admission.settle("b", b.epoch, "throttled")
    assert first.epoch == late.epoch
    await advance_gate(redis, admission)
    probe = await admission.acquire("a")
    await admission.settle("a", probe.epoch, "success")
    await advance_gate(redis, admission)
    probe2 = await admission.acquire("b")
    limited = await admission.settle("b", probe2.epoch, "throttled")
    assert limited.status.mode == "throttled"
    assert limited.status.concurrency == 1
    assert 10 <= limited.wait_seconds <= 12
    await advance_gate(redis, admission)
    probe3 = await admission.acquire("b")
    limited = await admission.settle("b", probe3.epoch, "throttled")
    assert 60 <= limited.wait_seconds <= 72


async def test_retry_after_is_shared_and_stale_success_cannot_shorten_it(redis):
    admission = gate(redis)
    a, b = await admission.acquire("a"), await admission.acquire("b")
    limited = await admission.settle("a", a.epoch, "throttled", retry_after=120)
    assert 119 <= limited.wait_seconds <= 120
    late = await admission.settle("b", b.epoch, "success")
    assert late.status.mode == "throttled"
    assert late.wait_seconds > 119


async def test_abandoned_and_expired_leases_do_not_block_work_forever(redis):
    admission = gate(redis, concurrency=1)
    await admission.acquire("lost-worker")
    assert not (await admission.acquire("next")).acquired
    await redis.zadd(admission.keys[1], {"lost-worker": 0})
    next_request = await admission.acquire("next")
    assert next_request.acquired
    await admission.settle("next", next_request.epoch, "throttled")
    seconds, microseconds = await redis.time()
    retry_expiry = await redis.zscore(admission.keys[2], "next")
    assert 29 <= retry_expiry - (seconds + microseconds / 1_000_000) <= 30
    await redis.zadd(admission.keys[2], {"next": 0})
    await advance_gate(redis, admission)
    assert (await admission.acquire("replacement")).acquired


async def test_scheduler_wait_budget_and_cancellation_release_capacity(redis):
    admission = gate(redis)
    scheduler = RequestScheduler(
        admission, 60, 2, on_status=asyncio_noop, throttle_wait_budget_seconds=0.04
    )
    calls = 0

    async def rejected():
        nonlocal calls
        calls += 1
        raise rate_limit(code="1308")

    with pytest.raises(RateLimitRecoveryTimeout):
        await scheduler.run(rejected)
    assert calls == 1
    assert await redis.zcard(admission.keys[1]) == 0
    assert await redis.zcard(admission.keys[2]) == 0
    await advance_gate(redis, admission)
    started = asyncio.Event()

    async def blocked():
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(scheduler.run(blocked))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await redis.zcard(admission.keys[1]) == 0


async def asyncio_noop(_status):
    pass


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
@pytest.mark.parametrize("code", ["1302", "1308"])
async def test_actual_transport_has_one_retry_owner_and_returns_success(
    redis, monkeypatch, protocol, code
):
    admission = gate(redis)
    states = []

    async def report(status):
        states.append(status.mode)
        if status.mode == "throttled":
            await advance_gate(redis, admission)

    scheduler = RequestScheduler(admission, 60, 2, report)
    calls = []

    async def respond(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                429, json={"error": {"code": code, "message": "Rate limited"}}
            )
        assert "throttled" in states, "SDK retried without notifying the controller"
        if protocol == "chat_completions":
            body = {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "glm-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
            }
        else:
            body = {
                "id": "resp_test",
                "object": "response",
                "created_at": 0,
                "model": "glm-test",
                "status": "completed",
                "error": None,
                "output": [
                    {
                        "type": "message",
                        "id": "msg_test",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "done", "annotations": []}
                        ],
                    }
                ],
            }
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
        monkeypatch.setattr(litellm, "aclient_session", transport)
        # Both adapters use the installed HTTPX client; the only network is the local Redis socket.
        if protocol == "responses":
            import doc_processing.llm_io.text_generation as generation

            real_model = generation.ChatOpenAI
            monkeypatch.setattr(
                generation,
                "ChatOpenAI",
                lambda **kwargs: real_model(**kwargs, http_async_client=transport),
            )
        client = build_client_config(
            api_key="test-key",
            base_url="https://provider.example/v1",
            custom_llm_provider="zai",
            api_protocol=protocol,
            retries_after_initial=2,
            request_scheduler=scheduler,
        )
        result = await generate_text(client, "content", "system", "glm-test")
    assert result.text == "done"
    assert len(calls) == 2
    assert "recovering" in states
    assert await redis.zcard(admission.keys[1]) == 0


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"code": "1113"}},
        {"error": {"code": "billing_hard_limit_reached"}},
        {"error": {"type": "insufficient_quota"}},
        {"error": {"code": "unfamiliar-provider-code"}},
        None,
    ],
)
async def test_all_429_bodies_follow_the_same_recovery_policy(redis, body):
    admission = gate(redis)
    states = []

    async def report(status):
        states.append(status)
        if status.mode == "throttled":
            await advance_gate(redis, admission)

    scheduler = RequestScheduler(admission, 60, 2, report)
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RateLimitError(
                "Provider rejected request",
                response=httpx.Response(
                    429,
                    request=httpx.Request("POST", "https://provider.example"),
                    json=body,
                ),
                body=body,
            )
        return "done"

    assert await scheduler.run(operation) == "done"
    assert calls == 2
    assert any(
        status.mode == "throttled" and status.concurrency == 1 for status in states
    )
    assert states[-1].mode == "recovering"
    assert await redis.zcard(admission.keys[1]) == 0
    assert await redis.zcard(admission.keys[2]) == 0


def test_retry_after_parsing():
    assert retry_after_seconds(rate_limit(headers={"retry-after-ms": "4500"})) == 4.5
    assert retry_after_seconds(rate_limit(headers={"retry-after": "120"})) == 120
    assert retry_after_seconds(rate_limit(headers={"retry-after": "nan"})) == 0


@pytest.mark.parametrize("status_code, expected_attempts", [(503, 3), (400, 1)])
async def test_ordinary_failures_keep_bounded_retries(
    redis, status_code, expected_attempts
):
    from openai import APIStatusError

    admission = gate(redis)
    scheduler = RequestScheduler(admission, 60, 2, asyncio_noop)
    calls = 0

    async def failed():
        nonlocal calls
        calls += 1
        raise APIStatusError(
            "Provider failure",
            response=httpx.Response(
                status_code, request=httpx.Request("POST", "https://provider.example")
            ),
            body={},
        )

    with pytest.raises(APIStatusError):
        await scheduler.run(failed)
    assert calls == expected_attempts
    assert await redis.zcard(admission.keys[1]) == 0
    assert (await admission.acquire("next")).status.mode == "normal"
