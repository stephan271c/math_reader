from __future__ import annotations

import builtins

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.mineru import (
    MineruProvider,
    UnavailableMineruProvider,
)
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutionContext,
    MineruInvocationSettings,
    MineruRawRunner,
    UnavailableMineruRuntime,
    capture_process_mineru_readiness,
)
from app.settings.ocr import (
    GlmOcrPreference,
    get_process_boot_ocr_preference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    serialize_ocr_boot_preference,
)


@pytest.mark.parametrize(
    ("preference", "readiness"),
    [
        (
            MineruOcrPreference(
                provider="mineru",
                mineru_executable="/opt/mineru",
            ),
            AvailableMineruRuntime(
                executable="/opt/mineru",
                version="3.4.0",
                discovery_source="configured",
            ),
        ),
        (
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            AvailableMineruRuntime(
                executable="/usr/local/bin/mineru",
                version="3.4.0",
                discovery_source="path",
            ),
        ),
    ],
    ids=("configured", "path"),
)
async def test_ready_mineru_composition_does_not_import_glm(
    monkeypatch: pytest.MonkeyPatch,
    preference: MineruOcrPreference,
    readiness: AvailableMineruRuntime,
) -> None:
    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    await capture_process_mineru_readiness(preference, resolver=_Resolver())
    real_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name == "app.ingestion.ocr_providers.glm":
            pytest.fail("MinerU composition imported the GLM provider")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(provider, MineruProvider)
    assert provider.identity.version == readiness.version


async def test_repeated_mineru_composition_reuses_worker_snapshot_without_reprobe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru",
    )
    readiness = AvailableMineruRuntime(
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
    )

    class _Resolver:
        calls = 0

        async def resolve(self, selected_preference):
            self.calls += 1
            assert selected_preference == preference
            return readiness

    resolver = _Resolver()
    await capture_process_mineru_readiness(preference, resolver=resolver)
    captured_contexts: list[MineruExecutionContext] = []
    real_runner = MineruRawRunner

    def capturing_runner(
        context: MineruExecutionContext,
        *,
        settings: Settings,
    ) -> MineruRawRunner:
        captured_contexts.append(context)
        return real_runner(context, settings=settings)

    monkeypatch.setattr(runtime_module, "MineruRawRunner", capturing_runner)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        first = build_boot_ocr_provider(Settings(_env_file=None))
        second = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(first, MineruProvider)
    assert isinstance(second, MineruProvider)
    assert [context.runtime for context in captured_contexts] == [readiness, readiness]
    assert all(
        context.invocation == MineruInvocationSettings()
        for context in captured_contexts
    )
    assert resolver.calls == 1


def test_mineru_composition_requires_captured_worker_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        with pytest.raises(RuntimeError, match="has not been captured"):
            build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()


async def test_mineru_composition_rejects_glm_worker_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await capture_process_mineru_readiness(GlmOcrPreference(provider="glmocr"))
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        with pytest.raises(RuntimeError, match="no captured MinerU runtime"):
            build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()


async def test_mineru_composition_builds_captured_unavailable_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )

    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    await capture_process_mineru_readiness(preference, resolver=_Resolver())
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(provider, UnavailableMineruProvider)
    with pytest.raises(
        RuntimeError,
        match="MinerU executable was not found on PATH",
    ):
        await provider.ensure_ready()
