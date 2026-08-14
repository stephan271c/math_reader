from __future__ import annotations

from sqlalchemy import delete, select

from app.external_sources.models import (
    ExternalSourcePreferenceSource,
    ExternalSourceSetting,
)
from app.settings.external_sources import ExternalSourceSettingsService


async def test_defaults_and_missing_row_repair_are_deterministic(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)
        initial = await service.list()
        assert [
            (row.source, row.enabled, row.preference_version) for row in initial
        ] == [
            ("nlab", True, 1),
            ("stacks", True, 1),
            ("arxiv", True, 1),
            ("wikipedia", False, 1),
        ]

        await session.execute(
            delete(ExternalSourceSetting).where(
                ExternalSourceSetting.source == "wikipedia"
            )
        )
        await session.commit()
        repaired = await service.list()

        assert [
            (row.source, row.enabled, row.preference_version) for row in repaired
        ] == [
            ("nlab", True, 1),
            ("stacks", True, 1),
            ("arxiv", True, 1),
            ("wikipedia", False, 1),
        ]


async def test_updates_increment_only_for_effective_changes(session_factory) -> None:
    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)

        unchanged = await service.update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=True,
        )
        assert (unchanged.enabled, unchanged.preference_version) == (True, 1)

        disabled = await service.update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=False,
        )
        assert (disabled.enabled, disabled.preference_version) == (False, 2)

        still_disabled = await service.update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=False,
        )
        assert (still_disabled.enabled, still_disabled.preference_version) == (
            False,
            2,
        )

        reenabled = await service.update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=True,
        )
        assert (reenabled.enabled, reenabled.preference_version) == (True, 3)


async def test_update_repairs_default_before_applying_requested_value(
    session_factory,
) -> None:
    async with session_factory() as session:
        await session.execute(
            delete(ExternalSourceSetting).where(ExternalSourceSetting.source == "nlab")
        )
        await session.commit()

        setting = await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.NLAB,
            enabled=False,
        )

        assert (setting.enabled, setting.preference_version) == (False, 2)
        persisted = await session.scalar(
            select(ExternalSourceSetting).where(ExternalSourceSetting.source == "nlab")
        )
        assert persisted is not None
        assert (persisted.enabled, persisted.preference_version) == (False, 2)
