from __future__ import annotations

from app.observability import usage_groups


def test_usage_group_registry_is_canonical() -> None:
    assert usage_groups.supported_usage_group_values() == tuple(
        group.value for group in usage_groups.UsageGroupBy
    )
    assert tuple(usage_groups.USAGE_GROUPS) == tuple(usage_groups.UsageGroupBy)
    assert usage_groups.USAGE_GROUPS[
        usage_groups.UsageGroupBy.MODEL
    ].key_disambiguation == ("provider:model")
    assert all(
        usage_groups.USAGE_GROUPS[group].excludes_null_identity_values
        for group in (
            usage_groups.UsageGroupBy.DOCUMENT,
            usage_groups.UsageGroupBy.THREAD,
            usage_groups.UsageGroupBy.CHAT_TURN,
        )
    )
