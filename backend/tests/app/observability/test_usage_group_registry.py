from __future__ import annotations

from app.observability import usage_groups


def test_usage_group_registry_is_canonical() -> None:
    assert usage_groups.supported_usage_group_values() == tuple(
        group.value for group in usage_groups.UsageGroupBy
    )
    assert tuple(usage_groups.USAGE_GROUPS) == tuple(usage_groups.UsageGroupBy)
    assert all(not hasattr(spec, "name") for spec in usage_groups.USAGE_GROUPS.values())
