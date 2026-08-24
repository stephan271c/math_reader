"""Deliberately invalid node collected only by the execution-tier contract."""

from __future__ import annotations

import pytest


@pytest.mark.component
def test_component_cannot_use_application_session_factory(session_factory) -> None:
    raise AssertionError("collection must reject this incompatible fixture")
