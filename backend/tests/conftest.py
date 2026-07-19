"""Process-wide safety policy for the backend test suite."""

from __future__ import annotations

import os

import pytest


# Backend tests use deterministic fakes for model inference. Disable host CUDA
# before pytest imports any application modules so xdist workers cannot
# accidentally allocate GPU or pinned system memory.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


@pytest.fixture(scope="session", autouse=True)
def _require_cpu_only_test_worker() -> None:
    """Verify every executing pytest worker inherited the CPU-only policy."""
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
