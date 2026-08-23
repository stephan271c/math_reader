"""Small, deployment-neutral metric interface for application telemetry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
import json
import logging
from math import isfinite
import re
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

type MetricValue = int | float | Decimal
type MetricKind = Literal["counter", "histogram"]

_METRIC_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
_LABEL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_LABEL_VALUE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")


@dataclass(frozen=True, slots=True)
class MetricSample:
    """One validated counter increment or histogram observation."""

    name: str
    kind: MetricKind
    value: MetricValue
    labels: Mapping[str, str]

    def __post_init__(self) -> None:
        if not _METRIC_NAME_PATTERN.fullmatch(self.name):
            raise ValueError("metric name must be a bounded snake-case token")
        if self.kind not in {"counter", "histogram"}:
            raise ValueError("metric kind must be counter or histogram")
        if isinstance(self.value, bool) or not isinstance(
            self.value, int | float | Decimal
        ):
            raise TypeError("metric value must be numeric")
        finite = (
            self.value.is_finite()
            if isinstance(self.value, Decimal)
            else isfinite(self.value)
        )
        if not finite or self.value < 0:
            raise ValueError("metric value must be finite and non-negative")
        labels = dict(self.labels)
        for name, value in labels.items():
            if not _LABEL_NAME_PATTERN.fullmatch(name):
                raise ValueError("metric label names must be bounded snake-case tokens")
            if not isinstance(value, str) or not _LABEL_VALUE_PATTERN.fullmatch(value):
                raise ValueError("metric label values must be bounded tokens")
        object.__setattr__(self, "labels", labels)


class MetricSink(Protocol):
    """Minimal sink implemented by log collectors or deployment adapters."""

    def emit(self, sample: MetricSample) -> None: ...


class StructuredLogMetricSink:
    """Emit metric samples as structured logs for the deployment collector."""

    def emit(self, sample: MetricSample) -> None:
        payload = {
            "metric": sample.name,
            "kind": sample.kind,
            "value": str(sample.value),
            "labels": dict(sample.labels),
        }
        logger.info(
            "metric=%s",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )


DEFAULT_METRIC_SINK: MetricSink = StructuredLogMetricSink()
