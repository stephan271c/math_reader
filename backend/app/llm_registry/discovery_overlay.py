"""Validated codec for one provider connection's discovery observation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.core.exceptions import ConflictError
from app.llm_registry.contracts import DiscoveredModel, admit_remote_model_id
from app.llm_registry.model_capabilities import (
    ModelCapabilities,
    capabilities_are_provisional,
    decode_model_capabilities,
    encode_model_capabilities,
)

if TYPE_CHECKING:
    from app.llm_registry.provider_catalog import ProviderDescriptor


_MAX_DISCOVERED_MODELS = 1_000


@dataclass(frozen=True, slots=True)
class DiscoveredModelAdmission:
    model: DiscoveredModel
    capabilities: ModelCapabilities

    @property
    def api_protocol(self):
        """Concrete preference compatibility view for admitted work."""

        return self.capabilities.preferred_protocol

    @property
    def api_protocol_is_provisional(self) -> bool:
        return capabilities_are_provisional(self.capabilities)


@dataclass(frozen=True, slots=True)
class DiscoveryObservation:
    """One complete membership observation plus sparse capability enrichment."""

    membership: tuple[DiscoveredModel, ...]
    capabilities: tuple[DiscoveredModelAdmission, ...]
    unsupported_model_ids: frozenset[str] = frozenset()
    refreshed_at: datetime | None = None

    def __post_init__(self) -> None:
        member_ids = tuple(model.remote_model_id for model in self.membership)
        if len(member_ids) > _MAX_DISCOVERED_MODELS or len(set(member_ids)) != len(
            member_ids
        ):
            raise ValueError("discovery membership is invalid")
        capability_ids = tuple(
            admission.model.remote_model_id for admission in self.capabilities
        )
        if len(set(capability_ids)) != len(capability_ids) or not set(
            capability_ids
        ).issubset(member_ids):
            raise ValueError("discovery capabilities are invalid")
        if not self.unsupported_model_ids.issubset(
            member_ids
        ) or self.unsupported_model_ids.intersection(capability_ids):
            raise ValueError("unsupported discovery identities are invalid")
        if self.refreshed_at is not None and self.refreshed_at.utcoffset() is None:
            raise ValueError("discovery refresh time must include a timezone")


def encode_discovery_overlay(observation: DiscoveryObservation) -> dict[str, object]:
    """Encode complete membership and sparse capabilities independently."""

    encoded: dict[str, object] = {
        "schema_version": 5,
        "membership": [
            {
                "remote_model_id": model.remote_model_id,
                "display_name": model.display_name,
            }
            for model in observation.membership
        ],
        "capabilities": [
            {
                "remote_model_id": admission.model.remote_model_id,
                "capabilities": encode_model_capabilities(admission.capabilities),
            }
            for admission in observation.capabilities
        ],
        "unsupported_model_ids": sorted(observation.unsupported_model_ids),
    }
    if observation.refreshed_at is not None:
        encoded["refreshed_at"] = observation.refreshed_at.astimezone(
            timezone.utc
        ).isoformat()
    return encoded


def decode_discovery_observation(value: object) -> DiscoveryObservation | None:
    """Decode complete membership when the stored version proves that fact."""

    if value is None:
        return None
    schema_version, raw = _observation_document(value)
    if schema_version == 1:
        return None
    if schema_version in {2, 3}:
        return DiscoveryObservation(
            membership=_decode_legacy_membership(raw, schema_version=schema_version),
            capabilities=(),
        )
    if schema_version == 4:
        # V4 stored only capability-bearing entries. Those capabilities remain
        # readable, but the list cannot prove complete live membership.
        return None
    if schema_version != 5:
        raise ConflictError("Stored model discovery observation is invalid.")
    fields = set(raw)
    required_fields = {
        "schema_version",
        "membership",
        "capabilities",
    }
    optional_fields = {
        "unsupported_model_ids",
        "refreshed_at",
    }
    if not required_fields.issubset(fields) or not fields.issubset(
        required_fields | optional_fields
    ):
        raise ConflictError("Stored model discovery observation is invalid.")
    membership = _decode_membership(raw["membership"])
    capabilities = _decode_capabilities(
        raw["capabilities"],
        member_by_id={model.remote_model_id: model for model in membership},
    )
    unsupported_model_ids = (
        frozenset()
        if "unsupported_model_ids" not in raw
        else _decode_unsupported_model_ids(
            raw["unsupported_model_ids"],
            member_ids=frozenset(model.remote_model_id for model in membership),
        )
    )
    refreshed_at = (
        None if "refreshed_at" not in raw else _decode_refreshed_at(raw["refreshed_at"])
    )
    try:
        return DiscoveryObservation(
            membership,
            capabilities,
            unsupported_model_ids,
            refreshed_at,
        )
    except ValueError:
        raise ConflictError("Stored model discovery observation is invalid.") from None


def decode_discovery_overlay(value: object) -> tuple[DiscoveredModelAdmission, ...]:
    """Decode only current revisioned capability authority."""

    if value is None:
        return ()
    schema_version, raw = _observation_document(value)
    if schema_version in {1, 2, 3}:
        return ()
    if schema_version == 4:
        if set(raw) != {"schema_version", "models"}:
            raise ConflictError("Stored model discovery observation is invalid.")
        membership = _decode_v4_membership(raw["models"])
        return _decode_v4_capabilities(raw["models"], membership=membership)
    observation = decode_discovery_observation(value)
    return () if observation is None else observation.capabilities


def current_discovery_observation(value: object) -> DiscoveryObservation | None:
    """Return complete membership, preserving an authoritative empty set."""

    return decode_discovery_observation(value)


def authoritative_live_model_ids(
    descriptor: ProviderDescriptor,
    value: object,
) -> frozenset[str] | None:
    """Return connection-scoped membership authority for non-manual providers."""

    if (
        not descriptor.supports_live_discovery
        or descriptor.catalog_strategy == "manual"
    ):
        return None
    observation = current_discovery_observation(value)
    if observation is None:
        return None
    return frozenset(model.remote_model_id for model in observation.membership)


def _observation_document(value: object) -> tuple[int, Mapping[str, object]]:
    if not isinstance(value, Mapping):
        raise ConflictError("Stored model discovery observation is invalid.")
    schema_version = value.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ConflictError("Stored model discovery observation is invalid.")
    return schema_version, value


def _decode_membership(value: object) -> tuple[DiscoveredModel, ...]:
    if not isinstance(value, list) or len(value) > _MAX_DISCOVERED_MODELS:
        raise ConflictError("Stored model discovery observation is invalid.")
    decoded: list[DiscoveredModel] = []
    seen: set[str] = set()
    for raw_model in value:
        if not isinstance(raw_model, Mapping) or set(raw_model) != {
            "remote_model_id",
            "display_name",
        }:
            raise ConflictError("Stored model discovery observation is invalid.")
        model = _decode_model_identity(raw_model)
        if model.remote_model_id in seen:
            raise ConflictError("Stored model discovery observation is invalid.")
        seen.add(model.remote_model_id)
        decoded.append(model)
    return tuple(decoded)


def _decode_refreshed_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise ConflictError("Stored model discovery observation is invalid.")
    try:
        refreshed_at = datetime.fromisoformat(value)
    except ValueError:
        raise ConflictError("Stored model discovery observation is invalid.") from None
    if refreshed_at.utcoffset() is None:
        raise ConflictError("Stored model discovery observation is invalid.")
    return refreshed_at.astimezone(timezone.utc)


def _decode_legacy_membership(
    raw: Mapping[str, object], *, schema_version: int
) -> tuple[DiscoveredModel, ...]:
    if set(raw) != {"schema_version", "models"}:
        raise ConflictError("Stored model discovery observation is invalid.")
    raw_models = raw["models"]
    if not isinstance(raw_models, list) or len(raw_models) > _MAX_DISCOVERED_MODELS:
        raise ConflictError("Stored model discovery observation is invalid.")
    expected = {
        "remote_model_id",
        "display_name",
        "api_protocol",
        "execution_facts",
    }
    if schema_version == 3:
        expected.add("api_protocol_is_provisional")
    identities: list[dict[str, object]] = []
    for raw_model in raw_models:
        if not isinstance(raw_model, Mapping) or set(raw_model) != expected:
            raise ConflictError("Stored model discovery observation is invalid.")
        identities.append(
            {
                "remote_model_id": raw_model["remote_model_id"],
                "display_name": raw_model["display_name"],
            }
        )
    return _decode_membership(identities)


def _decode_v4_membership(value: object) -> tuple[DiscoveredModel, ...]:
    if not isinstance(value, list) or len(value) > _MAX_DISCOVERED_MODELS:
        raise ConflictError("Stored model discovery observation is invalid.")
    identities: list[dict[str, object]] = []
    for raw_model in value:
        if not isinstance(raw_model, Mapping) or set(raw_model) != {
            "remote_model_id",
            "display_name",
            "capabilities",
        }:
            raise ConflictError("Stored model discovery observation is invalid.")
        identities.append(
            {
                "remote_model_id": raw_model["remote_model_id"],
                "display_name": raw_model["display_name"],
            }
        )
    return _decode_membership(identities)


def _decode_capabilities(
    value: object, *, member_by_id: Mapping[str, DiscoveredModel]
) -> tuple[DiscoveredModelAdmission, ...]:
    if not isinstance(value, list) or len(value) > _MAX_DISCOVERED_MODELS:
        raise ConflictError("Stored model discovery observation is invalid.")
    decoded: list[DiscoveredModelAdmission] = []
    seen: set[str] = set()
    for raw_capabilities in value:
        if not isinstance(raw_capabilities, Mapping) or set(raw_capabilities) != {
            "remote_model_id",
            "capabilities",
        }:
            raise ConflictError("Stored model discovery observation is invalid.")
        try:
            remote_model_id = admit_remote_model_id(raw_capabilities["remote_model_id"])
            capabilities = decode_model_capabilities(raw_capabilities["capabilities"])
            model = member_by_id[remote_model_id]
        except (KeyError, ValueError):
            raise ConflictError(
                "Stored model discovery observation is invalid."
            ) from None
        if remote_model_id in seen:
            raise ConflictError("Stored model discovery observation is invalid.")
        seen.add(remote_model_id)
        decoded.append(DiscoveredModelAdmission(model, capabilities))
    return tuple(decoded)


def _decode_v4_capabilities(
    value: object, *, membership: tuple[DiscoveredModel, ...]
) -> tuple[DiscoveredModelAdmission, ...]:
    if not isinstance(value, list):
        raise ConflictError("Stored model discovery observation is invalid.")
    return _decode_capabilities(
        [
            {
                "remote_model_id": raw_model["remote_model_id"],
                "capabilities": raw_model["capabilities"],
            }
            for raw_model in value
        ],
        member_by_id={model.remote_model_id: model for model in membership},
    )


def _decode_unsupported_model_ids(
    value: object, *, member_ids: frozenset[str]
) -> frozenset[str]:
    if not isinstance(value, list) or len(value) > _MAX_DISCOVERED_MODELS:
        raise ConflictError("Stored model discovery observation is invalid.")
    try:
        decoded = tuple(admit_remote_model_id(item) for item in value)
    except ValueError:
        raise ConflictError("Stored model discovery observation is invalid.") from None
    if len(set(decoded)) != len(decoded) or not set(decoded).issubset(member_ids):
        raise ConflictError("Stored model discovery observation is invalid.")
    return frozenset(decoded)


def _decode_model_identity(raw_model: Mapping[str, object]) -> DiscoveredModel:
    try:
        remote_model_id = admit_remote_model_id(raw_model["remote_model_id"])
    except ValueError:
        raise ConflictError("Stored model discovery observation is invalid.") from None
    display_name = raw_model["display_name"]
    if (
        not isinstance(display_name, str)
        or not display_name.strip()
        or len(display_name) > 512
    ):
        raise ConflictError("Stored model discovery observation is invalid.")
    return DiscoveredModel(remote_model_id, display_name.strip())


__all__ = [
    "DiscoveredModelAdmission",
    "DiscoveryObservation",
    "authoritative_live_model_ids",
    "current_discovery_observation",
    "decode_discovery_observation",
    "decode_discovery_overlay",
    "encode_discovery_overlay",
]
