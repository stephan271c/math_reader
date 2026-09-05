"""Revisioned model capability facts shared by catalog and route authority."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Literal, TypedDict, cast

from app.llm_registry.contracts import (
    ApiProtocol,
    admit_api_protocol,
    normalize_invocation_base_url,
)
from app.llm_registry.reasoning_capabilities import (
    ModelReasoningControl,
    StoredReasoningControlV1,
)
from doc_processing.llm_io.reasoning import validate_reasoning_effort


CapabilitySourceKind = Literal[
    "remote",
    "models_dev",
    "provider_policy",
    "litellm",
    "manual_validation",
    "provisional_fallback",
]

_SCHEMA_VERSION = 1
_MAX_SOURCES = 8
_MAX_SOURCE_REVISION_LENGTH = 256
_PROTOCOL_ORDER: tuple[ApiProtocol, ...] = ("chat_completions", "responses")
_SOURCE_ORDER: tuple[CapabilitySourceKind, ...] = (
    "remote",
    "models_dev",
    "provider_policy",
    "litellm",
    "manual_validation",
    "provisional_fallback",
)
_SOURCE_ORDER_INDEX = {kind: index for index, kind in enumerate(_SOURCE_ORDER)}


class StoredCapabilitySourceV1(TypedDict):
    kind: CapabilitySourceKind
    revision: str


class StoredModelCapabilitiesV1(TypedDict):
    schema_version: int
    revision: str
    supported_protocols: list[ApiProtocol]
    preferred_protocol: ApiProtocol
    reasoning_control: StoredReasoningControlV1 | None
    sources: list[StoredCapabilitySourceV1]


@dataclass(frozen=True, slots=True)
class CapabilitySourceRef:
    """One bounded source revision contributing to capability authority."""

    kind: CapabilitySourceKind
    revision: str

    def __post_init__(self) -> None:
        if self.kind not in _SOURCE_ORDER_INDEX:
            raise ValueError("Capability source kind is unsupported.")
        if (
            not isinstance(self.revision, str)
            or not self.revision.strip()
            or self.revision != self.revision.strip()
            or "\x00" in self.revision
            or len(self.revision) > _MAX_SOURCE_REVISION_LENGTH
        ):
            raise ValueError("Capability source revision is invalid.")


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """One immutable, self-revisioned model execution capability snapshot."""

    supported_protocols: tuple[ApiProtocol, ...]
    preferred_protocol: ApiProtocol
    reasoning_control: ModelReasoningControl | None
    sources: tuple[CapabilitySourceRef, ...]
    revision: str

    def __post_init__(self) -> None:
        canonical_protocols = _canonical_protocols(self.supported_protocols)
        if self.supported_protocols != canonical_protocols:
            raise ValueError("Supported protocols must use canonical order.")
        if self.preferred_protocol not in canonical_protocols:
            raise ValueError("Preferred protocol must be supported.")
        canonical_sources = _canonical_sources(self.sources)
        if self.sources != canonical_sources:
            raise ValueError("Capability sources must use canonical order.")
        expected_revision = _capability_revision(
            supported_protocols=canonical_protocols,
            preferred_protocol=self.preferred_protocol,
            reasoning_control=self.reasoning_control,
            sources=canonical_sources,
        )
        if self.revision != expected_revision:
            raise ValueError("Model capability revision does not match its facts.")


def build_model_capabilities(
    *,
    supported_protocols: Sequence[ApiProtocol],
    preferred_protocol: ApiProtocol,
    reasoning_control: ModelReasoningControl | None,
    sources: Sequence[CapabilitySourceRef],
) -> ModelCapabilities:
    """Build canonical V1 facts and their deterministic content revision."""

    protocols = _canonical_protocols(supported_protocols)
    preferred = admit_api_protocol(preferred_protocol)
    if preferred not in protocols:
        raise ValueError("Preferred protocol must be supported.")
    canonical_sources = _canonical_sources(sources)
    return ModelCapabilities(
        supported_protocols=protocols,
        preferred_protocol=preferred,
        reasoning_control=reasoning_control,
        sources=canonical_sources,
        revision=_capability_revision(
            supported_protocols=protocols,
            preferred_protocol=preferred,
            reasoning_control=reasoning_control,
            sources=canonical_sources,
        ),
    )


def encode_model_capabilities(
    capabilities: ModelCapabilities,
) -> StoredModelCapabilitiesV1:
    """Encode the exact JSON-safe V1 persistence contract."""

    control = capabilities.reasoning_control
    return {
        "schema_version": _SCHEMA_VERSION,
        "revision": capabilities.revision,
        "supported_protocols": list(capabilities.supported_protocols),
        "preferred_protocol": capabilities.preferred_protocol,
        "reasoning_control": (
            None
            if control is None
            else {
                "kind": control.kind,
                "options": list(control.options),
                "default": control.default,
            }
        ),
        "sources": [
            {"kind": source.kind, "revision": source.revision}
            for source in capabilities.sources
        ],
    }


def decode_model_capabilities(value: object) -> ModelCapabilities:
    """Strictly decode V1 facts, rejecting stale or internally mixed caches."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "revision",
        "supported_protocols",
        "preferred_protocol",
        "reasoning_control",
        "sources",
    }:
        raise ValueError("Model capabilities must have the exact V1 fields.")
    version = value["schema_version"]
    if isinstance(version, bool) or version != _SCHEMA_VERSION:
        raise ValueError("Model capabilities have an unsupported schema version.")
    revision = value["revision"]
    raw_protocols = value["supported_protocols"]
    raw_sources = value["sources"]
    if (
        not isinstance(revision, str)
        or not isinstance(raw_protocols, list)
        or not isinstance(raw_sources, list)
        or len(raw_sources) > _MAX_SOURCES
    ):
        raise ValueError("Model capabilities contain invalid collection fields.")
    try:
        protocols = cast(
            tuple[ApiProtocol, ...],
            tuple(admit_api_protocol(item) for item in raw_protocols),
        )
        preferred = admit_api_protocol(value["preferred_protocol"])
        sources = tuple(_decode_source(item) for item in raw_sources)
        reasoning_control = _decode_reasoning_control(value["reasoning_control"])
        return ModelCapabilities(
            supported_protocols=protocols,
            preferred_protocol=preferred,
            reasoning_control=reasoning_control,
            sources=sources,
            revision=revision,
        )
    except (TypeError, ValueError):
        raise ValueError("Model capabilities contain invalid V1 facts.") from None


def stable_capability_source_revision(prefix: str, value: object) -> str:
    """Hash one normalized secret-free source projection into a stable revision."""

    if (
        not isinstance(prefix, str)
        or not prefix
        or not prefix.replace("-", "").replace("_", "").isalnum()
    ):
        raise ValueError("Capability revision prefix is invalid.")
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return f"{prefix}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def cached_model_capabilities(
    value: object, *, mirrored_protocol: ApiProtocol
) -> ModelCapabilities | None:
    """Return a synchronized V1 row cache, or ``None`` for stale/mixed data."""

    try:
        capabilities = decode_model_capabilities(value)
    except ValueError:
        return None
    return (
        capabilities if capabilities.preferred_protocol == mirrored_protocol else None
    )


def capabilities_are_provisional(capabilities: ModelCapabilities) -> bool:
    """Whether the preference is only TODO-2078's last-resort Chat fallback."""

    return any(source.kind == "provisional_fallback" for source in capabilities.sources)


def connection_capability_identity(
    *,
    provider_slug: str,
    effective_base_url: str,
    credential_ciphertext: str,
) -> str:
    """Return a secret-safe identity for one exact invocation connection."""

    normalized_base_url = normalize_invocation_base_url(effective_base_url)
    if normalized_base_url is None:
        raise ValueError("Invocation base URL is required.")
    return stable_capability_source_revision(
        "connection-v1",
        {
            "provider_slug": provider_slug,
            "effective_base_url": normalized_base_url,
            "credential_ciphertext": credential_ciphertext,
        },
    )


def protocol_capability_fact(
    *,
    protocol: ApiProtocol,
    source: CapabilitySourceRef,
    reasoning_control: ModelReasoningControl | None = None,
) -> ModelCapabilities:
    """Build one bounded positive protocol fact for the canonical resolver."""

    return build_model_capabilities(
        supported_protocols=(protocol,),
        preferred_protocol=protocol,
        reasoning_control=reasoning_control,
        sources=(source,),
    )


def provider_policy_capability_fact(
    *,
    provider_slug: str,
    reasoning_control: ModelReasoningControl | None = None,
) -> ModelCapabilities | None:
    """Project one provider descriptor policy into a capability fact."""

    from app.llm_registry.provider_catalog import provider_descriptor

    protocol = provider_descriptor(provider_slug).api_protocol_policy
    if protocol is None:
        return None
    return protocol_capability_fact(
        protocol=protocol,
        reasoning_control=reasoning_control,
        source=CapabilitySourceRef("provider_policy", "provider-policy-v1"),
    )


def bundled_capability_fact(
    *,
    protocol: ApiProtocol | None,
    catalog_revision: str,
    reasoning_control: ModelReasoningControl | None = None,
) -> ModelCapabilities | None:
    """Project optional installed-catalog protocol knowledge into one fact."""

    if protocol is None:
        return None
    return protocol_capability_fact(
        protocol=protocol,
        reasoning_control=reasoning_control,
        source=CapabilitySourceRef("litellm", catalog_revision),
    )


def provisional_chat_capability_fact(
    *,
    provider_slug: str,
    reasoning_control: ModelReasoningControl | None = None,
) -> ModelCapabilities | None:
    """Return the bounded provisional Chat fact for eligible adapter families."""

    from app.llm_registry.provider_catalog import provider_descriptor

    if provider_descriptor(provider_slug).adapter_family not in {
        "zai",
        "openai",
        "openai_compatible",
        "openrouter",
    }:
        return None
    return protocol_capability_fact(
        protocol="chat_completions",
        reasoning_control=reasoning_control,
        source=CapabilitySourceRef("provisional_fallback", "chat-fallback-v1"),
    )


def manual_capability_source_revision(
    *,
    provider_slug: str,
    remote_model_id: str,
    protocol: ApiProtocol,
    connection_identity: str,
) -> str:
    """Revision one manual validation against its exact saved connection."""

    return stable_capability_source_revision(
        "manual-validation-v1",
        {
            "provider_slug": provider_slug,
            "remote_model_id": remote_model_id,
            "protocol": protocol,
            "connection_identity": connection_identity,
        },
    )


def resolve_current_model_capabilities(
    *,
    manual: ModelCapabilities | None = None,
    discovered: ModelCapabilities | None = None,
    provider_policy: ModelCapabilities | None = None,
    bundled: ModelCapabilities | None = None,
    provisional: ModelCapabilities | None = None,
) -> ModelCapabilities | None:
    """Apply the sole precedence for replaceable current capability authority."""

    if manual is not None:
        return manual
    facts = [
        capability
        for capability in (discovered, provider_policy, bundled, provisional)
        if capability is not None
    ]
    if not facts:
        return None
    primary = facts[0]
    return build_model_capabilities(
        supported_protocols=tuple(
            protocol
            for capability in facts
            for protocol in capability.supported_protocols
        ),
        preferred_protocol=primary.preferred_protocol,
        reasoning_control=next(
            (
                capability.reasoning_control
                for capability in facts
                if capability.reasoning_control is not None
            ),
            None,
        ),
        sources=tuple(
            dict.fromkeys(
                source for capability in facts for source in capability.sources
            )
        ),
    )


def validated_manual_capabilities(
    capabilities: ModelCapabilities | None,
    *,
    provider_slug: str,
    remote_model_id: str,
    connection_identity: str,
) -> ModelCapabilities | None:
    """Admit a manual cache only for the connection that validated it."""

    if capabilities is None:
        return None
    expected = CapabilitySourceRef(
        "manual_validation",
        manual_capability_source_revision(
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
            protocol=capabilities.preferred_protocol,
            connection_identity=connection_identity,
        ),
    )
    return capabilities if expected in capabilities.sources else None


def _decode_source(value: object) -> CapabilitySourceRef:
    if not isinstance(value, Mapping) or set(value) != {"kind", "revision"}:
        raise ValueError("Capability source must have the exact V1 fields.")
    kind = value["kind"]
    if not isinstance(kind, str):
        raise ValueError("Capability source kind is invalid.")
    return CapabilitySourceRef(
        kind=cast(CapabilitySourceKind, kind),
        revision=value["revision"],  # type: ignore[arg-type]
    )


def _decode_reasoning_control(value: object) -> ModelReasoningControl | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "kind",
        "options",
        "default",
    }:
        raise ValueError("Reasoning control must have the exact V1 fields.")
    kind = value["kind"]
    raw_options = value["options"]
    raw_default = value["default"]
    if kind not in {"effort", "toggle"} or not isinstance(raw_options, list):
        raise ValueError("Reasoning control contains invalid V1 facts.")
    options = tuple(validate_reasoning_effort(option) for option in raw_options)
    default = validate_reasoning_effort(raw_default)
    if default is None or any(option is None for option in options):
        raise ValueError("Reasoning control cannot contain null values.")
    return ModelReasoningControl(
        kind=cast(Literal["effort", "toggle"], kind),
        options=cast(tuple, options),
        default=default,
    )


def _canonical_protocols(
    protocols: Sequence[ApiProtocol],
) -> tuple[ApiProtocol, ...]:
    admitted = {admit_api_protocol(protocol) for protocol in protocols}
    if not admitted:
        raise ValueError("Supported protocols must be nonempty.")
    return tuple(protocol for protocol in _PROTOCOL_ORDER if protocol in admitted)


def _canonical_sources(
    sources: Sequence[CapabilitySourceRef],
) -> tuple[CapabilitySourceRef, ...]:
    if not sources or len(sources) > _MAX_SOURCES or len(set(sources)) != len(sources):
        raise ValueError("Capability sources must be nonempty, bounded, and unique.")
    return tuple(
        sorted(
            sources,
            key=lambda source: (_SOURCE_ORDER_INDEX[source.kind], source.revision),
        )
    )


def _capability_revision(
    *,
    supported_protocols: tuple[ApiProtocol, ...],
    preferred_protocol: ApiProtocol,
    reasoning_control: ModelReasoningControl | None,
    sources: tuple[CapabilitySourceRef, ...],
) -> str:
    control = reasoning_control
    return stable_capability_source_revision(
        "capability-v1",
        {
            "supported_protocols": list(supported_protocols),
            "preferred_protocol": preferred_protocol,
            "reasoning_control": (
                None
                if control is None
                else {
                    "kind": control.kind,
                    "options": list(control.options),
                    "default": control.default,
                }
            ),
            "sources": [
                {"kind": source.kind, "revision": source.revision} for source in sources
            ],
        },
    )


__all__ = [
    "CapabilitySourceKind",
    "CapabilitySourceRef",
    "ModelCapabilities",
    "StoredModelCapabilitiesV1",
    "build_model_capabilities",
    "cached_model_capabilities",
    "capabilities_are_provisional",
    "connection_capability_identity",
    "decode_model_capabilities",
    "encode_model_capabilities",
    "manual_capability_source_revision",
    "resolve_current_model_capabilities",
    "stable_capability_source_revision",
    "validated_manual_capabilities",
]
