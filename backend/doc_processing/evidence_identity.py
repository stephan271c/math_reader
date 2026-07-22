"""Canonical identities for reproducible decision-evidence manifests.

The helpers in this module are intentionally unaware of research-corpus layouts
and human label formats.  They provide the stable, domain-separated identities
that runtime provenance and offline evaluators can share.
"""

from __future__ import annotations

from collections.abc import Mapping

from core.digests import canonical_json_sha256


EVIDENCE_IDENTITY_SCHEMA_VERSION = 1


def _identity(domain: str, payload: Mapping[str, object]) -> str:
    if not domain.strip():
        raise ValueError("evidence identity domain must not be empty")
    return canonical_json_sha256(
        {
            "identity_schema_version": EVIDENCE_IDENTITY_SCHEMA_VERSION,
            "domain": domain,
            "payload": dict(payload),
        },
        ensure_ascii=False,
    )


def build_source_identity(
    *,
    source_kind: str,
    source_payload: Mapping[str, object],
) -> str:
    """Identify one source fact without relying on a visible label or excerpt."""

    if not source_kind.strip():
        raise ValueError("source identity kind must not be empty")
    return _identity(
        "decision-source",
        {"source_kind": source_kind, "source": dict(source_payload)},
    )


def build_decision_identity(
    *,
    decision_kind: str,
    plan_identity: str,
    decision_payload: Mapping[str, object],
) -> str:
    """Bind one deterministic decision to the virtual plan that produced it."""

    if not decision_kind.strip() or not plan_identity.strip():
        raise ValueError("decision kind and plan identity must not be empty")
    return _identity(
        "plan-decision",
        {
            "decision_kind": decision_kind,
            "plan_identity": plan_identity,
            "decision": dict(decision_payload),
        },
    )


def build_review_row_identity(
    *,
    paper_id: str,
    decision_kind: str,
    source_identity: str,
    decision_identity: str,
) -> str:
    """Build a stable row ID independent of presentation and human labels."""

    if not all(
        value.strip()
        for value in (paper_id, decision_kind, source_identity, decision_identity)
    ):
        raise ValueError("review row identity components must not be empty")
    return _identity(
        "review-row",
        {
            "paper_id": paper_id,
            "decision_kind": decision_kind,
            "source_identity": source_identity,
            "decision_identity": decision_identity,
        },
    )


def build_manifest_identity(unsigned_manifest: Mapping[str, object]) -> str:
    """Hash a canonical manifest that does not yet contain ``manifest_hash``."""

    if "manifest_hash" in unsigned_manifest:
        raise ValueError("unsigned evidence manifest must not contain manifest_hash")
    return _identity("review-manifest", unsigned_manifest)


__all__ = [
    "EVIDENCE_IDENTITY_SCHEMA_VERSION",
    "build_decision_identity",
    "build_manifest_identity",
    "build_review_row_identity",
    "build_source_identity",
]
