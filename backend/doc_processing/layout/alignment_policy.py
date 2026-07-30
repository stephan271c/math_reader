"""Stable identity for the canonical PDF/OCR alignment strategy."""

from __future__ import annotations


# This is the held-out loose-context winner under its production identity.
ALIGNMENT_POLICY_ID = "rectangle-local-markdown-v1"
ALIGNMENT_POLICY_IMPLEMENTATION_VERSION = (
    "rectangle-local-markdown-v1-implementation-v1"
)
ALIGNMENT_NORMALIZATION_PROFILE_ID = "geometry-normalization-v1"
ALIGNMENT_POLICY_PROVENANCE_VERSION = 1


__all__ = [
    "ALIGNMENT_NORMALIZATION_PROFILE_ID",
    "ALIGNMENT_POLICY_ID",
    "ALIGNMENT_POLICY_IMPLEMENTATION_VERSION",
    "ALIGNMENT_POLICY_PROVENANCE_VERSION",
]
