"""Application adapter for canonical AUX execution and durable result reuse."""

from __future__ import annotations

from collections.abc import Mapping
import re

from core.digests import canonical_json_sha256
from doc_processing.tex_source import AuxCompilationResult, TexSourceDiagnostic
from doc_processing.tex_source.aux_compiler import RestrictedAuxCompiler


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _persisted_result(payload: Mapping[str, object]) -> AuxCompilationResult:
    status = payload.get("status")
    if status not in {"available", "unavailable"}:
        raise ValueError("only stable AUX results are reusable")
    labels = payload.get("label_to_display_number")
    bibliography = payload.get("bibliography_key_to_marker")
    diagnostics = payload.get("diagnostics")
    metadata = payload.get("metadata")
    if (
        not isinstance(labels, Mapping)
        or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in labels.items()
        )
        or not isinstance(bibliography, Mapping)
        or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in bibliography.items()
        )
        or not isinstance(diagnostics, list)
        or not isinstance(metadata, Mapping)
    ):
        raise ValueError("persisted AUX result has an invalid shape")
    typed_diagnostics: list[TexSourceDiagnostic] = []
    for diagnostic in diagnostics:
        if not isinstance(diagnostic, Mapping):
            raise ValueError("persisted AUX diagnostic has an invalid shape")
        code = diagnostic.get("code")
        message = diagnostic.get("message")
        severity = diagnostic.get("severity", "warning")
        source_file = diagnostic.get("source_file")
        if (
            not isinstance(code, str)
            or not isinstance(message, str)
            or severity not in {"warning", "error"}
            or (source_file is not None and not isinstance(source_file, str))
        ):
            raise ValueError("persisted AUX diagnostic has invalid fields")
        typed_diagnostics.append(
            TexSourceDiagnostic(
                code=code,
                message=message,
                severity="error" if severity == "error" else "warning",
                source_file=source_file,
            )
        )
    had_errors = payload.get("had_errors")
    cache_key = metadata.get("cache_key")
    compiler_identity = metadata.get("compiler_identity")
    parser_version = metadata.get("aux_parser_version")
    policy_version = metadata.get("runner_policy_version")
    if (
        not isinstance(had_errors, bool)
        or not isinstance(cache_key, str)
        or _SHA256_RE.fullmatch(cache_key) is None
        or not isinstance(compiler_identity, str)
        or not compiler_identity
        or not isinstance(parser_version, str)
        or not parser_version
        or not isinstance(policy_version, str)
        or not policy_version
    ):
        raise ValueError("persisted AUX result lacks reusable cache identity")
    typed_status = "available" if status == "available" else "unavailable"
    return AuxCompilationResult(
        status=typed_status,
        label_to_display_number={str(key): str(value) for key, value in labels.items()},
        bibliography_key_to_marker={
            str(key): str(value) for key, value in bibliography.items()
        },
        had_errors=had_errors,
        diagnostics=tuple(typed_diagnostics),
        metadata=dict(metadata),
    )


def persisted_aux_cache(
    payload: Mapping[str, object] | None,
    expected_sha256: str | None,
) -> dict[str, AuxCompilationResult]:
    """Hydrate one stable typed result only when persisted bytes are intact."""

    if (
        payload is None
        or expected_sha256 is None
        or canonical_json_sha256(payload) != expected_sha256
    ):
        return {}
    try:
        result = _persisted_result(payload)
    except ValueError:
        return {}
    cache_key = result.metadata["cache_key"]
    assert isinstance(cache_key, str)
    return {cache_key: result}


def build_aux_compiler(
    *,
    compiler_identity: str,
    persisted_payload: Mapping[str, object] | None = None,
    persisted_sha256: str | None = None,
) -> RestrictedAuxCompiler:
    """Bind app configuration and persisted cache state to the shared compiler."""

    return RestrictedAuxCompiler(
        compiler_identity=compiler_identity,
        cache=persisted_aux_cache(persisted_payload, persisted_sha256),
    )


__all__ = ["build_aux_compiler", "persisted_aux_cache"]
