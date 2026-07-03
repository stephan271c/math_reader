r"""Discover theorem-like environments declared by common LaTeX packages.

Discovery augments the built-in statement environment map with project-local
``\newtheorem``-style declarations. Titles are normalized to statement types
when possible; otherwise the environment name becomes the type so extraction
can still preserve a stable label.
"""

from __future__ import annotations

import re

from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES, ENV_TO_TYPE
from ..syntax.comments import is_position_commented

NEWTHEOREM_RE = re.compile(
    r"\\newtheorem\*?\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)
DECLARETHEOREM_RE = re.compile(
    r"\\declaretheorem(?:\[(?P<options>[^\]]*)\])?\{(?P<env>[^}]+)\}",
    re.IGNORECASE,
)
DECLARETHEOREM_NAME_RE = re.compile(
    r"(?:^|,)\s*name\s*=\s*(?P<value>\{[^{}]*\}|[^,\]]+)",
    re.IGNORECASE,
)
SPNEWTHEOREM_RE = re.compile(
    r"\\spnewtheorem\*?\{(?P<env>[^}]+)\}\{(?P<title>[^}]*)\}",
    re.IGNORECASE,
)
NEWMDTHEOREMENV_RE = re.compile(
    r"\\newmdtheoremenv\*?"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)


def _declaretheorem_title(options: str) -> str | None:
    match = DECLARETHEOREM_NAME_RE.search(options)
    if not match:
        return None
    value = match.group("value").strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1].strip()
    return value or None


def _register_discovered_env(
    *,
    raw_env: str,
    title: str | None,
    env_names: list[str],
    env_to_type: dict[str, str],
    seen: set[str],
) -> None:
    normalized_env = raw_env.strip().lower()
    if not normalized_env:
        return
    mapped_type = normalize_type((title or "").strip()) or normalized_env
    env_to_type[normalized_env] = mapped_type
    if normalized_env in seen:
        return
    env_names.append(normalized_env)
    seen.add(normalized_env)


def discover_statement_environments(
    tex_contents: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Return environment names and type mapping discovered outside comments."""
    env_names = list(ALL_ENV_NAMES)
    env_to_type = dict(ENV_TO_TYPE)
    seen = set(env_names)

    for content in tex_contents.values():
        for match in NEWTHEOREM_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            _register_discovered_env(
                raw_env=match.group("env"),
                title=match.group("title"),
                env_names=env_names,
                env_to_type=env_to_type,
                seen=seen,
            )

        for match in DECLARETHEOREM_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            _register_discovered_env(
                raw_env=match.group("env"),
                title=_declaretheorem_title(match.group("options") or ""),
                env_names=env_names,
                env_to_type=env_to_type,
                seen=seen,
            )

        for match in SPNEWTHEOREM_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            _register_discovered_env(
                raw_env=match.group("env"),
                title=match.group("title"),
                env_names=env_names,
                env_to_type=env_to_type,
                seen=seen,
            )

        for match in NEWMDTHEOREMENV_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            _register_discovered_env(
                raw_env=match.group("env"),
                title=match.group("title"),
                env_names=env_names,
                env_to_type=env_to_type,
                seen=seen,
            )

    return env_names, env_to_type


__all__ = [
    "ALL_ENV_NAMES",
    "DECLARETHEOREM_NAME_RE",
    "DECLARETHEOREM_RE",
    "ENV_TO_TYPE",
    "NEWTHEOREM_RE",
    "NEWMDTHEOREMENV_RE",
    "SPNEWTHEOREM_RE",
    "discover_statement_environments",
]
