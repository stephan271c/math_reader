"""Shared discovery of theorem-like environments from LaTeX sources."""

from __future__ import annotations

import re

from .aliases import STATEMENT_ENVIRONMENTS
from .normalization import normalize_type
from .text_normalization import is_position_commented

ALL_ENV_NAMES: list[str] = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

ENV_TO_TYPE: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    for variant in variants:
        ENV_TO_TYPE[variant] = canonical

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


def discover_statement_environments(tex_contents: dict[str, str]) -> tuple[list[str], dict[str, str]]:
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
