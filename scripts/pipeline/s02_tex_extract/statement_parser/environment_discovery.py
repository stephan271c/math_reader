"""Discovery of statement-like environments from TeX sources."""

from __future__ import annotations

from scripts.pipeline.s02_tex_extract.reference_parser import normalize_type

from .constants import ALL_ENV_NAMES, ENV_TO_TYPE, NEWTHEOREM_RE
from .text_utils import is_position_commented


def discover_statement_environments(tex_contents: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    env_names = list(ALL_ENV_NAMES)
    env_to_type = dict(ENV_TO_TYPE)
    seen = set(env_names)

    for content in tex_contents.values():
        for match in NEWTHEOREM_RE.finditer(content):
            if is_position_commented(content, match.start()):
                continue
            raw_env = match.group("env").strip().lower()
            if not raw_env:
                continue
            title = match.group("title").strip()
            mapped_type = normalize_type(title) or raw_env

            env_to_type[raw_env] = mapped_type
            if raw_env not in seen:
                env_names.append(raw_env)
                seen.add(raw_env)

    return env_names, env_to_type
