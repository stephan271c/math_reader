"""Application-preferences adapter for the Docker-backed shell launcher."""

from __future__ import annotations

import sys

from pydantic import ValidationError

from app.settings.application_preferences import (
    ApplicationPreferencesFile,
    serialize_ocr_boot_preference,
    serialize_vector_embedding_boot_preference,
)


def main() -> int:
    try:
        config = ApplicationPreferencesFile.model_validate_json(sys.stdin.buffer.read())
    except ValidationError as exc:
        print(f"Application preferences are invalid: {exc}", file=sys.stderr)
        return 2

    print(config.ocr.provider)
    print(serialize_ocr_boot_preference(config.ocr))
    print(config.vector_embeddings.device)
    print(serialize_vector_embedding_boot_preference(config.vector_embeddings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
