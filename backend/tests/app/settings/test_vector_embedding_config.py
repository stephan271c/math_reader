from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.settings.ocr import (
    DEFAULT_VECTOR_EMBEDDING_PREFERENCE,
    VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
    MineruOcrPreference,
    OcrConfigRepository,
    OcrConfigurationError,
    VectorEmbeddingPreference,
    VectorEmbeddingSettingsService,
    resolve_boot_vector_embedding_preference,
    serialize_vector_embedding_boot_preference,
)


def test_missing_config_defaults_to_gpu_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "config.json"

    assert (
        OcrConfigRepository(path).read_vector_embeddings()
        == DEFAULT_VECTOR_EMBEDDING_PREFERENCE
    )
    assert not path.exists()


def test_embedding_write_preserves_ocr_and_round_trips(tmp_path: Path) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    ocr = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru/bin/mineru",
    )
    repository.write(ocr)

    preference = VectorEmbeddingPreference(device="cpu")
    repository.write_vector_embeddings(preference)

    assert repository.read() == ocr
    assert repository.read_vector_embeddings() == preference
    assert json.loads(repository.path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "ocr": ocr.model_dump(mode="json"),
        "vector_embeddings": {"device": "cpu"},
    }


def test_ocr_write_preserves_embedding_preference(tmp_path: Path) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    cpu = VectorEmbeddingPreference(device="cpu")
    repository.write_vector_embeddings(cpu)

    repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))

    assert repository.read_vector_embeddings() == cpu


def test_service_update_changes_configured_without_changing_active(
    tmp_path: Path,
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    service = VectorEmbeddingSettingsService(
        repository,
        active=VectorEmbeddingPreference(device="gpu"),
    )

    status = service.update(VectorEmbeddingPreference(device="cpu"))

    assert status.active.device == "gpu"
    assert status.configured.device == "cpu"


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_boot_preference_round_trip(device: str) -> None:
    preference = VectorEmbeddingPreference(device=device)  # type: ignore[arg-type]
    payload = serialize_vector_embedding_boot_preference(preference)

    assert (
        resolve_boot_vector_embedding_preference(
            environ={VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV: payload}
        )
        == preference
    )


@pytest.mark.parametrize("payload", [None, " ", '{"device":"metal"}'])
def test_boot_preference_rejects_missing_or_invalid_payload(
    payload: str | None,
) -> None:
    environ = {} if payload is None else {VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV: payload}

    with pytest.raises(OcrConfigurationError):
        resolve_boot_vector_embedding_preference(environ=environ)
