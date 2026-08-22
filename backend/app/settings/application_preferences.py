"""POSIX file boundary for application-wide non-secret preferences."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from app.core.exceptions import AppError


APPLICATION_PREFERENCES_SCHEMA_VERSION = 1
APPLICATION_PREFERENCES_PATH_ENV = "MATH_READER_CONFIG_PATH"
OCR_BOOT_PREFERENCE_ENV = "MATH_READER_OCR_BOOT_PREFERENCE"
VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV = "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE"


class ApplicationPreferencesError(AppError):
    """Application preferences could not be read, validated, or written."""

    code = "application_preferences_error"
    message = "Application preferences could not be loaded."


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class GlmOcrPreference(_StrictFrozenModel):
    """Select the application-owned GLM-OCR runtime."""

    provider: Literal["glmocr"]


class MineruOcrPreference(_StrictFrozenModel):
    """Select MinerU, optionally through one explicit POSIX executable path."""

    provider: Literal["mineru"]
    mineru_executable: str | None

    @field_validator("mineru_executable")
    @classmethod
    def validate_mineru_executable(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("MinerU executable must be nonblank when present.")
        if "\x00" in value:
            raise ValueError("MinerU executable must not contain NUL characters.")
        if not PurePosixPath(value).is_absolute():
            raise ValueError(
                "MinerU executable must be an absolute POSIX path when present."
            )
        return value


OcrPreference = Annotated[
    GlmOcrPreference | MineruOcrPreference,
    Field(discriminator="provider"),
]


class VectorEmbeddingPreference(_StrictFrozenModel):
    """Select the processor used for vector-embedding inference."""

    device: Literal["cpu", "gpu"]


DEFAULT_VECTOR_EMBEDDING_PREFERENCE = VectorEmbeddingPreference(device="gpu")
_VECTOR_EMBEDDING_PREFERENCE_ADAPTER = TypeAdapter(VectorEmbeddingPreference)


class ApplicationPreferencesFile(_StrictFrozenModel):
    """Versioned on-disk envelope for non-secret user preferences."""

    schema_version: StrictInt
    ocr: OcrPreference
    vector_embeddings: VectorEmbeddingPreference = DEFAULT_VECTOR_EMBEDDING_PREFERENCE

    @field_validator("schema_version", mode="after")
    @classmethod
    def validate_schema_version(cls, value: int) -> int:
        if value != APPLICATION_PREFERENCES_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported application preferences schema version {value}."
            )
        return value


class OcrSettingsStatus(_StrictFrozenModel):
    """Startup OCR state compared with the currently saved preference."""

    active: OcrPreference
    configured: OcrPreference


class VectorEmbeddingSettingsStatus(_StrictFrozenModel):
    """Startup embedding mode compared with the currently saved preference."""

    active: VectorEmbeddingPreference
    configured: VectorEmbeddingPreference


DEFAULT_OCR_PREFERENCE = GlmOcrPreference(provider="glmocr")
_OCR_PREFERENCE_ADAPTER = TypeAdapter(OcrPreference)


def serialize_ocr_boot_preference(preference: OcrPreference) -> str:
    """Serialize one launcher-owned preference for child process environments."""

    return preference.model_dump_json()


def serialize_vector_embedding_boot_preference(
    preference: VectorEmbeddingPreference,
) -> str:
    """Serialize one launcher-owned preference for child process environments."""

    return preference.model_dump_json()


def resolve_boot_ocr_preference(
    *,
    environ: Mapping[str, str],
) -> OcrPreference:
    """Validate the launcher-supplied preference selected for this process boot."""

    payload = environ.get(OCR_BOOT_PREFERENCE_ENV)
    if payload is None:
        raise ApplicationPreferencesError(
            f"{OCR_BOOT_PREFERENCE_ENV} is required for process startup. "
            "Start Math Reader through the supported launcher.",
            details={"environment_variable": OCR_BOOT_PREFERENCE_ENV},
        )
    if not payload.strip():
        raise ApplicationPreferencesError(
            f"{OCR_BOOT_PREFERENCE_ENV} must be nonblank when present.",
            details={"environment_variable": OCR_BOOT_PREFERENCE_ENV},
        )
    try:
        return _OCR_PREFERENCE_ADAPTER.validate_json(payload)
    except ValidationError as exc:
        raise ApplicationPreferencesError(
            f"{OCR_BOOT_PREFERENCE_ENV} contains an invalid OCR preference.",
            details={
                "environment_variable": OCR_BOOT_PREFERENCE_ENV,
                "operation": "validate_boot_preference",
                "issues": _validation_issues(exc),
            },
        ) from exc


@lru_cache(maxsize=1)
def get_process_boot_ocr_preference() -> OcrPreference:
    """Return the one OCR preference captured for this process lifetime."""

    return resolve_boot_ocr_preference(environ=dict(os.environ))


def resolve_boot_vector_embedding_preference(
    *,
    environ: Mapping[str, str],
) -> VectorEmbeddingPreference:
    """Validate the launcher-supplied embedding mode for this process boot."""

    payload = environ.get(VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV)
    if payload is None:
        raise ApplicationPreferencesError(
            f"{VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV} is required for process startup. "
            "Start Math Reader through the supported launcher.",
            details={"environment_variable": VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV},
        )
    if not payload.strip():
        raise ApplicationPreferencesError(
            f"{VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV} must be nonblank when present.",
            details={"environment_variable": VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV},
        )
    try:
        return _VECTOR_EMBEDDING_PREFERENCE_ADAPTER.validate_json(payload)
    except ValidationError as exc:
        raise ApplicationPreferencesError(
            f"{VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV} contains an invalid "
            "vector-embedding preference.",
            details={
                "environment_variable": VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
                "operation": "validate_boot_preference",
                "issues": _validation_issues(exc),
            },
        ) from exc


@lru_cache(maxsize=1)
def get_process_boot_vector_embedding_preference() -> VectorEmbeddingPreference:
    """Return the embedding preference captured for this process lifetime."""

    return resolve_boot_vector_embedding_preference(environ=dict(os.environ))


def resolve_application_preferences_path(
    *,
    platform: str,
    environ: Mapping[str, str],
    home: str | os.PathLike[str],
) -> PurePosixPath:
    """Resolve the POSIX user configuration path without consulting ``.env``."""

    if platform != "darwin" and not platform.startswith("linux"):
        raise ApplicationPreferencesError(
            f"Unsupported platform for application preferences: {platform}.",
            details={"platform": platform},
        )

    override = environ.get(APPLICATION_PREFERENCES_PATH_ENV)
    if override is not None:
        if not override.strip():
            raise ApplicationPreferencesError(
                f"{APPLICATION_PREFERENCES_PATH_ENV} must be nonblank when present.",
                details={"environment_variable": APPLICATION_PREFERENCES_PATH_ENV},
            )
        return PurePosixPath(override)

    resolved_home = PurePosixPath(home)
    if platform.startswith("linux"):
        xdg_home = environ.get("XDG_CONFIG_HOME")
        if xdg_home:
            xdg_path = PurePosixPath(xdg_home)
            if xdg_path.is_absolute():
                return xdg_path / "math_reader" / "config.json"
        return resolved_home / ".config" / "math_reader" / "config.json"

    if platform == "darwin":
        return (
            resolved_home
            / "Library"
            / "Application Support"
            / "Math Reader"
            / "config.json"
        )

    raise AssertionError("Supported application preferences platform was not resolved.")


def resolve_process_application_preferences_path() -> Path:
    """Resolve the preferences path from one process-boundary snapshot."""

    return Path(
        resolve_application_preferences_path(
            platform=sys.platform,
            environ=dict(os.environ),
            home=Path.home(),
        )
    )


class ApplicationPreferencesRepository:
    """Strict file boundary for application-wide preferences."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()

    def read_ocr(self) -> OcrPreference:
        """Load a validated preference; only absence receives the GLM default."""

        with self._lock:
            return self._read_preferences().ocr

    def read_vector_embeddings(self) -> VectorEmbeddingPreference:
        """Load the saved embedding preference, defaulting to GPU."""

        with self._lock:
            return self._read_preferences().vector_embeddings

    def _read_preferences(self) -> ApplicationPreferencesFile:
        """Load the complete versioned application preferences."""

        try:
            payload = self.path.read_bytes()
        except FileNotFoundError:
            return ApplicationPreferencesFile(
                schema_version=APPLICATION_PREFERENCES_SCHEMA_VERSION,
                ocr=DEFAULT_OCR_PREFERENCE,
                vector_embeddings=DEFAULT_VECTOR_EMBEDDING_PREFERENCE,
            )
        except OSError as exc:
            raise self._error("read", exc) from exc

        try:
            config = ApplicationPreferencesFile.model_validate_json(payload)
        except ValidationError as exc:
            raise ApplicationPreferencesError(
                f"Application preferences at {self.path} are invalid.",
                details={
                    "config_path": str(self.path),
                    "operation": "validate",
                    "issues": _validation_issues(exc),
                },
            ) from exc
        return config

    def write_ocr(self, preference: OcrPreference) -> None:
        """Persist one canonical preference through an atomic same-directory write."""

        with self._lock:
            config = self._read_preferences().model_copy(
                update={"ocr": preference},
            )
            self._write_preferences(config)

    def write_vector_embeddings(
        self,
        preference: VectorEmbeddingPreference,
    ) -> None:
        """Persist the embedding preference without changing the OCR preference."""

        with self._lock:
            config = self._read_preferences().model_copy(
                update={"vector_embeddings": preference},
            )
            self._write_preferences(config)

    def _write_preferences(self, config: ApplicationPreferencesFile) -> None:
        payload = (config.model_dump_json(indent=2) + "\n").encode("utf-8")
        parent = self.path.parent
        parent_existed = parent.exists()
        temporary_path: Path | None = None
        try:
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.name == "posix" and not parent_existed:
                parent.chmod(0o700)
            with NamedTemporaryFile(
                mode="wb",
                dir=parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(payload)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            if os.name == "posix":
                temporary_path.chmod(0o600)
            os.replace(temporary_path, self.path)
            temporary_path = None
        except OSError as exc:
            raise self._error("write", exc) from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except OSError:
                    # Preserve the original write failure if cleanup also fails.
                    pass

    def _error(self, operation: str, exc: OSError) -> ApplicationPreferencesError:
        return ApplicationPreferencesError(
            f"Could not {operation} application preferences at {self.path}: {exc}.",
            details={
                "config_path": str(self.path),
                "operation": operation,
                "error_type": type(exc).__name__,
            },
        )


@dataclass(frozen=True, slots=True)
class OcrSettingsService:
    """Compare one immutable startup snapshot with the live configured value."""

    repository: ApplicationPreferencesRepository
    active: OcrPreference

    def status(self) -> OcrSettingsStatus:
        return self._status(self.repository.read_ocr())

    def update(self, preference: OcrPreference) -> OcrSettingsStatus:
        self.repository.write_ocr(preference)
        return self._status(preference)

    def _status(self, configured: OcrPreference) -> OcrSettingsStatus:
        return OcrSettingsStatus(
            active=self.active,
            configured=configured,
        )


@dataclass(frozen=True, slots=True)
class VectorEmbeddingSettingsService:
    """Compare the startup embedding mode with the live configured value."""

    repository: ApplicationPreferencesRepository
    active: VectorEmbeddingPreference

    def status(self) -> VectorEmbeddingSettingsStatus:
        return self._status(self.repository.read_vector_embeddings())

    def update(
        self,
        preference: VectorEmbeddingPreference,
    ) -> VectorEmbeddingSettingsStatus:
        self.repository.write_vector_embeddings(preference)
        return self._status(preference)

    def _status(
        self,
        configured: VectorEmbeddingPreference,
    ) -> VectorEmbeddingSettingsStatus:
        return VectorEmbeddingSettingsStatus(
            active=self.active,
            configured=configured,
        )


def _validation_issues(exc: ValidationError) -> list[dict[str, object]]:
    return [
        {
            "path": list(error.get("loc", ())),
            "message": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        for error in exc.errors()
    ]
