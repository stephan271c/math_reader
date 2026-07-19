"""Cross-platform user configuration for the application-wide OCR provider."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
import sys
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    TypeAdapter,
    field_validator,
    model_validator,
)

from app.core.exceptions import AppError


OCR_CONFIG_SCHEMA_VERSION = 1
OCR_CONFIG_PATH_ENV = "MATH_READER_CONFIG_PATH"
OCR_BOOT_PREFERENCE_ENV = "MATH_READER_OCR_BOOT_PREFERENCE"
_VALIDATION_PLATFORM_CONTEXT_KEY = "platform"


class OcrConfigurationError(AppError):
    """A present OCR configuration could not be read, validated, or written."""

    code = "ocr_configuration_error"
    message = "OCR configuration could not be loaded."


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class GlmOcrPreference(_StrictFrozenModel):
    """Select the application-owned GLM-OCR runtime."""

    provider: Literal["glmocr"]


class MineruOcrPreference(_StrictFrozenModel):
    """Select MinerU, optionally through one explicit native executable path."""

    provider: Literal["mineru"]
    mineru_executable: str | None

    @field_validator("mineru_executable")
    @classmethod
    def validate_mineru_executable(
        cls,
        value: str | None,
        info: ValidationInfo,
    ) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("MinerU executable must be nonblank when present.")
        if "\x00" in value:
            raise ValueError("MinerU executable must not contain NUL characters.")
        platform = _validation_platform(info)
        if not _pure_path(value, platform=platform).is_absolute():
            raise ValueError(
                "MinerU executable must be an absolute native path when present."
            )
        return value


OcrPreference = Annotated[
    GlmOcrPreference | MineruOcrPreference,
    Field(discriminator="provider"),
]


class OcrConfigFile(_StrictFrozenModel):
    """Versioned on-disk envelope for non-secret user preferences."""

    schema_version: Literal[1]
    ocr: OcrPreference


class MineruRuntimeStatus(_StrictFrozenModel):
    """Safe readiness details for the MinerU selected at process boot."""

    available: bool
    executable: str | None
    version: str | None
    discovery_source: Literal["configured", "path"]
    reason: str | None

    @model_validator(mode="after")
    def validate_availability_details(self) -> MineruRuntimeStatus:
        if self.available:
            if self.executable is None or not self.executable.strip():
                raise ValueError("Available MinerU runtime requires an executable.")
            if self.version is None or not self.version.strip():
                raise ValueError("Available MinerU runtime requires a version.")
            if self.reason is not None:
                raise ValueError(
                    "Available MinerU runtime cannot have an error reason."
                )
        else:
            if self.version is not None:
                raise ValueError("Unavailable MinerU runtime cannot have a version.")
            if self.reason is None or not self.reason.strip():
                raise ValueError("Unavailable MinerU runtime requires an error reason.")
        return self


class OcrSettingsStatus(_StrictFrozenModel):
    """Startup OCR state compared with the currently saved preference."""

    active: OcrPreference
    configured: OcrPreference
    restart_required: bool
    active_mineru_runtime: MineruRuntimeStatus | None


DEFAULT_OCR_PREFERENCE = GlmOcrPreference(provider="glmocr")
_OCR_PREFERENCE_ADAPTER = TypeAdapter(OcrPreference)


def serialize_ocr_boot_preference(preference: OcrPreference) -> str:
    """Serialize one launcher-owned preference for child process environments."""

    return preference.model_dump_json()


def resolve_boot_ocr_preference(
    *,
    repository: OcrConfigRepository | None = None,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> OcrPreference:
    """Resolve the immutable preference selected for this process boot.

    The canonical launcher supplies a serialized snapshot so the API and worker
    cannot disagree if the user preference file changes during startup. Direct
    process invocations retain the repository fallback used before the shared
    launcher existed.
    """

    resolved_platform = platform or sys.platform
    environment = os.environ if environ is None else environ
    payload = environment.get(OCR_BOOT_PREFERENCE_ENV)
    if payload is None:
        resolved_repository = repository or OcrConfigRepository(
            platform=resolved_platform,
            environ=environment,
        )
        return resolved_repository.read()
    if not payload.strip():
        raise OcrConfigurationError(
            f"{OCR_BOOT_PREFERENCE_ENV} must be nonblank when present.",
            details={"environment_variable": OCR_BOOT_PREFERENCE_ENV},
        )
    try:
        return _OCR_PREFERENCE_ADAPTER.validate_json(
            payload,
            context={_VALIDATION_PLATFORM_CONTEXT_KEY: resolved_platform},
        )
    except ValidationError as exc:
        raise OcrConfigurationError(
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

    return resolve_boot_ocr_preference()


def _validation_platform(info: ValidationInfo) -> str:
    context = info.context
    if isinstance(context, Mapping):
        platform = context.get(_VALIDATION_PLATFORM_CONTEXT_KEY)
        if isinstance(platform, str):
            return platform
    return sys.platform


def _path_flavor(platform: str) -> type[PurePath]:
    if platform == "win32" or platform.startswith("cygwin"):
        return PureWindowsPath
    if platform == "darwin" or platform.startswith("linux"):
        return PurePosixPath
    raise OcrConfigurationError(
        f"Unsupported platform for OCR configuration: {platform}.",
        details={"platform": platform},
    )


def _pure_path(value: str | os.PathLike[str], *, platform: str) -> PurePath:
    return _path_flavor(platform)(value)


def resolve_ocr_config_path(
    *,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: str | os.PathLike[str] | None = None,
) -> PurePath:
    """Resolve the native user configuration path without consulting ``.env``."""

    resolved_platform = platform or sys.platform
    environment = os.environ if environ is None else environ

    override = environment.get(OCR_CONFIG_PATH_ENV)
    if override is not None:
        if not override.strip():
            raise OcrConfigurationError(
                f"{OCR_CONFIG_PATH_ENV} must be nonblank when present.",
                details={"environment_variable": OCR_CONFIG_PATH_ENV},
            )
        override_path_type = (
            PureWindowsPath
            if resolved_platform == "win32" or resolved_platform.startswith("cygwin")
            else PurePosixPath
        )
        return override_path_type(override)

    path_type = _path_flavor(resolved_platform)
    resolved_home = path_type(Path.home() if home is None else home)
    if resolved_platform.startswith("linux"):
        xdg_home = environment.get("XDG_CONFIG_HOME")
        if xdg_home:
            xdg_path = PurePosixPath(xdg_home)
            if xdg_path.is_absolute():
                return xdg_path / "math_reader" / "config.json"
        return resolved_home / ".config" / "math_reader" / "config.json"

    if resolved_platform == "darwin":
        return (
            resolved_home
            / "Library"
            / "Application Support"
            / "Math Reader"
            / "config.json"
        )

    appdata = environment.get("APPDATA")
    if not appdata:
        raise OcrConfigurationError(
            "APPDATA is required to resolve the OCR configuration path on Windows.",
            details={"platform": resolved_platform},
        )
    return PureWindowsPath(appdata) / "Math Reader" / "config.json"


class OcrConfigRepository:
    """Strict file boundary for the configured OCR preference."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        platform: str | None = None,
        environ: Mapping[str, str] | None = None,
        home: str | os.PathLike[str] | None = None,
    ) -> None:
        self.platform = platform or sys.platform
        resolved_path = (
            resolve_ocr_config_path(
                platform=self.platform,
                environ=environ,
                home=home,
            )
            if path is None
            else path
        )
        self.path = Path(resolved_path)

    def read(self) -> OcrPreference:
        """Load a validated preference; only absence receives the GLM default."""

        try:
            payload = self.path.read_bytes()
        except FileNotFoundError:
            return DEFAULT_OCR_PREFERENCE
        except OSError as exc:
            raise self._error("read", exc) from exc

        try:
            config = OcrConfigFile.model_validate_json(
                payload,
                context={_VALIDATION_PLATFORM_CONTEXT_KEY: self.platform},
            )
        except ValidationError as exc:
            raise OcrConfigurationError(
                f"OCR configuration at {self.path} is invalid.",
                details={
                    "config_path": str(self.path),
                    "operation": "validate",
                    "issues": _validation_issues(exc),
                },
            ) from exc
        return config.ocr

    def write(self, preference: OcrPreference) -> None:
        """Persist one canonical preference through an atomic same-directory write."""

        config = OcrConfigFile(
            schema_version=OCR_CONFIG_SCHEMA_VERSION,
            ocr=preference,
        )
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

    def _error(self, operation: str, exc: OSError) -> OcrConfigurationError:
        return OcrConfigurationError(
            f"Could not {operation} OCR configuration at {self.path}: {exc}.",
            details={
                "config_path": str(self.path),
                "operation": operation,
                "error_type": type(exc).__name__,
            },
        )


@dataclass(frozen=True, slots=True)
class OcrSettingsService:
    """Compare one immutable startup snapshot with the live configured value."""

    repository: OcrConfigRepository
    active: OcrPreference
    active_mineru_runtime: MineruRuntimeStatus | None

    def __post_init__(self) -> None:
        if self.active.provider == "mineru" and self.active_mineru_runtime is None:
            raise ValueError("Active MinerU preference requires captured readiness.")
        if self.active.provider != "mineru" and self.active_mineru_runtime is not None:
            raise ValueError("Active GLM-OCR preference cannot have MinerU readiness.")

    def status(self) -> OcrSettingsStatus:
        return self._status(self.repository.read())

    def update(self, preference: OcrPreference) -> OcrSettingsStatus:
        self.repository.write(preference)
        return self._status(self.repository.read())

    def _status(self, configured: OcrPreference) -> OcrSettingsStatus:
        return OcrSettingsStatus(
            active=self.active,
            configured=configured,
            restart_required=configured != self.active,
            active_mineru_runtime=self.active_mineru_runtime,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read the backend-owned Math Reader OCR preference."
    )
    parser.add_argument(
        "command",
        choices=("provider", "status"),
        help="Print only the provider or a diagnostic JSON status payload.",
    )
    return parser


def run_cli(
    args: argparse.Namespace,
    *,
    repository: OcrConfigRepository | None = None,
) -> int:
    resolved_repository = repository or OcrConfigRepository()
    preference = resolved_repository.read()
    if args.command == "provider":
        print(preference.provider)
        return 0
    print(
        json.dumps(
            {
                "config_path": str(resolved_repository.path),
                "configured": preference.model_dump(mode="json"),
            },
            sort_keys=True,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_cli(args)
    except OcrConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
