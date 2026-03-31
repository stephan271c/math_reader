from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .paths import DocumentWorkspace


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_manifest(workspace: DocumentWorkspace) -> dict[str, Any]:
    workspace.ensure_dirs()
    if workspace.manifest_path.exists():
        return load_manifest(workspace)

    manifest = {
        "document_id": workspace.document_id,
        "workspace": str(workspace.root),
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "stages": {},
    }
    workspace.manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def load_manifest(workspace: DocumentWorkspace) -> dict[str, Any]:
    return json.loads(workspace.manifest_path.read_text(encoding="utf-8"))


def record_stage(
    workspace: DocumentWorkspace,
    stage: str,
    *,
    status: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = ensure_manifest(workspace)
    manifest["updated_at"] = _now_iso()
    stages = manifest.setdefault("stages", {})
    stages[stage] = {
        "status": status,
        "updated_at": manifest["updated_at"],
        "details": details or {},
    }
    workspace.manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest
