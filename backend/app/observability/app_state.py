from __future__ import annotations

from fastapi import Request

from app.observability.service import ObservabilityService


def require_observability_service(request: Request) -> ObservabilityService:
    service = getattr(request.app.state, "observability_service", None)
    if not isinstance(service, ObservabilityService):
        raise RuntimeError("FastAPI app state is missing observability_service.")
    return service
