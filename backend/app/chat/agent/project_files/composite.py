"""Preserve partial grep results across native Deep Agents collection routes."""

from deepagents.backends import CompositeBackend
from deepagents.backends.composite import _route_for_path
from deepagents.backends.protocol import GrepMatch, GrepResult


class ProjectCompositeBackend(CompositeBackend):
    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        # Deep Agents 0.7 returns a failing route immediately, losing matches
        # from earlier routes and leaving partial-match paths unprefixed.
        # Keep its routing and backend protocol, but aggregate errors as well.
        backend, backend_path, prefix = _route_for_path(
            default=self.default, sorted_routes=self.sorted_routes, path=path or "/"
        )
        targets = (
            [
                (self.default, "/", ""),
                *[(item, "/", key) for key, item in self.routes.items()],
            ]
            if path is None or path == "/"
            else [(backend, backend_path, prefix or "")]
        )
        matches: list[GrepMatch] = []
        errors: list[str] = []
        truncated = False
        for target, target_path, route in targets:
            remaining = None if max_count is None else max_count - len(matches)
            if remaining == 0:
                truncated = True
                if errors:
                    errors.append("Search also stopped at the maximum match count.")
                break
            result = await self._agrep_backend(
                target, pattern, target_path, glob, remaining
            )
            matches.extend(
                {**match, "path": f"{route.rstrip('/')}{match['path']}"}
                for match in result.matches or []
            )
            if result.error:
                errors.append(result.error)
            truncated = truncated or result.truncated
        return GrepResult(
            matches=matches, error="\n".join(errors) or None, truncated=truncated
        )
