"""Process-local authority for project chat-thread membership changes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID


@dataclass(slots=True, eq=False)
class ProjectThreadMembershipLease:
    authority: ProjectThreadMembershipAuthority
    project_id: UUID
    released: bool = False

    async def release(self) -> None:
        if self.released:
            return
        await self.authority._release(self)


class ProjectThreadMembershipAuthority:
    """Process-locally fence project membership before any thread lease.

    A membership-changing caller must acquire this lease first, acquire thread
    mutation leases in stable UUID order, commit and evict, then release thread
    leases in reverse order before releasing membership.
    """

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._owners: dict[UUID, ProjectThreadMembershipLease] = {}
        self._accepting = True

    async def acquire(self, project_id: UUID) -> ProjectThreadMembershipLease:
        async with self._condition:
            await self._condition.wait_for(
                lambda: project_id not in self._owners or not self._accepting
            )
            if not self._accepting:
                raise RuntimeError("Project thread membership coordination is closed.")
            lease = ProjectThreadMembershipLease(
                authority=self,
                project_id=project_id,
            )
            self._owners[project_id] = lease
            return lease

    async def _release(self, lease: ProjectThreadMembershipLease) -> None:
        async with self._condition:
            if lease.released:
                return
            if self._owners.get(lease.project_id) is lease:
                del self._owners[lease.project_id]
                self._condition.notify_all()
            lease.released = True

    async def shutdown(self) -> None:
        async with self._condition:
            self._accepting = False
            self._condition.notify_all()


__all__ = [
    "ProjectThreadMembershipAuthority",
    "ProjectThreadMembershipLease",
]
