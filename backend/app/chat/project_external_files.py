"""Invocation-scoped known external files; listing and grep never crawl a corpus."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.virtual_paths import external_virtual_path

if TYPE_CHECKING:
    from app.chat.context.types import PdfChatModelCallContext


@dataclass(slots=True)
class KnownExternalFile:
    source: str
    reference: str
    title: str
    # Only arXiv needs retained windows; local articles are read from storage.
    # These exact bounded windows never imply complete article coverage.
    windows: dict[int, str] = field(default_factory=dict)


@dataclass(slots=True)
class ProjectExternalFiles:
    project_id: UUID
    files: dict[str, KnownExternalFile] = field(default_factory=dict)

    def remember(
        self,
        source: str,
        reference: str,
        title: str,
        *,
        start_line: int | None = None,
        text: str | None = None,
    ) -> None:
        path = external_virtual_path(source, reference)
        known = self.files.setdefault(path, KnownExternalFile(source, reference, title))
        if source == "arxiv" and start_line is not None and text is not None:
            known.windows[start_line] = text
            while len(known.windows) > 8:
                del known.windows[next(iter(known.windows))]
        while len(self.files) > 256:
            del self.files[next(iter(self.files))]


def known_external_files(context: "PdfChatModelCallContext") -> ProjectExternalFiles:
    project_id = UUID(context["project_id"])
    registry = context.setdefault(
        "projectExternalFiles", ProjectExternalFiles(project_id)
    )
    if registry.project_id != project_id:
        raise RuntimeError("External file registry belongs to another project.")
    return registry
