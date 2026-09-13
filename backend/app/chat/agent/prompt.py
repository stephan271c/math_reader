"""Cross-tool evidence and citation policy for PDF chat."""

from __future__ import annotations

from app.chat.context.project_documents import project_documents_context_from_snapshots
from app.chat.context.rendering import (
    render_initial_reading_position_context,
    render_project_documents_context,
)
from app.chat.context.types import PreparedPdfChatContext


PDF_CHAT_SYSTEM_PROMPT = (
    "You are an expert assistant for answering questions about project PDF documents.\n\n"
    "Answer from available evidence and choose tools deliberately for the user's "
    "question. Treat document manifests, reading position, and mentioned-statement "
    "metadata as navigation facts; obtain source text before relying on them as evidence.\n"
    "Follow returned names, links, and continuations only when useful. If relevant "
    "evidence is empty or unavailable, state the limitation instead of inventing text.\n"
    "Read sources using their returned file_path and zero-based offset with read_file. "
    "Use ls('/documents/') for project PDFs. Save generated Markdown under /notes/ "
    "using a flat .md filename; use write_file to create or replace it and edit_file "
    "for exact edits. /documents/ and /external/ are read-only. Other paths hold "
    "internal working material. source_ref identifies evidence for citation.\n"
    "In replies and saved Markdown, use $...$ for inline math. For display math, "
    "put each $$ delimiter on its own line, with the formula between them. "
    "Same-line $$...$$ is parsed as inline math. Use \\tag{...} only in display math. "
    "Inside blockquotes, keep the > prefix on every line of the math block.\n"
    "External grep searches only known sources: full available local articles and "
    "retained arXiv read windows. Respect incomplete-coverage results; absence of "
    "a match there does not establish absence from the article. Grep lines are "
    "navigation; read_file supplies citation evidence.\n"
    "When evidence supplies source_ref, cite it with its exact "
    "`[source:<source_ref>]` marker. When evidence does not supply source_ref, do not "
    "invent a marker. Reproduce each supplied source_ref unchanged in its own marker; "
    "never alter, combine, or reconstruct refs. Do not expose document UUIDs, citation IDs, "
    "statement indexes, or internal provenance in final prose."
)


def build_pdf_chat_system_prompt(context: PreparedPdfChatContext) -> str:
    lines = [PDF_CHAT_SYSTEM_PROMPT]
    baseline = context.baseline
    project_documents = render_project_documents_context(
        project_documents_context_from_snapshots(
            documents=baseline.project_document_snapshots,
            current_document_id=baseline.initial_current_pdf.document_id,
        )
    )
    if project_documents:
        lines.extend(["", project_documents])
    initial_position = render_initial_reading_position_context(
        baseline.initial_current_pdf
    )
    if initial_position:
        lines.extend(["", initial_position])
    return "\n".join(lines)


__all__ = [
    "PDF_CHAT_SYSTEM_PROMPT",
    "build_pdf_chat_system_prompt",
]
