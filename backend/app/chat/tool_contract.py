"""The application-owned instructions for Math Reader's eight chat tools."""

TOOL_DESCRIPTIONS = {
    "ls": (
        "List Math Reader documents under /documents/ or saved Markdown artifacts "
        "under /notes/ when an inventory is needed. Discover external references "
        "with search_external_sources or search_arxiv. "
        "Skip listing when context already supplies an exact path. "
        "Pass a returned path to read_file, or use the UUID in a "
        "/documents/<uuid>.md path as document_id for search_project."
    ),
    "read_file": (
        "Read contiguous text from a known Math Reader source or saved note. Use "
        "a returned file_path and start_line, or a typed PDF location for "
        "the current reading position, a PDF page, or a chapter/section "
        "heading. Never guess a source line from a page or chapter. For PDF "
        "questions or topic locations, start with search_project; read only if "
        "more surrounding text is useful. Returns source text with its path, "
        "start_line, end_line, and next_line. "
        "Continue by passing next_line as start_line and "
        "cite supplied source_ref values. Unavailable locations return an error."
    ),
    "write_file": (
        "Create or replace a user-facing Markdown artifact under /notes/ only "
        "when the user explicitly asks to create, save, or update it. Normal "
        "answers stay in chat. Use a flat .md filename and preserve citation "
        "markers. Read the saved path with read_file or revise it with edit_file."
    ),
    "edit_file": (
        "Replace exact text in a saved /notes/ Markdown artifact only when the "
        "user explicitly asks to edit or update it. Read its current text first "
        "if needed; normal answers stay in chat. Sources are read-only. The "
        "result identifies the saved artifact; read_file can verify its text."
    ),
    "search_project": (
        "Use Math Reader's semantic RAG search first for questions, topics, "
        "concepts, or where something is discussed in project PDFs. Returned "
        "chunks may fully answer the question; pass file_path and start_line "
        "to read_file only for more contiguous context. Use "
        "search_statements for named theorems or lemmas, and read_file directly "
        "for a known position or explicit page/chapter. Empty means no matches; "
        "unavailable means the selected scope has no searchable PDF."
    ),
    "search_statements": (
        "Look up a named theorem, lemma, corollary, or mathematical statement "
        "in an explicit project document, such as Theorem 4.5. Use search_project "
        "for conceptual questions. Returns up to five separately citeable "
        "matches; pass a match's file_path and start_line to read_file for context. "
        "An empty list means no indexed name matched."
    ),
    "search_external_sources": (
        "Discover references in Math Reader's locally available external sources: "
        "{sources}. Use search_project for project PDFs and search_arxiv for "
        "paper discovery. Omit sources to search all enabled sources or select "
        "an enabled subset. Each source reports success, no_results, or error "
        "with up to five results. Pass a returned article or linked article's "
        "file_path and start_line to read_file."
    ),
    "search_arxiv": (
        "Discover arXiv papers and bibliographic metadata using a query and "
        "optional author, category, or submission-date filters. Use "
        "search_project for PDFs already in the project. Returns up to five "
        "papers; pass a returned file_path to read_file. Its source/reference "
        "identity resolves the latest available version, even with a version "
        "suffix. Unavailable search or invalid filters return a corrective error."
    ),
}

TOOL_ARGUMENT_DESCRIPTIONS = {
    "search_project": {
        "query": "Preserve the user's intent and concrete entities in a concise retrieval-focused question or topic; no Markdown, prose, or explanations.",
        "scope": "Search all searchable project PDFs, or one explicit document.",
        "document_id": "Project PDF UUID from context, ls, or a search result; required for document scope and ignored for project scope.",
    },
    "search_statements": {
        "query": "Statement display name, such as Theorem 4.5 or Yoneda lemma.",
        "document_id": "Project PDF UUID supplied by context, ls, or a search result.",
    },
    "search_external_sources": {
        "query": "Mathematical concept or reference to find in locally available external sources.",
        "sources": "Enabled local sources to search; omit to search all enabled sources.",
    },
    "search_arxiv": {
        "query": "Paper title, topic, or bibliographic search terms.",
        "authors": "Optional author names, at most eight.",
        "categories": "Optional arXiv category codes, at most eight.",
        "submitted_from": "Inclusive earliest submission date (YYYY-MM-DD).",
        "submitted_until": "Inclusive latest submission date (YYYY-MM-DD).",
    },
    "ls": {"path": "Virtual collection to list: /documents/ or /notes/."},
    "read_file": {
        "file_path": "Exact Math Reader virtual path from context or tool output; may be omitted only for the current reading position.",
        "start_line": "First source line to read, starting at 1. Use a returned start_line or next_line; omit when using location.",
        "limit": "Maximum source lines to read, capped at 2,000 and the source character budget.",
        "location": "Typed PDF position: current reading position, PDF page, or chapter/section number or exact heading. Omit when reading by start_line.",
    },
    "write_file": {
        "file_path": "User-requested artifact path /notes/<flat-filename>.md.",
        "content": "Complete Markdown to save, preserving supplied citation markers.",
    },
    "edit_file": {
        "file_path": "Existing user-requested artifact path /notes/<flat-filename>.md.",
        "old_string": "Exact current text to replace in the saved artifact.",
        "new_string": "Replacement Markdown, preserving relevant citation markers.",
        "replace_all": "Replace every exact match; otherwise the match must be unique.",
    },
}

READ_FILE_LOCATION_DESCRIPTIONS = {
    "page_kind": "Resolve the named PDF page using the document's available page mapping.",
    "page": "PDF page number, starting at 1; use the PDF position rather than a printed page label.",
    "heading_kind": "Resolve an explicitly named chapter or section from document headings.",
    "heading": "Exact chapter or section heading, or its explicit number such as 3 or 3.2; must match available document headings.",
    "current_kind": "Read from the user's current document and visible PDF page.",
}


def external_search_description(sources: tuple[str, ...]) -> str:
    labels = {"nlab": "nLab", "stacks": "Stacks Project", "wikipedia": "Wikipedia"}
    return TOOL_DESCRIPTIONS["search_external_sources"].format(
        sources=", ".join(labels[source] for source in sources)
    )
