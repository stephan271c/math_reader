# Production schema

This report is generated from the exact PostgreSQL catalog manifest and its exact-cover ownership annotations. Edit the manifest/annotations, then regenerate; do not hand-edit this file.

`0001_current_schema` is the sole clean-install baseline and includes the current scheduling and ownership fields. The revision remains unchanged. The running development database was updated directly in place while retaining existing corpus data, due dates, and leases; already stamped databases do not replay changes to the baseline during an Alembic upgrade. Historical successful-check and attempt times remain unknown, and legacy leases retain their expiry.

Shared ownership is limited to the Alembic table (`alembic_version`) and LangGraph checkpoint tables (`checkpoint_migrations`, `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`). PostgreSQL extension-owned objects are compared through their installed extension boundary, not claimed by the application.

Installed extensions: `pg_textsearch`, `plpgsql`, `vector`.

Application-owned non-table relations: sequence `external_source_projection_generations_id_seq` (persistence `p`).

## `arxiv_document_sources`

Exact imported arXiv identity.

- Reader: arXiv repository.
- Maintenance: replace with document import identity.
- Retention: document lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `arxiv_id` character varying(72) not null collate `pg_catalog.default`.
- Indexes: `arxiv_document_sources_pkey` unique NULLS DISTINCT.

## `arxiv_read_snapshot_chat_references`

Retention pins from durable assistant artifacts to exact arXiv snapshots.

- Reader: arXiv snapshot cleanup.
- Maintenance: chat repository on assistant persistence and fork.
- Retention: chat-message lifetime.
- Persistence: `p`.
- Columns: `message_id` uuid not null, `versioned_arxiv_id` character varying(72) not null collate `pg_catalog.default`.
- Indexes: `arxiv_read_snapshot_chat_references_pkey` unique NULLS DISTINCT, `ix_arxiv_read_snapshot_chat_references_snapshot` non-unique.

## `arxiv_read_snapshots`

Immutable normalized Markdown for exact-version arXiv line reads.

- Reader: arXiv research service.
- Maintenance: first successful read and bounded daily cleanup.
- Retention: configured inactivity retention unless pinned by a retained chat artifact.
- Persistence: `p`.
- Columns: `versioned_arxiv_id` character varying(72) not null collate `pg_catalog.default`, `title` text not null collate `pg_catalog.default`, `markdown` text not null collate `pg_catalog.default`, `renderer` character varying(16) not null collate `pg_catalog.default`, `converter_fingerprint` character varying(128) not null collate `pg_catalog.default`, `fetched_at` timestamp with time zone not null, `last_read_at` timestamp with time zone not null.
- Indexes: `arxiv_read_snapshots_pkey` unique NULLS DISTINCT, `ix_arxiv_read_snapshots_last_read_at` non-unique.

## `chat_messages`

Visible canonical conversation messages, human-owned LangGraph input-checkpoint references, plus rebuildable normalized search text.

- Reader: chat history, replay, and per-message built-in PostgreSQL FTS.
- Maintenance: chat repository on create, checkpoint admission, completion, edit, replacement, and fork via app.chat.search_projection.
- Retention: thread lifetime; the projection deletes with its message row.
- Persistence: `p`.
- Columns: `thread_id` uuid not null, `role` character varying(16) not null collate `pg_catalog.default`, `canonical_index` integer not null, `metadata_json` jsonb nullable, `input_checkpoint_id` character varying(128) nullable collate `pg_catalog.default`, `turn_id` uuid nullable, `id` uuid not null, `parts_json` jsonb not null, `search_text` text not null collate `pg_catalog.default`.
- Indexes: `chat_messages_pkey` unique NULLS DISTINCT, `ix_chat_messages_search_text_simple_fts_gin` non-unique, `ix_chat_messages_thread_id` non-unique, `ix_chat_messages_turn_id` non-unique.
- JSON `metadata_json`: role-discriminated human/assistant metadata; owner `app.chat.context.message_metadata_types and app.chat.context.assistant_metadata`; strict current codecs; migrated before steady reads.
- JSON `parts_json`: ordered original Markdown/LaTeX product transcript; owner `app.chat.message_parts`; strict schema_version 1 codec; search_text is its derived math_english_v1 projection.

## `chat_thread_creation_requests`

Consumed idempotency receipts.

- Reader: thread-create admission.
- Maintenance: chat repository.
- Retention: project lifetime.
- Persistence: `p`.
- Columns: `project_id` uuid not null, `idempotency_key_digest` character varying(64) not null collate `pg_catalog.default`, `payload_fingerprint` character varying(64) not null collate `pg_catalog.default`, `thread_id` uuid nullable, `id` uuid not null.
- Indexes: `chat_thread_creation_requests_pkey` unique NULLS DISTINCT, `ix_chat_thread_creation_requests_thread_id` non-unique, `uq_chat_thread_creation_requests_project_key` unique NULLS DISTINCT.

## `chat_threads`

Conversation identity and mutable title/head state.

- Reader: chat routes and repository.
- Maintenance: chat repository.
- Retention: project lifetime.
- Persistence: `p`.
- Columns: `project_id` uuid not null, `title` character varying(255) not null collate `pg_catalog.default`, `canonical_revision` integer not null, `stable_anchor_initialized` boolean not null, `metadata_json` jsonb nullable, `updated_at` timestamp with time zone not null, `id` uuid not null.
- Indexes: `chat_threads_pkey` unique NULLS DISTINCT, `ix_chat_threads_project_id` non-unique.
- JSON `metadata_json`: thread workspace state plus fork-naming scalars; owner `app.chat.thread_workspace_state and app.chat.repository`; workspace schema_version is strict; repository owns the closed fork metadata keys.

## `document_alignment_pages`

Current generation-owned alignment cache.

- Reader: selection/alignment reader.
- Maintenance: alignment publisher.
- Retention: replaced by generation; document lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `page_index` integer not null, `alignment_version` integer not null, `pipeline_generation_id` uuid not null, `ocr_revision` integer not null, `alignment_build_id` uuid not null, `alignment_json` jsonb not null.
- Indexes: `document_alignment_pages_pkey` unique NULLS DISTINCT.
- JSON `alignment_json`: one page alignment shard; owner `doc_processing.layout.alignment`; alignment_version column plus strict field hydration.

## `document_artifacts`

One current PDF/OCR/annotation artifact projection.

- Reader: document, alignment, and RAG repositories.
- Maintenance: document pipeline and annotation service.
- Retention: document lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `source_pdf` bytea nullable, `annotations_json` jsonb not null, `ocr_markdown` text nullable collate `pg_catalog.default`, `ocr_raw_result` text nullable collate `pg_catalog.default`, `ocr_blocks_json` jsonb nullable, `pdf_line_index_json` jsonb nullable, `pdf_line_index_version` integer nullable, `ocr_revision` integer not null, `annotation_revision` integer not null.
- Indexes: `document_artifacts_pkey` unique NULLS DISTINCT.
- JSON `annotations_json`: annotation snapshot; owner `app.documents.schemas`; version field and strict request/response schema.
- JSON `ocr_blocks_json`: OCR block payload; owner `doc_processing.layout.artifacts.ocr_blocks`; typed payload version.
- JSON `pdf_line_index_json`: PDF line index payload; owner `doc_processing.layout.artifacts.pdf_line_index`; pdf_line_index_version column.

## `document_chat_anchors`

Stable and submitted chat selection provenance.

- Reader: chat/selection repositories.
- Maintenance: chat anchor service.
- Retention: thread/document lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `thread_id` uuid not null, `message_id` uuid nullable, `selection_index` integer nullable, `source` character varying(32) not null collate `pg_catalog.default`, `selected_text` text nullable collate `pg_catalog.default`, `pages_json` jsonb not null, `id` uuid not null.
- Indexes: `document_chat_anchors_pkey` unique NULLS DISTINCT, `ix_document_chat_anchors_document_id` non-unique, `ix_document_chat_anchors_document_thread_anchor` non-unique, `ix_document_chat_anchors_thread_document_submitted` non-unique, `ix_document_chat_anchors_thread_id` non-unique, `uq_document_chat_anchors_submitted_selection_message_index` unique NULLS DISTINCT, `uq_document_chat_anchors_thread_anchor` unique NULLS DISTINCT.
- JSON `pages_json`: compact selection pages/rectangles; owner `app.chat.context.selection_types`; strict canonical selection codec.

## `document_chunks`

Final RAG text plus derived search vectors.

- Reader: RAG retrieval.
- Maintenance: generation-fenced RAG publisher.
- Retention: replaced by document generation.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `chunk_id` character varying(255) not null collate `pg_catalog.default`, `text` text not null collate `pg_catalog.default`, `search_text` text not null collate `pg_catalog.default`, `markdown_start_offset` integer not null, `markdown_end_offset` integer not null, `statement_part_memberships_json` jsonb not null, `embedding` vector(1024) nullable, `id` uuid not null.
- Indexes: `document_chunks_pkey` unique NULLS DISTINCT, `ix_document_chunks_embedding_hnsw_ip` non-unique, `ix_document_chunks_search_text_english_bm25` non-unique, `uq_document_chunk_id` unique NULLS DISTINCT.
- JSON `statement_part_memberships_json`: statement-part membership projection; owner `app.rag.chunk_contracts`; strict current payload.

## `document_search_metadata`

First coarse OCR chunk title, terms, concepts, and independent extraction state.

- Reader: project document search and metadata worker.
- Maintenance: generation-fenced metadata extraction admission and completion.
- Retention: document lifetime; replaced with current OCR generation.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `status` character varying(16) not null collate `pg_catalog.default`, `source_revision` integer not null, `source_generation_id` uuid not null, `attempt_id` uuid nullable, `lease_expires_at` timestamp with time zone nullable, `extracted_title` character varying(255) nullable collate `pg_catalog.default`, `key_terms` jsonb not null, `concepts` jsonb not null, `provenance` jsonb not null, `error` text nullable collate `pg_catalog.default`, `updated_at` timestamp with time zone not null.
- Indexes: `document_search_metadata_pkey` unique NULLS DISTINCT, `ix_document_search_metadata_simple_fts_gin` non-unique.
- JSON `concepts`: bounded source-supported concept phrases; owner `document metadata extraction`; current structured extraction contract.
- JSON `key_terms`: bounded source-supported term strings; owner `document metadata extraction`; current structured extraction contract.
- JSON `provenance`: captured extraction reference, first-chunk offsets, and prompt version; owner `document metadata extraction`; prompt version; source ownership uses the document generation and OCR revision.

## `document_statement_edges`

Normalized statement reference graph.

- Reader: statement index.
- Maintenance: all-or-nothing statement publisher.
- Retention: replaced by document generation.
- Persistence: `p`.
- Columns: `source_statement_id` uuid not null, `target_statement_id` uuid not null, `ordinal` integer not null.
- Indexes: `document_statement_edges_pkey` unique NULLS DISTINCT, `ix_document_statement_edges_target` non-unique, `uq_document_statement_edges_source_ordinal` unique NULLS DISTINCT.

## `document_statement_extraction_parts`

Paid extraction chunk checkpoint.

- Reader: statement extraction resume.
- Maintenance: checkpoint cache.
- Retention: temporary; expires_at and publication cleanup.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `pipeline_generation_id` uuid not null, `chunk_id` character varying(64) not null collate `pg_catalog.default`, `input_fingerprint` character varying(64) not null collate `pg_catalog.default`, `normalized_result_json` jsonb nullable, `raw_responses` text nullable collate `pg_catalog.default`, `expires_at` timestamp with time zone not null.
- Indexes: `document_statement_extraction_parts_pkey` unique NULLS DISTINCT, `ix_document_statement_extraction_parts_expiry` non-unique.
- JSON `normalized_result_json`: normalized paid chunk result; owner `doc_processing statement extraction`; temporary checkpoint contract; discarded after publish.

## `document_statement_labels`

Normalized statement lookup aliases.

- Reader: statement search/resolution.
- Maintenance: all-or-nothing statement publisher.
- Retention: replaced by document generation.
- Persistence: `p`.
- Columns: `document_statement_id` uuid not null, `label_kind` character varying(32) not null collate `pg_catalog.default`, `normalized_type` character varying(64) not null collate `pg_catalog.default`, `normalized_label` character varying(255) not null collate `pg_catalog.default`.
- Indexes: `document_statement_labels_pkey` unique NULLS DISTINCT, `ix_document_statement_labels_lookup` non-unique.

## `document_statements`

Published statement text and Markdown ranges.

- Reader: statement search/context and RAG.
- Maintenance: all-or-nothing statement publisher.
- Retention: replaced by document generation.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `statement_index` integer not null, `statement_type` character varying(64) not null collate `pg_catalog.default`, `author_label` character varying(255) nullable collate `pg_catalog.default`, `system_number` character varying(255) not null collate `pg_catalog.default`, `statement_text` text not null collate `pg_catalog.default`, `proof_text` text nullable collate `pg_catalog.default`, `markdown_start_offset` integer not null, `markdown_end_offset` integer not null, `proof_markdown_start_offset` integer nullable, `proof_markdown_end_offset` integer nullable, `id` uuid not null.
- Indexes: `document_statements_pkey` unique NULLS DISTINCT, `ix_document_statements_markdown_offsets` non-unique, `uq_document_statements_document_statement_index` unique NULLS DISTINCT.

## `document_tex_source_checkpoints`

Generation-fenced TeX input checkpoint.

- Reader: statement extraction.
- Maintenance: checkpoint cache.
- Retention: temporary; expires_at and publication cleanup.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `pipeline_generation_id` uuid not null, `source_archive` bytea not null, `source_magic_type` character varying(32) not null collate `pg_catalog.default`, `expires_at` timestamp with time zone not null.
- Indexes: `document_tex_source_checkpoints_pkey` unique NULLS DISTINCT, `ix_document_tex_source_checkpoints_expiry` non-unique.

## `documents`

Document identity and processing state machine.

- Reader: project/document/pipeline services.
- Maintenance: document pipeline.
- Retention: until last project membership is removed.
- Persistence: `p`.
- Columns: `title` character varying(255) not null collate `pg_catalog.default`, `title_origin` character varying(16) not null collate `pg_catalog.default`, `original_filename` character varying(255) not null collate `pg_catalog.C`, `media_type` character varying(255) not null collate `pg_catalog.default`, `pipeline_generation_id` uuid not null, `status` character varying(32) not null collate `pg_catalog.default`, `processing_progress_json` jsonb nullable, `statement_extraction_task_id` character varying(255) nullable collate `pg_catalog.default`, `statement_extraction_lease_expires_at` timestamp with time zone nullable, `statement_extraction_config_reference_json` jsonb nullable, `rag_indexing_state` character varying(11) nullable collate `pg_catalog.default`, `rag_indexing_run_token` uuid nullable, `rag_embedding_plan_key` character varying(64) nullable collate `pg_catalog.default`, `id` uuid not null, `statement_extraction_protocol` character varying(32) nullable collate `pg_catalog.default`.
- Indexes: `documents_pkey` unique NULLS DISTINCT, `ix_documents_filename_lower` non-unique, `ix_documents_identity_simple_fts_gin` non-unique, `ix_documents_status` non-unique, `uq_documents_id_filename` unique NULLS DISTINCT.
- JSON `processing_progress_json`: bounded current processing progress; owner `app.documents.progress`; strict Pydantic contract; nullable state projection.
- JSON `statement_extraction_config_reference_json`: secret-free symbolic provider/model, normalized reasoning effort, and chunk limit retained only for pending statement publication/repair; owner `app.ingestion.extraction_config_handoff`; closed queue payload; cleared when pending statement work settles.

## `external_source_catalog_identities`

Compact resolver candidate projection.

- Reader: external-source catalog and invalidation.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `target_source` character varying(32) not null collate `pg_catalog.default`, `lookup_kind` character varying(16) not null collate `pg_catalog.default`, `lookup_identity` text not null collate `pg_catalog.default`, `lookup_hash` character varying(64) not null collate `pg_catalog.default`, `scope_source_key` character varying(1024) not null collate `pg_catalog.default`, `target_source_key` character varying(1024) not null collate `pg_catalog.default`, `target_title` text not null collate `pg_catalog.default`, `target_section_key` character varying(1024) not null collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_catalog_identities_pkey` unique NULLS DISTINCT, `ix_external_source_catalog_identity_lookup` non-unique, `uq_external_source_catalog_identity` unique NULLS DISTINCT.

## `external_source_documents`

Canonical mutable external-source snapshot.

- Reader: external-source tools and retrieval.
- Maintenance: source synchronization replace.
- Retention: until next source snapshot.
- Persistence: `p`.
- Columns: `source` character varying(32) not null collate `pg_catalog.default`, `source_key` character varying(1024) not null collate `pg_catalog.default`, `title` text not null collate `pg_catalog.default`, `normalized_title` text not null collate `pg_catalog.default`, `canonical_url` text not null collate `pg_catalog.default`, `markdown` text not null collate `pg_catalog.default`, `content_hash` character varying(64) not null collate `pg_catalog.default`, `index_fingerprint` character varying(256) not null collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_documents_pkey` unique NULLS DISTINCT, `ix_external_source_documents_source_normalized_title` non-unique, `uq_external_source_document_key` unique NULLS DISTINCT, `uq_external_source_nlab_canonical_url` unique NULLS DISTINCT.

## `external_source_nlab_aliases`

Derived nLab alias lookup.

- Reader: external-source catalog.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `alias` text not null collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_nlab_aliases_pkey` unique NULLS DISTINCT, `ix_external_source_nlab_aliases_alias` non-unique, `uq_external_source_nlab_alias` unique NULLS DISTINCT.

## `external_source_projection_generations`

Monotonic invalidation generation allocator.

- Reader: external-source publication.
- Maintenance: external-source repository.
- Retention: durable singleton.
- Persistence: `p`.
- Columns: `id` integer not null, `generation` bigint not null.
- Indexes: `external_source_projection_generations_pkey` unique NULLS DISTINCT.

## `external_source_projection_stale`

Coalesced logical-key projection repair work.

- Reader: external-source synchronizers.
- Maintenance: identity publication and generation-fenced repair.
- Retention: until observed repair publication.
- Persistence: `p`.
- Columns: `owner_source` character varying(32) not null collate `pg_catalog.default`, `owner_source_key` character varying(1024) not null collate `pg_catalog.default`, `generation` bigint not null.
- Indexes: `external_source_projection_stale_pkey` unique NULLS DISTINCT.

## `external_source_reference_edges`

Compact cross-source reference projection.

- Reader: external-source reader.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `target_source` character varying(32) not null collate `pg_catalog.default`, `target_source_key` character varying(1024) not null collate `pg_catalog.default`, `target_section_key` character varying(1024) nullable collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_reference_edges_pkey` unique NULLS DISTINCT, `ix_external_source_reference_edges_document` non-unique, `ix_external_source_reference_edges_target` non-unique, `uq_external_source_reference_edge_page` unique NULLS DISTINCT, `uq_external_source_reference_edge_section` unique NULLS DISTINCT.

## `external_source_resolution_dependencies`

Resolver lookup dependencies for targeted invalidation.

- Reader: external-source publication.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `target_source` character varying(32) not null collate `pg_catalog.default`, `lookup_kind` character varying(16) not null collate `pg_catalog.default`, `lookup_identity` text not null collate `pg_catalog.default`, `lookup_hash` character varying(64) not null collate `pg_catalog.default`, `scope_source_key` character varying(1024) not null collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_resolution_dependencies_pkey` unique NULLS DISTINCT, `ix_external_source_resolution_dependency_lookup` non-unique, `uq_external_source_resolution_dependency` unique NULLS DISTINCT.

## `external_source_search_chunks`

Derived external-source search passages/vectors.

- Reader: external-source retrieval.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `chunk_key` character varying(1024) not null collate `pg_catalog.default`, `represented_section_keys` text[] not null collate `pg_catalog.default`, `kind` character varying(64) not null collate `pg_catalog.default`, `heading_path` text[] not null collate `pg_catalog.default`, `model_text` text not null collate `pg_catalog.default`, `display_markdown` text not null collate `pg_catalog.default`, `search_text` text not null collate `pg_catalog.default`, `start_offset` integer not null, `end_offset` integer not null, `embedding` vector(1024) nullable, `id` uuid not null.
- Indexes: `external_source_search_chunks_pkey` unique NULLS DISTINCT, `ix_external_source_chunks_embedding_hnsw` non-unique, `ix_external_source_chunks_search_text_english_bm25` non-unique, `uq_external_source_chunk_key` unique NULLS DISTINCT.

## `external_source_sections`

Authoritative structural offsets into source Markdown.

- Reader: external-source tools/catalog.
- Maintenance: source synchronization replace.
- Retention: parent snapshot lifetime.
- Persistence: `p`.
- Columns: `document_id` uuid not null, `section_key` character varying(1024) not null collate `pg_catalog.default`, `kind` character varying(64) not null collate `pg_catalog.default`, `title` text nullable collate `pg_catalog.default`, `heading_path` text[] not null collate `pg_catalog.default`, `parent_key` character varying(1024) nullable collate `pg_catalog.default`, `ordinal` integer not null, `start_offset` integer not null, `end_offset` integer not null, `tag` character varying(32) nullable collate `pg_catalog.default`, `label` text nullable collate `pg_catalog.default`, `linked_section_keys` text[] not null collate `pg_catalog.default`, `id` uuid not null.
- Indexes: `external_source_sections_pkey` unique NULLS DISTINCT, `ix_external_source_sections_tag_document` non-unique, `uq_external_source_section_key` unique NULLS DISTINCT.

## `external_source_settings`

Version-fenced product source preferences.

- Reader: settings and sync admission.
- Maintenance: settings service.
- Retention: durable singleton per source.
- Persistence: `p`.
- Columns: `source` character varying(32) not null collate `pg_catalog.default`, `enabled` boolean not null, `preference_version` integer not null.
- Indexes: `external_source_settings_pkey` unique NULLS DISTINCT.

## `external_source_sync_states`

Source commit, upstream-check history, attempt eligibility, and queued/running ownership.

- Reader: sync scheduler/workers.
- Maintenance: external-source synchronization.
- Retention: durable singleton per indexed source.
- Persistence: `p`.
- Columns: `source` character varying(32) not null collate `pg_catalog.default`, `upstream_commit` character varying(256) nullable collate `pg_catalog.default`, `completed_index_fingerprint` character varying(256) nullable collate `pg_catalog.default`, `reconciliation_incomplete` boolean not null, `next_run_at` timestamp with time zone nullable, `lease_token` uuid nullable, `lease_expires_at` timestamp with time zone nullable, `last_error_code` character varying(64) nullable collate `pg_catalog.default`, `last_successful_check_at` timestamp with time zone nullable, `last_attempt_started_at` timestamp with time zone nullable, `ownership_kind` character varying(16) nullable collate `pg_catalog.default`, `admission_preference_version` integer nullable.
- Indexes: `external_source_sync_states_pkey` unique NULLS DISTINCT.

## `llm_model_context_preferences`

Provider/model context limit (null or 2 through 2,147,483,647) and nullable automatic-compaction override.

- Reader: LLM admission, context accounting, and model settings.
- Maintenance: model context settings service.
- Retention: provider lifetime; manual-model deletion removes its exact preference.
- Persistence: `p`.
- Columns: `provider_slug` character varying(64) not null collate `pg_catalog.default`, `remote_model_id` character varying(512) not null collate `pg_catalog.default`, `context_limit_tokens` integer nullable, `compaction_threshold_tokens_override` integer nullable.
- Indexes: `llm_model_context_preferences_pkey` unique NULLS DISTINCT.

## `llm_provider_connections`

Current encrypted provider credential, protocol-neutral base URL, and bounded account discovery observation.

- Reader: LLM registry execution.
- Maintenance: connection service.
- Retention: provider lifetime; rotated in place.
- Persistence: `p`.
- Columns: `provider_slug` character varying(64) not null collate `pg_catalog.default`, `base_url_override` character varying(2048) nullable collate `pg_catalog.default`, `api_key_ciphertext` text not null collate `pg_catalog.default`, `enabled` boolean not null, `discovery_overlay_json` jsonb nullable.
- Indexes: `llm_provider_connections_pkey` unique NULLS DISTINCT.
- JSON `discovery_overlay_json`: bounded secret-free account model identity/display plus revisioned capability observation; owner `app.llm_registry.discovery_overlay V1`; strict V1 document; stale versions decode empty and connection identity changes clear it.

## `llm_provider_models`

Sparse enabled, selected, manual, or account-discovered model identities and explicit inference protocol.

- Reader: model picker, task selection validation, and adapter construction.
- Maintenance: model enablement and explicit discovery/manual model commands.
- Retention: provider lifetime; disconnected entries remain dormant.
- Persistence: `p`.
- Columns: `provider_slug` character varying(64) not null collate `pg_catalog.default`, `remote_model_id` character varying(512) not null collate `pg_catalog.default`, `display_name` character varying(512) not null collate `pg_catalog.default`, `capability_hints` jsonb not null, `discovery_source` character varying(32) not null collate `pg_catalog.default`, `api_protocol` character varying(32) not null collate `pg_catalog.default`, `enabled` boolean not null.
- Indexes: `llm_provider_models_pkey` unique NULLS DISTINCT.
- JSON `capability_hints`: revisioned supported protocols, preferred protocol, reasoning control, and bounded source revisions; owner `app.llm_registry.model_capabilities.StoredModelCapabilitiesV1`; strict V1 cache decoded with its mirrored api_protocol; replaced atomically on current publication.

## `llm_providers`

Global provider product identity and adapter definition.

- Reader: LLM registry.
- Maintenance: built-in provider seed maintenance.
- Retention: application lifetime.
- Persistence: `p`.
- Columns: `slug` character varying(64) not null collate `pg_catalog.default`, `display_name` character varying(128) not null collate `pg_catalog.default`, `adapter_family` character varying(64) not null collate `pg_catalog.default`, `default_base_url` character varying(2048) nullable collate `pg_catalog.default`, `discovery_capability` character varying(32) not null collate `pg_catalog.default`.
- Indexes: `llm_providers_pkey` unique NULLS DISTINCT.

## `llm_task_selections`

Selected symbolic provider/model pair and reasoning.

- Reader: LLM task resolution.
- Maintenance: task selection command.
- Retention: durable singleton per configured task.
- Persistence: `p`.
- Columns: `task_kind` character varying(64) not null collate `pg_catalog.default`, `provider_slug` character varying(64) not null collate `pg_catalog.default`, `remote_model_id` character varying(512) not null collate `pg_catalog.default`, `reasoning_effort` character varying(32) nullable collate `pg_catalog.default`.
- Indexes: `llm_task_selections_pkey` unique NULLS DISTINCT.

## `project_documents`

Ordered project/document membership.

- Reader: project document listings.
- Maintenance: project repository.
- Retention: membership lifetime.
- Persistence: `p`.
- Columns: `project_id` uuid not null, `document_id` uuid not null, `original_filename` character varying(255) not null collate `pg_catalog.C`, `created_at` timestamp with time zone not null.
- Indexes: `project_documents_pkey` unique NULLS DISTINCT, `uq_project_documents_filename` unique NULLS DISTINCT.

## `project_markdown_artifacts`

Current generated Markdown with stable project/filename identity.

- Reader: project artifact API and virtual-file backend.
- Maintenance: project artifact service commits each overwrite and exact edit.
- Retention: project lifetime, independent of originating chats.
- Persistence: `p`.
- Columns: `id` uuid not null, `project_id` uuid not null, `filename` character varying(255) not null collate `pg_catalog.C`, `title` character varying(255) not null collate `pg_catalog.default`, `content` text not null collate `pg_catalog.default`, `citation_provenance` jsonb not null, `created_at` timestamp with time zone not null, `updated_at` timestamp with time zone not null.
- Indexes: `ix_project_markdown_artifacts_project_id_id` non-unique, `project_markdown_artifacts_pkey` unique NULLS DISTINCT, `uq_project_markdown_artifacts_filename` unique NULLS DISTINCT.
- JSON `citation_provenance`: original PDF and external source evidence referenced by generated Markdown; owner `app.projects.artifact_citations`; strict version 1 discriminated evidence models; independent of originating chat.

## `projects`

Workspace identity.

- Reader: project routes.
- Maintenance: project repository.
- Retention: until user deletion.
- Persistence: `p`.
- Columns: `name` character varying(255) not null collate `pg_catalog.default`, `created_at` timestamp with time zone not null, `id` uuid not null.
- Indexes: `projects_pkey` unique NULLS DISTINCT, `uq_project_name` unique NULLS DISTINCT.

## Timestamp behaviors

- `arxiv_read_snapshots.fetched_at`: successful renderer acquisition time; writer: arXiv research service.
- `arxiv_read_snapshots.last_read_at`: snapshot inactivity retention boundary; writer: arXiv snapshot repository.
- `chat_threads.updated_at`: conversation activity order and optimistic observation; writer: chat repository on visible mutation.
- `document_search_metadata.lease_expires_at`: Metadata execution ownership expiration; writer: metadata admission and worker.
- `document_search_metadata.updated_at`: Metadata task/result last mutation; writer: metadata repository application clock.
- `document_statement_extraction_parts.expires_at`: temporary checkpoint retention boundary; writer: checkpoint publisher.
- `document_tex_source_checkpoints.expires_at`: temporary source retention boundary; writer: checkpoint publisher.
- `documents.statement_extraction_lease_expires_at`: renewable statement-worker ownership; writer: pipeline state service.
- `external_source_sync_states.last_attempt_started_at`: latest execution start, distinct from time spent queued; writer: source worker.
- `external_source_sync_states.last_successful_check_at`: last fully reconciled successful upstream check; unknown historical times remain null; writer: source worker on upstream-check completion.
- `external_source_sync_states.lease_expires_at`: renewable source-sync ownership; writer: sync scheduler/worker.
- `external_source_sync_states.next_run_at`: next attempt eligibility including success schedule, retries, and pending repair; writer: sync scheduler/worker.
- `project_documents.created_at`: stable project membership pagination order; writer: database default.
- `project_markdown_artifacts.created_at`: stable artifact creation time; writer: database default.
- `project_markdown_artifacts.updated_at`: current artifact content/title write time; writer: project artifact service database clock.
- `projects.created_at`: stable project listing order; writer: database default.

## Deliberate denormalization and dropped indexes

Search text, embeddings, normalized titles, content hashes, and compact lookup rows are measured read/index projections owned by replace-all publishers; canonical document Markdown and statement rows remain their authority.

- `ix_external_source_chunks_document`: uq_external_source_chunk_key already begins with document_id; test_parent_child_replacement_plans_use_leading_unique_indexes proves production-shaped replacement selects/deletes use it.
- `ix_external_source_nlab_aliases_document`: uq_external_source_nlab_alias already begins with document_id; test_parent_child_replacement_plans_use_leading_unique_indexes proves production-shaped replacement selects/deletes use it.

## Query-plan contracts

- Document RAG BM25 top-k planning is enforced by `test_production_shaped_keyword_plans_use_bm25_index_at_both_scopes`; project- and document-scoped plans must use `ix_document_chunks_search_text_english_bm25` without a chunk sequential scan.
- External-source BM25 top-k planning is enforced by `test_production_shaped_external_source_plan_uses_bm25_index`; the source-scoped plan must use `ix_external_source_chunks_search_text_english_bm25` without a chunk sequential scan.
- Chat message text is filtered through the expression GIN index `ix_chat_messages_search_text_simple_fts_gin` and ranked with built-in `ts_rank_cd` normalization option 0; PostgreSQL's built-in `simple` configuration preserves the math_english_v1 normalized lexemes without English stemming or stop-word removal, and `app.chat.search_projection` updates that projection in the same transaction as canonical create, completion, edit, replacement, and fork mutations.
- External-source child replacement planning is enforced by `test_parent_child_replacement_plans_use_leading_unique_indexes`; select/delete predicates on `document_id` must use `uq_external_source_chunk_key` and `uq_external_source_nlab_alias` after the redundant child indexes are dropped.
