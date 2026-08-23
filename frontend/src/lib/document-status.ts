import {
  type ProjectDocumentSummaryRead,
  type DocumentStatus,
} from "@/lib/api/backend";

type DocumentProcessingProgress = NonNullable<
  ProjectDocumentSummaryRead["processing_progress"]
>;

export type DocumentStatusRetryCategory = "ocr" | "statements" | "indexing";

interface DocumentStatusMetadata {
  label: string;
  processing: boolean;
  retryCategory: DocumentStatusRetryCategory | null;
}

const DOCUMENT_STATUS_METADATA = {
  uploaded: {
    label: "Uploaded",
    processing: false,
    retryCategory: null,
  },
  ocr_pending: {
    label: "OCR pending",
    processing: true,
    retryCategory: null,
  },
  ocr_ready: {
    label: "OCR complete",
    processing: false,
    retryCategory: null,
  },
  statements_pending: {
    label: "Extracting statements",
    processing: true,
    retryCategory: null,
  },
  statements_ready: {
    label: "Statements ready",
    processing: false,
    retryCategory: null,
  },
  indexing_pending: {
    label: "Indexing",
    processing: true,
    retryCategory: null,
  },
  chunks_pending: {
    label: "Indexing",
    processing: true,
    retryCategory: null,
  },
  indexed: {
    label: "Ready",
    processing: false,
    retryCategory: null,
  },
  failed: {
    label: "OCR failed",
    processing: false,
    retryCategory: "ocr",
  },
  statement_failed: {
    label: "Statement extraction failed",
    processing: false,
    retryCategory: "statements",
  },
  indexing_failed: {
    label: "Indexing failed",
    processing: false,
    retryCategory: "indexing",
  },
} satisfies Record<DocumentStatus, DocumentStatusMetadata>;

function documentStatusMetadata(
  status: DocumentStatus,
): DocumentStatusMetadata {
  return DOCUMENT_STATUS_METADATA[status];
}

export function isDocumentRetryableFailure(
  document: Pick<ProjectDocumentSummaryRead, "status">,
): boolean {
  return documentStatusRetryCategory(document.status) !== null;
}

export function isDocumentProcessing(
  document: Pick<ProjectDocumentSummaryRead, "status" | "rag_indexing_state">,
): boolean {
  if (
    (document.status === "indexing_pending" ||
      document.status === "chunks_pending") &&
    document.rag_indexing_state === "interrupted"
  ) {
    return false;
  }
  return documentStatusMetadata(document.status).processing;
}

export function documentStatusRetryCategory(
  status: DocumentStatus,
): DocumentStatusRetryCategory | null {
  return documentStatusMetadata(status).retryCategory;
}

export function documentStatusLabel(status: DocumentStatus): string {
  return documentStatusMetadata(status).label;
}

function isStatementExtractionProgress(
  progress: DocumentProcessingProgress | null | undefined,
): progress is DocumentProcessingProgress {
  return progress?.phase === "statement_extraction";
}

function isEmbeddingProgress(
  progress: DocumentProcessingProgress | null | undefined,
): progress is DocumentProcessingProgress {
  return progress?.phase === "embedding";
}

function formatCompletedTotal(progress: DocumentProcessingProgress): string {
  const unit =
    progress.phase === "statement_extraction"
      ? "parts"
      : progress.phase === "embedding"
        ? "chunks"
        : "pages";
  return `${progress.completed}/${progress.total} ${unit}`;
}

export function documentStatusLabelForDocument(
  document: Pick<
    ProjectDocumentSummaryRead,
    "status" | "processing_progress" | "rag_indexing_state"
  >,
): string {
  if (document.status === "statements_pending") {
    const progress = document.processing_progress;
    if (
      isStatementExtractionProgress(progress) &&
      typeof progress.total === "number"
    ) {
      return `Extracting statements ${formatCompletedTotal(progress)}`;
    }
    return "Preparing statement extraction";
  }

  if (document.status === "statement_failed") {
    const progress = document.processing_progress;
    if (
      isStatementExtractionProgress(progress) &&
      typeof progress.total === "number"
    ) {
      return `Statement extraction failed after ${formatCompletedTotal(progress)}`;
    }
  }

  if (document.rag_indexing_state === "interrupted") {
    const progress = document.processing_progress;
    if (
      isEmbeddingProgress(progress) &&
      typeof progress.total === "number" &&
      progress.total > 0
    ) {
      return `Embedding interrupted after ${formatCompletedTotal(progress)}`;
    }
    return "Embedding interrupted";
  }

  if (
    document.status === "indexing_pending" ||
    document.status === "chunks_pending"
  ) {
    if (
      document.rag_indexing_state !== "queued" &&
      document.rag_indexing_state !== "active"
    ) {
      return "Indexing status unknown";
    }
    const progress = document.processing_progress;
    if (isEmbeddingProgress(progress) && typeof progress.total === "number") {
      return `Embedding ${formatCompletedTotal(progress)}`;
    }
  }

  if (document.status === "indexing_failed") {
    const progress = document.processing_progress;
    if (isEmbeddingProgress(progress) && typeof progress.total === "number") {
      return `Embedding failed after ${formatCompletedTotal(progress)}`;
    }
  }

  return documentStatusLabel(document.status);
}
