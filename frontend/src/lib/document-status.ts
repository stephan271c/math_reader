import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";

type ProcessingStatus = ProjectDocumentSummaryRead["processing_status"];

export type DocumentStatusRetryCategory = "ocr" | "statements" | "indexing";

function isPhaseComplete(status: ProcessingStatus): boolean {
  return status.total !== null && status.completed >= status.total;
}

export function isDocumentRetryableFailure(
  document: Pick<ProjectDocumentSummaryRead, "processing_status">,
): boolean {
  return documentStatusRetryCategory(document) !== null;
}

export function isDocumentProcessing(
  document: Pick<ProjectDocumentSummaryRead, "processing_status">,
): boolean {
  const status = document.processing_status;
  return (
    status.failure === null &&
    status.phase !== "uploaded" &&
    status.phase !== "ready" &&
    !isPhaseComplete(status)
  );
}

export function documentStatusRetryCategory(
  document: Pick<ProjectDocumentSummaryRead, "processing_status">,
): DocumentStatusRetryCategory | null {
  const status = document.processing_status;
  if (status.failure !== "failed") return null;
  if (status.phase === "ocr") return "ocr";
  if (status.phase === "statement_extraction") return "statements";
  if (status.phase === "embedding") return "indexing";
  return null;
}

function phaseUnit(phase: ProcessingStatus["phase"]): string {
  if (phase === "statement_extraction") return "parts";
  if (phase === "embedding") return "chunks";
  return "pages";
}

function completedTotal(status: ProcessingStatus): string | null {
  return status.total === null
    ? null
    : `${status.completed}/${status.total} ${phaseUnit(status.phase)}`;
}

export function documentStatusLabelForDocument(
  document: Pick<ProjectDocumentSummaryRead, "processing_status">,
): string {
  const status = document.processing_status;
  const progress = completedTotal(status);

  if (status.phase === "uploaded") return "Uploaded";
  if (status.phase === "ready") return "Ready";

  if (status.failure === "failed") {
    const label =
      status.phase === "ocr"
        ? "OCR failed"
        : status.phase === "statement_extraction"
          ? "Statement extraction failed"
          : "Embedding failed";
    return progress ? `${label} after ${progress}` : label;
  }
  if (status.failure === "interrupted") {
    const label =
      status.phase === "statement_extraction"
        ? "Statement extraction interrupted"
        : "Embedding interrupted";
    return progress ? `${label} after ${progress}` : label;
  }
  const recovery = status.provider_recovery;
  if (recovery) {
    const label =
      recovery.mode === "throttled"
        ? "Provider rate limited"
        : "Recovering from rate limit";
    const wait = recovery.retry_after_seconds
      ? ` · waiting ${recovery.retry_after_seconds}s`
      : "";
    return `${label}${wait} · concurrency ${recovery.concurrency}/${recovery.limit}${progress ? ` · ${progress}` : ""}`;
  }
  if (isPhaseComplete(status)) {
    if (status.phase === "ocr") return "OCR complete";
    if (status.phase === "statement_extraction") return "Statements ready";
  }
  if (status.phase === "ocr") {
    return progress ? `OCR ${progress}` : "OCR pending";
  }
  if (status.phase === "statement_extraction") {
    return progress
      ? `Extracting statements ${progress}`
      : "Preparing statement extraction";
  }
  return progress ? `Embedding ${progress}` : "Indexing";
}
