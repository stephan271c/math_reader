import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import type { LocalUploadListState } from "@/sections/pdf-viewer/upload/local-upload-types";

export interface DocumentRowStatus {
  tone: "ready" | "progress" | "warning" | "error" | "neutral";
  label: string;
  description: string;
}

export function localDocumentRowStatus(
  document: ViewerDocumentSnapshot,
  uploadState: LocalUploadListState | undefined,
): DocumentRowStatus {
  if (document.status === "error" || document.error) {
    return {
      tone: "error",
      label: "Can't open",
      description: "The local PDF could not be opened.",
    };
  }
  if (uploadState?.status === "error") {
    return {
      tone: "warning",
      label: "Local only",
      description:
        "Upload failed. The document has not been saved to this project. Retry the upload to save it.",
    };
  }
  if (uploadState?.status === "uploading") {
    return {
      tone: "progress",
      label: "Uploading",
      description: "Uploading the PDF to this project.",
    };
  }
  if (uploadState?.status === "opening" || document.status === "loading") {
    return {
      tone: "progress",
      label: "Opening",
      description: "Opening the local PDF.",
    };
  }
  if (uploadState?.status === "synced") {
    return {
      tone: "ready",
      label: "Synced",
      description:
        "The PDF has been uploaded. Processing status will appear when the project document is available.",
    };
  }
  return {
    tone: "neutral",
    label: "Local only",
    description:
      "This PDF is open locally. Its project upload status is not available.",
  };
}

export function projectDocumentRowStatus(
  document: ProjectDocumentSummaryRead,
  viewerDocument: ViewerDocumentSnapshot | undefined,
): DocumentRowStatus {
  const status = document.processing_status;
  if (viewerDocument?.status === "error" || viewerDocument?.error) {
    return {
      tone: "error",
      label: "Can't open",
      description:
        "The PDF could not be opened. Processing status is shown separately below.",
    };
  }
  if (status.failure !== null) {
    return {
      tone:
        status.failure === "failed" && status.phase === "ocr"
          ? "error"
          : "warning",
      label: status.failure === "interrupted" ? "Paused" : "Issue",
      description:
        status.phase === "ocr"
          ? "Text extraction has stopped. OCR must finish before downstream processing can continue."
          : status.phase === "statement_extraction"
            ? "Statement extraction has stopped. Some statements may be unavailable."
            : status.phase === "embedding"
              ? "Search indexing has stopped. Some document content may be missing from search results."
              : "Document processing needs attention.",
    };
  }
  if (document.metadata_status === "failed") {
    return {
      tone: "warning",
      label: "Issue",
      description:
        "Title and concept extraction failed. This does not by itself mean the PDF is damaged.",
    };
  }
  if (viewerDocument?.status === "loading") {
    return {
      tone: "progress",
      label: "Opening",
      description: "Opening the PDF in the reader.",
    };
  }
  if (status.provider_recovery) {
    return {
      tone: "progress",
      label: "Waiting",
      description:
        "The provider is recovering from a rate limit. Processing will retry automatically.",
    };
  }
  if (status.phase === "uploaded") {
    return {
      tone: "neutral",
      label: "Uploaded",
      description:
        "The PDF is uploaded. Start processing to extract text, statements, and searchable content.",
    };
  }
  const complete = status.total !== null && status.completed >= status.total;
  if (status.phase === "ocr") {
    return complete
      ? {
          tone: "neutral",
          label: "Continue",
          description:
            "OCR is complete. Resume extraction to process statements.",
        }
      : {
          tone: "progress",
          label: "OCR",
          description: "Extracting text from the PDF.",
        };
  }
  if (status.phase === "statement_extraction") {
    return complete
      ? {
          tone: "neutral",
          label: "Extracted",
          description:
            "Statement extraction is complete. Search indexing is not yet reported ready.",
        }
      : {
          tone: "progress",
          label: "Extracting",
          description: "Extracting mathematical statements from the document.",
        };
  }
  if (status.phase === "embedding") {
    return {
      tone: "progress",
      label: "Indexing",
      description: "Preparing document content for search.",
    };
  }
  if (
    document.metadata_status === "pending" ||
    document.metadata_status === "running"
  ) {
    return {
      tone: "progress",
      label: "Metadata",
      description: "Extracting the document title and concepts.",
    };
  }
  return {
    tone: "ready",
    label: "Ready",
    description: "Document processing is complete.",
  };
}
