export class PdfAdapterUserVisibleError extends Error {
  readonly title: string;
  readonly description?: string;

  constructor(title: string, description?: string) {
    super(description ?? title);
    this.name = "PdfAdapterUserVisibleError";
    this.title = title;
    this.description = description;
  }
}

export function pdfViewerUnavailableError(): PdfAdapterUserVisibleError {
  return new PdfAdapterUserVisibleError("PDF viewer is still initializing.");
}

export function pdfOpenFailedError(
  message: string,
): PdfAdapterUserVisibleError {
  return new PdfAdapterUserVisibleError("Failed to open PDF", message);
}

export type PdfHydrationTimeoutOperation =
  "viewer-startup" | "pdf-request" | "viewer-open" | "page-restore";

export class PdfHydrationTimeoutError extends PdfAdapterUserVisibleError {
  readonly category = "timeout";

  constructor(readonly operation: PdfHydrationTimeoutOperation) {
    super(
      "Reader setup timed out",
      "The PDF viewer took too long to prepare this workspace. Retry to start a clean attempt.",
    );
    this.name = "PdfHydrationTimeoutError";
  }
}

export function pdfHydrationTimedOutError(
  operation: PdfHydrationTimeoutOperation,
): PdfHydrationTimeoutError {
  return new PdfHydrationTimeoutError(operation);
}

export function isPdfAdapterUserVisibleError(
  error: unknown,
): error is PdfAdapterUserVisibleError {
  return error instanceof PdfAdapterUserVisibleError;
}

export function toastablePdfAdapterError(error: unknown): {
  title: string;
  description?: string;
} {
  if (isPdfAdapterUserVisibleError(error)) {
    return {
      title: error.title,
      description: error.description,
    };
  }
  return {
    title: "Failed to open PDF",
    description:
      error instanceof Error ? error.message : "Unable to open the PDF.",
  };
}
