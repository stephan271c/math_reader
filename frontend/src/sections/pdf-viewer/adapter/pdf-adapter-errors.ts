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
