import type { ReactNode } from "react";
import { toast } from "sonner";

interface StreamErrorToastRef {
  current: string | undefined;
}

type ShowStreamErrorToast = (
  message: string,
  options: {
    closeButton: boolean;
    description: ReactNode;
    richColors: boolean;
  },
) => void;

export function showStreamErrorToastOnce(
  error: Error | null,
  lastError: StreamErrorToastRef,
  showToast: ShowStreamErrorToast = toast.error,
): void {
  if (!error) {
    lastError.current = undefined;
    return;
  }

  const message = error.message;
  if (!message || lastError.current === message) {
    return;
  }

  lastError.current = message;
  showToast("An error occurred. Please try again.", {
    description: (
      <p>
        <strong>Error:</strong> <code>{message}</code>
      </p>
    ),
    richColors: true,
    closeButton: true,
  });
}
