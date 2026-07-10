"use client";

import { useCallback, useState } from "react";

export type PendingNewThreadSubmissionResetBoundary = {
  pendingNewThreadSubmissionResetToken: number;
  resetPendingNewThreadSubmission: () => void;
};

export function usePendingNewThreadSubmissionResetBoundary(): PendingNewThreadSubmissionResetBoundary {
  const [
    pendingNewThreadSubmissionResetToken,
    setPendingNewThreadSubmissionResetToken,
  ] = useState(0);
  const resetPendingNewThreadSubmission = useCallback(() => {
    setPendingNewThreadSubmissionResetToken((token) => token + 1);
  }, []);

  return {
    pendingNewThreadSubmissionResetToken,
    resetPendingNewThreadSubmission,
  };
}
