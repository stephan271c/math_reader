"use client";

import { useEffect, useRef } from "react";

export function useProjectSwitcherCreateFocus(isCreateMode: boolean) {
  const projectNameInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!isCreateMode) {
      return;
    }
    projectNameInputRef.current?.focus();
  }, [isCreateMode]);

  return projectNameInputRef;
}
