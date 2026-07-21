"use client";

import { createContext, use } from "react";

export const OverlayPortalContainerContext = createContext<HTMLElement | null>(
  null,
);

export function useOverlayPortalContainer() {
  return use(OverlayPortalContainerContext);
}
