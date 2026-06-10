"use client";

import { createContext, useContext } from "react";

export const OverlayPortalContainerContext =
  createContext<HTMLElement | null>(null);

export function useOverlayPortalContainer() {
  return useContext(OverlayPortalContainerContext);
}
