"use client";

import { type ReactNode } from "react";

import { PdfViewerAdapterRuntime } from "./adapter/pdf-viewer-adapter-runtime";
import { PdfViewerAnnotationRuntime } from "./annotations/pdf-viewer-annotation-runtime";
import { PdfViewerGeometryRuntime } from "./pdf-viewer-context-runtimes";
import { PdfViewerIdentityRuntime } from "./pdf-viewer-identity-runtime";
import { PdfViewerHighlightRuntime } from "./highlights/pdf-viewer-highlight-runtime";
import { ActiveThreadSelectionHighlightRuntime } from "./highlights/active-thread-selection-highlight-runtime";
import { PdfViewerSelectionRuntime } from "./selection/pdf-viewer-selection-runtime";
import { PdfViewerUploadRuntime } from "./upload/pdf-viewer-upload-runtime";
import { PdfViewerWorkspaceRuntime } from "./workspace/pdf-viewer-workspace-runtime";

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  return (
    <PdfViewerAdapterRuntime>
      <PdfViewerUploadRuntime>
        <PdfViewerIdentityRuntime>
          <PdfViewerHighlightRuntime>
            <PdfViewerAnnotationRuntime />
            <PdfViewerSelectionRuntime>
              <ActiveThreadSelectionHighlightRuntime />
              <PdfViewerWorkspaceRuntime>
                <PdfViewerGeometryRuntime>{children}</PdfViewerGeometryRuntime>
              </PdfViewerWorkspaceRuntime>
            </PdfViewerSelectionRuntime>
          </PdfViewerHighlightRuntime>
        </PdfViewerIdentityRuntime>
      </PdfViewerUploadRuntime>
    </PdfViewerAdapterRuntime>
  );
}
