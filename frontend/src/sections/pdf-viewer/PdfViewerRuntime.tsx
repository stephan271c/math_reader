"use client";

import { type ReactNode } from "react";

import { PdfViewerAdapterRuntime } from "./adapter/pdf-viewer-adapter-runtime";
import { PdfViewerAnnotationRuntime } from "./annotations/pdf-viewer-annotation-runtime";
import {
  PdfCurrentRuntime,
  PdfViewerGeometryRuntime,
} from "./pdf-viewer-context-runtimes";
import { PdfViewerDocumentFacadeRuntime } from "./pdf-viewer-document-runtime";
import { PdfViewerIdentityRuntime } from "./pdf-viewer-identity-runtime";
import { PdfViewerHighlightRuntime } from "./highlights/pdf-viewer-highlight-runtime";
import { PdfViewerSelectionRuntime } from "./selection/pdf-viewer-selection-runtime";
import { PdfViewerUploadRuntime } from "./upload/pdf-viewer-upload-runtime";
import { PdfViewerWorkspaceRuntime } from "./workspace/pdf-viewer-workspace-runtime";
import { ThreadWorkspaceHandoffProvider } from "./workspace/thread-workspace-handoff";

export function PdfViewerProvider({ children }: { children: ReactNode }) {
  return (
    <ThreadWorkspaceHandoffProvider>
      <PdfViewerAdapterRuntime>
        <PdfViewerDocumentFacadeRuntime>
          <PdfViewerUploadRuntime>
            <PdfViewerIdentityRuntime>
              <PdfViewerHighlightRuntime>
                <PdfViewerAnnotationRuntime />
                <PdfViewerSelectionRuntime />
                <PdfViewerWorkspaceRuntime />
                <PdfViewerGeometryRuntime>
                  <PdfCurrentRuntime>{children}</PdfCurrentRuntime>
                </PdfViewerGeometryRuntime>
              </PdfViewerHighlightRuntime>
            </PdfViewerIdentityRuntime>
          </PdfViewerUploadRuntime>
        </PdfViewerDocumentFacadeRuntime>
      </PdfViewerAdapterRuntime>
    </ThreadWorkspaceHandoffProvider>
  );
}
