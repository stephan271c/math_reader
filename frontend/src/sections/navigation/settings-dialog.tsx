"use client";

import { useEffect, useState } from "react";
import { useIsMutating } from "@tanstack/react-query";
import { Settings } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { mutationKeys } from "@/lib/query-keys";
import { LanguageModelSettingsPanel } from "@/sections/navigation/language-model-settings-panel";
import { OPEN_LANGUAGE_MODEL_SETTINGS_EVENT } from "@/sections/navigation/language-model-settings-event";
import { OcrSettingsPanel } from "@/sections/navigation/ocr-settings-panel";
import { ExternalSourceSettingsPanel } from "@/sections/navigation/external-source-settings-panel";
import { VectorEmbeddingSettingsPanel } from "@/sections/navigation/vector-embedding-settings-panel";

type SettingsSection =
  "language-models" | "ocr-service" | "vector-embeddings" | "external-sources";

function isSettingsSection(value: string): value is SettingsSection {
  return (
    value === "language-models" ||
    value === "ocr-service" ||
    value === "vector-embeddings" ||
    value === "external-sources"
  );
}

export function SettingsDialog({ apiUrl }: { apiUrl: string }) {
  const [open, setOpen] = useState(false);
  const [section, setSection] = useState<SettingsSection>("language-models");
  const isSavingOcr =
    useIsMutating({
      exact: true,
      mutationKey: mutationKeys.ocrSettings(apiUrl),
    }) > 0;
  const isSavingExternalSource =
    useIsMutating({
      mutationKey: mutationKeys.externalSourceSettings(apiUrl),
    }) > 0;
  const isSavingVectorEmbeddings =
    useIsMutating({
      exact: true,
      mutationKey: mutationKeys.vectorEmbeddingSettings(apiUrl),
    }) > 0;

  useEffect(() => {
    const openLanguageModels = () => {
      setSection("language-models");
      setOpen(true);
    };
    window.addEventListener(
      OPEN_LANGUAGE_MODEL_SETTINGS_EVENT,
      openLanguageModels,
    );
    return () =>
      window.removeEventListener(
        OPEN_LANGUAGE_MODEL_SETTINGS_EVENT,
        openLanguageModels,
      );
  }, []);

  function handleOpenChange(nextOpen: boolean) {
    if (
      !nextOpen &&
      (isSavingOcr || isSavingVectorEmbeddings || isSavingExternalSource)
    ) {
      return;
    }
    if (nextOpen) {
      setSection("language-models");
    }
    setOpen(nextOpen);
  }

  function handleSectionChange(value: string) {
    if (isSettingsSection(value)) {
      setSection(value);
    }
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          title="Settings"
          aria-label="Settings"
        >
          <Settings className="h-5 w-5 text-muted-foreground" />
        </Button>
      </DialogTrigger>

      {open ? (
        <DialogContent
          aria-describedby={undefined}
          className="flex h-[720px] max-h-[85vh] w-[900px] max-w-[900px] flex-col overflow-hidden"
        >
          <DialogHeader>
            <DialogTitle>Configuration</DialogTitle>
          </DialogHeader>

          <Tabs
            value={section}
            orientation="vertical"
            onValueChange={handleSectionChange}
            className="grid min-h-0 flex-1 grid-cols-[12rem_minmax(0,1fr)] gap-6 overflow-hidden"
          >
            <TabsList
              aria-label="Settings sections"
              className="h-fit flex-col items-stretch justify-start gap-1 p-1"
            >
              <TabsTrigger
                value="language-models"
                className="justify-start px-3 py-2"
              >
                Language models
              </TabsTrigger>
              <TabsTrigger
                value="ocr-service"
                className="justify-start px-3 py-2"
              >
                OCR service
              </TabsTrigger>
              <TabsTrigger
                value="vector-embeddings"
                className="justify-start px-3 py-2"
              >
                Vector embeddings
              </TabsTrigger>
              <TabsTrigger
                value="external-sources"
                className="justify-start px-3 py-2"
              >
                External sources
              </TabsTrigger>
            </TabsList>

            <div className="min-h-0 overflow-hidden">
              <TabsContent
                forceMount
                value="language-models"
                className="mt-0 h-full data-[state=inactive]:hidden"
              >
                <LanguageModelSettingsPanel apiUrl={apiUrl} />
              </TabsContent>
              <TabsContent
                forceMount
                value="ocr-service"
                className="mt-0 h-full overflow-y-auto data-[state=inactive]:hidden"
              >
                <OcrSettingsPanel key={apiUrl} apiUrl={apiUrl} />
              </TabsContent>
              <TabsContent
                forceMount
                value="vector-embeddings"
                className="mt-0 h-full overflow-y-auto data-[state=inactive]:hidden"
              >
                <VectorEmbeddingSettingsPanel key={apiUrl} apiUrl={apiUrl} />
              </TabsContent>
              <TabsContent
                forceMount
                value="external-sources"
                className="mt-0 h-full overflow-y-auto data-[state=inactive]:hidden"
              >
                <ExternalSourceSettingsPanel apiUrl={apiUrl} />
              </TabsContent>
            </div>
          </Tabs>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}
