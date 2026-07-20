"use client";

import { useCallback, useRef, useState } from "react";
import { Settings } from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { LanguageModelSettingsPanel } from "@/sections/navigation/language-model-settings-panel";
import { OcrSettingsPanel } from "@/sections/navigation/ocr-settings-panel";
import { queryKeys } from "@/lib/query-keys";

type SettingsSection = "language-models" | "ocr-service";

function isSettingsSection(value: string): value is SettingsSection {
  return value === "language-models" || value === "ocr-service";
}

export function SettingsDialog({ apiUrl }: { apiUrl: string }) {
  const [open, setOpen] = useState(false);
  const [ocrSavePendingApiUrl, setOcrSavePendingApiUrl] = useState<
    string | null
  >(null);
  const [openToken, setOpenToken] = useState(0);
  const [section, setSection] = useState<SettingsSection>("language-models");
  const nextOpenTokenRef = useRef(0);
  const queryClient = useQueryClient();
  const ocrSavePending = ocrSavePendingApiUrl === apiUrl;

  const handleOcrSavePendingChange = useCallback(
    (isPending: boolean) => {
      setOcrSavePendingApiUrl((currentApiUrl) => {
        if (isPending) {
          return apiUrl;
        }
        return currentApiUrl === apiUrl ? null : currentApiUrl;
      });
    },
    [apiUrl],
  );

  const handleOpenChange = useCallback(
    (nextOpen: boolean) => {
      if (!nextOpen && ocrSavePending) {
        return;
      }
      if (nextOpen) {
        queryClient.removeQueries({
          exact: true,
          queryKey: queryKeys.ocrSettings(apiUrl),
        });
        nextOpenTokenRef.current += 1;
        setOpenToken(nextOpenTokenRef.current);
        setSection("language-models");
      }
      setOpen(nextOpen);
    },
    [apiUrl, ocrSavePending, queryClient],
  );

  const handleSectionChange = useCallback((value: string) => {
    if (isSettingsSection(value)) {
      setSection(value);
    }
  }, []);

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
          className="flex h-[720px] max-h-[85vh] w-[900px] max-w-[900px] flex-col overflow-hidden"
          onEscapeKeyDown={(event) => {
            if (ocrSavePending) {
              event.preventDefault();
            }
          }}
          onInteractOutside={(event) => {
            if (ocrSavePending) {
              event.preventDefault();
            }
          }}
        >
          <DialogHeader>
            <DialogTitle>Configuration</DialogTitle>
            <DialogDescription>
              Manage language-model connections and the application-wide OCR
              service.
            </DialogDescription>
            {ocrSavePending ? (
              <p role="status" className="text-sm text-muted-foreground">
                Saving OCR settings. You can close Settings after the save
                finishes.
              </p>
            ) : null}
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
            </TabsList>

            <div className="min-h-0 overflow-hidden">
              <TabsContent
                forceMount
                value="language-models"
                className="mt-0 h-full data-[state=inactive]:hidden"
              >
                <LanguageModelSettingsPanel />
              </TabsContent>
              <TabsContent
                forceMount
                value="ocr-service"
                className="mt-0 h-full overflow-y-auto data-[state=inactive]:hidden"
              >
                <OcrSettingsPanel
                  key={apiUrl}
                  apiUrl={apiUrl}
                  onSavePendingChange={handleOcrSavePendingChange}
                  openToken={openToken}
                />
              </TabsContent>
            </div>
          </Tabs>
        </DialogContent>
      ) : null}
    </Dialog>
  );
}
