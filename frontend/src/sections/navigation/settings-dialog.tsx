"use client";

import { LITELLM_CHAT_PROVIDERS } from "@/lib/chat/scope";
import type { AgentProvider, AgentReasoningEffort } from "@/lib/chat/scope";
import {
  DEFAULT_EXTRACTION_CHUNK_LIMIT,
  useSettingsStore,
} from "@/lib/settings-store";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Settings } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";

const SELECT_CLASS_NAME =
  "h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2";

const PROVIDER_VALUES = new Set<string>(["", ...LITELLM_CHAT_PROVIDERS]);

const REASONING_OPTIONS: readonly {
  value: AgentReasoningEffort;
  label: string;
}[] = [
  { value: "", label: "Backend default" },
  { value: "default", label: "Provider default" },
  { value: "none", label: "None" },
  { value: "minimal", label: "Minimal" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "Extra high" },
];

const REASONING_VALUES = new Set<string>(
  REASONING_OPTIONS.map((option) => option.value),
);

export function parseSettingsProviderValue(
  value: string,
): AgentProvider | null {
  if (!PROVIDER_VALUES.has(value)) {
    return null;
  }

  return value as AgentProvider;
}

export function parseSettingsReasoningEffortValue(
  value: string,
): AgentReasoningEffort | null {
  if (!REASONING_VALUES.has(value)) {
    return null;
  }

  return value as AgentReasoningEffort;
}

function ProviderField({
  id,
  value,
  onChange,
}: {
  id: string;
  value: AgentProvider;
  onChange: (value: AgentProvider) => void;
}) {
  return (
    <div className="grid gap-2">
      <Label htmlFor={id}>Provider</Label>
      <select
        id={id}
        className={SELECT_CLASS_NAME}
        value={value}
        onChange={(event) => {
          const provider = parseSettingsProviderValue(event.currentTarget.value);
          if (provider === null) {
            return;
          }

          onChange(provider);
        }}
      >
        <option value="">Select provider</option>
        {LITELLM_CHAT_PROVIDERS.map((provider) => (
          <option key={provider} value={provider}>
            {provider}
          </option>
        ))}
      </select>
    </div>
  );
}

function ReasoningSettingsSection({
  id,
  value,
  onChange,
}: {
  id: string;
  value: AgentReasoningEffort;
  onChange: (value: AgentReasoningEffort) => void;
}) {
  return (
    <div className="grid gap-4 border-t pt-4">
      <div>
        <h4 className="text-sm font-medium mb-1">Reasoning</h4>
        <p className="text-sm text-muted-foreground">
          Optional controls for models and providers that expose reasoning
          parameters.
        </p>
      </div>

      <div className="grid gap-2">
        <Label htmlFor={id}>Reasoning Effort</Label>
        <select
          id={id}
          className={SELECT_CLASS_NAME}
          value={value}
          onChange={(event) => {
            const reasoningEffort = parseSettingsReasoningEffortValue(
              event.currentTarget.value,
            );
            if (reasoningEffort === null) {
              return;
            }

            onChange(reasoningEffort);
          }}
        >
          {REASONING_OPTIONS.map((option) => (
            <option key={option.value || "backend-default"} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}

export function SettingsDialog() {
  const {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
    extractionApiKey,
    extractionModel,
    extractionProvider,
    extractionBaseUrl,
    extractionChunkLimit,
    extractionReasoningEffort,
    setAgentSettings,
    setExtractionSettings,
  } = useSettingsStore();

  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button variant="ghost" size="icon" title="Settings">
          <Settings className="w-5 h-5 text-muted-foreground" />
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-2xl max-h-[85vh] flex flex-col overflow-hidden">
        <DialogHeader>
          <DialogTitle>Configuration</DialogTitle>
          <DialogDescription>
            Manage the LLM connections utilized across the application.
          </DialogDescription>
        </DialogHeader>

        <Tabs
          defaultValue="agent"
          className="flex-1 overflow-hidden flex flex-col"
        >
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="agent">Agent Pipeline</TabsTrigger>
            <TabsTrigger value="extraction">Extraction Pipeline</TabsTrigger>
          </TabsList>

          <ScrollArea className="flex-1 mt-4">
            <TabsContent value="agent" className="space-y-6 mt-0 px-1 pb-4">
              <div className="space-y-4">
                <div>
                  <h4 className="text-sm font-medium mb-1">
                    Deep Agent Provider
                  </h4>
                  <p className="text-sm text-muted-foreground mb-4">
                    The LLM used for multi-step reasoning and deep answering.
                  </p>
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="agentApiKey">API Key</Label>
                  <Input
                    id="agentApiKey"
                    type="password"
                    placeholder="sk-..."
                    value={agentApiKey}
                    onChange={(e) =>
                      setAgentSettings({ agentApiKey: e.target.value })
                    }
                  />
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="agentModel">Model Name</Label>
                  <Input
                    id="agentModel"
                    placeholder="e.g. glm-5.1, gpt-4o, claude-3-5-sonnet-20241022"
                    value={agentModel}
                    onChange={(e) =>
                      setAgentSettings({ agentModel: e.target.value })
                    }
                  />
                </div>

                <ProviderField
                  id="agentProvider"
                  value={agentProvider}
                  onChange={(agentProvider) =>
                    setAgentSettings({ agentProvider })
                  }
                />

                <div className="grid gap-2">
                  <Label htmlFor="agentBaseUrl">Base URL</Label>
                  <Input
                    id="agentBaseUrl"
                    placeholder="e.g. https://api.z.ai/api/paas/v4/, https://openrouter.ai/api/v1"
                    value={agentBaseUrl}
                    onChange={(e) =>
                      setAgentSettings({ agentBaseUrl: e.target.value })
                    }
                  />
                </div>

                <ReasoningSettingsSection
                  id="agentReasoningEffort"
                  value={agentReasoningEffort}
                  onChange={(agentReasoningEffort) =>
                    setAgentSettings({ agentReasoningEffort })
                  }
                />
              </div>
            </TabsContent>

            <TabsContent
              value="extraction"
              className="space-y-6 mt-0 px-1 pb-4"
            >
              <div className="space-y-4">
                <div>
                  <h4 className="text-sm font-medium mb-1">
                    Statement Extraction Provider
                  </h4>
                  <p className="text-sm text-muted-foreground mb-4">
                    The LLM used during the initial document processing pipeline
                    to extract statements.
                  </p>
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="extractionApiKey">API Key</Label>
                  <Input
                    id="extractionApiKey"
                    type="password"
                    placeholder="sk-..."
                    value={extractionApiKey}
                    onChange={(e) =>
                      setExtractionSettings({
                        extractionApiKey: e.target.value,
                      })
                    }
                  />
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="extractionModel">Model Name</Label>
                  <Input
                    id="extractionModel"
                    placeholder="e.g. glm-5.1, gpt-4o, claude-3-5-sonnet-20241022"
                    value={extractionModel}
                    onChange={(e) =>
                      setExtractionSettings({ extractionModel: e.target.value })
                    }
                  />
                </div>

                <ProviderField
                  id="extractionProvider"
                  value={extractionProvider}
                  onChange={(extractionProvider) =>
                    setExtractionSettings({ extractionProvider })
                  }
                />

                <div className="grid gap-2">
                  <Label htmlFor="extractionBaseUrl">Base URL</Label>
                  <Input
                    id="extractionBaseUrl"
                    placeholder="e.g. https://api.z.ai/api/paas/v4/, https://openrouter.ai/api/v1"
                    value={extractionBaseUrl}
                    onChange={(e) =>
                      setExtractionSettings({
                        extractionBaseUrl: e.target.value,
                      })
                    }
                  />
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="extractionChunkLimit">Chunk Size</Label>
                  <Input
                    id="extractionChunkLimit"
                    type="number"
                    min={1}
                    step={1000}
                    value={extractionChunkLimit}
                    onChange={(e) => {
                      const parsed = Number.parseInt(e.target.value, 10);
                      setExtractionSettings({
                        extractionChunkLimit: Number.isFinite(parsed)
                          ? Math.max(1, parsed)
                          : DEFAULT_EXTRACTION_CHUNK_LIMIT,
                      });
                    }}
                  />
                </div>

                <ReasoningSettingsSection
                  id="extractionReasoningEffort"
                  value={extractionReasoningEffort}
                  onChange={(extractionReasoningEffort) =>
                    setExtractionSettings({ extractionReasoningEffort })
                  }
                />
              </div>
            </TabsContent>
          </ScrollArea>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
