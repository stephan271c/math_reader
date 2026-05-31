"use client";

import { LITELLM_CHAT_PROVIDERS } from "@/lib/chat-scope";
import {
  DEFAULT_EXTRACTION_CHUNK_LIMIT,
  useSettingsStore,
} from "@/lib/settings-store";
import { Button } from "./ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "./ui/dialog";
import { Input } from "./ui/input";
import { Label } from "./ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs";
import { Settings } from "lucide-react";
import { ScrollArea } from "./ui/scroll-area";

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

                <div className="grid gap-2">
                  <Label htmlFor="agentProvider">Provider</Label>
                  <select
                    id="agentProvider"
                    className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                    value={agentProvider}
                    onChange={(e) =>
                      setAgentSettings({
                        agentProvider: e.target.value as typeof agentProvider,
                      })
                    }
                  >
                    <option value="">Select provider</option>
                    {LITELLM_CHAT_PROVIDERS.map((provider) => (
                      <option key={provider} value={provider}>
                        {provider}
                      </option>
                    ))}
                  </select>
                </div>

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

                <div className="grid gap-4 border-t pt-4">
                  <div>
                    <h4 className="text-sm font-medium mb-1">Reasoning</h4>
                    <p className="text-sm text-muted-foreground">
                      Optional controls for models and providers that expose
                      reasoning parameters.
                    </p>
                  </div>

                  <div className="grid gap-2">
                    <Label htmlFor="agentReasoningEffort">
                      Reasoning Effort
                    </Label>
                    <select
                      id="agentReasoningEffort"
                      className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                      value={agentReasoningEffort}
                      onChange={(e) =>
                        setAgentSettings({
                          agentReasoningEffort: e.target
                            .value as typeof agentReasoningEffort,
                        })
                      }
                    >
                      <option value="">Backend default</option>
                      <option value="default">Provider default</option>
                      <option value="none">None</option>
                      <option value="minimal">Minimal</option>
                      <option value="low">Low</option>
                      <option value="medium">Medium</option>
                      <option value="high">High</option>
                      <option value="xhigh">Extra high</option>
                    </select>
                  </div>
                </div>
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

                <div className="grid gap-2">
                  <Label htmlFor="extractionProvider">Provider</Label>
                  <select
                    id="extractionProvider"
                    className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                    value={extractionProvider}
                    onChange={(e) =>
                      setExtractionSettings({
                        extractionProvider: e.target
                          .value as typeof extractionProvider,
                      })
                    }
                  >
                    <option value="">Select provider</option>
                    {LITELLM_CHAT_PROVIDERS.map((provider) => (
                      <option key={provider} value={provider}>
                        {provider}
                      </option>
                    ))}
                  </select>
                </div>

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

                <div className="grid gap-4 border-t pt-4">
                  <div>
                    <h4 className="text-sm font-medium mb-1">Reasoning</h4>
                    <p className="text-sm text-muted-foreground">
                      Optional controls for models and providers that expose
                      reasoning parameters.
                    </p>
                  </div>

                  <div className="grid gap-2">
                    <Label htmlFor="extractionReasoningEffort">
                      Reasoning Effort
                    </Label>
                    <select
                      id="extractionReasoningEffort"
                      className="h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                      value={extractionReasoningEffort}
                      onChange={(e) =>
                        setExtractionSettings({
                          extractionReasoningEffort: e.target
                            .value as typeof extractionReasoningEffort,
                        })
                      }
                    >
                      <option value="">Backend default</option>
                      <option value="default">Provider default</option>
                      <option value="none">None</option>
                      <option value="minimal">Minimal</option>
                      <option value="low">Low</option>
                      <option value="medium">Medium</option>
                      <option value="high">High</option>
                      <option value="xhigh">Extra high</option>
                    </select>
                  </div>
                </div>
              </div>
            </TabsContent>
          </ScrollArea>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
