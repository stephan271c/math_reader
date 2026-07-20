import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { OcrSettingsStatus } from "@/lib/api/ocr-settings";
import { useSettingsStore } from "@/lib/settings-store";
import { SettingsDialog } from "./settings-dialog";

function deferredResponse(): {
  promise: Promise<Response>;
  resolve: (response: Response) => void;
} {
  let isSettled = false;
  let resolvePromise!: (response: Response) => void;
  const promise = new Promise<Response>((resolve) => {
    resolvePromise = resolve;
  });

  return {
    promise,
    resolve: (response) => {
      if (isSettled) {
        return;
      }
      isSettled = true;
      resolvePromise(response);
    },
  };
}

async function runCleanup(
  testFailed: boolean,
  steps: Array<() => void | Promise<void>>,
): Promise<void> {
  const errors: unknown[] = [];
  for (const step of steps) {
    try {
      await step();
    } catch (error) {
      errors.push(error);
    }
  }

  if (testFailed || errors.length === 0) {
    return;
  }
  if (errors.length === 1) {
    throw errors[0];
  }
  throw new AggregateError(errors, "Multiple errors occurred during test cleanup");
}

test("pending OCR save blocks close and reopen until the saved response is published", async (t) => {
  let status: OcrSettingsStatus = {
    active: { provider: "glmocr" },
    configured: { provider: "glmocr" },
    restart_required: false,
    active_mineru_runtime: null,
  };
  const pendingPut = deferredResponse();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  let view: ReturnType<typeof render> | undefined;
  let testFailed = false;
  t.after(async () => {
    await runCleanup(testFailed, [
      async () => {
        await act(async () => {
          pendingPut.resolve(Response.json(status));
          await pendingPut.promise;
        });
      },
      () => waitFor(() => assert.equal(client.isMutating(), 0)),
      () => view?.unmount(),
      () => client.cancelQueries(),
      () => client.clear(),
      () => {
        globalThis.fetch = originalFetch;
      },
      () => useSettingsStore.getState().reset(),
      () => window.localStorage.clear(),
    ]);
  });

  try {
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      if (request.method === "GET") {
        return Response.json(status);
      }
      putCount += 1;
      return pendingPut.promise;
    };
    const user = userEvent.setup();
    const rendered = render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(SettingsDialog, {
          apiUrl: "http://settings-dialog-pending-save.test",
        }),
      ),
    );
    view = rendered;

    await user.click(rendered.getByRole("button", { name: "Settings" }));
    await user.click(rendered.getByRole("tab", { name: "OCR service" }));
    await user.click(await rendered.findByRole("radio", { name: /^MinerU/ }));
    await user.click(
      rendered.getByRole("button", { name: "Save OCR settings" }),
    );
    await rendered.findByText(
      "Saving OCR settings. You can close Settings after the save finishes.",
    );

    await user.keyboard("{Escape}");
    assert.ok(rendered.getByRole("dialog", { name: "Configuration" }));
    await user.click(rendered.getByRole("button", { name: "Close" }));
    assert.ok(rendered.getByRole("dialog", { name: "Configuration" }));
    assert.equal(putCount, 1);

    status = {
      ...status,
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: true,
    };
    await act(async () => {
      pendingPut.resolve(Response.json(status));
      await pendingPut.promise;
    });
    await waitFor(() => {
      assert.equal(
        rendered.queryByText(
          "Saving OCR settings. You can close Settings after the save finishes.",
        ),
        null,
      );
    });

    await user.click(rendered.getByRole("button", { name: "Close" }));
    await waitFor(() => assert.equal(rendered.queryByRole("dialog"), null));
    await user.click(rendered.getByRole("button", { name: "Settings" }));
    await user.click(rendered.getByRole("tab", { name: "OCR service" }));
    const mineruRadio = await rendered.findByRole("radio", { name: /^MinerU/ });
    assert.equal((mineruRadio as HTMLInputElement).checked, true);
    assert.equal(putCount, 1);

    await user.click(rendered.getByRole("button", { name: "Close" }));
  } catch (error) {
    testFailed = true;
    throw error;
  }
});
