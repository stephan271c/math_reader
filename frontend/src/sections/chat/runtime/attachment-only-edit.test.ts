import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, renderHook } from "@testing-library/react";
import {
  useExternalStoreRuntime,
  type AppendMessage,
  type CompleteAttachment,
} from "@assistant-ui/react";

import { nativeEditContextAttachments } from "@/lib/chat/edit-attachments";
import type { PdfChatMessage, PdfChatMetadata } from "@/lib/chat/types";
import { submitRuntimeAttachmentOnlyEdit } from "@/sections/chat/messages/assistant-action-admission";
import { createPdfChatMessage } from "./per-thread-chat-runtime";
import { buildMathReaderStreamAction } from "./stream-request";

const humanId = "11111111-1111-4111-8111-111111111111";
const metadata: PdfChatMetadata = {
  selections: [
    {
      document_id: "pdf-id",
      document_title: "Original PDF",
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }] }],
      text: "Resolved context",
      selected_text: "Exact original quotation",
      comment: "PDF comment",
    },
  ],
  chat_annotations: [
    {
      id: "annotation",
      source_message_id: "22222222-2222-4222-8222-222222222222",
      source_role: "assistant",
      selected_text: "Original assistant quote",
      comment: "Chat comment",
      locator: { body_index: 1, start: 5, end: 29 },
    },
  ],
};
const runConfig = {
  custom: {
    mathReader: {
      selections: metadata.selections!,
      chatAnnotations: metadata.chat_annotations!,
      workspaceState: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
      },
    },
  },
};

for (const keepNativeAttachment of [false, true]) {
  test(`empty native edit preserves canonical attachment context and root ancestry${keepNativeAttachment ? " with an existing file" : ""}`, async () => {
    const edited: AppendMessage[] = [];
    const existing: CompleteAttachment[] = keepNativeAttachment
      ? [
          {
            id: "existing-file",
            type: "file",
            name: "existing.txt",
            status: { type: "complete" },
            content: [{ type: "text", text: "Existing native attachment" }],
          },
        ]
      : [];
    const { result, unmount } = renderHook(() =>
      useExternalStoreRuntime({
        convertMessage: (message) => message,
        messages: [
          {
            id: humanId,
            role: "user" as const,
            content: [{ type: "text" as const, text: "Original main text" }],
            attachments: existing,
          },
        ],
        onNew: () => {
          throw new Error("Root edit must reach the edit path");
        },
        onEdit: async (message) => {
          edited.push(message);
        },
      }),
    );
    try {
      const composer = result.current.thread.getMessageById(humanId).composer;
      await act(async () => {
        composer.beginEdit();
        composer.setText("");
      });
      assert.equal(composer.getState().canSend, keepNativeAttachment);
      await act(async () => {
        assert.equal(
          await submitRuntimeAttachmentOnlyEdit(composer, {
            runConfig,
            attachments: nativeEditContextAttachments(humanId, metadata),
          }),
          true,
        );
      });
      assert.equal(edited.length, 1);
      const edit = edited[0]!;
      assert.equal(edit.parentId, null);
      assert.equal(edit.sourceId, humanId);
      assert.deepEqual(edit.content, []);
      assert.ok(edit.attachments);
      assert.equal(edit.attachments.length, existing.length + 2);
      if (keepNativeAttachment)
        assert.equal(edit.attachments[0]?.id, "existing-file");
      const message = createPdfChatMessage<PdfChatMessage>(
        edit,
      ) as PdfChatMessage;
      assert.deepEqual(message.parts, []);
      assert.deepEqual(message.metadata?.selections, metadata.selections);
      assert.deepEqual(
        message.metadata?.chat_annotations,
        metadata.chat_annotations,
      );
      const action = buildMathReaderStreamAction({
        messages: [message],
        requestMetadata: runConfig,
        trigger: "submit-message",
      });
      assert.equal(action.kind, "edit");
      if (action.kind !== "edit") throw new Error("Expected edit");
      assert.equal(action.text, "");
      assert.equal(action.targetMessageId, humanId);
      assert.equal("selections" in action, false);
      assert.equal("chatAnnotations" in action, false);
    } finally {
      await act(async () => unmount());
    }
  });
}
