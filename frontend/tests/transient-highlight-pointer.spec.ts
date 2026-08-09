import { expect, test } from "./fixtures/test";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
  readTransientHighlightCount,
} from "./fixtures/pdf-selection-interaction";
import {
  lemmaCitation,
  openTransientHighlightFixture,
} from "./fixtures/transient-highlight";

test.use({
  expectedBrowserErrors: {
    entries: [
      {
        browserName: "webkit",
        message:
          "ResizeObserver loop completed with undelivered notifications.",
        optional: true,
      },
    ],
  },
});

test("transient citation markup leaves PDF text selectable @compat @real-pdf", async ({
  page,
}) => {
  await openTransientHighlightFixture(page);
  await lemmaCitation(page).click();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);

  await expect(async () => {
    await dragPdfTextSelection(page, {
      end: { x: 420, y: 158 },
      start: { x: 68, y: 132 },
    });
    expect((await readPdfSelectionProbe(page))?.text ?? "").toContain(
      "Sample PDF text beneath a transient",
    );
  }).toPass({ timeout: 10_000 });

  await expect(
    page.getByRole("button", { name: "Add to context" }),
  ).toBeVisible();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
});
