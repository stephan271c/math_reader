import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import { queryKeys } from "@/lib/query-keys";
import { refreshSavedArtifact } from "./saved-artifact-results";

test("a saved receipt refreshes its active project list and open artifact only", async (t) => {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  t.after(() => client.clear());
  const listKey = queryKeys.projectArtifacts("project-a");
  const detailKey = queryKeys.projectArtifact("project-a", "artifact-a");
  const otherListKey = queryKeys.projectArtifacts("project-b");
  const otherDetailKey = queryKeys.projectArtifact("project-b", "artifact-b");
  client.setQueryData(listKey, []);
  client.setQueryData(detailKey, { markdown: "Old saved content" });
  client.setQueryData(otherListKey, ["Unrelated saved artifact"]);
  client.setQueryData(otherDetailKey, { markdown: "Unrelated saved content" });
  const list = new QueryObserver(client, {
    queryKey: listKey,
    queryFn: async () => ["New notes"],
  });
  const detail = new QueryObserver(client, {
    queryKey: detailKey,
    queryFn: async () => ({ markdown: "New saved content" }),
  });
  t.after(list.subscribe(() => undefined));
  t.after(detail.subscribe(() => undefined));

  await refreshSavedArtifact(client, {
    project_id: "project-a",
    artifact_id: "artifact-a",
    filename: "notes.md",
    title: "New notes",
    updated_at: "2026-09-11T12:00:00Z",
  });

  assert.deepEqual(client.getQueryData(listKey), ["New notes"]);
  assert.deepEqual(client.getQueryData(detailKey), {
    markdown: "New saved content",
  });
  assert.equal(client.getQueryState(otherListKey)?.isInvalidated, false);
  assert.equal(client.getQueryState(otherDetailKey)?.isInvalidated, false);
});
