import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

type CanonicalThreadOwner = Readonly<{
  apiUrl: string;
  localThreadId: string;
  projectId: string;
}>;

type CanonicalOwnershipLookup = (
  canonicalThreadId: CanonicalThreadId,
) => CanonicalThreadOwner | null;

export async function renameCanonicalThread<TResult>(
  remoteId: CanonicalThreadId,
  title: string,
  ownershipForCanonical: CanonicalOwnershipLookup,
  rename: (
    apiUrl: string,
    remoteId: CanonicalThreadId,
    title: string,
  ) => Promise<TResult>,
): Promise<TResult> {
  const owner = ownershipForCanonical(remoteId);
  if (!owner) {
    throw new Error(
      "Cannot rename a chat thread before its canonical owner is registered.",
    );
  }
  return rename(owner.apiUrl, remoteId, title);
}

export async function deleteCanonicalThread(
  remoteId: CanonicalThreadId,
  ownershipForCanonical: CanonicalOwnershipLookup,
  deleteThread: (
    apiUrl: string,
    projectId: string,
    remoteId: CanonicalThreadId,
  ) => Promise<void>,
  forgetOwnership: (localThreadId: string) => void,
): Promise<void> {
  const owner = ownershipForCanonical(remoteId);
  if (!owner) {
    throw new Error(
      "Cannot delete a chat thread before its canonical owner is registered.",
    );
  }
  await deleteThread(owner.apiUrl, owner.projectId, remoteId);
  forgetOwnership(owner.localThreadId);
}
