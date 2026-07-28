import type {
  ChatThreadActivity,
  ObservationConnection,
} from "./chat-thread-observation";
import type { RetainedStreamConnection } from "./retained-stream-continuation";

export type ChatThreadPresentation = Readonly<{
  activity: ChatThreadActivity;
  observationConnection: ObservationConnection;
  streamConnection: RetainedStreamConnection;
}>;

const IDLE_PRESENTATION: ChatThreadPresentation = {
  activity: "idle",
  observationConnection: "connected",
  streamConnection: "connected",
};

export class ChatThreadPresentationStore {
  readonly #listeners = new Set<() => void>();
  readonly #presentations = new Map<string, ChatThreadPresentation>();

  get(localThreadId: string): ChatThreadPresentation {
    return this.#presentations.get(localThreadId) ?? IDLE_PRESENTATION;
  }

  set(localThreadId: string, presentation: ChatThreadPresentation): void {
    const current = this.get(localThreadId);
    if (
      current.activity === presentation.activity &&
      current.observationConnection === presentation.observationConnection &&
      current.streamConnection === presentation.streamConnection
    ) {
      return;
    }
    this.#presentations.set(localThreadId, presentation);
    for (const listener of this.#listeners) listener();
  }

  delete(localThreadId: string): void {
    if (!this.#presentations.delete(localThreadId)) return;
    for (const listener of this.#listeners) listener();
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  };
}
