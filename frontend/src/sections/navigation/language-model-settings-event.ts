export const OPEN_LANGUAGE_MODEL_SETTINGS_EVENT =
  "math-reader:open-language-model-settings";

export function openLanguageModelSettings(): void {
  window.dispatchEvent(new Event(OPEN_LANGUAGE_MODEL_SETTINGS_EVENT));
}
