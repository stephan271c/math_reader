import type {
  OcrSettingsStatus,
  UpdateOcrSettingsData,
} from "@/lib/api-client/types.gen";

export type OcrPreference = UpdateOcrSettingsData["body"];
export type { OcrSettingsStatus };

export function ocrPreferencesEqual(
  left: OcrPreference | null | undefined,
  right: OcrPreference | null | undefined,
): boolean {
  if (left == null || right == null) {
    return left == null && right == null;
  }
  if (left.provider !== right.provider) {
    return false;
  }
  if (left.provider === "glmocr") {
    return true;
  }
  return (
    right.provider === "mineru" &&
    left.mineru_executable === right.mineru_executable
  );
}
