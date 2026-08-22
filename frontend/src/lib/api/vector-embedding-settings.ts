import type {
  UpdateVectorEmbeddingSettingsData,
  VectorEmbeddingSettingsStatus,
} from "@/lib/api-client/types.gen";

export type VectorEmbeddingPreference =
  UpdateVectorEmbeddingSettingsData["body"];
export type { VectorEmbeddingSettingsStatus };

export function vectorEmbeddingPreferencesEqual(
  left: VectorEmbeddingPreference | null | undefined,
  right: VectorEmbeddingPreference | null | undefined,
): boolean {
  return left?.device === right?.device;
}
