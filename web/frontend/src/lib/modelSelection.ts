import type { ModelId } from "@/types";

export type TraditionalFamily = "otsu" | "adaptive_threshold";

export function traditionalFamily(model: ModelId): TraditionalFamily | null {
  if (model === "otsu" || model === "otsu_v2") return "otsu";
  if (model === "adaptive_threshold" || model === "adaptive_threshold_v2") return "adaptive_threshold";
  return null;
}

export function isImprovedThreshold(model: ModelId): boolean {
  return model === "otsu_v2" || model === "adaptive_threshold_v2";
}

export function thresholdVersion(family: TraditionalFamily, improved: boolean): ModelId {
  if (!improved) return family;
  return family === "otsu" ? "otsu_v2" : "adaptive_threshold_v2";
}
