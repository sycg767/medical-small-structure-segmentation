import type { ModelId, SegmentResult } from "@/types";

const ORIGINAL: Partial<Record<ModelId, ModelId>> = {
  otsu_v2: "otsu",
  adaptive_threshold_v2: "adaptive_threshold",
  unetplusplus: "unet",
  nnunet: "unet",
  medsam_ft: "medsam",
};

const ORDER: ModelId[] = [
  "otsu", "otsu_v2", "adaptive_threshold", "adaptive_threshold_v2",
  "unet", "unetplusplus", "nnunet", "segformer_b2", "swin_unet", "medsam", "medsam_ft", "mock",
];

export function comparisonOrder(model: ModelId): number {
  const rank = ORDER.indexOf(model);
  return rank < 0 ? ORDER.length : rank;
}

export function improvementOverOriginal(result: SegmentResult, rows: SegmentResult[]) {
  const originalId = ORIGINAL[result.model_id];
  if (!originalId || result.error || result.available === false || result.mock || !result.gt_png) return null;
  const reference = rows.find(row => row.model_id === originalId && row.task_id === result.task_id
    && row.gt_png === result.gt_png && !row.error && row.available !== false && !row.mock);
  const value = result.metrics?.dice;
  const baseline = reference?.metrics?.dice;
  if (typeof value !== "number" || !Number.isFinite(value)
      || typeof baseline !== "number" || !Number.isFinite(baseline)) return null;
  return {
    delta: value - baseline,
    referenceId: originalId,
    referenceName: reference?.model_name ?? originalId,
  };
}
