export type TaskId = "chase_db1" | "duke_dme" | "octa500_faz" | "ultrasound";
export type ModelId = "otsu" | "traditional_improved" | "adaptive_threshold" | "otsu_v2" | "adaptive_threshold_v2" | "member_a_v3" | "member_a_v3_gate" | "unet" | "unetplusplus" | "nnunet" | "segformer_b2" | "swin_unet" | "medsam" | "medsam_ft" | "mock";
export type PageId = "demo" | "overview" | "workspace" | "comparison" | "datasets" | "benchmark" | "models";
export type OverlayMode = "fill" | "contour" | "error";
export type ToolMode = "pan" | "box" | "lens";
export type ViewportLayout = "single" | "dual" | "quad" | "swipe";

export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  gpu_name: string | null;
  allow_mock: boolean;
}

export interface SplitStats {
  images: number;
  positive: number;
  patients: number;
}

export interface DatasetInfo {
  id: TaskId;
  name: string;
  subtitle: string;
  modality: string;
  target: string;
  audit_status: string;
  license: string;
  notes: string;
  dataset_version: string;
  total_images: number;
  total_patients: number;
  positive_images: number;
  negative_images: number;
  resolutions: string[];
  splits: Record<string, SplitStats>;
  local_available: boolean;
}

export interface SampleRow {
  sample_id: string;
  patient_id: string;
  split: string;
  has_foreground: boolean;
  width: number;
  height: number;
}

export interface LoadedSample extends SampleRow {
  task_id: TaskId;
  gt_pixels: number;
  gt_ratio: number;
  image_png: string;
  image_b64: string;
  gt_png: string;
  gt_b64: string;
}

export interface ModelTaskStatus {
  available: boolean;
  reason: string;
  config_path: string | null;
  checkpoint_sha256: string | null;
}

export interface ModelInfo {
  web_visible?: boolean;
  id: ModelId;
  name: string;
  category: string;
  owner: string;
  prompt_required: boolean;
  summary: string;
  tasks: Record<TaskId, ModelTaskStatus>;
}

export interface Metrics {
  empty_case?: "both_nonempty" | "both_empty" | "gt_only" | "pred_only";
  dice: number;
  iou: number;
  precision: number | null;
  recall: number | null;
  hd95: number | null;
}

export interface PixelStats {
  total_pixels: number;
  pred_pixels: number;
  pred_ratio: number;
  gt_pixels?: number;
  gt_ratio?: number;
  tp_pixels?: number;
  fp_pixels?: number;
  fn_pixels?: number;
}

export interface SegmentResult {
  implementation_model_id?: ModelId;
  run_id?: string;
  timestamp?: string;
  mask_png: string;
  gt_png: string | null;
  metrics: Metrics | null;
  stats?: PixelStats;
  task_id: TaskId;
  model_id: ModelId;
  model_name?: string;
  config_sha256: string | null;
  checkpoint_sha256: string | null;
  prompt_source: string;
  boxes: number[][];
  inference_ms: number;
  device: string | null;
  mock: boolean;
  available?: boolean;
  error?: string;
}

export interface BenchmarkRow {
  evidence_source?: string;
  experiment_id: string;
  kind: string;
  owner: string;
  model_id: string;
  task_id: TaskId;
  prompt_protocol: string;
  status: string;
  result_path: string;
  all_n_images: string;
  all_n_patients: string;
  all_hd95_coverage: string;
  all_dice: number | null;
  all_iou: number | null;
  all_precision: number | null;
  all_recall: number | null;
  all_hd95: number | null;
  gt_positive_dice: number | null;
  gt_positive_iou: number | null;
  gt_positive_precision: number | null;
  gt_positive_recall: number | null;
  gt_positive_hd95: number | null;
}

export interface BenchmarkResponse {
  total_planned: number;
  completed: number;
  pending: number;
  rows: BenchmarkRow[];
}
