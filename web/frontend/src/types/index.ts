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

export interface AblationComponentRow {
  id: string;
  group: "progressive" | "leave_one_out" | "full";
  label: string;
  lora: boolean;
  ppt: boolean;
  early_vit: boolean;
  mote: boolean;
  trainable_params: number | null;
  infer_ms: number | null;
  chase_dice: number | null;
  chase_iou: number | null;
  chase_hd95: number | null;
  drive_dice: number | null;
  drive_dice_std: number | null;
  drive_iou: number | null;
  drive_hd95: number | null;
}

export interface GatingMetricsSnapshot {
  all_dice: number | null;
  gt_pos_dice: number | null;
  all_iou: number | null;
  all_precision: number | null;
  all_recall: number | null;
  all_hd95: number | null;
  n_negative_false_positives: number;
  n_complete_misses: number;
}

export interface UltrasoundAblationRow {
  id: string;
  label: string;
  lora: boolean;
  ppt: boolean;
  early_vit: boolean;
  mote: boolean;
  is_full: boolean;
  trainable_params: number | null;
  infer_ms: number | null;
  gate_desc: string;
  raw: GatingMetricsSnapshot;
  gated: GatingMetricsSnapshot;
  routing_by_gt?: {
    all: { n_images: number; top1_counts: number[]; top1_frac: number[]; routing_entropy_bits: number };
    gt_positive: { n_images: number; top1_counts: number[]; top1_frac: number[]; routing_entropy_bits: number };
    gt_negative: { n_images: number; top1_counts: number[]; top1_frac: number[]; routing_entropy_bits: number };
  };
}

export interface AblationGatingRow {
  task_id: string;
  task_label: string;
  gate_desc: string;
  mean_infer_ms: number | null;
  without_gate: GatingMetricsSnapshot;
  with_gate: GatingMetricsSnapshot;
}

export interface GeneralizationRow {
  id: string;
  stage: string;
  prompt: string;
  source_chase_dice: number | null;
  drive_dice: number | null;
  drive_dice_std: number | null;
  drive_iou: number | null;
  drive_precision: number | null;
  drive_recall: number | null;
  drive_hd95: number | null;
  retention_pct: number | null;
  infer_ms: number | null;
  highlight: boolean;
}

export interface SensitivityRow {
  factor: string;
  id: string;
  setting: string;
  is_default: boolean;
  trainable_params: number | null;
  infer_ms: number | null;
  chase_dice: number | null;
  chase_hd95: number | null;
  drive_dice: number | null;
  drive_dice_std: number | null;
  drive_hd95: number | null;
}

export interface MultimodalVariantRow {
  id: string;
  label: string;
  use_segmote_head?: boolean;
  use_mote: boolean;
  balance_coef: number;
  is_full: boolean;
  trainable_params: number | null;
  best_epoch: number | null;
  chase_dice: number | null;
  duke_raw: number | null;
  duke_gated: number | null;
  faz_dice: number | null;
  us_raw: number | null;
  us_gated: number | null;
  us_gt_pos: number | null;
  drive_dice: number | null;
  macro4_raw: number | null;
  macro4_gated: number | null;
  mean_entropy_bits: number | null;
  active_experts?: number | null;
  routing_by_task?: Record<string, number[]>;
}

export interface RoutingMatrixRow {
  task_id: string;
  label: string;
  counts: number[];
  percents: number[];
  dominant: string;
  entropy_bits: number;
}

export interface FazAblationRow {
  id: string;
  label: string;
  lora: boolean;
  decoder: boolean;
  bce: boolean;
  dice_loss: boolean;
  trainable_params: number | null;
  infer_ms: number | null;
  dice: number | null;
  dice_std: number | null;
  iou: number | null;
  hd95: number | null;
}

export interface FazPairedStat {
  comparison: string;
  dice_mean_diff: number;
  dice_ci95_lo: number;
  dice_ci95_hi: number;
  hd95_mean_diff: number | null;
  win_lose_tie: string;
  p_holm: number | null;
}

export interface MedSAMAblationData {
  component_rows: AblationComponentRow[];
  ultrasound_ablation?: UltrasoundAblationRow[];
  gating_rows: AblationGatingRow[];
  generalization: {
    source_dataset: string;
    target_dataset: string;
    human_2nd_observer: {
      dice: number | null;
      dice_std: number | null;
      iou: number | null;
      precision: number | null;
      recall: number | null;
      hd95: number | null;
    } | null;
    rows: GeneralizationRow[];
  };
  sensitivity_rows: SensitivityRow[];
  multimodal: {
    variants: MultimodalVariantRow[];
    routing_matrix: RoutingMatrixRow[];
    routing_matrix_bal001?: RoutingMatrixRow[];
  };
  faz_ablation: {
    n_cases: number;
    threshold: number;
    rows: FazAblationRow[];
    paired_stats: FazPairedStat[];
  };
}

export interface BenchmarkResponse {
  total_planned: number;
  completed: number;
  pending: number;
  rows: BenchmarkRow[];
  medsam_ablation?: MedSAMAblationData;
}
