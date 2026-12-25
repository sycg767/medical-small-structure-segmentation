import type { BenchmarkRow, TaskId } from "@/types";

export const BENCHMARK_TASKS: readonly TaskId[] = [
  "chase_db1",
  "duke_dme",
  "octa500_faz",
  "ultrasound",
];

export type RouteOwner = "A" | "B" | "C";
export type MatrixMetric = "dice" | "hd95" | "iou";

export interface MatrixMethodSpec {
  key: string;
  label: string;
  shortLabel: string;
  owner: RouteOwner;
  routeLabel: string;
  isBaseline: boolean;
  experiments: Record<TaskId, string>;
}

/**
 * Strictly unified 4-task deployed models (1-to-1 with MicroSeg Studio's 10 live models).
 * Never stitches different rounds or mixed prompt protocols into a single macro-average row.
 */
export const UNIFIED_DEPLOYED_METHODS: readonly MatrixMethodSpec[] = [
  {
    key: "nnunet",
    label: "nnU-Net 2D",
    shortLabel: "nnU-Net 2D",
    owner: "B",
    routeLabel: "专用网络",
    isBaseline: false,
    experiments: {
      chase_db1: "B-EXP-015",
      duke_dme: "B-EXP-016",
      octa500_faz: "B-EXP-055",
      ultrasound: "B-EXP-017",
    },
  },
  {
    key: "medsam_segmote",
    label: "MedSAM + Joint-LoRA + SegMoTE（无框微调）",
    shortLabel: "MedSAM + Joint-LoRA + SegMoTE",
    owner: "C",
    routeLabel: "基础模型微调",
    isBaseline: false,
    experiments: {
      chase_db1: "EXP-SEGMOTE-CHASE",
      duke_dme: "EXP-SEGMOTE-DUKE",
      octa500_faz: "EXP-SEGMOTE-OCTA",
      ultrasound: "EXP-SEGMOTE-US",
    },
  },
  {
    key: "segformer_b2",
    label: "SegFormer-B2",
    shortLabel: "SegFormer-B2",
    owner: "B",
    routeLabel: "专用网络",
    isBaseline: false,
    experiments: {
      chase_db1: "B-EXP-041",
      duke_dme: "B-EXP-042",
      octa500_faz: "B-EXP-057",
      ultrasound: "B-EXP-045",
    },
  },
  {
    key: "unet",
    label: "U-Net（基线）",
    shortLabel: "U-Net",
    owner: "B",
    routeLabel: "专用网络",
    isBaseline: true,
    experiments: {
      chase_db1: "B-EXP-001",
      duke_dme: "B-EXP-002",
      octa500_faz: "B-EXP-054",
      ultrasound: "B-EXP-003",
    },
  },
  {
    key: "unetplusplus",
    label: "U-Net++",
    shortLabel: "U-Net++",
    owner: "B",
    routeLabel: "专用网络",
    isBaseline: false,
    experiments: {
      chase_db1: "B-EXP-019",
      duke_dme: "B-EXP-020",
      octa500_faz: "B-EXP-056",
      ultrasound: "B-EXP-032",
    },
  },
  {
    key: "adaptive_v2",
    label: "自适应阈值 · V2 改进",
    shortLabel: "自适应阈值 · V2",
    owner: "A",
    routeLabel: "传统阈值",
    isBaseline: false,
    experiments: {
      chase_db1: "A-EXP-010",
      duke_dme: "A-EXP-011",
      octa500_faz: "A-FAZ-004",
      ultrasound: "A-EXP-012",
    },
  },
  {
    key: "medsam_native",
    label: "原版 MedSAM（冻结基线）",
    shortLabel: "原版 MedSAM",
    owner: "C",
    routeLabel: "基础模型原版",
    isBaseline: true,
    experiments: {
      chase_db1: "C-EXP-001",
      duke_dme: "C-EXP-002",
      octa500_faz: "EXP-FAZ-005",
      ultrasound: "C-EXP-003",
    },
  },
  {
    key: "otsu_v2",
    label: "Otsu · V2 改进",
    shortLabel: "Otsu · V2",
    owner: "A",
    routeLabel: "传统阈值",
    isBaseline: false,
    experiments: {
      chase_db1: "A-EXP-007",
      duke_dme: "A-EXP-008",
      octa500_faz: "A-FAZ-003",
      ultrasound: "A-EXP-009",
    },
  },
  {
    key: "adaptive_orig",
    label: "自适应阈值 · 原版",
    shortLabel: "自适应阈值 · 原版",
    owner: "A",
    routeLabel: "传统阈值",
    isBaseline: true,
    experiments: {
      chase_db1: "A-EXP-004",
      duke_dme: "A-EXP-005",
      octa500_faz: "A-FAZ-002",
      ultrasound: "A-EXP-006",
    },
  },
  {
    key: "otsu_orig",
    label: "Otsu · 原版",
    shortLabel: "Otsu · 原版",
    owner: "A",
    routeLabel: "传统阈值",
    isBaseline: true,
    experiments: {
      chase_db1: "A-EXP-001",
      duke_dme: "A-EXP-002",
      octa500_faz: "A-FAZ-001",
      ultrasound: "A-EXP-003",
    },
  },
];

/**
 * Task-specific high-interest automatic variants shown in single-task representative leaderboards
 * (kept separate from the unified 4-task deployed matrix so cross-task averages stay strictly fair).
 */
export const TASK_SPECIALIST_IDS: ReadonlySet<string> = new Set([
  "C-EXP-013", // Duke DME Joint LoRA (external learned box)
  "C-EXP-015", // CHASE_DB1 Multi-scale Joint LoRA
  "EXP-FAZ-003", // OCTA FAZ Joint LoRA r=8
  "C-EXP-017", // Ultrasound Multi-scale Joint LoRA
  "A-FAZ-005", // OCTA FAZ traditional V3 region-growing
]);

/** Representative experiments shown in single-task leaderboard default view (omits raw A baselines). */
export const REPRESENTATIVE_EXP_IDS: ReadonlySet<string> = new Set([
  ...UNIFIED_DEPLOYED_METHODS.filter(
    (m) => m.key !== "otsu_orig" && m.key !== "adaptive_orig",
  ).flatMap((m) => Object.values(m.experiments)),
  ...TASK_SPECIALIST_IDS,
]);

export interface TaskOverview {
  taskId: TaskId;
  winner: BenchmarkRow | null;
  medsamBaseline: BenchmarkRow | null;
  routes: Record<RouteOwner, BenchmarkRow | null>;
}

export function isAutoPassRow(row: BenchmarkRow): boolean {
  return row.status === "PASS" && row.prompt_protocol !== "oracle" && row.all_dice != null;
}

export function bestByDice(rows: BenchmarkRow[]): BenchmarkRow | null {
  let best: BenchmarkRow | null = null;
  for (const row of rows) {
    if (row.all_dice == null) continue;
    if (best == null || row.all_dice > (best.all_dice ?? -1)) {
      best = row;
    }
  }
  return best;
}

export function buildTaskOverviews(rows: BenchmarkRow[]): TaskOverview[] {
  const autoRows = rows.filter(isAutoPassRow);
  return BENCHMARK_TASKS.map((taskId) => {
    const taskRows = autoRows.filter((r) => r.task_id === taskId);
    const medsamBaseline =
      taskRows.find((r) => r.kind === "baseline" && r.model_id === "medsam") ?? null;
    const routes: Record<RouteOwner, BenchmarkRow | null> = {
      A: bestByDice(taskRows.filter((r) => r.owner === "A")),
      B: bestByDice(taskRows.filter((r) => r.owner === "B")),
      C: bestByDice(taskRows.filter((r) => r.owner === "C")),
    };
    return {
      taskId,
      winner: bestByDice(taskRows),
      medsamBaseline,
      routes,
    };
  });
}

export function metricValue(row: BenchmarkRow | null, metric: MatrixMetric): number | null {
  if (!row) return null;
  if (metric === "hd95") return row.all_hd95;
  if (metric === "iou") return row.all_iou;
  return row.all_dice;
}

export interface CrossTaskMatrixRow {
  spec: MatrixMethodSpec;
  cells: Record<TaskId, BenchmarkRow | null>;
  meanValue: number | null;
  completedTasks: number;
}

export function buildCrossTaskMatrix(
  rows: BenchmarkRow[],
  metric: MatrixMetric = "dice",
): CrossTaskMatrixRow[] {
  const byId = new Map<string, BenchmarkRow>();
  for (const row of rows) {
    if (row.status === "PASS") byId.set(row.experiment_id, row);
  }
  const matrix = UNIFIED_DEPLOYED_METHODS.map((spec) => {
    const cells = {} as Record<TaskId, BenchmarkRow | null>;
    let sum = 0;
    let count = 0;
    for (const tid of BENCHMARK_TASKS) {
      const match = byId.get(spec.experiments[tid]) ?? null;
      cells[tid] = match;
      const val = metricValue(match, metric);
      if (val != null) {
        sum += val;
        count += 1;
      }
    }
    return {
      spec,
      cells,
      meanValue: count > 0 ? sum / count : null,
      completedTasks: count,
    };
  });
  return matrix.sort((a, b) => {
    if (a.meanValue == null && b.meanValue == null) return 0;
    if (a.meanValue == null) return 1;
    if (b.meanValue == null) return -1;
    return metric === "hd95" ? a.meanValue - b.meanValue : b.meanValue - a.meanValue;
  });
}

export interface RouteEvolutionPoint {
  owner: RouteOwner;
  routeName: string;
  baselineLabel: string;
  improvedLabel: string;
  baselineMean: number;
  improvedMean: number;
  delta: number;
  maxTaskGainTask: TaskId | null;
  maxTaskGain: number;
}

const ROUTE_EVOLUTION_PAIRS: readonly {
  owner: RouteOwner;
  routeName: string;
  baselineKey: string;
  improvedKey: string;
}[] = [
  {
    owner: "A",
    routeName: "传统阈值",
    baselineKey: "adaptive_orig",
    improvedKey: "adaptive_v2",
  },
  {
    owner: "B",
    routeName: "专用深度网络",
    baselineKey: "unet",
    improvedKey: "nnunet",
  },
  {
    owner: "C",
    routeName: "基础模型微调",
    baselineKey: "medsam_native",
    improvedKey: "medsam_segmote",
  },
];

export function buildRouteEvolution(rows: BenchmarkRow[]): RouteEvolutionPoint[] {
  const matrix = buildCrossTaskMatrix(rows, "dice");
  const byKey = new Map(matrix.map((m) => [m.spec.key, m]));
  return ROUTE_EVOLUTION_PAIRS.map((pair) => {
    const base = byKey.get(pair.baselineKey);
    const imp = byKey.get(pair.improvedKey);
    const baselineMean = base?.meanValue ?? 0;
    const improvedMean = imp?.meanValue ?? 0;
    let maxTaskGainTask: TaskId | null = null;
    let maxTaskGain = -Infinity;
    for (const tid of BENCHMARK_TASKS) {
      const bv = base?.cells[tid]?.all_dice;
      const iv = imp?.cells[tid]?.all_dice;
      if (bv != null && iv != null && iv - bv > maxTaskGain) {
        maxTaskGain = iv - bv;
        maxTaskGainTask = tid;
      }
    }
    return {
      owner: pair.owner,
      routeName: pair.routeName,
      baselineLabel: base?.spec.shortLabel ?? pair.baselineKey,
      improvedLabel: imp?.spec.shortLabel ?? pair.improvedKey,
      baselineMean,
      improvedMean,
      delta: improvedMean - baselineMean,
      maxTaskGainTask,
      maxTaskGain: Number.isFinite(maxTaskGain) ? maxTaskGain : 0,
    };
  });
}

export function selectTaskRows(
  rows: BenchmarkRow[],
  taskId: TaskId,
  scope: "representative" | "all" | "oracle",
  ownerFilter: "ALL" | RouteOwner,
): BenchmarkRow[] {
  const passed = rows.filter((r) => r.status === "PASS" && r.task_id === taskId);
  const byScope = passed.filter((r) => {
    if (scope === "oracle") return r.prompt_protocol === "oracle";
    if (r.prompt_protocol === "oracle") return false;
    if (scope === "representative") return REPRESENTATIVE_EXP_IDS.has(r.experiment_id);
    return true;
  });
  const byOwner =
    ownerFilter === "ALL" ? byScope : byScope.filter((r) => r.owner === ownerFilter);
  return byOwner.sort((a, b) => (b.all_dice ?? -1) - (a.all_dice ?? -1));
}
