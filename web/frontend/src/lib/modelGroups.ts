import type { ModelId, ModelInfo, TaskId } from "@/types";

export type RouteKey = "A" | "B" | "C";

export interface RouteMeta {
  key: RouteKey;
  title: string;
  subtitle: string;
  owner: string;
  pillClass: string;
  dotClass: string;
}

export const ROUTES: readonly RouteMeta[] = [
  {
    key: "A",
    title: "成员 A · 传统阈值方法",
    subtitle: "无权重形态学与局部统计方法，保留原版与 V2 改进版对照",
    owner: "成员 A",
    pillClass: "bg-amber-500/12 text-amber-800 border-amber-500/25",
    dotClass: "bg-amber-500",
  },
  {
    key: "B",
    title: "成员 B · 专用深度网络",
    subtitle: "四套独立训练的端到端全自动分割网络（CNN + Transformer）",
    owner: "成员 B",
    pillClass: "bg-brand-soft text-brand border-brand-line",
    dotClass: "bg-brand",
  },
  {
    key: "C",
    title: "成员 C · 基础模型与微调",
    subtitle: "冻结官方 MedSAM ViT-B 底座（原版框提示）与 Joint-LoRA + SegMoTE 无框 PEFT 微调",
    owner: "成员 C",
    pillClass: "bg-teal-500/12 text-teal-800 border-teal-500/25",
    dotClass: "bg-teal-600",
  },
];

export interface FamilySpec {
  id: string;
  route: RouteKey;
  title: string;
  role: string;
  memberIds: readonly ModelId[];
  versionLabels?: Partial<Record<ModelId, string>>;
}

export const MODEL_FAMILIES: readonly FamilySpec[] = [
  {
    id: "otsu_family",
    route: "A",
    title: "Otsu 全局阈值",
    role: "传统基线 → V2 改进",
    memberIds: ["otsu", "otsu_v2"],
    versionLabels: { otsu: "原版", otsu_v2: "V2 改进版" },
  },
  {
    id: "adaptive_family",
    route: "A",
    title: "自适应局部阈值",
    role: "传统基线 → V2 改进",
    memberIds: ["adaptive_threshold", "adaptive_threshold_v2"],
    versionLabels: { adaptive_threshold: "原版", adaptive_threshold_v2: "V2 改进版" },
  },
  {
    id: "unet_family",
    route: "B",
    title: "U-Net",
    role: "经典 CNN 基线",
    memberIds: ["unet"],
  },
  {
    id: "unetplusplus_family",
    route: "B",
    title: "U-Net++",
    role: "深监督与 HNM 改进",
    memberIds: ["unetplusplus"],
  },
  {
    id: "nnunet_family",
    route: "B",
    title: "nnU-Net 2D",
    role: "自适应 CNN 主推",
    memberIds: ["nnunet"],
  },
  {
    id: "segformer_family",
    route: "B",
    title: "SegFormer-B2",
    role: "视觉 Transformer",
    memberIds: ["segformer_b2"],
  },
  {
    id: "medsam_family",
    route: "C",
    title: "MedSAM",
    role: "原版框提示 → 无框微调",
    memberIds: ["medsam", "medsam_ft"],
    versionLabels: { medsam: "原版（框提示）", medsam_ft: "Joint-LoRA + SegMoTE" },
  },
];

/** Representative 8-model subset (omits raw unimproved traditional baselines for fast demos). */
export const REPRESENTATIVE_COMPARE_IDS: ReadonlySet<ModelId> = new Set<ModelId>([
  "otsu_v2",
  "adaptive_threshold_v2",
  "unet",
  "unetplusplus",
  "nnunet",
  "segformer_b2",
  "medsam",
  "medsam_ft",
]);

export interface ResolvedFamily {
  spec: FamilySpec;
  versions: {
    model: ModelInfo;
    versionLabel: string | null;
    readyTasks: number;
    totalTasks: number;
  }[];
  fullyReady: boolean;
}

export interface RouteGroup {
  route: RouteMeta;
  families: ResolvedFamily[];
  models: ModelInfo[];
}

export function routeKeyForModel(model: ModelInfo): RouteKey | null {
  if (model.owner === "成员 A") return "A";
  if (model.owner === "成员 B") return "B";
  if (model.owner === "成员 C") return "C";
  return null;
}

export function groupModelsByRoute(models: ModelInfo[]): RouteGroup[] {
  const real = models.filter((m) => m.id !== "mock");
  const byId = new Map(real.map((m) => [m.id, m]));
  const consumed = new Set<ModelId>();

  return ROUTES.map((route) => {
    const families: ResolvedFamily[] = [];
    const routeModels: ModelInfo[] = [];

    for (const spec of MODEL_FAMILIES) {
      if (spec.route !== route.key) continue;
      const versions = spec.memberIds
        .map((id) => byId.get(id))
        .filter((m): m is ModelInfo => Boolean(m))
        .map((model) => {
          consumed.add(model.id);
          routeModels.push(model);
          const taskEntries = Object.values(model.tasks);
          return {
            model,
            versionLabel: spec.versionLabels?.[model.id] ?? null,
            readyTasks: taskEntries.filter((t) => t.available).length,
            totalTasks: taskEntries.length,
          };
        });
      if (versions.length > 0) {
        families.push({
          spec,
          versions,
          fullyReady: versions.every((v) => v.totalTasks > 0 && v.readyTasks === v.totalTasks),
        });
      }
    }

    // Preserve any future models owned by this route that are not yet in MODEL_FAMILIES.
    for (const model of real) {
      if (consumed.has(model.id) || routeKeyForModel(model) !== route.key) continue;
      consumed.add(model.id);
      routeModels.push(model);
      const taskEntries = Object.values(model.tasks);
      families.push({
        spec: {
          id: model.id,
          route: route.key,
          title: model.name,
          role: model.category,
          memberIds: [model.id],
        },
        versions: [
          {
            model,
            versionLabel: null,
            readyTasks: taskEntries.filter((t) => t.available).length,
            totalTasks: taskEntries.length,
          },
        ],
        fullyReady: taskEntries.length > 0 && taskEntries.every((t) => t.available),
      });
    }

    return { route, families, models: routeModels };
  }).filter((group) => group.families.length > 0);
}

export type ComparePreset = "all" | "representative" | RouteKey;

export function selectPresetModelIds(
  readyModels: ModelInfo[],
  preset: ComparePreset,
  task?: TaskId,
): ModelId[] {
  const pool = task
    ? readyModels.filter((m) => m.tasks[task]?.available)
    : readyModels;
  if (preset === "all") return pool.map((m) => m.id);
  if (preset === "representative") {
    return pool.filter((m) => REPRESENTATIVE_COMPARE_IDS.has(m.id)).map((m) => m.id);
  }
  return pool.filter((m) => routeKeyForModel(m) === preset).map((m) => m.id);
}
