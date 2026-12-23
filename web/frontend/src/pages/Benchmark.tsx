import { useState } from "react";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import { Badge, Panel } from "@/components/ui/primitives";
import { MetricStrip } from "@/components/ui/MetricStrip";
import { fmtMetric } from "@/lib/utils";
import { ORACLE_LABEL, promptProtocolLabel } from "@/lib/promptProtocol";
import { useStudio } from "@/stores/useStudio";
import type { TaskId } from "@/types";

const TASK_META: Record<TaskId, { name: string; tag: string; note: string }> = {
  chase_db1: {
    name: "CHASE_DB1",
    tag: "眼底细血管",
    note: "全图树状细血管 · 8 张测试图（4 例，全阳性）",
  },
  duke_dme: {
    name: "Duke DME",
    tag: "OCT 积液",
    note: "视网膜局部积液 · 22 张测试切片（2 例）",
  },
  octa500_faz: {
    name: "OCTA-500 FAZ",
    tag: "中心凹无血管区",
    note: "中央单团块低反射区 · 50 例独立测试集（全阳性）",
  },
  ultrasound: {
    name: "Ultrasound",
    tag: "超声臂丛神经",
    note: "低对比度局部团块 · 813 帧测试集（含 488 帧阴性空图）",
  },
};

const taskIds: TaskId[] = ["chase_db1", "duke_dme", "octa500_faz", "ultrasound"];

const EXP_METHOD_LABELS: Record<string, string> = {
  "A-FAZ-001": "Otsu（FAZ 官方划分复跑）",
  "A-FAZ-002": "自适应阈值（FAZ 官方划分复跑）",
  "A-FAZ-003": "Otsu 增强版（FAZ）",
  "A-FAZ-004": "自适应阈值增强版（FAZ）",
  "A-FAZ-005": "传统 V3（FAZ 区域生长）",
  "A-EXP-001": "Otsu（基础版）",
  "A-EXP-002": "Otsu（基础版）",
  "A-EXP-003": "Otsu（基础版）",
  "A-EXP-004": "自适应阈值（基础版）",
  "A-EXP-005": "自适应阈值（基础版）",
  "A-EXP-006": "自适应阈值（基础版）",
  "A-EXP-007": "Otsu（V2 增强版）",
  "A-EXP-008": "Otsu（V2 增强版）",
  "A-EXP-009": "Otsu（V2 增强版）",
  "A-EXP-010": "自适应阈值（V2 增强版）",
  "A-EXP-011": "自适应阈值（V2 增强版）",
  "A-EXP-012": "自适应阈值（V2 增强版）",
  "C-EXP-001": "原版 MedSAM（2×2 四象限自动框）",
  "C-EXP-002": "原版 MedSAM（自动提示基线）",
  "C-EXP-003": "原版 MedSAM（位置先验粗框）",
  "C-EXP-004": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-005": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-006": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-007": "MedSAM + 解码器微调",
  "C-EXP-008": "MedSAM + 解码器微调",
  "C-EXP-009": "MedSAM + 解码器微调",
  "C-EXP-010": "原版 MedSAM + 学习式自动定位器",
  "C-EXP-011": "原版 MedSAM + 学习式自动定位器",
  "C-EXP-012": "MedSAM + Joint LoRA（第一轮）",
  "C-EXP-013": "MedSAM + Joint LoRA（第一轮）",
  "C-EXP-014": "MedSAM + Joint LoRA（第一轮）",
  "C-EXP-015": "MedSAM + 多尺度 Joint LoRA",
  "C-EXP-016": "MedSAM + 多尺度 Joint LoRA",
  "C-EXP-017": "MedSAM + 多尺度 Joint LoRA",
  "EXP-FAZ-005": "原版 MedSAM（自适应自动框）",
  "EXP-FAZ-002": "MedSAM + LoRA (r=4)",
  "EXP-FAZ-003": "MedSAM + Joint LoRA (r=8 + 解码器)",
  "EXP-FAZ-006": "原版 MedSAM（Oracle 0% 紧致框）",
  "EXP-SEGMOTE-CHASE": "MedSAM + Joint-LoRA + SegMoTE（无框主推）",
  "EXP-SEGMOTE-OCTA": "MedSAM + Joint-LoRA + SegMoTE（无框主推）",
  "EXP-SEGMOTE-DUKE": "MedSAM + Joint-LoRA + SegMoTE（无框全图）",
  "EXP-SEGMOTE-US": "MedSAM + Joint-LoRA + SegMoTE（无框主推）",
};

export function Benchmark() {
  const { benchmarks, models, task } = useStudio();
  const [selectedTask, setSelectedTask] = useState<TaskId>(task);
  const [viewMode, setViewMode] = useState<"auto" | "oracle">("auto");
  const [showPending, setShowPending] = useState(false);

  const rows = benchmarks?.rows ?? [];
  const passedRows = rows.filter((r) => r.status === "PASS");
  const pendingCount = rows.length - passedRows.length;

  const modelName = (id: string) => models.find((m) => m.id === id)?.name ?? id;
  const methodLabel = (expId: string, modelId: string) => EXP_METHOD_LABELS[expId] ?? modelName(modelId);

  // Per-task KPI summary (strictly All Dice on full test set, no Oracle mixed in)
  const taskKpis = taskIds.map((tid) => {
    const baseRow = passedRows.find((r) => r.task_id === tid && r.kind === "baseline" && r.model_id === "medsam" && r.prompt_protocol !== "oracle");
    const autoRows = passedRows.filter((r) => r.task_id === tid && r.prompt_protocol !== "oracle" && r.all_dice != null);
    const bestRow = autoRows.reduce<(typeof autoRows)[number] | null>(
      (best, cur) => (best == null || (cur.all_dice ?? -1) > (best.all_dice ?? -1) ? cur : best),
      null
    );
    const baseDice = baseRow?.all_dice ?? null;
    const bestDice = bestRow?.all_dice ?? null;
    const delta = baseDice != null && bestDice != null ? bestDice - baseDice : null;
    return { tid, baseDice, bestDice, delta, bestRow };
  });

  const focusedRows = passedRows
    .filter((r) =>
      r.task_id === selectedTask && (viewMode === "oracle" ? r.prompt_protocol === "oracle" : r.prompt_protocol !== "oracle")
    )
    .sort((a, b) => (b.all_dice ?? -1) - (a.all_dice ?? -1));

  const maxDistance = Math.max(
    1,
    ...passedRows
      .filter((r) => r.task_id === selectedTask && r.all_hd95 != null)
      .map((r) => Math.ceil(r.all_hd95!))
  );

  const registryVisible = showPending ? rows : passedRows;
  const meta = TASK_META[selectedTask];

  return (
    <main className="studio-page">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-4">
        <div>
          <h1 className="studio-page-title">实验分析</h1>
          <p className="mt-1.5 text-sm text-muted">
            点击下方任务卡片切换明细 · 所有主指标按完整测试集病例等权平均（All Dice）
          </p>
        </div>
        <span className="text-xs text-muted">
          已登记结果 <span className="font-mono font-medium text-ink">{passedRows.length}</span> 组 · 4 项医学影像任务
        </span>
      </header>

      {/* 4 Interactive Task KPI Cards (replaces both top tabs and redundant summary table) */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4" aria-label="四项任务核心指标">
        {taskKpis.map(({ tid, baseDice, bestDice, delta }) => {
          const active = tid === selectedTask;
          const info = TASK_META[tid];
          return (
            <button
              key={tid}
              type="button"
              aria-pressed={active}
              onClick={() => setSelectedTask(tid)}
              className={`group rounded-lg border p-4 text-left transition ${
                active
                  ? "border-brand bg-brand-soft/35 shadow-sm"
                  : "border-rule bg-panel hover:border-brand/50 hover:bg-panel/80"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-ink">{info.name}</span>
                <span className="rounded bg-app px-2 py-0.5 text-xs text-muted">{info.tag}</span>
              </div>
              <div className="mt-3 flex items-baseline justify-between gap-2">
                <div>
                  <div className="text-xs text-muted">最优自动方案 All Dice</div>
                  <div className="mt-0.5 font-mono text-2xl font-bold tracking-tight text-brand tabular">
                    {fmtMetric(bestDice)}
                  </div>
                </div>
                {delta != null && (
                  <span className="inline-flex items-center gap-0.5 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-xs font-semibold text-emerald-800">
                    <ArrowUpRight className="h-3.5 w-3.5" />+{delta.toFixed(4)}
                  </span>
                )}
              </div>
              <div className="mt-2.5 flex items-center justify-between border-t border-rule/70 pt-2 text-xs text-muted">
                <span>原版 MedSAM 基线</span>
                <span className="font-mono tabular">{fmtMetric(baseDice)}</span>
              </div>
            </button>
          );
        })}
      </section>

      {passedRows.some(r => r.owner === "A") && (
        <p className="text-xs text-muted">成员 A 原三任务的基础版与 V2 为交付摘要；FAZ 五种方法已按官方 140/10/50 划分重新选参并完成 50 例测试，结果分别标注来源。</p>
      )}

      {/* Focused Task Method Comparison */}
      <Panel className="overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-ink">
              {meta.name} · {viewMode === "auto" ? "全自动方案对比" : "Oracle 理想框上限参考"}
            </h2>
            <p className="mt-0.5 text-xs text-muted">{meta.note}</p>
          </div>
          <div className="flex items-center gap-1 rounded-md border border-rule bg-app p-0.5">
            <button
              type="button"
              aria-pressed={viewMode === "auto"}
              onClick={() => setViewMode("auto")}
              className="rounded px-3 py-1.5 text-xs text-muted transition hover:text-ink aria-pressed:bg-brand-soft aria-pressed:text-brand"
            >
              全自动方案
            </button>
            <button
              type="button"
              aria-pressed={viewMode === "oracle"}
              onClick={() => setViewMode("oracle")}
              className="rounded px-3 py-1.5 text-xs text-muted transition hover:text-ink aria-pressed:bg-amber-500/15 aria-pressed:text-amber-800"
            >
              Oracle 参考
            </button>
          </div>
        </div>

        {viewMode === "oracle" && (
          <div className="border-b border-rule bg-amber-500/5 px-5 py-2.5 text-xs text-amber-800">
            Oracle：{ORACLE_LABEL}。使用测试集真实标注计算目标外接框，仅在有前景目标的阳性子集（GT+）上评测，用于分析定位上限，不与全自动方案直接排名。
          </div>
        )}

        {focusedRows.length === 0 ? (
          <p className="p-5 text-sm text-muted">当前分组暂无已完成实验。</p>
        ) : (
          <div className="divide-y divide-rule">
            {focusedRows.map((r, idx) => {
              const isBest = idx === 0 && viewMode === "auto" && focusedRows.length > 1;
              const isBaseline = r.kind === "baseline";
              const showGtPos =
                selectedTask === "ultrasound" &&
                viewMode === "auto" &&
                r.gt_positive_dice != null &&
                Math.abs((r.gt_positive_dice ?? 0) - (r.all_dice ?? 0)) > 0.001;
              return (
                <article key={r.experiment_id} className={`benchmark-row ${isBest ? "bg-brand-soft/15" : ""}`}>
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 px-4 pt-3 text-xs text-muted">
                    <h3 className="text-sm font-semibold text-ink">{methodLabel(r.experiment_id, r.model_id)}</h3>
                    <Badge variant={r.prompt_protocol === "oracle" ? "warn" : "brand"}>
                      {promptProtocolLabel(r.prompt_protocol, { modelId: r.model_id, experimentId: r.experiment_id })}
                    </Badge>
                    {isBest && <Badge variant="pass">最优</Badge>}
                    {isBaseline && <Badge variant="neutral">基线</Badge>}
                    {r.owner === "A" && <Badge variant="neutral">{r.evidence_source === "local_full_test" ? "官方 50 例复跑" : "A 交付摘要"}</Badge>}
                    <span className="font-mono text-subtle">{r.experiment_id}</span>
                    {showGtPos && (
                      <span className="rounded bg-app px-2 py-0.5 font-mono text-xs text-muted">
                        GT 阳性子集 Dice {fmtMetric(r.gt_positive_dice)}
                      </span>
                    )}
                    <span className="sm:ml-auto">
                      {r.all_n_patients} 病例 · {r.all_n_images} 帧
                    </span>
                  </div>
                  <MetricStrip
                    values={{
                      dice: r.all_dice,
                      iou: r.all_iou,
                      precision: r.all_precision,
                      recall: r.all_recall,
                      hd95: r.all_hd95,
                    }}
                    distanceMax={maxDistance}
                  />
                </article>
              );
            })}
          </div>
        )}
      </Panel>

      {/* Collapsible Full Registry (clean by default, expandable for deep inspection) */}
      <details className="rounded-lg border border-rule bg-panel">
        <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-5 py-3.5 text-sm font-medium text-ink">
          <span>
            完整实验登记表
            <span className="ml-2 text-xs font-normal text-muted">
              （已完成 {passedRows.length} 组{pendingCount > 0 ? `，另有 ${pendingCount} 组待队友交付` : ""}）
            </span>
          </span>
          <ChevronDown className="h-4 w-4 text-muted" />
        </summary>
        <div className="border-t border-rule">
          {pendingCount > 0 && (
            <div className="flex justify-end border-b border-rule bg-app px-4 py-2">
              <button
                type="button"
                onClick={() => setShowPending((v) => !v)}
                className="rounded border border-rule bg-panel px-2.5 py-1 text-xs text-muted transition hover:text-ink"
              >
                {showPending ? "隐藏待交付占位" : `显示待交付占位（${pendingCount}）`}
              </button>
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="registry-table w-full text-left text-sm">
              <thead className="border-b border-rule bg-app text-xs text-muted">
                <tr>
                  <th className="px-4 py-2.5 font-medium">编号</th>
                  <th className="px-4 py-2.5 font-medium">任务</th>
                  <th className="px-4 py-2.5 font-medium">方法</th>
                  <th className="px-4 py-2.5 font-medium">协议</th>
                  <th className="px-4 py-2.5 font-medium">All Dice ↑</th>
                  <th className="px-4 py-2.5 font-medium">IoU ↑</th>
                  <th className="px-4 py-2.5 font-medium">Precision ↑</th>
                  <th className="px-4 py-2.5 font-medium">Recall ↑</th>
                  <th className="px-4 py-2.5 font-medium">HD95 ↓ (px)</th>
                  <th className="px-4 py-2.5 font-medium">GT+ Dice ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash whitespace-nowrap font-mono tabular">
                {registryVisible.map((r) => (
                  <tr key={r.experiment_id} className="hover:bg-app">
                    <td className="px-4 py-2.5 text-ink">{r.experiment_id}</td>
                    <td className="px-4 py-2.5 font-sans text-muted">
                      {TASK_META[r.task_id as TaskId]?.name ?? r.task_id}
                    </td>
                    <td className="px-4 py-2.5 font-sans font-medium text-ink">
                      {methodLabel(r.experiment_id, r.model_id)}
                    </td>
                    <td className="px-4 py-2.5 font-sans text-muted">
                      {promptProtocolLabel(r.prompt_protocol, { modelId: r.model_id, experimentId: r.experiment_id })}
                    </td>
                    <td className="px-4 py-2.5 font-semibold text-ink">{fmtMetric(r.all_dice)}</td>
                    <td className="px-4 py-2.5">{fmtMetric(r.all_iou)}</td>
                    <td className="px-4 py-2.5">{fmtMetric(r.all_precision)}</td>
                    <td className="px-4 py-2.5">{fmtMetric(r.all_recall)}</td>
                    <td className="px-4 py-2.5">{fmtMetric(r.all_hd95, 2)}</td>
                    <td className="px-4 py-2.5">{fmtMetric(r.gt_positive_dice)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </main>
  );
}
