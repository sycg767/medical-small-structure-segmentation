import { useMemo } from "react";
import { Award, ChevronDown, TrendingUp } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Panel } from "@/components/ui/primitives";
import { MedSAMAblationSection } from "@/components/benchmark/MedSAMAblationSection";
import { fmtMetric } from "@/lib/utils";
import { ORACLE_LABEL, promptProtocolLabel } from "@/lib/promptProtocol";
import {
  BENCHMARK_TASKS,
  buildCrossTaskMatrix,
  buildRouteEvolution,
  buildTaskOverviews,
  metricValue,
  selectTaskRows,
  type MatrixMetric,
  type RouteOwner,
} from "@/lib/benchmarkSummary";
import { useStudio } from "@/stores/useStudio";
import type { BenchmarkRow, TaskId } from "@/types";

const TASK_META: Record<
  TaskId,
  { name: string; shortName: string; tag: string; note: string; takeaway: string }
> = {
  chase_db1: {
    name: "CHASE_DB1",
    shortName: "CHASE_DB1",
    tag: "眼底细血管",
    note: "全图树状细血管 · 8 张测试图（4 例，全阳性）",
    takeaway:
      "细长树状拓扑对局部高分辨率卷积特征敏感：nnU-Net 2D（Dice 0.8124，HD95 15.90 px）边界显著领先；原版 MedSAM 自动框仅 0.1552，经 Joint-LoRA + SegMoTE 无框微调后跃升至 0.7555（+0.6003）。",
  },
  duke_dme: {
    name: "Duke DME",
    shortName: "Duke DME",
    tag: "OCT 积液",
    note: "视网膜局部积液 · 22 张测试切片（2 例，含 6 帧阴性）",
    takeaway:
      "弱边界囊腔积液上，局部裁块精修的 MedSAM + Joint-LoRA 达 0.6544；在无外部框全自动模型中，SegFormer-B2（0.6418）与 nnU-Net 2D（0.6105，HD95 78.06 px）领先；传统阈值受 OCT 散斑干扰严重（≤0.0282）。",
  },
  octa500_faz: {
    name: "OCTA-500 FAZ",
    shortName: "OCTA FAZ",
    tag: "中心凹无血管区",
    note: "中央单团块低反射区 · 50 例独立测试集（官方 140/10/50 划分）",
    takeaway:
      "三通道投影对比度高、形态规整，三条路线全部突破 0.90：nnU-Net 2D 达 0.9800（HD95 4.04 px）居首，MedSAM + Joint-LoRA + SegMoTE 无框微调达 0.9746，传统 V3 区域生长（仅 FAZ 专项）亦达 0.9214。",
  },
  ultrasound: {
    name: "Ultrasound",
    shortName: "Ultrasound",
    tag: "超声臂丛神经",
    note: "低对比度局部团块 · 813 帧测试集（含 488 帧阴性空图，7 例）",
    takeaway:
      "60% 测试帧为阴性空图，误报会直接拉低 All Dice：MedSAM + Joint-LoRA + SegMoTE 凭验证集门控取得 0.6901（HD95 25.84 px），较专用网络最高 U-Net（0.5410）高出 +0.1491；可对照 GT+ Dice 权衡漏检与误报。",
  },
};

const EXP_METHOD_LABELS: Record<string, string> = {
  "A-FAZ-001": "Otsu · 原版",
  "A-FAZ-002": "自适应阈值 · 原版",
  "A-FAZ-003": "Otsu · V2 改进",
  "A-FAZ-004": "自适应阈值 · V2 改进",
  "A-FAZ-005": "传统 V3（FAZ 区域生长专项）",
  "A-EXP-001": "Otsu · 原版",
  "A-EXP-002": "Otsu · 原版",
  "A-EXP-003": "Otsu · 原版",
  "A-EXP-004": "自适应阈值 · 原版",
  "A-EXP-005": "自适应阈值 · 原版",
  "A-EXP-006": "自适应阈值 · 原版",
  "A-EXP-007": "Otsu · V2 改进",
  "A-EXP-008": "Otsu · V2 改进",
  "A-EXP-009": "Otsu · V2 改进",
  "A-EXP-010": "自适应阈值 · V2 改进",
  "A-EXP-011": "自适应阈值 · V2 改进",
  "A-EXP-012": "自适应阈值 · V2 改进",
  "B-EXP-001": "U-Net",
  "B-EXP-002": "U-Net",
  "B-EXP-003": "U-Net",
  "B-EXP-054": "U-Net",
  "B-EXP-015": "nnU-Net 2D",
  "B-EXP-016": "nnU-Net 2D",
  "B-EXP-017": "nnU-Net 2D",
  "B-EXP-055": "nnU-Net 2D",
  "B-EXP-019": "U-Net++",
  "B-EXP-020": "U-Net++",
  "B-EXP-032": "U-Net++（深监督 + HNM + 面积过滤）",
  "B-EXP-056": "U-Net++",
  "B-EXP-041": "SegFormer-B2",
  "B-EXP-042": "SegFormer-B2",
  "B-EXP-045": "SegFormer-B2（阴性加权 + HNM）",
  "B-EXP-057": "SegFormer-B2",
  "C-EXP-001": "原版 MedSAM（自动框基线）",
  "C-EXP-002": "原版 MedSAM（自动框基线）",
  "C-EXP-003": "原版 MedSAM（自动框基线）",
  "C-EXP-004": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-005": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-006": "原版 MedSAM（Oracle 理想框）",
  "C-EXP-007": "MedSAM + 解码器微调",
  "C-EXP-008": "MedSAM + 解码器微调",
  "C-EXP-009": "MedSAM + 解码器微调",
  "C-EXP-010": "原版 MedSAM + 学习式定位器",
  "C-EXP-011": "原版 MedSAM + 学习式定位器",
  "C-EXP-012": "MedSAM + Joint-LoRA（第一轮）",
  "C-EXP-013": "MedSAM + Joint-LoRA（局部裁块精修）",
  "C-EXP-014": "MedSAM + Joint-LoRA（第一轮）",
  "C-EXP-015": "MedSAM + 多尺度 Joint-LoRA",
  "C-EXP-016": "MedSAM + 多尺度 Joint-LoRA",
  "C-EXP-017": "MedSAM + 多尺度 Joint-LoRA",
  "EXP-FAZ-005": "原版 MedSAM（自适应自动框）",
  "EXP-FAZ-002": "MedSAM + LoRA (r=4)",
  "EXP-FAZ-003": "MedSAM + Joint-LoRA (r=8)",
  "EXP-FAZ-006": "原版 MedSAM（Oracle 理想框）",
  "EXP-SEGMOTE-CHASE": "MedSAM + Joint-LoRA + SegMoTE",
  "EXP-SEGMOTE-OCTA": "MedSAM + Joint-LoRA + SegMoTE",
  "EXP-SEGMOTE-DUKE": "MedSAM + Joint-LoRA + SegMoTE",
  "EXP-SEGMOTE-US": "MedSAM + Joint-LoRA + SegMoTE",
};

const ROUTE_STYLE: Record<
  RouteOwner,
  { route: string; winBadge: string; pillClass: string; barClass: string }
> = {
  A: {
    route: "传统阈值",
    winBadge: "传统方法最优",
    pillClass: "bg-amber-500/12 text-amber-800 border-amber-500/25",
    barClass: "bg-amber-500",
  },
  B: {
    route: "专用网络",
    winBadge: "专用网络最优",
    pillClass: "bg-brand-soft text-brand border-brand-line",
    barClass: "bg-brand",
  },
  C: {
    route: "基础模型微调",
    winBadge: "基础模型微调最优",
    pillClass: "bg-teal-500/12 text-teal-800 border-teal-500/25",
    barClass: "bg-teal-600",
  },
};

const METRIC_META: Record<MatrixMetric, { label: string; digits: number; unit: string; hint: string }> = {
  dice: { label: "All Dice ↑", digits: 4, unit: "", hint: "越高越好，蓝底框为该任务最佳" },
  hd95: { label: "HD95 ↓ (px)", digits: 2, unit: "px", hint: "边界误差越低越好，蓝底框为该任务最精细边界" },
  iou: { label: "IoU ↑", digits: 4, unit: "", hint: "交并比越高越好，蓝底框为该任务最佳" },
};

function RoutePill({ owner, isBaseline = false }: { owner: string; isBaseline?: boolean }) {
  const info = ROUTE_STYLE[owner as RouteOwner];
  if (!info) return <Badge variant="neutral">{owner}</Badge>;
  if (owner === "C" && isBaseline) {
    return (
      <span className="inline-flex shrink-0 items-center rounded border border-slate-300 bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-slate-700">
        基础模型原版 · C
      </span>
    );
  }
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded border px-1.5 py-0.5 text-xs font-medium ${info.pillClass}`}
    >
      {info.route} · {owner}
    </span>
  );
}

export function Benchmark() {
  const { benchmarks, models, benchmarkView, setBenchmarkView } = useStudio();
  const { task: selectedTask, metric: matrixMetric, chart: chartMode, scope, owner: ownerFilter } = benchmarkView;
  const setSelectedTask = (task: TaskId) => setBenchmarkView({ task });
  const setMatrixMetric = (metric: MatrixMetric) => setBenchmarkView({ metric });
  const setChartMode = (chart: "evolution" | "per_task") => setBenchmarkView({ chart });
  const setScope = (scope: "representative" | "all" | "oracle") => setBenchmarkView({ scope });
  const setOwnerFilter = (owner: "ALL" | RouteOwner) => setBenchmarkView({ owner });

  const rows = benchmarks?.rows ?? [];
  const passedRows = useMemo(() => rows.filter((r) => r.status === "PASS"), [rows]);

  const modelName = (id: string) => models.find((m) => m.id === id)?.name ?? id;
  const methodLabel = (r: BenchmarkRow) =>
    EXP_METHOD_LABELS[r.experiment_id] ?? modelName(r.model_id);

  const overviews = useMemo(() => buildTaskOverviews(passedRows), [passedRows]);
  const matrixRows = useMemo(
    () => buildCrossTaskMatrix(passedRows, matrixMetric),
    [passedRows, matrixMetric],
  );
  const evolution = useMemo(() => buildRouteEvolution(passedRows), [passedRows]);

  const columnBest = useMemo(() => {
    const out = {} as Record<TaskId, number | null>;
    for (const tid of BENCHMARK_TASKS) {
      const vals = matrixRows
        .map((m) => metricValue(m.cells[tid], matrixMetric))
        .filter((v): v is number => v != null);
      if (!vals.length) {
        out[tid] = null;
      } else {
        out[tid] = matrixMetric === "hd95" ? Math.min(...vals) : Math.max(...vals);
      }
    }
    return out;
  }, [matrixRows, matrixMetric]);

  const evolutionChartData = useMemo(
    () =>
      evolution.map((e) => ({
        name: e.routeName,
        baseline: Number(e.baselineMean.toFixed(4)),
        improved: Number(e.improvedMean.toFixed(4)),
        baselineLabel: e.baselineLabel,
        improvedLabel: e.improvedLabel,
        delta: e.delta,
      })),
    [evolution],
  );

  const perTaskChartData = useMemo(
    () =>
      overviews.map((ov) => ({
        taskId: ov.taskId,
        name: TASK_META[ov.taskId].shortName,
        routeA: ov.routes.A?.all_dice != null ? Number(ov.routes.A.all_dice.toFixed(4)) : 0,
        routeB: ov.routes.B?.all_dice != null ? Number(ov.routes.B.all_dice.toFixed(4)) : 0,
        routeC: ov.routes.C?.all_dice != null ? Number(ov.routes.C.all_dice.toFixed(4)) : 0,
        labelA: ov.winner?.owner === "A" ? fmtMetric(ov.winner.all_dice) : "",
        labelB: ov.winner?.owner === "B" ? fmtMetric(ov.winner.all_dice) : "",
        labelC: ov.winner?.owner === "C" ? fmtMetric(ov.winner.all_dice) : "",
      })),
    [overviews],
  );

  const focusedRows = useMemo(
    () => selectTaskRows(passedRows, selectedTask, scope, ownerFilter),
    [passedRows, selectedTask, scope, ownerFilter],
  );
  const taskRepCount = useMemo(
    () => selectTaskRows(passedRows, selectedTask, "representative", "ALL").length,
    [passedRows, selectedTask],
  );
  const taskAllCount = useMemo(
    () => selectTaskRows(passedRows, selectedTask, "all", "ALL").length,
    [passedRows, selectedTask],
  );
  const taskOracleCount = useMemo(
    () => selectTaskRows(passedRows, selectedTask, "oracle", "ALL").length,
    [passedRows, selectedTask],
  );

  const taskOverview = overviews.find((o) => o.taskId === selectedTask);
  const meta = TASK_META[selectedTask];
  const metricInfo = METRIC_META[matrixMetric];
  const showGtPositiveCol = selectedTask === "ultrasound" || selectedTask === "duke_dme";
  const maxDiceInView = Math.max(0.01, ...focusedRows.map((r) => r.all_dice ?? 0));

  return (
    <main className="benchmark-page">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[28px]">实验分析与方法评测</h1>
          <p className="mt-2 text-sm text-muted">
            四项冻结测试集 · 病例等权平均 · 传统阈值、专用网络与基础模型微调
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
          <Badge variant="pass">已核验 {passedRows.length} 组实验</Badge>
          <span>Oracle 单独展示</span>
        </div>
      </header>

      {/* Task-specific winners include specialist experiments; the matrix below does not. */}
      <section aria-labelledby="task-overview-title" className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 id="task-overview-title" className="text-lg font-semibold text-ink">各任务独立最优</h2>
            <p className="mt-1 text-sm text-muted">包含任务专项方案，以 All Dice 排序；Oracle 不参与。各任务最优可来自不同模型。</p>
          </div>
          <span className="text-xs text-subtle">选择任务，查看下方实验明细</span>
        </div>
        <section
          className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
          aria-label="四项任务最优方案概览"
        >
          {overviews.map((ov) => {
            const active = ov.taskId === selectedTask;
            const info = TASK_META[ov.taskId];
            const winner = ov.winner;
            const winRoute = winner ? ROUTE_STYLE[winner.owner as RouteOwner] : null;
            return (
              <button
                key={ov.taskId}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedTask(ov.taskId)}
                className={`benchmark-task-card group min-w-0 rounded-xl border p-4 text-left transition ${
                  active
                    ? "border-brand bg-brand-soft/35 ring-1 ring-inset ring-brand-line"
                    : "border-rule bg-panel hover:border-brand/50"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <span className="text-base font-semibold text-ink">{info.name}</span>
                    <span className="mt-1 block text-xs text-muted">
                      {info.tag}
                    </span>
                  </div>
                  {winRoute && (
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[12px] font-semibold ${winRoute.pillClass}`}
                    >
                      {winRoute.winBadge}
                    </span>
                  )}
                </div>

                <div className="mt-4 flex items-baseline gap-2.5">
                  <span className="font-mono text-[32px] font-bold leading-none tracking-tight text-brand tabular">
                    {fmtMetric(winner?.all_dice)}
                  </span>
                  <span className="text-xs text-muted">All Dice ↑</span>
                </div>
                <span
                  className="mt-2 block min-h-12 text-sm font-medium leading-6 text-ink"
                  title={winner ? methodLabel(winner) : ""}
                >
                  {winner ? methodLabel(winner) : "—"}
                </span>

                <div className="benchmark-card-routes">
                  {([['A', '传统'], ['B', '专用'], ['C', '微调']] as const).map(([owner, label]) => (
                    <span key={owner}>
                      <span className="text-xs text-muted">{label}</span>
                      <span className="font-mono text-sm text-ink tabular">{fmtMetric(ov.routes[owner]?.all_dice)}</span>
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </section>
      </section>

      {/* Zone 2: Left = Baseline->Improved Gain Chart (zero duplication) | Right = Unified 10-Model Matrix with Dice/HD95/IoU toggle */}
      <section className="benchmark-comparison" aria-label="路线改进增益与统一模型总表">
        {/* Left Panel */}
        <Panel className="benchmark-routes min-w-0 p-5">
          <div className="mb-2.5 flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-lg font-semibold text-ink">
                <TrendingUp className="h-4 w-4 text-brand" />
                {chartMode === "evolution"
                  ? "技术路线 · 基线与改进"
                  : "技术路线 · 各任务最优表现"}
              </h2>
              <p className="mt-0.5 text-xs text-muted">
                {chartMode === "evolution"
                  ? "量化各路线核心改进相对同路线基线的四任务宏平均收益"
                  : "含任务专项方案；标注各任务最高 All Dice，点击柱组查看明细"}
              </p>
            </div>
            <div className="benchmark-switch" role="group" aria-label="图表视图">
              <button
                type="button"
                aria-pressed={chartMode === "per_task"}
                onClick={() => setChartMode("per_task")}
                className="rounded px-2 py-0.5 text-muted aria-pressed:bg-brand-soft aria-pressed:font-medium aria-pressed:text-brand"
              >
                分任务柱图
              </button>
              <button
                type="button"
                aria-pressed={chartMode === "evolution"}
                onClick={() => setChartMode("evolution")}
                className="rounded px-2 py-0.5 text-muted aria-pressed:bg-brand-soft aria-pressed:font-medium aria-pressed:text-brand"
              >
                改进增益
              </button>
            </div>
          </div>

          {chartMode === "evolution" ? (
            <>
              <div className="mb-1.5 flex flex-wrap items-center gap-4 text-xs text-muted">
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-[#94a3b8]" />路线基线（四任务均分）
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-[#245fa8]" />统一改进主推（四任务均分）
                </span>
              </div>

              <div className="benchmark-chart w-full min-w-0">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={evolutionChartData}
                    margin={{ top: 28, right: 8, left: -18, bottom: 0 }}
                    barGap={6}
                    barCategoryGap="28%"
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 12, fill: "#334155" }}
                      axisLine={{ stroke: "#cbd5e1" }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 1]}
                      ticks={[0, 0.25, 0.5, 0.75, 1]}
                      tick={{ fontSize: 12, fill: "#64748b" }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: "#eef4fb" }}
                      contentStyle={{
                        borderRadius: 8,
                        border: "1px solid #cbd5e1",
                        fontSize: 14,
                        background: "#ffffff",
                      }}
                      formatter={(value: number, name: string) => [value.toFixed(4), name]}
                    />
                    <Bar isAnimationActive={false} maxBarSize={36} dataKey="baseline" name="路线基线" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                    <Bar isAnimationActive={false} maxBarSize={36} dataKey="improved" name="改进主推" fill="#245fa8" radius={[4, 4, 0, 0]}>
                      <LabelList dataKey="improved" position="top" fill="#182b43" fontSize={13} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Concise data-driven gain cards for all 3 routes */}
              <div className="mt-2.5 space-y-1.5 border-t border-rule pt-2.5 text-xs">
                {evolution.map((e) => (
                  <div
                    key={e.owner}
                    className="flex flex-wrap items-center justify-between gap-2 rounded bg-app px-2.5 py-1.5"
                  >
                    <div className="min-w-0">
                      <span className="font-semibold text-ink">{e.routeName}</span>
                      <span className="ml-1.5 text-xs text-muted">
                        {e.baselineLabel} → {e.improvedLabel}
                      </span>
                    </div>
                    <div className="shrink-0 font-mono text-xs tabular">
                      <span className="font-semibold text-emerald-700">
                        +{e.delta.toFixed(4)}
                      </span>
                      {e.maxTaskGainTask && (
                        <span className="ml-2 text-xs text-subtle">
                          峰值 {TASK_META[e.maxTaskGainTask].shortName} +{e.maxTaskGain.toFixed(2)}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <>
              <div className="mb-1.5 flex flex-wrap items-center gap-3 text-xs text-muted">
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-[#d97706]" />传统最优
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-[#245fa8]" />专用网络最优
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-[#0f766e]" />基础模型微调最优
                </span>
              </div>
              <div className="benchmark-chart w-full min-w-0">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={perTaskChartData}
                    margin={{ top: 28, right: 8, left: -18, bottom: 0 }}
                    barGap={4}
                    barCategoryGap="22%"
                    onClick={(state) => {
                      const clicked = state?.activePayload?.[0]?.payload?.taskId as
                        | TaskId
                        | undefined;
                      if (clicked) setSelectedTask(clicked);
                    }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 12, fill: "#475569" }}
                      axisLine={{ stroke: "#cbd5e1" }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 1]}
                      ticks={[0, 0.25, 0.5, 0.75, 1]}
                      tick={{ fontSize: 12, fill: "#64748b" }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: "#eef4fb" }}
                      contentStyle={{
                        borderRadius: 8,
                        border: "1px solid #cbd5e1",
                        fontSize: 14,
                        background: "#ffffff",
                      }}
                      formatter={(value: number, name: string) => [value.toFixed(4), name]}
                    />
                    <Bar isAnimationActive={false} maxBarSize={36} dataKey="routeA" name="传统最优" fill="#d97706" radius={[3, 3, 0, 0]}>
                      <LabelList dataKey="labelA" position="top" fill="#182b43" fontSize={13} />
                    </Bar>
                    <Bar isAnimationActive={false} maxBarSize={36} dataKey="routeB" name="专用网络最优" fill="#245fa8" radius={[3, 3, 0, 0]}>
                      <LabelList dataKey="labelB" position="top" fill="#182b43" fontSize={13} />
                    </Bar>
                    <Bar isAnimationActive={false} maxBarSize={36} dataKey="routeC" name="基础模型微调最优" fill="#0f766e" radius={[3, 3, 0, 0]}>
                      <LabelList dataKey="labelC" position="top" fill="#182b43" fontSize={13} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-4 rounded-lg bg-app p-4 text-sm leading-relaxed text-muted">
                <p className="font-semibold text-ink">当前任务 · {meta.name}</p>
                <p className="mt-1">
                  {taskOverview?.winner
                    ? `${methodLabel(taskOverview.winner)} 的 All Dice 为 ${fmtMetric(taskOverview.winner.all_dice)}。`
                    : "当前任务暂无已核验的最优方案。"}
                  各模态分别比较，详细指标与提示协议见下方排行。
                </p>
              </div>
            </>
          )}
        </Panel>

        {/* Right Panel: Strictly Unified 10-Model Matrix with All Dice / HD95 / IoU Switcher */}
        <Panel className="benchmark-matrix min-w-0 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-4">
            <div>
              <h2 className="flex items-center gap-2 text-lg font-semibold text-ink">
                <Award className="h-4 w-4 text-brand" />
                统一模型跨任务比较
              </h2>
              <p className="mt-1 text-xs text-muted">10 个线上模型按同一架构分别对照四项任务，不包含任务专项方案。</p>
            </div>
            <div
              className="flex flex-wrap items-center gap-0.5 rounded-md border border-rule bg-app p-0.5 text-xs"
              role="group"
              aria-label="切换总表指标"
            >
              {(["dice", "hd95", "iou"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={matrixMetric === m}
                  onClick={() => setMatrixMetric(m)}
                  className="rounded px-2 py-1 text-muted transition hover:text-ink aria-pressed:bg-brand-soft aria-pressed:font-semibold aria-pressed:text-brand"
                >
                  {METRIC_META[m].label}
                </button>
              ))}
            </div>
          </div>

          <p className="border-b border-rule bg-field px-5 py-2.5 text-xs text-muted">
            {metricInfo.label} · {metricInfo.hint}。四任务均分用于概览，请结合各任务结果解读。
          </p>

          <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="统一模型指标表，可横向滚动">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-rule bg-app text-muted">
                <tr>
                  <th className="px-3.5 py-2 font-medium">线上统一模型</th>
                  {BENCHMARK_TASKS.map((tid) => (
                    <th key={tid} className="px-2.5 py-2 text-right font-medium">
                      <button
                        type="button"
                        onClick={() => setSelectedTask(tid)}
                        className={`rounded px-1.5 py-0.5 transition ${
                          tid === selectedTask
                            ? "bg-brand-soft font-semibold text-brand"
                            : "hover:text-ink"
                        }`}
                      >
                        {TASK_META[tid].shortName}
                      </button>
                    </th>
                  ))}
                  <th className="px-3.5 py-2 text-right font-semibold text-ink">四任务均分</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash">
                {matrixRows.map((row, idx) => (
                  <tr key={row.spec.key} className="hover:bg-app/70">
                    <td className="px-3.5 py-1.5">
                      <div className="flex items-start gap-1.5">
                        <span className="w-4 shrink-0 font-mono text-xs text-subtle">{idx + 1}</span>
                        <div className="min-w-0">
                          <span className="font-medium text-ink">{row.spec.shortLabel}</span>{" "}
                          <span
                            className={`inline-block rounded border px-1 py-px text-[12px] font-medium ${
                              row.spec.owner === "C" && row.spec.isBaseline
                                ? "border-slate-300 bg-slate-100 text-slate-700"
                                : ROUTE_STYLE[row.spec.owner].pillClass
                            }`}
                          >
                            {row.spec.routeLabel}
                          </span>
                        </div>
                      </div>
                    </td>
                    {BENCHMARK_TASKS.map((tid) => {
                      const val = metricValue(row.cells[tid], matrixMetric);
                      const best = columnBest[tid];
                      const isBest = val != null && best != null && Math.abs(val - best) < 1e-6;
                      return (
                        <td
                          key={tid}
                          className={`px-2.5 py-1.5 text-right font-mono tabular ${
                            isBest
                              ? "bg-brand-soft font-bold text-brand ring-1 ring-inset ring-brand-line"
                              : tid === selectedTask
                                ? "bg-app/60 text-ink"
                                : "text-muted"
                          }`}
                        >
                          {fmtMetric(val, metricInfo.digits)}
                        </td>
                      );
                    })}
                    <td className="px-3.5 py-1.5 text-right font-mono font-semibold text-ink tabular">
                      {fmtMetric(row.meanValue, metricInfo.digits)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="border-t border-rule bg-field px-5 py-3 text-xs leading-relaxed text-muted">
            <span className="font-semibold text-ink">为何与顶部最优不同？</span>{" "}
            Duke DME 局部裁块 Joint-LoRA（0.6544）和 FAZ 传统 V3（0.9214）属于任务专项方案，仅纳入独立最优与单任务排行。
          </p>
        </Panel>
      </section>

      {/* Zone 2.5: Paper-Style (Booktabs) MedSAM Ablation & Cross-Dataset Generalization */}
      <MedSAMAblationSection data={benchmarks?.medsam_ablation} />

      {/* Zone 3: Focused Single-Task Five-Metric Leaderboard */}
      <Panel className="benchmark-detail overflow-hidden">
        <div className="benchmark-detail-heading flex flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-semibold text-ink">
                {meta.name} ·{" "}
                {scope === "representative"
                  ? "代表方案五指标排行"
                  : scope === "all"
                    ? "全自动实验（含中间消融与原版）"
                    : "Oracle 理想框上限参考"}
              </h2>
              <Badge variant="brand">{meta.tag}</Badge>
            </div>
            <p className="mt-1 text-xs text-muted">{meta.note}</p>
          </div>
          <div className="benchmark-switch benchmark-task-switch" role="group" aria-label="明细任务">
            {BENCHMARK_TASKS.map((tid) => (
              <button key={tid} type="button" aria-pressed={selectedTask === tid} onClick={() => setSelectedTask(tid)}>
                {TASK_META[tid].shortName}
              </button>
            ))}
          </div>
        </div>
        <div className="benchmark-detail-filters">
          {scope !== "oracle" && (
            <div className="benchmark-filter-field">
              <span className="text-xs font-medium text-muted">技术路线</span>
              <div
                className="benchmark-switch benchmark-route-switch"
                role="group"
                aria-label="按技术路线筛选"
              >
                {(
                  [
                    ["ALL", "全部路线"],
                    ["A", "传统阈值"],
                    ["B", "专用网络"],
                    ["C", "基础模型及微调"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={ownerFilter === key}
                    onClick={() => setOwnerFilter(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="benchmark-filter-field">
            <span className="text-xs font-medium text-muted">实验范围</span>
            <div
              className="benchmark-switch benchmark-scope-switch"
              role="group"
              aria-label="实验范围"
            >
              <button
                type="button"
                aria-pressed={scope === "representative"}
                onClick={() => setScope("representative")}
                className="rounded px-2.5 py-1 text-muted transition hover:text-ink aria-pressed:bg-brand-soft aria-pressed:font-medium aria-pressed:text-brand"
              >
                代表方案 ({taskRepCount})
              </button>
              <button
                type="button"
                aria-pressed={scope === "all"}
                onClick={() => setScope("all")}
                className="rounded px-2.5 py-1 text-muted transition hover:text-ink aria-pressed:bg-brand-soft aria-pressed:font-medium aria-pressed:text-brand"
              >
                全部消融 ({taskAllCount})
              </button>
              <button
                type="button"
                aria-pressed={scope === "oracle"}
                onClick={() => setScope("oracle")}
                className="benchmark-oracle"
              >
                Oracle ({taskOracleCount})
              </button>
            </div>
          </div>
        </div>

        {scope === "oracle" ? (
          <div className="border-b border-rule bg-amber-500/5 px-5 py-3 text-sm leading-relaxed text-amber-800">
            Oracle：{ORACLE_LABEL}。使用测试集真实标注计算外接框，仅在阳性子集（GT+）上评测，用于定位上限分析，不参与全自动方案排名。
          </div>
        ) : (
          <div className="border-b border-rule bg-field px-5 py-3 text-sm leading-relaxed text-muted">
            <span className="mr-1.5 font-semibold text-brand">分析结论：</span>
            {meta.takeaway}
          </div>
        )}

        {focusedRows.length === 0 ? (
          <p className="p-5 text-sm text-muted">当前筛选条件下暂无实验结果。</p>
        ) : (
          <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="单任务指标表，可横向滚动">
            <table className="benchmark-detail-table w-full text-left text-sm">
              <thead className="border-b border-rule bg-app text-xs text-muted">
                <tr>
                  <th className="w-12 px-4 py-2 font-medium">排名</th>
                  <th className="min-w-[300px] px-4 py-2 font-medium">方法与协议</th>
                  <th className="min-w-[190px] px-4 py-2 font-medium">All Dice ↑</th>
                  {showGtPositiveCol && (
                    <th className="px-3 py-2 text-right font-medium">GT+ Dice ↑</th>
                  )}
                  <th className="px-3 py-2 text-right font-medium">IoU ↑</th>
                  <th className="px-3 py-2 text-right font-medium">Precision ↑</th>
                  <th className="px-3 py-2 text-right font-medium">Recall ↑</th>
                  <th className="px-4 py-2 text-right font-medium">HD95 ↓ (px)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash">
                {focusedRows.map((r, idx) => {
                  const isTop =
                    scope !== "oracle" &&
                    ownerFilter === "ALL" &&
                    idx === 0 &&
                    taskOverview?.winner?.experiment_id === r.experiment_id;
                  const routeInfo = ROUTE_STYLE[r.owner as RouteOwner];
                  const dicePct =
                    r.all_dice != null ? Math.max(1.5, (r.all_dice / maxDiceInView) * 100) : 0;
                  return (
                    <tr
                      key={r.experiment_id}
                      className={isTop ? "bg-brand-soft/30" : "hover:bg-app/60"}
                    >
                      <td className="px-4 py-2.5 font-mono text-xs tabular">
                        {isTop ? (
                          <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-brand text-xs font-bold text-white">
                            1
                          </span>
                        ) : (
                          <span className="pl-1 text-subtle">#{idx + 1}</span>
                        )}
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-semibold text-ink">{methodLabel(r)}</span>
                          <RoutePill owner={r.owner} isBaseline={r.kind === "baseline"} />
                          {r.kind === "baseline" && <Badge variant="neutral">基线</Badge>}
                        </div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-subtle">
                          <span className="font-mono">{r.experiment_id}</span>
                          <span>·</span>
                          <span>
                            {promptProtocolLabel(r.prompt_protocol, {
                              modelId: r.model_id,
                              experimentId: r.experiment_id,
                            })}
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-3">
                          <span
                            className={`w-14 font-mono text-sm font-bold tabular ${
                              isTop ? "text-brand" : "text-ink"
                            }`}
                          >
                            {fmtMetric(r.all_dice)}
                          </span>
                          <div className="h-2 flex-1 overflow-hidden rounded-full bg-wash">
                            <div
                              className={`h-full rounded-full ${routeInfo?.barClass ?? "bg-brand"}`}
                              style={{ width: `${dicePct}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      {showGtPositiveCol && (
                        <td className="px-3 py-2.5 text-right font-mono text-xs text-muted tabular">
                          {fmtMetric(r.gt_positive_dice)}
                        </td>
                      )}
                      <td className="px-3 py-2.5 text-right font-mono text-xs text-ink tabular">
                        {fmtMetric(r.all_iou)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-xs text-muted tabular">
                        {fmtMetric(r.all_precision)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-xs text-muted tabular">
                        {fmtMetric(r.all_recall)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-xs text-ink tabular">
                        {fmtMetric(r.all_hd95, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Zone 4: Collapsible Full 58-Experiment Registry */}
      <details className="benchmark-registry rounded-xl border border-rule bg-panel" open={benchmarkView.registryOpen}
        onToggle={event => {
          if (event.currentTarget.open !== benchmarkView.registryOpen) setBenchmarkView({ registryOpen: event.currentTarget.open });
        }}>
        <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-5 py-4 text-base font-semibold text-ink">
          <span>
            完整实验台账与来源核验
            <span className="mt-1 block text-xs font-normal text-muted">
              （共 {passedRows.length} 组已核验实验 · A 传统 / B 专用网络 3,572 份预测独立复算 / C 基础模型）
            </span>
          </span>
          <span className="flex shrink-0 items-center gap-2 text-xs font-medium text-muted">
            <span className="registry-expand-label">展开台账</span>
            <span className="registry-collapse-label">收起台账</span>
            <ChevronDown className="h-4 w-4" />
          </span>
        </summary>
        <div className="border-t border-rule">
          <div className="border-b border-rule bg-app px-5 py-2.5 text-xs text-muted">
            核验口径：主指标按冻结测试集病例等权平均（All Dice），HD95 单位为原图像素（px）。成员 A 原三任务为交付摘要，FAZ 五方法按官方 140/10/50 划分完成 50 例复跑；成员 B 四模型 16 组 3,572 份预测均已基于本机真值独立复算通过（误差 0.00）。
          </div>
          <div className="benchmark-registry-scroll overflow-auto" tabIndex={0} role="region" aria-label="完整实验台账，可横向和纵向滚动">
            <table className="registry-table w-full text-left text-xs">
              <thead className="border-b border-rule bg-app text-muted">
                <tr>
                  <th className="px-4 py-2 font-medium">编号</th>
                  <th className="px-3 py-2 font-medium">归属</th>
                  <th className="px-3 py-2 font-medium">任务</th>
                  <th className="px-3 py-2 font-medium">方法</th>
                  <th className="px-3 py-2 font-medium">协议</th>
                  <th className="px-3 py-2 text-right font-medium">All Dice ↑</th>
                  <th className="px-3 py-2 text-right font-medium">IoU ↑</th>
                  <th className="px-3 py-2 text-right font-medium">Precision ↑</th>
                  <th className="px-3 py-2 text-right font-medium">Recall ↑</th>
                  <th className="px-3 py-2 text-right font-medium">HD95 ↓ (px)</th>
                  <th className="px-4 py-2 text-right font-medium">GT+ Dice ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash whitespace-nowrap font-mono tabular">
                {passedRows.map((r) => (
                  <tr key={r.experiment_id} className="hover:bg-app">
                    <td className="px-4 py-2 text-ink">{r.experiment_id}</td>
                    <td className="px-3 py-2 font-sans text-muted">{r.owner}</td>
                    <td className="px-3 py-2 font-sans text-muted">
                      {TASK_META[r.task_id as TaskId]?.shortName ?? r.task_id}
                    </td>
                    <td className="px-3 py-2 font-sans font-medium text-ink">{methodLabel(r)}</td>
                    <td className="px-3 py-2 font-sans text-muted">
                      {promptProtocolLabel(r.prompt_protocol, {
                        modelId: r.model_id,
                        experimentId: r.experiment_id,
                      })}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-ink">
                      {fmtMetric(r.all_dice)}
                    </td>
                    <td className="px-3 py-2 text-right">{fmtMetric(r.all_iou)}</td>
                    <td className="px-3 py-2 text-right">{fmtMetric(r.all_precision)}</td>
                    <td className="px-3 py-2 text-right">{fmtMetric(r.all_recall)}</td>
                    <td className="px-3 py-2 text-right">{fmtMetric(r.all_hd95, 2)}</td>
                    <td className="px-4 py-2 text-right">{fmtMetric(r.gt_positive_dice)}</td>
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
