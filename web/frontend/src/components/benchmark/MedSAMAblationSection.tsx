import { useMemo, useState } from "react";
import { FlaskConical, Globe2, Layers, SlidersHorizontal } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Panel } from "@/components/ui/primitives";
import type { MedSAMAblationData } from "@/types";

type PaperTab = "components" | "generalization" | "multimodal" | "sensitivity";

function fmt(val: number | null | undefined, digits = 4): string {
  if (val == null || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}

function fmtParams(n: number | null | undefined): string {
  if (n == null) return "—";
  if (n === 0) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(0)}K`;
  return String(n);
}

function fmtDelta(val: number | null | undefined, ref: number | null | undefined, digits = 4, lowerIsBetter = false) {
  if (val == null || ref == null) return null;
  const diff = val - ref;
  if (Math.abs(diff) < 1e-6) return <span className="ml-1 font-mono text-[11px] text-subtle">(0)</span>;
  const good = lowerIsBetter ? diff < 0 : diff > 0;
  const sign = diff > 0 ? "+" : "";
  return (
    <span className={`ml-1 font-mono text-[11px] ${good ? "text-emerald-700" : "text-rose-600"}`}>
      ({sign}{diff.toFixed(digits)})
    </span>
  );
}

function CheckMark({ on }: { on: boolean }) {
  return on ? (
    <span className="font-semibold text-emerald-700" aria-label="启用">✓</span>
  ) : (
    <span className="text-slate-300" aria-label="关闭">—</span>
  );
}

function topTwoThresholds(values: Array<number | null | undefined>, lowerIsBetter = false): [number | null, number | null] {
  const valid = Array.from(
    new Set(values.filter((v): v is number => v != null && !Number.isNaN(v)).map((v) => Number(v.toFixed(4))))
  ).sort((a, b) => (lowerIsBetter ? a - b : b - a));
  return [valid[0] ?? null, valid[1] ?? null];
}

function rankClass(val: number | null | undefined, [best, second]: [number | null, number | null]): string {
  if (val == null) return "";
  const v = Number(val.toFixed(4));
  if (best != null && Math.abs(v - best) < 1e-6) return "paper-best";
  if (second != null && Math.abs(v - second) < 1e-6) return "paper-second";
  return "";
}

function heatCellStyle(pct: number): { backgroundColor: string; color: string } {
  const ratio = Math.max(0, Math.min(1, pct / 100));
  if (ratio >= 0.55) {
    return { backgroundColor: `rgba(13, 148, 136, ${(0.22 + ratio * 0.72).toFixed(2)})`, color: "#ffffff" };
  }
  if (ratio >= 0.2) {
    return { backgroundColor: `rgba(13, 148, 136, ${(0.12 + ratio * 0.55).toFixed(2)})`, color: "#0f172a" };
  }
  return { backgroundColor: ratio > 0 ? "rgba(241, 245, 249, 0.9)" : "#ffffff", color: "#64748b" };
}

export function MedSAMAblationSection({ data }: { data?: MedSAMAblationData }) {
  const [tab, setTab] = useState<PaperTab>("components");
  const [routingView, setRoutingView] = useState<"bal001" | "bal005">("bal001");

  const componentRows = data?.component_rows ?? [];
  const ultrasoundRows = data?.ultrasound_ablation ?? [];
  const gatingRows = data?.gating_rows ?? [];
  const gen = data?.generalization;
  const sensitivityRows = data?.sensitivity_rows ?? [];
  const multimodal = data?.multimodal;
  const faz = data?.faz_ablation;

  const fullCompRow = useMemo(() => componentRows.find((r) => r.group === "full") ?? null, [componentRows]);
  const fullUsRow = useMemo(() => ultrasoundRows.find((r) => r.is_full) ?? null, [ultrasoundRows]);
  const usGatedBest = useMemo(
    () => topTwoThresholds(ultrasoundRows.map((r) => r.gated?.all_dice), false),
    [ultrasoundRows],
  );
  const usHdBest = useMemo(
    () => topTwoThresholds(ultrasoundRows.map((r) => r.gated?.all_hd95), true),
    [ultrasoundRows],
  );
  const mmMacroBest = useMemo(
    () => topTwoThresholds((multimodal?.variants ?? []).map((v) => v.macro4_gated ?? v.macro4_raw), false),
    [multimodal],
  );
  const mmDukeBest = useMemo(
    () => topTwoThresholds((multimodal?.variants ?? []).map((v) => v.duke_gated ?? v.duke_raw), false),
    [multimodal],
  );
  const mmFazBest = useMemo(
    () => topTwoThresholds((multimodal?.variants ?? []).map((v) => v.faz_dice), false),
    [multimodal],
  );
  const activeRoutingMatrix = useMemo(() => {
    if (routingView === "bal001" && (multimodal?.routing_matrix_bal001?.length ?? 0) > 0) {
      return multimodal?.routing_matrix_bal001 ?? [];
    }
    return multimodal?.routing_matrix ?? [];
  }, [multimodal, routingView]);
  const progressiveRows = useMemo(() => componentRows.filter((r) => r.group === "progressive"), [componentRows]);
  const looRows = useMemo(() => componentRows.filter((r) => r.group === "leave_one_out"), [componentRows]);

  const compChaseBest = useMemo(
    () => topTwoThresholds(componentRows.map((r) => r.chase_dice), false),
    [componentRows],
  );
  const compChaseHdBest = useMemo(
    () => topTwoThresholds(componentRows.map((r) => r.chase_hd95), true),
    [componentRows],
  );
  const compDriveBest = useMemo(
    () => topTwoThresholds(componentRows.map((r) => r.drive_dice), false),
    [componentRows],
  );
  const compDriveHdBest = useMemo(
    () => topTwoThresholds(componentRows.map((r) => r.drive_hd95), true),
    [componentRows],
  );

  const genChartData = useMemo(
    () =>
      (gen?.rows ?? []).map((r) => ({
        name: r.id === "C-EXP-001"
          ? "原版\nMedSAM"
          : r.id === "C-EXP-007"
            ? "解码器\n微调"
            : r.id === "C-EXP-012"
              ? "Joint-LoRA\n单图"
              : r.id === "C-EXP-015"
                ? "多尺度\nJoint-LoRA"
                : r.id === "EXP-SEGMOTE-001"
                  ? "统一四模态\nSegMoTE"
                  : "Joint-LoRA\n+ SegMoTE",
        chase: r.source_chase_dice != null ? Number(r.source_chase_dice.toFixed(4)) : 0,
        drive: r.drive_dice != null ? Number(r.drive_dice.toFixed(4)) : 0,
      })),
    [gen],
  );

  const sensitivityFactors = useMemo(() => {
    const groups = new Map<string, typeof sensitivityRows>();
    for (const r of sensitivityRows) {
      const list = groups.get(r.factor) ?? [];
      list.push(r);
      groups.set(r.factor, list);
    }
    return Array.from(groups.entries());
  }, [sensitivityRows]);

  if (!data || (!componentRows.length && !(gen?.rows.length))) {
    return null;
  }

  return (
    <Panel className="overflow-hidden">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-rule px-5 py-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="flex items-center gap-2 text-lg font-semibold text-ink">
              <FlaskConical className="h-4 w-4 text-teal-700" />
              MedSAM 最终模型（Joint-LoRA + SegMoTE）消融研究与跨中心泛化
            </h2>
            <Badge variant="brand">论文三线表 · Booktabs</Badge>
          </div>
          <p className="mt-1 text-xs text-muted">
            遵循顶会顶刊控制变量规范（统一 ViT-B 底座、seed=42、冻结验证选阈与测试集零泄露）；<strong>粗体</strong>表示最优，<u>下划线</u>表示次优。
          </p>
        </div>

        <div className="benchmark-switch" role="group" aria-label="论文消融与泛化实验视图">
          <button
            type="button"
            aria-pressed={tab === "components"}
            onClick={() => setTab("components")}
            className="inline-flex items-center gap-1.5"
          >
            <Layers className="h-3.5 w-3.5" />
            组件消融与门控
          </button>
          <button
            type="button"
            aria-pressed={tab === "generalization"}
            onClick={() => setTab("generalization")}
            className="inline-flex items-center gap-1.5"
          >
            <Globe2 className="h-3.5 w-3.5" />
            跨中心零样本泛化
          </button>
          <button
            type="button"
            aria-pressed={tab === "multimodal"}
            onClick={() => setTab("multimodal")}
            className="inline-flex items-center gap-1.5"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            多模态 MoTE 消融与路由
          </button>
          <button
            type="button"
            aria-pressed={tab === "sensitivity"}
            onClick={() => setTab("sensitivity")}
            className="inline-flex items-center gap-1.5"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            超参敏感性与 FAZ 统计
          </button>
        </div>
      </div>

      <div className="space-y-6 p-5">
        {tab === "components" && (
          <>
            <div>
              <p className="paper-caption">
                <strong>Table 1. 组件控制变量消融（Component-wise Ablation Study）：</strong>
                在冻结 <span className="font-mono text-xs">CHASE_DB1</span> 测试集（源域，n=8）与未见外部{" "}
                <span className="font-mono text-xs">DRIVE</span> 测试集（跨中心零样本，n=20）上，逐级递增与留一消融验证
                Joint-LoRA、PPT 渐进提示令牌、早期 ViT 高清融合与 MoTE 专家路由的独立贡献。
              </p>

              <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 1 组件控制变量消融表">
                <table className="paper-table min-w-[960px]">
                  <thead>
                    <tr className="paper-superhead">
                      <th rowSpan={2} className="text-left">模型变体（均纯无框 · 45 Ep · Seed=42）</th>
                      <th colSpan={4} className="text-center">模块配置</th>
                      <th colSpan={2} className="text-center">效率</th>
                      <th colSpan={3} className="text-center">CHASE_DB1（源域测试）</th>
                      <th colSpan={3} className="text-center">DRIVE（跨中心零样本, n=20）</th>
                    </tr>
                    <tr className="paper-subhead">
                      <th className="text-center">LoRA</th>
                      <th className="text-center">PPT</th>
                      <th className="text-center">Early ViT</th>
                      <th className="text-center">MoTE</th>
                      <th className="text-right">可训参数</th>
                      <th className="text-right">耗时 (ms)</th>
                      <th className="text-right">Dice ↑</th>
                      <th className="text-right">IoU ↑</th>
                      <th className="text-right">HD95 ↓</th>
                      <th className="text-right">Dice ± Std ↑</th>
                      <th className="text-right">HD95 ↓</th>
                      <th className="text-right">Δ vs Full</th>
                    </tr>
                  </thead>
                  <tbody>
                    {progressiveRows.length > 0 && (
                      <tr className="paper-section-row">
                        <td colSpan={13}>(a) 逐级递增消融（Progressive Additive Ablation）</td>
                      </tr>
                    )}
                    {progressiveRows.map((r) => (
                      <tr key={r.id}>
                        <td className="font-medium text-ink">{r.label}</td>
                        <td className="text-center"><CheckMark on={r.lora} /></td>
                        <td className="text-center"><CheckMark on={r.ppt} /></td>
                        <td className="text-center"><CheckMark on={r.early_vit} /></td>
                        <td className="text-center"><CheckMark on={r.mote} /></td>
                        <td className="text-right font-mono text-xs">{fmtParams(r.trainable_params)}</td>
                        <td className="text-right font-mono text-xs">{fmt(r.infer_ms, 1)}</td>
                        <td className={`text-right font-mono ${rankClass(r.chase_dice, compChaseBest)}`}>{fmt(r.chase_dice)}</td>
                        <td className="text-right font-mono">{fmt(r.chase_iou)}</td>
                        <td className={`text-right font-mono ${rankClass(r.chase_hd95, compChaseHdBest)}`}>{fmt(r.chase_hd95, 2)}</td>
                        <td className={`text-right font-mono ${rankClass(r.drive_dice, compDriveBest)}`}>
                          {fmt(r.drive_dice)}{r.drive_dice_std != null ? ` ± ${fmt(r.drive_dice_std)}` : ""}
                        </td>
                        <td className={`text-right font-mono ${rankClass(r.drive_hd95, compDriveHdBest)}`}>{fmt(r.drive_hd95, 2)}</td>
                        <td className="text-right font-mono text-xs">{fmtDelta(r.drive_dice, fullCompRow?.drive_dice)}</td>
                      </tr>
                    ))}

                    {looRows.length > 0 && (
                      <tr className="paper-section-row">
                        <td colSpan={13}>(b) 留一单因素消融（Leave-One-Out Ablation from Full Model）</td>
                      </tr>
                    )}
                    {looRows.map((r) => (
                      <tr key={r.id}>
                        <td className="font-medium text-ink">{r.label}</td>
                        <td className="text-center"><CheckMark on={r.lora} /></td>
                        <td className="text-center"><CheckMark on={r.ppt} /></td>
                        <td className="text-center"><CheckMark on={r.early_vit} /></td>
                        <td className="text-center"><CheckMark on={r.mote} /></td>
                        <td className="text-right font-mono text-xs">{fmtParams(r.trainable_params)}</td>
                        <td className="text-right font-mono text-xs">{fmt(r.infer_ms, 1)}</td>
                        <td className={`text-right font-mono ${rankClass(r.chase_dice, compChaseBest)}`}>{fmt(r.chase_dice)}</td>
                        <td className="text-right font-mono">{fmt(r.chase_iou)}</td>
                        <td className={`text-right font-mono ${rankClass(r.chase_hd95, compChaseHdBest)}`}>{fmt(r.chase_hd95, 2)}</td>
                        <td className={`text-right font-mono ${rankClass(r.drive_dice, compDriveBest)}`}>
                          {fmt(r.drive_dice)}{r.drive_dice_std != null ? ` ± ${fmt(r.drive_dice_std)}` : ""}
                        </td>
                        <td className={`text-right font-mono ${rankClass(r.drive_hd95, compDriveHdBest)}`}>{fmt(r.drive_hd95, 2)}</td>
                        <td className="text-right font-mono text-xs">{fmtDelta(r.drive_dice, fullCompRow?.drive_dice)}</td>
                      </tr>
                    ))}

                    {fullCompRow && (
                      <tr className="paper-highlight-row">
                        <td className="font-semibold">{fullCompRow.label}</td>
                        <td className="text-center"><CheckMark on={true} /></td>
                        <td className="text-center"><CheckMark on={true} /></td>
                        <td className="text-center"><CheckMark on={true} /></td>
                        <td className="text-center"><CheckMark on={true} /></td>
                        <td className="text-right font-mono text-xs">{fmtParams(fullCompRow.trainable_params)}</td>
                        <td className="text-right font-mono text-xs">{fmt(fullCompRow.infer_ms, 1)}</td>
                        <td className={`text-right font-mono ${rankClass(fullCompRow.chase_dice, compChaseBest)}`}>{fmt(fullCompRow.chase_dice)}</td>
                        <td className="text-right font-mono">{fmt(fullCompRow.chase_iou)}</td>
                        <td className={`text-right font-mono ${rankClass(fullCompRow.chase_hd95, compChaseHdBest)}`}>{fmt(fullCompRow.chase_hd95, 2)}</td>
                        <td className={`text-right font-mono ${rankClass(fullCompRow.drive_dice, compDriveBest)}`}>
                          {fmt(fullCompRow.drive_dice)}{fullCompRow.drive_dice_std != null ? ` ± ${fmt(fullCompRow.drive_dice_std)}` : ""}
                        </td>
                        <td className={`text-right font-mono ${rankClass(fullCompRow.drive_hd95, compDriveHdBest)}`}>{fmt(fullCompRow.drive_hd95, 2)}</td>
                        <td className="text-right font-mono text-xs font-semibold text-teal-800">Ref</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              <p className="paper-note">
                注：在单模态同质眼底（16 张 CHASE）上，收益由 12 层 Joint-LoRA（M1→M2 跃升 +20.65 / +17.90 pp）与早期 ViT Block-2 融合（HD95 由 50.05 压降至 39.02 px）主导；L4 仅移除 211K MoTE 稀疏路由并保留 4 头均权集成，因单模态同质分布无需按模态分流，故仅微差 -0.0004（无过拟合代价）。MoTE 稀疏路由与 CV² 均衡的核心贡献见 <strong>Table 3（四模态异构联合 +2.92 pp）</strong>。
              </p>
            </div>

            {ultrasoundRows.length > 0 && (
              <div className="border-t border-rule pt-5">
                <p className="paper-caption">
                  <strong>Table 1b. 大样本异质单模态组件消融（Ultrasound 813 帧 · 488 阴性 + 325 阳性神经）：</strong>
                  与冻结主推完全一致的 12 Ep × 200 步配方、seed=42 与全量验证集门控标定，在项目样本量最大、涨幅最高的超声任务上解耦 PPT 条件提示令牌与 MoTE 路由的真实作用。
                </p>
                <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 1b Ultrasound 813帧组件消融表">
                  <table className="paper-table min-w-[960px]">
                    <thead>
                      <tr className="paper-superhead">
                        <th rowSpan={2} className="text-left">超声消融变体（813 测试帧 · 纯无框）</th>
                        <th colSpan={4} className="text-center">模块配置</th>
                        <th rowSpan={2} className="text-right">参数 / 耗时</th>
                        <th colSpan={2} className="text-center">无门控 (thr=0.50)</th>
                        <th colSpan={5} className="text-center">验证集门控后（全测试集 813 帧）</th>
                      </tr>
                      <tr className="paper-subhead">
                        <th className="text-center">LoRA</th>
                        <th className="text-center">PPT</th>
                        <th className="text-center">ViT</th>
                        <th className="text-center">MoTE</th>
                        <th className="text-right">All ↑</th>
                        <th className="text-right">GT+ ↑</th>
                        <th className="text-right">All Dice ↑</th>
                        <th className="text-right">GT+ ↑</th>
                        <th className="text-right">HD95 ↓</th>
                        <th className="text-right">阴性误报 ↓</th>
                        <th className="text-right">Δ vs Full</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ultrasoundRows.map((u) => (
                        <tr key={u.id} className={u.is_full ? "paper-highlight-row" : ""}>
                          <td className={u.is_full ? "font-semibold" : "font-medium text-ink"}>{u.label}</td>
                          <td className="text-center"><CheckMark on={u.lora} /></td>
                          <td className="text-center"><CheckMark on={u.ppt} /></td>
                          <td className="text-center"><CheckMark on={u.early_vit} /></td>
                          <td className="text-center"><CheckMark on={u.mote} /></td>
                          <td className="text-right font-mono text-xs">
                            {fmtParams(u.trainable_params)} / {fmt(u.infer_ms, 1)}ms
                          </td>
                          <td className="text-right font-mono">{fmt(u.raw?.all_dice)}</td>
                          <td className="text-right font-mono">{fmt(u.raw?.gt_pos_dice)}</td>
                          <td className={`text-right font-mono ${rankClass(u.gated?.all_dice, usGatedBest)}`}>
                            {fmt(u.gated?.all_dice)}
                          </td>
                          <td className="text-right font-mono">{fmt(u.gated?.gt_pos_dice)}</td>
                          <td className={`text-right font-mono ${rankClass(u.gated?.all_hd95, usHdBest)}`}>
                            {fmt(u.gated?.all_hd95, 2)}
                          </td>
                          <td className="text-right font-mono">{u.gated?.n_negative_false_positives ?? "—"}</td>
                          <td className="text-right font-mono text-xs">
                            {u.is_full ? (
                              <span className="font-semibold text-teal-800">Ref</span>
                            ) : (
                              fmtDelta(u.gated?.all_dice, fullUsRow?.gated?.all_dice)
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="paper-note">
                  关键实证：① <strong>PPT 是低对比度超声无框定位与抑误报的核心动力</strong>：移除 PPT（U2）导致 All Dice 暴跌 <strong>-7.05 pp</strong>（0.6901 → 0.6196）、阴性误报激增 72.1%（129 → 222 帧）；② <strong>如实揭示单模态 MoTE 边界</strong>：单模态超声去掉 MoTE 稀疏路由（保留 PPT + 4 头均权，U3）反而升至 <strong>0.7256（+3.55 pp，HD95 22.89 px）</strong>，印证单模态训练受限于同质成像物理机制并不需要强稀疏路由，MoTE 的真正增益集中在异构多模态联合（见 Table 3）。
                </p>
              </div>
            )}

            {gatingRows.length > 0 && (
              <div className="border-t border-rule pt-5">
                <p className="paper-caption">
                  <strong>Table 1c. 空标注数据集推理门控消融（Empty-Frame Gating Ablation）：</strong>
                  复用同一冻结权重，对比无门控直接二值化（<span className="font-mono text-xs">thr=0.50</span>）与验证集标定峰值/面积门控的精度—误报—漏检权衡。
                </p>
                <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 1b 空帧门控消融表">
                  <table className="paper-table min-w-[880px]">
                    <thead>
                      <tr>
                        <th className="text-left">任务（含阴性空标注）</th>
                        <th className="text-left">推理门控配置</th>
                        <th className="text-right">All Dice ↑</th>
                        <th className="text-right">GT+ Dice ↑</th>
                        <th className="text-right">All IoU ↑</th>
                        <th className="text-right">HD95 ↓ (px)</th>
                        <th className="text-right">阴性误报帧 ↓</th>
                        <th className="text-right">阳性漏检帧 ↓</th>
                      </tr>
                    </thead>
                    <tbody>
                      {gatingRows.flatMap((g) => [
                        <tr key={`${g.task_id}-raw`}>
                          <td className="font-medium text-ink">{g.task_label}</td>
                          <td className="font-mono text-xs text-muted">w/o Gate (thr=0.50)</td>
                          <td className="text-right font-mono">{fmt(g.without_gate.all_dice)}</td>
                          <td className="text-right font-mono font-semibold text-ink">{fmt(g.without_gate.gt_pos_dice)}</td>
                          <td className="text-right font-mono">{fmt(g.without_gate.all_iou)}</td>
                          <td className="text-right font-mono">{fmt(g.without_gate.all_hd95, 2)}</td>
                          <td className="text-right font-mono text-rose-600">{g.without_gate.n_negative_false_positives}</td>
                          <td className="text-right font-mono">{g.without_gate.n_complete_misses}</td>
                        </tr>,
                        <tr key={`${g.task_id}-gated`} className="paper-highlight-row">
                          <td className="font-semibold">{g.task_label}</td>
                          <td className="font-mono text-xs text-teal-800">w/ Val-Gate ({g.gate_desc})</td>
                          <td className="text-right font-mono font-bold text-teal-900">
                            {fmt(g.with_gate.all_dice)}
                            {fmtDelta(g.with_gate.all_dice, g.without_gate.all_dice)}
                          </td>
                          <td className="text-right font-mono">{fmt(g.with_gate.gt_pos_dice)}</td>
                          <td className="text-right font-mono">{fmt(g.with_gate.all_iou)}</td>
                          <td className="text-right font-mono">{fmt(g.with_gate.all_hd95, 2)}</td>
                          <td className="text-right font-mono font-semibold text-emerald-700">
                            {g.with_gate.n_negative_false_positives}
                            {fmtDelta(g.with_gate.n_negative_false_positives, g.without_gate.n_negative_false_positives, 0, true)}
                          </td>
                          <td className="text-right font-mono">{g.with_gate.n_complete_misses}</td>
                        </tr>,
                      ])}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}

        {tab === "generalization" && gen && (
          <div className="space-y-5">
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
              <div className="min-w-0">
                <p className="paper-caption">
                  <strong>Table 2. 严格跨中心零样本外部验证（Zero-Shot Cross-Dataset Generalization）：</strong>
                  源域 {gen.source_dataset} → 外部目标域 {gen.target_dataset}。
                </p>
                <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 2 跨数据集零样本外部验证表">
                  <table className="paper-table min-w-[780px]">
                    <thead>
                      <tr>
                        <th className="text-left">模型演进阶段（CHASE 冻结权重）</th>
                        <th className="text-left">提示协议</th>
                        <th className="text-right">源域 CHASE ↑</th>
                        <th className="text-right">DRIVE Dice ± Std ↑</th>
                        <th className="text-right">保持率</th>
                        <th className="text-right">DRIVE IoU ↑</th>
                        <th className="text-right">HD95 ↓</th>
                      </tr>
                    </thead>
                    <tbody>
                      {gen.rows.map((r) => (
                        <tr key={r.id} className={r.highlight ? "paper-highlight-row" : ""}>
                          <td className={r.highlight ? "font-semibold" : "font-medium text-ink"}>{r.stage}</td>
                          <td className="text-xs text-muted">{r.prompt}</td>
                          <td className="text-right font-mono">{fmt(r.source_chase_dice)}</td>
                          <td className={`text-right font-mono ${r.highlight ? "paper-best text-teal-900" : ""}`}>
                            {fmt(r.drive_dice)}{r.drive_dice_std != null ? ` ± ${fmt(r.drive_dice_std)}` : ""}
                          </td>
                          <td className="text-right font-mono text-xs">
                            {r.retention_pct != null ? `${r.retention_pct.toFixed(1)}%` : "—"}
                          </td>
                          <td className="text-right font-mono">{fmt(r.drive_iou)}</td>
                          <td className={`text-right font-mono ${r.highlight ? "paper-best" : ""}`}>{fmt(r.drive_hd95, 2)}</td>
                        </tr>
                      ))}
                      {gen.human_2nd_observer && (
                        <tr className="paper-ref-row">
                          <td>参考：人类第二观察者（2nd vs 1st Manual）</td>
                          <td className="text-xs">人工标注上限</td>
                          <td className="text-right font-mono">—</td>
                          <td className="text-right font-mono">
                            {fmt(gen.human_2nd_observer.dice)} ± {fmt(gen.human_2nd_observer.dice_std)}
                          </td>
                          <td className="text-right font-mono text-xs">100.0%</td>
                          <td className="text-right font-mono">{fmt(gen.human_2nd_observer.iou)}</td>
                          <td className="text-right font-mono">{fmt(gen.human_2nd_observer.hd95, 2)}</td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
                <p className="paper-note">
                  域偏移跨越国家、年龄段（儿童→成人）、相机（手持 NM-200-D → 桌面 Canon CR5 3CCD）与分辨率（像素量下降 66%）。最终无框方案跨中心保持率达 <strong>95.0%</strong>，达到人类第二观察者一致性（0.7879）的 <strong>91.1%</strong>。
                </p>
              </div>

              <div className="rounded-lg border border-rule bg-field p-4">
                <h3 className="text-sm font-semibold text-ink">源域 CHASE_DB1 vs 外部零样本 DRIVE 演进</h3>
                <p className="mt-0.5 text-xs text-muted">虚线标示人类第二观察者一致性参考（0.7879）</p>
                <div className="mt-3 h-[280px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={genChartData} margin={{ top: 20, right: 12, left: -16, bottom: 8 }} barGap={4}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#475569" }} axisLine={{ stroke: "#cbd5e1" }} tickLine={false} interval={0} />
                      <YAxis domain={[0, 0.9]} ticks={[0, 0.2, 0.4, 0.6, 0.8]} tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
                      <Tooltip formatter={(v: number, name: string) => [v.toFixed(4), name]} />
                      {gen.human_2nd_observer?.dice != null && (
                        <ReferenceLine
                          y={gen.human_2nd_observer.dice}
                          stroke="#d97706"
                          strokeDasharray="5 4"
                          label={{ value: "人类一致性 0.7879", position: "insideTopRight", fill: "#b45309", fontSize: 11 }}
                        />
                      )}
                      <Bar isAnimationActive={false} dataKey="chase" name="CHASE_DB1 源域" fill="#94a3b8" radius={[3, 3, 0, 0]} maxBarSize={26} />
                      <Bar isAnimationActive={false} dataKey="drive" name="DRIVE 零样本" fill="#0d9488" radius={[3, 3, 0, 0]} maxBarSize={26}>
                        <LabelList dataKey="drive" position="top" fontSize={10.5} fill="#0f172a" formatter={(v: number) => v.toFixed(3)} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "multimodal" && multimodal && (
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
            <div className="min-w-0">
              <p className="paper-caption">
                <strong>Table 3. 四模态统一单权重 MoTE 路由与 CV² 负载均衡 Pareto 消融（EXP-SEGMOTE-001 体系）：</strong>
                严格冻结同一四模态均衡训练配方（单份 26 MiB 权重、40 Ep × 80 步、Last-4 LoRA、seed=42），逐级解耦单头共享解码器、4 头均权、MoTE 稀疏路由与{" "}
                <span className="font-mono text-xs">λ_bal ∈ &#123;0.00, 0.01, 0.05&#125;</span> 的精度—均衡权衡。
              </p>
              <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 3 多模态统一 MoTE 消融表">
                <table className="paper-table min-w-[820px]">
                  <thead>
                    <tr>
                      <th className="text-left">统一单权重变体</th>
                      <th className="text-center">多头</th>
                      <th className="text-center">MoTE</th>
                      <th className="text-right">λ_bal</th>
                      <th className="text-right">CHASE ↑</th>
                      <th className="text-right">Duke (门控) ↑</th>
                      <th className="text-right">FAZ ↑</th>
                      <th className="text-right">US 阳性 / 门控 ↑</th>
                      <th className="text-right">四任务均分 ↑</th>
                      <th className="text-center">活跃专家</th>
                    </tr>
                  </thead>
                  <tbody>
                    {multimodal.variants.map((v) => {
                      const macroVal = v.macro4_gated ?? v.macro4_raw;
                      const dukeVal = v.duke_gated ?? v.duke_raw;
                      return (
                        <tr key={v.id} className={v.is_full ? "paper-highlight-row" : ""}>
                          <td className={v.is_full ? "font-semibold" : "font-medium text-ink"}>{v.label}</td>
                          <td className="text-center"><CheckMark on={v.use_segmote_head ?? true} /></td>
                          <td className="text-center"><CheckMark on={v.use_mote} /></td>
                          <td className="text-right font-mono text-xs">{v.balance_coef.toFixed(2)}</td>
                          <td className="text-right font-mono">{fmt(v.chase_dice)}</td>
                          <td className={`text-right font-mono ${rankClass(dukeVal, mmDukeBest)}`}>
                            {fmt(dukeVal)}
                          </td>
                          <td className={`text-right font-mono ${rankClass(v.faz_dice, mmFazBest)}`}>
                            {fmt(v.faz_dice)}
                          </td>
                          <td className="text-right font-mono">
                            {fmt(v.us_gt_pos)} / {v.us_gated != null ? fmt(v.us_gated) : fmt(v.us_raw)}
                          </td>
                          <td className={`text-right font-mono ${rankClass(macroVal, mmMacroBest)}`}>
                            {fmt(macroVal)}
                          </td>
                          <td className="text-center font-mono text-xs">
                            {!(v.use_segmote_head ?? true) ? (
                              <span className="text-subtle">单头</span>
                            ) : !v.use_mote ? (
                              <span className="text-subtle">4头均权</span>
                            ) : v.active_experts != null && v.active_experts < 4 ? (
                              <span className="font-semibold text-rose-600">{v.active_experts}/4 (坍塌)</span>
                            ) : (
                              <span className="font-semibold text-emerald-700">{v.active_experts ?? 4}/4 全活</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="paper-note">
                核心突破：在异构四模态联合场景下，<strong>MoTE + 适度 CV² 均衡（λ_bal=0.01，U-M4）全面夺冠</strong>——四任务门控均分由纯单头 0.6240 / 4 头均权 0.6258 跃升至 <strong>0.6532（+2.92 / +2.74 pp）</strong>，其中 Duke DME 暴涨 <strong>+13.85 pp</strong>（0.4187 → 0.5572）、FAZ 达 0.9548、超声阳性神经达 <strong>0.7656</strong>，同时彻底消除 λ_bal=0 时的 Expert 3 死亡坍塌（0/893 → 4/4 全活），且避免 λ_bal=0.05 过度正则带来的精度折损（0.6532 → 0.6291）。
              </p>
            </div>

            {activeRoutingMatrix.length > 0 && (
              <div className="rounded-lg border border-rule bg-field p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-ink">无监督模态专家路由矩阵</h3>
                    <p className="mt-0.5 text-xs text-muted">无任何模态标签监督，Top-1 专家按成像模态自发分工</p>
                  </div>
                  {(multimodal.routing_matrix_bal001?.length ?? 0) > 0 && (
                    <div className="benchmark-switch" role="group" aria-label="切换路由矩阵均衡系数">
                      <button
                        type="button"
                        aria-pressed={routingView === "bal001"}
                        onClick={() => setRoutingView("bal001")}
                      >
                        λ=0.01 (最优)
                      </button>
                      <button
                        type="button"
                        aria-pressed={routingView === "bal005"}
                        onClick={() => setRoutingView("bal005")}
                      >
                        λ=0.05 (001)
                      </button>
                    </div>
                  )}
                </div>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full border-collapse text-center text-xs tabular">
                    <thead>
                      <tr className="text-muted">
                        <th className="py-1.5 pr-2 text-left font-medium">测试模态</th>
                        <th className="px-1.5 py-1.5 font-mono font-medium">Expert 0</th>
                        <th className="px-1.5 py-1.5 font-mono font-medium">Expert 1</th>
                        <th className="px-1.5 py-1.5 font-mono font-medium">Expert 2</th>
                        <th className="px-1.5 py-1.5 font-mono font-medium">Expert 3</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeRoutingMatrix.map((row) => (
                        <tr key={row.task_id}>
                          <td className="py-1.5 pr-2 text-left font-medium text-ink whitespace-nowrap">{row.label}</td>
                          {row.percents.map((pct, i) => (
                            <td key={i} className="p-0.5">
                              <div
                                className="rounded px-1.5 py-2 font-mono leading-tight"
                                style={heatCellStyle(pct)}
                              >
                                <div className="font-semibold">{pct.toFixed(1)}%</div>
                                <div className="text-[10px] opacity-80">({row.counts[i]})</div>
                              </div>
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "sensitivity" && (
          <div className="space-y-6">
            {sensitivityFactors.length > 0 && (
              <div>
                <p className="paper-caption">
                  <strong>Table 4. 关键超参数与结构敏感性分析（Hyperparameter & Design Sensitivity）：</strong>
                  在 <span className="font-mono text-xs">CHASE_DB1 + DRIVE</span> 上单因素扫描 LoRA 注入深度、秩（Rank）、PPT 令牌数与早期 ViT 特征注入层位。
                </p>
                <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 4 超参数敏感性分析表">
                  <table className="paper-table min-w-[820px]">
                    <thead>
                      <tr>
                        <th className="text-left">分析维度</th>
                        <th className="text-left">配置项</th>
                        <th className="text-right">可训参数</th>
                        <th className="text-right">耗时 (ms)</th>
                        <th className="text-right">CHASE Dice ↑</th>
                        <th className="text-right">CHASE HD95 ↓</th>
                        <th className="text-right">DRIVE 零样本 Dice ↑</th>
                        <th className="text-right">DRIVE HD95 ↓</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sensitivityFactors.flatMap(([factor, items]) =>
                        items.map((r, idx) => (
                          <tr
                            key={r.id}
                            className={`${r.is_default ? "paper-highlight-row" : ""} ${idx === 0 ? "paper-divider-top" : ""}`}
                          >
                            <td className="font-semibold text-ink">{idx === 0 ? factor : ""}</td>
                            <td className={r.is_default ? "font-semibold" : ""}>{r.setting}</td>
                            <td className="text-right font-mono text-xs">{fmtParams(r.trainable_params)}</td>
                            <td className="text-right font-mono text-xs">{fmt(r.infer_ms, 1)}</td>
                            <td className={`text-right font-mono ${r.is_default ? "font-semibold" : ""}`}>{fmt(r.chase_dice)}</td>
                            <td className="text-right font-mono">{fmt(r.chase_hd95, 2)}</td>
                            <td className={`text-right font-mono ${r.is_default ? "font-semibold text-teal-900" : ""}`}>
                              {fmt(r.drive_dice)}{r.drive_dice_std != null ? ` ± ${fmt(r.drive_dice_std)}` : ""}
                            </td>
                            <td className="text-right font-mono">{fmt(r.drive_hd95, 2)}</td>
                          </tr>
                        )),
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {faz && faz.rows.length > 0 && (
              <div className="border-t border-rule pt-5">
                <p className="paper-caption">
                  <strong>Table 5. OCTA-500 3M FAZ 大样本严格消融与配对显著性检验（n={faz.n_cases}, thr={faz.threshold.toFixed(2)}）：</strong>
                  80 轮严格控制变量消融，配合 2000× 病例级 Bootstrap 95% 置信区间与 Wilcoxon-Holm 检验。
                </p>
                <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
                  <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="Table 5 FAZ 严格消融表">
                    <table className="paper-table min-w-[660px]">
                      <thead>
                        <tr>
                          <th className="text-left">实验变体</th>
                          <th className="text-center">LoRA</th>
                          <th className="text-center">Dec</th>
                          <th className="text-center">BCE</th>
                          <th className="text-right">参数</th>
                          <th className="text-right">Dice ± Std ↑</th>
                          <th className="text-right">IoU ↑</th>
                          <th className="text-right">HD95 ↓</th>
                        </tr>
                      </thead>
                      <tbody>
                        {faz.rows.map((r) => (
                          <tr key={r.id} className={r.id === "EXP-FAZ-003" ? "paper-highlight-row" : ""}>
                            <td className="font-medium text-ink">
                              <span className="mr-1.5 font-mono text-xs text-subtle">{r.id.replace("EXP-FAZ-", "")}</span>
                              {r.label}
                            </td>
                            <td className="text-center"><CheckMark on={r.lora} /></td>
                            <td className="text-center"><CheckMark on={r.decoder} /></td>
                            <td className="text-center"><CheckMark on={r.bce} /></td>
                            <td className="text-right font-mono text-xs">{fmtParams(r.trainable_params)}</td>
                            <td className={`text-right font-mono ${r.id === "EXP-FAZ-003" ? "paper-best" : ""}`}>
                              {fmt(r.dice)}{r.dice_std != null ? ` ± ${fmt(r.dice_std)}` : ""}
                            </td>
                            <td className="text-right font-mono">{fmt(r.iou)}</td>
                            <td className={`text-right font-mono ${r.id === "EXP-FAZ-003" ? "paper-best" : ""}`}>{fmt(r.hd95, 2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {faz.paired_stats.length > 0 && (
                    <div className="paper-table-wrap" tabIndex={0} role="region" aria-label="FAZ 配对显著性检验表">
                      <table className="paper-table min-w-[460px]">
                        <thead>
                          <tr>
                            <th className="text-left">配对因素对照</th>
                            <th className="text-right">Δ Dice (95% CI)</th>
                            <th className="text-right">胜/负/平</th>
                            <th className="text-right">p_holm</th>
                          </tr>
                        </thead>
                        <tbody>
                          {faz.paired_stats.map((s) => (
                            <tr key={s.comparison}>
                              <td className="text-xs font-medium text-ink">{s.comparison}</td>
                              <td className="text-right font-mono text-xs">
                                <span className={s.dice_mean_diff > 0 ? "font-semibold text-emerald-700" : "text-muted"}>
                                  {s.dice_mean_diff >= 0 ? "+" : ""}{s.dice_mean_diff.toFixed(4)}
                                </span>
                                <span className="block text-[11px] text-subtle">
                                  [{s.dice_ci95_lo >= 0 ? "+" : ""}{s.dice_ci95_lo.toFixed(4)}, {s.dice_ci95_hi >= 0 ? "+" : ""}{s.dice_ci95_hi.toFixed(4)}]
                                </span>
                              </td>
                              <td className="text-right font-mono text-xs">{s.win_lose_tie}</td>
                              <td className="text-right font-mono text-xs">
                                {s.p_holm != null ? (s.p_holm < 0.001 ? s.p_holm.toExponential(2) : s.p_holm.toFixed(3)) : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </Panel>
  );
}
