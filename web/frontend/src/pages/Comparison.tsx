import { useMemo, useState } from "react";
import { Images, Loader2, Play, RotateCcw } from "lucide-react";
import { api } from "@/api/client";
import { Badge, Button, Panel } from "@/components/ui/primitives";
import { composeOverlayCanvas, KonvaViewport, useHtmlImage } from "@/components/viewer/KonvaViewer";
import { fmtMetric } from "@/lib/utils";
import { promptProtocolLabel } from "@/lib/promptProtocol";
import { useStudio } from "@/stores/useStudio";
import type { SegmentResult, TaskId } from "@/types";

type CompareDisplay = "highlight" | "mask" | "error";

const TASK_NAMES: Record<TaskId, string> = {
  chase_db1: "CHASE_DB1 · 眼底血管",
  duke_dme: "Duke DME · OCT 积液",
  octa500_faz: "OCTA-500 3M · 中心凹无血管区",
  ultrasound: "Ultrasound · 臂丛神经",
};

const DISPLAY_MODES: [CompareDisplay, string][] = [
  ["highlight", "彩色叠加"],
  ["mask", "二值掩膜"],
  ["error", "误差分布"],
];

function CompareCard({
  item,
  srcImg,
  gtImg,
  display,
}: {
  item: SegmentResult;
  srcImg: HTMLImageElement | null;
  gtImg: HTMLImageElement | null;
  display: CompareDisplay;
}) {
  const { zoom, pan, setViewport, overlayOpacity, maskColor, models } = useStudio();
  const maskImg = useHtmlImage(item.mask_png ?? null);

  const rendered = useMemo(() => {
    if (!srcImg || !maskImg) return null;
    if (display === "mask") return maskImg;
    if (display === "error" && gtImg) {
      return composeOverlayCanvas(srcImg, maskImg, gtImg, "error", Math.max(overlayOpacity, 0.72), maskColor);
    }
    return composeOverlayCanvas(srcImg, maskImg, null, "highlight", Math.max(overlayOpacity, 0.62), maskColor);
  }, [srcImg, maskImg, gtImg, display, overlayOpacity, maskColor]);

  return (
    <KonvaViewport
      title={item.model_name ?? item.model_id}
      caption={promptProtocolLabel(item.prompt_source, { modelId: item.model_id, modelName: item.model_name ?? models.find(m => m.id === item.model_id)?.name })}
      tag={
        item.error
          ? "UNAVAILABLE"
          : item.metrics
            ? `Dice ${item.metrics.dice.toFixed(4)}`
            : `${item.inference_ms?.toFixed(1) ?? "—"} ms`
      }
      image={rendered}
      kind="result"
      emptyText={item.error || "等待运行"}
      zoom={zoom}
      pan={pan}
      onViewportChange={setViewport}
    />
  );
}

export function Comparison() {
  const s = useStudio();
  const srcImg = useHtmlImage(s.imageUri);
  const gtImg = useHtmlImage(s.compareResults.find((r) => r.gt_png)?.gt_png ?? s.gtUri);

  const [display, setDisplay] = useState<CompareDisplay>("highlight");
  const [error, setError] = useState("");
  const ready = s.models.filter((m) => m.tasks[s.task]?.available);
  const pending = s.models.filter((m) => !m.tasks[s.task]?.available);
  const results = s.compareResults.filter((r) => r.available !== false);
  const reference = { zoom: s.zoom, pan: s.pan, onViewportChange: s.setViewport };

  const validDice = results.map((r) => r.metrics?.dice).filter((v): v is number => typeof v === "number");
  const bestDice = validDice.length > 0 ? Math.max(...validDice) : null;
  const baselineDice = results.find((r) => r.model_id === "medsam")?.metrics?.dice ?? null;

  const runCompare = async () => {
    if (!s.imageB64) {
      s.setStatus("请先载入一张医学影像", true);
      return;
    }
    setError("");
    s.setComparing(true);
    try {
      const res = await api.compare({
        task: s.task,
        image: s.imageB64,
        gt: s.gtB64,
        boxes: s.boxes,
        prompt_source: s.promptSource,
      });
      const current = useStudio.getState();
      if (current.imageSize === s.imageSize && current.gtB64 === s.gtB64 && current.boxes === s.boxes) {
        s.setCompareResults(res.results);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "对比失败");
    } finally {
      s.setComparing(false);
    }
  };

  return (
    <div className="studio-page">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-4">
        <div>
          <h1 className="studio-page-title">模型对比</h1>
          <p className="mt-1.5 flex flex-wrap items-center gap-2 text-sm text-muted">
            <Badge variant="brand">{TASK_NAMES[s.task]}</Badge>
            <span>
              当前样本 <span className="font-mono font-medium text-ink">{s.sampleLabel || "未载入"}</span>
            </span>
            <span className="text-subtle">· 滚轮缩放、拖动平移，各视图同步联动</span>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" disabled={s.comparing || s.running} onClick={() => s.setPanel("datasets")}>
            <Images className="h-4 w-4" /> 切换示例
          </Button>
          <Button variant="outline" onClick={s.resetViewport}>
            <RotateCcw className="h-4 w-4" /> 复位 ({Math.round(s.zoom * 100)}%)
          </Button>
          <Button variant="brand" onClick={runCompare} disabled={!s.imageB64 || s.comparing || s.running || !ready.length}>
            {s.comparing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4 fill-current" />
            )}
            {results.length > 0 ? "重新对比" : "运行全部可用模型"}
          </Button>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-brand">可对比 {ready.length} 项</span>
          {ready.map((m) => (
            <Badge key={m.id}>{m.name}</Badge>
          ))}
          <span className="text-subtle">
            · 原版 MedSAM：{s.boxes.length ? `${promptProtocolLabel(s.promptSource, { modelId: "medsam" })}（${s.boxes.length} 框）` : "自动生成框"}；SegMoTE：无外部框自动分割
          </span>
        </div>
        <div className="flex items-center gap-1 rounded-md border border-rule bg-panel p-0.5">
          {DISPLAY_MODES.map(([id, label]) => {
            const disabled = id === "error" && !gtImg;
            return (
              <button
                key={id}
                type="button"
                disabled={disabled}
                aria-pressed={display === id}
                title={disabled ? "需要真实标注 GT 才能查看误差分布" : label}
                onClick={() => setDisplay(id)}
                className="rounded px-2.5 py-1 text-xs text-muted transition hover:text-ink disabled:cursor-not-allowed disabled:opacity-40 aria-pressed:bg-brand-soft aria-pressed:text-brand"
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {display === "error" && gtImg && results.length > 0 && (
        <p className="text-xs text-muted">
          误差图图例：<span className="text-emerald-800">绿色 = TP（正确命中）</span> ·{" "}
          <span className="text-rose-700">红色 = FP（过分割）</span> ·{" "}
          <span className="text-sky-700">蓝色 = FN（漏检）</span>
        </p>
      )}

      {error && (
        <p role="alert" className="text-sm text-rose-700">
          {error}
        </p>
      )}

      <div className="comparison-grid" data-count={2 + results.length}>
        <KonvaViewport
          title="原始影像"
          tag={s.sampleLabel}
          image={srcImg}
          emptyText="请点击右上角「切换示例」载入影像"
          {...reference}
        />
        <KonvaViewport title="真实标注" tag="GT" image={gtImg} emptyText="未提供真实标注" {...reference} />
        {results.map((item) => (
          <CompareCard key={item.model_id} item={item} srcImg={srcImg} gtImg={gtImg} display={display} />
        ))}
      </div>

      {s.comparing && (
        <p className="text-sm text-brand" role="status">
          正在运行可用模型，请稍候…
        </p>
      )}

      {results.length > 0 && (
        <Panel className="overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule px-5 py-2.5">
            <span className="text-sm font-semibold text-ink">单图定量指标对比</span>
            {gtImg ? (
              <span className="text-xs text-muted">以当前样本 GT 为真值计算，已自动标出最优项</span>
            ) : (
              <span className="text-xs text-muted">未提供 GT，仅显示推理耗时</span>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-rule bg-app text-xs text-muted">
                <tr>
                  <th className="px-5 py-2.5 font-medium">模型</th>
                  <th className="px-5 py-2.5 font-medium">提示协议</th>
                  <th className="px-5 py-2.5 font-medium">Dice ↑</th>
                  <th className="px-5 py-2.5 font-medium">相对基线 Δ</th>
                  <th className="px-5 py-2.5 font-medium">IoU ↑</th>
                  <th className="px-5 py-2.5 font-medium">Precision ↑</th>
                  <th className="px-5 py-2.5 font-medium">Recall ↑</th>
                  <th className="px-5 py-2.5 font-medium">HD95 ↓ (px)</th>
                  <th className="px-5 py-2.5 font-medium">耗时 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash font-mono tabular">
                {results.map((r) => {
                  const isBest = bestDice != null && r.metrics?.dice === bestDice && validDice.length > 1;
                  const delta =
                    baselineDice != null && r.model_id !== "medsam" && r.metrics?.dice != null
                      ? r.metrics.dice - baselineDice
                      : null;
                  return (
                    <tr key={r.model_id} className={isBest ? "bg-brand-soft/30" : "hover:bg-app"}>
                      <td className="px-5 py-2.5 font-sans font-semibold text-ink">
                        <span className="inline-flex items-center gap-2">
                          {r.model_name ?? r.model_id}
                          {isBest && <Badge variant="pass">最优</Badge>}
                        </span>
                        {r.error && <p className="text-xs text-rose-700">{r.error}</p>}
                      </td>
                      <td className="px-5 py-2.5">
                        <Badge variant={r.error ? "neutral" : "brand"}>
                          {promptProtocolLabel(r.prompt_source, { modelId: r.model_id, modelName: r.model_name ?? s.models.find(m => m.id === r.model_id)?.name })}
                        </Badge>
                      </td>
                      <td className={`px-5 py-2.5 font-semibold ${isBest ? "text-brand" : "text-ink"}`}>
                        {fmtMetric(r.metrics?.dice)}
                      </td>
                      <td className="px-5 py-2.5">
                        {delta == null ? (
                          <span className="text-subtle">—</span>
                        ) : (
                          <span className={delta >= 0 ? "text-emerald-800" : "text-rose-700"}>
                            {delta >= 0 ? "+" : ""}
                            {delta.toFixed(4)}
                          </span>
                        )}
                      </td>
                      <td className="px-5 py-2.5">{fmtMetric(r.metrics?.iou)}</td>
                      <td className="px-5 py-2.5">{fmtMetric(r.metrics?.precision)}</td>
                      <td className="px-5 py-2.5">{fmtMetric(r.metrics?.recall)}</td>
                      <td className="px-5 py-2.5">{fmtMetric(r.metrics?.hd95, 2)}</td>
                      <td className="px-5 py-2.5 text-muted">
                        {r.inference_ms != null ? r.inference_ms.toFixed(1) : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {pending.length > 0 && (
        <details className="rounded-md border border-rule bg-panel px-4 py-3 text-xs text-muted">
          <summary className="cursor-pointer">
            暂未接入当前任务的模型（{pending.length}） · {pending.map((m) => m.name).join(" · ")}
          </summary>
          {pending.map((m) => (
            <p className="mt-2" key={m.id}>
              <span className="font-medium text-ink">{m.name}</span>：{m.tasks[s.task]?.reason || "待队友交付"}
            </p>
          ))}
        </details>
      )}
    </div>
  );
}
