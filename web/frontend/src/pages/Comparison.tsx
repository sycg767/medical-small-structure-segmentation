import { useMemo, useState } from "react";
import { Check, Images, Loader2, Play, RotateCcw } from "lucide-react";
import { api } from "@/api/client";
import { Badge, Button, Panel } from "@/components/ui/primitives";
import { ErrorLegend } from "@/components/ui/ErrorLegend";
import { composeOverlayCanvas, KonvaViewport, useHtmlImage } from "@/components/viewer/KonvaViewer";
import { fmtMetric } from "@/lib/utils";
import { promptProtocolLabel } from "@/lib/promptProtocol";
import { comparisonOrder, improvementOverOriginal } from "@/lib/comparisonMetrics";
import {
  ROUTES,
  routeKeyForModel,
  selectPresetModelIds,
  type ComparePreset,
} from "@/lib/modelGroups";
import { useStudio } from "@/stores/useStudio";
import type { ModelId, SegmentResult, TaskId } from "@/types";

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

const ROUTE_NAMES = { A: "传统阈值", B: "专用网络", C: "基础模型与微调" };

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
      return composeOverlayCanvas(
        srcImg,
        maskImg,
        gtImg,
        "error",
        Math.max(overlayOpacity, 0.72),
        maskColor,
      );
    }
    return composeOverlayCanvas(
      srcImg,
      maskImg,
      null,
      "highlight",
      overlayOpacity,
      maskColor,
    );
  }, [srcImg, maskImg, gtImg, display, overlayOpacity, maskColor]);

  return (
    <KonvaViewport
      title={item.model_name ?? item.model_id}
      caption={promptProtocolLabel(item.prompt_source, {
        modelId: item.model_id,
        modelName: item.model_name ?? models.find((m) => m.id === item.model_id)?.name,
      })}
      tag={
        item.error
          ? "运行失败"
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

  const { display, preset: activePreset } = s.compareView;
  const setDisplay = (display: CompareDisplay) => s.setCompareView({ display });
  const [error, setError] = useState("");
  const ready = useMemo(
    () =>
      s.models
        .filter((m) => m.tasks[s.task]?.available)
        .sort((a, b) => comparisonOrder(a.id) - comparisonOrder(b.id)),
    [s.models, s.task],
  );
  const pending = s.models.filter((m) => !m.tasks[s.task]?.available);
  const modelGroups = useMemo(() => {
    const groups = ROUTES.map((route) => ({
      key: route.key as string,
      title: ROUTE_NAMES[route.key],
      dotClass: route.dotClass,
      models: ready.filter((model) => routeKeyForModel(model) === route.key),
    }));
    const others = ready.filter((model) => !routeKeyForModel(model));
    if (others.length) groups.push({ key: "other", title: "其他模型", dotClass: "bg-slate-500", models: others });
    return groups.filter((group) => group.models.length);
  }, [ready]);

  const selectedIds = activePreset === "custom"
    ? s.compareView.selectedIds.filter((id) => ready.some((model) => model.id === id))
    : selectPresetModelIds(ready, activePreset);

  const applyPreset = (preset: ComparePreset) => {
    s.setCompareView({ preset });
  };

  const toggleModel = (id: ModelId) => {
    s.setCompareView({
      preset: "custom",
      selectedIds: selectedIds.includes(id) ? selectedIds.filter((item) => item !== id) : [...selectedIds, id],
    });
  };

  const results = s.compareResults
    .filter((r) => r.available !== false)
    .sort((a, b) => comparisonOrder(a.model_id) - comparisonOrder(b.model_id));
  const reference = { zoom: s.zoom, pan: s.pan, onViewportChange: s.setViewport };
  const selectionChanged = s.compareResults.length > 0 && (
    selectedIds.length !== s.compareResults.length ||
    selectedIds.some((id) => !s.compareResults.some((result) => result.model_id === id))
  );

  const validDice = results
    .filter((r) => !r.error && !r.mock)
    .map((r) => r.metrics?.dice)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const bestDice = validDice.length > 0 ? Math.max(...validDice) : null;

  const runCompare = async () => {
    if (!s.imageB64) {
      s.setStatus("请先载入一张医学影像", true);
      return;
    }
    if (!selectedIds.length) {
      setError("请至少勾选 1 个参与对比的模型");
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
        models: selectedIds,
      });
      const current = useStudio.getState();
      if (
        current.imageSize === s.imageSize &&
        current.gtB64 === s.gtB64 &&
        current.boxes === s.boxes
      ) {
        s.setCompareResults(res.results);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "对比失败");
    } finally {
      s.setComparing(false);
    }
  };

  const presetButtons: [ComparePreset, string][] = [
    ["all", `完整对照 (${ready.length})`],
    ["representative", `核心代表 (${selectPresetModelIds(ready, "representative").length})`],
    ["A", "传统阈值"],
    ["B", "专用网络"],
    ["C", "基础模型"],
  ];

  return (
    <main className="comparison-page">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[28px]">模型对比</h1>
          <p className="mt-2 text-sm text-muted">同一影像 · 多模型分割 · 可视化与单图指标对照</p>
          <p className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted">
            <Badge variant="brand">{TASK_NAMES[s.task]}</Badge>
            <span>
              当前样本{" "}
              <span className="font-mono font-medium text-ink">{s.sampleLabel || "未载入"}</span>
            </span>
            <Badge variant={gtImg ? "pass" : "neutral"}>{gtImg ? "已提供 GT" : "未提供 GT"}</Badge>
          </p>
        </div>
        <div className="comparison-actions flex flex-wrap items-center gap-2">
          <Button
            variant="outline"
            disabled={s.comparing || s.running}
            onClick={() => s.setPanel("datasets")}
          >
            <Images className="h-4 w-4" /> 选择示例
          </Button>
          <Button
            variant="brand"
            onClick={runCompare}
            disabled={!s.imageB64 || s.comparing || s.running || !selectedIds.length}
          >
            {s.comparing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4 fill-current" />
            )}
            {s.comparing ? `对比中 (${selectedIds.length} 项)` : results.length > 0
              ? `重新对比 (${selectedIds.length} 项)`
              : `运行对比 (${selectedIds.length} 项)`}
          </Button>
        </div>
      </header>

      <Panel className="comparison-selection overflow-hidden">
        <div className="comparison-panel-heading">
          <div>
            <h2 className="text-lg font-semibold text-ink">参与对比的模型</h2>
            <p className="mt-1 text-xs text-muted">选择快捷组合，或按技术路线逐项勾选；原版与改进版可同时对照。</p>
          </div>
          <Badge variant="brand">已选 {selectedIds.length} / {ready.length} 项</Badge>
        </div>
        <div className="comparison-presets">
          <span className="text-xs font-medium text-muted">快捷组合</span>
          <div className="studio-switch" role="group" aria-label="快捷组合">
            {presetButtons.map(([key, label]) => (
              <button key={key} type="button" disabled={s.comparing || s.running}
                aria-pressed={activePreset === key} onClick={() => applyPreset(key)}>
                {label}
              </button>
            ))}
          </div>
          {activePreset === "custom" && <span className="text-xs text-muted">自定义选择</span>}
        </div>
        <div className="comparison-model-groups">
          {modelGroups.map((group) => (
            <section key={group.key} className="comparison-model-group" aria-label={`${group.title}模型选择`}>
              <div className="mb-3 flex items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-ink">
                  <i aria-hidden="true" className={`h-2 w-2 shrink-0 rounded-sm ${group.dotClass}`} />
                  {group.title}
                </h3>
                <span className="text-xs text-muted">{group.models.filter((model) => selectedIds.includes(model.id)).length} / {group.models.length}</span>
              </div>
              <div className="comparison-model-options" data-route={group.key}>
                {group.models.map((model) => {
                  const checked = selectedIds.includes(model.id);
                  return (
                    <button key={model.id} type="button" disabled={s.comparing || s.running}
                      aria-pressed={checked} onClick={() => toggleModel(model.id)}
                      className="comparison-model-option">
                      <span aria-hidden="true" className="comparison-check">
                        {checked && <Check className="h-3 w-3" />}
                      </span>
                      <span>{model.name}</span>
                    </button>
                  );
                })}
              </div>
            </section>
          ))}
          {!ready.length && <p className="text-sm text-muted">当前任务暂无可用模型，请检查模型服务或切换示例。</p>}
        </div>
        {ready.length > 0 && selectedIds.length === 0 && (
          <p className="px-5 pb-3 text-sm text-amber-800" role="status">尚未选择可用模型，请勾选至少一项或使用快捷组合。</p>
        )}
        <p className="border-t border-rule bg-field px-5 py-3 text-xs leading-relaxed text-muted">
          <span className="font-medium text-ink">提示协议：</span>原版 MedSAM 使用
          {s.boxes.length
            ? `${promptProtocolLabel(s.promptSource, { modelId: "medsam" })}（${s.boxes.length} 框）`
            : "自动生成框"}
          ；SegMoTE 无外部框自动分割。其余模型无需提示。
        </p>
      </Panel>

      <section className="space-y-3" aria-labelledby="comparison-gallery-title">
        <div className="comparison-gallery-heading">
          <div>
            <h2 id="comparison-gallery-title" className="text-lg font-semibold text-ink">分割结果对照</h2>
            <p className="mt-1 text-xs text-muted">滚轮缩放、拖动平移，各视图同步联动。{results.length ? `已显示 ${results.length} 项模型结果。` : "选择模型并运行后，结果将在此显示。"}</p>
          </div>
          <div className="comparison-view-controls">
            <div className="studio-switch" role="group" aria-label="结果显示方式">
              {DISPLAY_MODES.map(([id, label]) => (
                <button key={id} type="button" disabled={id === "error" && !gtImg}
                  aria-pressed={display === id}
                  title={id === "error" && !gtImg ? "需要真实标注 GT 才能查看误差分布" : label}
                  onClick={() => setDisplay(id)}>
                  {label}
                </button>
              ))}
            </div>
            <Button variant="outline" onClick={s.resetViewport}>
              <RotateCcw className="h-4 w-4" /> 复位 ({Math.round(s.zoom * 100)}%)
            </Button>
          </div>
        </div>
        {s.comparing ? (
          <p className="comparison-notice" role="status">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            正在运行所选 {selectedIds.length} 个模型…{results.length > 0 && "下方暂为上次结果，完成后更新。"}
          </p>
        ) : selectionChanged ? (
          <p className="comparison-notice" role="status">模型选择已更新，点击“重新对比”刷新结果；下方保留上次运行结果。</p>
        ) : null}

        {display === "error" && gtImg && results.length > 0 && <ErrorLegend />}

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
            emptyText="请点击上方「选择示例」载入影像"
            {...reference}
          />
          <KonvaViewport
            title="真实标注"
            tag="GT"
            image={gtImg}
            emptyText="未提供真实标注"
            {...reference}
          />
          {results.map((item) => (
            <CompareCard
              key={item.model_id}
              item={item}
              srcImg={srcImg}
              gtImg={gtImg}
              display={display}
            />
          ))}
        </div>

      </section>

      {results.length > 0 && (
        <Panel className="comparison-metrics overflow-hidden">
          <div className="comparison-panel-heading">
            <h2 className="text-lg font-semibold text-ink">单图定量指标对比</h2>
            {gtImg ? (
              <span className="text-xs text-muted">
                仅当前样本，不等同于测试集均分 · ΔDice 对照同系列原版
              </span>
            ) : (
              <span className="text-xs text-muted">未提供 GT，仅显示推理耗时</span>
            )}
          </div>
          <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="单图对比指标表，可横向滚动">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-rule bg-app text-xs text-muted">
                <tr>
                  <th className="px-5 py-2.5 font-medium">模型</th>
                  <th className="px-5 py-2.5 font-medium">提示协议</th>
                  <th className="px-5 py-2.5 font-medium">Dice ↑</th>
                  <th className="px-5 py-2.5 font-medium">相对原版 ΔDice</th>
                  <th className="px-5 py-2.5 font-medium">IoU ↑</th>
                  <th className="px-5 py-2.5 font-medium">Precision ↑</th>
                  <th className="px-5 py-2.5 font-medium">Recall ↑</th>
                  <th className="px-5 py-2.5 font-medium">HD95 ↓ (px)</th>
                  <th className="px-5 py-2.5 font-medium">耗时 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-wash font-mono tabular">
                {results.map((r) => {
                  const isBest =
                    !r.error &&
                    !r.mock &&
                    bestDice != null &&
                    r.metrics?.dice === bestDice &&
                    validDice.length > 1;
                  const improvement = improvementOverOriginal(r, results);
                  const delta = improvement?.delta ?? null;
                  return (
                    <tr key={r.model_id} className={isBest ? "bg-brand-soft/30" : "hover:bg-app"}>
                      <td className="px-5 py-2.5 font-sans font-semibold text-ink">
                        <span className="inline-flex flex-wrap items-center gap-2">
                          {r.model_name ?? r.model_id}
                          {isBest && <Badge variant="brand">Dice 最高</Badge>}
                        </span>
                        {r.error && <p className="text-xs text-rose-700">{r.error}</p>}
                      </td>
                      <td className="px-5 py-2.5">
                        <Badge variant={r.error ? "neutral" : "brand"}>
                          {promptProtocolLabel(r.prompt_source, {
                            modelId: r.model_id,
                            modelName:
                              r.model_name ?? s.models.find((m) => m.id === r.model_id)?.name,
                          })}
                        </Badge>
                      </td>
                      <td
                        className={`px-5 py-2.5 font-semibold ${isBest ? "text-brand" : "text-ink"}`}
                      >
                        {fmtMetric(r.metrics?.dice)}
                      </td>
                      <td className="px-5 py-2.5">
                        {delta == null ? (
                          <span className="text-subtle">—</span>
                        ) : (
                          <div>
                            <span className={delta >= 0 ? "text-emerald-800" : "text-rose-700"}>
                              {delta >= 0 ? "+" : ""}
                              {delta.toFixed(4)}
                            </span>
                            <div className="mt-0.5 whitespace-nowrap font-sans text-xs text-muted">
                              对照：{improvement?.referenceName}
                            </div>
                          </div>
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
              <span className="font-medium text-ink">{m.name}</span>：
              {m.tasks[s.task]?.reason || "暂未就绪"}
            </p>
          ))}
        </details>
      )}
    </main>
  );
}
