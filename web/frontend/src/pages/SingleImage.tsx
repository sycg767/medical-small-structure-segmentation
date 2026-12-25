import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check, ChevronDown, Download, Focus, Hand, Images, Loader2,
  Maximize2, Minimize2, ScanLine, Search, SlidersHorizontal, SquareDashed, Upload, ZoomIn, ZoomOut,
} from "lucide-react";
import { Badge, Button } from "@/components/ui/primitives";
import { SingleImageMetrics } from "@/components/ui/MetricStrip";
import { ErrorLegend } from "@/components/ui/ErrorLegend";
import { SegmentationSettings } from "@/components/ui/SegmentationSettings";
import { ModelSelector } from "@/components/ui/ModelSelector";
import { composeOverlayCanvas, KonvaViewport } from "@/components/viewer/KonvaViewer";
import { cn } from "@/lib/utils";
import { downloadFile } from "@/lib/download";
import { AUTO_BOX_LABEL, promptProtocolLabel } from "@/lib/promptProtocol";
import { useStudio } from "@/stores/useStudio";
import type { TaskId, ModelId } from "@/types";

const tasks = [
  ["chase_db1", "眼底血管"], ["duke_dme", "OCT 积液"],
  ["octa500_faz", "OCTA 中心凹"], ["ultrasound", "超声神经"],
] as const;
const outputs = { highlight: "彩色叠加", mask: "二值掩膜", isolate: "提取目标", contour: "轮廓", error: "误差分布" };
type Display = keyof typeof outputs;

interface Props {
  source: HTMLImageElement | null;
  mask: HTMLImageElement | null;
  gt: HTMLImageElement | null;
  busy: boolean;
  loading: boolean;
  prompting: boolean;
  onUpload: (file?: File) => void;
  onUploadGt: (file?: File) => void;
  onRun: (automatic: boolean) => void;
  onAutoPrompt: () => void;
  boxInput: string;
  onBoxInput: (value: string) => void;
  onAddBox: () => void;
  onExportCsv: () => void;
  onExportJson: () => void;
}

export function SingleImage({
  source, mask, gt, busy, loading, prompting, onUpload, onUploadGt, onRun, onAutoPrompt,
  boxInput, onBoxInput, onAddBox, onExportCsv, onExportJson,
}: Props) {
  const s = useStudio();
  const { display, advanced, promptMode } = s.singleView;
  const setDisplay = (display: Display) => s.setSingleView({ display });
  const setAdvanced = (advanced: boolean) => s.setSingleView({ advanced });
  const setPromptMode = (promptMode: "auto" | "manual") => s.setSingleView({ promptMode });
  const [focus, setFocus] = useState(false);
  const [dragging, setDragging] = useState(false);
  const exportMenu = useRef<HTMLDetailsElement>(null);
  const resultPanel = useRef<HTMLElement>(null);
  const previousResult = useRef(s.result);
  const model = s.models.find(m => m.id === s.model);
  const requiresPrompt = model?.prompt_required ?? false;
  const ready = model?.tasks[s.task]?.available;
  const manual = requiresPrompt && promptMode === "manual";
  const needsBox = manual && !s.boxes.length;
  const activeTool = advanced && !focus && (s.tool !== "box" || manual) ? s.tool : "pan";
  const result = s.result;
  const empty = result?.stats?.pred_pixels === 0;
  const taskName = tasks.find(([id]) => id === s.task)?.[1];
  const dataset = s.datasets.find(d => d.id === s.task);
  const viewport = { zoom: s.zoom, pan: s.pan, onViewportChange: s.setViewport };
  const shownDisplay = display === "error" && !gt ? "highlight" : display;
  const output = useMemo(() => {
    if (!source || !mask) return null;
    if (shownDisplay === "mask") return mask;
    // Isolation and error maps remain meaningful even when overlay opacity is zero.
    const opacity = shownDisplay === "isolate" ? 1 : shownDisplay === "error" ? Math.max(0.72, s.overlayOpacity) : s.overlayOpacity;
    return composeOverlayCanvas(source, mask, gt, shownDisplay, opacity, s.maskColor);
  }, [source, mask, gt, shownDisplay, s.overlayOpacity, s.maskColor]);

  useEffect(() => {
    // Returning to an existing result must not override the page's saved scroll position.
    if (previousResult.current === result) return;
    previousResult.current = result;
    if (result) resultPanel.current?.scrollIntoView({
      block: "nearest",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }, [result]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if (event.key === "Escape") {
        setFocus(false);
        if (exportMenu.current) exportMenu.current.open = false;
      }
      if (event.ctrlKey || event.metaKey || event.altKey ||
          (event.target instanceof Element && event.target.closest("input,select,textarea,[contenteditable=true]"))) return;
      if (event.key.toLowerCase() === "f") setFocus(value => !value);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const changePromptMode = (mode: "auto" | "manual") => {
    setPromptMode(mode);
    if (mode !== promptMode) s.setBoxes(s.boxes, mode);
    s.setTool(mode === "manual" ? "box" : "pan");
    s.setStatus(mode === "manual" ? "已选择手动框选" : "已选择自动生成框");
  };
  const download = (rawMask = false) => {
    if (!output || !result) return;
    const href = rawMask ? result.mask_png : output instanceof HTMLCanvasElement ? output.toDataURL("image/png") : result.mask_png;
    downloadFile(href, [result.task_id, result.model_id, rawMask ? "mask" : shownDisplay].join("_") + ".png");
    if (exportMenu.current) exportMenu.current.open = false;
  };
  const exportMetadata = (kind: "csv" | "json") => {
    if (kind === "csv") onExportCsv(); else onExportJson();
    if (exportMenu.current) exportMenu.current.open = false;
  };
  const notice = s.statusError ? s.statusMsg : ready === false ? model?.tasks[s.task]?.reason
    : s.model === "mock" ? "仅供联调，输出为模拟结果" : null;
  const runLabel = s.running ? "正在分割…" : result ? "重新分割" : "开始分割";
  const resultModel = result ? s.models.find(m => m.id === result.model_id) : null;
  const resultPrompt = promptProtocolLabel(result?.prompt_source, {
    modelId: result?.model_id, modelName: result?.model_name ?? resultModel?.name,
  });

  return (
    <main className={cn("workflow-page", focus && "presenting")}>
      {!focus && <>
        <header className="workflow-heading">
          <div>
            <h1>图像分割</h1>
            <p>选择影像 · 配置模型 · 查看与保存分割结果</p>
          </div>
          <Badge variant={gt ? "pass" : "neutral"}>{gt ? "已提供 GT" : "未提供 GT"}</Badge>
        </header>
        <div className="workflow-setup">
          <section className="workflow-card" aria-labelledby="image-step-title">
            <h2 id="image-step-title"><span className="workflow-step">01</span>选择影像</h2>
            <div className="workflow-image-actions flex flex-wrap gap-2">
              <Button size="lg" disabled={busy} onClick={() => s.setPanel("datasets")}><Images size={16} />选择示例</Button>
              <label className={cn("upload-button", busy && "opacity-50")}>
                <Upload size={16} />上传影像
                <input type="file" className="sr-only" accept=".png,.jpg,.jpeg,.tiff,.tif" disabled={busy}
                  onChange={e => { onUpload(e.target.files?.[0]); e.target.value = ""; }} />
              </label>
            </div>
            <div className="workflow-image-summary">
              <span className="text-xs font-medium text-muted">当前影像</span>
              <p className="break-all font-semibold">{loading ? "正在载入…" : s.sampleLabel || "尚未选择影像"}</p>
              <p className="text-xs text-muted">
                {source ? <>{s.uploaded ? "本地上传" : `${dataset?.name ?? taskName} · ${{ test: "测试集", val: "验证集", train: "训练集" }[s.split]}`}
                  {s.imageSize && ` · ${s.imageSize.width} × ${s.imageSize.height} px`}</> : "支持 PNG、JPEG、TIFF，也可拖放到下方画布。"}
              </p>
            </div>
          </section>
          <section className="workflow-card" aria-labelledby="setup-step-title">
            <h2 id="setup-step-title"><span className="workflow-step">02</span>配置与分割</h2>
            <div className="workflow-model-controls">
              <label className="workflow-field"><span>分割任务</span>
                <select aria-label="分割任务" value={s.task} disabled={busy} onChange={e => {
                  if (e.target.value !== s.task) s.setTask(e.target.value as TaskId);
                }}>{tasks.map(([id, label]) => <option key={id} value={id}>{label}</option>)}</select>
              </label>
              <ModelSelector disabled={busy} />
              <Button variant="brand" size="lg" onClick={() => { setDisplay("highlight"); s.setResult(null); onRun(!manual); }}
                disabled={busy || !source || !ready || needsBox}>
                {s.running ? <Loader2 size={17} className="animate-spin" /> : <ScanLine size={17} />}{runLabel}
              </Button>
            </div>
            <div className="workflow-config-note">
              <p className="min-w-0 text-xs text-muted">
                <span className="block break-words font-medium text-ink">{model?.name ?? "正在连接模型服务…"}</span>
                {!model ? "模型信息载入后可确认提示方式。" : requiresPrompt ? manual ? `手动框选 · ${s.boxes.length} 个框${needsBox ? "，请先在原图框选目标" : ""}` : `${AUTO_BOX_LABEL} · 程序生成目标框后交给模型分割` : promptProtocolLabel("auto", { modelId: model.id, modelName: model.name })}
              </p>
              <Button size="sm" variant="ghost" aria-expanded={advanced} aria-controls="segmentation-settings" onClick={() => setAdvanced(!advanced)}>
                <SlidersHorizontal size={15} />{advanced ? "收起高级设置" : "高级设置"}<ChevronDown size={14} className={advanced ? "rotate-180" : ""} />
              </Button>
            </div>
          </section>
        </div>
        {advanced && <SegmentationSettings busy={busy} prompting={prompting} requiresPrompt={requiresPrompt}
          promptMode={promptMode} onPromptMode={changePromptMode} onAutoPrompt={onAutoPrompt}
          onUploadGt={onUploadGt} boxInput={boxInput} onBoxInput={onBoxInput} onAddBox={onAddBox} />}
      </>}
      {notice && <p role="alert" className={cn("workflow-notice", s.statusError && "workflow-notice-error")}>{notice}</p>}
      <section ref={resultPanel} className="workflow-result" aria-labelledby="result-step-title">
        <header className="workflow-result-heading">
          <div>
            <h2 id="result-step-title"><span className="workflow-step">03</span>查看与保存结果</h2>
            <p className="mt-1 text-xs text-muted">原图与结果同步缩放、平移；显示调整不改变预测掩膜。</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={s.running ? "brand" : result ? "pass" : "neutral"}>
              {s.running ? "分割中" : result ? (result.mock ? "模拟输出" : "分割完成") : "等待分割"}
            </Badge>
            <Button size="sm" variant="ghost" onClick={() => setFocus(!focus)}>
              {focus ? <Minimize2 size={15} /> : <Maximize2 size={15} />}{focus ? "退出演示" : "放大演示"}
            </Button>
          </div>
        </header>
        <div className="workflow-display-toolbar">
          {result ? (
            <div className="studio-switch workflow-display-switch" role="group" aria-label="结果显示">
              {(Object.keys(outputs) as Display[]).map(key => <button key={key} aria-pressed={shownDisplay === key}
                disabled={key === "error" && !gt} title={key === "error" && !gt ? "需要真实标注 GT" : outputs[key]}
                onClick={() => setDisplay(key)}>{outputs[key]}</button>)}
            </div>
          ) : <span className="text-sm font-medium text-muted">原始影像预览</span>}
          <div className="studio-switch workflow-zoom" role="group" aria-label="影像缩放">
            <button aria-label="缩小" title="缩小" onClick={() => s.setViewport(Math.max(0.4, s.zoom / 1.25), s.pan)}><ZoomOut size={16} /></button>
            <button className="font-mono" aria-label="复位缩放" title="复位缩放" onClick={s.resetViewport}>{Math.round(s.zoom * 100)}%</button>
            <button aria-label="放大" title="放大" onClick={() => s.setViewport(Math.min(12, s.zoom * 1.25), s.pan)}><ZoomIn size={16} /></button>
            <button aria-label="适应窗口" title="适应窗口" onClick={s.resetViewport}><Focus size={16} /></button>
          </div>
        </div>
        {result && shownDisplay === "error" && <ErrorLegend />}
        {advanced && !focus && <div className="workflow-view-tools" role="group" aria-label="影像工具">
          {([["pan", Hand, "平移"], ["box", SquareDashed, "框选"], ["lens", Search, "放大镜"]] as const).map(([tool, Icon, label]) => (
            <button className="workspace-tool" key={tool} aria-pressed={activeTool === tool} disabled={busy || (tool === "box" && !manual)}
              onClick={() => s.setTool(tool)}><Icon size={15} />{label}</button>
          ))}
          {manual && <span className="ml-2 text-xs text-muted">{s.boxes.length ? `${s.boxes.length} 个提示框` : "请在原图上拖动框选目标"}</span>}
        </div>}
        <div aria-label="影像与分割结果" className={cn("single-view workflow-view", result && "has-result", dragging && "dragging")}
          onDragOver={e => { e.preventDefault(); if (!busy) setDragging(true); }}
          onDragLeave={e => { if (!(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))) setDragging(false); }}
          onDrop={e => { e.preventDefault(); setDragging(false); if (!busy) onUpload(e.dataTransfer.files[0]); }}>
          <KonvaViewport {...viewport} title="原始影像" tag={s.sampleLabel} image={source}
            tool={activeTool} drawBoxes={advanced && !busy && requiresPrompt && !focus}
            boxes={s.boxes} selectedBoxIdx={s.selectedBoxIdx} onAddBox={box => {
              s.addBox(box);
              s.setStatus("已添加手动提示框，可开始分割");
            }}
            emptyTitle={loading ? "载入中…" : "选择一张影像"} emptyText={loading ? "" : "选择上方示例或上传影像，也可将文件拖放到此处"} />
          {result && <KonvaViewport {...viewport} title={result.mock ? "模拟输出" : outputs[shownDisplay]} image={output}
            tag={empty ? "预测掩膜为空" : undefined} kind="result" emptyText="正在绘制结果…" />}
          {(s.running || dragging) && <div className="pointer-events-none absolute inset-0 z-20 grid place-items-center bg-black/45">
            <div role="status" className="flex items-center gap-3 rounded-lg border border-rule bg-panel px-5 py-4 text-sm">
              {s.running ? <Loader2 className="animate-spin text-brand" size={19} /> : <Upload size={19} />}
              {s.running ? s.statusMsg : "松开以载入影像"}
            </div>
          </div>}
        </div>
        {result ? <div className="workflow-result-summary">
          <div className="workflow-summary-heading">
            <h3 className="text-lg font-semibold text-ink">单图评价与导出</h3>
            <span className="text-xs text-muted">仅当前样本，不等同于测试集均分</span>
          </div>
          <div className="workflow-result-meta">
            <div className="min-w-0">
              <p className="break-words text-sm font-semibold"><Check size={15} className="mr-1 inline text-emerald-800" />
                {result.model_name ?? resultModel?.name ?? result.model_id}
              </p>
              <p className="text-xs text-muted">{taskName} · {resultPrompt} · 推理 {result.inference_ms.toFixed(1)} ms · {result.gt_png ? "已提供真实标注" : "未提供真实标注"}</p>
            </div>
          </div>
          <SingleImageMetrics values={result.metrics} />
          <div className="workflow-result-actions">
            <span className="text-xs text-muted">导出保留原图尺寸；掩膜、指标与记录可分别保存。</span>
            <div className="flex flex-wrap gap-2">
              <Button variant="brand" onClick={() => download()} disabled={!output}><Download size={15} />保存当前视图</Button>
              <details ref={exportMenu} className="workflow-export">
                <summary>更多导出<ChevronDown size={14} /></summary>
                <div>
                  <button disabled={!mask} onClick={() => download(true)}>预测掩膜 PNG</button>
                  <button onClick={() => exportMetadata("csv")}>评价指标 CSV</button>
                  <button onClick={() => exportMetadata("json")}>结果记录 JSON</button>
                </div>
              </details>
            </div>
          </div>
        </div> : <p className="workflow-awaiting" role="status">
          {s.running ? "正在分割，请稍候…" : loading ? "正在载入影像…" : needsBox ? "请在高级设置中框选目标，再开始分割。" : source ? "影像已就绪。确认上方任务和模型后，点击“开始分割”。" : "选择影像后，即可配置模型并开始分割。"}
        </p>}
      </section>
    </main>
  );
}
