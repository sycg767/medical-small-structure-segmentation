import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check, Box, Scan, Focus, Square, SplitSquareHorizontal, Monitor, X, Keyboard,
  MousePointer2, ScanLine, Undo2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Database,
  Download,
  ImageOff,
  Layers3,
  SlidersHorizontal,
  Filter,
  Grid2x2,
  Hand,
  Loader2,
  PanelBottomClose,
  PanelBottomOpen,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Plus,
  Search,
  Sparkles,
  SquareDashed,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { SingleImage } from "./SingleImage";
import { api } from "@/api/client";
import { Badge, Button } from "@/components/ui/primitives";
import { composeOverlayCanvas, KonvaViewport, useHtmlImage } from "@/components/viewer/KonvaViewer";
import { cn, fmtMetric } from "@/lib/utils";
import { downloadFile } from "@/lib/download";
import { AUTO_BOX_LABEL, isSegmote, PROMPT_FREE_LABEL, promptProtocolLabel } from "@/lib/promptProtocol";
import { useStudio } from "@/stores/useStudio";
import type { ModelId, OverlayMode, SampleRow, TaskId } from "@/types";

const TASK_LABELS: Record<TaskId, string> = {
  chase_db1: "CHASE_DB1 · 视网膜血管",
  duke_dme: "Duke DME · 视网膜积液",
  octa500_faz: "OCTA-500 3M · 中心凹无血管区",
  ultrasound: "Ultrasound · 臂丛神经",
};

const OVERLAY_OPTIONS: [OverlayMode, string][] = [
  ["fill", "掩膜"],
  ["contour", "轮廓"],
  ["error", "误差"],
];

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(new Error("文件读取失败"));
    reader.readAsDataURL(file);
  });
}

export function Workspace() {
  const s = useStudio();
  const [samples, setSamples] = useState<SampleRow[]>([]);
  const split = s.split;
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [posOnly, setPosOnly] = useState(false);
  const activeSampleId = s.uploaded ? "" : s.sampleLabel;
  const [presentation, setPresentation] = useState(false);
  const [loading, setLoading] = useState(false);
  const [prompting, setPrompting] = useState(false);
  const request = useRef(0);
  const [showBrowser, setShowBrowser] = useState(true);
  const [showFilmstrip, setShowFilmstrip] = useState(false);
  const [showInspector, setShowInspector] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<"setup" | "results">("setup");

  const [showExportMenu, setShowExportMenu] = useState(false);
  const [showAddBox, setShowAddBox] = useState(false);
  const [boxInput, setBoxInput] = useState("");
  const [expandedPane, setExpandedPane] = useState<string | null>(null);

  const cursorRef = useRef<HTMLSpanElement>(null);
  const showCursor = useCallback((coord: { x: number; y: number } | null) => {
    // Keep high-frequency pointer updates local to the readout.
    if (cursorRef.current) cursorRef.current.textContent = coord ? `${coord.x}, ${coord.y}` : "—, —";
  }, []);
  const filmstripRef = useRef<HTMLDivElement>(null);
  const busy = loading || prompting || s.running || s.comparing;
  const srcImg = useHtmlImage(s.imageUri);
  const maskImg = useHtmlImage(s.result?.mask_png ?? null);
  const gtImg = useHtmlImage(s.result?.gt_png ?? s.gtUri);

  const overlayCanvas = useMemo(() => {
    if (s.page === "demo" || !srcImg || !maskImg) return null;
    return composeOverlayCanvas(srcImg, maskImg, gtImg, s.overlayMode, s.overlayOpacity, s.maskColor);
  }, [srcImg, maskImg, gtImg, s.page, s.overlayMode, s.overlayOpacity, s.maskColor]);

  const filteredSamples = useMemo(() => {
    return samples.filter((row) => {
      if (posOnly && !row.has_foreground) return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        return (
          row.sample_id.toLowerCase().includes(q) || row.patient_id.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [samples, search, posOnly]);

  useEffect(() => {
    if (s.result) {
      setInspectorTab("results");
    } else {
      setInspectorTab("setup");
      setShowExportMenu(false);
    }
  }, [s.result, s.page]);

  useEffect(() => {
    setExpandedPane(null);
    setShowAddBox(false);
    setBoxInput("");
    showCursor(null);
  }, [s.imageSize, s.model, showCursor]);

  const handleLoadSample = useCallback(
    async (sampleId: string, taskOverride?: TaskId, splitOverride?: "test" | "val" | "train") => {
      const targetTask = taskOverride ?? s.task;
      const targetSplit = splitOverride ?? split;
      const token = ++request.current;
      setLoading(true);
      s.setStatus(`正在载入 ${sampleId}...`);
      try {
        const data = await api.loadSample(targetTask, sampleId, targetSplit);
        if (token !== request.current) return;
        s.setLoadedImage({
          label: data.sample_id,
          imageUri: data.image_png,
          imageB64: data.image_b64,
          width: data.width,
          height: data.height,
          gtUri: data.gt_png,
          gtB64: data.gt_b64,
        });
      } catch (err) {
        if (token === request.current) s.setStatus(err instanceof Error ? err.message : "载入失败", true);
      } finally {
        if (token === request.current) setLoading(false);
      }
    },
    [s.task, split, s.setLoadedImage, s.setStatus]
  );

  useEffect(() => {
    let alive = true;
    setSamples([]);
    setTotal(0);
    setSearch("");
    setPosOnly(false);
    setLoading(false);
    api
      .samples(s.task, split, 0, 100)
      .then((res) => {
        if (!alive) return;
        const list = res.available ? res.samples : [];
        setSamples(list);
        setTotal(res.total);
        if (list.length > 0 && !useStudio.getState().imageUri) {
          handleLoadSample(list[0].sample_id, s.task, split);
        }
      })
      .catch(() => {
        if (alive) setSamples([]);
      });
    return () => {
      alive = false;
      request.current++;
    };
  }, [s.task, split]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if (e.key === "Escape") {
        setPresentation(false);
        setExpandedPane(null);
        setShowExportMenu(false);
      }
      if (
        busy || e.metaKey || e.ctrlKey || e.altKey ||
        document.activeElement?.closest("input,select,textarea,[contenteditable=true]")
      ) {
        return;
      }
      if (s.page === "workspace" && e.key.toLowerCase() === "f") setPresentation(v => !v);
      if (document.activeElement?.closest("button,summary")) return;
      if (!filteredSamples.length || (s.page === "demo" && s.uploaded)) return;
      const idx = filteredSamples.findIndex((r) => r.sample_id === activeSampleId);
      if (e.key === "ArrowDown" || e.key === "ArrowRight") {
        const next = filteredSamples[(idx + 1) % filteredSamples.length];
        if (next) handleLoadSample(next.sample_id);
      } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
        const prev =
          filteredSamples[(idx - 1 + filteredSamples.length) % filteredSamples.length];
        if (prev) handleLoadSample(prev.sample_id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [filteredSamples, activeSampleId, handleLoadSample, busy, s.page, s.uploaded]);

  const loadMore = async () => {
    const token = ++request.current;
    setLoading(true);
    try {
      const batch = await api.samples(s.task, split, samples.length, 100);
      if (token === request.current) setSamples([...samples, ...batch.samples]);
    } catch {
      if (token === request.current) s.setStatus("无法读取更多病例", true);
    } finally {
      if (token === request.current) setLoading(false);
    }
  };

  const handleUploadImage = async (file: File | undefined) => {
    if (!file) return;
    const token = ++request.current;
    setLoading(true);
    try {
      const b64 = await fileToBase64(file);
      const preview = await api.preview(b64);
      if (request.current !== token) return;
      s.setLoadedImage({
        label: file.name,
        uploaded: true,
        imageUri: preview.image_png,
        imageB64: b64,
        width: preview.width,
        height: preview.height,
      });
    } catch (err) {
      if (request.current === token) s.setStatus(err instanceof Error ? err.message : "原图解码失败", true);
    } finally {
      if (request.current === token) setLoading(false);
    }
  };

  const handleUploadGt = async (file: File | undefined) => {
    if (!file) return;
    try {
      const b64 = await fileToBase64(file);
      if (s.imageSize !== useStudio.getState().imageSize) return;
      s.setGt(`data:image/png;base64,${b64}`, b64);
      s.setStatus(`已附加真实标注 ${file.name}`);
    } catch (err) {
      s.setStatus(err instanceof Error ? err.message : "标注读取失败", true);
    }
  };

  const handleAutoPrompt = async () => {
    if (!s.imageB64) {
      s.setStatus("请先选择或上传医学影像", true);
      return;
    }
    setPrompting(true);
    const token = ++request.current;
    s.setStatus("正在生成 MedSAM 自动提示框...");
    try {
      const res = await api.autoPrompt(s.task, s.imageB64);
      if (request.current !== token) return;
      s.setBoxes(res.boxes, "auto");
      s.setTool("pan");
      s.setLayout("single");
      setExpandedPane(null);
      s.setStatus(`已生成 ${res.boxes.length} 个自动提示框（${res.strategy_id}）`);
    } catch (err) {
      if (request.current === token) s.setStatus(err instanceof Error ? err.message : "自动提示生成失败", true);
    } finally {
      setPrompting(false);
    }
  };

  const handleAddManualBox = () => {
    const nums = boxInput
      .split(/[,\s]+/)
      .filter(Boolean)
      .map(Number);
    if (nums.length !== 4 || nums.some((n) => !Number.isInteger(n))) {
      s.setStatus("请输入 4 个整数坐标：x0,y0,x1,y1", true);
      return;
    }
    const [x0, y0, x1, y1] = nums;
    if (!s.imageSize || Math.min(...nums) < 0 || x0 === x1 || y0 === y1 ||
        Math.max(x0, x1) > s.imageSize.width || Math.max(y0, y1) > s.imageSize.height) {
      s.setStatus("提示框须位于原图内，且宽高均大于 0", true);
      return;
    }
    s.addBox([
      Math.min(nums[0], nums[2]),
      Math.min(nums[1], nums[3]),
      Math.max(nums[0], nums[2]),
      Math.max(nums[1], nums[3]),
    ]);
    setBoxInput("");
    setShowAddBox(false);
    s.setStatus("已添加手动提示框，可开始分割");
  };

  const isPromptModel = s.model === "medsam" || s.model === "medsam_ft";
  const currentModel = s.models.find(m => m.id === s.model);
  const usesExternalBox = isPromptModel && !isSegmote({ modelName: currentModel?.name });

  const modelStatus = s.models.find(m => m.id === s.model)?.tasks[s.task];
  const needsPrompt = usesExternalBox && !s.boxes.length && s.promptSource === "manual";
  const handleRun = async (automatic = false) => {
    if (!s.imageB64) return;
    s.setRunning(true);
    s.setStatus(automatic && usesExternalBox ? "正在自动生成框…" : "正在分割影像…");
    try {
      const auto = automatic && isPromptModel;
      const boxes = auto ? (await api.autoPrompt(s.task, s.imageB64)).boxes : s.boxes;
      const source = auto ? "auto" : s.promptSource;
      s.setStatus("正在分割影像…");
      const res = await api.segment({
        task: s.task,
        model: s.model,
        image: s.imageB64,
        gt: s.gtB64,
        boxes: isPromptModel ? boxes : [],
        prompt_source: isPromptModel ? source : "none",
      });
      const current = useStudio.getState();
      if (s.imageSize !== current.imageSize || s.boxes !== current.boxes || s.gtB64 !== current.gtB64 || s.model !== current.model) return;
      if (auto) s.setBoxes(boxes, "auto");
      s.setResult(res);
      if (automatic || s.layout === "single") s.setLayout("dual");
      s.setTool("pan");
      setExpandedPane(null);
      setInspectorTab("results");
      s.setStatus(`分割完成 · ${res.inference_ms.toFixed(1)} ms`);
    } catch (err) {
      if (s.imageSize === useStudio.getState().imageSize) s.setStatus(err instanceof Error ? err.message : "推理失败", true);
    } finally {
      s.setRunning(false);
    }
  };

  const exportFile = (href: string, filename: string) => {
    downloadFile(href, filename);
    setShowExportMenu(false);
  };

  const exportJson = () => {
    if (!s.result) return;
    const { mask_png, gt_png, ...meta } = s.result;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(meta, null, 2)], { type: "application/json" })
    );
    exportFile(url, `${s.task}_${s.model}_result.json`);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const exportCsv = () => {
    if (!s.result) return;
    const m = s.result.metrics;
    const rows = [
      ["task_id", "model_id", "prompt_source", "inference_ms", "dice", "iou", "precision", "recall", "hd95"],
      [
        s.result.task_id,
        s.result.model_id,
        s.result.prompt_source,
        s.result.inference_ms.toFixed(2),
        m?.dice ?? "",
        m?.iou ?? "",
        m?.precision ?? "",
        m?.recall ?? "",
        m?.hd95 ?? "",
      ],
    ];
    const url = URL.createObjectURL(
      new Blob([rows.map((r) => r.join(",")).join("\n") + "\n"], { type: "text/csv;charset=utf-8" })
    );
    exportFile(url, `${s.task}_${s.model}_metrics.csv`);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const canRun =
    Boolean(s.imageB64 && modelStatus?.available) && !busy && !needsPrompt;
  const sampleIndex = filteredSamples.findIndex(row => row.sample_id === activeSampleId);
  const step = (n: number) => {
    const row = filteredSamples[(sampleIndex + n + filteredSamples.length) % filteredSamples.length];
    if (row) handleLoadSample(row.sample_id);
  };
  const viewport = { zoom: s.zoom, pan: s.pan, onViewportChange: s.setViewport, tool: s.tool, onCursor: showCursor };
  const single = s.layout === "single" || s.layout === "swipe";
  const singleOverlay = s.layout === "single" && s.result && s.tool !== "box";
  const manual = () => {
    setExpandedPane(null);
    s.setTool("box");
    if (s.layout === "swipe") s.setLayout("dual");
  };

  if (s.page === "demo") {
    return (
      <SingleImage source={srcImg} mask={maskImg} gt={gtImg} busy={busy} loading={loading} prompting={prompting}
        onUpload={handleUploadImage} onUploadGt={handleUploadGt} onRun={handleRun} onAutoPrompt={handleAutoPrompt}
        boxInput={boxInput} onBoxInput={setBoxInput} onAddBox={handleAddManualBox}
        onExportCsv={exportCsv} onExportJson={exportJson} />
    );
  }

  return (
    <main className={cn("workspace-shell", presentation && "presenting")}>
      <h1 className="sr-only">多视图工作台</h1>
      <div className="workspace-body">
        {showBrowser && !presentation && (
          <aside className="workspace-panel workspace-cases" aria-labelledby="case-list-title">
            <div className="workspace-panel-heading">
              <Database size={16} className="text-brand" />
              <h2 id="case-list-title">病例列表</h2>
              <span className="ml-auto rounded-md bg-wash px-2 py-0.5 text-xs font-medium text-muted tabular">{filteredSamples.length} 张</span>
            </div>

            <div className="space-y-2.5 p-3">
              <label className="select-field">
                <select aria-label="影像任务" value={s.task} disabled={busy}
                  onChange={e => s.setTask(e.target.value as TaskId)}>
                  {(Object.keys(TASK_LABELS) as TaskId[]).map(task => (
                    <option key={task} value={task}>{TASK_LABELS[task]}</option>
                  ))}
                </select>
                <ChevronDown size={14} />
              </label>
              <div className="flex gap-1.5">
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
                  <input
                    type="text"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    aria-label="搜索病例"
                    placeholder="搜索病例…"
                    className="h-8 w-full rounded-md border border-rule bg-app pr-2 pl-8 text-xs text-ink placeholder:text-subtle focus:border-brand focus:bg-field focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => setPosOnly((v) => !v)}
                  title="仅显示含前景样本"
                  aria-label="仅显示含前景样本"
                  aria-pressed={posOnly}
                  className={cn(
                    "flex h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors",
                    posOnly
                      ? "border-brand bg-brand-soft text-brand"
                      : "border-rule bg-field text-muted hover:bg-wash"
                  )}
                >
                  <Filter className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="grid grid-cols-3 rounded-md bg-app p-0.5 text-xs font-medium">
                {(
                  [
                    ["test", "测试集"],
                    ["val", "验证集"],
                    ["train", "训练集"],
                  ] as const
                ).map(([sp, label]) => (
                  <button
                    key={sp}
                    type="button"
                    disabled={busy} onClick={() => split !== sp && s.setTask(s.task, sp)}
                    aria-pressed={split === sp}
                    className={cn(
                      "rounded py-1.5 transition-colors",
                      split === sp
                        ? "bg-field text-brand shadow-sm"
                        : "text-muted hover:text-ink"
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="case-list min-h-0 flex-1 space-y-1 overflow-y-auto px-2 pb-2">
              {!filteredSamples.length && (
                <div className="rounded-md border border-dashed border-rule bg-app px-3 py-3.5 text-center">
                  <ImageOff size={19} className="mx-auto text-subtle" />
                  <p className="mt-2 text-xs font-semibold text-ink">{search.trim() || posOnly ? "未找到匹配病例" : "当前划分无可用病例"}</p>
                  <p className="mt-1 text-xs leading-5 text-muted">{search.trim() || posOnly ? "可调整搜索词或筛选条件。" : "可切换划分或上传原图。"}</p>
                </div>
              )}
              {filteredSamples.map((row) => {
                const selected = activeSampleId === row.sample_id;
                return (
                  <button
                    key={row.sample_id}
                    type="button"
                    disabled={busy} title={row.sample_id} onClick={() => handleLoadSample(row.sample_id)}
                    aria-pressed={selected}
                    className={cn(
                      "case-row flex w-full items-center gap-3 rounded-md p-2 text-left transition-colors",
                      selected ? "bg-brand-soft ring-1 ring-inset ring-brand-line" : "hover:bg-field"
                    )}
                  >
                    <img
                      src={`/api/datasets/${s.task}/samples/${encodeURIComponent(row.sample_id)}/thumb?split=${split}`}
                      alt={row.sample_id}
                      loading="lazy"
                      className="size-12 shrink-0 rounded bg-[#16181A] object-contain"
                    />
                    <div className="min-w-0 flex-1">
                      <div
                        className={cn(
                          "truncate text-sm font-semibold",
                          selected ? "text-brand" : "text-ink"
                        )}
                      >
                        {row.sample_id}
                      </div>
                      <div className="mt-1 font-mono text-xs text-subtle">
                        {row.width} × {row.height}
                      </div>
                    </div>
                    {selected && (
                      <Check className="size-4 shrink-0 text-brand" />
                    )}
                  </button>
                );
              })}
              {samples.length < total && (
                <Button size="sm" disabled={busy} className="w-full shrink-0" onClick={loadMore}>
                  加载更多 · {samples.length}/{total}
                </Button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5 border-t border-rule p-2.5">
              <label className="flex h-9 cursor-pointer items-center justify-center gap-1.5 rounded-md border border-rule bg-field text-xs font-medium text-ink hover:bg-wash focus-within:outline focus-within:outline-2 focus-within:outline-brand">
                <Upload className="h-3.5 w-3.5 text-brand" />
                <span>上传原图</span>
                <input
                  type="file" disabled={busy}
                  accept=".png,.jpg,.jpeg,.tif,.tiff"
                  className="sr-only"
                  onChange={(e) => handleUploadImage(e.target.files?.[0])}
                />
              </label>
              <label className="flex h-9 cursor-pointer items-center justify-center gap-1.5 rounded-md border border-rule bg-field text-xs font-medium text-ink hover:bg-wash focus-within:outline focus-within:outline-2 focus-within:outline-brand">
                <Upload className="h-3.5 w-3.5 text-brand" />
                <span>上传 GT</span>
                <input
                  type="file" disabled={busy || !s.imageUri}
                  accept=".png,.tif,.tiff"
                  className="sr-only"
                  onChange={(e) => handleUploadGt(e.target.files?.[0])}
                />
              </label>
            </div>
          </aside>
        )}


        <section className="flex min-h-0 min-w-0 flex-1 flex-col" aria-label="影像视图">
          <div className="viewer-tools">
            <div className="tool-cluster" role="group" aria-label="影像工具">
              {([["pan", Hand, "平移"], ["box", SquareDashed, "框选"], ["lens", Search, "放大镜"]] as const)
                .map(([tool, Icon, label]) => (
                  <button key={tool} className="workspace-tool" aria-label={label} title={tool === "lens" ? "局部放大 3×" : label}
                    aria-pressed={s.tool === tool && (tool !== "box" || usesExternalBox)} disabled={tool === "box" && (!usesExternalBox || busy)}
                    onClick={() => tool === "box" ? manual() : s.setTool(tool)}>
                    <Icon size={16} /><span className="tool-text">{label}</span>
                  </button>
                ))}
              <i />
              <button className="workspace-tool" title="缩小" aria-label="缩小" onClick={() => s.setViewport(Math.max(0.4, s.zoom / 1.25), s.pan)}><ZoomOut size={16} /></button>
              <button className="workspace-tool min-w-[48px] font-mono" title="复位视图" aria-label="复位视图" onClick={s.resetViewport}>{Math.round(100*s.zoom)}%</button>
              <button className="workspace-tool" title="放大" aria-label="放大" onClick={() => s.setViewport(Math.min(12, s.zoom * 1.25), s.pan)}><ZoomIn size={16} /></button>
              <button className="workspace-tool" title="适应窗口" aria-label="适应窗口" onClick={s.resetViewport}><Focus size={16} /></button>
            </div>
            <div className="tool-cluster" role="group" aria-label="视图布局">
              {([["single", Square, "单视图"], ["dual", Columns2, "双视图"], ["quad", Grid2x2, "四视图"], ["swipe", SplitSquareHorizontal, "卷帘对比"]] as const)
                .map(([layout, Icon, label]) => (
                  <button key={layout} className="workspace-tool" aria-label={label}
                    title={layout === "swipe" && !overlayCanvas ? "分割后可卷帘对比" : label}
                    disabled={layout === "swipe" && !overlayCanvas} aria-pressed={s.layout === layout}
                    onClick={() => { setExpandedPane(null); s.setLayout(layout); }}>
                    <Icon size={16} />
                  </button>
                ))}
              <i />
              <button className="workspace-tool" aria-pressed={presentation} title="演示模式 (F / Esc)" aria-label="演示模式"
                onClick={() => setPresentation(v => !v)}>{presentation ? <X size={17} /> : <Monitor size={17} />}</button>
            </div>
          </div>
          <div className={cn("workspace-views", (single || expandedPane) && "workspace-views-expanded")}>
            {(!expandedPane || expandedPane === "source") && (
              <KonvaViewport {...viewport}
                title={s.layout === "swipe" && overlayCanvas ? "原图 / 叠加" : singleOverlay ? "分割叠加" : "原始影像"}
                tag={s.sampleLabel} caption={s.imageSize ? `${s.imageSize.width} × ${s.imageSize.height} px` : undefined}
                image={singleOverlay ? overlayCanvas : srcImg}
                swipeImage={s.layout === "swipe" ? overlayCanvas : null}
                emptyTitle={loading ? "正在载入影像" : "未载入影像"}
                emptyText={loading ? "" : "选择病例或上传原图"}
                drawBoxes={usesExternalBox && !busy && !singleOverlay && (s.layout !== "swipe" || s.tool === "box")}
                boxes={s.boxes} selectedBoxIdx={s.selectedBoxIdx} onAddBox={s.addBox}
                expanded={expandedPane === "source"}
                onToggleExpand={single ? undefined : () => setExpandedPane(p => p === "source" ? null : "source")}
              />
            )}
            {!single && (!expandedPane || expandedPane === "overlay") && (
              <KonvaViewport {...viewport}
                title={s.overlayMode === "error" ? "误差分析" : "分割叠加"} kind="result"
                tag={s.result?.metrics ? "Dice " + fmtMetric(s.result.metrics.dice) : undefined}
                image={overlayCanvas} emptyTitle={s.running ? "正在分割" : "等待分割结果"}
                emptyText={needsPrompt ? "先手动框选目标或自动生成框" : "执行分割后在此查看叠加结果"}
                expanded={expandedPane === "overlay"}
                onToggleExpand={() => setExpandedPane(p => p === "overlay" ? null : "overlay")}
              />
            )}
            {s.layout === "quad" && (!expandedPane || expandedPane === "gt") && (
              <KonvaViewport {...viewport} title="真实标注 (GT)" image={gtImg}
                emptyText="未提供真实标注" expanded={expandedPane === "gt"}
                onToggleExpand={() => setExpandedPane(p => p === "gt" ? null : "gt")} />
            )}
            {s.layout === "quad" && (!expandedPane || expandedPane === "mask") && (
              <KonvaViewport {...viewport} title="预测二值掩膜" image={maskImg}
                emptyText="等待分割输出" expanded={expandedPane === "mask"}
                onToggleExpand={() => setExpandedPane(p => p === "mask" ? null : "mask")} />
            )}
          </div>
          <div className="viewport-bar">
            <div className="flex items-center gap-0.5">
            <Button
              variant="ghost" size="icon" title="病例列表" aria-label="病例列表" aria-pressed={showBrowser}
              onClick={() => {
                if (!showBrowser) setShowFilmstrip(false);
                setShowBrowser(!showBrowser);
              }}
            >
              {showBrowser ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
            </Button>
            <Button
              variant="ghost" size="icon" title="底部胶片栏" aria-label="底部胶片栏" aria-pressed={showFilmstrip}
              onClick={() => {
                setShowFilmstrip(!showFilmstrip);
                if (!showFilmstrip) setShowBrowser(false);
              }}
            >
              {showFilmstrip ? <PanelBottomClose size={16} /> : <PanelBottomOpen size={16} />}
            </Button>
            <Button
              variant="ghost" size="icon" title="分割面板" aria-label="分割面板" aria-pressed={showInspector}
              onClick={() => setShowInspector(!showInspector)}
            >
              {showInspector ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}
            </Button>

            </div>
            <div className="flex items-center gap-1.5">
              <button className="workspace-tool" aria-label="上一张" disabled={busy || !filteredSamples.length} onClick={() => step(-1)}><ChevronLeft size={16} /></button>
              <span className="font-mono text-xs text-muted">{sampleIndex < 0 ? "—" : sampleIndex + 1} / {filteredSamples.length}</span>
              <button className="workspace-tool" aria-label="下一张" disabled={busy || !filteredSamples.length} onClick={() => step(1)}><ChevronRight size={16} /></button>
            </div>
            <span className="flex w-28 items-center justify-end gap-1.5 font-mono text-xs text-muted">
              <Scan size={14}/><span ref={cursorRef}>—, —</span> px
            </span>
          </div>
          {!presentation && showFilmstrip && filteredSamples.length > 0 && (
            <div className=" flex items-center gap-2 rounded-md border border-rule bg-field px-3 py-2">
              <button
                type="button"
                aria-label="向前滚动胶片栏"
                onClick={() => filmstripRef.current?.scrollBy({ left: -240, behavior: "smooth" })}
                className="flex h-12 w-6 shrink-0 items-center justify-center rounded-md text-subtle hover:bg-wash"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
              <div ref={filmstripRef} className="flex flex-1 gap-2 overflow-x-auto pb-0.5">
                {filteredSamples.map((row) => {
                  const selected = activeSampleId === row.sample_id;
                  return (
                    <button
                      key={row.sample_id}
                      type="button"
                      disabled={busy} onClick={() => handleLoadSample(row.sample_id)}
                      className="flex shrink-0 flex-col items-center gap-1"
                    >
                      <div
                        className={cn(
                          "overflow-hidden rounded-md p-0.5",
                          selected ? "ring-2 ring-brand" : "ring-1 ring-rule"
                        )}
                      >
                        <img
                          src={`/api/datasets/${s.task}/samples/${encodeURIComponent(row.sample_id)}/thumb?split=${split}`}
                          alt={row.sample_id}
                          loading="lazy"
                          className="h-11 w-11 rounded-md bg-[#16181A] object-cover"
                        />
                      </div>
                      <span
                        className={cn(
                          "max-w-[56px] truncate text-[10px]",
                          selected ? "font-semibold text-brand" : "text-muted"
                        )}
                      >
                        {row.sample_id}
                      </span>
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                aria-label="向后滚动胶片栏"
                onClick={() => filmstripRef.current?.scrollBy({ left: 240, behavior: "smooth" })}
                className="flex h-12 w-6 shrink-0 items-center justify-center rounded-md text-subtle hover:bg-wash"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          )}
        </section>


        {showInspector && !presentation && (
          <aside className="workspace-panel workspace-inspector" aria-labelledby="inspector-title">
            <h2 id="inspector-title" className="sr-only">分割面板</h2>
            <div className="border-b border-rule px-4 pt-4">
              <div className="flex">
                {(
                  [
                    ["setup", "分割配置"],
                    ["results", "结果分析"],
                  ] as const
                ).map(([tab, label]) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setInspectorTab(tab)}
                    aria-pressed={inspectorTab === tab}
                    className={cn(
                      "relative flex flex-1 items-center justify-center gap-2 pb-3.5 text-sm font-semibold transition-colors",
                      inspectorTab === tab
                        ? "text-brand"
                        : "text-muted hover:text-ink"
                    )}
                  >
                    {tab === "setup" ? <SlidersHorizontal size={15} /> : <ScanLine size={15} />}<span>{label}</span>
                    {tab === "results" && s.result && (
                      <span className="ml-1.5 inline-block h-1.5 w-1.5 rounded-full bg-emerald-500 align-middle" />
                    )}
                    {inspectorTab === tab && (
                      <span className="absolute right-0 bottom-0 left-0 h-0.5 rounded-full bg-brand" />
                    )}
                  </button>
                ))}
              </div>
            </div>

            <div className="inspector-content min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
              {inspectorTab === "setup" ? (
                <>
                  <div>
                    <div className="field-label">分割模型</div>
                    <label className="select-field">
                      <Box size={16} />
                      <select
                        aria-label="分割模型"
                        value={s.model}
                        onChange={(e) => s.setModel(e.target.value as ModelId)}
                        disabled={busy}
                      >
                        {s.models.length === 0 && <option value={s.model}>MedSAM</option>}
                        {s.models.map((model) => {
                          const available = model.tasks[s.task]?.available;
                          return (
                            <option key={model.id} value={model.id} disabled={!available}>
                              {model.name}{available ? "" : "（不可用）"}
                            </option>
                          );
                        })}
                      </select>
          
                      <ChevronDown size={15} />
                    </label>
                    {modelStatus && !modelStatus.available && <p className="mt-2 text-xs text-amber-800">{modelStatus.reason}</p>}
                    {s.model === "mock" && <p className="mt-2 text-xs text-amber-800">模拟输出，仅供联调</p>}
                  </div>
                  {usesExternalBox ? (
                    <div className="space-y-3">
                      <div className="field-label">提示方式</div>
                      <div className="grid grid-cols-2 gap-2">
                        <button
                          type="button"
                          disabled={busy} onClick={manual}
                          className={cn(
                            "flex h-9 items-center justify-center gap-2 rounded-md border text-sm font-medium transition-colors",
                            s.tool === "box"
                              ? "border-brand bg-brand-soft text-brand"
                              : "border-rule bg-field text-muted hover:bg-app"
                          )}
                        >
                          <SquareDashed className="h-4 w-4" />
                          手动框选
                        </button>
                        <button
                          type="button"
                          onClick={handleAutoPrompt}
                          disabled={busy || !s.imageB64}
                          className={cn(
                            "flex h-9 items-center justify-center gap-2 rounded-md border text-sm font-medium transition-colors disabled:opacity-45",
                            s.promptSource === "auto" && s.tool !== "box"
                              ? "border-brand bg-brand-soft text-brand"
                              : "border-rule bg-field text-muted hover:bg-app"
                          )}
                        >
                          <Sparkles className="h-4 w-4" />
                          {AUTO_BOX_LABEL}
                        </button>
                      </div>

                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-muted">
                            提示框 <span className="ml-1 rounded bg-wash px-1.5 font-mono text-muted">{s.boxes.length}</span>
                          </span>
                          <div className="flex gap-1">
                            {!!s.boxes.length && (
                              <button className="workspace-tool !size-6 !min-w-6" disabled={busy} onClick={() => s.removeBox(s.boxes.length - 1)} aria-label="撤销上一个框" title="撤销">
                                <Undo2 size={14}/>
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => setShowAddBox((v) => !v)}
                              disabled={busy || !s.imageUri} title="手动输入坐标"
                              aria-label="手动输入坐标"
                              className="flex h-6 w-6 items-center justify-center rounded-md border border-rule bg-field text-muted hover:bg-wash"
                            >
                              <Plus className="h-3.5 w-3.5" />
                            </button>
                            {s.boxes.length > 0 && (
                              <button
                                type="button"
                                onClick={() => s.setBoxes([], "manual")}
                                disabled={busy} title="清空全部框"
                                aria-label="清空全部框"
                                className="flex h-6 w-6 items-center justify-center rounded-md border border-rule bg-field text-muted hover:bg-rose-500/10 hover:text-rose-700"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </div>
                        </div>

                        {showAddBox && (
                          <div className="flex gap-1.5">
                            <input
                              type="text"
                              value={boxInput}
                              onChange={(e) => setBoxInput(e.target.value)}
                              aria-label="提示框坐标"
                              placeholder="x0,y0,x1,y1"
                              className="h-8 min-w-0 flex-1 rounded-md border border-rule bg-app px-2.5 font-mono text-xs focus:border-brand focus:bg-field focus:outline-none"
                            />
                            <Button size="sm" variant="brand" disabled={busy} onClick={handleAddManualBox}>
                              添加
                            </Button>
                          </div>
                        )}

                        {s.boxes.length === 0 ? (
                          <div className="box-hint">
                            <MousePointer2 size={16} className="shrink-0 text-brand" />
                            {s.promptSource === "auto" ? "自动生成框未检出候选区域，可执行空框推理" : "在原图上拖动鼠标框选目标"}
                          </div>
                        ) : (
                          <div className="max-h-40 space-y-1.5 overflow-y-auto">
                            {s.boxes.map((b, idx) => (
                              <div
                                key={idx}
                                onMouseEnter={() => s.setSelectedBoxIdx(idx)}
                                onMouseLeave={() => s.setSelectedBoxIdx(-1)}
                                className="flex items-center justify-between rounded-md border border-rule bg-app px-3 py-2 text-xs hover:border-brand/50"
                              >
                                <div className="min-w-0">
                                  <div className="font-medium text-ink">提示框 {idx + 1}</div>
                                  <div className="truncate font-mono text-xs text-subtle">
                                    [{b.join(", ")}]
                                  </div>
                                </div>
                                <button
                                  type="button"
                                  aria-label={"移除提示框 " + (idx + 1)} disabled={busy} onClick={() => s.removeBox(idx)}
                                  className="rounded p-1 text-subtle hover:bg-rose-500/10 hover:text-rose-700"
                                >
                                  <Trash2 className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-md border border-rule bg-app p-3.5 text-xs text-muted">
                      {isSegmote({ modelName: currentModel?.name }) ? `${PROMPT_FREE_LABEL}。` : "当前模型无需边界框提示。"}直接点击下方 <strong>执行分割</strong> 即可执行分割推理。
                    </div>
                  )}

                </>
              ) : (

                <div className="space-y-4">
                  {!s.result ? (
                    <div className="rounded-md border border-dashed border-rule p-6 text-center text-xs text-subtle">
                      尚未执行推理，点击下方 <strong>执行分割</strong> 后自动展示结果。
                    </div>
                  ) : (
                    <>
                      <div className="rounded-md border border-brand/20 bg-brand-soft/60 px-4 py-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-brand">Dice 系数 ↑</span>
                          <Badge variant="brand">
                            {promptProtocolLabel(s.result.prompt_source, {
                              modelId: s.result.model_id,
                              modelName: s.result.model_name ?? s.models.find(m => m.id === s.result?.model_id)?.name,
                            })}
                          </Badge>
                        </div>
                        <div className="mt-1 font-mono text-[36px] font-bold tracking-tight text-ink tabular">
                          {s.result.metrics ? s.result.metrics.dice.toFixed(4) : "不可评价"}
                        </div>
                        {!s.result.metrics && (
                          <div className="mt-1 text-xs text-muted">
                            缺少真实标注 (GT)，仅输出分割掩膜
                          </div>
                        )}
                      </div>

                      <div className="divide-y divide-wash text-sm">
                        {[
                          ["IoU ↑", fmtMetric(s.result.metrics?.iou)],
                          ["Precision ↑", fmtMetric(s.result.metrics?.precision)],
                          ["Recall ↑", fmtMetric(s.result.metrics?.recall)],
                          ["HD95 (px) ↓", fmtMetric(s.result.metrics?.hd95, 2)],
                          ["推理耗时", `${s.result.inference_ms.toFixed(1)} ms`],
                        ].map(([k, v]) => (
                          <div key={k} className="flex items-center justify-between py-2.5">
                            <span className="text-muted">{k}</span>
                            <span className="font-mono font-semibold text-ink tabular">
                              {v}
                            </span>
                          </div>
                        ))}
                      </div>

                      {s.result.stats && (
                        <div className="space-y-1.5 rounded-md border border-rule bg-app p-3.5 text-xs">
                          <div className="font-semibold text-ink">像素误差分布</div>
                          <div className="flex justify-between text-muted">
                            <span>预测前景占比</span>
                            <span className="font-mono font-medium text-ink">
                              {(s.result.stats.pred_ratio * 100).toFixed(2)}%
                            </span>
                          </div>
                          {s.result.stats.tp_pixels !== undefined && (
                            <>
                              <div className="flex justify-between text-emerald-800">
                                <span>TP 正确分割</span>
                                <span className="font-mono">
                                  {s.result.stats.tp_pixels.toLocaleString()}
                                </span>
                              </div>
                              <div className="flex justify-between text-rose-700">
                                <span>FP 错误分割</span>
                                <span className="font-mono">
                                  {s.result.stats.fp_pixels?.toLocaleString()}
                                </span>
                              </div>
                              <div className="flex justify-between text-amber-800">
                                <span>FN 漏检区域</span>
                                <span className="font-mono">
                                  {s.result.stats.fn_pixels?.toLocaleString()}
                                </span>
                              </div>
                            </>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}

              <div className="space-y-3 border-t border-rule pt-4">
                <h3 className="flex items-center gap-2 text-sm font-semibold"><Layers3 size={15} className="text-brand" />图层显示</h3>
                <div className="grid grid-cols-3 gap-1 rounded-md bg-app p-1" role="group" aria-label="叠加模式">
                  {OVERLAY_OPTIONS.map(([mode, label]) => (
                    <button key={mode} className="rounded py-1.5 text-xs text-muted hover:text-ink aria-pressed:bg-wash aria-pressed:text-brand"
                      disabled={mode === "error" && !s.gtB64} aria-pressed={s.overlayMode === mode} onClick={() => s.setOverlayMode(mode)}>
                      {label}
                    </button>
                  ))}
                </div>
                {s.overlayMode === "error" ? (
                  <div className="flex justify-between text-xs">
                    <span className="text-emerald-800">TP 正确</span>
                    <span className="text-rose-700">FP 误检</span>
                    <span className="text-amber-800">FN 漏检</span>
                  </div>
                ) : (
                  <div className="flex items-center justify-between text-xs text-muted">掩膜颜色
                    <div className="flex gap-2">
                      {([[45,212,191],[96,165,250],[192,132,252],[250,204,21],[251,113,133]] as [number,number,number][]).map((color, index) => (
                        <button key={index} className="swatch" style={{ backgroundColor: "rgb(" + color.join(",") + ")" }}
                          aria-pressed={s.maskColor.join() === color.join()} aria-label={["青绿","蓝色","紫色","黄色","玫红"][index]}
                          onClick={() => s.setMaskColor(color)}/>
                      ))}
                    </div>
                  </div>
                )}
                <label className="flex items-center justify-between gap-3 text-xs text-muted">透明度
                  <input type="range" aria-label="叠加透明度" min="0" max="100" value={Math.round(s.overlayOpacity * 100)}
                    onChange={e => s.setOverlayOpacity(Number(e.target.value)/100)} className="h-1 min-w-0 flex-1 accent-brand"/>
                  <span className="w-9 text-right font-mono text-ink">{Math.round(s.overlayOpacity * 100)}%</span>
                </label>
              </div>
              <div className="flex items-center justify-between border-t border-rule pt-3 text-xs text-muted">
                真实标注 GT
                <Badge variant={s.gtB64 ? "pass" : "neutral"}>{s.gtB64 ? "已配对" : "未提供"}</Badge>
              </div>
            </div>

            <div className="relative grid shrink-0 gap-2 border-t border-rule p-3.5">
              <Button variant="brand" size="lg" onClick={() => handleRun()} disabled={!canRun}
                title={needsPrompt ? "请先手动框选目标或自动生成框" : "执行分割"}>
                {s.running ? <Loader2 size={16} className="animate-spin" /> : <Play size={15} fill="currentColor" />}
                {s.running ? "推理中…" : "执行分割"}
              </Button>
              <Button
                variant="outline"
                size="lg"
                disabled={!s.result}
                onClick={() => setShowExportMenu((v) => !v)}
                className="h-9 w-full justify-center"
              >
                <span className="inline-flex items-center gap-2">
                  <Download className="h-4 w-4 text-muted" />
                  导出结果
                </span>
                <ChevronDown className="h-4 w-4 text-subtle" />
              </Button>
              {showExportMenu && s.result && (
                <div className="absolute right-4 bottom-14 left-4 z-30 rounded-md border border-rule bg-field p-1.5 shadow-xl">
                  <button
                    type="button"
                    onClick={() =>
                      s.result && exportFile(s.result.mask_png, `${s.task}_${s.model}_mask.png`)
                    }
                    className="flex w-full items-center justify-between rounded-md px-3 py-2 text-xs text-ink hover:bg-wash"
                  >
                    <span>预测掩膜 PNG</span>
                    <span className="font-mono text-[10.5px] text-subtle">.png</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      overlayCanvas &&
                      exportFile(
                        overlayCanvas.toDataURL("image/png"),
                        `${s.task}_${s.model}_overlay.png`
                      )
                    }
                    className="flex w-full items-center justify-between rounded-md px-3 py-2 text-xs text-ink hover:bg-wash"
                  >
                    <span>叠加对比图 PNG</span>
                    <span className="font-mono text-[10.5px] text-subtle">.png</span>
                  </button>
                  <button
                    type="button"
                    onClick={exportCsv}
                    className="flex w-full items-center justify-between rounded-md px-3 py-2 text-xs text-ink hover:bg-wash"
                  >
                    <span>评价指标 CSV</span>
                    <span className="font-mono text-[10.5px] text-subtle">.csv</span>
                  </button>
                  <button
                    type="button"
                    onClick={exportJson}
                    className="flex w-full items-center justify-between rounded-md px-3 py-2 text-xs text-ink hover:bg-wash"
                  >
                    <span>完整实验结果 JSON</span>
                    <span className="font-mono text-[10.5px] text-subtle">.json</span>
                  </button>
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
      <footer className="work-status">
        <div className={cn("flex min-w-0 items-center gap-2", s.statusError && "text-rose-700")}>
          <span className={cn("size-1.5 shrink-0 rounded-full",s.statusError ? "bg-rose-400" : busy ? "bg-amber-300" : "bg-brand")} />
          <span role="status" title={s.statusMsg} className="truncate">{s.statusMsg}</span>
        </div>
        <span className="hidden shrink-0 items-center gap-2 md:flex"><Keyboard size={14}/> ← → 切换影像　F 演示模式</span>
        <span className="shrink-0 font-mono">{s.health?.device.toUpperCase() ?? "—"}　/　{s.model === "mock" ? "模拟输出" : "仅供科研"}</span>
      </footer>
    </main>
  );
}
