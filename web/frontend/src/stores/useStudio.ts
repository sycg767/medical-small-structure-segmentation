import { create } from "zustand";
import type { ComparePreset } from "@/lib/modelGroups";
import type {
  BenchmarkResponse,
  DatasetInfo,
  HealthResponse,
  ModelId,
  ModelInfo,
  OverlayMode,
  PageId,
  SegmentResult,
  TaskId,
  ToolMode,
  ViewportLayout,
} from "@/types";

interface SingleView {
  display: "highlight" | "mask" | "isolate" | "contour" | "error";
  advanced: boolean;
  promptMode: "auto" | "manual";
}

interface CompareView {
  display: "highlight" | "mask" | "error";
  preset: ComparePreset | "custom";
  selectedIds: ModelId[];
}

interface BenchmarkView {
  task: TaskId;
  metric: "dice" | "hd95" | "iou";
  chart: "evolution" | "per_task";
  scope: "representative" | "all" | "oracle";
  owner: "ALL" | "A" | "B" | "C";
  registryOpen: boolean;
}

interface StudioState {
  page: PageId;
  panel: "datasets" | "settings" | "models" | "about" | null;
  setPanel: (panel: StudioState["panel"]) => void;
  theme: "dark" | "light";
  health: HealthResponse | null;
  datasets: DatasetInfo[];
  models: ModelInfo[];
  benchmarks: BenchmarkResponse | null;
  // Session-only view preferences survive page unmounts; no medical data is persisted.
  singleView: SingleView;
  compareView: CompareView;
  benchmarkView: BenchmarkView;
  setSingleView: (patch: Partial<SingleView>) => void;
  setCompareView: (patch: Partial<CompareView>) => void;
  setBenchmarkView: (patch: Partial<BenchmarkView>) => void;

  // Workspace state
  task: TaskId;
  model: ModelId;
  split: "test" | "val" | "train";
  sampleLabel: string;
  uploaded: boolean;
  imageUri: string | null;
  imageB64: string | null;
  imageSize: { width: number; height: number } | null;
  gtUri: string | null;
  gtB64: string | null;
  boxes: number[][];
  promptSource: "manual" | "auto";
  selectedBoxIdx: number;

  // Viewer controls
  tool: ToolMode;
  layout: ViewportLayout;
  overlayMode: OverlayMode;
  overlayOpacity: number;
  maskColor: [number, number, number];
  zoom: number;
  pan: { x: number; y: number };
  cursorCoord: { x: number; y: number } | null;

  // Results
  running: boolean;
  statusMsg: string;
  statusError: boolean;
  result: SegmentResult | null;
  history: SegmentResult[];
  compareResults: SegmentResult[];
  comparing: boolean;

  setPage: (p: PageId) => void;
  toggleTheme: () => void;
  setBootData: (data: {
    health: HealthResponse;
    datasets: DatasetInfo[];
    models: ModelInfo[];
    benchmarks: BenchmarkResponse;
  }) => void;
  setTask: (task: TaskId, split?: StudioState["split"]) => void;
  setModel: (model: ModelId) => void;
  setLoadedImage: (payload: {
    label: string;
    uploaded?: boolean;
    imageUri: string;
    imageB64: string;
    width: number;
    height: number;
    gtUri?: string | null;
    gtB64?: string | null;
  }) => void;
  setGt: (gtUri: string | null, gtB64: string | null) => void;
  addBox: (box: number[]) => void;
  setBoxes: (boxes: number[][], source: "manual" | "auto") => void;
  removeBox: (idx: number) => void;
  setSelectedBoxIdx: (idx: number) => void;
  setTool: (tool: ToolMode) => void;
  setLayout: (layout: ViewportLayout) => void;
  setOverlayMode: (mode: OverlayMode) => void;
  setOverlayOpacity: (val: number) => void;
  setMaskColor: (rgb: [number, number, number]) => void;
  setViewport: (zoom: number, pan: { x: number; y: number }) => void;
  resetViewport: () => void;
  setCursorCoord: (c: { x: number; y: number } | null) => void;
  setRunning: (v: boolean) => void;
  setStatus: (msg: string, isError?: boolean) => void;
  setResult: (res: SegmentResult | null) => void;
  setCompareResults: (res: SegmentResult[]) => void;
  setComparing: (v: boolean) => void;
}

export const useStudio = create<StudioState>((set) => ({
  page: "demo",
  panel: null,
  setPanel: (panel) => set({ panel }),
  theme: "dark",
  health: null,
  datasets: [],
  models: [],
  benchmarks: null,
  singleView: { display: "highlight", advanced: false, promptMode: "auto" },
  compareView: { display: "highlight", preset: "all", selectedIds: [] },
  benchmarkView: { task: "chase_db1", metric: "dice", chart: "per_task", scope: "representative", owner: "ALL", registryOpen: false },
  setSingleView: (patch) => set(s => ({ singleView: { ...s.singleView, ...patch } })),
  setCompareView: (patch) => set(s => ({ compareView: { ...s.compareView, ...patch } })),
  setBenchmarkView: (patch) => set(s => ({ benchmarkView: { ...s.benchmarkView, ...patch } })),

  task: "chase_db1",
  model: "medsam",
  split: "test",
  sampleLabel: "",
  uploaded: false,
  imageUri: null,
  imageB64: null,
  imageSize: null,
  gtUri: null,
  gtB64: null,
  boxes: [],
  promptSource: "manual",
  selectedBoxIdx: -1,

  tool: "box",
  layout: "single",
  overlayMode: "fill",
  overlayOpacity: 0.5,
  maskColor: [45, 212, 191],
  zoom: 1,
  pan: { x: 0, y: 0 },
  cursorCoord: null,

  running: false,
  statusMsg: "等待载入影像",
  statusError: false,
  result: null,
  history: [],
  compareResults: [],
  comparing: false,

  setPage: (page) => set({ page, panel: null, cursorCoord: null }),
  toggleTheme: () =>
    set((s) => {
      const next = s.theme === "dark" ? "light" : "dark";
      document.documentElement.classList.toggle("dark", next === "dark");
      document.documentElement.classList.toggle("light", next === "light");
      return { theme: next };
    }),
  setBootData: (data) => set(s => {
    const tuned = data.models.find(m => m.id === "medsam_ft");
    return s.page === "demo" && !s.result && !s.running && tuned?.tasks[s.task]?.available
      ? { ...data, model: "medsam_ft" } : data;
  }),
  setTask: (task, split = "test") =>
    set(s => ({
      model: s.model === "medsam_ft" && !s.models.find(m => m.id === s.model)?.tasks[task]?.available ? "medsam" : s.model,
      task, split,
      singleView: { ...s.singleView, display: "highlight", promptMode: "auto" },
      compareView: { ...s.compareView, display: s.compareView.display === "error" ? "highlight" : s.compareView.display },
      benchmarkView: task !== s.task ? { ...s.benchmarkView, task } : s.benchmarkView,
      // Keep the user's upload if they choose the modality after opening the file.
      ...(s.uploaded && task !== s.task ? {} : {
        uploaded: false, sampleLabel: "", imageUri: null, imageB64: null, imageSize: null,
      }),
      gtUri: null, gtB64: null, cursorCoord: null, selectedBoxIdx: -1,
      promptSource: "manual", overlayMode: "fill", layout: "single",
      boxes: [],
      result: null,
      compareResults: [],
      statusMsg: `已切换任务至 ${task}`,
      statusError: false,
    })),
  setModel: (model) =>
    set(s => ({
      layout: "single",
      model,
      tool: model === "medsam" || model === "medsam_ft" ? "box" : "pan",
      result: null,
      singleView: { ...s.singleView, display: "highlight", promptMode: "auto" },
    })),
  setLoadedImage: ({ label, uploaded = false, imageUri, imageB64, width, height, gtUri = null, gtB64 = null }) =>
    set(s => ({
      sampleLabel: label,
      uploaded,
      layout: "single", cursorCoord: null, overlayMode: "fill",
      imageUri,
      imageB64,
      imageSize: { width, height },
      gtUri,
      gtB64,
      boxes: [],
      promptSource: "manual",
      selectedBoxIdx: -1,
      result: null,
      compareResults: [],
      zoom: 1,
      pan: { x: 0, y: 0 },
      statusMsg: `已载入 ${label} (${width}×${height})`,
      statusError: false,
      singleView: { ...s.singleView, display: "highlight", promptMode: "auto" },
      compareView: { ...s.compareView, display: !gtUri && s.compareView.display === "error" ? "highlight" : s.compareView.display },
    })),
  setGt: (gtUri, gtB64) => set(s => ({
    gtUri, gtB64, result: null, layout: "single", compareResults: [],
    singleView: { ...s.singleView, display: !gtUri && s.singleView.display === "error" ? "highlight" : s.singleView.display },
    compareView: { ...s.compareView, display: !gtUri && s.compareView.display === "error" ? "highlight" : s.compareView.display },
  })),
  addBox: (box) =>
    set((s) => ({
      boxes: [...s.boxes, box], compareResults: [], selectedBoxIdx: -1,
      promptSource: "manual",
      singleView: { ...s.singleView, promptMode: "manual" },
      result: null,
    })),
  setBoxes: (boxes, promptSource) => set(s => ({
    boxes, promptSource, compareResults: [], selectedBoxIdx: -1, result: null,
    singleView: { ...s.singleView, promptMode: promptSource },
  })),
  removeBox: (idx) =>
    set((s) => ({
      compareResults: [], promptSource: "manual",
      singleView: { ...s.singleView, promptMode: "manual" },
      boxes: s.boxes.filter((_, i) => i !== idx),
      selectedBoxIdx: -1,
      result: null,
    })),
  setSelectedBoxIdx: (selectedBoxIdx) => set({ selectedBoxIdx }),
  setTool: (tool) => set({ tool }),
  setLayout: (layout) => set({ layout }),
  setOverlayMode: (overlayMode) => set({ overlayMode }),
  setOverlayOpacity: (overlayOpacity) => set({ overlayOpacity }),
  setMaskColor: (maskColor) => set({ maskColor }),
  setViewport: (zoom, pan) => set({ zoom, pan }),
  resetViewport: () => set({ zoom: 1, pan: { x: 0, y: 0 } }),
  setCursorCoord: (cursorCoord) => set({ cursorCoord }),
  setRunning: (running) => set({ running }),
  setStatus: (statusMsg, statusError = false) => set({ statusMsg, statusError }),
  setResult: (result) =>
    set((s) => ({
      result,
      history: result ? [result, ...s.history].slice(0, 15) : s.history,
    })),
  setCompareResults: (compareResults) => set({ compareResults }),
  setComparing: (comparing) => set({ comparing }),
}));
