import type {
  BenchmarkResponse,
  DatasetInfo,
  HealthResponse,
  LoadedSample,
  ModelInfo,
  SampleRow,
  SegmentResult,
  TaskId,
} from "@/types";

async function req<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(
    url,
    body !== undefined
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : undefined
  );
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  health: () => req<HealthResponse>("/api/health"),
  datasets: () => req<{ datasets: DatasetInfo[] }>("/api/datasets"),
  samples: (taskId: TaskId, split = "test", offset = 0, limit = 30) =>
    req<{ available: boolean; total: number; samples: SampleRow[] }>(
      `/api/datasets/${taskId}/samples?split=${split}&offset=${offset}&limit=${limit}`
    ),
  loadSample: (taskId: TaskId, sampleId: string, split = "test") =>
    req<LoadedSample>(
      `/api/datasets/${taskId}/samples/${encodeURIComponent(sampleId)}?split=${split}`
    ),
  models: async () => {
    const response = await req<{ models: ModelInfo[] }>("/api/models");
    return { models: response.models.filter(model => model.web_visible !== false) };
  },
  preview: (image: string) =>
    req<{ image_png: string; width: number; height: number }>("/api/preview", { image }),
  autoPrompt: (task: TaskId, image: string) =>
    req<{ boxes: number[][]; strategy_id: string; source: string }>("/api/auto-prompt", {
      task,
      image,
    }),
  segment: (payload: {
    task: TaskId;
    model: string;
    image: string;
    gt?: string | null;
    boxes?: number[][];
    prompt_source?: string;
  }) => req<SegmentResult>("/api/segment", payload),
  compare: (payload: {
    task: TaskId;
    image: string;
    gt?: string | null;
    boxes?: number[][];
    prompt_source?: string;
    models?: string[];
  }) => req<{ task_id: TaskId; results: SegmentResult[] }>("/api/compare", payload),
  benchmarks: () => req<BenchmarkResponse>("/api/benchmarks"),
};
