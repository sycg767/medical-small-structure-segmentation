import { useEffect } from "react";
import { api } from "@/api/client";
import { StudioNav } from "@/components/layout/StudioNav";
import { Benchmark } from "@/pages/Benchmark";
import { Comparison } from "@/pages/Comparison";
import { Workspace } from "@/pages/Workspace";
import { useStudio } from "@/stores/useStudio";

export function App() {
  const page = useStudio(s => s.page);
  const setBootData = useStudio(s => s.setBootData);
  const setStatus = useStudio(s => s.setStatus);

  useEffect(() => {
    Promise.all([api.health(), api.datasets(), api.models(), api.benchmarks()])
      .then(([health, ds, md, bm]) => {
        setBootData({
          health,
          datasets: ds.datasets,
          models: md.models,
          benchmarks: bm,
        });
      })
      .catch((err) => {
        setStatus(`后端连接失败：${err instanceof Error ? err.message : String(err)}`, true);
      });
  }, [setBootData, setStatus]);

  return (
    <div className="flex h-dvh min-w-0 flex-col overflow-hidden bg-app text-ink">
      <StudioNav />
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto">
        {(page === "workspace" || page === "demo") && <Workspace />}
        {page === "comparison" && <Comparison />}
        {page === "benchmark" && <Benchmark />}
      </div>
    </div>
  );
}

export default App;
