import {
  Activity,
  BarChart3,
  Columns2,
  Cpu,
  Database,
  LayoutDashboard,
  Moon,
  Scan,
  Sun,
} from "lucide-react";
import { useStudio } from "@/stores/useStudio";
import type { PageId } from "@/types";
import { cn } from "@/lib/utils";

const NAV_ITEMS: { id: PageId; label: string; icon: typeof Scan }[] = [
  { id: "overview", label: "概览", icon: LayoutDashboard },
  { id: "workspace", label: "分割工作台", icon: Scan },
  { id: "comparison", label: "多模型对比", icon: Columns2 },
  { id: "datasets", label: "数据集", icon: Database },
  { id: "benchmark", label: "实验评测", icon: BarChart3 },
  { id: "models", label: "模型管理", icon: Cpu },
];

export function TopNav() {
  const { page, setPage, health, theme, toggleTheme } = useStudio();

  return (
    <header className="sticky top-0 z-30 flex h-12 items-center justify-between border-b border-[#27272A] bg-[#121215] px-4">
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-2.5">
          <div className="flex h-6 w-6 items-center justify-center rounded border border-[#27272A] bg-[#18181B] text-sky-400">
            <Activity className="h-3.5 w-3.5" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-[13.5px] font-semibold tracking-tight text-zinc-100">
              MicroSeg Studio
            </span>
            <span className="hidden text-[11px] text-zinc-500 xl:inline">
              Medical Image Segmentation Lab
            </span>
          </div>
        </div>

        <nav className="flex items-center gap-0.5" aria-label="主导航">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = page === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setPage(id)}
                className={cn(
                  "flex h-8 items-center gap-1.5 rounded px-2.5 text-xs font-medium transition-colors",
                  active
                    ? "bg-[#27272A] text-zinc-100"
                    : "text-zinc-400 hover:bg-zinc-800/60 hover:text-zinc-200"
                )}
              >
                <Icon className={cn("h-3.5 w-3.5", active ? "text-sky-400" : "text-zinc-500")} />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2 rounded border border-[#27272A] bg-[#09090B] px-2.5 py-1 font-mono text-[11px] text-zinc-400">
          <span
            className={cn(
              "h-1.5 w-1.5 rounded-full",
              health?.cuda_available ? "bg-emerald-400" : "bg-amber-400"
            )}
          />
          <span>{health ? `${health.device}${health.gpu_name ? ` · ${health.gpu_name}` : ""}` : "连接中..."}</span>
        </div>
        <button
          type="button"
          onClick={toggleTheme}
          title="切换深色/浅色主题"
          className="flex h-7 w-7 items-center justify-center rounded border border-[#27272A] bg-[#18181B] text-zinc-400 hover:text-zinc-100"
        >
          {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
        </button>
      </div>
    </header>
  );
}
