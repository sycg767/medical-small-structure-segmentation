import { Badge, Panel } from "@/components/ui/primitives";
import { useStudio } from "@/stores/useStudio";
import { isSegmote, PROMPT_FREE_LABEL } from "@/lib/promptProtocol";
import type { TaskId } from "@/types";

const TASK_IDS: TaskId[] = ["chase_db1", "duke_dme", "octa500_faz", "ultrasound"];

export function Models() {
  const { models } = useStudio();

  return (
    <div className="studio-page">
      <div className="border-b border-rule pb-4">
        <button type="button" className="text-sm text-brand" onClick={() => useStudio.getState().setPanel("settings")}>← 系统设置</button>
        <p className="mt-1.5 text-sm text-muted">
          查看各分割模型的任务覆盖、接入状态与权重校验信息。
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {models.map((m) => (
          <Panel key={m.id} className="min-w-0 space-y-4 p-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-semibold text-ink">{m.name}</h2>
                  <Badge variant="neutral">{m.category}</Badge>
                  {m.prompt_required && <Badge variant="brand">边界框提示分割</Badge>}
                  {isSegmote({ modelName: m.name }) && <Badge variant="brand">{PROMPT_FREE_LABEL}</Badge>}
                </div>
                <p className="mt-1.5 text-sm text-muted">{m.summary}</p>
              </div>
              <span className="shrink-0 rounded bg-wash px-2 py-1 text-xs font-medium text-muted">
                {m.owner}
              </span>
            </div>

            <div className="overflow-x-auto rounded-lg border border-rule">
              <table className="w-full text-left font-mono text-xs">
                <thead className="bg-app text-muted">
                  <tr>
                    <th className="px-3 py-2">任务</th>
                    <th className="px-3 py-2">状态</th>
                    <th className="px-3 py-2">配置 / 权重 SHA</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-wash">
                  {TASK_IDS.map((tid) => {
                    const st = m.tasks[tid];
                    return (
                      <tr key={tid}>
                        <td className="px-3 py-2 font-medium text-ink">{tid}</td>
                        <td className="px-3 py-2">
                          <Badge variant={st?.available ? "pass" : "neutral"}>
                            {st?.available ? "READY" : "PENDING"}
                          </Badge>
                        </td>
                        <td className="max-w-[240px] break-all px-3 py-2 text-subtle">
                          {st?.available
                            ? st.checkpoint_sha256
                              ? <details><summary className="cursor-pointer text-brand">{st.config_path} · {st.checkpoint_sha256.slice(0, 10)}…</summary>{st.checkpoint_sha256}</details>
                              : st.config_path ?? "无权重"
                            : st?.reason || "待队友交付"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Panel>
        ))}
      </div>
    </div>
  );
}
