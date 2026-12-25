import { Badge, Panel } from "@/components/ui/primitives";
import { groupModelsByRoute } from "@/lib/modelGroups";
import { isSegmote, PROMPT_FREE_LABEL } from "@/lib/promptProtocol";
import { useStudio } from "@/stores/useStudio";
import type { TaskId } from "@/types";

const TASK_IDS: TaskId[] = ["chase_db1", "duke_dme", "octa500_faz", "ultrasound"];

export function Models() {
  const { models } = useStudio();
  const routeGroups = groupModelsByRoute(models);
  const mockModel = models.find((m) => m.id === "mock");

  return (
    <div className="studio-page">
      <div className="border-b border-rule pb-4">
        <button
          type="button"
          className="text-sm text-brand"
          onClick={() => useStudio.getState().setPanel("settings")}
        >
          ← 系统设置
        </button>
        <p className="mt-1.5 text-sm text-muted">
          按三大技术路线（成员 A 传统阈值 / 成员 B 专用网络 / 成员 C 基础模型）查看各版本配置、任务覆盖与权重 SHA-256 校验状态。
        </p>
      </div>

      <div className="space-y-6">
        {routeGroups.map(({ route, models: groupModels }) => (
          <section key={route.key} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-semibold ${route.pillClass}`}
                >
                  <i className={`h-2 w-2 rounded-full ${route.dotClass}`} />
                  {route.title}
                </span>
                <span className="text-xs text-muted">{route.subtitle}</span>
              </div>
              <span className="font-mono text-xs text-subtle">{groupModels.length} 个版本</span>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {groupModels.map((m) => (
                <Panel key={m.id} className="min-w-0 space-y-3.5 p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-base font-semibold text-ink">{m.name}</h3>
                        <Badge variant="neutral">{m.category}</Badge>
                        {m.prompt_required && <Badge variant="brand">边界框提示分割</Badge>}
                        {isSegmote({ modelName: m.name }) && (
                          <Badge variant="brand">{PROMPT_FREE_LABEL}</Badge>
                        )}
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-muted">{m.summary}</p>
                    </div>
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
                                {st?.available ? (
                                  st.checkpoint_sha256 ? (
                                    <details>
                                      <summary className="cursor-pointer text-brand">
                                        {st.config_path} · {st.checkpoint_sha256.slice(0, 10)}…
                                      </summary>
                                      {st.checkpoint_sha256}
                                    </details>
                                  ) : (
                                    st.config_path ?? "无权重"
                                  )
                                ) : (
                                  st?.reason || "未就绪"
                                )}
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
          </section>
        ))}

        {mockModel && (
          <section className="space-y-2 border-t border-rule pt-4">
            <p className="text-xs font-medium text-muted">联调占位（仅开发模式）</p>
            <Panel className="flex items-center justify-between p-4 text-sm">
              <div>
                <span className="font-semibold text-ink">{mockModel.name}</span>
                <p className="mt-0.5 text-xs text-muted">{mockModel.summary}</p>
              </div>
              <Badge variant="neutral">MOCK</Badge>
            </Panel>
          </section>
        )}
      </div>
    </div>
  );
}
