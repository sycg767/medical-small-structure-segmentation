# 工程重构与仓库初始化报告

## 已完成并验证

- 保留原工作区模型、检查点、原包、候选目录、已冻结样本和完整本机实验。v1.3 原文移至历史目录，SHA256 保持一致。v1.4 规范与 AGENTS.md 已落地，接口和数值评价沿用原 v1.3 契约。
- 新增 `shared.dataset`、原包解码模块、共享模型注册、全量准备与校验、统一评价、实验登记校验和结果汇总。现有 Web 与 MedSAM 接入新入口，设备与数据、权重根可从本地配置选定。
- 从三份存档重新编码并逐文件匹配冻结摘要，共 11,392 个图像及掩膜 PNG。全部本地冻结文件通过配对、尺寸、值域、病例和 SHA256 验收，另将 CHASE_DB1 完整重建到独立输出目录，56 个 PNG 全量通过。
- 原有 MedSAM 三组测试共 843 帧保留在本机。公开登记保存经审查的真实配置和汇总，历史执行记 `PRE_GIT` 并保留运行时源码摘要。共享评价脚本从已有预测复算得到相同的 CHASE_DB1 摘要。`shared/metrics.py` 和 `shared/aggregate.py` 的 SHA256 仍与原记录一致。
- 19 项 CPU 测试在工作区和干净代码快照上均通过，覆盖指标、接口、合成 Web 推理、三份清单、病例泄漏和上传检查规则。三套数据的真实 CUDA 适配器单图回归与 CHASE_DB1 的真实 CUDA Web 回归通过。现有 GPU 环境及驱动保留。
- 私有仓库 [medical-small-structure-segmentation](https://github.com/sycg767/medical-small-structure-segmentation) 已初始化，默认分支是 `main`。首个提交 `80eef4d` 的 [Ubuntu 公共 CI](https://github.com/sycg767/medical-small-structure-segmentation/actions/runs/47664730372) 已通过依赖安装、19 项测试、清单/实验登记校验及上传文件检查。
- 已启动 [21 条 Issue](https://github.com/sycg767/medical-small-structure-segmentation/issues?q=is%3Aissue)，6 条有证据的任务已关闭。另有 10 个角色/领域标签和 3 个里程碑。Issue 使用 A/B/C 角色标签和实际编号依赖。
- 上传前对 118 项暂存文件及提交历史执行准入审计，通过后推送。首个提交最大文件为 916,048 字节的匿名文件摘要清单。私有仓库中同步了公开流程代码、匿名清单和轻量汇总，医学图像、真值、预测和本机权重仍由原目录或本地目录保留。

## 目录选择及变更

`datasets/releases/` 仅存放可共享的匿名清单、元数据和 SHA256。已有工作区的实际数据路径保持可用，新克隆使用 `data/processed/`。原 `configs/<model>_<task>.json` 与 `experiments/<run_id>/` 布局由现有运行引用，因此保留路径。轻量交接产物集中于 `results/member_<role>/`，其他模型各目录使用明确的交接说明。Web 仍使用已有的单一应用，公共适配器加载已放进 `shared/registry.py`。

## 已实现，待异机验收

- Linux 公共 CPU CI 与 Windows 本机真实数据重建均已通过。Linux 原包真实重建尚无独立实测，其他成员使用各自原包后需提交实际核验摘要。

## 需其他成员或权限

- A、B 的四种模型和 12 组结果仍待交接。五模型全系统联调及全组答辩材料待汇合。
- GitHub Projects 权限探测返回缺少 `read:project`，因此任务通过 Issues 和里程碑跟踪。物理看板需要可创建项目的授权。成员账号以实际提供为准，可按 [成员加入说明](../../docs/QUICKSTART.md) 接受邀请后克隆。

初始审计见 [INITIAL_PROJECT_AUDIT](INITIAL_PROJECT_AUDIT.md)。本机详细日志位于 `reports/project_audit/*.log`，在本地保留，以避免公开机器路径或逐图数据。
