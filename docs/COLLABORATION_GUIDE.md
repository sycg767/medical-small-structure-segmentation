# GitHub 协作流程

采用一个私有仓库。`main` 保存已验收内容。开发按 Issue 开临时分支，例如 `feat/a-otsu`、`feat/b-unet`、`feat/c-web`、`fix/shared-metrics` 或 `chore/dataset-protocol`。

1. 认领角色 Issue，阅读依赖、验收标准及对应数据版本。
2. 更新本地 `main`，从最新提交开分支，按模块更改。使用 `git status` 和 `git diff --cached --name-only` 逐项检查暂存内容。
3. 提 PR，关联 Issue，给出实际运行命令、测试结果与实验摘要。至少一名队友复核，接口、指标与冻结数据由三人共同复核。
4. CI 通过后合并到 `main`。并行提交时先合入本人模块和结果证据，再重新生成汇总表并做验收。

Issue 标签 `role:a`、`role:b`、`role:c`、`role:shared` 表示责任归属。Issue 记录进度，`results/experiment_registry.csv` 记录实验事实。使用 GitHub Projects 时可将 Issue 按待办、进行中、审核、完成分列。项目令牌或权限不足时仓库 Issues 和里程碑可以正常使用。

GitHub Actions 运行轻量 CPU 测试、清单病例泄漏检查、实验登记格式检查、上传文件检查。真实数据准备、训练和 GUI 验证在自己机器上进行。仓库支持分支保护时可设置 PR 和 CI 门禁，否则仍执行相同复核约定。

首次加入需要仓库所有者按实际 GitHub 用户名邀请，成员接受后可克隆私有仓库。代码同步后继续各自合法准备三套原始归档。正式比较前在公共数据同步 Issue 留下三套本地 `verify_all.py` 的验收摘要。 [仓库 Issues](https://github.com/sycg767/medical-small-structure-segmentation/issues) · [成员启动](QUICKSTART.md)
