# 实验记录与复现协议

`results/experiment_registry.csv` 登记 A/B 各 6 组、C 3 组正式实验。额外提示或微调自 `C-EXP-004` 继续编号。每行包含负责人、模型和任务、代码提交、数据版本和划分摘要、配置、权重来源与 SHA、随机种子、评价版本、提示协议、状态、结果路径。初始化前已有运行 `code_commit_sha` 标为 `PRE_GIT`，用实际运行的源码摘要佐证。

先按 [数据协议](DATASET_PROTOCOL.md) 建立一致数据。训练和增强限定于训练集，选参数、阈值和提示限定于验证集。测试覆盖冻结清单的每一张图，输出原图空间的二值 PNG。使用 `python scripts/evaluate.py --task <task> --model <model> --predictions <dir> --out <new-dir>` 对已导出的原尺寸预测取统一指标。MedSAM 要显式指定 `--prompt-mode auto`、`manual` 或 `oracle`。

本机实验目录应保留运行配置、环境、代码 SHA、命令、设备、耗时、逐图 CSV、病例汇总、问题日志和局部失败样例。提交仓库的证据为经审查的 `results/member_<role>/<experiment-id>/summary.json`、配置与运行元数据。日志、预测、样例图、检查点和受限衍生物仍在本地。新实验成功时摘要应标明任务、模型、split、提示模式、数据版本及划分 SHA 与两种子集指标。

运行 `python scripts/summarize_results.py` 生成 `results/benchmark_summary.csv`，CI 用 `--check` 核对对应证据与已提交的生成表。只有覆盖完整并且摘要真实时登记 `PASS`。先保留已复算的三个 C 组基线。提示来源、配置或测试子集改变时使用新记录编号。
