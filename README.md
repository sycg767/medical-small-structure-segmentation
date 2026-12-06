# 微小结构医学图像分割系统

三人共同使用 CHASE_DB1、Duke DME 和 Ultrasound，比较 Otsu、自适应阈值、U-Net、Swin-Unet 与 MedSAM。协作规范是 [v1.4 项目规范](docs/PROJECT_SPEC.md)，实验接口与指标延续 v1.3。三组现有 MedSAM 结果可在 [实验汇总](results/benchmark_summary.csv) 核查。

## 运行

在 Windows 或 Linux 的仓库根目录，用 Python 3.12 创建个人虚拟环境。公共数据工具与 CPU 测试使用同一份依赖。

```bash
python -m pip install -r requirements/shared.txt
python -m unittest discover -s tests -v
python scripts/verify_all.py --manifest-only
```

按 [数据协议](docs/DATASET_PROTOCOL.md) 分别从正式来源获取三份原始归档。放到 `data/raw/<task_id>/` 后运行：

```bash
python scripts/prepare_all.py
python scripts/verify_all.py
```

首次克隆默认生成 `data/processed/<task_id>/`。已有完整 `datasets/` 布局会自动发现。`--task` 可重复指定单个或多个任务，`--raw-root` 和 `--data-root` 可指定位置；`--rebuild-check` 从原包重编码并校验每张 PNG 的精确 SHA256，完成后只输出验收证据。下载使用官方入口和本人账户，检查失败时按终端提示处理。

## 分工与本地启动

从 [三人快速启动](docs/QUICKSTART.md) 选择 A、B 或 C。从模型推理到结果聚合均使用 `shared/`。模型配置沿用 `configs/<model_id>_<task_id>.json`，适配器在 `models/<model_id>/adapter.py`。数据和权重可通过 `MEDSEG_RAW_ROOT`、`MEDSEG_DATA_ROOT` 和 `MEDSEG_CHECKPOINT_ROOT` 更换本地位置。

```bash
python -m web.app --device cpu --port 7860
```

安装所选模型依赖并准备相应权重后，可把设备改为 `cuda:0`。MedSAM Web 接收原图框选，正式自动提示实验使用已冻结的任务配置。未交接模型在界面中显示不可用；开发 Mock 需显式开启。

## 验收入口

- [协作流程与任务进度](docs/COLLABORATION_GUIDE.md)
- [接口](docs/INTERFACE_SPEC.md) · [指标](docs/EVALUATION_PROTOCOL.md) · [实验协议](docs/EXPERIMENT_PROTOCOL.md)
- [15 组实验登记](results/experiment_registry.csv) · [自动生成的结果总表](results/benchmark_summary.csv)
- [重构前审计](reports/project_audit/INITIAL_PROJECT_AUDIT.md) · [本次初始化验收](reports/project_audit/REPOSITORY_INITIALIZATION_REPORT.md)

医学图像、真实标注、预测文件、权重和本机凭据存放于 Git 忽略目录。仓库同步代码、经过审计的匿名冻结清单、校验值及可分享的汇总证据。数据和代码出处见 [数据协议](docs/DATASET_PROTOCOL.md) 和各模型配置。
