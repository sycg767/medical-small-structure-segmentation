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

### MicroSeg Studio 新版 Web

界面采用浅色医学科研风：灰白操作区、蓝色主操作和深色影像画布，关键文字及指标针对课堂展示放大。配色约定与验证记录见 [Web 展示样式](docs/WEB_VISUAL_STYLE.md)。

在已准备好所选模型、数据和权重的环境中运行。新版使用已有的 FastAPI 后端和 Node.js 构建工具，后端同时提供静态页面与推理接口。首次运行需要安装依赖，前端源码变更后需重新构建。

```bash
python -m pip install fastapi==0.139.2 uvicorn==0.51.0
python -m pip install -r requirements/traditional.txt
npm --prefix web/frontend ci
npm --prefix web/frontend run build
python -m web.backend.main --host 127.0.0.1 --port 8000 --device cpu --no-mock
```

打开 [本机工作站](http://127.0.0.1:8000/)。有可用 CUDA 环境时可改为 `--device cuda:0`。演示时保留 `--no-mock`，未接入的模型会显示为不可用。

成员 A 的 Otsu、自适应阈值、两种增强版和传统 V3 已接入眼底、Duke、超声与 FAZ；超声另提供 V3 置信度门控版本。它们在 CUDA 服务中仍明确使用 CPU，支持单图分割、模型对比与导出。FAZ 五种方法使用 `OCTA(ILM_OPL)`，已按官方 140/10/50 划分完成验证集选参及全量测试，详见 [FAZ 复跑报告](docs/MEMBER_A_FAZ_OFFICIAL_REPORT.md)。其余交付来源与验证范围见 [A 接入记录](docs/MEMBER_A_WEB_INTEGRATION.md)。

- **图像分割**　按“01 选择影像 → 02 配置与分割 → 03 查看与保存结果”完成演示。支持示例选择及单帧 PNG、JPEG、TIFF 上传，显示影像来源、尺寸及完整模型名称。首次加载优先选用本机可用的 MedSAM 微调版；提示方式按模型能力展示。完成后自动滚动到结果区，集中显示方法、提示来源、推理耗时、GT 状态与单图指标。支持彩色叠加、二值掩膜、提取目标、轮廓和误差分布，并可保存原图尺寸的 PNG、指标 CSV 和结果 JSON。
- **模型对比**　在同一张图上运行已接入的模型，查看预测、真实标注和单图指标。没有真实标注时不计算质量指标。
- **实验分析**　从汇总表中分别查看基础实验、扩展实验和 Oracle 参考，缺失指标显示为横线。单图演示不会写入实验登记。

“配置与分割”中的“高级设置”在当前页面展开：支持提示模型的自动提示预览、手动框选和坐标输入，上传或移除 GT，以及调整图层颜色和透明度。无 GT 时不计算质量指标，误差视图不可用。结果下方的“更多导出”提供原始掩膜、CSV 和 JSON。

高级设置底部的“多视图工作台”保留病例筛选、胶片浏览、四宫格、卷帘和原有工具，顶部可返回分割演示，当前影像、提示和结果保持不变。焦点不在输入框、下拉框或按钮上时，可用方向键切换样本；F 切换演示模式，Esc 退出。缩放百分比以适应窗口为基准，标尺使用原图像素。

“选择示例”中可预览原图与标注，展开数据集信息查看授权和划分。右上角的“系统设置”提供推理环境与模型管理，“关于项目”展示项目概览和进度。

旧版单页工具仍可用 `python -m web.app --device cpu --port 7860` 启动。

## 验收入口

- [协作流程与任务进度](docs/COLLABORATION_GUIDE.md)
- [接口](docs/INTERFACE_SPEC.md) · [指标](docs/EVALUATION_PROTOCOL.md) · [实验协议](docs/EXPERIMENT_PROTOCOL.md)
- [15 组实验登记](results/experiment_registry.csv) · [自动生成的结果总表](results/benchmark_summary.csv)
- [重构前审计](reports/project_audit/INITIAL_PROJECT_AUDIT.md) · [本次初始化验收](reports/project_audit/REPOSITORY_INITIALIZATION_REPORT.md)

医学图像、真实标注、预测文件、权重和本机凭据存放于 Git 忽略目录。仓库同步代码、经过审计的匿名冻结清单、校验值及可分享的汇总证据。数据和代码出处见 [数据协议](docs/DATASET_PROTOCOL.md) 和各模型配置。
