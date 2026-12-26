# 微小结构医学图像分割系统

三人共同覆盖 CHASE_DB1（眼底血管）、Duke DME（OCT 积液）、OCTA-500 3M FAZ（中心凹无血管区）与 Ultrasound（超声臂丛神经）四项任务，对比传统阈值（Otsu、自适应阈值及 V2 改进）、专用深度网络（U-Net、U-Net++、nnU-Net 2D、SegFormer-B2）与医学基础模型（原版 MedSAM、MedSAM + Joint-LoRA + SegMoTE）共 **10 个线上可执行模型**。协作规范见 [v1.4 项目规范](docs/PROJECT_SPEC.md)，接口与指标延续 v1.3，汇总结果可在 [实验汇总](results/benchmark_summary.csv) 核查。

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

在已准备好所选模型、数据和权重的环境中运行。新版使用 FastAPI 后端与 React + Vite 前端，后端同时提供静态页面与推理接口。首次克隆拉取后，按以下步骤即可完整启动全部 10 个模型（无本地数据集时也可直接上传任意单帧 PNG/JPEG/TIFF 影像实时分割）：

```bash
# 1. 安装基础与三路线推理依赖（建议 Python 3.12 虚拟环境；GPU 用户先装对应 CUDA 版 PyTorch）
python -m pip install fastapi==0.139.2 uvicorn==0.51.0
python -m pip install -r requirements/traditional.txt
python -m pip install -r requirements/medsam.txt
python -m pip install -r requirements/member_b.txt

# 2. 一键拉取并 SHA-256 校验全部 10 模型权重（官方 MedSAM + Release SegMoTE + 成员 B Git LFS），并安装 nnunetv2
python scripts/fetch_weights.py --install-nnunet

# 3. 构建前端并启动服务（有 CUDA 时将 cpu 改为 cuda:0）
npm --prefix web/frontend ci
npm --prefix web/frontend run build
python -m web.backend.main --host 127.0.0.1 --port 8000 --device cuda:0 --no-mock
```

打开 [本机工作站](http://127.0.0.1:8000/)。无 GPU 环境可将 `--device cuda:0` 改为 `--device cpu`。演示时保留 `--no-mock`，可随时用 `python scripts/fetch_weights.py --verify-only` 复核本机全部权重完整性。

**三大路线与 10 个线上可执行模型：**
- **成员 A · 传统阈值（CPU）**：**Otsu** 与 **自适应阈值** 各自提供 **原版 / V2 改进版** 切换（共 4 个版本）。FAZ 复跑见 [实验报告](docs/MEMBER_A_FAZ_OFFICIAL_REPORT.md)；展示与验证见 [A 接入记录](docs/MEMBER_A_WEB_INTEGRATION.md)。
- **成员 B · 专用深度网络**：**U-Net**（随机初始化基线）、**U-Net++**（超声深监督 + HNM + 面积过滤）、**nnU-Net 2D**（四任务均分 0.7228，FAZ 0.9800）与 **SegFormer-B2**（替代原计划 Swin-Unet），四项任务全自动无提示推理，代码路由见 [member_b_service.py](web/backend/member_b_service.py)。
- **成员 C · 医学基础模型与微调**：**原版 MedSAM**（支持手动框选与自动生成框）及 **MedSAM + Joint-LoRA + SegMoTE**（冻结 ViT-B 底座 + 27 MiB 增量权重，四任务无外部框自动分割，详见 [联合微调与完整消融报告](docs/MEDSAM_JOINT_LORA_SEGMOTE_REPORT.md) 与 [四模态统一 MoTE 报告](docs/MEDSAM_SEGMOTE_UNIFIED_REPORT.md)；完整论文三线表消融与跨中心 DRIVE 零样本泛化已集成至 Web「实验分析」页）。

- **图像分割**　按“01 选择影像 → 02 配置与分割 → 03 查看与保存结果”完成演示。支持示例选择及单帧 PNG、JPEG、TIFF 上传，显示影像来源、尺寸及完整模型名称。首次加载优先选用本机可用的 MedSAM 微调版；提示方式按模型能力展示。完成后自动滚动到结果区，集中显示方法、提示来源、推理耗时、GT 状态与单图指标。支持彩色叠加、二值掩膜、提取目标、轮廓和误差分布，并可保存原图尺寸的 PNG、指标 CSV 和结果 JSON。
- **模型对比**　在同一张图上运行已接入的模型，查看预测、真实标注和单图指标。没有真实标注时不计算质量指标。
- **实验分析**　从汇总表中分别查看基础实验、扩展实验和 Oracle 参考，缺失指标显示为横线。单图演示不会写入实验登记。

“配置与分割”中的“高级设置”在当前页面展开：支持提示模型的自动提示预览、手动框选和坐标输入，上传或移除 GT，以及调整图层颜色和透明度。无 GT 时不计算质量指标，误差视图不可用。结果下方的“更多导出”提供原始掩膜、CSV 和 JSON。

高级设置底部的“多视图工作台”保留病例筛选、胶片浏览、四宫格、卷帘和原有工具，顶部可返回分割演示，当前影像、提示和结果保持不变。焦点不在输入框、下拉框或按钮上时，可用方向键切换样本；F 切换演示模式，Esc 退出。缩放百分比以适应窗口为基准，标尺使用原图像素。

“选择示例”中可预览原图与标注，展开数据集信息查看授权和划分。右上角的“系统设置”提供推理环境与模型管理，“关于项目”展示项目概览和进度。

旧版单页工具仍可用 `python -m web.app --device cpu --port 7860` 启动。

## 验收入口

- [协作流程与任务进度](docs/COLLABORATION_GUIDE.md) · [答辩方案与讲稿](docs/DEFENSE_SCRIPT.md)（[PPT 方案](docs/PPT_DEFENSE_PLAN.md)）
- [接口](docs/INTERFACE_SPEC.md) · [指标](docs/EVALUATION_PROTOCOL.md) · [实验协议](docs/EXPERIMENT_PROTOCOL.md)
- [15 组实验登记](results/experiment_registry.csv) · [自动生成的结果总表](results/benchmark_summary.csv) · [MedSAM 全套消融报告](docs/MEDSAM_JOINT_LORA_SEGMOTE_REPORT.md) · [多模态 MoTE 消融报告](docs/MEDSAM_SEGMOTE_UNIFIED_REPORT.md)
- [重构前审计](reports/project_audit/INITIAL_PROJECT_AUDIT.md) · [本次初始化验收](reports/project_audit/REPOSITORY_INITIALIZATION_REPORT.md)

医学图像、真实标注、预测文件、权重和本机凭据存放于 Git 忽略目录。仓库同步代码、经过审计的匿名冻结清单、校验值及可分享的汇总证据。数据和代码出处见 [数据协议](docs/DATASET_PROTOCOL.md) 和各模型配置。
