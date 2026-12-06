# 微小结构医学图像分割系统：Codex 项目实施计划

版本：v1.0 | 制定日期：2026-12-06 | 三人课程项目

## 0. 给 Codex 的执行约定（先读）

你是本项目的本地研发执行代理。目标是交付真实可复现的实验和可运行的教学原型，不是仅生成方案、代码骨架或虚构实验结果。先检查当前工作目录、已有文件、Git 状态、磁盘、Python/驱动与设备、网络可用性；复用已有工程，不覆盖已有实验，不擅自删除文件，不全局修改依赖，不上传数据或凭据。使用相对路径与配置文件；Windows 与 Linux 均可迁移。不要假定服务器可访问或为 CUDA 设备；远端训练/付费资源需用户授权。

**首次执行范围：Phase 0–1（初始化、来源核查、三套数据下载与审计、划分方案）。** 若本地已有数据则优先校验，不重复下载。公开下载允许自动执行；遇到登录、许可确认、验证码、Kaggle 凭据、权限或病例标识缺失时，列出阻塞和具体人工操作；不要绕过限制、不要写入或显示 token。能继续的独立任务继续进行。不得把下载失败或未完成训练写成 PASS。完成本轮后提交真实证据及下一阶段执行命令，等待用户指定继续的阶段；不启动大规模训练。后续执行按本计划逐阶段推进，先 smoke test，再正式实验。

每个阶段更新 `docs/STATUS.md`（PASS / PARTIAL / BLOCKED / NOT_STARTED，附证据路径）、`docs/DECISIONS.md`（变更理由）、`docs/NEXT.md`（下一步命令与剩余问题）。优先完成硬性要求，附加算法创新仅在基线通过后安排。

## 1. 课程硬性要求和验收范围

依据用户提供《计算机视觉课程实践作业说明.docx》第 1、19–21 页，第 6 题。三人一组；2026-12-17 开始答辩；2026-12-31 20:00 报告截止。原文要求：至少 3 种公开医学影像任务与明确的微小结构类别，格式转换、病例级划分、标注检查；至少 5 种分割基线，传统、CNN、Transformer、SAM 类至少各一种；Dice、IoU、Precision、Recall、HD95；桌面或 Web 原型，载入、模型选择、分割、叠加、指标、导出；数据划分说明、实验记录、源代码、报告、PPT、可运行软件、必要测试数据和使用说明；注明引用及授权。合理改进加分，非必做。

本计划采用二维二值分割，三任务五算法全矩阵（15 组）作为建议的完整实验目标，不是原文逐格强制要求。基线未完成不得以创新代替。模型均用于课程研究演示，不用于临床诊断。

## 2. 数据集选型、下载与审计

| 任务 ID | 数据集 | 目标 | 官方规模（预期，待核查） | 主要风险 |
|---|---|---|---|---|
| vessel | FIVES | 眼底视网膜血管，重点细小分支 | 800 张，2048×2048，600/200 官方 train/test | 可能无公开患者映射；细血管缩放损失 |
| lesion | IDRiD | 仅微动脉瘤 MA 二值掩膜 | 81 张，4288×2848，54/27 官方 train/test | 点状病灶极小；病例映射与缺失掩膜含义 |
| nerve | Ultrasound Nerve Segmentation | 超声臂丛神经区域 | 5635 张有标注训练图像，47 名受试者，约 580×420；原竞赛 5508 张测试图无公开 GT | 同受试者连续帧泄漏、空掩膜、账号权限 |

### 2.1 FIVES

- 官方 DOI：https://doi.org/10.6084/m9.figshare.19688169.v1
- Figshare 元数据 API：https://api.figshare.com/v2/articles/19688169 （优先读取 files 列表中的 downloadUrl、size、computed_md5 等实际字段，不猜文件 ID）。
- 论文：https://www.nature.com/articles/s41597-022-01564-3 ，PMC：https://pmc.ncbi.nlm.nih.gov/articles/PMC9352679/
- 备用镜像（非官方）：https://huggingface.co/datasets/tyluan/FIVES ，使用前检查许可、原图/掩膜、划分与完整性，不混用版本。
- 预期 Train/Test 下 Original 与 Ground Truth 按名称配对；大小写/路径以解压后的真实结构为准。核查诊断类别、原始编号、患者分组信息与重复图像；不要把图片序号直接当作患者号。

### 2.2 IDRiD

- 官方任务说明：https://idrid.grand-challenge.org/Data/
- 官方来源：https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
- 备用转载：https://zenodo.org/records/17219542 （核查许可后使用；引用原作者）。只需 `A. Segmentation.zip`，584.3 MB，页面 MD5 `bdf5cd10b8b14d62e1178dda245cff60`。
- 下载时可读取 `https://zenodo.org/api/records/17219542` 的 files 元数据并选择上述文件（如 API 不通，使用页面下载按钮）。
- 论文：https://www.mdpi.com/2306-5729/3/3/25
- 仅配对 MA（Microaneurysms）标签，不混合 EX/HE/SE 等其他病灶。若 MA mask 缺失，查原始说明并逐项记录；只有明确证据证明该图无 MA 时才构造空掩膜，否则标记 unknown，排除并报告或请求确认。禁止静默当负样本。

### 2.3 Ultrasound Nerve Segmentation

- 官方：https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data
- 在用户已登录且接受竞赛规则后，用已有 Kaggle CLI 环境运行：

```bash
kaggle competitions download -c ultrasound-nerve-segmentation -p datasets/Ultrasound/raw
```

- 识别原始压缩包和嵌套压缩包（可能为 7z，按实际情况安装项目级解压依赖或调用已有 7z）。训练目录的图像与 `_mask` 配对，核验文件名前缀是否为受试者 ID；若存在 `train_masks.csv`，核对必要样本，不默认需要 RLE 解码。原始无标注 test 不作为本项目定量测试集。
- 真实空掩膜保留，不误认为错误标注；按受试者划分，避免同一患者的高度相似帧跨集。

### 2.4 通用下载策略和数据验收

- 目录 `datasets/{FIVES,IDRiD,Ultrasound}/raw` 保留原压缩包和原始解压内容；`processed` 存派生数据。支持断点/重试、临时后缀 `.part`、下载成功后原子改名；校验官方哈希（若有），计算本地 SHA256。检查 ZIP 路径穿越及剩余磁盘，不覆盖原始文件。
- 记录 URL、日期、文件名、字节数、官方校验值、本地 SHA256、许可和版本；大文件、凭据、原始医学图像均不提交 Git。
- 逐图像配对，检查可解码、尺寸、通道、mask 值域、图像与标注对应、空/全前景掩膜、异常值、重复图像和跨集近重复（哈希/感知哈希候选，人工核验）。输出每个数据集至少 10 例原图+掩膜+叠加抽查图，IDRiD 含局部放大。
- 输出 `reports/data_audit/{dataset}.md`、`reports/data_audit/download_manifest.json`、`reports/data_audit/anomalies.csv`、`reports/data_audit/overview.csv` 与 `data/manifests/`。记录实际图像数、正负样本数、前景比例、连通组件面积分布、患者数（可验证才填写）。不能把预期规模当实测。
- 若 FIVES 无可信患者映射，优先保留官方划分以便比较，但不能声称已满足病例级划分；如无法补齐，提出用 CHASE_DB1 替换血管任务（28 张、14 名儿童双眼）：https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/ 。该替换需用户确认，不能静默切换。IDRiD 同样核查病例关系，缺失则保留官方划分并将风险标为 BLOCKED/PARTIAL，寻求授权方信息或另行确定有病例标识的数据集。替换后仍保持三种不同目标任务。

## 3. 数据协议（所有成员共用）

### 3.1 划分

- 固定 seed=42；FIVES 保持官方 600/200，IDRiD 保持官方 54/27，从官方训练部分按患者分组抽取约 20% 做验证（患者信息未确认时只能称图像级暂定划分）。若发现官方分割存在跨患者泄漏，记录并提交替代方案，未经批准不修改测试集。
- Ultrasound 从有标注的 47 人中按患者分组划分 70/15/15（可用 33/7/7 名患者作为目标），兼顾各集合的正/负样本比例，实际数写入报告。不要随机按帧拆分。
- 先划分病例/完整图像，再裁 patch/增强，严禁 patch 跨集。固定清单、hash 与 seed；测试集只用于最终评估，阈值、预处理和超参数仅由训练/验证决定。
- CSV 字段：`dataset,task,sample_id,patient_id,patient_id_verified,split,image_path,mask_path,height,width,channels,foreground_pixels,has_target,source_split,sha256_image,sha256_mask`。无真实患者 ID 则留空并显式 false，不能生成虚假 patient ID。允许另加 spacing 和 mask 状态字段。

### 3.2 输入与预处理

- 图像 RGB 或灰度，加载后转 RGB 三通道供统一网络，灰度可复制三通道；按模型要求做归一化（预训练 Swin/MedSAM 按各自规范）。mask 转 `{0,1}`，形状 H×W；训练 tensor 为 float32 `[B,1,H,W]`。mask 仅最近邻插值；图像可双线性。保留原始尺寸及变换坐标。
- FIVES/IDRiD 优先原分辨率 patch + overlap 滑窗，禁止将整张 4K IDRiD 无条件缩至 224/256。初始统一 supervised patch=224×224（适配 Swin-Unet），stride=160；若验证资源允许可评估 448 并核查预训练位置/窗口兼容性。Ultrasound 同样可滑窗或保持长宽比 pad，记录策略。
- 训练 patch 使用正样本/随机背景混合采样（例如 50% 含目标，50% 随机），只用训练 mask 采样；测试整图覆盖、重叠区域平均概率，去 padding 并还原原始尺寸后评价。保存覆盖率与前景像素保留率。增强仅训练集，轻度几何变换对图像与 mask 同步执行。
- FOV 如有官方定义则固定使用；如无，主指标使用整图。额外 FOV 指标必须明确单列，所有方法同口径。不得通过 GT mask 裁测试输入。

## 4. 五种分割基线与实验矩阵

| ID | 方法 | 类别 | 执行方式 | 负责人 |
|---|---|---|---|---|
| B01 | Otsu | 传统 | 灰度/眼底绿通道、合理去噪、正负极性验证 | A |
| B02 | Adaptive Threshold | 传统 | 局部高斯或均值阈值，验证窗口与 C | A |
| B03 | U-Net | CNN | 每任务独立监督训练 | B |
| B04 | Swin-Unet | Transformer | 每任务独立监督训练，优先官方结构/预训练 | B |
| B05 | MedSAM | SAM 类 | 官方权重，提示式推理，按任务适配 | C |

传统算法仅在验证集选择极性、参数和后处理，超声可采用中值滤波；不要因效果差就隐去结果。若两种阈值法被认为过于接近，另加 Frangi（血管）或区域生长作为补充，不能未通知就替换基线。

| 基线 | FIVES | IDRiD-MA | Ultrasound |
|---|---|---|---|
| B01 | EXP-001 | EXP-002 | EXP-003 |
| B02 | EXP-004 | EXP-005 | EXP-006 |
| B03 | EXP-007 | EXP-008 | EXP-009 |
| B04 | EXP-010 | EXP-011 | EXP-012 |
| B05 | EXP-013 | EXP-014 | EXP-015 |

主矩阵含 6 次独立监督训练、6 组传统推理、3 组 MedSAM 主协议推理；smoke/调参/附加协议另计。每组必须能独立重跑，使用同一固定测试清单和统一原始分辨率指标。

### 4.1 开源参考和训练规范

- U-Net 原论文：https://arxiv.org/abs/1505.04597 。可自行实现标准 U-Net（4 次下采样、跳跃连接、1 通道 logits）或选用已核验许可证的 MONAI 实现：https://github.com/Project-MONAI/MONAI 。
- Swin-Unet 官方：https://github.com/HuCaoFighting/Swin-Unet ；论文：https://arxiv.org/abs/2105.05537 。检查官方依赖、权重来源、输入尺寸和二值输出适配，固定 commit。不要把普通 Transformer 混合 CNN 模型误标为官方 Swin-Unet。若官方代码在目标设备不兼容，记录报错，先修复最小依赖，确需替换时说明替代模型及出处。
- MedSAM 官方：https://github.com/bowang-lab/MedSAM ；官方推理：https://github.com/bowang-lab/MedSAM/blob/main/MedSAM_Inference.py 。按官方权重链接下载并校验，记录训练来源与测试集可能的重叠风险（无法确认时不称严格未见数据）。
- OpenCV 阈值参考：https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html 。各开源代码与权重的 LICENSE、commit、下载 URL、修改内容保存到 `docs/SOURCES.md`。

### 4.2 监督学习初始配置（建议值，非保证最优）

| 参数 | 默认 |
|---|---|
| Loss | BCEWithLogits + soft Dice，各权重 1；支持正样本权重作为后续验证改进 |
| Optimizer | AdamW，lr=1e-3 (U-Net)、1e-4 (Swin-Unet)，weight_decay=1e-4 |
| Scheduler | cosine，记录实际步数 |
| Epoch | 50 起步，early stop patience=10（验证 Dice） |
| Batch | 8 起步，按实测显存调整，必要时梯度累积并记录有效 batch |
| Seed | 42；可选第二 seed 用于稳定性验证 |
| Checkpoint | best（val Dice）、last、optimizer/scheduler/RNG/config |
| Threshold | 默认 0.5；若搜索 0.2–0.8，仅用 validation，冻结后测试 |

先过 1 batch forward/backward、8–16 样本过拟合测试、checkpoint 恢复、滑窗还原测试，再完整训练。不能要求小样本过拟合必达某一人为数值；记录实际曲线并排查失败。两类网络统一 split、训练/验证 patch 策略、最大训练预算和评价；记录预训练差异、参数量、实际训练时间。设备支持时 AMP，出现不稳定则关闭。训练失败须留日志，不生成伪权重。

### 4.3 MedSAM 提示协议（必须单列，避免 GT 泄漏）

- 主协议 AUTO：利用固定的、仅依赖输入的传统候选方法产生 ROI box（在验证集固定 B01/B02 或组合及过滤参数），记录每图提示数量与框坐标；无候选返回空掩膜。血管可使用确定性的 FOV/全图框作为对照，MA 用候选连通组件小框（适当扩边），超声用候选区域框。对所有测试样本完整评估，包含无提示/空 mask；重叠候选的预测取并集或最大概率（验证确定）。
- 对高分辨率输入，用原图 ROI crop 加上下文后按官方 1024×1024 处理，并精确变换 prompt 坐标与掩膜回原图。避免一律整图缩放导致 MA 消失；记录 ROI 策略、覆盖率、失败数。
- 可选 ORACLE：由真实掩膜生成框（MA 每组件、神经/血管按定义），只用于有定位提示的上界探索，明确不是自动分割结果。空 GT 不得用其为空信息冒充自动预测；报告 oracle 空样本处理规则及正样本子集。不能与 AUTO/全自动模型混为一列，也不能暗中利用 test GT 选框。
- UI 使用用户手动画框，不读取 GT；另提供自动候选模式。保留提示来源、预处理与权重版本；若性能较差如实分析，不强行调 test 参数。

## 5. 评价规范（统一实现，不各自计算）

在恢复到原图分辨率的二值预测与 GT 上计算 TP/FP/FN；默认每图宏平均，再附全局微平均（仅重叠指标）；HD95 报告每图宏平均。Dice=2TP/(2TP+FP+FN)，IoU=TP/(TP+FP+FN)，Precision=TP/(TP+FP)，Recall=TP/(TP+FN)。同时报告全样本与 GT 阳性子集，并明确分母。

空掩膜规则提前冻结：双方空时 Dice/IoU=1，Precision/Recall=1（约定）；仅一方空时 Dice/IoU=0，Precision/Recall 在零分母处置 0（约定）。双方非空正常公式。HD95 用两方向表面最近距离的 95 分位数取最大值，固定实现及表面定义（8 邻域或明确其他连接方式）；双方空=0，单方空=NA（不参与主均值），必须同时报告 NA 数、有效数、单方空率，可附对角线距离惩罚敏感性结果。没有真实物理间距统一使用 pixel，不声称 mm。若改用 MONAI/MedPy 实现，核实其 HD95 定义并冻结。

微小结构专项（P1）：FIVES 使用 GT 距离变换和骨架局部半径，定义细血管骨架（例如半径≤2 px，阈值在训练/验证确定）计算细分支召回率和 clDice；IDRiD 记录 GT 连通组件面积、按预先确定的大小分组，以预测重叠判定病灶检出（例如组件至少一个像素重叠，同时可附更严格匹配）；报告每图假阳性组件数；Ultrasound 按 GT 面积占比分层评价，并报告阴性图误检率。所有分层只用于评价，不能作为测试模型输入。

测试覆盖：完全匹配、完全不重叠、部分重叠、双方空、单方空、平移一个像素、非方形图像、mask 尺寸不匹配。使用可手算的 toy arrays 做 pytest 断言，并与可靠库交叉核对。禁止用未经核验的指标自动写论文结论。

## 6. 工程结构与三人接口契约

若当前工程已存在，尽量适配，不必强制重构。建议目录：

```text
project/
  README.md
  pyproject.toml                 # 或 requirements + lock 文件
  configs/                       # 数据与模型 YAML，含 seed
  datasets/                      # 原始/处理后数据（gitignore）
  data/manifests/                # 划分清单及 hash
  src/smallseg/
    data/                        # reader, dataset, patch, split
    models/                      # traditional, unet, swin_unet, medsam
    metrics.py
    inference.py
    visualization.py
  scripts/                       # download, audit, prepare, train, evaluate
  tests/
  app.py                         # Web 原型入口
  checkpoints/                   # gitignore，单独记录权重 hash
  runs/                          # 每次运行的配置、日志、预测、指标
  reports/data_audit/
  reports/experiments/
  docs/                          # STATUS, DECISIONS, NEXT, SOURCES, 接口、报告素材
```

统一 Python API（名字为建议，可调整但须文档化）：

```python
# image: numpy HxWx3 uint8 (RGB); prompt: None or dict containing xyxy boxes
# mask: numpy HxW uint8 with values 0/1; probability: float32 HxW or None
predict(image, task, model_id, *, prompt=None) -> Prediction
# Prediction: mask, probability, elapsed_ms, metadata, prompt_source
compute_metrics(pred_mask, gt_mask, *, spacing=None) -> dict
# 返回 Dice, IoU, Precision, Recall, HD95 以及 empty flags
```

坐标约定：xyxy 左上包含、右下排除；明确任何第三方模型不同的坐标规则并转换。禁止模型包装器直接读取测试 GT；评估器加载 GT 仅供指标和显式 oracle 流程。错误显式抛出或返回结构化错误，不能用空预测掩盖运行失败。

建议 CLI（由 Codex 实现并在 README 给出实际可运行命令，不要仅创建空入口）：

```bash
python -m scripts.download --dataset all
python -m scripts.audit --dataset all
python -m scripts.prepare --dataset all --seed 42
python -m scripts.train --task vessel --model unet --config configs/unet.yaml
python -m scripts.evaluate --task vessel --model unet --split test --checkpoint PATH
python -m pytest -q
python app.py
```

## 7. 三人分工与协作

| 成员 | 主责 | 同时负责一个数据集 | 交付与边界 |
|---|---|---|---|
| A | 数据下载、统一清单/划分/预处理、指标、B01/B02 | FIVES | 数据审计、指标单测、6 组传统结果 |
| B（项目协调，建议用户负责） | U-Net、Swin-Unet、训练框架、实验汇总 | IDRiD | 6 组训练/测试、权重与曲线、失败分析 |
| C | MedSAM、提示协议、Web 与系统集成 | Ultrasound | 3 组 MedSAM、交互界面、功能测试及使用说明 |

分工是建议而非已确定个人安排。若 B 算力或时间负载过高，由 A/C 承接独立模型训练运行，不拆分训练接口。每人负责自己章节及 PPT 素材，共同审稿、答辩和复现。第一天冻结数据接口和结果格式；A 未下载完成时 B/C 用合成 toy 输入测试，不能把 toy 结果当正式实验。使用 Git 分支 `data-metrics`、`deep-models`、`sam-web`，小步合并、共享清单与配置版本，勿提交原始数据或凭据。

## 8. 分阶段执行与验收（从 12 月 6 日起）

| Phase | 建议完成日 | 内容 | PASS 条件 |
|---|---|---|---|
| 0 | 12/06 | 目录/设备/网络/依赖检查、来源及许可登记 | 环境报告、可迁移工程、接口文档、已存在文件未受损 |
| 1 | 12/07–08 | 3 套数据下载、解压、审计、划分方案 | 文件校验、配对、患者关系核查、样例、清单；病例无法核验则 PARTIAL 并提交替代方案 |
| 2 | 12/08–09 | 通用 data loader、指标、传统 baseline、训练 smoke | 指标单测、滑窗还原、forward/backward 与 checkpoint 恢复成功 |
| 3 | 12/09–12 | 6 组传统推理和 6 组监督学习训练/验证 | 实际日志、最佳/最终权重、配置 hash；未通过不得标 PASS |
| 4 | 12/09–12 | MedSAM 权重/自动框/手动框，3 组测试 | 权重验证、prompt 日志、原图坐标正确、AUTO 与 oracle 分开 |
| 5 | 12/12–14 | 冻结设置、15 组正式测试、错误分析 | 完整指标表或明确缺失及阻塞、可追溯预测、图表与失败案例 |
| 6 | 12/10–14 | Web 原型（与模型训练并行） | 全部已完成模型接入、输入检查、可视化、导出与功能测试 |
| 7 | 12/15–16 | 联调、PPT、复现说明、答辩演练 | 可现场运行，预留离线演示样本，材料与结果一致 |
| 8 | 12/18–30 | 补充实验（如允许）、报告、归档 | 可复现最终版本、引用与授权检查、12/31 20:00 前提交 |

以上为目标里程碑，不是训练时间承诺。Phase 1 出现数据访问或病例映射阻塞，立即汇报并并行处理其他任务；不等待所有依赖才开发。时间紧优先跑通三任务五基线及软件，不扩大模型规模，不开始大规模搜索。答辩 12/17 起，建议 12/16 冻结演示版本。

## 9. 运行记录与实验结果格式

每次运行存 `runs/EXP-xxx/<run_id>/`：`config.yaml`、`manifest_hash.txt`、`environment.json`、`train.log`、`metrics_per_image.csv`、`metrics_summary.json`、`predictions/`（必要时仅本地）、`examples/`、`checkpoint_ref.json`、`prompt_log.jsonl`（适用时）。记录 commit、seed、设备、耗时、样本数、异常及失败退出码；结果表从实际文件聚合，不手填模拟数值。

汇总 `reports/experiments/results.csv`：`experiment_id,task,model,protocol,n_test,n_valid_hd95,n_hd95_na,dice,iou,precision,recall,hd95_px,latency_ms,checkpoint_sha256,manifest_sha256,status`。附每图分布、阳性子集、代表性成功/失败图；推理耗时注明是否包含 I/O、预处理、候选生成，并统一设备与口径。若有时间再加参数量、显存、训练耗时。禁止凭单张好看的图推断普遍改善。

## 10. Web 原型要求

默认 Gradio（或已有 Streamlit 工程），本地运行；不默认公网暴露。支持任务/模型选择、样本浏览或用户上传、手动画框（MedSAM）、自动分割、原图/掩膜/叠加三视图、局部放大或原图 ROI 查看、透明度控制、可选 GT 上传计算指标、耗时、结果 PNG 与 CSV/JSON 导出。未上传 GT 则指标显示 N/A；模型缺失或尺寸/格式错误明确提示。用户上传不持久保存或上传第三方。模型按需加载、记录实际版本。

至少测试三任务样本、五个可选模型、空掩膜、无 GT、损坏文件、尺寸不一致、模型缺权重、MedSAM 无提示、叠加坐标与导出。建议在同一界面可选择同图多模型对比；界面只显示真实推理结果。若某模型未就绪必须标注，不以假数据演示。

## 11. 可选加分实验（P2，完成主线后才做）

优先尝试统一 U-Net baseline 的类别不平衡改进（如 BCE+Dice 对比 BCE+Dice+Focal 或加权 BCE），仅改变一项、同 split/seed/预算，观察 MA 组件召回及假阳性变化。血管可选 clDice 拓扑损失对照，或高分辨率 patch 与缩放输入比较细结构损失。只选一个最有依据的方案，做对照和失败分析；不承诺一定提高，也不把已有方法包装成原创。必要时保留负结果。

## 12. 最终交付清单

- [ ] 3 套公开数据、来源/许可、数据划分与病例级检查报告。
- [ ] 至少 5 种实际运行基线，覆盖 4 类算法；建议 15 组完整矩阵。
- [ ] Dice、IoU、Precision、Recall、HD95 真实且经测试的评价。
- [ ] 可运行系统、异常处理、结果保存及使用说明。
- [ ] 代码、环境锁定、权重获取方式、配置、实验日志与真实结果表。
- [ ] 项目实施报告、PPT、答辩演示及三人贡献说明。
- [ ] 测试样例仅在数据许可允许时分发，否则提供下载与复现脚本。
- [ ] 所有失败/缺失项如实标注，引用与授权审计完成。

建议报告章节：背景与相关研究、三种任务与数据、五类基线实现（实际为五种方法四类别）、统一实验协议、定量/定性结果与失败分析、系统架构与功能测试、结论和局限、团队分工、参考文献。PPT 重点展示目标小的证据、模型差异、公平评价、系统现场演示。不要在实验之前写出性能排名。

## 13. 首次 Codex 输出模板

执行 Phase 0–1 后返回：
1. 本地项目根目录、环境/设备与可用磁盘（实际值）；
2. 三数据集逐项下载状态、文件大小/哈希、实际图像/掩膜/患者数、来源与许可；
3. 数据配对与标注审计结果、病例划分是否可证实、是否存在泄漏或需用户处理的问题；
4. 生成文件与实际命令、测试结果、下一阶段所需输入；
5. PASS / PARTIAL / BLOCKED 总结，不虚构进度，不自动启动正式训练。

计划制定时仅核查了公开来源及文档要求，未在用户本地下载、解压或运行任何模型。数据规模、模型兼容性、许可证、患者映射均由 Codex 按上述流程验证。所有参数、日期分配、技术框架和 15 组矩阵均为实施建议，不是额外的老师硬性规定。
