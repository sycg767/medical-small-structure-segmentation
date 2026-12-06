# 微小结构医学图像分割课程项目 — 三人实施计划与公共规范

**版本：v1.3（正式选型更新；替代 v1.2 及所有旧版项目计划与公共规范）｜2026-12-06**  
适用成员：A（传统算法）、B（CNN/Transformer）、C（MedSAM、Web 与系统集成）。  
目的：让三人独立开发、离线交换文件后即可集成，确保实验可比、指标口径一致。本规范不要求 Git、HTTP API、微服务或统一训练器。

> 给 Codex：先读完本文，再检查本地已有文件。**A、B、C 每人都必须自行合法获取 CHASE_DB1、Duke DME、Ultrasound 三套原始数据，在本人环境准备并验收统一冻结版本，再把本人负责的算法逐一跑在三套数据上。** 已有匹配版本的合法原始数据可复用，缺少的由本人通过正式渠道下载。小组共用转换脚本、冻结清单、接口和评价代码。已有实现优先通过适配器兼容。以本规范为准，数据使用以准入审计为前提。

## 0. 三人执行总览（每个人先读本节，再读第9节自己的任务）

**下载对象、数据准备、冻结版本验收和实验覆盖范围对三人相同，都是 CHASE_DB1、Duke DME、Ultrasound。** 成员按算法分工。共享材料协调人汇总指定数据集的审计证据、转换脚本和冻结清单，供全组复用。三人使用同一份规范与 `shared/` 代码，以文件交接模块，无需 Git。

| 工作 | A | B | C（系统集成人） |
|---|---|---|---|
| 各自获取原始数据并完成本地准备、同步、验收 | 三套全部 | 三套全部 | 三套全部 |
| 共享审计、转换脚本和冻结清单的协调 | CHASE_DB1 材料 | Duke DME 材料 | Ultrasound 材料 |
| 算法 | Otsu、自适应阈值 | U-Net、Swin-Unet | MedSAM |
| 实验 | 两算法×三任务＝6组 | 两算法×三任务＝6组监督训练 | 一算法×三任务＝3组提示式评估 |
| 公共接口与指标 | 共用附带代码 | 共用附带代码 | 共用附带代码；协调版本 |
| 对外交接 | 两个适配器与3任务各自配置 | 两个适配器与6套权重及配置 | MedSAM适配器、权重与系统集成 |
| 报告/PPT | 数据与传统算法、实验 | 数据与深度学习、实验 | 数据、MedSAM、系统与集成测试 |

首次执行先盘点本人环境中的三套数据和审计证据，下载缺少的原包，补齐三套数据的本地复核，并推进共享材料协调。可以并行做开发样例 smoke test，正式训练和评估以第9节阶段验收为准。已通过的步骤核对证据与当前版本即可。共享冻结清单尚未到达时，记录等待项并继续独立开发。所有输出必须来自真实执行，保留原始数据，各自保管凭据。

## 1. 范围及课程验收要求

依据《计算机视觉课程实践作业说明》第19–21页：至少3种公开医学影像任务，明确微小结构类别，完成格式转换、病例级划分、标注检查；至少5种分割基线，传统、CNN、Transformer、SAM 类至少各1种；评价 Dice、IoU、Precision、Recall、HD95；实现可运行系统，支持图像载入、模型选择、分割、结果叠加、指标展示及保存导出，并提供数据划分说明、实验记录、代码、报告、测试数据和使用说明，标明公开数据和代码来源。

答辩从 2026-12-17 开始，提交截止 2026-12-31 20:00。5×3 的实验矩阵是本组建议目标，非老师逐项明确要求。原创改进为加分项，不阻塞基础验收。

| task_id（固定） | 数据集/目标 | 共享材料协调人 | 准入状态 |
|---|---|---|---|
| `chase_db1` | CHASE_DB1，眼底细小血管，二值区域 | A | PASS；14 病例、28 张标注图像 |
| `duke_dme` | Duke DME，OCT 视网膜积液区域，二值区域 | B | PASS；10 病例、110 张标注切片 |
| `ultrasound` | Ultrasound Nerve Segmentation，超声臂丛神经区域 | C | CONDITIONAL PASS（仅限本课程）；47 病例、5,558 张可用标注图像 |

以上准入判定和数量来自成员 C 提供的本地审计摘要（2026-12-06）。三套合计 71 个独立病例（各数据集分别计数）与 5,696 张可用标注图像。三人复核完整审计证据、病例清单、标签与授权后确认冻结版本，由协调人汇总发布。超声原公开有标注训练集为 5,635 张，当前审计可用 5,558 张。共享审计材料必须包含差额 77 张的逐项排除清单和理由。若复核导致数量变化，应发布新版本并由三人确认。

AROI 因未取得数据访问授权（FAIL），正式移出本项目；Duke DME 为正式替代数据集，任务 ID 为 `duke_dme`。原 FIVES/IDRiD 同样不纳入本版。三人不再尝试下载或使用 AROI；历史数据、日志和配置保留归档，不改名冒充新任务。旧版数据划分、权重与结果不可沿用为 Duke DME 的实验结果。

**迁移检查：** 更新所有 task_id 枚举、数据目录、模型/训练配置、Web 注册表、实验矩阵、报告和运行命令；清除正式配置中的旧任务 ID（历史归档除外）。使用本包 `shared/` 1.3，禁止仅修改旧配置名称而复用旧任务权重。

| model_id（固定） | 算法 | 负责人 | 类型 |
|---|---|---|---|
| `otsu` | Otsu（允许任务特定预处理） | A | 传统 |
| `adaptive_threshold` | 自适应阈值 | A | 传统 |
| `unet` | U-Net | B | CNN |
| `swin_unet` | Swin-Unet | B | Transformer |
| `medsam` | MedSAM | C | 提示式 |

### 1.1 三人共用三套数据与完整实验矩阵

A、B、C 每人都从正式来源下载所缺的 `chase_db1`、`duke_dme`、`ultrasound` 原始数据，已有匹配版本的合法原包直接复用。每人用共享转换脚本和冻结清单准备并验收全部三套数据。每种算法均使用统一的病例划分和参考标注，具体组合如下。

| 算法 | CHASE_DB1 | Duke DME | Ultrasound | 执行人 | 组合数 |
|---|---|---|---|---|---:|
| Otsu | 必做 | 必做 | 必做 | A | 3 |
| Adaptive Threshold | 必做 | 必做 | 必做 | A | 3 |
| U-Net | 必做 | 必做 | 必做 | B | 3 |
| Swin-Unet | 必做 | 必做 | 必做 | B | 3 |
| MedSAM | 必做 | 必做 | 必做 | C | 3 |

合计15组基础模型×任务实验（本组执行目标，非老师逐项要求）；B 负责6组独立训练/验证/测试，A 负责6组传统算法验证参数与测试，C 负责3组提示式实验及系统集成。MedSAM 额外提示模式分别记录，不计入模型种数，也不得将 oracle 结果冒充全自动结果。任何阻塞组合必须明确标记，不能用其他任务结果补齐。

任务 ID、算法 ID 全小写，不使用带空格、中文或大小写变体的 ID。UI 可显示中文名称。所有任务都是二值二维分割；不强制统一内部网络分辨率、训练框架或超参数。

## 2. 公共目录与交换方式

```text
project/
  shared/                  # 三人使用同一份公共模块，不各自重写
    __init__.py
    contracts.py           # Prompt / Predictor / 输入输出验证
    metrics.py             # 唯一的单图评价实现
    aggregate.py           # 按病例聚合
  datasets/<task_id>/
    raw/                   # 原始文件，禁止覆盖
    images/                # 原始空间的规范化 PNG 图像
    masks/                 # 原始空间的二值 PNG 标注
    splits.csv             # 唯一冻结清单
    dataset_meta.json      # 来源、标签映射、划分与审计信息
    dataset_files.sha256   # 冻结清单引用的全部规范图像/掩膜的 SHA256
  models/<model_id>/       # 原算法及专属依赖
    adapter.py             # 对外适配器（必交）
  checkpoints/<model_id>/  # 各任务权重及模型配置
  configs/                 # 模型和实验配置
  experiments/<run_id>/    # 实验原始输出
  web/                     # C 负责
  tests/                   # 公共接口与指标测试
  reports/                 # 审计、实验报告与使用说明
```

不使用 Git。通过共享文件夹、网盘或 ZIP 交换模块；不要传递整个 Python 虚拟环境。共享根目录由各自本机决定（支持 Windows/Linux），所有清单/配置路径使用相对路径和 `/`，不得写死盘符。各自保留原始代码、权重，禁止覆盖别人文件。公共模块和冻结清单只有一个发布版本；三人共同确认后由 C 或指定一人打包分发，记录版本和 SHA256。后续修改需同步所有人并重跑公共测试，不允许各自改指标。

## 3. 数据规范（先审计，再划分，再训练）

### 3.1 图像与标注

- 处理后的图像保留源图的原始 H×W 空间（不整体缩放、不裁块、不提前增强），统一无损 PNG；彩色 RGB，灰度可保留单通道 PNG，读取后复制为 RGB 三通道。禁止把 BGR 当 RGB。源图已是 8 bit 时保留其值；若有高位深数据，在共享材料中公布确定性的转换规则、记录原位深并保留 raw，不得静默截断。
- 掩膜为同一空间的单通道 PNG，磁盘值只能是 0 或 255。0 背景，255 目标。加载后转换为 uint8 的 0/1。拒绝未知标签或尺寸错配；禁止用双线性插值缩放标签。所有标注转换规则记录在元数据中。未知/未标注图像不等于空掩膜。
- CHASE_DB1 固定使用第一位专家标注作为主参考，第二位原始标注保留；如审计发现官方标注顺序不同先核实。左右眼同一病例。Duke DME 仅做人工标注的视网膜积液二值区域分割，不做视网膜层分割；不得将不同医师的掩膜混合，也不使用自动分割作为 GT。MAT 转换见第3.1.2节。Ultrasound 只使用有公开标注的原始 train 集，保留真实空掩膜；官方无标注 test 不作为定量测试集。
- 微小结构证据：按图、病例统计前景面积比例、阳性病例数、连通域面积（8连通）、等效直径（像素）；血管可另做宽度分布。报告空掩膜和异常样例。没有实测值前不可宣称符合任意面积阈值；老师未规定具体像素或比例阈值。

### 3.1.1 获取与审计执行入口

| 任务 | 首选下载入口 | 下载与审计注意事项 |
|---|---|---|
| CHASE_DB1 | <https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/> | 从官方页面取得实际 ZIP；核对 14 人/28 张预期规模、左右眼与双专家标注；核实第一专家文件规则 |
| Duke DME | <https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm> | 官网点击 FULL DATA SET IMAGES Zipfile；核验 10 病例、110 张人工标注切片；按第3.1.2节转换 MAT；教学科研用途，禁止图像再分发 |
| Ultrasound | <https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data> | 每位成员自行接受竞赛规则；可用已配置的 Kaggle CLI 下载；确认 subject 前缀及 train 图像/掩膜，排除无 GT 的官方 test |

Ultrasound 已有合法登录凭据时可运行：

```bash
kaggle competitions download -c ultrasound-nerve-segmentation -p datasets/ultrasound/raw
```

原始归档保留 SHA256、来源、日期、大小、许可；下载前检查磁盘、已有文件，解压前检查路径安全。Duke 官方直链（官网当前链接指向此地址）：<https://www.duke.edu/~sf59/Datasets/2015_BOE_Chiu2.zip>。本次网页核查无法实际下载 ZIP；以各成员本地合法取得的文件为准，优先复用已有文件，不重复下载。三套数据的规模均以实际审计为准。

### 3.1.2 Duke DME 专项转换及数据合规（三人均执行，B 协调共享材料）

1. 保留官方 ZIP 和 MAT 原始文件，记录哈希、大小、来源及许可。先列出 MAT 变量名称、形状、dtype、取值和 NaN 分布；可尝试 `scipy.io.loadmat`，若格式为 v7.3 再使用 `h5py` 并核对轴顺序。不要预设全部切片均有标注。
2. 按官方受试者文件识别患者，核验 10 人的病例映射；从原始图像数组及同一医生的人工积液标注识别对应切片。常见变量名为 `images`、`manualFluid1`、`manualFluid2`，仅作检查线索，实际文件与说明为准。固定第一位医生人工积液标注为主 GT，保留第二位供可选一致性分析，不混合两套参考。禁止用自动算法标注、层边界或第三方重编码替代主 GT。
3. 原始体数据可包含更多未标注切片。使用明确的人工标注切片索引与官方说明核实 110 张（每位患者 11 张），区分未标注切片与已标注但无积液切片。NaN 不得一律当背景；仅在证据确认切片已完整标注、对应 NaN 表示该处无积液的情况下才能转 0。若有真正未知区域，记录并阻塞/排除该样本，或三人另行统一有效区域评价协议，不私改公共指标。不得用 GT 是否有积液来选择保留切片。
4. 逐病例检查原图与 mask 轴序、形状、切片索引、前景比例，并生成叠加审计样例；在本地保留审计证据。图像高位深转换规则必须确定性、无 GT 依赖，保持原始 H×W。输出 `sample_id`（如 `P01_bscan_012`，仅为命名示例）、`patient_id`、二值 PNG、冻结清单及哈希，记录原始文件/索引映射。
5. 候选病例级划分 6/2/2（训练/验证/测试），先检查阳性病例和空标注分布，再冻结。仅 10 个独立病例，不因切片或增强扩大病例数；报告中明确小样本局限，避免过度解释两个测试病例的结果。可选补充病例交叉验证，但不得替换主实验冻结划分或混用结果。
6. Duke 官网明确允许教学与科研使用，禁止图像商业化和再分发；三人各自合法获取原始数据，在本机运行同一脚本，只交换代码、配置、清单、校验值与获准的统计材料，不互传 Duke 原图、处理后图像、叠加图或含原图的演示包。掩膜及其他衍生材料的共享须符合许可，未明确允许时仅本地保留并通过脚本重建。最终课程提交如需附测试数据，提供官方下载入口与重建命令，并使用允许分享的样例；必要时向老师说明授权限制。不得把受限数据放入公开网页或项目 ZIP。

### 3.1.3 Ultrasound 条件性准入（三人均核验，C 协调共享材料）

- 使用已合法获取的有标注 train 集，按 subject 分组，核实 47 病例、5,558 张可用标注图像。提供 `excluded_samples.csv`（原始相对路径、样本 ID、病例、排除理由、证据）和数量对账；77 张差额原因当前未知，不得臆造为重复或损坏。保留真实阴性样本；不能因为模型表现或掩膜为空而删除。
- 取得并保留本地审计中“仅限本课程”的条件细则与 Kaggle 条款；三人分别合法下载，不能共享账号凭据或转发受限数据。只在本课程授权范围内进行训练、推理和展示；禁止未经许可公开发布数据、图像衍生物或受限权重。若条件无法明确满足，标记 BLOCKED，先推进其他任务，不把 CONDITIONAL PASS 写成无条件通过。


### 3.2 冻结清单 `splits.csv`

UTF-8 CSV（可读 UTF-8 BOM），必需字段：

| 字段 | 说明 |
|---|---|
| `sample_id` | 数据集内唯一、稳定、文件名安全的字符串 |
| `patient_id` | 官方受试者/病例标识，不可用图片编号冒充 |
| `image_path` / `mask_path` | 相对于 `datasets/<task_id>/` 的路径 |
| `split` | 只能为 `train`、`val`、`test` |
| `height` / `width` | 原始空间尺寸，正整数 |
| `has_foreground` | 0 或 1，根据真实掩膜计算 |

示例（仅说明格式，不是实际数据）：

```csv
sample_id,patient_id,image_path,mask_path,split,height,width,has_foreground
example_L,P01,images/example_L.png,masks/example_L.png,train,960,999,1
example_R,P01,images/example_R.png,masks/example_R.png,train,960,999,1
```

元数据 `dataset_meta.json` 至少记录 task_id、source_url、citation、license_or_terms、patient_id_rule、label_mapping、image_conversion、split_seed、split_method、split_version、dataset_version、splits_sha256、dataset_files_sha256、各集合病例/图像/阳性数量以及审计报告路径。若存在已知物理间距可另存，但本项目主 HD95 统一使用像素。

### 3.3 划分约束

- 在切片裁块和数据增强之前进行患者分组划分。同一患者的全部样本只能属于一个 split。检查三个集合患者 ID 两两交集为空；检查精确重复、近重复与图像/标注配对，发现跨病例重复先核实、隔离并记录。
- 初始候选患者数量（实际审计后确定）：CHASE_DB1 8/3/3，Duke DME 6/2/2，Ultrasound 33/7/7。根据真实阳性病例分布调整；各集合应有目标阳性病例。默认随机种子 42，并记录确定性划分规则。数量不够时不得虚构患者，不得用数据增强增加独立病例数。
- 三人确认后冻结同一份 `splits.csv` 和 SHA256；不可各自划分。训练只用 train，验证用于选权重、阈值和提示策略；test 只在方案冻结后用于报告，不可反复按测试效果调参。裁块必须继承原病例与 split，验证/测试应拼回原图再评价。
- 数据来源、访问许可、患者映射、图像标注配对、split 检查全部通过，方可进入正式训练/评价。数据权限或阳性病例不足时明确报 CONDITIONAL PASS/FAIL，不默默换数据。

### 3.4 公共数据发布与三人本地同步（强制）

三人各自在本人环境合法取得全部三个原始归档。复用已校验且匹配版本的合法归档，缺少的由本人从正式渠道下载。Kaggle 数据由每人自行接受条款和合法下载，账户及密钥各自保管。小组确认各套数据的准入与划分后，每套发布一份共享版本，由 A 协调 CHASE_DB1、B 协调 Duke DME、C 协调 Ultrasound 的脚本和清单。三人分别使用共享脚本和清单在本地准备数据，核对样本、参考标注、划分和文件内容完全一致。

各套共享材料包含以下内容。

- 数据来源与获取步骤、授权说明、原始归档 SHA256（如取得相同归档版本）、数据准入审计和患者映射依据。
- 可重复执行的转换脚本及依赖、命令、标签映射规则；`splits.csv`、`dataset_meta.json`、`dataset_files.sha256` 及其 SHA256。
- 在许可范围内提供可共享的规范化校验样例。每人准备正式数据时使用同一原始版本、同一转换脚本和同一份冻结划分。
- `dataset_files.sha256` 按相对路径排序，每行使用 `64位小写SHA256`、两个空格、相对于 `datasets/<task_id>/` 的 POSIX 路径（例如 `images/example.png`）；覆盖冻结清单引用的全部图像和掩膜且无重复。路径不允许绝对路径或 `..`。元数据记录 `dataset_version`、`splits_sha256` 和 `dataset_files_sha256`。规范文件本身的摘要随发布通知传递。

每位成员对全部三套数据执行本地验收：

1. 核对数据版本、冻结 splits.csv 和 dataset_files.sha256 的 SHA256 与发布值一致。
2. 核对每个清单引用文件存在、内容 SHA256 一致、图像及标注尺寸一致、标注值域正确；核对患者 ID 在 train/val/test 间无交集，病例/样本/阳性计数与发布元数据一致。测试清单的样本 ID 和参考标注必须完全一致。
3. 保存 `reports/data_sync_<member_id>.md`，列出三套数据的版本、清单摘要、文件校验结果、各 split 的病例/样本数、缺失和异常，判定 PASS 或 BLOCKED。校验工具可由各自 Codex 按此规则实现；本公共包未包含下载、转换或数据验收脚本。
4. 发现不一致时查明原因并在小组内同步，由共享材料协调人汇总。只有三人全部通过该版本核验才能进行对应的正式实验。待同步任务可以使用标记明确的开发样例做 smoke test。

冻结的标准化数据在原始空间完全一致；模型内部的 resize、归一化、裁块、增强可以不同，由适配器实现并记录配置。所有最终评价使用同一原始空间真实掩膜。测试/验证不得使用训练增强。若确需变更冻结数据，三人共同确认，发布新版本并重验，受影响的实验全部重跑；禁止混用版本。

## 4. 统一推理接口（唯一公共契约）

每个算法目录必须提供 `adapter.py`，含以下函数。可在内部复用原始模型代码；不要求 A/B/C 共享训练脚本。

```python
from pathlib import Path
import numpy as np
from shared.contracts import Predictor, Prompt

def load_model(*, task_id: str, device: str,
               checkpoint_path: str | Path | None = None,
               config_path: str | Path | None = None) -> Predictor:
    ...  # 加载权重、配置并返回具有 predict 方法的对象

# 返回对象的方法：
def predict(self, image: np.ndarray, *, prompt: Prompt | None = None) -> np.ndarray:
    ...
```

`shared/contracts.py` 中的 `Predictor` 是结构化协议（Protocol），不要求继承某个基类。Web 系统通过 `(model_id, task_id, device, config/checkpoint)` 加载并缓存实例；不同任务的训练权重不能混用。

| 项目 | 强制约定 |
|---|---|
| image | numpy.ndarray，uint8，H×W×3，RGB，[0,255]，原图尺寸 |
| mask 返回值 | numpy.ndarray，uint8，H×W，唯一值 0/1，原图尺寸 |
| prompt | `None` 或公共 Prompt 类型；普通模型只接受 None（收到非空应显式报错） |
| device | `cpu`、`cuda` 或 `cuda:N`（若目标环境支持）；不支持时明确报错，不偷偷降级 |
| 输入与输出 | 不修改输入，不返回 logits、Tensor、文件路径、彩色叠加图或 0/255 数组 |
| 失败 | 缺权重/不支持任务/无效提示/格式错误应抛异常；不得用全零掩膜伪装失败 |

预处理、色彩转换（如内部灰度化）、归一化、裁块、拼接、预测阈值、后处理和原图尺寸恢复由模型适配器负责。概率图先在适当空间插值再阈值化，已二值化掩膜只能最近邻恢复。阈值默认 0.5 或经验证集确定，写入配置。Web 不做模型特有预处理。PyTorch 推理使用 eval/inference_mode；加载只使用可信来源权重，不能在导入时自动训练、下载或启动 Web。

示例：

```python
from models.unet.adapter import load_model
from shared.contracts import validate_image, validate_mask
from shared.metrics import evaluate

model = load_model(task_id="duke_dme", device="cpu",
                   checkpoint_path="checkpoints/unet/duke_dme/best.pth",
                   config_path="configs/unet_duke_dme.json")
validate_image(image)
pred = model.predict(image, prompt=None)
validate_mask(pred, image.shape[:2])
metrics = evaluate(pred, gt_mask)  # 仅当有真实标注时
```

模型返回只含 mask，计时由外层统一测量（避免每个适配器自定义返回字典）；CUDA 时在计时前后同步对应设备。计时范围为单图 predict 的预处理、推理、后处理，不含一次性权重加载、磁盘 IO、指标和绘图；如自动提示生成在 predict 外部，另记录提示耗时，并报告两者合计。人工提示耗时单独标注或留空。预热次数、设备、精度、批量大小需记录，速度不能跨硬件直接排名。

### 4.1 MedSAM 提示规范

公共类型定义等价于：

```python
from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class Prompt:
    boxes: tuple[tuple[int, int, int, int], ...]
    source: Literal["manual", "auto", "oracle"]
```

- 框为 `(x_min, y_min, x_max, y_max)`，原图像素坐标，左上包含、右下排除；`0 <= x_min < x_max <= W`、`0 <= y_min < y_max <= H`。框数可多于1；原图到内部坐标的转换由 MedSAM 负责。多框预测二值 mask 取并集，策略写入配置。
- `None` 表示无提示。MedSAM 收到 None 应报清晰错误，由调用方要求提示或先执行自动提示算法；不能悄悄用 GT 生成框。`Prompt(boxes=(), source="auto")` 明确表示自动提议没有候选，输出全零是有效预测，并记录 zero proposals；人工/理想提示要求至少一框。
- `manual`：人工仅查看原图画框，记录提示与操作协议，不看 GT；`auto`：由无需测试 GT 的候选算法生成，允许利用 train/val 固定参数；`oracle`：从 GT 生成，仅作理想提示上限对照。
- 自动提示与普通模型可以在相同完整测试集比较；若自动提示算法依赖另一个分割器，标明整个组合及代价，不把它当纯 MedSAM。人工提示单独标注。Oracle 只在 GT 阳性子集运行（不借助真实阴性信息虚构预测），报告覆盖数和框规则；不能与完整测试集全自动结果直接排名。若暂时没有可用自动提示，可先报告人工/理想提示实验并清楚说明限制，不虚构全自动结果。
- 对 CHASE_DB1 树状血管、Duke DME 离散积液，允许使用多框/局部裁块提示，但参数仅在训练/验证集制定。不要把每张图一整张框默认视为可靠方案。

## 5. 权重和模型交付规范

每个 `(model_id, task_id)` 对应一个配置文件；传统模型可无权重，MedSAM 可共享官方预训练权重但各任务提示配置不同。建议路径 `checkpoints/<model_id>/<task_id>/best.pth`；共享 MedSAM 权重可位于 `checkpoints/medsam/shared/medsam_vit_b.pth`，明确配置引用。路径不是强制文件扩展名，模型适配器必须按实际配置加载。

配置 JSON 必含 `spec_version`, `model_id`, `task_id`, `checkpoint_path`（无则 null）, `checkpoint_sha256`（无则 null）, `source`, `preprocess`, `input_size_or_patch`, `threshold`, `postprocess`, `prompt_strategy`（无则 null），训练模型另附 `training_config`、最佳权重选择依据和 split hash。路径相对项目根目录。发布依赖版本与最小 CPU/GPU 推理命令，检查目标设备能否运行；不要求强行安装同一套全部依赖，若环境冲突优先协商兼容版本。模型代码、配置和权重缺一不可。

## 6. 统一评价指标（所有人直接调用同一模块）

```python
from shared.metrics import evaluate
result = evaluate(pred_mask, gt_mask)
```

输入两个同尺寸 H×W、uint8、0/1 掩膜，严查形状与类型。只评前景，不含背景作为一个独立类别平均。定义 TP、FP、FN、TN 为全图像素计数。所有分数为 0–1 小数，HD95 单位 px，展示时可转百分比但文件保存原始数值。禁止加入不一致的 epsilon 或把未定义值当 0。

| 指标字段 | 公式或定义 | 优劣 |
|---|---|---|
| `dice` | 2TP / (2TP+FP+FN) | 越大越好 |
| `iou` | TP / (TP+FP+FN) | 越大越好 |
| `precision` | TP / (TP+FP) | 越大越好 |
| `recall` | TP / (TP+FN) | 越大越好 |
| `hd95` | 双向边界最近距离各取95百分位，再取最大值 | 越小越好 |

HD95 的项目固定定义：用二维4连通十字结构腐蚀，边界为 mask AND NOT eroded_mask，图像外为背景；用欧氏距离变换求两边界之间最近距离，分别计算 95% 分位（线性插值），取二者较大值。像素间距统一 (1,1)，在原始空间计算，不能用裁块/网络输入尺寸代替。不同库可能采用合并双向距离再取分位的变体，禁止混用。若有真实物理间距，可额外报告 `hd95_mm`，不得混入主 `hd95`。

### 6.1 空掩膜统一约定（尤其重要）

| GT | Pred | Dice | IoU | Precision | Recall | HD95 |
|---|---|---:|---:|---:|---:|---|
| 空 | 空 | 1 | 1 | null | null | null |
| 非空 | 空 | 0 | 0 | null | 0 | null |
| 空 | 非空 | 0 | 0 | 0 | null | null |
| 非空 | 非空 | 公式 | 公式 | 公式 | 公式 | 有限值（不相交也可计算） |

这是一致性约定，不是唯一行业标准。HD95 空掩膜没有可比较的边界，统一记 `null` 并记录 `empty_case`，不能记成 0（否则漏检可能反被认为边界更好）。Python 用 None，JSON 用 null，CSV 留空；UI 显示 N/A。保存 `tp, fp, fn, tn, gt_positive, pred_positive, empty_case`，并保留 `hd95_unit="px"`。没有 GT 时不调用 evaluate，显示未提供标注。完全相同的非空掩膜所有重叠指标为1，HD95为0。

### 6.2 聚合与正式结果表

主结果以**病例等权宏平均（patient macro）**为准：先对每个患者的有效图像指标平均，再对患者均值等权平均。每个数据集、模型、提示来源、测试协议单独聚合；不把三个任务的像素或 HD95 混在一起排名。

必须输出两套子集：`all`（完整测试集）和 `gt_positive`（GT 非空图像）。后二者的病例数可能不同。对每一指标排除 null，但同时报告 `n_valid_images`、`n_valid_patients`、`n_images`、`n_patients`；可输出图像等权均值作为补充，不能代替病例等权。报告四种 empty_case 数量、GT 阳性图像数、完全漏检数和阴性图像误报数；HD95 有效覆盖率必须与均值一起出现，避免仅在预测成功样本上计算导致偏高评价。若一个指标全为 null，其均值也为 null。

不把推理失败当作 null 指标略过；失败写入 status/error，必须重跑或注明该实验未完成，不能称为正式完整结果。Oracle 的评估子集单独命名并注明不可直接比较。所有模型共享同一测试清单和参考标注。

可选微小结构专项指标（P1）：血管宽度分桶召回率、clDice；积液小连通域检出率；神经小面积病例召回率。先在 train/val 选规则并固定；不阻塞五项必做指标。

## 7. 实验记录与文件导出

每次运行唯一 `run_id`，例 `C_medsam_duke_dme_auto_001`，禁止覆盖已有正式运行。目录：

```text
experiments/<run_id>/
  run_meta.json
  per_sample.csv
  summary.json
  predictions/<sample_id>.png
  prompts.jsonl              # 仅提示式模型
  logs.txt
  examples/                 # 成功/失败叠加图
```

`run_meta.json`：spec_version, run_id, model_id, task_id, split, dataset_version, splits_sha256, dataset_files_sha256, checkpoint_sha256, config_sha256, device, environment_versions, seed, prompt_mode (`none/manual/auto/oracle`), timing_protocol, expected_samples, completed_samples, failed_samples, status。保存实际运行命令和配置；数据审计及训练日志可引用路径。

`per_sample.csv` 必含 `sample_id,patient_id,status,error,dice,iou,precision,recall,hd95,hd95_unit,tp,fp,fn,tn,gt_positive,pred_positive,empty_case,inference_ms,prompt_ms`，失败指标留空，status 为 ok 或 error。对自动/人工提示追加 prompt 记录文件，每条含 sample_id, source, boxes, strategy_id；预测 PNG 为 0/255，文件名与 sample_id 一致。`summary.json` 采用公共 aggregate 输出，至少含 all/gt_positive 的病例宏平均、图像均值、有效数量及空掩膜统计。

正式实验完整性检查：预期样本集合来自冻结测试清单（oracle 明确仅 GT 阳性）；实际 CSV sample_id 集合与预期相同，无重复、无错误记录，所有预测存在、尺寸正确，病例、数据版本、文件清单 hash 和 split hash 匹配。不得仅用挑选的成功图像生成指标表。

## 8. Web 集成约定（C 负责）

Web 不直接调用各模型训练脚本，只调用 adapter 和 shared.metrics。按 `task_id`/`model_id` 映射实际模型配置及权重；加载失败给出明确提示。支持真实图像上传、算法与任务选择、MedSAM 手动框输入（原图坐标映射）、原图/掩膜/叠加图、透明度、可选 GT 上传与指标展示、结果保存（掩膜 PNG，指标 JSON/CSV）。无 GT 时不显示虚假评分。导出的数据应包含任务、模型、配置/权重版本和提示来源。所有模型在原图空间输出。

允许先用显式标记为 mock 的测试适配器开发 UI，但最终演示必须用真实模型，模拟结果不得混入正式实验。项目仅用于课程研究展示，不用于临床诊断。若某任务不支持某模型，禁用选项并说明，不能把其他模型结果冒充该模型。Gradio 是建议方案，不要求开发 HTTP API。

## 9. 三名成员的完整实施计划（按人执行，不重复开发）

### 9.1 所有人先做的公共任务

| 编号 | 工作 | 完成条件 |
|---|---|---|
| COM-01 | 检查本地项目、Python/硬件、磁盘、已有数据、依赖 | 保存环境报告；不覆盖现有代码，不强制使用 CUDA | 
| COM-02 | 安装或核查公共依赖；运行 `python -m unittest discover -s tests -p test_shared.py -v` | 公共测试全通过，保存日志；共享代码版本一致 |
| COM-03 | A、B、C 每人合法获取全部三套原始数据，下载本人缺少的原包 | 三套原始数据均可读取，分别记录来源、权限与 SHA256，缺失标 BLOCKED |
| COM-04 | 每人使用小组共享的转换脚本、冻结清单及摘要准备三套数据 | 使用同一数据版本及 split，不自行划分；核对所有图像/掩膜 hash |
| COM-05 | 每人分别对三套数据执行本地验收（第3.4节） | `reports/data_sync_<member_id>.md` 记录三套 PASS 或 BLOCKED；三人确认后才开展对应正式任务 |
| COM-06 | 在三套相同数据运行自己负责的算法，调用公共指标 | 实验配置/预测/逐图结果/病例汇总/提示记录齐全，测试样本完整 |
| COM-07 | 写本人技术报告与 PPT 部分，准备答辩问题 | 每种算法原理、预处理、参数、评价规则、失败案例、贡献可解释 |

COM-01~03 与本地审计复核可同时执行。COM-04~05 使用小组确认的共享材料，三人在各自环境使用同一套转换脚本和清单。已合法拥有且校验一致的原始归档直接复用。任务阻塞时记录原因，继续推进独立的算法和界面开发。同一任务三人必须使用同一正式版本。

### 9.2 成员 A：两种传统分割，覆盖全部三套数据

**数据与实验任务。** 自行获取、准备并验收三套数据，在每套数据上实现和测试 Otsu 与 Adaptive Threshold。协调 CHASE_DB1 的共享审计材料、转换脚本与冻结清单。

| 阶段/编号 | 执行内容 | 验收证据 |
|---|---|---|
| A01 | 审计 CHASE_DB1：核对左右眼配对、专家掩膜、患者映射、尺寸与标注值域、微小血管分布 | `reports/data_audit/chase_db1.md`、样例、病例映射与异常记录 |
| A02 | 编写确定性转换及病例级划分程序；三人确认后冻结并发布 | `tools/prepare_chase_db1.py`、`splits.csv`、`dataset_meta.json`、`dataset_files.sha256`、运行说明 |
| A03 | 完成三套数据同步；实现 Otsu 适配器 | `models/otsu/adapter.py`；3份任务配置；各任务真实 smoke test |
| A04 | 实现自适应阈值适配器，验证窗口大小、C、目标极性与预处理 | `models/adaptive_threshold/adapter.py`；3份任务配置；各任务真实 smoke test |
| A05 | 用 train/val 固定传统算法的参数；对两算法分别执行三套冻结 test | 6组正式实验目录，全部调用公共指标，完整预测及统计 |
| A06 | 整理传统算法对三种目标的失败分析，向 C 提交可加载代码 | 适配器、配置、依赖、运行命令、3任务测试样例或样例引用、实验索引 |

建议：CHASE_DB1 试眼底绿色通道、反相与局部对比增强；Duke DME 可尝试灰度/局部区域处理；Ultrasound 可尝试中值滤波以抑制散斑。参数只依据 train/val 决定。Otsu 和自适应阈值须是可解释的不同基线，不得将一个函数换名重复报告；若老师认为二者过于相近，先共同确认是否补充区域生长或其他传统方法。不能因为传统算法效果差就丢弃测试样本或隐藏结果。

A 正式实验组合：`otsu × {chase_db1, duke_dme, ultrasound}`，`adaptive_threshold × {chase_db1, duke_dme, ultrasound}`。每个组合至少一个冻结测试运行，记录验证参数选择；无训练权重时配置 checkpoint 为 null。

### 9.3 成员 B：CNN/Transformer，覆盖全部三套数据

**数据与实验任务。** 自行获取、准备并验收三套数据，在每套数据上分别训练、验证和测试 U-Net 与 Swin-Unet。协调 Duke DME 的共享审计材料、转换脚本与冻结清单。

| 阶段/编号 | 执行内容 | 验收证据 |
|---|---|---|
| B01 | 复核 Duke DME 本地 PASS 证据、官网许可、MAT 变量与人工积液标注、患者映射、已标注切片及正负病例数 | `reports/data_audit/duke_dme.md`、标签映射依据、样例、病例映射、异常记录 |
| B02 | 编写确定性 MAT 转换与病例划分；确认每集有阳性病例，发布冻结版本 | `tools/prepare_duke_dme.py`、`splits.csv`、`dataset_meta.json`、`dataset_files.sha256`、运行说明 |
| B03 | 完成全部三套数据同步；检查模型源代码、环境与预训练权重；实现统一数据读取与训练脚本 | 数据加载 smoke test、训练配置、环境报告 |
| B04 | 实现 U-Net 及适配器，在三任务分别跑通小样本训练和推理 | `models/unet/adapter.py`、训练入口、3任务配置与 smoke 日志 |
| B05 | 实现 Swin-Unet 及适配器，核查 patch/window/位置编码与权重兼容性 | `models/swin_unet/adapter.py`、训练入口、3任务配置与 smoke 日志 |
| B06 | 按任务独立训练/验证两个模型，共6组；按验证集确定最佳权重和阈值 | 6套训练日志、配置、最佳权重、权重 SHA256、验证选择依据 |
| B07 | 用冻结 test 推理、恢复原图空间；输出6组正式结果 | 逐图记录、预测、病例汇总、成功/失败图、实验索引 |
| B08 | 向 C 提交可独立加载的两模型模块及6套权重 | 适配器、配置、权重、依赖、启动/推理命令、各任务 smoke test |

初始建议（需在本机验证，并非最优超参数）：U-Net 与 Swin-Unet 使用 BCE+Dice Loss，AdamW 或模型官方建议优化器；先确认显存与训练吞吐，再选 batch size、学习率和训练轮数。可先测试 224/256 尺寸 patch（Swin-Unet 优先采用官方兼容输入），验证/测试滑窗重叠拼接回原图。微小血管和积液不应因整图强制缩放消失；记录前景保留、滑窗覆盖和阈值。训练与增强只用 train，val 决定权重、阈值，test 不参与选择。两模型可共享训练入口但无需强求完全相同的内部参数；记录预算、预训练和差异。Swin-Unet 官方代码参考 <https://github.com/HuCaoFighting/Swin-Unet>。训练能在本地或获准的服务器运行，不假设所有设备支持 CUDA；没有权重和实际日志不可声称训练完成。

B 正式实验组合：`unet × {chase_db1, duke_dme, ultrasound}`，`swin_unet × {chase_db1, duke_dme, ultrasound}`。每组为独立任务权重，不能把某任务权重当成另一个任务正式训练结果。

Duke DME 为已选定正式任务，不再执行 AROI 获取或训练。B 优先复用本地已审计数据，交付 MAT 转换脚本、主参考医生和切片索引证据、冻结清单及哈希。若个人下载受阻，记录原因并继续另外两个任务的开发；不得绕过授权或替换其他数据集。

### 9.4 成员 C（你）：MedSAM 覆盖全部三套数据，负责 Web 系统

**数据与实验任务。** 自行获取、准备并验收三套数据，在每套数据上完成 MedSAM 实验。协调 Ultrasound 的共享审计材料、转换脚本与冻结清单。搭建 Web，并接入 A、B 交付的四个算法适配器。

| 阶段/编号 | 执行内容 | 验收证据 |
|---|---|---|
| C01 | 复用或合法下载 Kaggle 有标注 train；核对 subject 编号、连续帧、图像与掩膜、空标注和前景大小；复核仅限课程条件与 77 张差额 | `reports/data_audit/ultrasound.md`、病例映射、`excluded_samples.csv`、条件与数量对账、异常记录与样例（本地） |
| C02 | 编写确定性转换与病例划分；冻结并发布 Ultrasound | `tools/prepare_ultrasound.py`、`splits.csv`、`dataset_meta.json`、`dataset_files.sha256`、运行说明 |
| C03 | 同步三套数据；部署官方 MedSAM，核对权重和设备；真实单图推理 | `models/medsam/adapter.py`、权重与 SHA256、3任务 smoke 日志 |
| C04 | 分任务设计提示协议，仅在 train/val 调整；记录提示坐标、来源与生成耗时 | 3份任务配置、自动提示代码及验证结果；无测试 GT 参与自动提示 |
| C05 | 对三个任务完成 MedSAM 正式评估，人工/理想提示如另做须分开报告 | 3组主协议实验、`prompts.jsonl`、逐图结果、覆盖率及失败分析 |
| C06 | 同步开发 Web，先用明确标记的 mock 测试，后替换为真实模型 | `web/app.py`、模型注册与缓存、上传/显示/导出功能测试 |
| C07 | 接收 A/B 的模块、配置、权重；逐模型逐任务联调 | 15个组合的真实推理 smoke test（记录失败和原因）；无 mock 冒充正式结果 |
| C08 | 汇总三人实验，完成答辩演示、使用说明、发布包及系统测试 | `reports/system_test.md`、`reports/final_matrix.csv`、`reports/system_manual.md`、真实演示样例 |

MedSAM 首选官方预训练权重，暂不要求微调。主实验优先采用不依赖 test GT 的自动提示：可从图像生成候选框、采用验证集确定的规则或固定局部网格，多框掩膜并集；若调用其他成员模型生成提示，必须公开组合依赖、总耗时并单独标明协议。对于树状血管、离散积液，预期边界框可能不理想，不能以理想框替代主结果。自动提示失败要记录；允许自动零候选返回空预测（不是推理错误）。若确实无法实现合格自动提示，保留明确标注的人工/理想提示对照，主矩阵该格注明提示协议和限制，不声称公平的全自动比较。Oracle 只在阳性子集运行，不能冒充全测试集；人工操作仅看原图。详见第4.1节。

Web 推荐 Gradio；不要求 HTTP 服务、前后端分离或额外框架。实现原图上传、任务与算法选择、原图坐标交互画框、推理、掩膜/叠加、透明度、可选真实标注指标、下载 PNG/JSON/CSV、错误提示。无标注不计算分割质量指标。多模型对比、局部放大、批量处理为增强功能；先确保五算法三任务基本功能。先实现 mock 与加载器，不等待所有训练结束。最终系统必须切换为真实模块，mock 默认关闭且不进入结果。

C 正式实验组合：`medsam × {chase_db1, duke_dme, ultrasound}`。三种任务均须有明确提示协议，额外提示模式另建 run_id。C 同时负责接收其他成员结果、生成总表，不替其他成员伪造结果。

### 9.5 交接清单：谁发什么、谁接收

| 交付 | 发布人 | 接收人 | 必备材料 | 交接条件 |
|---|---|---|---|---|
| CHASE_DB1 共享材料 | A 协调发布 | 三人均使用 | 转换脚本、冻结 CSV、meta、hash、审计、来源/许可、命令 | 三人分别校验全部病例和文件 |
| Duke DME 共享材料 | B 协调发布 | 三人均使用 | MAT 转换脚本、人工积液标签与切片索引、病例清单、哈希、阳性分布、许可 | 三人合法取得原包并重建同一冻结版本；禁止传图 |
| Ultrasound 共享材料 | C 协调发布 | 三人均使用 | 转换脚本、冻结清单与哈希、subject 提取规则、排除清单、使用许可 | 三人均核验有标注 train、病例划分和课程使用条件 |
| Otsu/Adaptive | A | C | 两 adapter、6任务配置、依赖、运行命令、6组实验 | 按第4节真实推理成功 |
| U-Net/Swin-Unet | B | C | 两 adapter、6任务配置和权重、hash、训练日志、6组实验 | 加载匹配权重，真实推理成功 |
| MedSAM/Web | C | A、B（核验） | adapter、权重/配置、提示记录、3组实验、系统及使用说明 | 确认提示协议、真实推理与界面导出 |
| 答辩/报告 | 三人各写本人部分，C 汇总系统与总实验表 | 全员复核 | 原理、数据、实验、异常、来源、个人贡献 | 不用预测数值或空模板充当结果 |

无需 Git。交接可用 ZIP/共享目录，数据传递受许可限制；若不能共享数据，只传转换程序和清单，各自合法下载重建。不要传虚拟环境、缓存、账号 token 或密钥。每个成员压缩包可命名 `member_A_delivery_v1.zip` 等，包含 `DELIVERY.md`（文件清单、依赖、加载/实验命令、实际状态、已知问题）、代码、配置、允许共享的权重、实验及哈希。C 按相对目录接收，避免覆盖公共模块；不把受限数据放入最终公开发布包；交接时对 Duke 与 Ultrasound 的原图、处理后图像、叠加图、预测及可能受限权重逐项审查许可，未获准材料在本地重建，或仅共享统计、代码及可分享的证据。

### 9.6 阶段与验收时间（建议，不是老师指定的内部日期）

| 日期（2026） | A | B | C | 小组验收 |
|---|---|---|---|---|
| 12月6–7日 | 协调 CHASE_DB1 共享材料 | 协调 Duke DME 共享材料 | 协调 Ultrasound 共享材料、准备 MedSAM 环境 | 每人下载缺少的数据并盘点全部三套，报告权限问题 |
| 12月8–9日 | 两传统适配器、验证 | 两网络 smoke test、启动训练（数据准入后） | MedSAM smoke、提示验证、Web mock | 各任务冻结并同步；所有已就绪算法真实 smoke |
| 12月10–12日 | 6组正式传统实验 | 6组模型训练/验证/测试 | 3组 MedSAM 评估、Web开发 | 导出逐图、病例汇总、权重和配置 |
| 12月13–14日 | 交接模块，修复问题 | 交接模块，修复问题 | 集成五算法三任务、系统测试 | 15格矩阵逐项核验；完整性及公平性检查 |
| 12月15–16日 | 数据、传统部分 PPT | 深度模型部分 PPT | MedSAM、系统演示与总表 | 答辩材料、实际运行演练、已知限制 |
| 12月17日起 | 共同答辩 | 共同答辩 | 共同答辩 | 老师规定答辩开始日 |
| 12月18–30日 | 按反馈完善 | 按反馈完善 | 系统及交付包完善 | 复核报告、代码、说明、引用 |
| 12月31日20:00前 | 三人确认最终提交 | 三人确认最终提交 | 三人确认最终提交 | 老师规定截止时间 |

优先级 P0：三任务数据审计、五种基线、15格目标矩阵、五项指标、可运行系统和提交材料。P1：微小结构专项指标、失败分析、系统多模型比较。P2：合理算法改进、消融、交叉验证。若数据同步、许可或硬件阻塞，不得为赶日期跳过审计；记录阻塞、继续不依赖部分，三人及时确认替代方案。日期不保证一定完成，依赖实际下载、训练及模型兼容性。

### 9.7 公共与最终验收

- 公共测试：完美重叠、已知部分重叠、空/空、GT阳性预测空、GT空预测阳性、两点欧氏距离5 px、非对称边界分位、非法形状/类型/像素、矩形坐标越界/空自动提示、病例等权与图像等权、null覆盖率与失败记录拒绝。附带单元测试仅覆盖合成用例。
- 数据：三份准入报告、冻结清单、文件摘要；三位成员同步报告均核验相同版本，患者无跨集合重叠。
- 模型：每个 adapter 在全部三任务至少一个真实图像 smoke test，检查输入未被修改、原图尺寸、uint8 0/1、模型任务权重、缺权重和错误提示；MedSAM 检查无提示、坐标越界、零候选、原图映射。
- 实验：`reports/final_matrix.csv` 15行（每模型×任务），字段 `owner,model_id,task_id,run_id,dataset_version,splits_sha256,prompt_mode,status,summary_path,issue`；缺失或不完整显式 `BLOCKED/PARTIAL`，不可用其他任务填充。成功行引用真实记录；主表按任务分别报告全体和阳性子集结果、有效计数、HD95覆盖率，MedSAM 提示模式注明，非同协议结果不直接排名。
- 系统：验证五种算法和三个任务的加载及真实推理、上传格式异常、无 GT、错误尺寸 GT、掩膜导出与指标一致、MedSAM 框映射；任何不支持的组合明确禁用并解释，不能静默切换模型。系统测试报告记录环境、用例、状态和证据路径。
- 最终提交：答辩 PPT、实施报告、源码、可运行软件、必要测试数据（合规获取/提供）、使用说明、数据划分说明、实验记录及引用。每个人写自己的技术工作与贡献，三人共同核对；C 汇总系统和实验总表，报告和 PPT 可协商统一格式，不要求 C 独写全部。

## 10. 给本地 Codex 的执行指令（每个人复制对应身份）

共同指令：

> 完整阅读 `CV_Team_Implementation_Spec_v1.3.md`，以其为唯一团队实施规范。检查当前项目目录、已有代码与数据、环境、磁盘和依赖；优先复用，不覆盖或删除已有文件，不共享凭据，不使用 Git 协作。先执行公共测试。本人须自行合法获取并在本地准备 CHASE_DB1、Duke DME、Ultrasound 三套数据。已有匹配原包直接复用，缺少的从第3节正式入口下载。使用小组统一脚本和冻结清单，对三套数据分别验收并执行本人的算法。只执行本人成员任务和交接责任，不重复实现 shared 指标及其他成员算法。当前轮进行 COM-01~03、数据准入复核和开发 smoke test，正式训练以第9节阶段验收为准。可继续独立任务；如缺权限、冻结清单、权重或设备，输出明确阻塞和所需材料。实际执行并保存证据，禁止虚构结果。每阶段更新 `reports/status_<member_id>.md`（PASS/PARTIAL/BLOCKED/NOT_STARTED、证据路径、下一步），需要用户授权的远程计算、付费、许可操作先确认。后续按第9节阶段逐项执行。

A 的身份附加指令：

> 我是成员 A。按第9.2节完成 A01–A06。本人自行获取、准备并验收 CHASE_DB1、Duke DME 和 Ultrasound，使用三套统一数据完成 Otsu、Adaptive Threshold 的 6 组实验，同时协调 CHASE_DB1 共享材料。交付两个适配器、6份配置、实验结果及运行说明给 C。不重新实现公共指标，不承担深度模型训练或 Web。首次执行 A01、公共检查和可并行的 smoke test；后续待冻结清单确认再执行正式实验。

B 的身份附加指令：

> 我是成员 B。按第9.3节完成 B01–B08。本人自行获取、准备并验收 CHASE_DB1、Duke DME 和 Ultrasound，在三套数据分别训练、验证和测试 U-Net 与 Swin-Unet，共 6 组，同时协调 Duke DME 共享材料。交付两个适配器、6套权重/配置、训练日志和实验结果给 C。先复核 Duke DME 审计证据、MAT 转换和本机硬件并跑小样本，等待冻结后执行正式训练。不要重写公共指标或开发 Web。

C 的身份附加指令：

> 我是成员 C。按第9.4节完成 C01–C08。本人自行获取、准备并验收 CHASE_DB1、Duke DME 和 Ultrasound，在三套数据执行 MedSAM 提示式实验，同时协调 Ultrasound 共享材料，并负责 Web 开发、五模型集成、总表和系统测试。先审计超声、部署 MedSAM 单图 smoke test、并行开发明确标记的 mock 界面。其他四种算法由 A/B 提供适配器和配置/权重，我只负责接入与测试，不重新训练。正式实验必须使用统一冻结数据；不得使用测试 GT 生成自动提示，不得将 mock 结果或 oracle 结果混入正式全自动比较。

## 11. 来源与说明

- 课程作业说明：《计算机视觉课程实践作业说明》，第19–21页；第一页为提交时间及材料要求。
- CHASE_DB1：<https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/>
- Ultrasound：<https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data>
- Duke DME 官方数据及许可：<https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm>；原始论文 Chiu et al., Biomedical Optics Express 6(4), 1172–1194 (2015), <https://doi.org/10.1364/BOE.6.001172>；杜克大学论文记录 <https://scholars.duke.edu/publication/1070974>。
- MedSAM 官方实现：<https://github.com/bowang-lab/MedSAM/blob/main/MedSAM_Inference.py>
- MONAI 指标文档：<https://monai.readthedocs.io/en/stable/metrics.html>；HD95实现参考 <https://monai-dev.readthedocs.io/en/stable/_modules/monai/metrics/hausdorff_distance.html>。本组明确采用自己的空掩膜与聚合约定，不声称与所有库默认行为相同。

本版不包含 Git 协作要求。文档及发布元数据的 spec_version 统一使用 1.3；附带接口代码的常量同步为 1.3，任务枚举替换为 `duke_dme`，接口签名及指标数值规则沿用上一版。

本规范中接口、路径、空掩膜规则、病例宏平均、默认种子、候选划分及交付流程为本组设计建议，不是老师指定实现。本地审计摘要已提供上述准入与数量，但完整审计报告、各成员数据同步、冻结划分、模型运行与 Web 集成仍待验证；无任何真实实验结果在此文档中生成。
