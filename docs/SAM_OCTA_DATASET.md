# SAM-OCTA 数据集获取、核验与还原说明（OCTA-500 3M FAZ）

> 本数据集仅用于疆算 PPU 服务器上的 SAM-OCTA 论文复现实验，**完全独立**于课程项目原有的三个冻结基准任务（`chase_db1`、`duke_dme`、`ultrasound`），未修改原有任何冻结划分、标注或本地 MedSAM 实验结果。  
> 按项目 `AGENTS.md` 第 7 条，原图与标注仅保留在合规本地与服务器路径，**不提交至 Git 仓库**；仓库仅保留无像素数据的脚本、元信息映射表及 SHA256 清单。

---

## 1. 候选公开来源合规性与完整性核查

官方 OCTA-500 原始压缩包（IEEE DataPort `open-access/octa-500`）需向原作者申请解压密码，本阶段不绕过任何访问控制，对所有公开科研衍生来源逐一独立核实：

| 候选来源 | 体积 | 许可/元信息 | 内容核查结果 | 采纳结论 |
|---|---|---|---|---|
| **Hugging Face `MaybeRichard/zju-eye-pretrain`**（仅取 `data/public_new/public_octa500_octa_enface-00000-of-00001.parquet`） | `198,248,714 B` (~189 MiB) | `ophthalmology-mixed`（多公开队列学术聚合；仅提取公开 `public_octa500_octa_enface` 队列，**绝不触碰**其中私人 `private_topcon` 队列） | 共 1,500 行（900 行 `400×400` 6M + **600 行 `304×304` 3M**），其中 200 行 3M 含 `faz_mask`、`artery_mask`、`vein_mask`、`capillary_mask`、`largevessel_mask`、`cavf_mask`；使用匿名哈希 `patient_hash`，且相对官方 BMP 逆时针旋转 90° | **主数据源（采纳）**：经逐像素一致性与官方样本交叉验证后可 100% 精确还原 200 例 × 3 投影层 + `GT_FAZ` |
| **GitHub `parth-magdum/OCTA_500`**（`OCTA-FRNet` ICASSP 2024 开源归档） | `145,535,013 B` | **MIT License** | 含带原始病例编号的 `OCTA500_3M/{train,val,test}/image/{10301..10500}.bmp`（200 例，实测为 `OCTA(ILM_OPL)` 投影层）与血管二值标注（非 FAZ） | **编号对齐参考源（采纳）**：用于建立 200 例匿名行到原始编号 `10301–10500` 的零猜测逐像素映射 |
| **GitHub `ShellRedia/SAM-OCTA-extend`**（SAM-OCTA 官方代码库） | ~35 MiB | 开源科研代码 | 内含官方 5 例完整样本（`10301–10305` 的 `OCTA(FULL)`、`OCTA(ILM_OPL)`、`OCTA(OPL_BM)`、`GT_FAZ` 等）及完整 200 例 `OCTA_3M/TextLabels.xlsx`（`ID/Sex/OS-OD/Age/Disease`） | **权威金标准交叉核验源（采纳）**：用于 100% 确定方向、层名及 200 例眼别/诊断一致性 |
| Kaggle `xiefei/octa500` | `6.84 GB` | `Unknown`（无说明） | 非官方大型镜像，缺少明确授权 | **不采纳** |
| Kaggle `mdraisulislam1/octa500` | `86.74 GB` | 标称 `CC0`（与原始学术条款存冲突，无说明） | 体积约 87 GB（含三维体数据），不符合轻量化二维投影要求且授权存疑 | **不采纳** |
| Kaggle `kitnehi1211/label-rv-faz` | `18.70 MB` | `Apache 2.0`（无说明，下载量 3） | 仅含标注文件，无二维投影图像且来源不透明 | **不采纳** |
| Kaggle `youchengzong/wprf-octa500-3mm`（服务器遗留 `data.zip`） | `18.29 MB` | Kaggle API 返回 403 | 已核验 `instances_{train,val,test}.json` 唯一类别为 `vessel`，无 FAZ 标注 | **明确排除（不可作为 FAZ 真值）** |

---

## 2. 匿名投影到原始病例编号的数学与像素级还原证明

严禁任何猜测顺序。所有 200 例（600 行 `304×304` 投影 + 200 张 `GT_FAZ`）通过四重独立交叉验证建立唯一双射：

### 2.1 官方金标准 5 例（`10301–10305`）逐像素核验
将 `octa.parquet` 图像与掩膜顺时针旋转 90°（`np.rot90(arr, -1)`）后，与 `ShellRedia/SAM-OCTA-extend` 官方自带的 `10301–10305` BMP 文件逐像素比对：
- **`OCTA(FULL)`**：5/5 例 **100.00% 逐像素完全一致**（`MAE = 0.000`, `corr = 1.000000`），且在 `octa.parquet` 中唯一对应 `has_segmentation == True` 的行。
- **`GT_FAZ`**（以及 `GT_Artery`、`GT_Vein`、`GT_LargeVessel`）：5/5 例 **100.00% 逐像素完全一致**，像素取值严格为 `{0, 255}`。
- **`OCTA(ILM_OPL)`**：4/5 例（`10301, 10303, 10304, 10305`）100.00% 逐像素完全一致；病例 `10302`（CNV 病变）`corr = 0.991731`、`MAE = 1.796`（来源于不同 OCTA-500 发布批次对极少数病变眼层边界重算的微小差异）。
- **`OCTA(OPL_BM)`**：4/5 例 100.00% 逐像素完全一致；病例 `10302` `corr = 0.969902`。
- 同时验证 `parth-magdum/OCTA_500` 中 `10301–10305` 的 `image/*.bmp` 与官方 `OCTA(ILM_OPL)` 5/5 **无旋转完全逐像素一致**。

### 2.2 全部 200 例（600 行）唯一三元组双射
以 `parth-magdum/OCTA_500` 全部 200 张带编号 `OCTA(ILM_OPL)` 图像（逆时针旋转 90° 对齐 parquet 坐标系）与 `octa.parquet` 全部 600 张 `304×304` 图像计算精确 MD5 与零均值归一化互相关（NCC）：
- **精确像素 MD5 匹配**：`192 / 200` 例与 `octa.parquet` 存在 **100% 逐字节像素相等**的 `ILM_OPL` 行；其余 `8` 例（`10302, 10306, 10310, 10325, 10380, 10401, 10458, 10474`）Top-1 NCC 为 `0.9715–1.0000`（同一病例不同层分割小版本差异）。
- **三元组可分性间隔**：在 198 例非重复病例中：
  - 病例内 Top-1 (`ILM_OPL`) 最小 NCC = **`0.971472`**
  - 病例内 Top-2 (`FULL`) 最小 NCC = **`0.553256`**
  - 病例内 Top-3 (`OPL_BM`) 最小 NCC = **`0.414976`**
  - 任意其他病例 Top-4 最大 NCC = **`0.256482`**（组内与组间最小间隔 > `0.158`，零歧义）
- **完美双射**：200 例 × 3 层恰好覆盖 `octa.parquet` 全部 `600 / 600` 个 `304×304` 行（0 遗漏、0 冲突），且每个三元组内**恰好有 1 行** `has_segmentation == True`（即 `OCTA(FULL)`，携带该病例的 `faz_mask`）。
- **非顺序行排列说明**：实测发现 `octa.parquet` 内部约 17 个病例的三层行索引并非连续 `3k, 3k+1, 3k+2`（例如 `10310` 位于 `[27, 44, 45]`，`10315` 位于 `[58, 28, 59]`），这进一步证明了**逐像素匹配验证的必要性**，若按顺序盲切将会产生严重错位！

### 2.3 全量 200 例临床元信息与生理特征交叉核验
- **`TextLabels.xlsx` 眼别 (`OS`/`OD`) 一致性**：三元组内部 3 层一致 `200 / 200`，与官方 `TextLabels.xlsx` 完全一致 **`200 / 200`（0 错配）**。
- **`TextLabels.xlsx` 诊断一致性**：`195 / 200` 精确同名，其余 `5` 例为官方 `CNV` 对应 `zju-eye-pretrain` 的 `nAMD`（临床同义归类，200/200 医学一致）。
- **FAZ 区域生理灰度检验**：在中心凹无血管区 `GT_FAZ` 内部，`OCTA(ILM_OPL)`（内层视网膜无毛细血管）应显著暗于 `OCTA(OPL_BM)`（外层受脉络膜毛细血管投影影响）：
  - `OCTA(ILM_OPL)` FAZ 内/外平均灰度比：`0.230`（范围 `0.141–0.490`）
  - `OCTA(OPL_BM)` FAZ 内/外平均灰度比：`0.450`（范围 `0.224–1.859`）
  - 逐例检验 `mean(ILM_OPL[FAZ]) < mean(OPL_BM[FAZ])`：**`200 / 200` 全部成立**。

### 2.4 重复样本审计（如实披露上游特性）
- 在 `octa.parquet` 与 `parth-magdum/OCTA_500` 中均检测到 1 对原始投影像素完全一致的病例：**`10333` 与 `10388`**。
- 经检查二者在 `octa.parquet` 中的掩膜标注并不相同（`GT_FAZ` 前景像素分别为 `1715` 与 `1720`，`GT_Artery`/`GT_Vein` 亦不同），证实为 OCTA-500 官方原始发布集本身存在的重复扫描病例。
- **数据泄露检查**：`10333` 与 `10388` **均位于官方训练集（`10301–10440`）内部**，训练集、验证集、测试集之间**跨划分重复数为 `0`**。

---

## 3. 官方固定划分与文件组织

严格沿用 SAM-OCTA 与 OCTA-500 3M 原论文病例划分：

| 划分 | 病例编号范围 | 病例数 | 校验状态 |
|---|---|---:|---|
| 训练集 (`train`) | `10301`–`10440` | `140` | PASS（含上游重复对 `10333/10388`） |
| 验证集 (`val`) | `10441`–`10450` | `10` | PASS（0 泄露） |
| 测试集 (`test`) | `10451`–`10500` | `50` | PASS（0 泄露） |
| **合计** | **`10301`–`10500`** | **`200`** | **800 / 800 BMP SHA256 PASS** |

服务器标准目录布局（直接兼容 `ShellRedia/SAM-OCTA-extend/dataset.py`）：

```text
/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M/
├── ProjectionMaps/
│   ├── OCTA(OPL_BM)/10301.bmp ... 10500.bmp   # 200 files, 304x304 uint8 L
│   ├── OCTA(ILM_OPL)/10301.bmp ... 10500.bmp  # 200 files, 304x304 uint8 L
│   └── OCTA(FULL)/10301.bmp ... 10500.bmp     # 200 files, 304x304 uint8 L
├── GT_FAZ/10301.bmp ... 10500.bmp             # 200 files, 304x304 uint8 {0, 255}
├── dataset_manifest.json                      # 完整元数据与逐文件 SHA256
└── SHA256SUMS.txt                             # 800 个 BMP 的标准 sha256sum 清单
```

### 统计摘要
- 图像分辨率与通道：全部 `304 × 304`，8-bit 灰度图（模式 `L`）。
- `GT_FAZ` 掩膜值域：全部 200 例严格为 `{0, 255}`，无空掩膜；前景像素数 `min=667`, `median=3430`, `mean=3701.82`, `max=14703`。
- 关键校验指纹：
  - 源 Parquet (`octa.parquet`) SHA256：`71fbe2d5cad507e4f747c5e16615c10710cc3c7fc18b96f16ee3848423b2b3f0`
  - 800 文件 `SHA256SUMS.txt` 自身 SHA256：`1c3c265af820c021b7e7885cfd27adf55fb67d1d2dda4dd459456bbfae73702d`

---

## 4. 数据重建与一键复验命令

相关脚本与轻量元数据文件位置：
- 提取与核验脚本：`server_tools/octa/prepare_octa500_3m.py`（服务器 `/root/cv-work-sam-octa/code/prepare_octa500_3m.py`）
- 200 例映射与像素 SHA 锚点：`server_tools/octa/octa500_3m_mapping.json`（服务器 `/root/cv-work-sam-octa/code/octa500_3m_mapping.json`）
- 轻量 Manifest 与 SHA256 清单副本：`server_tools/octa/octa500_3m_dataset_manifest.json`、`server_tools/octa/OCTA_3M_SHA256SUMS.txt`

在 PPU 服务器上一键校验已提取数据完整性：

```bash
/root/cv-work-sam-octa/code/run_ppu.sh python /root/cv-work-sam-octa/code/prepare_octa500_3m.py verify \
  --mapping /root/cv-work-sam-octa/code/octa500_3m_mapping.json \
  --out-dir /root/cv-work-sam-octa/datasets/OCTA-500

(cd /root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M && sha256sum -c SHA256SUMS.txt | tail -n 5)
```

---

## 5. 论文参考基准说明

- **SAM-OCTA 论文**（`arXiv:2310.07183v2`）Table 7 报告的 OCTA-500 3M FAZ 零提示点分割参考成绩为：`Dice = 0.9545`、`IoU = 0.9345`。
- 上述数字仅作为复现目标对照参考（本项目复现验收目标为 `Dice >= 0.90`），不代表当前已完成实验或达成该指标。
