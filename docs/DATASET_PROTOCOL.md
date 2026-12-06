# 公共数据与冻结协议

## 原始数据取得与路径

三人各自合法获取全部原始归档。在当前项目中，各任务的发布元数据、匿名冻结清单及 SHA256 位于 `datasets/releases/<task_id>/`，由 `datasets/releases/index.json` 给出文件摘要。初始版本沿用 Phase 00 已批准的病例分组。源图、GT、预测和受限派生图像均在本地保存。

| 任务 | 原始归档路径（默认） | 下载和许可 |
|---|---|---|
| CHASE_DB1 | `data/raw/chase_db1/CHASEDB1.zip` | 从 Kingston 取得原始 ZIP，保留 CC BY 4.0 署名。来源版本以固定 SHA256 核对。 [Kingston](https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/) |
| Duke DME | `data/raw/duke_dme/2015_BOE_Chiu2.zip` | 从 Duke 页面选择完整数据 ZIP，限研究和教育，按要求署名。图像及受限衍生物在本人机器重建。 [Duke 源与许可](https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm) |
| Ultrasound | `data/raw/ultrasound/ultrasound-nerve-segmentation.zip` | 用本人 Kaggle 账号接受条款后从比赛页面下载。本项目维持仅限本课程的条件性准入。 [Kaggle 数据](https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data) |

保留原件，计算原始 ZIP SHA256。合法获取因网络或权限失败时记录实际阻塞。旧工作区布局会自动发现，克隆后可用 `--raw-root` 和 `--data-root` 指定本地根。所有成员可在仓库根执行 `python scripts/prepare_all.py` 和 `python scripts/verify_all.py`。`--rebuild-check` 用原包证明重编码的逐文件摘要，`--manifest-only` 用于没有任何图像的 CI。固定 Pillow 版本，重建遇到编码字节差异时保持当前发布摘要并报告实际版本。

## 病例、标注与现有发布

| 数据集 | 版本 | 病例 train/val/test | 图像 train/val/test |
|---|---|---:|---:|
| CHASE_DB1 | `chase_db1_v1` | 8/2/4 | 16/4/8 |
| Duke DME | `duke_dme_v1` | 6/2/2 | 66/22/22 |
| Ultrasound | `ultrasound_v1` | 33/7/7 | 3908/837/813 |

- CHASE_DB1 的左右眼同属一个病例，主参考取第一观察者 `_1stHO.png`，第二观察者留作候选分析。
- Duke DME 仅用 110 张人工标注切片，按 MAT 受试者文件和一基切片索引配对，`manualFluid1` 的有限正标签为前景。未标注切片和真正未知像素不得转为空标注。
- Ultrasound 使用原 Kaggle train 图片和人工掩膜，按 subject 分组。5,635 对中剔除 69 张掩膜冲突的精确重复和 8 张同标注的冗余重复，保留 5,558 对。逐项理由与摘要留在 `excluded_samples.csv`。未标注官方 test 一律排除于定量实验。

图像及二值 0/255 PNG 掩膜保留原始高宽，训练时可作内部增强或裁块，但病例 split、原图坐标和 GT 保持一致。完整冻结文件包含全部样本的 ID、病例、split、尺寸、前景标记和每个文件的 SHA256。载入用 `shared.dataset.FrozenDataset` 或 `read_samples` 与 `load_sample`。测试集合及摘要的任何变更需小组批准和新版本。超声阴性和 Duke 已完整标注的阴性继续参与评价。
