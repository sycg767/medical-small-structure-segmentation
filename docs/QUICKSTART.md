# A、B、C 快速启动

收到私有仓库邀请后，使用自己的 GitHub 账号克隆工程，**统一使用 Python 3.12**（与 CI 和锁定的 `Pillow==12.3.0` / `numpy==2.4.6` 一致）：

```bash
git clone https://github.com/sycg767/medical-small-structure-segmentation.git
cd medical-small-structure-segmentation
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux shell 运行 `source .venv/bin/activate`。先安装公共依赖并跑通基线检查：

```bash
python -m pip install -r requirements/shared.txt
python -m unittest discover -s tests -v
python scripts/verify_all.py --manifest-only
```

按 [数据协议](DATASET_PROTOCOL.md) 各自获取三份原始归档并放入 `data/raw/<task_id>/`，执行 `python scripts/prepare_all.py` 和 `python scripts/verify_all.py`。旧工作区已匹配的合法原包可复用。把三套 `verify_all.py` 的 `PASS` 摘要和 `splits_sha256` 写入数据验收 Issue。

## A（Otsu / 自适应阈值）

从 `main` 建分支 `feat/a-otsu`、`feat/a-adaptive`（**不要直接推送 `main`**）。在 `models/otsu/adapter.py` 和 `models/adaptive_threshold/adapter.py` 实现统一接口（见下节骨架及 [接口规范](INTERFACE_SPEC.md)），并提交 `configs/<model_id>_<task_id>.json`。

- `requirements/shared.txt` 仅含 `numpy`、`scipy`、`Pillow`；若额外使用 `opencv-python` 或 `scikit-image`，请在 PR 与依赖说明中写明。
- 使用 `shared.dataset.FrozenDataset` 读取原图与 GT，在 `val` 上选参；导出 `test` 预测时须保存为**单通道灰度（`mode="L"`）、像素仅 `0` 或 `255` 的 PNG**（`model.predict()` 返回 `0/1`，保存前乘 `255`）。
- 用公共脚本评估并登记 `A-EXP-001` 至 `A-EXP-006`：

```bash
python scripts/evaluate.py --task chase_db1 --model otsu --predictions <pred_dir> --out <out_dir>
```

## B（U-Net / Swin-Unet）

从 `main` 建分支 `feat/b-unet`、`feat/b-swin-unet`（**不要直接推送 `main`**）。依赖参考 `requirements/training.txt`：

- **CUDA 环境注意**：Windows 下直接 `pip install -r requirements/training.txt` 默认安装 CPU 版 PyTorch。请先按本机 CUDA 版本用官方源安装 GPU 版（例如 `pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126`），再运行 `pip install -r requirements/shared.txt` 核对版本；若复用已有 CUDA 环境，确认 `torch.cuda.is_available()` 为 `True` 且 `Pillow==12.3.0`。
- 交付训练代码、`models/unet/adapter.py`、`models/swin_unet/adapter.py`、6 个 `configs/<model_id>_<task_id>.json`、权重获取方式与 SHA256，以及 `B-EXP-001` 至 `B-EXP-006` 的测试摘要（预测 PNG 同样为 `0/255` 灰度图，用 `scripts/evaluate.py` 计算）。验证样例需支持原图尺寸推理以便接入 Web。

## C（MedSAM / 公共集成）

安装 `requirements/medsam.txt` 与 Web 依赖。`python -m tools.fetch_medsam` 校验现有官方权重或从 Zenodo 获取。历史三组结果见 `results/member_c/`。需做新 MedSAM 运行时保留历史目录，在新的 Git 工作区执行 `python -m tools.run_medsam_ultrasound --task ultrasound --stage both`；另外两个任务按正式任务 ID 替换。真实推理 Web 使用 `python -m web.app --device cuda:0`。在 `feat/c-web` 接收、核对和测试 A、B 的适配器及配置。提交期把总表、运行说明、合法测试材料和报告合并到发布包。

## 适配器最小骨架（供 A、B 参考）

```python
import numpy as np


class ExampleAdapter:
    def predict(self, image: np.ndarray, prompt=None) -> np.ndarray:
        # image: HxWx3 uint8 RGB；返回 HxW uint8 二值掩膜，取值仅 0 或 1
        h, w = image.shape[:2]
        return np.zeros((h, w), dtype=np.uint8)


def load_model(*, task_id, device, checkpoint_path=None, config_path=None):
    return ExampleAdapter()
```

## 提交 PR 前自检

```bash
python -m unittest discover -s tests -v
python scripts/verify_all.py --manifest-only
python scripts/summarize_results.py --check
python scripts/check_upload.py
```

确认 `git status` 不含原图、标注、预测图、权重或个人凭证，再推送功能分支并向 `main` 提 PR。
