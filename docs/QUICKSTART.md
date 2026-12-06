# A、B、C 快速启动

收到私有仓库邀请后，使用自己的 GitHub 账号克隆工程：

```bash
git clone https://github.com/sycg767/medical-small-structure-segmentation.git
cd medical-small-structure-segmentation
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux shell 运行 `source .venv/bin/activate`。每个人先完成 README 的环境、三套原包获取、`prepare_all.py`、`verify_all.py` 及公共测试。旧工作区已匹配的合法原包可复用。把三套 `verify_all.py` 的 `PASS` 摘要和 `splits_sha256` 写入数据验收 Issue。

## A

从 `main` 建 `feat/a-otsu` 和 `feat/a-adaptive`。将各算法适配器放进 `models/otsu/` 和 `models/adaptive_threshold/`，按任务写配置及参数选择。使用 `FrozenDataset` 取原图与参考掩膜，在验证集选参数。导出三个冻结测试集的预测，然后用公共评价脚本记录 A-EXP-001 至 A-EXP-006。

## B

依赖为 `requirements/training.txt`。已有 CUDA 环境先核对 PyTorch 版本、设备和模型所需显存。分别在 `feat/b-unet`、`feat/b-swin-unet` 开发模型、训练与适配器，对三套数据各做训练、验证和测试。交付 B-EXP-001 至 B-EXP-006 的配置、结果摘要和可取得权重的 SHA。验证样例应在 C 的 Web 环境通过原图尺寸推理。

## C

安装 `requirements/medsam.txt` 与所需的 Web 依赖。`python -m tools.fetch_medsam` 校验现有官方权重或从 Zenodo 获取。历史三组结果见 `results/member_c/`。需做新 MedSAM 运行时保留历史目录，在新的 Git 工作区执行 `python -m tools.run_medsam_ultrasound --task ultrasound --stage both`；另外两个任务按正式任务 ID 替换。真实推理 Web 使用 `python -m web.app --device cuda:0`。在 `feat/c-web` 接收、核对和测试 A、B 的适配器及配置。提交期把总表、运行说明、合法测试材料和报告合并到发布包。
