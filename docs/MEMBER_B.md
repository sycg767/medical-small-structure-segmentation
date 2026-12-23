# B 部分四模型交接

[版本清单](../results/member_b/README.md) · [16 组汇总](../results/member_b/benchmark_summary.csv) · [推理接口](INTERFACE_SPEC.md)

公开部分包含四个自动分割适配器、推理代码、超声困难负样本损失、16 组部署配置、原实验配置和汇总指标。完整训练工程、第三方骨干源码及资源、权重、原图、标注、逐图记录和预测掩膜在组内按授权保管。请勿把完整交付包推入仓库。

## 离线资源

1. 在仓库外解压组内 B-handoff 包。在该目录运行 `python -B verify.py`。确认 `checkpoints/` 与 `b_models/` 同属一个目录。不要直接把交付目录加入 Python 搜索路径，以免同名模块遮蔽公共工程。
2. 在独立 Python 3.12 环境中准备与设备匹配的 PyTorch 和 torchvision，按需安装 `requirements/member_b.txt`。原 PPU 使用厂商环境，勿直接覆盖。只检查公开摘要时安装 `requirements/shared.txt` 即可。
3. 启动前把 `MEDSEG_B_HANDOFF` 设为上面同时包含两个子目录的绝对路径。默认值为项目根目录下的 `data/B-handoff`。公共注册器还需要 `MEDSEG_CHECKPOINT_ROOT` 指向其 `checkpoints` 子目录。显式传入的权重路径优先，加载时核验 SHA-256。
4. U-Net、U-Net++ 从本地交付包使用经摘要校验的骨干模块。SegFormer-B2 使用本地 `b_models/mit-b2` 下两个配置文件和已微调的权重。nnU-Net 2D 从配置中的 plans 还原网络，依赖 nnunetv2。适配器不自动下载资源。

在仓库根目录使用 PowerShell 运行单张图片，按实际目录修改路径。输出使用新文件名。

```powershell
$env:MEDSEG_B_HANDOFF = (Resolve-Path ../B-handoff).Path
$env:MEDSEG_CHECKPOINT_ROOT = Join-Path $env:MEDSEG_B_HANDOFF checkpoints
python -B -m scripts.infer_b --model unet --task ultrasound --device cpu --image input.png --output mask.png
```

## Python 调用与 Web 对接

```python
import numpy as np
from PIL import Image
from models.member_b import load_model

net = load_model(model_id="unetplusplus", task_id="ultrasound", device="cpu")
with Image.open("input.png") as image:
    rgb = np.array(image.convert("RGB"))
mask = net.predict(rgb, prompt=None)
```

输入是原尺寸 RGB uint8，返回同尺寸 H×W、uint8、0/1 掩膜。命令行输出 PNG 为 0/255。模型 ID 为 `unet`、`nnunet`、`unetplusplus`、`segformer_b2`。任务 ID 为 `chase_db1`、`duke_dme`、`ultrasound`、`octa500_3m_faz`。

独立入口支持全部 16 组。当前共享注册器只识别原协议的模型与任务。扩展模型和 FAZ 接入 Web 前，请由团队复核注册表、任务清单、UI 名称与数据版本，避免给未训练的模型添加 FAZ 占位结果。公共清单和 Web 在本次提交中保持不变。

## 复现要点

- U-Net、U-Net++、SegFormer-B2 在 224×224 图块上推理，滑窗步长 160，按 Hann 权重融合。nnU-Net 采用固定划分的 2D 训练方案，推理步长比例 0.5，关闭镜像增强。
- 超声 U-Net++ 032 与 030 共用第 45 轮权重。像素阈值 0.60，整图前景总面积小于 2048 像素时置空。超声 SegFormer-B2 045 使用 0.50，无面积过滤。二者训练均使用整图分类辅助、阴性加权和困难负样本挖掘，推理时关闭分类判空。
- [训练损失](../models/member_b/negative_loss.py) 只对来自整图阴性的图块挖掘困难背景。图块内选前 1% 的高分像素，批次内选困难程度最高的 50% 阴性图块。总损失为加权分割损失加 0.2 倍分类损失和 0.15 倍困难负样本损失。
- OCTA-500 仅使用 3M FAZ，按组内病例划分 140/20/40。SegFormer-B2 053 在 052 中断后重新初始化，降低学习率并进行梯度裁剪。此前已查看相同测试集的中断参考结果。
- [U-Net++ 上游](https://github.com/MrGiovanni/UNetPlusPlus)、[nnU-Net 上游](https://github.com/MIC-DKFZ/nnUNet)、[MiT-B2 初始化来源](https://huggingface.co/nvidia/mit-b2)。U-Net 源码以原配置中 backbone_sha256 和本地交付包的实现为准。源码与数据沿用各自授权范围。
