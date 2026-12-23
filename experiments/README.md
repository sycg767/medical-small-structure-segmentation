# 本地实验目录

运行日志、逐图记录、模型预测和样例默认保存在此目录的本地运行子目录。提交到 Git 的匿名配置、运行元数据和汇总结果保存在 `results/member_a/`、`results/member_b/` 或 `results/member_c/`，索引见 [实验协议](../docs/EXPERIMENT_PROTOCOL.md)。

## MedSAM 自动提示验证

在项目根目录使用 Python 3.12 和 `requirements/medsam.txt` 的环境。准备 Duke DME、Ultrasound 的冻结数据及配置指定的官方 MedSAM 权重后运行。

```powershell
python -m tools.validate_medsam_learned_prompts --task duke_dme --run-id C_medsam_duke_dme_val_learned_prompts_001
python -m tools.validate_medsam_learned_prompts --task ultrasound --run-id C_medsam_ultrasound_val_learned_prompts_001
```

定位器只用冻结训练集学习前景热图和图像级前景概率。MedSAM 使用原版权重。验证比较现有提示和两种框边距，按阳性病例宏平均 Dice 选边距，再选阴性误报最少的判空阈值。阈值相对同一框不判空时允许新增漏检数最多为阳性图像数的 10%，阳性 Dice 降幅最多为 0.02。

每个本地运行目录保存配置、定位器权重、逐图预测、逐图指标、所选提示参数和验证摘要。中断后可用相同命令加 `--resume`，重用已保存的定位器和已完成的逐图记录。该命令只读取训练与验证集图像，正式测试单独登记。

验证完成后，可固定同一组定位框，用热图最高 1/256 像素的平均概率再校准判空。该步骤复用逐图分割指标，遵循相同的漏检与 Dice 上限，结果写入运行目录的 `heat_gate_calibration/`。

```powershell
python -m tools.calibrate_medsam_heat_gate experiments/C_medsam_duke_dme_val_learned_prompts_001
python -m tools.calibrate_medsam_heat_gate experiments/C_medsam_ultrasound_val_learned_prompts_001
```

## 超声候选框验证 v2

使用超声冻结训练集微调热图定位器，在高响应阴性区域加额外损失，并用训练图像的候选框及抖动框训练裁块验证器。验证阶段比较框覆盖，从原框和新版候选框策略中选方案，再比较判空分数。选参条件为阳性病例宏平均 Dice 至少达到 v1，完全漏检数至多等于 v1，优先减少送入 MedSAM 的阴性图像。

```powershell
python -m tools.train_ultrasound_prompt_v2
python -m tools.validate_ultrasound_prompt_v2 experiments/C_medsam_ultrasound_val_prompt_v2_001
python -m tools.screen_ultrasound_prompt_consistency experiments/C_medsam_ultrasound_val_prompt_v2_001
python -m tools.validate_ultrasound_prompt_v2 experiments/C_medsam_ultrasound_val_prompt_v2_001 --consistency
python -m tools.calibrate_ultrasound_high_gate experiments/C_medsam_ultrasound_val_prompt_v2_001
```

需要同一冻结划分上的 v1 验证运行目录及原版 MedSAM 权重。对照复用经校验的 v1 验证预测记录，改变框的样本由同一 MedSAM 重新分割。对原热图分数至少为 0.95 的候选，用翻转和位移后的热图一致性复查。最终对照和判空参数在运行目录的 `focused_validation/`，验证结果登记在 `results/member_c/validation/`。

## MedSAM 自动提示正式测试

`C-EXP-010` 与 `C-EXP-011` 分别对应 Duke DME 和 Ultrasound。正式配置保存在各自的 `results/member_c/` 记录目录，记录验证阶段选出的定位器、紧框边距、判空阈值和权重 SHA256。配置冻结后，运行阶段只接收任务 ID，逐张生成测试预测。

```powershell
python -m tools.run_medsam_frozen_prompts run --task both
```

该命令校验本机验证运行目录中的定位器权重和官方 MedSAM 权重。中断后可用同一命令恢复已完成的逐图预测。预测完成后，公共评价脚本复算归档的原版自动提示掩膜与优化掩膜，并在本地运行目录保存 `comparison.json`、逐图和逐病例指标。两组覆盖完整且基线复算一致后，登记为正式结果。

## MedSAM 图像编码器 LoRA 与掩膜解码器联合微调

使用现有 MedSAM 环境、本机 CUDA 和冻结数据。依赖 C-EXP-007 的血管微调权重、C-EXP-010/011 使用的官方权重与两套本地定位器。先训练，检查 `trained.json`，再运行独立测试。单任务可用 `chase_db1`、`duke_dme` 或 `ultrasound` 替换 `all`。

```powershell
python -u -m tools.finetune_medsam_lora --task all
python -u -m tools.evaluate_medsam_lora --task all
```

| 实验 | 初始化与同提示对照 | 轮次 | LoRA / 解码器初始学习率 |
|---|---|---:|---:|
| C-EXP-012 | C-EXP-007，四象限自动框 | 16 | 0.0006 / 0.00005 |
| C-EXP-013 | C-EXP-010，固定学习式定位与判空 | 12 | 0.0005 / 0.00007 |
| C-EXP-014 | C-EXP-011，固定学习式定位与判空 | 1 | 0.0002 / 0.00002 |

随机种子 42，batch size 1。仅训练 ViT-B 最后两层 Q、V 的低秩增量（rank 8，alpha 16）及掩膜解码器。定位器和提示编码器保持冻结。训练集全量生成图像提示，只有非空框产生梯度。血管和积液在偶数轮水平翻转。AdamW 预热 5% 后余弦衰减，阳性损失为 0.3 BCE 加 0.7 Soft Dice，阴性用 BCE。训练和验证采用 1024 像素 PyTorch 双三次插值与 BF16 混合精度，缓存只到冻结前缀。血管和积液每两轮按全体验证 Dice 与阳性验证 Dice 的等权平均选模，并列优先阳性。超声预先固定一轮，只验收终点。无框图像在验证和测试中以空预测参与计算。

训练目录 `experiments/C_medsam_<task>_joint_lora_001/` 包含源码摘要、冻结配置、验证轨迹、最佳增量与恢复状态。未完成的同配置运行可重发原命令恢复，已有权重不会覆盖。独立实验请使用新的运行目录、权重文件名和实验编号。将 LoRA 合入原模型后，正式测试加载标准权重，以原版 skimage 预处理和 FP32 推理，首张有框图与共享适配器逐像素比对。Duke 和超声另核对全部测试框与既有记录。测试结束后用公共评价程序复算原尺寸 PNG、生成病例摘要和本地失败样例，写入实验登记并重建汇总。组间差异反映整套联合训练方案，不能单独归因为 LoRA。

## 第二轮分任务联合微调

保留原数据、固定定位器和评价协议。使用同一 MedSAM 环境，训练前可用第一条命令在训练集小样本上验证梯度与原尺寸输出。第二条命令依次执行三组训练、验证、测试和汇总。运行期间不要重复启动，停止后可用同一命令续跑。单项可指定任务 ID。

```powershell
python -u -m tools.run_medsam_round2 --smoke --task all
python -u -m tools.run_medsam_round2 --task all
```

| 编号 | 初始化 | 训练与推理 | 验证 |
|---|---|---|---|
| C-EXP-015 | C-EXP-012 | 血管全图与四个重叠框裁块各自训练，局部特征融合 20% 对齐的全图特征，重叠处加权拼接 | 12 轮，每 3 轮验证，局部预测权重候选 0.35、0.65、0.90 |
| C-EXP-016 | C-EXP-013 | 积液阳性使用 0.3 BCE 与 0.7 Focal Tversky，FP 和 FN 权重为 0.55 和 0.45，幂为 4/3 | 12 轮，每 2 轮验证 |
| C-EXP-017 | C-EXP-011 | 超声从官方权重与既有学习式提示重新开始，阴性 BCE 乘 0.2，每轮遍历有框训练图像 | 3 轮，每轮验证，同时对照 C-EXP-011 和 C-EXP-014 |

种子 42，最后两个 ViT 块的 Q、V 使用 rank 8、alpha 16 的 LoRA，与解码器联合训练。验证与测试均用 FP32、skimage 双三次插值。仅在完整验证集上选择训练轮次、分割阈值（0.30 至 0.70，间隔 0.10）与血管融合权重。前两项选择分数为 0.7 倍阳性 Dice 加 0.3 倍全体 Dice。超声为 0.7 倍阳性 Dice 加 0.2 倍全体 Dice 和 0.1 倍阴性正确判空率，各项先按病例聚合。完整测试集的无框图像均按空掩膜计入。目标 0.8 不参与筛选测试样本或决定是否登记。

每组在 `experiments/C_medsam_<task>_joint_lora_002/` 留存配置、历史、恢复状态、预测和病例结果。推理使用 `models.medsam.multiscale.load_model`，传入对应实验配置与共享 Prompt。队列状态和通过完整验收的对照表保存在 `reports/member_C/joint_lora_002/`，仅成功后登记 PASS。比较多项改动的整体结果，不单独归因于某一项。
