# 项目实施规范 v1.4

课程项目为《微小结构医学图像分割系统设计与实现》。12 月 17 日起答辩，2026 年 12 月 31 日 20:00 为报告截止时间。交付包含答辩 PPT、代码、实施报告、可运行软件、必要测试材料、数据划分、实验证据与使用说明。

| 任务 ID | 数据 | 二值前景 |
|---|---|---|
| `chase_db1` | CHASE_DB1 | 第一观察者标注的细小视网膜血管 |
| `duke_dme` | Duke DME | 第一医师人工标注的视网膜积液 |
| `ultrasound` | Ultrasound Nerve Segmentation | 臂丛神经标注区域 |

五种基线为 Otsu、自适应阈值、U-Net、Swin-Unet、MedSAM。各自覆盖三个任务，共 15 组基础实验。三人在各自机器上准备全部数据，使用同一份公共数据命令和验收程序。医学原图和标注按授权在本机获取和重建。历史候选 AROI 已退出正式项目。

Web 验收包括原图载入、模型选择、提示绘制、推理、掩膜叠加、可选 GT 指标和结果导出。最终验收记录真实模型运行及失败案例。所有模型和数据均按 [实验协议](EXPERIMENT_PROTOCOL.md) 提供可复现的交付材料。可选 MedSAM 微调及提示改进另设实验。

v1.4 负责工程及协作流程，接口和指标沿用已验收的 v1.3 数值契约。以下链接分别定义执行职责，减少重复的规则表述。

- [团队任务](TEAM_TASKS.md) · [数据协议](DATASET_PROTOCOL.md) · [推理接口](INTERFACE_SPEC.md)
- [评价协议](EVALUATION_PROTOCOL.md) · [实验协议](EXPERIMENT_PROTOCOL.md) · [GitHub 协作](COLLABORATION_GUIDE.md)
- [变更记录](CHANGELOG.md) · [历史规范 v1.3](archive/PROJECT_SPEC_v1.3.md)
