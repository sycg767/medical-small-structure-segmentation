# 微小结构医学图像分割系统答辩讲稿

主讲人：曾甜甜。全篇 13 页均为正式内容页（无隐藏备份页、无“感谢聆听”页），主讲约 9 分 25 秒，另留 35 秒缓冲。

分工：曾甜甜负责 A 传统算法，刘文哲负责 B CNN/Transformer，宋亚轩负责 C MedSAM 与系统集成。

使用：PowerPoint“备注/演讲者视图”可查看与本文完全一致的逐页讲稿与核对来源。

## 第1页　微小结构医学图像分割系统设计与实现

建议用时 15 秒，累计 0:00–0:15。

各位老师好，我是曾甜甜，代表宋亚轩、刘文哲和我本人汇报《微小结构医学图像分割系统设计与实现》。接下来我将从研究挑战与统一评测、三条算法路线与消融验证、跨任务结果诊断，以及 MicroSeg Studio 系统落地四个部分展开介绍。

核对来源：

- 课程原始要求：计算机视觉课程实践作业说明.docx，第6项。封面影像：CHASE_DB1 Image_13R 原图与真实血管标注叠加，本机合法取得（CC BY 4.0，Kingston CHASEDB1）。
- 数据主页：CHASEDB1 https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/；Duke https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm；Ultrasound https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data；OCTA-500 https://arxiv.org/abs/2012.07261。

## 第2页　微小结构分割的核心瓶颈：极低占比、弱边界与阴性误报

建议用时 40 秒，累计 0:15–0:55。

医学微小结构分割远不止“面积小”。从三个典型难例的局部放大可以看到：眼底血管呈像素级细长分支，局部漏检就会破坏连通性；OCT 视网膜积液前景占比低至 0.51%，且边界模糊、易混入背景层理；超声臂丛神经不仅散斑噪声强，测试集更有 60% 是空标注切片，多画一像素整图 Dice 就归零。因此必须通过多模态对照，同时检验召回精度与阴性抑制能力。

核对来源：

- 本地示例：CHASE_DB1 Image_12L（前景占比 7.20%）；Duke_DME Subject_02_B26（前景占比 0.51%）；Ultrasound 10_1（前景占比 3.25%，测试集空标注 488/813 = 60.0%）。原图与真实标注均来自冻结测试清单。
- 数据主页：Kingston CHASEDB1 (CC BY 4.0)；Duke Chiu DME；Kaggle Ultrasound Nerve Segmentation。

## 第3页　四项公开医学影像任务覆盖多样模态与结构形态

建议用时 40 秒，累计 0:55–1:35。

我们在课程要求的至少三项任务基础上，系统构建了眼底血管、OCT 积液、OCTA 中心凹无血管区和超声臂丛神经四项公开任务。每张卡片同时呈现原图轮廓叠加、真实标注、分辨率以及病例和图像双重划分，确保同一患者切片不跨集合泄露。需要如实说明，Duke 测试仅 2 例、超声 7 例；FAZ 使用官方 140/10/50 编号重跑，但含既往探索接触，因此不作为全新外部验证。

核对来源：

- docs/DATASET_PROTOCOL.md：CHASE 病例 8/2/4、图像 16/4/8；Duke 病例 6/2/2、图像 66/22/22；Ultrasound 病例 33/7/7、图像 3908/837/813（剔除 77 张重复/冲突后 5558 对，测试含 488 空标注）。
- docs/MEMBER_A_FAZ_OFFICIAL_REPORT.md；outputs/member_b_delivery/B-course-final/答辩提纲-模型改进.md：OCTA-500 FAZ 官方 140/10/50 划分与三投影顺序 [OPL_BM, ILM_OPL, FULL]。

## 第4页　五步冻结协议与病例等权口径，保障跨路线公平对比

建议用时 40 秒，累计 1:35–2:15。

跨方法比较的前提是统一契约。所有路线严格遵循病例划分、独立开发、验证集选参、配置冻结和原图空间测试五步流程。计分先在病例内求均值，再对有效病例等权平均，防止切片多的患者主导总分。我们同时采用 Dice、IoU、Precision、Recall 和原图像素 HD95 五项指标，严格区分 All 与 GT+ 子集，并将依赖真实标注画框的 Oracle 单独列为上限参考。

核对来源：

- docs/EVALUATION_PROTOCOL.md；shared/metrics.py；shared/aggregate.py；docs/INTERFACE_SPEC.md。双方均为空时 Dice/IoU=1，仅一方为空时 Dice/IoU=0，无定义指标保留为空并报告有效覆盖率。

## 第5页　传统方法：引入任务先验显著提效，但跨模态边界清晰

建议用时 45 秒，累计 2:15–3:00。

路线 A 传统图像算法由我负责，实现 Otsu 与自适应阈值的原版及改进版。在 OCTA-500 FAZ 上，我们明确选取 ILM_OPL 单投影层，在验证集确定平滑、CLAHE、局部阈值与中心连通域参数。同 50 例测试集上，自适应阈值 Dice 从 0.3228 提升至 0.9070，专项 V3 区域生长达 0.9214；右侧 10460 样本直观展示背景误检被大幅消除。但从下方跨模态对照可见，传统法在弱边界 OCT 与超声上明显受限，清晰界定了其适用边界。

核对来源：

- docs/MEMBER_A_FAZ_OFFICIAL_REPORT.md（A-FAZ-001~005：0.1132 / 0.3228 / 0.3875 / 0.9070 / 0.9214，同 50 例官方测试集）。
- 样本 10460 复核：adaptive 原版 Dice 0.3579（HD95 153.90 px）→ adaptive_plus 改进版 Dice 0.9429（HD95 5.02 px）；单图示例不替代测试均值。

## 第6页　专用网络：四骨干覆盖局部分割与多尺度建模，专项攻克超声误报

建议用时 45 秒，累计 3:00–3:45。

路线 B 专用网络由刘文哲负责，覆盖 U-Net、U-Net++、nnU-Net 2D 和 SegFormer-B2 四类骨干，其中 nnU-Net 2D 四任务均分达到 0.7228。针对超声测试集 488 张空标注中基线 U-Net++ 误报 475 张的痛点，团队设计了深监督、整图辅助分类、1.5 倍阴性加权、困难负样本挖掘与面积过滤的联合方案。U-Net++ 超声 Dice 从 0.2718 升至 0.4623、误报减少 166 张，同配方迁移至 SegFormer 也提升 7.85 个百分点；同时我们如实记录阳性全空从 0 增至 20 张的精度取舍。

核对来源：

- outputs/member_b_delivery/B-course-final/答辩提纲-模型改进.md；outputs/member_b_delivery/B-handoff/configs；web/backend/member_b_service.py。
- U-Net (arXiv:1505.04597)；UNet++ (arXiv:1807.10165)；nnU-Net (Nature Methods 2021)；SegFormer (NeurIPS 2021)。

## 第7页　MedSAM 适配：仅训 7.09% 参数，摆脱外部框依赖并实现跨中心迁移

建议用时 55 秒，累计 3:45–4:40。

路线 C 基础模型适配由宋亚轩负责。前期分析发现原版 MedSAM 强依赖紧致框，在细长树状血管上框内前景不足 10%，即使给 Oracle 框也停留在 0.17。为此项目冻结官方 ViT-B 主干，仅训练 7.09% 约 6.85M 参数，组合 12 层 Joint-LoRA 与 SegMoTE 的 PPT 内部提示令牌、早期高清特征融合和 MoTE 路由，实现纯图像无框分割。从下方三阶段柱图可见，CHASE 跃升至 0.7555、FAZ 达 0.9746、超声达 0.6901，且复用 CHASE 权重在外部 DRIVE 零样本达 0.7180。这里按任务分训增量权重，Duke 极小病灶全图无框 0.4700，局部裁块专项 0.6544 另列记录。

核对来源：

- models/medsam/segmote.py；results/member_c/EXP-JOINT-SEGMOTE/overall_summary.json（可训练 6,847,684 / 96,524,816 = 7.09%，Joint-LoRA 12 层 Q/V r=8 alpha=16，PPU 单图约 62 ms）。
- MedSAM (Nature Commun. 2024)；LoRA (arXiv:2106.09685)；SegMoTE (arXiv:2602.19213)；既有机制均注明出处，项目贡献在于组合适配与统一验证。

## 第8页　MedSAM 完整论文消融与多模态 MoTE 路由分析

建议用时 45 秒，累计 4:40–5:25。

为了验证各模块的真实因果贡献，我们完成了严格控制变量消融。左表在单模态 CHASE 与外部 DRIVE 上证实 12 层 LoRA 是第一驱动（+20.65 pp），早期 ViT Block-2 融合压缩边界误差 11 像素；813 帧大样本超声消融进一步证实，去掉 PPT 会暴跌 7.05 个百分点且误报激增 72%，而单模态去掉 MoTE 路由反而无损甚至超声升至 0.7256，说明单模态不依赖稀疏路由。右侧四模态异构联合消融才是 MoTE 主战场：单头共享仅 0.6240、4 头均权仅 0.6258，引入 MoTE 与 λ=0.01 负载均衡后四任务门控均分跃升至 0.6532（Duke 暴涨 +13.85 pp），消除 Expert 3 死亡坍塌并实现 4 模态无监督专精分工。

核对来源：

- results/member_c/EXP-JOINT-SEGMOTE/full_ablation_summary.json & extended_ablation_summary.json & ablation_summary.json & overall_summary.json；results/member_c/EXP-SEGMOTE-001/test_summary.json。
- 严格区分：左表与下方超声 813 帧为单任务分训 EXP-JOINT-SEGMOTE 严格控制变量消融；右表与热力图为四模态单权重联合 Pareto 消融与 λ=0.01 无监督路由矩阵，完整 6 张三线表已集成至 Web 实验分析页。

## 第9页　跨任务主结果：无单一通吃模型，三条路线呈显著任务互补

建议用时 60 秒，累计 5:25–6:25。

这张核心对比页把四项任务的量化结果放在同一标尺下。顶部卡片与左图展示三条路线各自的任务最优：nnU-Net 2D 在细血管 CHASE 和 FAZ 上分别达到 0.8124 与 0.9800；Duke 统一方案中 SegFormer-B2 领先至 0.6418，而局部裁块专项 MedSAM 达到 0.6544；噪声最强的超声任务由无框 SegMoTE 以 0.6901 胜出。右侧主表严格呈现六个代表统一部署方案的病例等权 All Dice，完整十方案矩阵可在系统实验分析页实时查看。结论清晰：没有单一方法通吃所有模态，目标形态、尺度与空标注比例共同决定了优势路线。

核对来源：

- build/benchmark_snapshot.json（web.backend.services.get_benchmarks() 汇总 58 条 PASS 记录）；build/matrix_export.json。
- 右侧主表沿用 UNIFIED_DEPLOYED_METHODS 固定映射（adaptive_v2、unet、nnunet、segformer_b2、medsam_native、medsam_segmote），不含 Oracle 与任务专项。

## 第10页　均分之外的视觉诊断：细枝断裂、边界膨胀与超声空图误报

建议用时 45 秒，累计 6:25–7:10。

为了避免被总体均值掩盖细节，我们按客观规则保留了真实失败案例，并用 3 倍局部放大剖析误差根因。上方是 nnU-Net 在 CHASE 中最低分样本 Image_14R，虽然 Dice 仍有 0.7921，但放大视图清楚暴露末端细血管断裂的橙色漏检和管壁轻度外扩的红色误检。下方超声样本 10_10 真实标注为空，但高亮筋膜纹理诱发 U-Net++ 预测出 4367 像素误检，导致整图 Dice 归零。这些诊断直接指向拓扑连通约束与更强判空门控的后续改进方向。

核对来源：

- CHASE Image_14R（nnunet/chase_db1/predictions.zip，Dice 0.7921，HD95 43.95 px，该方法测试集最低分）；Ultrasound 10_10（unetplusplus/ultrasound/predictions.zip，GT 空、预测 4367 px、Dice 0.0000，按 ID 首个阴性误报）。
- 均经 shared.metrics.evaluate 复核，误差色标严格匹配系统（TP #10B981 / FP #F43F5E / FN #F59E0B）。

## 第11页　分层解耦架构：统一适配器契约贯通十方案推理与评测

建议用时 35 秒，累计 7:10–7:45。

工程落地上，我们采用三层解耦架构：顶层是 React 打造的图像分割、模型对比和实验分析三页界面；中间由 FastAPI 负责模型预热、推理调度和结果导出；底层沉淀冻结数据清单、统一的 load_model 与 Prompt 适配器契约以及公共评价模块。三位成员在统一契约下并行交付传统算法、专用网络与基础模型集成，全部 53 项 Python 测试和 25 项前端测试均已通过，确保界面交互绝不改变评价口径。

核对来源：

- docs/INTERFACE_SPEC.md；shared/adapters.py；shared/contracts.py；web/backend/main.py、services.py；web/frontend/src/App.tsx、stores/useStudio.ts。
- docs/WEB_VISUAL_STYLE.md：25 项前端回归测试与 53 项 Python 单元测试通过，演示推理与正式台账隔离。

## 第12页　MicroSeg Studio：同一张影像 70 秒贯通「分割—对比—分析」

建议用时 75 秒，累计 7:45–9:00。

接下来用同一张影像演示 MicroSeg Studio 完整闭环。前 35 秒在图像分割页载入核验样本并确认 GT 状态，执行预热模型推理，切换彩色叠加与 TP/FP/FN 误差图，查看单图指标并展示 PNG/CSV/JSON 一键导出；随后 20 秒切入模型对比页，直观呈现原版与改进版的同图差异；最后 15 秒进入实验分析页，对照全测试集基准、论文消融三线表并区分单图结果与全测试集均分。三页往返会完整保留当前选择与阅读位置。

演示动作：

- 0–10 秒：选择已核验示例，指出数据来源、GT 状态与原图尺寸。
- 10–35 秒：运行预热模型，切换叠加与误差图，展示单图 Dice/HD95 与导出入口。
- 35–55 秒：切换模型对比页，呈现预先真实运行的同图原版与改进版对照。
- 55–70 秒：切换实验分析页，对照全测试集均分与论文消融三线表；若现场环境异常则以本页真实截图说明流程。

核对来源：

- 真实系统截图：assets/ui_studio_hero_v2.png（裁剪自 assets/ui_analysis.png）；交互验收见 docs/WEB_VISUAL_STYLE.md。
- 本机演示地址 http://127.0.0.1:8000/ 仅在启动本地服务后有效。

## 第13页　完成多模态基准对照与可运行原型，明确当前研究边界

建议用时 25 秒，累计 9:00–9:25。

总结而言，我们完成了四项医学影像任务、三条技术路线共十个线上部署方案的统一对照与完整消融分析，并交付了通过 78 项自动化测试的 MicroSeg Studio 可运行原型。同时我们清醒认识到当前部分任务测试病例规模有限、深度模型为单次冻结训练，后续将重点推进多随机种子统计检验、外部多中心评测以及局部高分辨裁块与 SegMoTE 的融合。页面底部汇总了本项目全部参考骨干与适配机制的原始文献出处，汇报完毕，请各位老师指正。

核对来源：

- 项目汇总：4 模态、10 线上方案、58 条 PASS 核验记录、53 项 Python 测试 + 25 项前端测试通过。
- 核心文献：U-Net (MICCAI 2015)；UNet++ (TMI 2018)；nnU-Net (Nat. Methods 2021)；SegFormer (NeurIPS 2021)；MedSAM (Nat. Commun. 2024)；LoRA (ICLR 2022)；SegMoTE (CVPR 2026 Oral)。

## 演示前准备

- 提前启动本机系统并预热拟展示的模型。
- 检查投影字体、原图和 GT 是否载入，以及分割/对比结果是否准备好。
- 不在现场临时训练、下载权重或改测试参数。
- PPT 含本地医学图像，仅用于已授权课程环境；公开发布前另行核查许可。
