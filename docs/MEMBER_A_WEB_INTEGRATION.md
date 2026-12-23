# 成员 A 传统算法 Web 接入

日期：2026-12-23。授权范围：用户要求将 A 的交付接入现有 Web；在当前工作分支局部集成，不覆盖其他成员算法及既有修改，不发布远端。

后续更新：用户已授权按官方划分复跑 FAZ，五种方法现已完成 140/10/50 选参和测试并接入 Web。新增结果为 A-FAZ-001～005，见 [FAZ 复跑报告](MEMBER_A_FAZ_OFFICIAL_REPORT.md)。以下“三任务接入”内容记录首次接入范围。

## 来源与范围

来源为本机 `Member_A_Final_V3.zip`，SHA256：
`4216010cb538aecca77c3cfa493b60e075ab9da2f43ab6c37998ff11dcf2c53e`。

导入算法、12 个基础/V2 配置、运行工具以及 `results/member_a/` 下的摘要、配置和运行元数据。另从交付的 V3 输出提取三个任务及超声门控配置，配置内容不变。未引入原图、标注、权重、预测图或他人的环境。

| Web 模型 ID | 方法 | 支持任务 |
|---|---|---|
| `otsu` | Otsu 基础版 | CHASE_DB1 / Duke DME / Ultrasound |
| `adaptive_threshold` | 自适应阈值基础版 | 三个任务 |
| `otsu_v2` | Otsu V2 增强版 | 三个任务 |
| `adaptive_threshold_v2` | 自适应阈值 V2 增强版 | 三个任务 |
| `member_a_v3` | A 的任务专用传统分割 V3 | 三个任务 |
| `member_a_v3_gate` | V3 置信度门控 | 仅 Ultrasound |

新增版本仅在 Web 服务层注册，公共五模型/三任务实验契约保持不变。传统方法全部使用 CPU；即使服务器以 `--device cuda:0` 启动，返回的传统算法推理元数据仍为 `device=cpu`。

A 的旧 FAZ 交付使用本地 40 张测试集，缺少病例映射；当前 Web 的 OCTA-500 使用 50 张测试集及明确三通道定义。首次接入未混用旧 FAZ 指标；后续单独冻结 ILM_OPL 输入并复跑官方划分，以新实验编号纳入。V3 的三任务历史汇总也未冒充基础 Otsu/自适应阈值实验。

## 接入修正

- 两个基础适配器检查请求任务与配置是否一致，并拒绝不支持的设备，防止静默加载错误配置。
- Web 对传统模型明确选择 CPU，避免在 CUDA 服务中调用不必要的 GPU 同步。
- V3 超声仍按原配方的 580×420 画布计算；对不同尺寸上传图像，用最近邻恢复原图空间。在冻结数据的原尺寸上不增加缩放。
- V3 眼底的视野掩膜为空时返回空特征，避免全黑图或极小图触发空数组百分位异常。
- V3 增加任务、模型、版本、CPU、无权重及 UTF-8 配置检查。
- 单图与对比接口共同支持增强版，输出二值掩膜、可选 GT 指标、配置 SHA256 和实际设备；下载流程复用已有实现。
- 实验页给 A 的摘要标明来源；固定顶部对照为原版 MedSAM，避免新增 Otsu 行后因行顺序变更而改变对照含义。

这些是接口/边界修正，没有重新调参。交付中的 `run_meta.json` 保留原内容，里面的源码摘要对应交付时源码；当前适配器/V3 文件经过上述修正，不应拿历史源码 SHA 当作当前文件 SHA。

## 实验记录

合入 A-EXP-001 至 A-EXP-012，保留其他成员全部记录，以 `scripts/summarize_results.py` 重新生成总表。逐项检查交付时的 runner/adapter 源码 SHA、配置 SHA、冻结划分及测试范围通过。历史 `PASS` 为 A 的交付声明，不等于本机全量复算通过；Web 已明确标注。V3 目前接入在线推理，不新增伪造的全量验收结果。

## 环境与运行

在项目虚拟环境安装 `requirements/traditional.txt`。基础/V2 使用现有 NumPy/SciPy/Pillow，V3 增加 `opencv-python-headless==5.1.0.95`。选择 headless 版避免引入桌面 GUI 依赖。A 原 V3 元数据为 OpenCV 5.0.0，本机为 5.1.0；已做接口及真实样本验证，未据此宣称全量分数逐位一致。

```powershell
.venv_c/Scripts/python.exe -m pip install -r requirements/traditional.txt
npm --prefix web/frontend run build
.venv_c/Scripts/python.exe -m web.backend.main --host 127.0.0.1 --port 8000 --device cuda:0 --no-mock
```

访问 `http://127.0.0.1:8000/`，选择眼底、OCT 积液或超声任务，载入样例后选择传统算法。支持单图推理、模型对比、叠加、掩膜及指标/JSON 导出。

## 验证记录

- `python -m unittest discover -s tests -v`：39 项通过，含新增 5 项测试；Web 测试覆盖 16 个模型/任务组合、比较接口、导出、错误配置、无效设备、不同尺寸和空视野。
- `npm --prefix web/frontend run build`：TypeScript 与生产构建通过。
- `node --test web/frontend/tests/*.test.mjs`：5 项通过。
- `scripts/summarize_results.py --check` 和 `scripts/verify_all.py --manifest-only`：通过。
- 真实图像验证：CHASE 1 张阳性，Duke 和 Ultrasound 各 1 张阳性及 1 张阴性，共 27 次非 Mock 推理，通过尺寸、二值、CPU 路由及指标检查。详细记录在本机 `outputs/member_a_web_integration/smoke_results.json`。这不是全测试集评估。
- 浏览器：眼底 V3 与超声门控版完成真实推理，显示原图、叠加、五项指标；眼底 V3 的结果 JSON 下载成功。单图分数与完整测试集分数分开显示。

未执行训练、参数搜索或完整测试集复算；未将受限图像及模型上传；未提交或推送 Git。
