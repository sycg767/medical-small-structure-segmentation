# SAM-OCTA 疆算 PPU 服务器环境与工程资格说明

> 操作前须先阅读全局服务器规范 `~/.codex/docs/JSRY_PPU服务器通用说明.md` 以及本项目 `AGENTS.md`、`docs/PROJECT_SPEC.md`、`docs/TEAM_TASKS.md`。  
> 实际 SSH IP、端口、用户名与私钥唯一由本机 `~/.ssh/config` 解析，受信任主机指纹唯一由 `~/.ssh/known_hosts` 解析；本文不硬编码任何服务器 IP 或凭证。

---

## 1. 项目服务器契约（冻结路径与状态）

```text
PROJECT_ROOT=/workspace/research/cv-work-sam-octa
SCRATCH_ROOT=/root/cv-work-sam-octa
LOCAL_FAILOVER_ROOT=/root/cv-work-sam-octa/failover
SSH_PRIMARY=jsry-general-raw
ENV_WRAPPER=/root/cv-work-sam-octa/code/run_ppu.sh
DATASET_ROOT=/root/cv-work-sam-octa/datasets/OCTA-500
WEIGHTS_PATH=/root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth
CODE_ROOT=/root/cv-work-sam-octa/code/SAM-OCTA-extend
OUTPUT_ROOT=/root/cv-work-sam-octa/failover
EXECUTION_MODE=single-PPU (PPU-ZW810E, torch.cuda compat, FP32/BF16 verified)
DEPENDENCY_LOCK=requirements/sam_octa_ppu_lock.txt
DATA_VERSION=OCTA-500_3M_FAZ_v1 (200 cases, 800 canonical 304x304 BMPs, SHA256SUMS_sha256=1c3c265af820c021b7e7885cfd27adf55fb67d1d2dda4dd459456bbfae73702d)
QUALIFICATION_STATUS=ENGINEERING QUALIFICATION PASS (9/9 tests on 2026-12-17)
MAX_SINGLE_ARTIFACT_BYTES=2564550879 (SAM ViT-H full checkpoint; LoRA+AdamW smoke ckpt=8008639 bytes)
OSS_FAILOVER_STATUS=LOCAL_COMPLETE_OSS_MIRROR_PENDING
```

> **重要状态边界**：当前阶段仅完成数据、权重、环境适配与 9 项工程资格验证（`ENGINEERING QUALIFICATION`），**尚未进行正式训练**，不可将本报告或论文 Table 7 参考成绩（Dice `0.9545`、IoU `0.9345`）标记为我们的实验结果。

---

## 2. 现场硬件与系统实测快照（2026-12-17）

通过严格主机指纹校验连接 `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes jsry-general-raw` 现场实测：

| 项目 | 实测值 |
|---|---|
| 主机名 (`hostname`) | `nb-11aaf4060110304f58-64df5bf48f-xqrk8` |
| 加速器 (`ppu-smi`) | `1 × PPU-ZW810E` (`Bus-Id: 00000000:63:00.0`, 98304 MiB / 96 GiB, compute capability `8.0`, 64 SMs) |
| PPU-SMI / Driver | `PPU-SMI 1.28`, Driver `1.5.1-1d747a`, HGGC `13.0` |
| CPU 配额 (cgroup v1) | `cpu.cfs_quota_us=1200000` / `cpu.cfs_period_us=100000` -> **12 核** |
| 内存配额 (cgroup v1) | `memory.limit_in_bytes=90194313216` -> **84 GiB** |
| `/dev/shm` | `32 GiB` (`tmpfs`) |
| 本地根盘 `/` & `/root` | `3.4 TiB` 总量，`1.5 TiB` 可用（实例临时盘，重启/释放清空） |
| 持久化挂载 `/workspace` | `fuse.ossfs` 已挂载可读（可见 `kaggle/`、`research/`、`shared/`），但写入创建 `/workspace/research/cv-work-sam-octa` 实测返回 **`[Errno 5] Input/output error` (`EIO`)** |
| 厂商 Python / PyTorch | `/usr/local/bin/python` (`Python 3.12.3`), `torch 2.10.0`, `torchvision 0.25.0`, `torch.cuda.is_available() == True` |

---

## 3. 隔离环境架构与依赖锁

### 3.1 禁止覆盖厂商栈
镜像内置的 PPU 适配版 `torch==2.10.0`、`torchvision==0.25.0` 及基础科学计算库位于 `/usr/local/lib/python3.12/site-packages`。所有项目额外依赖均安装在独立目录，**严禁**覆盖或遮蔽 `/usr/local/` 下的厂商包：

- 厂商基础栈（只读复用）：`torch==2.10.0`, `torchvision==0.25.0`, `numpy==1.26.4`, `scipy==1.17.1`, `opencv-python-headless==4.10.0.84`, `safetensors==0.7.0`, `einops==0.8.1`, `pillow==10.4.0`, `pyarrow==20.0.0`, `pandas==2.2.3`, `scikit-image==0.25.2`, `tqdm==4.67.3`, `tensorboard==2.12.3`, `pyyaml==6.0.3`, `pydantic==2.12.0`, `peft==0.18.0`。
- 项目本地包（`/root/cv-work-sam-octa/env`）：
  - `segment_anything==1.0`（独立目录部署）
  - `GPUtil.py`（PPU 兼容垫片，基于 `torch.cuda` 实现 `getGPUs()`，消除对 NVML/NVIDIA 驱动的硬依赖）
- 隔离 PyPI Overlay（`/root/cv-work-sam-octa/env/site-packages`，使用 `--no-deps --target` 安装）：
  - `albumentations==1.4.24`（及 `albucore==0.0.23`, `simsimd==6.2.1`, `stringzilla==3.11.3`）
  - `matplotlib==3.9.4`（及 `contourpy==1.3.1`, `cycler==0.12.1`, `fonttools==4.55.3`, `kiwisolver==1.4.8`）
  - `openpyxl==3.1.5`（及 `et-xmlfile==2.0.0`）
  - `icecream==2.1.4`（及 `colorama==0.4.6`, `executing==2.1.0`, `asttokens==3.0.0`）

完整锁定清单见仓库文件 `requirements/sam_octa_ppu_lock.txt` 与服务器 `/root/cv-work-sam-octa/env/requirements_sam_octa_ppu_lock.txt`。

### 3.2 独立启动 Wrapper
- 本地脚本：`server_tools/octa/run_ppu.sh`
- 服务器路径：`/root/cv-work-sam-octa/code/run_ppu.sh`

Wrapper 负责安全加载 `/usr/local/PPU_SDK/envsetup.sh`（在 `set -u` 前加载避免未绑定变量退出）、强制使用 `/usr/local/bin/python`、注入 `PYTHONPATH`、设置 `MPLBACKEND=Agg` 与 `NO_ALBUMENTATIONS_UPDATE=1`，并导出项目路径环境变量。自检命令：

```bash
/root/cv-work-sam-octa/code/run_ppu.sh --check
```

---

## 4. SAM ViT-H 权重校验

| 字段 | 值 |
|---|---|
| 官方来源 | `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth` |
| 实际加速下载镜像 | ModelScope `libfishopen/segment_anything`（8 并发 8 MiB 分片断点续传，复用既有 640 MiB 已校验前缀，平均 5.70 MiB/s） |
| 服务器路径 | `/root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth` |
| 符号链接 | `/root/cv-work-sam-octa/code/SAM-OCTA-extend/sam_weights/sam_vit_h_4b8939.pth` |
| 文件大小 | `2564550879` 字节（完全匹配） |
| SHA256 | `a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e`（完全匹配） |
| `strict=True` 加载结果 | `PASS`（`641,090,608` 参数，0 missing keys，0 unexpected keys，耗时 14.47s） |

---

## 5. 官方代码 PPU 适配清单

基于官方仓库 `https://github.com/ShellRedia/SAM-OCTA-extend` 整理出干净的 PPU 适配版本，部署在 `/root/cv-work-sam-octa/code/SAM-OCTA-extend`：

1. **移除 NVIDIA 专属依赖 `GPUtil`**：
   - 新增 `/root/cv-work-sam-octa/code/device_utils.py`（基于 `torch.cuda.get_device_properties` 与 `torch.cuda.mem_get_info`，附可选 `ppu-smi` 查询）。
   - 将 `train_random_selection.py`、`train_special_points.py`、`train_cross.py` 中的 `GPUtil.getGPUs()` 替换为 `print_accelerator_summary(device)`。
   - 同时在 `/root/cv-work-sam-octa/env/GPUtil.py` 提供轻量兼容垫片，防止外部训练脚本直接 `import GPUtil` 时报错。
2. **可选依赖防护**：`sam_lora_image_encoder.py` 中对 `from icecream import ic` 增加 `try/except ImportError` 兜底。
3. **CLI 布尔参数修复**：`options.py` 中 `-is_local` 由 `type=bool`（在 argparse 中 `bool("False") == True` 的已知缺陷）修正为显式字符串布尔解析 `lambda x: str(x).lower() in ("1", "true", "yes")`，以便正式训练精确控制全局/零提示模式（`-is_local False`）。
4. **目录链接就位**：
   - `datasets/OCTA-500 -> /root/cv-work-sam-octa/datasets/OCTA-500`
   - `sam_weights/sam_vit_h_4b8939.pth -> /root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth`

> **给后续训练工程师的架构提示**：
> - `SAM-OCTA-extend/sam_lora_image_encoder.py` 默认仅解冻 `image_encoder` 32 个 block 中 `q/v` 的 LoRA 参数（`r=4` 共 `655,360` 参数，占 `0.1021%`），冻结 `prompt_encoder` 与 `mask_decoder`。
> - 原版 `train_random_selection.py` 使用 `torch.save(self.model.state_dict(), ...)` 保存完整权重（约 `2.57 GB`/checkpoint）；若改为仅保存 LoRA + 优化器状态（类似 `save_lora_parameters`），单次 checkpoint 仅约 `8 MiB`，显著降低 I/O 与回传风险。
> - 实测 `PPU-ZW810E` 支持 `torch.bfloat16` 与 `FP32`（`sm8.0`），单图 `1024×1024` FP32 前向+反向峰值显存仅 `18.74 GiB / 96 GiB`。

---

## 6. 9 项 PPU 工程资格 Smoke Test 报告

执行脚本：`/root/cv-work-sam-octa/code/smoke_test_ppu.py`（本地副本 `server_tools/octa/smoke_test_ppu.py`）  
完整 JSON 报告：服务器 `/root/cv-work-sam-octa/failover/ppu_qualification_report.json`（轻量副本 `server_tools/octa/ppu_qualification_report.json`）  
运行耗时：`37.4s`，总体状态：**`PASS (9/9)`**。

| 序号 | 测试项 | 结果 | 关键实测证据 |
|---|---|---|---|
| 1 | PPU 设备识别与厂商栈保护 | **PASS** | `PPU-ZW810E` (`sm8.0`, 96 GiB), `torch 2.10.0` (`/usr/local/...`), `FP32` 反向 & `BF16` 矩阵乘均通过 |
| 2 | SAM ViT-H 权重严格加载 | **PASS** | `2564550879 B`, SHA256 精确匹配，`strict=True` 加载 `641,090,608` 参数，0 缺失/冗余键 |
| 3 | LoRA 注入测试 (`r=4`) | **PASS** | 64 组 `(w_A, w_B)`，128 个可训练张量（`655,360` 参数），`641,090,608` 原始参数严格冻结 |
| 4 | 单张真实训练图像前向传播 | **PASS** | 真实病例 `10301` `(1,3,304,304)` -> `1024×1024` -> 输出 `(1,1,304,304)`，零提示与点提示输出均有限且位于 `[0, 1]` |
| 5 | Dice Loss 与反向传播 | **PASS** | Step 0 `DiceLoss=0.930159`, `grad_norm=0.009436`, 64/128 非零梯度（`w_B` 零初始化的预期行为），冻结参数梯度全为 `None`，峰值显存 `18.74 GiB` |
| 6 | AdamW 优化器更新与梯度检查 | **PASS** | 128 个可训练张量更新（`delta_l2=0.560944`），冻结权重变化 `0.0`，单步后 loss 下降至 `0.927365` |
| 7 | Checkpoint 原子保存、SHA 与恢复 | **PASS** | `.partial` + `fsync` + `os.replace` 写入 `8,008,639 B`，SHA256 `60045f44...`，清零扰动后重载前向最大误差 **`0.0` (`0.00e+00`)** |
| 8 | 完整数据集与增强流水线验收 | **PASS** | 200 例（140/10/50），800/800 BMP SHA256 全部通过，`304×304` uint8，`GT_FAZ` 严格 `{0, 255}`，零跨划分重复，`albumentations` 与官方 `Octa500_Dataset` 加载器均通过 |
| 9 | OSS 写失败 Fallback 与恢复回放 | **PASS** | 实测 `/workspace/research/cv-work-sam-octa` 触发真实 `errno=5 (EIO)` -> 自动本地原子闭合至 `LOCAL_COMPLETE_OSS_MIRROR_PENDING`；临时模拟恢复目录 replay sync `3/3` 文件写后重读 SHA 全部通过 -> `OSS_MIRRORED_COMPLETE`（随后诚实保留真实状态为 `LOCAL_COMPLETE_OSS_MIRROR_PENDING`） |

---

## 7. OSS Failover 现状与恢复步骤

1. **当前风险与保护纪律**：
   - `/workspace/research/cv-work-sam-octa` 当前因平台 OSSFS 写入返回 `errno 5 (Input/output error)` 不可写；全部数据（`octa.parquet` 与 800 个提取 BMP）、权重（`sam_vit_h_4b8939.pth`）、环境 overlay 与校验产物均位于实例本地盘 `/root/cv-work-sam-octa/`。
   - **在 OSS 恢复可写并完成 `replay_sync_to_mirror` 逐文件 SHA 核验形成实例外持久副本之前，严禁删除 `/root/cv-work-sam-octa` 下的唯一副本或释放/重建当前实例！**
2. **OSS 恢复后的同步命令**（待平台修复 `/workspace` 写权限后执行）：
   ```bash
   /root/cv-work-sam-octa/code/run_ppu.sh python -c '
   from pathlib import Path
   from failover_io import probe_oss_writable, replay_sync_to_mirror
   p = probe_oss_writable(Path("/workspace/research/cv-work-sam-octa"))
   print("OSS probe:", p)
   assert p["writable"], "OSS still unwritable"
   '
   ```
   确认 `writable: True` 后，对各 run 的 `failover_manifest.json` 调用 `replay_sync_to_mirror(Path(...))` 原子镜像至 `/workspace/research/cv-work-sam-octa`，并核对回执 `oss_sync_receipt.json`。

---

## 8. 后续正式训练可直接使用的命令

每次连入后先做主机、PPU 占用与环境自检：

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes jsry-general-raw \
  "/root/cv-work-sam-octa/code/run_ppu.sh --check && source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 && ppu-smi"
```

重新运行完整 9 项工程资格自检：

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes jsry-general-raw \
  "/root/cv-work-sam-octa/code/run_ppu.sh python -u /root/cv-work-sam-octa/code/smoke_test_ppu.py"
```

在适配好的 `SAM-OCTA-extend` 目录下启动训练（示例：3M FAZ 零提示基准；请由正式训练工程师按实验计划设定 epochs、lr、seed、checkpoint 保存与 `failover_io` 落盘路径）：

```bash
cd /root/cv-work-sam-octa/code/SAM-OCTA-extend
/root/cv-work-sam-octa/code/run_ppu.sh python -u train_random_selection.py \
  -device 0 \
  -fov 3M \
  -label_type FAZ \
  -model_type vit_h \
  -is_local False \
  -prompt_positive_num 0 \
  -prompt_negative_num 0 \
  -epochs 50 \
  -lr 1e-4 \
  -remark FAZ_3M_zero_prompt
```
