# 公共模型推理接口

接口契约 `1.3` 在 `shared/contracts.py` 定义，团队协作版本为 `1.4`。每个算法提供 `models/<model_id>/adapter.py`。

```python
def load_model(*, task_id, device, checkpoint_path=None, config_path=None): ...

mask = model.predict(image, prompt=None)
```

`image` 是原图尺寸的 RGB `np.ndarray`，形状 `H×W×3`，`uint8` 取值 0～255。输出 `mask` 形状 `H×W`、`uint8`，像素只能为 0 或 1，尺寸等于输入。模型自行处理归一化、裁块、缩放和原图空间恢复，输入数组应保持可复用。`device` 支持 `cpu` 与 `cuda[:编号]`，请求无法满足时报告错误。

固定任务 ID 为 `chase_db1`、`duke_dme`、`ultrasound`。固定模型 ID 为 `otsu`、`adaptive_threshold`、`unet`、`swin_unet`、`medsam`。任务配置采用 `configs/<model_id>_<task_id>.json`，含 `model_id`、`task_id`、`spec_version`、`checkpoint_path` 和 `checkpoint_sha256`。无权重模型可将后两者置空。权重获取后先校验 SHA256。使用 `MEDSEG_CHECKPOINT_ROOT` 可重定向 `checkpoints/` 路径。

只有 MedSAM 使用 `shared.contracts.Prompt`。原图坐标的 `xyxy` 框采用右/下边界排除，整数且在原图范围内。`source` 为 `manual`、`auto` 或 `oracle`。自动模式可提供空框集合，输出原尺寸空掩膜。`manual` 和 `oracle` 至少提供一个框。其他四种基础模型接受 `prompt=None`。单次加载的适配器不得隐式下载或训练。
