# 自适应阈值

由成员 A 的 `Member_A_Final_V3.zip` 交付。`adapter.py` 加载 `configs/adaptive_threshold_<task_id>.json` 或对应 `_enhanced_v1.json`，通过 `models/traditional.py` 推理，无需权重，设备为 CPU。Web 自动选择 CPU；直接调用时请指定 `device="cpu"`。接入修正及验证见 [接入记录](../../docs/MEMBER_A_WEB_INTEGRATION.md)。
