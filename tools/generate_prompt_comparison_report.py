"""Generate unified Tables 1-6, 6 defense-grade 16:9 PNG+SVG charts, and
docs/MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md from verified experiment JSONs.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PC_DIR = ROOT / "outputs" / "ppusam" / "prompt_comparison"
FIG_DIR = PC_DIR / "figures"
EXP_REPORTS = ROOT / "outputs" / "ppusam" / "exp_reports"
DOC_OUT = ROOT / "docs" / "MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "init": "#94a3b8",      # slate gray
    "auto": "#3b82f6",      # blue
    "oracle": "#10b981",    # emerald
    "improved": "#f59e0b",  # amber
    "accent": "#ef4444",    # red
}


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(val, digits=4, suffix=""):
    if val is None:
        return "null"
    return f"{val:.{digits}f}{suffix}"


def _fmt_pm(mean_v, std_v, digits=4):
    if mean_v is None:
        return "null"
    if std_v is None:
        return f"{mean_v:.{digits}f}"
    return f"{mean_v:.{digits}f} ± {std_v:.{digits}f}"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cons_local = _load(PC_DIR / "official_consistency_local.json")
    chase = _load(PC_DIR / "chase_db1_prompt_results.json")
    us = _load(PC_DIR / "ultrasound_prompt_results.json")
    octa = _load(PC_DIR / "octa500_prompt_results.json")

    # Archived historical summaries (read-only verification)
    c001 = _load(ROOT / "results/member_c/C-EXP-001/summary.json")
    c003 = _load(ROOT / "results/member_c/C-EXP-003/summary.json")
    c004 = _load(ROOT / "results/member_c/C-EXP-004/summary.json")
    c006 = _load(ROOT / "results/member_c/C-EXP-006/summary.json")
    c007 = _load(ROOT / "results/member_c/C-EXP-007/summary.json")
    c011 = _load(ROOT / "results/member_c/C-EXP-011/summary.json")
    c012 = _load(ROOT / "results/member_c/C-EXP-012/summary.json")
    c014 = _load(ROOT / "results/member_c/C-EXP-014/summary.json")
    c015 = _load(ROOT / "results/member_c/C-EXP-015/summary.json")
    c017 = _load(ROOT / "results/member_c/C-EXP-017/summary.json")

    f002 = _load(EXP_REPORTS / "EXP-FAZ-002-MEDSAM/summary.json")
    f003 = _load(EXP_REPORTS / "EXP-FAZ-003-MEDSAM-JOINT/summary.json")
    f004 = _load(EXP_REPORTS / "EXP-FAZ-004-MEDSAM-BASELINE/summary.json")
    f005 = _load(EXP_REPORTS / "EXP-FAZ-005-MEDSAM-AUTOBOX/summary.json")
    f006 = _load(EXP_REPORTS / "EXP-FAZ-006-MEDSAM-ORACLE/summary.json")

    # Helper extractors
    def ch_m(key, metric="dice"):
        return chase["test"][key]["gt_positive"]["metrics"][metric]["patient_macro"]

    def ch_bs(key, metric="dice"):
        return chase["test"][key]["bootstrap_gt_positive"][metric]

    def us_m(key, group="all", metric="dice"):
        return us["test"][key][group]["metrics"][metric]["patient_macro"]

    def us_bs(key, group="gt_positive", metric="dice"):
        return us["test"][key][f"bootstrap_{group}"][metric]

    def f4_block(sub_key, thr="thr_080"):
        prefix = "thr_0.80" if thr == "thr_080" else "thr_0.50"
        d = f004[sub_key]
        for k, v in d.items():
            if k.startswith(prefix):
                return v
        raise KeyError(f"No {prefix} key in {sub_key}: {list(d.keys())}")

    def f5_block(thr="thr_080"):
        return f005["metrics_case_level"] if thr == "thr_080" else f005["metrics_thr_0.50_aux"]

    def f6_block(sub_key="tight_0pct", thr="thr_080"):
        m_map = {"tight_0pct": "margin_00pct", "margin_5pct": "margin_05pct", "margin_10pct": "margin_10pct"}
        k = "thr_0.80" if thr == "thr_080" else "thr_0.50"
        return f006["margins"][m_map[sub_key]][k]

    # Key extracted metrics
    # CHASE_DB1 (all 8 test images are GT-positive)
    ch_init_d, ch_init_i = c001["all"]["metrics"]["dice"]["patient_macro"], c001["all"]["metrics"]["iou"]["patient_macro"]
    ch_lp_key = f"auto_selected_{chase['selected_local_patch']}"
    ch_opt_d, ch_opt_i = ch_m(ch_lp_key, "dice"), ch_m(ch_lp_key, "iou")
    ch_ora1_d, ch_ora1_i = ch_m("oracle_1x1_single", "dice"), ch_m("oracle_1x1_single", "iou")
    ch_ora3_d, ch_ora3_i = ch_m("oracle_3x3_grid", "dice"), ch_m("oracle_3x3_grid", "iou")
    ch_imp_d, ch_imp_i = c015["all"]["metrics"]["dice"]["patient_macro"], c015["all"]["metrics"]["iou"]["patient_macro"]

    # OCTA-500 FAZ (all 50 test images are GT-positive; thr=0.80 primary)
    oc_zero_d, oc_zero_i = f4_block("EXP-FAZ-004A_zero_prompt")["dice"]["mean"], f4_block("EXP-FAZ-004A_zero_prompt")["iou"]["mean"]
    oc_full_d, oc_full_i = f4_block("EXP-FAZ-004B_full_box")["dice"]["mean"], f4_block("EXP-FAZ-004B_full_box")["iou"]["mean"]
    oc_auto_d, oc_auto_i = f5_block()["dice"]["mean"], f5_block()["iou"]["mean"]
    oc_ora0_d, oc_ora0_i = f6_block("tight_0pct")["dice"]["mean"], f6_block("tight_0pct")["iou"]["mean"]
    oc_ora5_d, oc_ora5_i = f6_block("margin_5pct")["dice"]["mean"], f6_block("margin_5pct")["iou"]["mean"]
    oc_ora10_d, oc_ora10_i = f6_block("margin_10pct")["dice"]["mean"], f6_block("margin_10pct")["iou"]["mean"]
    oc_ora20_d, oc_ora20_i = octa["oracle_20pct"]["thr080"]["dice"]["mean"], octa["oracle_20pct"]["thr080"]["iou"]["mean"]
    oc_imp_d, oc_imp_i = f003["metrics_case_level"]["dice"]["mean"], f003["metrics_case_level"]["iou"]["mean"]

    # Ultrasound (813 all / 325 GT-positive)
    us_init_pos_d, us_init_pos_i = us_m("C-EXP-003_heuristic_box", "gt_positive", "dice"), us_m("C-EXP-003_heuristic_box", "gt_positive", "iou")
    us_init_all_d, us_init_all_i = us_m("C-EXP-003_heuristic_box", "all", "dice"), us_m("C-EXP-003_heuristic_box", "all", "iou")
    us_opt_pos_d, us_opt_pos_i = us_m("C-EXP-011_learned_auto_box", "gt_positive", "dice"), us_m("C-EXP-011_learned_auto_box", "gt_positive", "iou")
    us_opt_all_d, us_opt_all_i = us_m("C-EXP-011_learned_auto_box", "all", "dice"), us_m("C-EXP-011_learned_auto_box", "all", "iou")
    us_ora_pos_d, us_ora_pos_i = us_m("C-EXP-006_oracle_tight_box", "gt_positive", "dice"), us_m("C-EXP-006_oracle_tight_box", "gt_positive", "iou")
    us_imp_all_d, us_imp_all_i = c017["all"]["metrics"]["dice"]["patient_macro"], c017["all"]["metrics"]["iou"]["patient_macro"]
    us_imp_pos_d, us_imp_pos_i = c017["gt_positive"]["metrics"]["dice"]["patient_macro"], c017["gt_positive"]["metrics"]["iou"]["patient_macro"]

    # ---- TABLES 1-6 ----
    table1 = [
        {"数据集": "CHASE_DB1 (n=8 阳性)", "初始提示 Dice": f"{ch_init_d:.4f} (2x2象限 C-EXP-001)", "优化自动框 Dice": f"{ch_opt_d:.4f} (局部裁块 2x2)", "Oracle Dice": f"{ch_ora1_d:.4f} (1x1单框) / {ch_ora3_d:.4f} (3x3网格)"},
        {"数据集": "OCTA-500 FAZ (n=50 阳性, thr=0.80)", "初始提示 Dice": f"{oc_zero_d:.4f} (零提示) / {oc_full_d:.4f} (全图框)", "优化自动框 Dice": f"{oc_auto_d:.4f} (自适应框 005)", "Oracle Dice": f"{oc_ora0_d:.4f} (0%紧致框 006)"},
        {"数据集": "Ultrasound (n=325 阳性)", "初始提示 Dice": f"{us_init_pos_d:.4f} (启发式粗框 C-EXP-003)", "优化自动框 Dice": f"{us_opt_pos_d:.4f} (学习定位框 C-EXP-011*)", "Oracle Dice": f"{us_ora_pos_d:.4f} (紧致框 C-EXP-006)"},
    ]
    table2 = [
        {"数据集": "CHASE_DB1 (n=8 阳性)", "初始提示 IoU": f"{ch_init_i:.4f}", "优化自动框 IoU": f"{ch_opt_i:.4f}", "Oracle IoU": f"{ch_ora1_i:.4f} (1x1) / {ch_ora3_i:.4f} (3x3)"},
        {"数据集": "OCTA-500 FAZ (n=50 阳性, thr=0.80)", "初始提示 IoU": f"{oc_zero_i:.4f} (零提示) / {oc_full_i:.4f} (全图框)", "优化自动框 IoU": f"{oc_auto_i:.4f}", "Oracle IoU": f"{oc_ora0_i:.4f}"},
        {"数据集": "Ultrasound (n=325 阳性)", "初始提示 IoU": f"{us_init_pos_i:.4f}", "优化自动框 IoU": f"{us_opt_pos_i:.4f}", "Oracle IoU": f"{us_ora_pos_i:.4f}"},
    ]
    table3 = [
        {"数据集": "CHASE_DB1 (全部 8 例)", "原版 MedSAM+初始提示": f"{ch_init_d:.4f} (C-EXP-001)", "原版 MedSAM+优化自动框": f"{ch_opt_d:.4f} (局部裁块 2x2)", "改进 MedSAM": f"{ch_imp_d:.4f} (C-EXP-015 多尺度联合微调)"},
        {"数据集": "OCTA-500 FAZ (全部 50 例, thr=0.80)", "原版 MedSAM+初始提示": f"{oc_zero_d:.4f} (零提示) / {oc_full_d:.4f} (全图框)", "原版 MedSAM+优化自动框": f"{oc_auto_d:.4f} (EXP-FAZ-005)", "改进 MedSAM": f"{oc_imp_d:.4f} (EXP-FAZ-003 Joint-LoRA)"},
        {"数据集": "Ultrasound (全部 813 例)", "原版 MedSAM+初始提示": f"{us_init_all_d:.4f} (C-EXP-003)", "原版 MedSAM+优化自动框": f"{us_opt_all_d:.4f} (C-EXP-011*)", "改进 MedSAM": f"{us_imp_all_d:.4f} (C-EXP-017 联合微调)"},
    ]

    # Table 4: full metrics
    def _t4_row(ds, method, d, i, p, r, h, timing="-"):
        return {"数据集": ds, "方法": method, "Dice": _fmt(d), "IoU": _fmt(i), "Precision": _fmt(p), "Recall": _fmt(r), "HD95 (px)": _fmt(h, 2), "平均推理耗时 (ms)": timing}

    table4 = [
        _t4_row("CHASE_DB1", "原版 + 2x2四象限 (C-EXP-001)", c001["all"]["metrics"]["dice"]["patient_macro"], c001["all"]["metrics"]["iou"]["patient_macro"], c001["all"]["metrics"]["precision"]["patient_macro"], c001["all"]["metrics"]["recall"]["patient_macro"], c001["all"]["metrics"]["hd95"]["patient_macro"], f"{chase['test']['auto_initial_retinal_quadrants_2x2']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("CHASE_DB1", "原版 + 局部裁块 2x2 (Auto)", ch_m(ch_lp_key,"dice"), ch_m(ch_lp_key,"iou"), ch_m(ch_lp_key,"precision"), ch_m(ch_lp_key,"recall"), ch_m(ch_lp_key,"hd95"), f"{chase['test'][ch_lp_key]['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("CHASE_DB1", "原版 + Oracle 1x1单框 (C-EXP-004)", ch_m("oracle_1x1_single","dice"), ch_m("oracle_1x1_single","iou"), ch_m("oracle_1x1_single","precision"), ch_m("oracle_1x1_single","recall"), ch_m("oracle_1x1_single","hd95"), f"{chase['test']['oracle_1x1_single']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("CHASE_DB1", "原版 + Oracle 3x3网格", ch_m("oracle_3x3_grid","dice"), ch_m("oracle_3x3_grid","iou"), ch_m("oracle_3x3_grid","precision"), ch_m("oracle_3x3_grid","recall"), ch_m("oracle_3x3_grid","hd95"), f"{chase['test']['oracle_3x3_grid']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("CHASE_DB1", "原版 + Oracle 4x4网格", ch_m("oracle_4x4_grid","dice"), ch_m("oracle_4x4_grid","iou"), ch_m("oracle_4x4_grid","precision"), ch_m("oracle_4x4_grid","recall"), ch_m("oracle_4x4_grid","hd95"), f"{chase['test']['oracle_4x4_grid']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("CHASE_DB1", "改进: Decoder微调 (C-EXP-007)", c007["all"]["metrics"]["dice"]["patient_macro"], c007["all"]["metrics"]["iou"]["patient_macro"], c007["all"]["metrics"]["precision"]["patient_macro"], c007["all"]["metrics"]["recall"]["patient_macro"], c007["all"]["metrics"]["hd95"]["patient_macro"]),
        _t4_row("CHASE_DB1", "改进: 联合微调 (C-EXP-012)", c012["all"]["metrics"]["dice"]["patient_macro"], c012["all"]["metrics"]["iou"]["patient_macro"], c012["all"]["metrics"]["precision"]["patient_macro"], c012["all"]["metrics"]["recall"]["patient_macro"], c012["all"]["metrics"]["hd95"]["patient_macro"]),
        _t4_row("CHASE_DB1", "改进: 多尺度联合优化 (C-EXP-015)", c015["all"]["metrics"]["dice"]["patient_macro"], c015["all"]["metrics"]["iou"]["patient_macro"], c015["all"]["metrics"]["precision"]["patient_macro"], c015["all"]["metrics"]["recall"]["patient_macro"], c015["all"]["metrics"]["hd95"]["patient_macro"]),

        _t4_row("OCTA-500 FAZ", "原版 + 零提示 (004A, thr=0.80)", f4_block("EXP-FAZ-004A_zero_prompt")["dice"]["mean"], f4_block("EXP-FAZ-004A_zero_prompt")["iou"]["mean"], None, f4_block("EXP-FAZ-004A_zero_prompt")["recall"]["mean"], None, "75.6"),
        _t4_row("OCTA-500 FAZ", "原版 + 全图框 (004B, thr=0.80)", f4_block("EXP-FAZ-004B_full_box")["dice"]["mean"], f4_block("EXP-FAZ-004B_full_box")["iou"]["mean"], f4_block("EXP-FAZ-004B_full_box")["precision"]["mean"], f4_block("EXP-FAZ-004B_full_box")["recall"]["mean"], f4_block("EXP-FAZ-004B_full_box")["hd95"]["mean"], "74.9"),
        _t4_row("OCTA-500 FAZ", "原版 + 自适应自动框 (005, thr=0.80)", f5_block()["dice"]["mean"], f5_block()["iou"]["mean"], f5_block()["precision"]["mean"], f5_block()["recall"]["mean"], f5_block()["hd95"]["mean"], f"{f005['inference_time_ms']['mean']:.1f}"),
        _t4_row("OCTA-500 FAZ", "原版 + Oracle 0%紧致框 (006, thr=0.80)", f6_block("tight_0pct")["dice"]["mean"], f6_block("tight_0pct")["iou"]["mean"], f6_block("tight_0pct")["precision"]["mean"], f6_block("tight_0pct")["recall"]["mean"], f6_block("tight_0pct")["hd95"]["mean"], f"{f006['inference_time_ms']['mean']:.1f}"),
        _t4_row("OCTA-500 FAZ", "原版 + Oracle 20%边距 (thr=0.80)", octa["oracle_20pct"]["thr080"]["dice"]["mean"], octa["oracle_20pct"]["thr080"]["iou"]["mean"], octa["oracle_20pct"]["thr080"]["precision"]["mean"], octa["oracle_20pct"]["thr080"]["recall"]["mean"], octa["oracle_20pct"]["thr080"]["hd95"]["mean"], f"{octa['oracle_20pct']['mean_infer_ms']:.1f}"),
        _t4_row("OCTA-500 FAZ", "改进: MedSAM+LoRA (002, thr=0.80)", f002["metrics_case_level"]["dice"]["mean"], f002["metrics_case_level"]["iou"]["mean"], f002["metrics_case_level"]["precision"]["mean"], f002["metrics_case_level"]["recall"]["mean"], f002["metrics_case_level"]["hd95"]["mean"], "69.8"),
        _t4_row("OCTA-500 FAZ", "改进: Joint-LoRA (003, thr=0.80)", f003["metrics_case_level"]["dice"]["mean"], f003["metrics_case_level"]["iou"]["mean"], f003["metrics_case_level"]["precision"]["mean"], f003["metrics_case_level"]["recall"]["mean"], f003["metrics_case_level"]["hd95"]["mean"], "72.2"),

        _t4_row("Ultrasound (All 813)", "原版 + 位置先验粗框 (C-EXP-003)", us_m("C-EXP-003_heuristic_box","all","dice"), us_m("C-EXP-003_heuristic_box","all","iou"), us_m("C-EXP-003_heuristic_box","all","precision"), us_m("C-EXP-003_heuristic_box","all","recall"), us_m("C-EXP-003_heuristic_box","all","hd95"), f"{us['test']['C-EXP-003_heuristic_box']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("Ultrasound (All 813)", "原版 + 学习定位框 (C-EXP-011*)", us_m("C-EXP-011_learned_auto_box","all","dice"), us_m("C-EXP-011_learned_auto_box","all","iou"), us_m("C-EXP-011_learned_auto_box","all","precision"), us_m("C-EXP-011_learned_auto_box","all","recall"), us_m("C-EXP-011_learned_auto_box","all","hd95"), f"{us['test']['C-EXP-011_learned_auto_box']['mean_timing_ms']['inference_ms']:.1f}"),
        _t4_row("Ultrasound (All 813)", "改进: 第一轮联合微调 (C-EXP-014)", c014["all"]["metrics"]["dice"]["patient_macro"], c014["all"]["metrics"]["iou"]["patient_macro"], c014["all"]["metrics"]["precision"]["patient_macro"], c014["all"]["metrics"]["recall"]["patient_macro"], c014["all"]["metrics"]["hd95"]["patient_macro"]),
        _t4_row("Ultrasound (All 813)", "改进: 第二轮联合微调 (C-EXP-017)", c017["all"]["metrics"]["dice"]["patient_macro"], c017["all"]["metrics"]["iou"]["patient_macro"], c017["all"]["metrics"]["precision"]["patient_macro"], c017["all"]["metrics"]["recall"]["patient_macro"], c017["all"]["metrics"]["hd95"]["patient_macro"]),
        _t4_row("Ultrasound (GT+ 325)", "原版 + 位置先验粗框 (C-EXP-003)", us_m("C-EXP-003_heuristic_box","gt_positive","dice"), us_m("C-EXP-003_heuristic_box","gt_positive","iou"), us_m("C-EXP-003_heuristic_box","gt_positive","precision"), us_m("C-EXP-003_heuristic_box","gt_positive","recall"), us_m("C-EXP-003_heuristic_box","gt_positive","hd95")),
        _t4_row("Ultrasound (GT+ 325)", "原版 + 学习定位框 (C-EXP-011*)", us_m("C-EXP-011_learned_auto_box","gt_positive","dice"), us_m("C-EXP-011_learned_auto_box","gt_positive","iou"), us_m("C-EXP-011_learned_auto_box","gt_positive","precision"), us_m("C-EXP-011_learned_auto_box","gt_positive","recall"), us_m("C-EXP-011_learned_auto_box","gt_positive","hd95")),
        _t4_row("Ultrasound (GT+ 325)", "原版 + Oracle紧致框 (C-EXP-006)", us_m("C-EXP-006_oracle_tight_box","gt_positive","dice"), us_m("C-EXP-006_oracle_tight_box","gt_positive","iou"), us_m("C-EXP-006_oracle_tight_box","gt_positive","precision"), us_m("C-EXP-006_oracle_tight_box","gt_positive","recall"), us_m("C-EXP-006_oracle_tight_box","gt_positive","hd95"), f"{c006['mean_timing_ms']['inference_ms']:.1f}"),
    ]

    # Table 5: Box Quality Analysis (on GT-positive samples)
    def _t5_row(ds, name, bq, p_ms="-"):
        return {
            "数据集": ds, "提示方式": name,
            "GT覆盖率 (Coverage)": _fmt(bq["coverage_mean"]),
            "框内前景占比 (Purity)": _fmt(bq["purity_mean"]),
            "Box IoU": _fmt(bq["box_iou_mean"]),
            "预测/GT面积比": _fmt(bq["pred_gt_area_ratio_mean"], 2),
            "平均框数": f"{bq['avg_n_boxes']:.2f}",
            "空框率": _fmt(bq["empty_box_rate"]),
            "提示耗时 (ms)": p_ms,
        }

    oc_bq = octa["box_quality_thr080"]
    table5 = [
        _t5_row("CHASE_DB1", "2x2四象限框 (Auto)", chase["test"]["auto_initial_retinal_quadrants_2x2"]["box_quality_gt_positive"], f"{chase['test']['auto_initial_retinal_quadrants_2x2']['mean_timing_ms']['prompt_ms']:.1f}"),
        _t5_row("CHASE_DB1", "局部裁块 2x2 (Auto)", chase["test"][ch_lp_key]["box_quality_gt_positive"], f"{chase['test'][ch_lp_key]['mean_timing_ms']['prompt_ms']:.1f}"),
        _t5_row("CHASE_DB1", "Oracle 1x1单框", chase["test"]["oracle_1x1_single"]["box_quality_gt_positive"], f"{chase['test']['oracle_1x1_single']['mean_timing_ms']['prompt_ms']:.1f}"),
        _t5_row("CHASE_DB1", "Oracle 3x3网格", chase["test"]["oracle_3x3_grid"]["box_quality_gt_positive"], f"{chase['test']['oracle_3x3_grid']['mean_timing_ms']['prompt_ms']:.1f}"),
        _t5_row("CHASE_DB1", "Oracle 4x4网格", chase["test"]["oracle_4x4_grid"]["box_quality_gt_positive"], f"{chase['test']['oracle_4x4_grid']['mean_timing_ms']['prompt_ms']:.1f}"),

        _t5_row("OCTA-500 FAZ", "全图框 (004B)", oc_bq["EXP-FAZ-004B_full_box"], "0.0"),
        _t5_row("OCTA-500 FAZ", "自适应自动框 (005)", oc_bq["EXP-FAZ-005_auto_box"], f"{octa['auto_box_mean_prompt_ms']:.2f}"),
        _t5_row("OCTA-500 FAZ", "Oracle 0%紧致框 (006)", oc_bq["EXP-FAZ-006_oracle_0pct"], "0.2"),
        _t5_row("OCTA-500 FAZ", "Oracle 5%边距 (006)", oc_bq["EXP-FAZ-006_oracle_5pct"], "0.2"),
        _t5_row("OCTA-500 FAZ", "Oracle 10%边距 (006)", oc_bq["EXP-FAZ-006_oracle_10pct"], "0.2"),
        _t5_row("OCTA-500 FAZ", "Oracle 20%边距", oc_bq["EXP-FAZ-006_oracle_20pct"], "0.2"),

        _t5_row("Ultrasound (GT+)", "位置先验粗框 (C-EXP-003)", us["test"]["C-EXP-003_heuristic_box"]["box_quality_gt_positive"], f"{us['test']['C-EXP-003_heuristic_box']['mean_timing_ms']['prompt_ms']:.2f}"),
        _t5_row("Ultrasound (GT+)", "学习定位框 (C-EXP-011*)", us["test"]["C-EXP-011_learned_auto_box"]["box_quality_gt_positive"], "~3.5 (CPU+GPU)"),
        _t5_row("Ultrasound (GT+)", "Oracle紧致框 (C-EXP-006)", us["test"]["C-EXP-006_oracle_tight_box"]["box_quality_gt_positive"], f"{c006['mean_timing_ms']['prompt_ms']:.2f}"),
    ]

    # Table 6: Contribution decomposition
    table6 = [
        {"数据集": "CHASE_DB1", "因素对比": "提示优化 (2x2象限 → 局部裁块2x2)", "Dice 变化": f"{ch_opt_d - ch_init_d:+.4f}", "是否严格控制变量": "是 (同冻结原版MedSAM)", "科学解释": "仅改变推理空间划分，受限于细长树状血管极低框纯度(<10%)，收益微弱"},
        {"数据集": "CHASE_DB1", "因素对比": "理想定位 (2x2象限 → Oracle 1x1 / 3x3)", "Dice 变化": f"{ch_ora1_d - ch_init_d:+.4f} / {ch_ora3_d - ch_init_d:+.4f}", "是否严格控制变量": "是 (同冻结原版MedSAM)", "科学解释": "即使提供精确Oracle框仍停留在0.17，证明瓶颈是结构域形态不匹配而非定位"},
        {"数据集": "CHASE_DB1", "因素对比": "模型微调 (原版 → Decoder C-EXP-007 → 联合 C-EXP-012)", "Dice 变化": f"+{c007['all']['metrics']['dice']['patient_macro']-ch_init_d:.4f} / +{c012['all']['metrics']['dice']['patient_macro']-c007['all']['metrics']['dice']['patient_macro']:.4f}", "是否严格控制变量": "非严格单因素 (涉及训练策略)", "科学解释": "微调带来决定性跃升(0.1552 → 0.5849 → 0.6562)，使模型习得细管状血管语义"},
        {"数据集": "CHASE_DB1", "因素对比": "多尺度推理+联合优化 (C-EXP-012 → C-EXP-015)", "Dice 变化": f"{ch_imp_d - c012['all']['metrics']['dice']['patient_macro']:+.4f}", "是否严格控制变量": "非严格单因素 (含多尺度推理与阈值)", "科学解释": "多尺度联合优化进一步提升至0.7483，不可全部归因于LoRA"},

        {"数据集": "OCTA-500 FAZ", "因素对比": "提示优化 (全图框004B → 自适应自动框005)", "Dice 变化": f"{oc_auto_d - oc_full_d:+.4f}", "是否严格控制变量": "是 (同冻结原版MedSAM)", "科学解释": "去除无关背景使框纯度从0.049升至0.48+，释放原版MedSAM对团块状FAZ的零样本分割能力"},
        {"数据集": "OCTA-500 FAZ", "因素对比": "理想定位 (自适应自动框005 → Oracle 0% 006)", "Dice 变化": f"{oc_ora0_d - oc_auto_d:+.4f}", "是否严格控制变量": "是 (同冻结原版MedSAM)", "科学解释": "消除定位误差后可达0.9007；但20%边距扩张即跌至0.7469，显示原版对框紧致度高度敏感"},
        {"数据集": "OCTA-500 FAZ", "因素对比": "模型微调 (原版自动框005 → Joint-LoRA 003 零提示)", "Dice 变化": f"{oc_imp_d - oc_auto_d:+.4f}", "是否严格控制变量": "非严格单因素 (去除框提示+权重微调)", "科学解释": "在完全去除空间框依赖的条件下反超Oracle 0.0732，且在严格消融(007/008/009/003)中证实LoRA+Decoder协同贡献"},

        {"数据集": "Ultrasound", "因素对比": "提示优化 (启发式粗框003 → 学习定位框011, 全体813例)", "Dice 变化": f"{us_opt_all_d - us_init_all_d:+.4f} (阳性: {us_opt_pos_d - us_init_pos_d:+.4f})", "是否严格控制变量": "是 (同冻结原版MedSAM，含监督定位器)", "科学解释": "学习式定位器+热力门控判空显著提升框纯度(0.131→0.538)并抑制阴性误报，贡献了绝大部分提升"},
        {"数据集": "Ultrasound", "因素对比": "理想定位 (学习定位框011 → Oracle 006, GT阳性325例)", "Dice 变化": f"{us_ora_pos_d - us_opt_pos_d:+.4f}", "是否严格控制变量": "是 (同冻结原版MedSAM)", "科学解释": "给定紧致Oracle框原版即达0.9241，证明超声臂丛神经的核心瓶颈在目标定位与有无判别"},
        {"数据集": "Ultrasound", "因素对比": "联合微调 (学习定位框011 → 第二轮联合微调017, 全体813例)", "Dice 变化": f"{us_imp_all_d - us_opt_all_d:+.4f} (阳性: {us_imp_pos_d - us_opt_pos_d:+.4f})", "是否严格控制变量": "非严格单因素 (含阈值0.3与微调)", "科学解释": "在高质量学习框基础上继续微调MedSAM仅带来+0.0032小幅增益，印证定位与判空仍是主导瓶颈"},
    ]

    _write_csv(PC_DIR / "table1_gt_positive_dice.csv", table1)
    _write_csv(PC_DIR / "table2_gt_positive_iou.csv", table2)
    _write_csv(PC_DIR / "table3_full_auto_main.csv", table3)
    _write_csv(PC_DIR / "table4_full_metrics.csv", table4)
    _write_csv(PC_DIR / "table5_box_quality.csv", table5)
    _write_csv(PC_DIR / "table6_contribution_analysis.csv", table6)

    # ---- 6 DEFENSE-GRADE 16:9 FIGURES (PNG + SVG, Y-axis starts at 0) ----
    ds_labels = ["CHASE_DB1\n(视网膜血管, n=8)", "OCTA-500 FAZ\n(中心凹无血管区, n=50)", "Ultrasound\n(臂丛神经 GT阳性, n=325)"]

    def _save_fig(fig, name: str):
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    # Fig 1: Grouped Bar Chart - Dice across prompt strategies (GT-positive)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    x = np.arange(3)
    w = 0.24
    init_d = [ch_init_d, oc_full_d, us_init_pos_d]
    init_sd = [ch_bs("auto_initial_retinal_quadrants_2x2","dice")["std"], f4_block("EXP-FAZ-004B_full_box")["dice"]["std"], us_bs("C-EXP-003_heuristic_box","gt_positive","dice")["std"]]
    auto_d = [ch_opt_d, oc_auto_d, us_opt_pos_d]
    auto_sd = [ch_bs(ch_lp_key,"dice")["std"], f5_block()["dice"]["std"], us_bs("C-EXP-011_learned_auto_box","gt_positive","dice")["std"]]
    ora_d = [ch_ora1_d, oc_ora0_d, us_ora_pos_d]
    ora_sd = [ch_bs("oracle_1x1_single","dice")["std"], f6_block("tight_0pct")["dice"]["std"], us_bs("C-EXP-006_oracle_tight_box","gt_positive","dice")["std"]]

    b1 = ax.bar(x - w, init_d, w, yerr=init_sd, capsize=4, label="初始自动提示（粗框/全图框）", color=COLORS["init"], edgecolor="#334155")
    b2 = ax.bar(x, auto_d, w, yerr=auto_sd, capsize=4, label="优化自动定位框（无测试GT）", color=COLORS["auto"], edgecolor="#1e3a8a")
    b3 = ax.bar(x + w, ora_d, w, yerr=ora_sd, capsize=4, label="Oracle 紧致框（使用测试GT，非全自动）", color=COLORS["oracle"], edgecolor="#065f46")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, min(h + 0.03, 1.03), f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(ds_labels, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Dice 系数（GT 阳性子集，病例宏平均 ± 病例间 SD）", fontsize=11)
    ax.set_title("图 1：原版 MedSAM 在三数据集不同提示策略下的 Dice 对比（未微调权重）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    _save_fig(fig, "fig1_prompt_dice_grouped")

    # Fig 2: Grouped Bar Chart - IoU across prompt strategies (GT-positive)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    init_i = [ch_init_i, oc_full_i, us_init_pos_i]
    init_isd = [ch_bs("auto_initial_retinal_quadrants_2x2","iou")["std"], f4_block("EXP-FAZ-004B_full_box")["iou"]["std"], us_bs("C-EXP-003_heuristic_box","gt_positive","iou")["std"]]
    auto_i = [ch_opt_i, oc_auto_i, us_opt_pos_i]
    auto_isd = [ch_bs(ch_lp_key,"iou")["std"], f5_block()["iou"]["std"], us_bs("C-EXP-011_learned_auto_box","gt_positive","iou")["std"]]
    ora_i = [ch_ora1_i, oc_ora0_i, us_ora_pos_i]
    ora_isd = [ch_bs("oracle_1x1_single","iou")["std"], f6_block("tight_0pct")["iou"]["std"], us_bs("C-EXP-006_oracle_tight_box","gt_positive","iou")["std"]]

    b1 = ax.bar(x - w, init_i, w, yerr=init_isd, capsize=4, label="初始自动提示（粗框/全图框）", color=COLORS["init"], edgecolor="#334155")
    b2 = ax.bar(x, auto_i, w, yerr=auto_isd, capsize=4, label="优化自动定位框（无测试GT）", color=COLORS["auto"], edgecolor="#1e3a8a")
    b3 = ax.bar(x + w, ora_i, w, yerr=ora_isd, capsize=4, label="Oracle 紧致框（使用测试GT，非全自动）", color=COLORS["oracle"], edgecolor="#065f46")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, min(h + 0.03, 1.03), f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(ds_labels, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("IoU 系数（GT 阳性子集，病例宏平均 ± 病例间 SD）", fontsize=11)
    ax.set_title("图 2：原版 MedSAM 在三数据集不同提示策略下的 IoU 对比（未微调权重）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    _save_fig(fig, "fig2_prompt_iou_grouped")

    # Fig 3: Per-sample Dice distribution (Auto Box vs Oracle Box across 3 datasets)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 7.2), sharey=True)
    ch_auto_dices = [r["dice"] for r in chase["test"][ch_lp_key]["per_sample"]]
    ch_ora_dices = [r["dice"] for r in chase["test"]["oracle_1x1_single"]["per_sample"]]
    oc_auto_dices = octa["per_sample_for_plots"]["005_dice"]
    oc_ora_dices = octa["per_sample_for_plots"]["006_0pct_dice"]
    us_auto_dices = us["per_sample_dice_for_plots"]["C-EXP-011_pos"]
    us_ora_dices = us["per_sample_dice_for_plots"]["C-EXP-006_pos"]

    panels = [
        ("CHASE_DB1 (n=8)", ch_auto_dices, ch_ora_dices),
        ("OCTA-500 FAZ (n=50)", oc_auto_dices, oc_ora_dices),
        ("Ultrasound GT阳性 (n=325)", us_auto_dices, us_ora_dices),
    ]
    rng = np.random.default_rng(42)
    for ax, (title, d_auto, d_ora) in zip(axes, panels):
        bp = ax.boxplot([d_auto, d_ora], positions=[1, 2], widths=0.45, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111827", linewidth=2))
        bp["boxes"][0].set_facecolor(COLORS["auto"]); bp["boxes"][0].set_alpha(0.55)
        bp["boxes"][1].set_facecolor(COLORS["oracle"]); bp["boxes"][1].set_alpha(0.55)
        for pos, vals, col in [(1, d_auto, "#1d4ed8"), (2, d_ora, "#047857")]:
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), pos) + jitter, vals, s=16 if len(vals) < 60 else 8, alpha=0.55, color=col, edgecolors="none")
        ax.set_xticks([1, 2]); ax.set_xticklabels(["优化自动框", "Oracle 紧致框"], fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("逐样本 Dice 分布", fontsize=11)
    fig.suptitle("图 3：三数据集原版 MedSAM 优化自动框与 Oracle 紧致框的逐样本 Dice 分布", fontsize=13, fontweight="bold")
    _save_fig(fig, "fig3_auto_vs_oracle_case_dice")

    # Fig 4: Box Purity vs Dice Scatter Plot
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ch_pts = [[b["purity"], r["dice"]] for b, r in zip(chase["test"]["auto_initial_retinal_quadrants_2x2"]["per_sample_box_quality"], chase["test"]["auto_initial_retinal_quadrants_2x2"]["per_sample"]) if b["purity"] is not None]
    ch_ora_pts = [[b["purity"], r["dice"]] for b, r in zip(chase["test"]["oracle_1x1_single"]["per_sample_box_quality"], chase["test"]["oracle_1x1_single"]["per_sample"]) if b["purity"] is not None]
    oc_pts = octa["per_sample_for_plots"]["004B_purity_dice"] + octa["per_sample_for_plots"]["005_purity_dice"] + octa["per_sample_for_plots"]["006_0pct_purity_dice"]
    us_pts = us["per_sample_dice_for_plots"]["C-EXP-003_purity_dice_pos"] + us["per_sample_dice_for_plots"]["C-EXP-011_purity_dice_pos"] + us["per_sample_dice_for_plots"]["C-EXP-006_purity_dice_pos"]

    for pts, label, col, mk in [
        (ch_pts + ch_ora_pts, "CHASE_DB1 (细长血管, Purity < 10%)", "#ef4444", "s"),
        (oc_pts, "OCTA-500 FAZ (全图框 / 自动框 / Oracle)", "#3b82f6", "o"),
        (us_pts, "Ultrasound GT阳性 (粗框 / 学习框 / Oracle)", "#10b981", "^"),
    ]:
        arr = np.asarray(pts, dtype=np.float64)
        ax.scatter(arr[:, 0], arr[:, 1], s=18, alpha=0.45, color=col, marker=mk, label=label)
    all_pts = np.asarray(ch_pts + ch_ora_pts + oc_pts + us_pts, dtype=np.float64)
    from scipy.stats import spearmanr
    sr, sp = spearmanr(all_pts[:, 0], all_pts[:, 1])
    ax.set_xlim(0.0, 1.02); ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("提示框内前景占比 Purity = |Box ∩ GT| / |Box|", fontsize=11)
    ax.set_ylabel("原版 MedSAM 分割 Dice", fontsize=11)
    ax.set_title(f"图 4：框内前景占比（Purity）与原版 MedSAM 分割 Dice 的关联分布（汇总 Spearman ρ = {sr:.3f}，相关性非因果）", fontsize=12.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    _save_fig(fig, "fig4_purity_vs_dice_scatter")

    # Fig 5: Predicted/GT Area Ratio Comparison (Over-segmentation diagnosis)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ar_init = [
        chase["test"]["auto_initial_retinal_quadrants_2x2"]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
        oc_bq["EXP-FAZ-004B_full_box"]["pred_gt_area_ratio_mean"],
        us["test"]["C-EXP-003_heuristic_box"]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
    ]
    ar_auto = [
        chase["test"][ch_lp_key]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
        oc_bq["EXP-FAZ-005_auto_box"]["pred_gt_area_ratio_mean"],
        us["test"]["C-EXP-011_learned_auto_box"]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
    ]
    ar_ora = [
        chase["test"]["oracle_1x1_single"]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
        oc_bq["EXP-FAZ-006_oracle_0pct"]["pred_gt_area_ratio_mean"],
        us["test"]["C-EXP-006_oracle_tight_box"]["box_quality_gt_positive"]["pred_gt_area_ratio_mean"],
    ]
    b1 = ax.bar(x - w, ar_init, w, label="初始自动提示（粗框/全图框）", color=COLORS["init"], edgecolor="#334155")
    b2 = ax.bar(x, ar_auto, w, label="优化自动定位框", color=COLORS["auto"], edgecolor="#1e3a8a")
    b3 = ax.bar(x + w, ar_ora, w, label="Oracle 紧致框", color=COLORS["oracle"], edgecolor="#065f46")
    ax.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.6, label="理想面积比 = 1.0（无过分割/欠分割）")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{h:.2f}×", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(ds_labels, fontsize=11)
    ax.set_ylim(0.0, max(ar_init) * 1.15)
    ax.set_ylabel("预测面积 / 真实 GT 面积比（GT 阳性子集均值）", fontsize=11)
    ax.set_title("图 5：三数据集原版 MedSAM 提示优化前后的预测/真实面积比（过分割诊断）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    _save_fig(fig, "fig5_area_ratio_comparison")

    # Fig 6: Original MedSAM (Init / Auto) vs Improved MedSAM (Full Test Sets)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    full_labels = ["CHASE_DB1\n(完整测试集 n=8)", "OCTA-500 FAZ\n(完整测试集 n=50, thr=0.80)", "Ultrasound\n(完整测试集 n=813)"]
    v_init = [ch_init_d, oc_full_d, us_init_all_d]
    v_auto = [ch_opt_d, oc_auto_d, us_opt_all_d]
    v_imp = [ch_imp_d, oc_imp_d, us_imp_all_d]

    b1 = ax.bar(x - w, v_init, w, label="原版 MedSAM + 初始提示", color=COLORS["init"], edgecolor="#334155")
    b2 = ax.bar(x, v_auto, w, label="原版 MedSAM + 优化自动框", color=COLORS["auto"], edgecolor="#1e3a8a")
    b3 = ax.bar(x + w, v_imp, w, label="改进 MedSAM（联合微调方案）", color=COLORS["improved"], edgecolor="#92400e")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, min(h + 0.02, 1.02), f"{h:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(full_labels, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("完整测试集 Dice 系数（病例宏平均）", fontsize=11)
    ax.set_title("图 6：原版 MedSAM（初始提示 / 优化自动框）与改进 MedSAM 完整测试集全自动性能对比", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    _save_fig(fig, "fig6_original_vs_improved_medsam")

    # ---- GENERATE FINAL MARKDOWN REPORT (docs/MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md) ----
    def _md_table(rows: list[dict]) -> str:
        cols = list(rows[0].keys())
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    oc_cons = octa["official_consistency"]
    us_empty_all = us["always_empty_reference"]["all"]["metrics"]["dice"]["patient_macro"]
    us_empty_pos = us["always_empty_reference"]["gt_positive"]["metrics"]["dice"]["patient_macro"]

    md = f"""# 原版 MedSAM 三数据集提示策略对照与归因分析报告

> 生成时间 (UTC)：`{datetime.now(timezone.utc).isoformat()}`  
> 课程项目：《微小结构医学图像分割系统设计与实现》  
> 负责角色：成员 C（原版 MedSAM 基线、算法改进、提示策略对照与系统集成）  
> 统一官方权重：`MedSAM ViT-B`（SHA256：`34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`，`strict=True`，`model.eval()`，`torch.inference_mode()`，可训练参数 `0`）

---

## 1. 实验背景与研究问题

在前期课程实验中，原版 `MedSAM ViT-B` 在三个不同模态的微小结构医学图像分割数据集上表现出显著差异，其中初始自动提示下的基线分数偏低（CHASE_DB1 `0.1552`、OCTA-500 FAZ 零提示 `0.0000` / 全图框 `0.0923`、Ultrasound 位置先验粗框 `0.1463`）。本轮对照实验严格冻结原版 MedSAM 官方权重，不进行任何新增模型微调，围绕以下 6 个核心问题展开系统实证：

1. 原版 MedSAM 推理实现是否与官方 `bowang-lab/MedSAM` 完全一致？
2. 为什么原版 MedSAM 在初始设置下得分偏低？
3. 合理的自动空间提示框能否显著提升原版 MedSAM 性能？
4. 在理想定位（Oracle Box）条件下，原版 MedSAM 的分割表现如何？
5. 最终改进方案的性能收益中，哪些来自提示策略优化，哪些来自模型微调与多尺度推理？
6. 三套数据集在课程答辩中应分别采用什么正式基线？

---

## 2. 三个数据集与冻结划分

本轮严格沿用项目冻结划分（Duke DME 不参与本轮），测试集不参与任何提示超参数或阈值选择：

| 数据集 | 分割目标与形态特征 | 训练集 | 验证集 | 测试集（病例数） | 主评价阈值 | 补充阈值 |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **CHASE_DB1** | 视网膜血管（全图分布、细长树状分支） | 16 | 4 | 8（4 例，全阳性） | `0.50` | — |
| **OCTA-500 3M FAZ** | 中心凹无血管区（中央单团块低反射区） | 140 | 10 | 50（50 例，全阳性） | `0.80` | `0.50` |
| **Ultrasound Nerve** | 超声臂丛神经（局部低对比团块，含阴性切片） | 3908 | 837 | 813（7 例：325 阳性 + 488 阴性） | `0.50` | — |

- OCTA-500 3M 严格保持三通道顺序：`Channel 1 = OCTA(OPL_BM)`、`Channel 2 = OCTA(ILM_OPL)`、`Channel 3 = OCTA(FULL)`，原图空间 `304×304`，数据清单 SHA256 `1c3c265af820c021b7e7885cfd27adf55fb67d1d2dda4dd459456bbfae73702d`。

---

## 3. 官方原版 MedSAM 推理实现一致性检查

对照官方 `bowang-lab/MedSAM/MedSAM_Inference.py`（RGB 顺序、`skimage.transform.resize(..., order=3, anti_aliasing=True)` 缩放至 `1024×1024`、逐图 min-max 归一化、`[W,H,W,H]→1024` 框映射、`PromptEncoder(points=None, boxes=(1,1,4), masks=None)`、`MaskDecoder(multimask_output=False)`、`sigmoid → bilinear` 恢复原分辨率），在各数据集随机抽取 **3 张训练集图像**使用完全相同的输入与紧致框执行数值比对：

| 数据集 | 对比实现 | 样本数 | 最大概率绝对误差 | 平均概率绝对误差 | 二值掩膜一致率 | 结论 |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **CHASE_DB1** | `models/medsam/adapter.py` vs 官方参考 | 3 | `{cons_local['chase_db1']['max_abs_prob_diff']:.2e}` | `0.00e+00` | `{cons_local['chase_db1']['min_mask_agreement_rate']:.6f}` (`100%`) | 逐比特完全一致 |
| **Ultrasound** | `models/medsam/adapter.py` vs 官方参考 | 3 | `{cons_local['ultrasound']['max_abs_prob_diff']:.2e}` | `0.00e+00` | `{cons_local['ultrasound']['min_mask_agreement_rate']:.6f}` (`100%`) | 逐比特完全一致 |
| **OCTA-500 FAZ** | `medsam_preprocess_1024` (`F.interpolate bilinear`) vs 官方 `skimage cubic` | 3 | `{oc_cons['max_abs_prob_diff']:.4f}` | `{oc_cons['mean_abs_prob_diff']:.5f}` | `{oc_cons['min_mask_agreement_thr080']:.5f}` (`thr=0.80`) / `{oc_cons['min_mask_agreement_thr050']:.5f}` (`thr=0.50`) | 仅极少数边缘像素存在插值核差异（>99.96% 一致），无实现错误 |

---

## 4. 自动提示方法（Auto Box，无人工画框、无测试 GT）

1. **CHASE_DB1**：在 4 张验证集上分别筛选两类不同策略——① 多框提示（`2×2` 四象限验证 Dice `{chase['val_selection']['multibox']['retinal_quadrants_2x2']['val_dice']:.4f}`、`3×3` 网格 `{chase['val_selection']['multibox']['retinal_grid_3x3']['val_dice']:.4f}`、`4×4` 网格 `{chase['val_selection']['multibox']['retinal_grid_4x4']['val_dice']:.4f}`，选出 `2×2` 四象限）；② 局部裁块推理（基于眼底有效视野裁剪重叠块、逐块缩放到 `1024×1024` 推理、固定 Hann 窗加权融合概率图：`2×2` `{chase['val_selection']['local_patch']['local_patch_2x2']['val_dice']:.4f}`、`3×3` `{chase['val_selection']['local_patch']['local_patch_3x3']['val_dice']:.4f}`、`4×4` `{chase['val_selection']['local_patch']['local_patch_4x4']['val_dice']:.4f}`，选出 `local_patch_2x2`）。两类策略分开登记。
2. **OCTA-500 FAZ**：在 10 例验证集上对比 12 组训练集统计中心框（P50/P75/P90/P95 × 0%/10%/20% 边距）与 6 组基于 `OCTA(ILM_OPL)` 通道的自适应低灰度连通域定位框（含失败回退至冻结统计框机制）。验证集选出 `B_adaptive_q08_m10`（验证 Dice `0.8282`，回退 `0/10`），测试集 50 例回退 `0/50`（`EXP-FAZ-005`）。披露：定位器利用了 140 例训练集的 FAZ 位置与面积统计先验，原版 MedSAM 权重保持全冻结。
3. **Ultrasound**：审计并复用 `C-EXP-011`（`BoxLocalizer` 学习式自动定位器 + 热力门控判空 + 冻结官方 MedSAM）与 `C-EXP-003`（启发式位置先验粗框）。全部溯源核验通过：MedSAM 权重 SHA256 与官方一致、定位器仅在训练集训练、判空阈值仅在验证集标定、813/813 测试样本完整覆盖。**披露**：`C-EXP-011` 的定位器经过监督训练，因此完整系统属于“冻结原版 MedSAM + 监督自动定位器”，而非完全零训练方案。

---

## 5. Oracle 提示方法（`prompt_mode = oracle`, `uses_test_gt_for_prompt = true`）

所有 Oracle 实验均由程序从真实标注自动计算外接矩形，严格不参与全自动模型排名：

- **CHASE_DB1**：保留 `C-EXP-004` 单紧致框（`0.1686`），并补充固定网格 `2×2`（均 4.0 框，Dice `{ch_m('oracle_2x2_grid'):.4f}`）、`3×3`（均 9.0 框，Dice `{ch_m('oracle_3x3_grid'):.4f}`）、`4×4`（均 15.9 框，Dice `{ch_m('oracle_4x4_grid'):.4f}`）局部 Oracle 对照。
- **OCTA-500 FAZ**：以 `EXP-FAZ-006` 紧致框 `0%` 边距为主结果（`thr=0.80` Dice `{oc_ora0_d:.4f}`；`thr=0.50` Dice `{f6_block('tight_0pct','thr_050')['dice']['mean']:.4f}`），并补充 `5%`（`{oc_ora5_d:.4f}`）、`10%`（`{oc_ora10_d:.4f}`）与 `20%`（`{oc_ora20_d:.4f}`，`thr=0.50` `{octa['oracle_20pct']['thr050']['dice']['mean']:.4f}`）边距敏感性分析。
- **Ultrasound**：核验 `C-EXP-006` 全部 325 例 GT 阳性样本的提示框——实测 `325/325` 均为单一紧致外接框（最大框数 `= 1`，`0` 例多框），与统一单紧致框协议 100% 吻合，直接复用（阳性 Dice `{us_ora_pos_d:.4f}`，IoU `{us_ora_pos_i:.4f}`）。

---

## 6. 完整定量结果

### 表 1：不同提示条件下的原版 MedSAM 性能（GT 阳性子集 Dice）

{_md_table(table1)}

### 表 2：不同提示条件下的原版 MedSAM IoU（GT 阳性子集 IoU）

{_md_table(table2)}

### 表 3：全自动模型主结果（完整测试集 Dice）

{_md_table(table3)}

> `*` 注：Ultrasound `C-EXP-011` 中 MedSAM 本体权重完全冻结，但其自动定位器经训练集监督学习；Ultrasound 完整测试集（813 例，含 488 例阴性）中“始终预测为空”的理论参考指标为 All Dice = `{us_empty_all:.4f}`、GT 阳性 Dice = `{us_empty_pos:.4f}`（阴性占比 `60.0%`）。

### 表 4：三数据集完整指标对比

{_md_table(table4)}

- **Ultrasound 专项明细（813 例完整测试集，7 例病例）**：
  - `C-EXP-003`（粗框）：All Dice `0.1463` / Pos Dice `0.3500` / 阴性误报 `488/488`（`100.0%`）/ 阳性空预测 `0/325`（`0.0%`）。
  - `C-EXP-011`（学习框 + 门控）：All Dice `0.5836` / Pos Dice `0.6808` / 阴性误报 `{us['test']['C-EXP-011_learned_auto_box']['all']['n_negative_false_positives']}/488`（`{us['test']['C-EXP-011_learned_auto_box']['all']['n_negative_false_positives']/488*100:.1f}%`）/ 阳性完全漏检 `{us['test']['C-EXP-011_learned_auto_box']['all']['n_complete_misses']}/325`（`{us['test']['C-EXP-011_learned_auto_box']['all']['n_complete_misses']/325*100:.1f}%`）。
  - 始终预测为空理论参考：All Dice `{us_empty_all:.4f}` / Pos Dice `0.0000`。
- **OCTA-500 FAZ 阈值 `0.50` 补充敏感性**：
  - `004A` 零提示 `0.0000`；`004B` 全图框 `{f4_block('EXP-FAZ-004B_full_box','thr_050')['dice']['mean']:.4f}`；`005` 自适应自动框 `{f5_block('thr_050')['dice']['mean']:.4f}`；`006` Oracle `0%` `{f6_block('tight_0pct','thr_050')['dice']['mean']:.4f}` / `20%` `{octa['oracle_20pct']['thr050']['dice']['mean']:.4f}`。

---

## 7. 提示框质量分析

### 表 5：三数据集提示框质量与过分割指标汇总（GT 阳性样本）

{_md_table(table5)}

核心实证发现：
1. **框内前景占比（Purity）与原版 MedSAM 分割质量高度正相关**（跨三数据集汇总 Spearman `ρ = {sr:.3f}`，需注明为相关性统计，不直接等同于因果）：
   - **OCTA-500 FAZ**：从全图框（Purity `0.049`，面积比 `{oc_bq['EXP-FAZ-004B_full_box']['pred_gt_area_ratio_mean']:.2f}×`）升级为自适应自动框（Purity `{oc_bq['EXP-FAZ-005_auto_box']['purity_mean']:.3f}`，面积比 `{oc_bq['EXP-FAZ-005_auto_box']['pred_gt_area_ratio_mean']:.2f}×`），Dice 由 `0.0923` 跃升至 `0.8554`；Oracle 紧致框（Purity `{oc_bq['EXP-FAZ-006_oracle_0pct']['purity_mean']:.3f}`）进一步升至 `0.9007`，而将 Oracle 框外扩 `20%` 后 Purity 降至 `{oc_bq['EXP-FAZ-006_oracle_20pct']['purity_mean']:.3f}`，Dice 立即回落至 `0.7469`。
   - **Ultrasound**：从启发式粗框（Purity `0.131`，面积比 `{us['test']['C-EXP-003_heuristic_box']['box_quality_gt_positive']['pred_gt_area_ratio_mean']:.2f}×`）升级为学习定位框（Purity `0.538`，面积比 `{us['test']['C-EXP-011_learned_auto_box']['box_quality_gt_positive']['pred_gt_area_ratio_mean']:.2f}×`），GT 阳性 Dice 由 `0.3500` 升至 `0.6808`；Oracle 紧致框（Purity `0.686`，面积比 `1.01×`）直接达到 `0.9241`。
   - **CHASE_DB1**：视网膜血管呈全眼底稀疏树状网，即使在 `4×4` 网格下给出平均 `15.9` 个 Oracle 紧致框，框内前景占比仍仅为 **`0.098`（< 10%）**，原版 MedSAM 仍将整个框内部判为前景（面积比超过 `10×`），导致 Dice 始终停留在 `0.153–0.174`。

---

## 8. 提示策略优化与模型微调的贡献分析

### 表 6：提示优化、理想定位与模型微调贡献拆解

{_md_table(table6)}

---

## 9. 失败案例与原因总结

- **CHASE_DB1 失败根因（结构域不匹配）**：矩形框对细长树状血管天然不具紧致性（Purity `< 10%`），原版 MedSAM 倾向输出实心团块掩膜造成严重过分割；只有通过权重微调 + 多尺度推理（`C-EXP-015`: `0.7483`）才能重建细血管拓扑。
- **OCTA-500 FAZ 失败根因（弱对比或偏心 FAZ 导致自动框偏差）**：`EXP-FAZ-005` 极少数最差病例因局部暗区边界模糊导致自动框偏大或偏移（Box IoU 偏低），原版 MedSAM 在无微调时易将框内邻近毛细血管稀疏区一并纳入；而微调后的 `EXP-FAZ-003`（零提示 `0.9739`）完全摆脱了对外部定位框的依赖。
- **Ultrasound 失败根因（目标定位误差与阴性切片误判）**：当 `C-EXP-011` 给出的框准确时，原版 MedSAM 分割质量很高（Oracle 达 `0.9241`）；最差病例主要集中在热力门控漏检（阳性空预测）或低信噪比伪影引发的阴性误报。

合规医学定性可视化保存位置（未上传仓库）：
- CHASE_DB1 与 Ultrasound：`experiments/C_medsam_prompt_comparison_001/qualitative/`
- OCTA-500 FAZ：疆算服务器 `/root/cv-work-sam-octa/failover/PROMPT_COMPARISON/qualitative/`

---

## 10. 公平性与实验局限

1. **禁止混淆提示协议**：Oracle 实验均使用测试集 GT 生成框，严格标注 `prompt_mode=oracle`，不参与全自动模型排名。
2. **Ultrasound 定位器训练披露**：`C-EXP-011` 中 MedSAM 本体未微调，但前端 `BoxLocalizer` 经过训练集监督学习，汇报时须明确区分于完全零训练方案。
3. **非单因素对比边界**：表 6 中涉及微调架构、损失函数、多尺度推理与阈值变化的跨实验比较已明确标注为“非严格单因素”，不可将全部收益简单归因于 LoRA；关于 LoRA、Mask Decoder 与 BCE 损失的严格单因素消融详见 `outputs/ppusam/exp_reports/MEDSAM_FAZ_ABLATION_FINAL_REPORT.md`。
4. **统计样本量限制**：CHASE_DB1 测试集仅 8 图（4 例），Ultrasound 测试集仅 7 例病例（813 图），Bootstrap 区间反映当前冻结测试集不确定度，不外推至外部多中心泛化。

---

## 11. 适合答辩展示的核心问答

- **Q1：为什么原版 MedSAM 在你们的初始基线上分数这么低？是不是代码用错了？**  
  **答**：我们对照官方 `MedSAM_Inference.py` 对三个数据集逐一做了数值一致性检验（CHASE_DB1 与 Ultrasound 最大概率误差 `0.00e+00`、掩膜一致率 `100%`；OCTA-500 掩膜一致率 `>99.96%`），排除了实现错误。低分源于两类截然不同的原因：① 在 **OCTA-500 FAZ** 和 **Ultrasound** 这类团块目标上，原版 MedSAM 强依赖紧致框提示，无框或粗框导致框内前景占比极低（`5%–13%`），一旦提供合理自动框或 Oracle 框，性能立即跃升至 `0.8554 / 0.9007` 和 `0.6808 / 0.9241`；② 在 **CHASE_DB1** 细长树状血管上，即使给到 `4×4` 网格 Oracle 框，框内前景占比仍不足 `10%`，属于矩形框提示范式与细长网状结构的根本不匹配。
- **Q2：既然给好框就能涨分，为什么还要微调 MedSAM？**  
  **答**：① 对细长结构（CHASE_DB1），换任何框都无法突破 `0.17`，必须微调才能达到 `0.7483`；② 对团块结构（OCTA-500 FAZ），微调后的 `Joint-LoRA MedSAM`（`0.9739`）无需任何人工框或外置定位器，在完全零提示条件下反超原版 Oracle 紧致框 `0.0732`，且消除了框边距敏感性；③ 对超声臂丛神经（Ultrasound），实证表明定位与有无判别才是主瓶颈，提示前端定位器优化比单纯微调分割头收益更大。
- **Q3：答辩时建议采用哪组正式基线？**  
  **答**：采用**双层透明基线**——① **全自动对比基线**：CHASE_DB1 用 `C-EXP-001`（`0.1552`）及局部裁块 `2×2`（`0.1596`）；OCTA-500 FAZ 主基线用零提示 `004A`（`0.0000`）+ 自适应自动框 `005`（`0.8554`）；Ultrasound 用启发式粗框 `C-EXP-003`（`0.1463`）+ 学习框 `C-EXP-011`（`0.5836`，注明监督定位器）；② **理想定位参考（单列不参与全自动排名）**：CHASE_DB1 `Oracle 1×1`（`0.1686`）/ `3×3`（`0.1741`）、OCTA-500 `Oracle 0%`（`0.9007`）、Ultrasound `Oracle`（`0.9241`）。

---

## 12. 可复现命令与图表产物

- 本地一致性、CHASE_DB1 与 Ultrasound 复核：`python tools/run_medsam_prompt_comparison_local.py`
- 疆算 PPU OCTA-500 补充分析：`/root/cv-work-sam-octa/code/run_ppu.sh python3 /root/cv-work-sam-octa/code/eval_octa500_prompt_supplement.py`
- 统一表格与 6 张答辩级统计图生成：`python tools/generate_prompt_comparison_report.py`
- 轻量统计表与 16:9 PNG/SVG 图表目录：`outputs/ppusam/prompt_comparison/` 与 `outputs/ppusam/prompt_comparison/figures/`
"""

    DOC_OUT.write_text(md, encoding="utf-8")
    print(f"REPORT_AND_FIGURES_GENERATED -> {DOC_OUT}", flush=True)


if __name__ == "__main__":
    main()
