"""Canonical binary segmentation metrics (original image space)."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from .contracts import validate_mask

METRICS = ('dice','iou','precision','recall','hd95')

def _hd95(p: np.ndarray, g: np.ndarray) -> float:
    structure = generate_binary_structure(2, 1)
    p_edge = p & ~binary_erosion(p, structure=structure, border_value=0)
    g_edge = g & ~binary_erosion(g, structure=structure, border_value=0)
    d_pg = distance_transform_edt(~g_edge)[p_edge]
    d_gp = distance_transform_edt(~p_edge)[g_edge]
    return float(max(np.percentile(d_pg,95,method='linear'), np.percentile(d_gp,95,method='linear')))

def evaluate(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    validate_mask(pred_mask)
    validate_mask(gt_mask, pred_mask.shape)
    p, g = pred_mask.astype(bool), gt_mask.astype(bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    gp, pp = tp + fn > 0, tp + fp > 0
    both = gp and pp
    case = 'both_nonempty' if both else 'gt_only' if gp else 'pred_only' if pp else 'both_empty'
    return dict(dice=2*tp/(2*tp+fp+fn) if gp or pp else 1.0,
                iou=tp/(tp+fp+fn) if gp or pp else 1.0,
                precision=tp/(tp+fp) if pp else None,
                recall=tp/(tp+fn) if gp else None,
                hd95=_hd95(p,g) if both else None, hd95_unit='px',
                tp=tp, fp=fp, fn=fn, tn=tn, gt_positive=gp,
                pred_positive=pp, empty_case=case)
