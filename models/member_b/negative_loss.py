"""Online hard negative mining on patches sourced from mask-negative frames."""
import math
import torch
from torch.nn import functional as F

def weighted_segmentation(heads, target, labels, head_weights, cfg):
    # The label is computed before cropping. A background crop from a positive
    # frame is treated normally, even if there are no target pixels in this crop.
    if len(labels)!=target.shape[0] or any(x not in (0.,1.) for x in labels):
        raise ValueError('Expected one presence label per frame')
    indices = [i for i,y in enumerate(labels) if y==0.]
    weights = target.new_tensor([cfg['negative_weight'] if y==0. else 1. for y in labels])
    weights = weights / weights.sum()
    terms = []
    for logits in heads:
        probs = logits.sigmoid()
        overlap = (probs*target).sum(dim=(1,2,3))
        mass = (probs+target).sum(dim=(1,2,3))
        dice = 1 - (2*overlap+1)/(mass+1)
        bce = F.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(dim=(1,2,3))
        terms.append(((bce+dice)*weights).sum())
    seg = sum(w*l for w,l in zip(head_weights,terms,strict=True))
    if not indices:
        return seg, seg.new_zeros(()), 0
    primary = heads[0].index_select(0,torch.tensor(indices,dtype=torch.long,device=target.device)).flatten(1)
    # For label zero, BCE(logit, 0) = softplus(logit) and increases with logit.
    pixels = max(1,math.ceil(primary.shape[1]*cfg['hard_pixel_fraction']))
    hardest = primary.topk(pixels,dim=1,sorted=False).values
    per_patch = F.softplus(hardest).mean(dim=1)
    keep = max(1,math.ceil(len(indices)*cfg['hard_patch_fraction']))
    hard = per_patch.topk(keep,sorted=False).values.mean()
    return seg,hard,keep
