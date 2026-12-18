"""Validation thresholds and within-support interventions for Bernett pair runs."""
import math

import numpy as np
import torch

from bernett_data import require


def curve(scores, truth, threshold=None):
    # Sort equal scores as a unit. AUROC uses half credit for ties. AUPRC = average precision.
    p, y = np.asarray(scores, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    require(p.ndim == 1 and p.shape == y.shape and np.isfinite(p).all() and
            ((p >= 0) & (p <= 1)).all() and set(y) == {0., 1.}, "Invalid predictions or labels")
    order = np.argsort(-p, kind="mergesort")
    end = np.r_[np.flatnonzero(np.diff(p[order])), len(y)-1]
    tp = np.cumsum(y[order])[end]
    fp = (end+1) - tp
    pos, neg = tp[-1], fp[-1]
    area = np.sum(np.diff(np.r_[0., fp]) * (tp + np.r_[0., tp[:-1]]) / 2) / (pos * neg)
    ap = np.sum(np.diff(np.r_[0., tp]) * tp / (tp + fp)) / pos
    if threshold is None:  # Only the validation call may optimize a threshold.
        thresholds = np.r_[p[order][end], 0.5]
        tp = np.r_[tp, y[p >= 0.5].sum()]
        fp = np.r_[fp, (1-y[p >= 0.5]).sum()]
        den = np.sqrt((tp+fp)*pos*neg*(pos+neg-tp-fp))
        mcc = np.divide(tp*neg-fp*pos, den, out=np.zeros_like(tp), where=den > 0)
        # Descending scores, with 0.5 last: retain the first tied maximum.
        threshold = float(thresholds[np.argmax(mcc)])
    pred = p >= threshold
    tp = float(y[pred].sum())
    fp = float(pred.sum()-tp)
    tn, fn = neg - fp, pos - tp
    den = math.sqrt((tp+fp)*pos*neg*(tn+fn))
    recall, spec = tp/pos, tn/neg
    return dict(AUC=float(area), AUPRC=float(ap), Balanced_ACC=float((recall+spec)/2),
                Precision=tp/(tp+fp) if tp+fp else 0., Recall=float(recall), Specificity=float(spec),
                F1=float(2*tp/(2*tp+fp+fn)), MCC=float((tp*tn-fp*fn)/den) if den else 0.,
                ACC=float((tp+tn)/len(p)), threshold=threshold, n=len(y),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn))



def support_masks(out, rng):
    """Top-M logits are already sorted. Draw without replacement within each pair."""
    valid = out["topm_valid"]
    n = valid.sum(1, keepdim=True)
    require((n >= 2).all(), "A support perturbation requires at least two valid residue pairs")
    count = ((n + 2) // 5).clamp_min(1)
    rank = valid.long().cumsum(1)
    high = valid & (rank <= count)
    low = valid & (rank > n - count)
    if isinstance(rng, np.random.RandomState):
        # One MT19937 permutation per pair in input order, independent of batch size.
        require(valid.shape[1] == 64 and valid.all(), "Permutation protocol requires 64 valid pairs")
        selected = np.stack([rng.permutation(64)[:13] for _ in range(len(valid))])
        sample = torch.zeros_like(valid).scatter_(1, torch.as_tensor(
            selected, dtype=torch.long, device=valid.device), True)
    else:
        random_scores = torch.rand(valid.shape, generator=rng).to(valid.device)
        order = random_scores.masked_fill(~valid, 2.0).argsort(dim=1)
        sample = valid & (order.argsort(dim=1) < count)
    return {"delete_high": valid & ~high, "delete_low": valid & ~low,
            "delete_random": valid & ~sample, "retain_high": high, "retain_random": sample}


def repool(model, out, keep, gate_mode):
    """Recompute L2 only. No backfilling or changes to the L1 and L3 branches."""
    require(gate_mode in ("fixed", "recompute"), "Specify the gate policy")
    require(not model.training, "Support interventions require eval mode")
    valid = out["topm_valid"]
    require(keep.shape == valid.shape and keep.dtype == torch.bool and
            not (keep & ~valid).any() and keep.any(1).all(), "Invalid retained support")
    logits = out["topm_interface_logits"].masked_fill(~keep, -torch.inf)
    weights = torch.softmax(logits, 1)
    z2 = model.interface_vec((out["topm_features"] * weights.unsqueeze(-1)).sum(1))
    l2 = model.interface_logit(z2).squeeze(-1)
    if gate_mode == "recompute":
        z = torch.cat((out["z_res"], z2, out["z_pair"]), dim=-1)
        gates = torch.softmax(model.gate(z), dim=1)
    else:
        gates = torch.stack([out["fusion_weights"][key]
                             for key in ("g_res", "g_interface", "g_pair")], dim=1)
    scores = torch.stack((out["logit_res"], l2, out["logit_pair_raw"]), dim=1)
    return torch.sigmoid((gates * scores).sum(1))
