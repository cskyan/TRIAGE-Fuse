"""Trace one pair on CPU using generated features and untrained weights."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bernett import config
from bernett_analysis import repool, support_masks
from triage_model import TRIAGEPPIModel


def chain(length):
    # Same column layout as PairData: ESM-2, PSSM, SS8, unused RSA.
    x = torch.zeros(1, length, 1309)
    x[:, :, :1300] = torch.randn(1, length, 1300)
    x[:, :, 1300:1308].scatter_(2, torch.randint(8, (1, length, 1)), 1.)
    return x, torch.ones(1, length, dtype=torch.bool)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = TRIAGEPPIModel(config("full", 1)).eval()
    a, ma = chain(20)
    b, mb = chain(24)
    out = model(resA=a, resB=b, maskA=ma, maskB=mb, return_support=True)

    print("CPU demo: generated inputs, untrained weights. Not a benchmark result.")
    for side in ("A", "B"):
        positions = out[f"topk_res_{side}_idx"][0, :3] + 1
        print(f"L1 chain {side}, first three ranked residues (1-based):", positions.tolist())
    i, j = (out["topm_interface_idx"][0, 0] + 1).tolist()
    print(f"L2 first pair: A{i}-B{j}, pooling weight: {out['topm_weights'][0, 0]:.6f}")

    logits = torch.stack([out[k] for k in ("logit_res", "logit_interface", "logit_pair_raw")])
    gates = torch.stack([out["fusion_weights"][k] for k in ("g_res", "g_interface", "g_pair")])
    contributions = gates * logits
    torch.testing.assert_close(gates.sum(0), torch.ones_like(out["p_triage"]))
    torch.testing.assert_close(contributions.sum(0).sigmoid(), out["p_triage"])
    print("Level     logit      gate     gate x logit")
    for k in range(3):
        print(f"L{k+1}    {logits[k, 0]:9.5f} {gates[k, 0]:9.5f} {contributions[k, 0]:14.5f}")
    print(f"Fused probability: {out['p_triage'].item():.6f}")

    # Use identical retained pairs in the two gate settings.
    masks = support_masks(out, np.random.RandomState(42))
    print("L2 intervention    kept    fixed gate    recomputed gate")
    for name, keep in {"unchanged": out["topm_valid"], **masks}.items():
        fixed = repool(model, out, keep, "fixed")
        updated = repool(model, out, keep, "recompute")
        if name == "unchanged":
            torch.testing.assert_close(fixed, out["p_triage"])
            torch.testing.assert_close(updated, out["p_triage"])
        print(f"{name:17s} {keep.sum().item():5d} {fixed.item():13.6f} {updated.item():18.6f}")


if __name__ == "__main__":
    main()
