# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuna_diagnostics_utils import (
    add_basic_scores,
    apply_logistic_stacking,
    apply_static_weights,
    best_threshold,
    brier_score,
    ece_bins,
    fit_logistic_stacking,
    fit_static_weights,
    fit_temperature_from_val,
    full_metrics,
    nll_score,
    read_pred,
    write_tsv,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pair-level calibration analysis with val-fitted calibration only.")
    ap.add_argument("--val-pred", required=True)
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--out-dir", default="outputs/tuna_calibration")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    print("[calibration] loading prediction tables", flush=True)
    val = add_basic_scores(read_pred(args.val_pred, "Intra0"))
    test = add_basic_scores(read_pred(args.test_pred, "Intra2"))
    print(f"[calibration] loaded val={len(val)} test={len(test)}", flush=True)
    print("[calibration] fitting static-weight fusion on val", flush=True)
    static = fit_static_weights(val)
    print(f"[calibration] static weights={static}", flush=True)
    print("[calibration] fitting logistic stacking on val", flush=True)
    logistic = fit_logistic_stacking(val)
    print(
        "[calibration] logistic coef="
        f"({logistic['coef_res']:.4f},{logistic['coef_interface']:.4f},{logistic['coef_pair']:.4f}) "
        f"intercept={logistic['intercept']:.4f}",
        flush=True,
    )
    val["static_weight_fusion"] = apply_static_weights(val, static)
    test["static_weight_fusion"] = apply_static_weights(test, static)
    val["logistic_stacking"] = apply_logistic_stacking(val, logistic)
    test["logistic_stacking"] = apply_logistic_stacking(test, logistic)
    print("[calibration] fitting temperature on val", flush=True)
    temp, boundary = fit_temperature_from_val(val["logit_triage"], val["label"])
    print(f"[calibration] temperature={temp:.6f} boundary={int(boundary)}", flush=True)
    test["triage_temperature"] = torch.sigmoid(torch.tensor(test["logit_triage"].astype(float).to_numpy(), dtype=torch.float32) / temp).numpy()
    val["triage_temperature"] = torch.sigmoid(torch.tensor(val["logit_triage"].astype(float).to_numpy(), dtype=torch.float32) / temp).numpy()

    scores = {
        "pair_only": "p_pair_raw",
        "mean_prob_fusion": "mean_prob_fusion",
        "mean_logit_fusion": "mean_logit_fusion",
        "static_weight_fusion": "static_weight_fusion",
        "logistic_stacking": "logistic_stacking",
        "triage_gated": "p_triage",
        "triage_temperature": "triage_temperature",
    }

    summary_rows = []
    bin_parts = []
    for name, col in scores.items():
        print(f"[calibration] scoring {name}", flush=True)
        thr, _ = best_threshold(val[col], val["label"], objective="mcc")
        m05 = full_metrics(test[col], test["label"], 0.5)
        mbest = full_metrics(test[col], test["label"], thr)
        ece, mce, bins = ece_bins(test[col], test["label"], n_bins=10)
        bins.insert(0, "score", name)
        bin_parts.append(bins)
        summary_rows.append(
            {
                "score": name,
                "AUC": mbest["AUC"],
                "AUPRC": mbest["AUPRC"],
                "Brier": brier_score(test[col], test["label"]),
                "ECE": ece,
                "MCE": mce,
                "NLL": nll_score(test[col], test["label"]),
                "ACC_0p5": m05["ACC"],
                "MCC_0p5": m05["MCC"],
                "F1_0p5": m05["F1"],
                "best_val_threshold": thr,
                "ACC_best_val_threshold": mbest["ACC"],
                "MCC_best_val_threshold": mbest["MCC"],
                "F1_best_val_threshold": mbest["F1"],
            }
        )

    write_tsv(pd.DataFrame(summary_rows), str(out_dir / "tuna_calibration_summary.tsv"))
    write_tsv(pd.concat(bin_parts, ignore_index=True), str(out_dir / "tuna_calibration_bins.tsv"))
    write_tsv(pd.DataFrame([{"temperature": temp, "fit_split": "val", "temperature_at_search_boundary": int(boundary)}]), str(out_dir / "tuna_temperature_from_val.tsv"))
    print(f"[calibration] wrote outputs to {out_dir}", flush=True)
    if boundary:
        print("[WARN] temperature optimum is at the search boundary; logits may be heavily saturated or range may still be insufficient.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
