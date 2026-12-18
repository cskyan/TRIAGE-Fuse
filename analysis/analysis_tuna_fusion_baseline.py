# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuna_diagnostics_utils import (
    add_basic_scores,
    apply_logistic_stacking,
    apply_static_weights,
    best_threshold,
    fit_logistic_stacking,
    fit_static_weights,
    full_metrics,
    read_pred,
    write_tsv,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pair-level fusion baseline analysis from fixed val/test predictions.")
    ap.add_argument("--val-pred", required=True)
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--out-dir", default="outputs/tuna_fusion_diagnostics")
    ap.add_argument("--objective", choices=["mcc", "balanced_acc"], default="mcc")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    print("[fusion-baseline] loading prediction tables", flush=True)
    val = add_basic_scores(read_pred(args.val_pred, "Intra0"))
    test = add_basic_scores(read_pred(args.test_pred, "Intra2"))
    print(f"[fusion-baseline] loaded val={len(val)} test={len(test)}", flush=True)

    print("[fusion-baseline] fitting static-weight fusion on val", flush=True)
    static = fit_static_weights(val, objective=args.objective)
    print(f"[fusion-baseline] static weights={static}", flush=True)
    print("[fusion-baseline] fitting logistic stacking on val", flush=True)
    logistic = fit_logistic_stacking(val)
    print(
        "[fusion-baseline] logistic coef="
        f"({logistic['coef_res']:.4f},{logistic['coef_interface']:.4f},{logistic['coef_pair']:.4f}) "
        f"intercept={logistic['intercept']:.4f}",
        flush=True,
    )
    val["static_weight_fusion"] = apply_static_weights(val, static)
    test["static_weight_fusion"] = apply_static_weights(test, static)
    val["logistic_stacking"] = apply_logistic_stacking(val, logistic)
    test["logistic_stacking"] = apply_logistic_stacking(test, logistic)

    strategies = {
        "pair_only": "p_pair_raw",
        "mean_prob_fusion": "mean_prob_fusion",
        "mean_logit_fusion": "mean_logit_fusion",
        "static_weight_fusion": "static_weight_fusion",
        "logistic_stacking": "logistic_stacking",
        "triage_gated": "p_triage",
    }

    threshold_rows = []
    summary_rows = []
    for name, col in strategies.items():
        print(f"[fusion-baseline] scoring {name}", flush=True)
        thr, val_best = best_threshold(val[col], val["label"], objective=args.objective)
        m05 = full_metrics(test[col], test["label"], 0.5)
        mbest = full_metrics(test[col], test["label"], thr)
        threshold_rows.append({"strategy": name, "threshold_0p5": 0.5, "val_best_threshold": thr, **{f"val_{k}": v for k, v in val_best.items()}})
        row = {"strategy": name}
        row.update({f"test_0p5_{k}": v for k, v in m05.items()})
        row.update({f"test_valbest_{k}": v for k, v in mbest.items()})
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    triage_mcc = float(summary.loc[summary["strategy"] == "triage_gated", "test_valbest_MCC"].iloc[0])
    summary["delta_MCC_vs_TRIAGE"] = summary["test_valbest_MCC"] - triage_mcc

    pred_out = test[["pair_id", "protein_A", "protein_B", "label"]].copy()
    for name, col in strategies.items():
        pred_out[name] = test[col]

    params = pd.DataFrame(
        [
            {"kind": "static_weight", **static},
            {"kind": "logistic_stacking", **logistic},
        ]
    )

    write_tsv(summary, str(out_dir / "tuna_fusion_baseline_summary.tsv"))
    write_tsv(pd.DataFrame(threshold_rows), str(out_dir / "tuna_fusion_baseline_thresholds.tsv"))
    write_tsv(pred_out, str(out_dir / "tuna_fusion_baseline_predictions.tsv"))
    write_tsv(params, str(out_dir / "tuna_fusion_baseline_fit_params.tsv"))
    print(f"[fusion-baseline] wrote outputs to {out_dir}", flush=True)

    triage_auc = float(summary.loc[summary["strategy"] == "triage_gated", "test_valbest_AUC"].iloc[0])
    triage_auprc = float(summary.loc[summary["strategy"] == "triage_gated", "test_valbest_AUPRC"].iloc[0])
    print(f"[triage] AUC={triage_auc:.4f} AUPRC={triage_auprc:.4f} MCC={triage_mcc:.4f}", flush=True)
    better = summary[(summary["strategy"] != "triage_gated") & (summary["test_valbest_MCC"] > triage_mcc + 1e-6)]
    if len(better):
        print("[WARN] one or more fusion baselines exceed TRIAGE gated MCC; do not claim TRIAGE is best without qualification.", flush=True)
        print(better[["strategy", "test_valbest_MCC", "delta_MCC_vs_TRIAGE"]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
