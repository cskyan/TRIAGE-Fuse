# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bernett_analysis import curve
from tuna_diagnostics_utils import full_metrics, read_pred, saved_cutoff, write_tsv


def main() -> int:
    ap = argparse.ArgumentParser(description="Risk-coverage analysis of pair predictions.")
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--val-pred", help="Intra0 export from the same evaluation as Intra2")
    ap.add_argument("--threshold-source", choices=["auto", "0.5"], default="auto")
    ap.add_argument("--out-dir", default="outputs/tuna_risk_coverage")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    df = read_pred(args.test_pred, "Intra2")
    fused_cutoff = pair_cutoff = 0.5
    if args.threshold_source == "auto":
        if not args.val_pred:
            ap.error("Provide --val-pred to select the L3 threshold, or explicitly request --threshold-source 0.5")
        val = read_pred(args.val_pred, "Intra0")
        fused_cutoff = saved_cutoff(df)
        if saved_cutoff(val) != fused_cutoff:
            raise ValueError("Validation and test files have different saved thresholds")
        pair_cutoff = curve(val["p_pair_raw"], val["label"])["threshold"]
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    sorters = {
        "triage_confidence": (df["p_triage"] - 0.5).abs() + 0.5,
        "pair_confidence": (df["p_pair_raw"] - 0.5).abs() + 0.5,
        "evidence_reliability": df["evidence_reliability"],
    }
    rows = []
    warnings = []
    for method, values in sorters.items():
        ranked = df.assign(_score=values).sort_values("_score", ascending=False, kind="mergesort").reset_index(drop=True)
        score, cutoff = ("p_pair_raw", pair_cutoff) if method == "pair_confidence" else ("p_triage", fused_cutoff)
        method_rows = []
        for cov in coverages:
            n = max(1, int(round(len(ranked) * cov)))
            sub = ranked.iloc[:n]
            m = full_metrics(sub[score], sub["label"], cutoff)
            row = {
                "method": method,
                "coverage": cov,
                "n": n,
                "pos_rate": sub["label"].mean(),
                "threshold": cutoff,
                "pred_pos_rate": m["pred_pos_rate"],
                "ACC": m["ACC"],
                "Balanced_ACC": m["Balanced_ACC"],
                "MCC": m["MCC"],
                "F1": m["F1"],
                "risk_1_minus_balanced_acc": 1.0 - m["Balanced_ACC"],
            }
            rows.append(row)
            method_rows.append(row)
        risk100 = method_rows[0]["risk_1_minus_balanced_acc"]
        ok = sum(r["risk_1_minus_balanced_acc"] < risk100 for r in method_rows if r["coverage"] in (0.8, 0.6, 0.4)) >= 2
        if not ok:
            warnings.append({"method": method, "recommended_for_main_figure": 0, "warning": "risk-coverage does not support monotonic risk reduction; do not use as main figure."})
            print(f"[WARN] {method}: risk-coverage does not support monotonic risk reduction; do not use as main figure.", flush=True)
        else:
            warnings.append({"method": method, "recommended_for_main_figure": 1, "warning": ""})

    write_tsv(pd.DataFrame(rows), str(out_dir / "tuna_risk_coverage.tsv"))
    write_tsv(pd.DataFrame(warnings), str(out_dir / "tuna_risk_coverage_recommendation.tsv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

