# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuna_diagnostics_utils import full_metrics, read_pred, write_tsv


def main() -> int:
    ap = argparse.ArgumentParser(description="Risk-coverage analysis of pair predictions.")
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--out-dir", default="outputs/tuna_risk_coverage")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    df = read_pred(args.test_pred)
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    sorters = {
        "triage_confidence": (df["p_triage"] - 0.5).abs() + 0.5,
        "pair_confidence": (df["p_pair_raw"] - 0.5).abs() + 0.5,
        "evidence_reliability": df["evidence_reliability"],
    }
    rows = []
    warnings = []
    for method, values in sorters.items():
        ranked = df.assign(_score=values).sort_values("_score", ascending=False).reset_index(drop=True)
        method_rows = []
        for cov in coverages:
            n = max(1, int(round(len(ranked) * cov)))
            sub = ranked.iloc[:n]
            m = full_metrics(sub["p_triage" if method != "pair_confidence" else "p_pair_raw"], sub["label"], 0.5)
            row = {
                "method": method,
                "coverage": cov,
                "n": n,
                "pos_rate": sub["label"].mean(),
                "pred_pos_rate": float((sub["p_triage"] >= 0.5).mean()),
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

