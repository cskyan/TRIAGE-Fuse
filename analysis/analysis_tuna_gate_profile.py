# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuna_diagnostics_utils import full_metrics, gate_entropy, outcome_name, read_pred, saved_cutoff, write_tsv


def bucket_from_quantiles(values: pd.Series) -> pd.Series:
    # Break ties in file order, as in the nested risk-coverage analysis.
    n = round(0.2 * len(values))
    ranks = values.rank(method="first", ascending=False)
    labels = pd.Series("middle60", index=values.index)
    labels[ranks <= n] = "top20"
    labels[ranks > len(values) - n] = "bottom20"
    return labels


def profile(sub: pd.DataFrame, score_col: str, cutoff: float) -> dict:
    m = full_metrics(sub[score_col], sub["label"], cutoff) if len(sub) else {"Balanced_ACC": float("nan"), "MCC": float("nan"), "F1": float("nan")}
    return {
        "n": len(sub),
        "threshold": cutoff,
        "Balanced_ACC": m["Balanced_ACC"],
        "MCC": m["MCC"],
        "F1": m["F1"],
        "mean_g_res": sub["g_res"].mean(),
        "mean_g_interface": sub["g_interface"].mean(),
        "mean_g_pair": sub["g_pair"].mean(),
        "mean_gate_entropy": sub["gate_entropy"].mean(),
        "mean_evidence_reliability": sub["evidence_reliability"].mean(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate and diagnostic score profiles from fixed test predictions.")
    ap.add_argument("--test-pred", required=True)
    ap.add_argument("--threshold-source", choices=["auto", "0.5"], default="auto")
    ap.add_argument("--out-dir", default="outputs/tuna_gate")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    df = read_pred(args.test_pred, "Intra2")
    cutoff = saved_cutoff(df) if args.threshold_source == "auto" else 0.5
    pred_col = "pred_auto" if args.threshold_source == "auto" else "pred_0p5"
    outcome_col = "outcome_auto" if args.threshold_source == "auto" else "outcome_0p5"
    score_col = "p_triage"
    gates = df[["g_res", "g_interface", "g_pair"]]
    df["gate_max"] = gates.max(axis=1)
    df["gate_entropy"] = [gate_entropy(*row) for row in gates.itertuples(index=False, name=None)]
    df[pred_col] = (df[score_col] >= cutoff).astype(int)
    df[outcome_col] = [outcome_name(y, p) for y, p in zip(df["label"], df[pred_col])]

    summary = pd.DataFrame(
        [
            {
                "n": len(df),
                "mean_g_res": df["g_res"].mean(),
                "mean_g_interface": df["g_interface"].mean(),
                "mean_g_pair": df["g_pair"].mean(),
                "std_g_res": df["g_res"].std(),
                "std_g_interface": df["g_interface"].std(),
                "std_g_pair": df["g_pair"].std(),
                "mean_gate_entropy": df["gate_entropy"].mean(),
                "gate_collapse_rate_max_gt_0p9": float((df["gate_max"] > 0.9).mean()),
                "mean_evidence_reliability": df["evidence_reliability"].mean(),
                "threshold_source": args.threshold_source,
                "threshold": cutoff,
                "pred_pos_rate": df[pred_col].mean(),
            }
        ]
    )

    outcome_rows = []
    for outcome in ["TP", "TN", "FP", "FN"]:
        sub = df[df[outcome_col] == outcome]
        row = {"outcome": outcome, "n": len(sub)}
        for col in ["g_res", "g_interface", "g_pair", "gate_entropy", "evidence_reliability", "p_triage", "p_pair_raw"]:
            row[f"mean_{col}"] = sub[col].mean()
        outcome_rows.append(row)

    conf = (df["p_triage"] - 0.5).abs() + 0.5
    reliability = df["evidence_reliability"]
    bucket_rows = []
    for source, values in [("triage_confidence", conf), ("evidence_reliability", reliability)]:
        tmp = df.copy()
        tmp["bucket"] = bucket_from_quantiles(values)
        for bucket in ["top20", "middle60", "bottom20"]:
            sub = tmp[tmp["bucket"] == bucket]
            row = {"source": source, "bucket": bucket}
            row.update(profile(sub, score_col, cutoff))
            bucket_rows.append(row)

    write_tsv(summary, str(out_dir / "tuna_gate_summary.tsv"))
    write_tsv(pd.DataFrame(outcome_rows), str(out_dir / "tuna_outcome_gate_profile.tsv"))
    write_tsv(pd.DataFrame(bucket_rows), str(out_dir / "tuna_confidence_reliability_buckets.tsv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

