# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.analysis_tuna_strong_fusion_controls import (
    BRANCH_LOGITS,
    GATE_COLUMNS,
    best_threshold,
    full_metrics,
    read_pred,
    sigmoid,
    write_tsv,
)


SETTINGS = {
    "original_T-MEB": None,
    "mask_L1_residue": 0,
    "mask_L2_interface": 1,
    "mask_L3_pair": 2,
    "uniform_gates": "uniform",
}


def masked_score(frame: pd.DataFrame, setting) -> np.ndarray:
    if setting is None:
        return frame["p_triage"].to_numpy(dtype=float)

    logits = frame[BRANCH_LOGITS].to_numpy(dtype=float)
    if setting == "uniform":
        gates = np.full_like(logits, 1.0 / logits.shape[1])
    else:
        gates = frame[GATE_COLUMNS].to_numpy(dtype=float, copy=True)
        gates[:, int(setting)] = 0.0
        gates = gates / np.maximum(gates.sum(axis=1, keepdims=True), 1e-12)
    return sigmoid(np.sum(gates * logits, axis=1))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validation-fitted branch-masking sanity check for fixed branch predictions."
    )
    parser.add_argument("--val-pred", required=True)
    parser.add_argument("--test-pred", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    val = read_pred(args.val_pred, "Intra0")
    test = read_pred(args.test_pred, "Intra2")
    required = set(BRANCH_LOGITS + GATE_COLUMNS + ["p_triage", "label"])
    for name, frame in (("val", val), ("test", test)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise KeyError(f"{name} prediction table is missing: {missing}")

    rows = []
    threshold_rows = []
    predictions = test[["pair_id", "protein_A", "protein_B", "label"]].copy()
    original_mcc = None
    for name, setting in SETTINGS.items():
        val_score = masked_score(val, setting)
        test_score = masked_score(test, setting)
        threshold, val_metrics = best_threshold(val_score, val["label"])
        test_metrics = full_metrics(test_score, test["label"], threshold)
        if original_mcc is None:
            original_mcc = float(test_metrics["MCC"])
        rows.append(
            {
                "setting": name,
                **test_metrics,
                "delta_MCC_vs_original": float(test_metrics["MCC"]) - original_mcc,
            }
        )
        threshold_rows.append(
            {
                "setting": name,
                "threshold_source": "validation_MCC",
                "val_best_threshold": threshold,
                "val_MCC": val_metrics["MCC"],
                "val_AUC": val_metrics["AUC"],
                "val_AUPRC": val_metrics["AUPRC"],
            }
        )
        predictions[name] = test_score

    out_dir = Path(args.out_dir)
    write_tsv(pd.DataFrame(rows), out_dir / "tuna_branch_masking_summary.tsv")
    write_tsv(pd.DataFrame(threshold_rows), out_dir / "tuna_branch_masking_thresholds.tsv")
    write_tsv(predictions, out_dir / "tuna_branch_masking_predictions.tsv")

    summary = pd.DataFrame(rows)
    print(
        summary[
            ["setting", "AUC", "AUPRC", "MCC", "delta_MCC_vs_original"]
        ].to_string(index=False),
        flush=True,
    )
    print(f"[wrote] {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
