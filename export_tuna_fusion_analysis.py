# -*- coding: utf-8 -*-
"""Unified TUnA TRIAGE diagnostic exporter.

The key rule is val-only fitting and test-only evaluation. This script fixes or
loads a split manifest, exports branch-level val/test predictions from one
checkpoint, and then runs the diagnostic tables from those prediction files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

from tuna_diagnostics_utils import (
    build_splits,
    build_tuna_cfg,
    dataset_fingerprint,
    full_metrics,
    infer_tuna_predictions,
    load_model_for_tuna,
    make_loader,
    pair_label,
    read_pred,
    save_split_manifest,
    split_label_counts,
    subset_indices,
    write_tsv,
    best_threshold,
)
from train_triage import TriagePairDataset


def default_fourpack_dir() -> str:
    linux = Path(".../pair_data/TUnA_Intra0/fourpack")
    if linux.exists():
        return str(linux)
    return str(Path(__file__).resolve().parent / "pair_data" / "TUnA_Intra0" / "fourpack")


def split_report(base: TriagePairDataset, splits) -> pd.DataFrame:
    rows = []
    for name in ("train", "val", "test"):
        idx = subset_indices(splits[name])
        pos, neg = split_label_counts(base, idx)
        rows.append({"split": name, "n": len(idx), "positive": pos, "negative": neg, "positive_rate": pos / max(1, len(idx))})
    return pd.DataFrame(rows)


def saturation_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": str(df["split"].iloc[0]) if len(df) and "split" in df else "",
                "n": len(df),
                "p_triage_min": df["p_triage"].min(),
                "p_triage_mean": df["p_triage"].mean(),
                "p_triage_max": df["p_triage"].max(),
                "p_pair_raw_min": df["p_pair_raw"].min(),
                "p_pair_raw_mean": df["p_pair_raw"].mean(),
                "p_pair_raw_max": df["p_pair_raw"].max(),
                "logit_triage_min": df["logit_triage"].min(),
                "logit_triage_mean": df["logit_triage"].mean(),
                "logit_triage_max": df["logit_triage"].max(),
                "logit_pair_raw_min": df["logit_pair_raw"].min(),
                "logit_pair_raw_mean": df["logit_pair_raw"].mean(),
                "logit_pair_raw_max": df["logit_pair_raw"].max(),
                "p_triage_gt_0p9_rate": float((df["p_triage"] > 0.9).mean()),
                "p_triage_gt_0p99_rate": float((df["p_triage"] > 0.99).mean()),
                "p_pair_raw_gt_0p99_rate": float((df["p_pair_raw"] > 0.99).mean()),
                "logit_triage_abs_gt_10_rate": float((df["logit_triage"].abs() > 10).mean()),
                "logit_pair_abs_gt_10_rate": float((df["logit_pair_raw"].abs() > 10).mean()),
            }
        ]
    )


def run_script(script: str, *args: str) -> None:
    root = Path(__file__).resolve().parent
    script_path = root / script
    if not script_path.exists():
        script_path = root / "analysis" / script
    cmd = [sys.executable, str(script_path), *args]
    print("[run] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified TUnA benchmark/fusion/calibration/gate diagnostics.")
    ap.add_argument("--checkpoint", default=".../triage_runs/tuna_from_engineering/triage_tuna_pair_finetuned.pt")
    ap.add_argument("--pair-fourpack-dir", default=default_fourpack_dir())
    ap.add_argument("--pair-esm-dir", default="")
    ap.add_argument("--out-dir", default="triage_if_extra/tuna_fusion_analysis")
    ap.add_argument("--split-mode", choices=["group", "random", "protein_disjoint", "protein_component"], default="protein_component")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-file", default="")
    ap.add_argument("--save-split-file", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--expected-auc", type=float, default=0.735)
    ap.add_argument("--expected-auprc", type=float, default=0.742)
    ap.add_argument("--expected-mcc", type=float, default=0.413)
    ap.add_argument("--warn-tol", type=float, default=0.03)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.save_split_file and not args.split_file:
        args.save_split_file = str(out_dir / f"tuna_split_seed{args.seed}_{args.split_mode}.json")

    cfg = build_tuna_cfg(args)
    base = TriagePairDataset(cfg)
    splits = build_splits(base, cfg, args.seed, args.split_mode, split_file=args.split_file, save_split_file=args.save_split_file)
    split_file = args.split_file or args.save_split_file
    split_stats = split_report(base, splits)
    write_tsv(split_stats, str(out_dir / "tuna_split_summary.tsv"))
    with open(out_dir / "tuna_dataset_fingerprint.json", "w", encoding="utf-8") as f:
        json.dump(dataset_fingerprint(base, cfg.pair_fourpack_dir), f, ensure_ascii=False, indent=2)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model_for_tuna(cfg, args.checkpoint, device)

    # First pass: score validation with an initial 0.5 threshold, then fit the threshold on validation p_triage.
    val_tmp = infer_tuna_predictions(model, make_loader(splits["val"], cfg), device, "val", 0.5)
    threshold_auto, val_metrics = best_threshold(val_tmp["p_triage"], val_tmp["label"], objective="mcc")
    val_df = infer_tuna_predictions(model, make_loader(splits["val"], cfg), device, "val", threshold_auto)
    test_df = infer_tuna_predictions(model, make_loader(splits["test"], cfg), device, "test", threshold_auto)

    val_pred = out_dir / "tuna_val_fusion_predictions.tsv"
    test_pred = out_dir / "tuna_test_fusion_predictions.tsv"
    write_tsv(val_df, str(val_pred))
    write_tsv(test_df, str(test_pred))
    write_tsv(pd.DataFrame([{"score": "triage_gated", "fit_split": "val", "threshold_auto": threshold_auto, **val_metrics}]), str(out_dir / "tuna_val_auto_threshold.tsv"))

    triage_test = full_metrics(test_df["p_triage"], test_df["label"], threshold_auto)
    triage_05 = full_metrics(test_df["p_triage"], test_df["label"], 0.5)
    write_tsv(
        pd.DataFrame(
            [
                {"score": "triage_gated", "threshold_source": "val_auto", **triage_test},
                {"score": "triage_gated", "threshold_source": "0.5", **triage_05},
            ]
        ),
        str(out_dir / "tuna_benchmark_metrics.tsv"),
    )
    write_tsv(pd.concat([saturation_diagnostics(val_df), saturation_diagnostics(test_df)], ignore_index=True), str(out_dir / "tuna_probability_saturation.tsv"))

    fusion_dir = out_dir / "fusion_baseline"
    cal_dir = out_dir / "calibration"
    gate_dir = out_dir / "gate_profile"
    risk_dir = out_dir / "risk_coverage_optional"
    run_script("analysis_tuna_fusion_baseline.py", "--val-pred", str(val_pred), "--test-pred", str(test_pred), "--out-dir", str(fusion_dir))
    run_script("analysis_tuna_calibration.py", "--val-pred", str(val_pred), "--test-pred", str(test_pred), "--out-dir", str(cal_dir))
    run_script("analysis_tuna_gate_profile.py", "--test-pred", str(test_pred), "--threshold-source", "auto", "--out-dir", str(gate_dir))
    run_script("analysis_tuna_risk_coverage.py", "--test-pred", str(test_pred), "--out-dir", str(risk_dir))

    auc_ok = abs(float(triage_test["AUC"]) - args.expected_auc) <= args.warn_tol
    auprc_ok = abs(float(triage_test["AUPRC"]) - args.expected_auprc) <= args.warn_tol
    mcc_ok = abs(float(triage_test["MCC"]) - args.expected_mcc) <= args.warn_tol
    if not (auc_ok and auprc_ok and mcc_ok):
        print("[WARN] current diagnostic run does not match expected benchmark; check checkpoint/split/data config.", flush=True)

    cal_summary = pd.read_csv(cal_dir / "tuna_calibration_summary.tsv", sep="\t")
    gate_summary = pd.read_csv(gate_dir / "tuna_gate_summary.tsv", sep="\t")
    risk_rec = pd.read_csv(risk_dir / "tuna_risk_coverage_recommendation.tsv", sep="\t")
    with open(out_dir / "diagnostics_report.txt", "w", encoding="utf-8") as f:
        f.write("TRIAGE-PPI TUnA diagnostics report\n")
        f.write(f"checkpoint: {args.checkpoint}\n")
        f.write(f"split_file: {split_file}\n")
        f.write(f"pair_fourpack_dir: {cfg.pair_fourpack_dir}\n")
        f.write(f"pair_esm_dir: {cfg.pair_esm_dir}\n")
        f.write(f"split_mode: {args.split_mode}\nseed: {args.seed}\n")
        f.write("\nsplit summary:\n")
        f.write(split_stats.to_string(index=False) + "\n")
        f.write("\ntriage_gated benchmark metrics (test, val-auto threshold):\n")
        f.write(pd.DataFrame([triage_test]).to_string(index=False) + "\n")
        f.write(f"\nexpected benchmark match: AUC={auc_ok} AUPRC={auprc_ok} MCC={mcc_ok}\n")
        f.write("\ncalibration summary:\n")
        f.write(cal_summary.to_string(index=False) + "\n")
        f.write("\ngate summary:\n")
        f.write(gate_summary.to_string(index=False) + "\n")
        f.write("\nrisk-coverage recommendation:\n")
        f.write(risk_rec.to_string(index=False) + "\n")
        f.write("\nprobability saturation diagnostics:\n")
        f.write(pd.read_csv(out_dir / "tuna_probability_saturation.tsv", sep="\t").to_string(index=False) + "\n")

    print(f"[done] diagnostics written to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
