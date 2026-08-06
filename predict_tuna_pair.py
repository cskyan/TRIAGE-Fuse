#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the TUnA pair checkpoint on the deterministic TRIAGE split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from triage_config import current_data_config
from triage_model import TRIAGEPPIModel
from train_triage import (
    STAGE_CKPT,
    TriagePairDataset,
    batch_to_device,
    binary_metrics,
    collate_pad,
    dataset_group_keys,
    forward_batch,
    load_resume,
    split_dataset_train_val_test,
)


def subset_indices(ds) -> List[int]:
    if isinstance(ds, Subset):
        return [int(i) for i in ds.indices]
    return list(range(len(ds)))


def subset_uids(base: TriagePairDataset, ds) -> Set[str]:
    out: Set[str] = set()
    for idx in subset_indices(ds):
        r = base.rows.iloc[int(idx)]
        out.add(str(r[base.a_col]))
        out.add(str(r[base.b_col]))
    return out


def label_rate(base: TriagePairDataset, ds) -> Tuple[int, int, float]:
    pos = 0
    n = 0
    for idx in subset_indices(ds):
        r = base.rows.iloc[int(idx)]
        pair_id = str(r[base.pair_col]) if base.pair_col else f"{r[base.a_col]}__{r[base.b_col]}"
        y = float(r[base.y_col]) if base.y_col else float(pair_id in base.positive_pair_ids)
        pos += int(y >= 0.5)
        n += 1
    return pos, n - pos, pos / max(1, n)


def infer(model, loader, device) -> pd.DataFrame:
    rows = []
    probs = []
    labels = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            pair_ids = list(batch["pair_id"])
            protein_a = list(batch["protein_A"])
            protein_b = list(batch["protein_B"])
            batch = batch_to_device(batch, device)
            out = forward_batch(model, batch)
            p = out["p_triage"].detach().cpu().float()
            y = batch["y_pair"].detach().cpu().float()
            probs.append(p)
            labels.append(y)
            for pid, a, b, prob, lab in zip(pair_ids, protein_a, protein_b, p.tolist(), y.tolist()):
                rows.append({
                    "pair_id": pid,
                    "protein_A": a,
                    "protein_B": b,
                    "label": int(lab >= 0.5),
                    "prob": float(prob),
                    "pred_0p5": int(prob >= 0.5),
                })
    if probs:
        metrics = binary_metrics(torch.cat(probs), torch.cat(labels), thr=0.5)
    else:
        metrics = {"auprc": 0.0, "auroc": 0.0, "mcc": 0.0, "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return pd.DataFrame(rows), metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--split-mode", choices=["random", "group", "protein_pair", "protein_component"], default="protein_component")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    cfg = current_data_config()
    cfg.batch_size = int(args.batch_size)
    cfg.num_workers = int(args.num_workers)
    base = TriagePairDataset(cfg)
    train_ds, val_ds, test_ds = split_dataset_train_val_test(base, cfg, args.seed + 29, args.split_mode)

    train_uids = subset_uids(base, train_ds)
    val_uids = subset_uids(base, val_ds)
    test_uids = subset_uids(base, test_ds)
    print(f"[split] mode={args.split_mode} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        pos, neg, pr = label_rate(base, ds)
        print(f"[labels] {name} pos={pos} neg={neg} pos_rate={pr:.4f}")
    print(f"[leak-check] train_val_uid_overlap={len(train_uids & val_uids)}")
    print(f"[leak-check] train_test_uid_overlap={len(train_uids & test_uids)}")
    print(f"[leak-check] val_test_uid_overlap={len(val_uids & test_uids)}")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TRIAGEPPIModel(cfg).to(device)
    ckpt = args.checkpoint or str(Path(cfg.run_dir) / "tuna_from_engineering" / STAGE_CKPT["tuna_pair_finetune"])
    load_resume(model, ckpt, device)

    loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_pad, num_workers=cfg.num_workers)
    pred, metrics = infer(model, loader, device)
    out_path = Path(args.out or (Path(cfg.run_dir) / "tuna_pair_test_predictions.tsv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_path, sep="\t", index=False)
    print(
        "[eval/test] "
        f"ACC={metrics['acc']:.4f} Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
        f"F1={metrics['f1']:.4f} MCC={metrics['mcc']:.4f} AUC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f}"
    )
    if len(pred):
        print(
            f"[prob] min={pred['prob'].min():.6f} mean={pred['prob'].mean():.6f} "
            f"max={pred['prob'].max():.6f} pred_pos_rate={(pred['prob'] >= 0.5).mean():.4f}"
        )
    print(f"[predictions] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
