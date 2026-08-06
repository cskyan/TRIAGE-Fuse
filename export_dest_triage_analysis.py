# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from triage_config import dest_triage_config
from triage_model import TRIAGEPPIModel, project_interface_to_residue
from train_triage import (
    DestTriagePairDataset,
    batch_to_device,
    binary_metrics,
    binary_metrics_best_threshold,
    collate_pad,
    forward_batch,
    load_resume,
)


DEFAULT_CHECKPOINT = ".../triage_runs/dest_triage_from_engineering/triage_dest_triage.pt"
DEFAULT_OUT_DIR = ".../triage_if_extra/dest_triage_analysis"


def read_manifest(root: Path) -> Dict[str, Dict[str, str]]:
    path = root / "dest_manifest.tsv"
    meta: Dict[str, Dict[str, str]] = {}
    if not path.exists():
        return meta
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pid = str(row.get("pid", "")).strip()
            if pid:
                meta[pid] = row
    return meta


def gate_entropy(g_res: float, g_interface: float, g_pair: float) -> float:
    vals = [max(float(x), 1e-12) for x in (g_res, g_interface, g_pair)]
    return float(-sum(x * math.log(x) for x in vals))


def infer_chain_id(raw_id: str, pid: str) -> str:
    for value in (raw_id, pid):
        text = str(value or "").strip()
        if "_" in text:
            tail = text.rsplit("_", 1)[-1]
            if 1 <= len(tail) <= 8:
                return tail
        compact = text.rsplit("_", 1)[-1]
        if len(compact) > 4 and compact[:4].isalnum() and compact[4:].isalpha():
            return compact[4:]
    return ""


def write_tsv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@torch.no_grad()
def collect_split(
    model: TRIAGEPPIModel,
    loader: DataLoader,
    device: torch.device,
    manifest: Dict[str, Dict[str, str]],
    split: str,
    threshold: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict], List[Dict]]:
    model.eval()
    probs: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    residue_rows: List[Dict] = []
    pair_rows: List[Dict] = []

    for step, batch in enumerate(loader, start=1):
        batch_dev = batch_to_device(batch, device)
        out = forward_batch(model, batch_dev)
        p_res = out["p_res_A"].detach().cpu()
        y_res = batch_dev["y_res_A"].detach().cpu()
        mask = batch_dev["maskA"].detach().cpu().bool()
        proj_A, _ = project_interface_to_residue(out["S_interface"], batch_dev["maskA"], batch_dev["maskB"])
        proj_A = proj_A.detach().cpu()
        g_res = out["fusion_weights"]["g_res"].detach().cpu()
        g_interface = out["fusion_weights"]["g_interface"].detach().cpu()
        g_pair = out["fusion_weights"]["g_pair"].detach().cpu()
        p_triage = out["p_triage"].detach().cpu()
        p_pair = out["p_pair_raw"].detach().cpu()
        p_reliability = out["evidence_reliability"].detach().cpu()

        for b, pid in enumerate(batch["protein_A"]):
            pid = str(pid)
            partner = str(batch["protein_B"][b])
            pair_id = str(batch["complex"][b])
            m = mask[b]
            p = p_res[b][m].float()
            y = y_res[b][m].float()
            proj = proj_A[b][m].float()
            probs.append(p)
            labels.append(y)
            meta = manifest.get(pid, {})
            chain_id = meta.get("chain_id", "") or infer_chain_id(meta.get("raw_id", ""), pid)
            gr = float(g_res[b])
            gi = float(g_interface[b])
            gp = float(g_pair[b])
            ent = gate_entropy(gr, gi, gp)
            pair_rows.append(
                {
                    "split": split,
                    "pair_id": pair_id,
                    "protein_id": pid,
                    "partner_id": partner,
                    "dataset": meta.get("dataset", ""),
                    "pdb_id": meta.get("pdb_id", ""),
                    "raw_id": meta.get("raw_id", ""),
                    "chain_id": chain_id,
                    "n_residues": int(p.numel()),
                    "n_positive_residues": int(y.sum().item()),
                    "p_triage_pair": f"{float(p_triage[b]):.8g}",
                    "p_pair_raw": f"{float(p_pair[b]):.8g}",
                    "g_res": f"{gr:.8g}",
                    "g_interface": f"{gi:.8g}",
                    "g_pair": f"{gp:.8g}",
                    "gate_entropy": f"{ent:.8g}",
                    "evidence_reliability": f"{float(p_reliability[b]):.8g}",
                    "mean_p_residue": f"{float(p.mean()) if p.numel() else 0.0:.8g}",
                    "mean_interface_projected": f"{float(proj.mean()) if proj.numel() else 0.0:.8g}",
                }
            )
            for i in range(p.numel()):
                pred = "" if threshold is None else int(float(p[i]) >= float(threshold))
                residue_rows.append(
                    {
                        "split": split,
                        "sample_id": pid,
                        "pair_id": pair_id,
                        "protein_id": pid,
                        "partner_id": partner,
                        "residue_index": int(i + 1),
                        "dataset": meta.get("dataset", ""),
                        "pdb_id": meta.get("pdb_id", ""),
                        "raw_id": meta.get("raw_id", ""),
                        "chain_id": chain_id,
                        "label": int(float(y[i]) > 0.5),
                        "p_residue": f"{float(p[i]):.8g}",
                        "p_interface_projected": f"{float(proj[i]):.8g}",
                        "pred": pred,
                        "threshold": "" if threshold is None else f"{float(threshold):.8g}",
                        "p_triage_pair": f"{float(p_triage[b]):.8g}",
                        "g_res": f"{gr:.8g}",
                        "g_interface": f"{gi:.8g}",
                        "g_pair": f"{gp:.8g}",
                        "gate_entropy": f"{ent:.8g}",
                        "evidence_reliability": f"{float(p_reliability[b]):.8g}",
                    }
                )
        if step % 25 == 0:
            print(f"[export] split={split} step={step}/{len(loader)}", flush=True)

    if probs:
        return torch.cat(probs), torch.cat(labels), residue_rows, pair_rows
    return torch.empty(0), torch.empty(0), residue_rows, pair_rows


def summary_row(method: str, metrics: Dict[str, float], split: str, threshold_source: str) -> Dict[str, str]:
    return {
        "Method": method,
        "split": split,
        "threshold_source": threshold_source,
        "threshold": f"{float(metrics.get('thr', 0.5)):.8g}",
        "ACC": f"{metrics['acc']:.6f}",
        "Precision": f"{metrics['precision']:.6f}",
        "Recall": f"{metrics['recall']:.6f}",
        "F1": f"{metrics['f1']:.6f}",
        "AUROC": f"{metrics['auroc']:.6f}",
        "AUPRC": f"{metrics['auprc']:.6f}",
        "MCC": f"{metrics['mcc']:.6f}",
        "residue_ACC": f"{metrics['acc']:.6f}",
        "residue_Precision": f"{metrics['precision']:.6f}",
        "residue_Recall": f"{metrics['recall']:.6f}",
        "residue_F1": f"{metrics['f1']:.6f}",
        "residue_AUROC": f"{metrics['auroc']:.6f}",
        "residue_AUPRC": f"{metrics['auprc']:.6f}",
        "residue_MCC": f"{metrics['mcc']:.6f}",
    }


def aggregate_gate(rows: List[Dict]) -> List[Dict]:
    if not rows:
        return []
    vals = {k: np.array([float(r[k]) for r in rows], dtype=float) for k in ("g_res", "g_interface", "g_pair", "gate_entropy", "evidence_reliability")}
    out = {
        "n_pairs": len(rows),
        "mean_g_res": f"{vals['g_res'].mean():.8g}",
        "mean_g_interface": f"{vals['g_interface'].mean():.8g}",
        "mean_g_pair": f"{vals['g_pair'].mean():.8g}",
        "mean_gate_entropy": f"{vals['gate_entropy'].mean():.8g}",
        "max_gate_gt_0.9_rate": f"{np.mean(np.maximum.reduce([vals['g_res'], vals['g_interface'], vals['g_pair']]) > 0.9):.8g}",
        "mean_evidence_reliability": f"{vals['evidence_reliability'].mean():.8g}",
    }
    return [out]


def aggregate_outcomes(residue_rows: List[Dict]) -> List[Dict]:
    groups: Dict[str, List[Dict]] = {}
    for r in residue_rows:
        if r["pred"] == "":
            continue
        y = int(r["label"])
        p = int(r["pred"])
        name = "TP" if y == 1 and p == 1 else "TN" if y == 0 and p == 0 else "FP" if y == 0 and p == 1 else "FN"
        groups.setdefault(name, []).append(r)
    rows = []
    for name in ("TP", "TN", "FP", "FN"):
        cur = groups.get(name, [])
        if not cur:
            rows.append({"outcome": name, "n_residues": 0})
            continue
        rows.append(
            {
                "outcome": name,
                "n_residues": len(cur),
                "mean_p_residue": f"{np.mean([float(r['p_residue']) for r in cur]):.8g}",
                "mean_p_interface_projected": f"{np.mean([float(r['p_interface_projected']) for r in cur]):.8g}",
                "mean_g_res": f"{np.mean([float(r['g_res']) for r in cur]):.8g}",
                "mean_g_interface": f"{np.mean([float(r['g_interface']) for r in cur]):.8g}",
                "mean_g_pair": f"{np.mean([float(r['g_pair']) for r in cur]):.8g}",
                "mean_gate_entropy": f"{np.mean([float(r['gate_entropy']) for r in cur]):.8g}",
                "mean_evidence_reliability": f"{np.mean([float(r['evidence_reliability']) for r in cur]):.8g}",
            }
        )
    return rows


def summarize_by_dataset(residue_rows: List[Dict]) -> List[Dict]:
    groups: Dict[str, List[Dict]] = {}
    for row in residue_rows:
        groups.setdefault(row.get("dataset", "") or "unknown", []).append(row)
    rows: List[Dict] = []
    for dataset in sorted(groups):
        cur = groups[dataset]
        prob = torch.tensor([float(r["p_residue"]) for r in cur], dtype=torch.float32)
        y = torch.tensor([float(r["label"]) for r in cur], dtype=torch.float32)
        thr_vals = [float(r["threshold"]) for r in cur if r.get("threshold", "")]
        thr = thr_vals[0] if thr_vals else 0.5
        m = binary_metrics(prob, y, thr=thr)
        m["thr"] = thr
        row = summary_row("TRIAGE-PPI tri-fusion", m, f"test:{dataset}", "validation_auto_mcc")
        row["dataset"] = dataset
        row["n_chains"] = str(len({r["sample_id"] for r in cur}))
        row["n_residues"] = str(len(cur))
        row["positive_rate"] = f"{float(y.mean()) if y.numel() else 0.0:.8g}"
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Dest tri-fusion residue predictions and plot-ready summaries.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dest-root", default="")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    cfg = dest_triage_config()
    if args.dest_root:
        cfg.dest_root = args.dest_root
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(cfg.dest_root)
    out_dir = Path(args.out_dir)
    manifest = read_manifest(root)

    val_ds = DestTriagePairDataset(cfg, str(root), "val", esm_dir=cfg.dest_esm_dir)
    test_ds = DestTriagePairDataset(cfg, str(root), "test", esm_dir=cfg.dest_esm_dir)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad, num_workers=args.num_workers)

    model = TRIAGEPPIModel(cfg).to(device)
    load_resume(model, args.checkpoint, device)

    print("[export] collecting validation predictions", flush=True)
    val_prob, val_y, val_rows, val_pair_rows = collect_split(model, val_loader, device, manifest, "val", threshold=None)
    val_best = binary_metrics_best_threshold(val_prob, val_y, beta=float(getattr(cfg, "l1_threshold_beta", 1.0)), mode=str(getattr(cfg, "l1_threshold_mode", "auto_mcc")))
    thr = float(val_best["thr"])
    print(f"[export] val threshold={thr:.6f} val_MCC={val_best['mcc']:.4f}", flush=True)

    print("[export] collecting test predictions", flush=True)
    test_prob, test_y, test_rows, test_pair_rows = collect_split(model, test_loader, device, manifest, "test", threshold=thr)
    test_metrics = binary_metrics(test_prob, test_y, thr=thr)
    test_metrics["thr"] = thr

    # Refill validation rows with the chosen validation threshold for easy plotting.
    val_rows = []
    _, _, val_rows, _ = collect_split(model, val_loader, device, manifest, "val", threshold=thr)

    pred_fields = [
        "split",
        "sample_id",
        "pair_id",
        "protein_id",
        "partner_id",
        "residue_index",
        "dataset",
        "pdb_id",
        "raw_id",
        "chain_id",
        "label",
        "p_residue",
        "p_interface_projected",
        "pred",
        "threshold",
        "p_triage_pair",
        "g_res",
        "g_interface",
        "g_pair",
        "gate_entropy",
        "evidence_reliability",
    ]
    pair_fields = [
        "split",
        "pair_id",
        "protein_id",
        "partner_id",
        "dataset",
        "pdb_id",
        "raw_id",
        "chain_id",
        "n_residues",
        "n_positive_residues",
        "p_triage_pair",
        "p_pair_raw",
        "g_res",
        "g_interface",
        "g_pair",
        "gate_entropy",
        "evidence_reliability",
        "mean_p_residue",
        "mean_interface_projected",
    ]
    summary_fields = [
        "Method",
        "split",
        "threshold_source",
        "threshold",
        "ACC",
        "Precision",
        "Recall",
        "F1",
        "AUROC",
        "AUPRC",
        "MCC",
        "residue_ACC",
        "residue_Precision",
        "residue_Recall",
        "residue_F1",
        "residue_AUROC",
        "residue_AUPRC",
        "residue_MCC",
    ]

    write_tsv(out_dir / "dest_val_residue_predictions.tsv", val_rows, pred_fields)
    write_tsv(out_dir / "dest_test_residue_predictions.tsv", test_rows, pred_fields)
    write_tsv(out_dir / "dest_val_pair_gate_predictions.tsv", val_pair_rows, pair_fields)
    write_tsv(out_dir / "dest_test_pair_gate_predictions.tsv", test_pair_rows, pair_fields)
    write_tsv(out_dir / "dest_triage_metrics_summary.tsv", [summary_row("TRIAGE-PPI tri-fusion", test_metrics, "test", "validation_auto_mcc")], summary_fields)
    by_dataset_rows = summarize_by_dataset(test_rows)
    by_dataset_fields = ["dataset", "n_chains", "n_residues", "positive_rate"] + summary_fields
    write_tsv(out_dir / "dest_triage_metrics_by_dataset.tsv", by_dataset_rows, by_dataset_fields)
    write_tsv(out_dir / "dest_triage_gate_summary.tsv", aggregate_gate(test_pair_rows), list(aggregate_gate(test_pair_rows)[0].keys()) if test_pair_rows else ["n_pairs"])
    outcome_rows = aggregate_outcomes(test_rows)
    outcome_fields = ["outcome", "n_residues", "mean_p_residue", "mean_p_interface_projected", "mean_g_res", "mean_g_interface", "mean_g_pair", "mean_gate_entropy", "mean_evidence_reliability"]
    write_tsv(out_dir / "dest_triage_outcome_gate_profile.tsv", outcome_rows, outcome_fields)

    print(
        "[export] test "
        f"ACC={test_metrics['acc']:.4f} Precision={test_metrics['precision']:.4f} "
        f"Recall={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} "
        f"AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} MCC={test_metrics['mcc']:.4f}",
        flush=True,
    )
    print(f"[export] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
