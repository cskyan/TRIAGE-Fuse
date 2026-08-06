# -*- coding: utf-8 -*-
"""Export TUnA case-study source data for a compact TRIAGE-PPI Fig. 7.

This script uses the final TUnA test prediction table only for case selection,
then reloads the same checkpoint and forwards the selected pairs to export
traceable residue-level and interface-level evidence.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from tuna_diagnostics_utils import build_tuna_cfg, load_model_for_tuna
from train_triage import TriagePairDataset, batch_to_device, collate_pad, forward_batch


DEFAULT_CHECKPOINT = ".../triage_runs/tuna_from_engineering/triage_tuna_pair_finetuned.pt"
DEFAULT_PRED = "triage_if_extra/tuna_fusion_analysis/tuna_test_fusion_predictions.tsv"
DEFAULT_OUT = "triage_if_extra/tuna_case_study"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(x)))


def outcome(label: int, pred: int) -> str:
    if label == 1 and pred == 1:
        return "TP"
    if label == 0 and pred == 0:
        return "TN"
    if label == 0 and pred == 1:
        return "FP"
    return "FN"


def rank01(s: pd.Series, ascending: bool = True) -> pd.Series:
    if len(s) <= 1:
        return pd.Series([1.0] * len(s), index=s.index)
    return (s.rank(method="average", ascending=ascending) - 1.0) / max(1.0, len(s) - 1.0)


def numeric_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    numeric = [
        "label",
        "pred_auto",
        "p_triage",
        "p_pair_raw",
        "p_res",
        "p_interface",
        "logit_triage",
        "logit_pair_raw",
        "logit_res",
        "logit_interface",
        "g_res",
        "g_interface",
        "g_pair",
        "gate_entropy",
        "evidence_reliability",
        "threshold_auto",
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = df["label"].fillna(0).astype(int)
    df["pred_auto"] = df["pred_auto"].fillna((df["p_triage"] >= df["threshold_auto"]).astype(int)).astype(int)
    df["outcome_auto"] = [outcome(int(y), int(p)) for y, p in zip(df["label"], df["pred_auto"])]
    df["local_gate"] = df["g_res"] + df["g_interface"]
    df["delta_triage_vs_pair"] = df["p_triage"] - df["p_pair_raw"]
    return df


def add_report_rows(rows: List[Dict], cand: pd.DataFrame, case_id: str, case_type: str, reason: str, selected_pair_id: str, score_col: str) -> None:
    if cand.empty:
        return
    cand = cand.sort_values(score_col, ascending=False).reset_index(drop=True)
    for i, r in cand.iterrows():
        rows.append(
            {
                "case_id": case_id if str(r["pair_id"]) == selected_pair_id else "",
                "case_type": case_type,
                "pair_id": r["pair_id"],
                "protein_A": r["protein_A"],
                "protein_B": r["protein_B"],
                "label": int(r["label"]),
                "pred_auto": int(r["pred_auto"]),
                "pred_outcome": r["outcome_auto"],
                "p_pair_raw": float(r["p_pair_raw"]),
                "p_triage": float(r["p_triage"]),
                "delta_triage_vs_pair": float(r["delta_triage_vs_pair"]),
                "p_res": float(r["p_res"]),
                "p_interface": float(r["p_interface"]),
                "g_res": float(r["g_res"]),
                "g_interface": float(r["g_interface"]),
                "g_pair": float(r["g_pair"]),
                "gate_entropy": float(r["gate_entropy"]),
                "evidence_reliability": float(r["evidence_reliability"]),
                "selection_score": float(r[score_col]),
                "rank_within_case_type": int(i + 1),
                "selected": int(str(r["pair_id"]) == selected_pair_id),
                "selection_reason": reason,
            }
        )


def select_cases(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    pos = df[df["label"] == 1]
    pos_p80 = float(pos["p_triage"].quantile(0.80))
    rel_median = float(df["evidence_reliability"].median())
    ent_median = float(df["gate_entropy"].median())
    pair_pos_pred_median = float(df[(df["label"] == 1) & (df["pred_auto"] == 1)]["p_pair_raw"].median())

    c1 = df[
        (df["label"] == 1)
        & (df["pred_auto"] == 1)
        & (df["p_triage"] >= pos_p80)
        & (df["evidence_reliability"] >= rel_median)
        & (df["local_gate"] >= 0.55)
    ].copy()
    c1["selection_score"] = (
        rank01(c1["p_triage"], ascending=True)
        + rank01(c1["evidence_reliability"], ascending=True)
        + rank01(c1["local_gate"], ascending=True)
        - 0.25 * rank01(c1["gate_entropy"], ascending=True)
    )
    c1 = c1.sort_values("selection_score", ascending=False)

    c2 = df[
        (df["label"] == 1)
        & (df["pred_auto"] == 1)
        & (df["p_pair_raw"] < pair_pos_pred_median)
        & (df["delta_triage_vs_pair"] > 0.05)
        & (df["local_gate"] >= 0.60)
    ].copy()
    c2["selection_score"] = (
        1.5 * rank01(c2["delta_triage_vs_pair"], ascending=True)
        + rank01(c2["local_gate"], ascending=True)
        + 0.5 * rank01(c2["p_triage"], ascending=True)
        - 0.5 * rank01(c2["p_pair_raw"], ascending=True)
    )
    c2 = c2.sort_values("selection_score", ascending=False)

    err = df[df["label"] != df["pred_auto"]].copy()
    c3 = err[(err["evidence_reliability"] <= rel_median) | (err["gate_entropy"] >= ent_median)].copy()
    c3["selection_score"] = (
        rank01(c3["gate_entropy"], ascending=True)
        + rank01(-c3["evidence_reliability"], ascending=True)
        + rank01(-abs(c3["p_triage"] - c3["threshold_auto"]), ascending=True)
    )
    c3 = c3.sort_values("selection_score", ascending=False)

    if c1.empty or c2.empty or c3.empty:
        raise RuntimeError(f"case selection failed: c1={len(c1)} c2={len(c2)} c3={len(c3)}")

    selected = pd.DataFrame(
        [
            {"case_id": "case1", "case_type": "coherent_true_positive", **c1.iloc[0].to_dict()},
            {"case_id": "case2", "case_type": "local_evidence_rescue", **c2.iloc[0].to_dict()},
            {"case_id": "case3", "case_type": "low_reliability_error", **c3.iloc[0].to_dict()},
        ]
    )

    report_rows: List[Dict] = []
    add_report_rows(
        report_rows,
        c1.head(50),
        "case1",
        "coherent_true_positive",
        "high-confidence TP with strong local gate contribution",
        str(selected.iloc[0]["pair_id"]),
        "selection_score",
    )
    add_report_rows(
        report_rows,
        c2.head(50),
        "case2",
        "local_evidence_rescue",
        "positive pair rescued by TRIAGE over weak pair-only score",
        str(selected.iloc[1]["pair_id"]),
        "selection_score",
    )
    add_report_rows(
        report_rows,
        c3.head(50),
        "case3",
        "low_reliability_error",
        "misclassified sample with low reliability or high gate entropy",
        str(selected.iloc[2]["pair_id"]),
        "selection_score",
    )
    report = pd.DataFrame(report_rows)
    report.to_csv(out_dir / "case_selection_report.tsv", sep="\t", index=False)
    return selected


def write_caption(out_dir: Path, include_perturbation: bool = False) -> None:
    extra = (
        " Delta-logit bars quantify the change in the fused logit after removing the indicated evidence source."
        if include_perturbation
        else ""
    )
    text = (
        "Fig. 7. Compact case analyses illustrate traceable residue-interface-pair decision routes. "
        "Three representative TUnA test pairs were selected from the final held-out predictions to demonstrate how "
        "TRIAGE-PPI organizes branch-level evidence into an interpretable pair-level decision. Case 1 shows a coherent "
        "true-positive prediction in which high residue-level hotspot evidence, sparse interface support, and the final "
        "fusion gate are mutually consistent. Case 2 shows a local-evidence rescue case, where the pair-only score is weak "
        "but residue- and interface-level evidence increase the final TRIAGE score. Case 3 shows a low-reliability error "
        "case, illustrating how gate entropy and reliability estimates can flag boundary cases and model limitations."
        + extra
    )
    (out_dir / "fig7_caption_draft.txt").write_text(text + "\n", encoding="utf-8")


def selected_subset(base: TriagePairDataset, pair_ids: Iterable[str]) -> Subset:
    wanted = set(str(x) for x in pair_ids)
    hit: Dict[str, int] = {}
    for i in range(len(base)):
        row = base.rows.iloc[i]
        pid = str(row[base.pair_col]) if base.pair_col else f"{row[base.a_col]}__{row[base.b_col]}"
        if pid in wanted:
            hit[pid] = i
    missing = sorted(wanted - set(hit))
    if missing:
        raise KeyError(f"selected pair_ids missing from TUnA dataset: {missing}")
    return Subset(base, [hit[pid] for pid in pair_ids])


def topk_rank_map(idxs: torch.Tensor) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for rank, idx in enumerate(idxs.detach().cpu().view(-1).tolist(), start=1):
        out.setdefault(int(idx), rank)
    return out


@torch.no_grad()
def export_payload(selected: pd.DataFrame, args, out_dir: Path) -> pd.DataFrame:
    cfg = build_tuna_cfg(args)
    base = TriagePairDataset(cfg)
    pair_ids = selected["pair_id"].astype(str).tolist()
    ds = selected_subset(base, pair_ids)
    loader = DataLoader(ds, batch_size=len(pair_ids), shuffle=False, collate_fn=collate_pad, num_workers=0)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model_for_tuna(cfg, args.checkpoint, device)
    model.eval()

    selected_by_pair = {str(r["pair_id"]): r for _, r in selected.iterrows()}
    l1_rows: List[Dict] = []
    l2_rows: List[Dict] = []
    score_rows: List[Dict] = []

    for batch in loader:
        pair_batch = list(batch["pair_id"])
        prot_a = list(batch["protein_A"])
        prot_b = list(batch["protein_B"])
        batch_dev = batch_to_device(batch, device)
        out = forward_batch(model, batch_dev)
        for b, pair_id in enumerate(pair_batch):
            meta = selected_by_pair[str(pair_id)]
            case_id = str(meta["case_id"])
            case_type = str(meta["case_type"])
            mask_a = batch_dev["maskA"][b].detach().cpu().bool()
            mask_b = batch_dev["maskB"][b].detach().cpu().bool()
            p_a = out["p_res_A"][b].detach().cpu()[mask_a].float()
            p_b = out["p_res_B"][b].detach().cpu()[mask_b].float()
            rank_a = topk_rank_map(out["topk_res_A_idx"][b])
            rank_b = topk_rank_map(out["topk_res_B_idx"][b])

            for i, val in enumerate(p_a.tolist()):
                l1_rows.append(
                    {
                        "case_id": case_id,
                        "case_type": case_type,
                        "pair_id": pair_id,
                        "protein": prot_a[b],
                        "chain_role": "A",
                        "residue_index": i + 1,
                        "p_residue": float(val),
                        "is_topk": int(i in rank_a),
                        "topk_rank": rank_a.get(i, ""),
                    }
                )
            for i, val in enumerate(p_b.tolist()):
                l1_rows.append(
                    {
                        "case_id": case_id,
                        "case_type": case_type,
                        "pair_id": pair_id,
                        "protein": prot_b[b],
                        "chain_role": "B",
                        "residue_index": i + 1,
                        "p_residue": float(val),
                        "is_topk": int(i in rank_b),
                        "topk_rank": rank_b.get(i, ""),
                    }
                )

            top_idx = out["topm_interface_idx"][b].detach().cpu()
            top_prob = out["topm_interface_prob"][b].detach().cpu().float()
            top_logit = out["topm_interface_logits"][b].detach().cpu().float()
            for rank in range(top_idx.size(0)):
                ia = int(top_idx[rank, 0])
                ib = int(top_idx[rank, 1])
                if ia >= int(mask_a.sum()) or ib >= int(mask_b.sum()):
                    continue
                l2_rows.append(
                    {
                        "case_id": case_id,
                        "case_type": case_type,
                        "pair_id": pair_id,
                        "protein_A": prot_a[b],
                        "protein_B": prot_b[b],
                        "residue_A_index": ia + 1,
                        "residue_B_index": ib + 1,
                        "interface_prob": float(top_prob[rank]),
                        "interface_logit": float(top_logit[rank]),
                        "rank_topm": rank + 1,
                    }
                )

            gr = float(out["fusion_weights"]["g_res"][b].detach().cpu())
            gi = float(out["fusion_weights"]["g_interface"][b].detach().cpu())
            gp = float(out["fusion_weights"]["g_pair"][b].detach().cpu())
            score_rows.append(
                {
                    "case_id": case_id,
                    "case_type": case_type,
                    "pair_id": pair_id,
                    "protein_A": prot_a[b],
                    "protein_B": prot_b[b],
                    "label": int(meta["label"]),
                    "pred_auto": int(meta["pred_auto"]),
                    "pred_outcome": meta["outcome_auto"],
                    "threshold_auto": float(meta["threshold_auto"]),
                    "p_pair_raw": float(out["p_pair_raw"][b].detach().cpu()),
                    "p_triage": float(out["p_triage"][b].detach().cpu()),
                    "p_res": sigmoid(float(out["logit_res"][b].detach().cpu())),
                    "p_interface": sigmoid(float(out["logit_interface"][b].detach().cpu())),
                    "g_res": gr,
                    "g_interface": gi,
                    "g_pair": gp,
                    "gate_entropy": float(-(gr * math.log(max(gr, 1e-12)) + gi * math.log(max(gi, 1e-12)) + gp * math.log(max(gp, 1e-12)))),
                    "evidence_reliability": float(out["evidence_reliability"][b].detach().cpu()),
                    "delta_triage_vs_pair": float(out["p_triage"][b].detach().cpu() - out["p_pair_raw"][b].detach().cpu()),
                    "n_res_A": int(p_a.numel()),
                    "n_res_B": int(p_b.numel()),
                    "topk_A_count": int(sum(1 for x in rank_a if x < p_a.numel())),
                    "topk_B_count": int(sum(1 for x in rank_b if x < p_b.numel())),
                    "topm_count": int(top_idx.size(0)),
                    "abs_diff_p_triage_vs_prediction_tsv": abs(float(out["p_triage"][b].detach().cpu()) - float(meta["p_triage"])),
                    "abs_diff_p_pair_vs_prediction_tsv": abs(float(out["p_pair_raw"][b].detach().cpu()) - float(meta["p_pair_raw"])),
                }
            )

    l1_df = pd.DataFrame(l1_rows)
    l2_df = pd.DataFrame(l2_rows)
    score_df = pd.DataFrame(score_rows)
    l1_df.to_csv(out_dir / "fig7_l1_hotspot_tracks.tsv", sep="\t", index=False)
    l2_df.to_csv(out_dir / "fig7_l2_topm_support.tsv", sep="\t", index=False)
    score_df.to_csv(out_dir / "tableS_case_summary.tsv", sep="\t", index=False)

    for case_id in score_df["case_id"].tolist():
        l1_df[l1_df["case_id"] == case_id].to_csv(out_dir / f"{case_id}_l1_tracks.tsv", sep="\t", index=False)
        l2_df[l2_df["case_id"] == case_id].to_csv(out_dir / f"{case_id}_l2_topm.tsv", sep="\t", index=False)
    return score_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Select and export TUnA case-study source data for TRIAGE-PPI Fig. 7.")
    parser.add_argument("--pred", default=DEFAULT_PRED)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pair-fourpack-dir", default="")
    parser.add_argument("--pair-esm-dir", default="")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = numeric_predictions(Path(args.pred))
    selected = select_cases(df, out_dir)
    selected.to_csv(out_dir / "selected_cases.tsv", sep="\t", index=False)
    score_df = export_payload(selected, args, out_dir)
    write_caption(out_dir, include_perturbation=False)

    print("[case-study] selected cases:", flush=True)
    print(score_df[["case_id", "case_type", "pair_id", "label", "pred_outcome", "p_pair_raw", "p_triage", "g_res", "g_interface", "g_pair", "evidence_reliability"]].to_string(index=False), flush=True)
    print(f"[case-study] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
