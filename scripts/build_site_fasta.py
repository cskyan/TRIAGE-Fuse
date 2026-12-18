#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build SITE protein FASTA from repaired DSSP residue tables.

The training pipeline needs a FASTA only to precompute ESM embeddings.  SITE
already carries residue-level DSSP features keyed by protein/chain id, so this
script reconstructs one sequence per id from dssp.all.tsv.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd


AA1 = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "C",
    "PYL": "K",
    "MSE": "M",
}


def read_table(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    if first.startswith("#"):
        names = first[1:].strip().split("\t")
        return pd.read_csv(path, sep="\t", comment="#", names=names, low_memory=False)
    return pd.read_csv(path, sep="\t", low_memory=False)


def first_col(df: pd.DataFrame, names: Iterable[str]) -> Optional[str]:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        col = lower.get(name.lower())
        if col is not None:
            return col
    return None


def aa_to_one(value) -> str:
    s = str(value).strip().upper()
    if not s or s in {"NAN", "NONE", "NA", "-"}:
        return "X"
    s = re.sub("[^A-Z]", "", s)
    if len(s) == 1:
        return s if s in AA1 else "X"
    if len(s) == 3:
        return AA3_TO_1.get(s, "X")
    return "X"


def wrap_fasta(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def build_site_fasta(dssp_path: Path, out_fasta: Path, report_path: Optional[Path] = None) -> int:
    if not dssp_path.exists():
        raise FileNotFoundError(f"missing DSSP table: {dssp_path}")

    df = read_table(dssp_path)
    uid_col = first_col(df, ["chain_uid", "uid", "protein", "protein_id", "id"])
    aa_col = first_col(df, ["aa", "residue", "res", "resname", "res_name", "amino_acid"])
    idx_col = first_col(df, ["idx", "pos", "res_idx", "residue_index", "resid", "res_id"])
    if uid_col is None:
        raise ValueError(f"cannot detect uid column in {dssp_path}; columns={list(df.columns)[:20]}")
    if aa_col is None:
        raise ValueError(
            f"cannot detect residue/aa column in {dssp_path}; columns={list(df.columns)[:20]}"
        )

    keep_cols: List[str] = [uid_col, aa_col]
    if idx_col is not None:
        keep_cols.append(idx_col)
    rows = df[keep_cols].copy()
    rows[uid_col] = rows[uid_col].astype(str)
    rows[aa_col] = rows[aa_col].map(aa_to_one)
    if idx_col is not None:
        rows["_order"] = pd.to_numeric(rows[idx_col], errors="coerce")
        rows = rows.sort_values([uid_col, "_order"], kind="mergesort")

    seqs: Dict[str, str] = {}
    report_rows = []
    for uid, group in rows.groupby(uid_col, sort=False):
        seq = "".join(group[aa_col].tolist())
        valid = sum(1 for aa in seq if aa in AA1)
        x_count = seq.count("X")
        if valid == 0:
            continue
        seqs[str(uid)] = seq
        report_rows.append(
            {
                "uid": str(uid),
                "length": len(seq),
                "valid_aa": valid,
                "x_count": x_count,
                "x_rate": x_count / max(len(seq), 1),
            }
        )

    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    with open(out_fasta, "w", encoding="utf-8") as f:
        for uid, seq in seqs.items():
            f.write(f">{uid}\n{wrap_fasta(seq)}\n")

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["uid", "length", "valid_aa", "x_count", "x_rate"], delimiter="\t")
            writer.writeheader()
            writer.writerows(report_rows)

    total_len = sum(len(seq) for seq in seqs.values())
    total_x = sum(seq.count("X") for seq in seqs.values())
    x_rate = total_x / max(total_len, 1)
    print(
        f"[site-fasta] wrote={out_fasta} proteins={len(seqs)} residues={total_len} x_rate={x_rate:.4f}",
        flush=True,
    )
    if report_path is not None:
        print(f"[site-fasta] report={report_path}", flush=True)
    if not seqs:
        raise ValueError("no usable SITE sequences were reconstructed")
    return len(seqs)


def main():
    p = argparse.ArgumentParser(description="Build SITE FASTA from site_global/dssp.all.tsv.")
    p.add_argument("--root", default="data")
    p.add_argument("--dssp", default="")
    p.add_argument("--out", default="")
    p.add_argument("--report", default="")
    args = p.parse_args()

    root = Path(args.root)
    dssp = Path(args.dssp) if args.dssp else root / "site_data" / "site_global" / "dssp.all.tsv"
    out = Path(args.out) if args.out else root / "site_data" / "site_global" / "proteins.fasta"
    report = Path(args.report) if args.report else root / "triage_site_fasta" / "site_fasta_report.tsv"
    build_site_fasta(dssp, out, report)


if __name__ == "__main__":
    main()
