#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict TRIAGE-PPI input validation for staged TUnA_Intra0 pair data.

This script checks the exact files consumed by ``TriagePairDataset`` before the
training config is pointed at the staged copy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_PREPARED = Path("data/TUnA_Intra0/prepared")
AA20 = list("ARNDCQEGHILKMFPSTWYV")
SS8 = set("HGIEBTSC")


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] == 1:
        return pd.read_csv(path, sep=r"\s+", engine="python")
    return df


def first_col(df: pd.DataFrame, names: Sequence[str], default: Optional[str] = None) -> Optional[str]:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return default


def parse_fasta(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    cur = None
    seq: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    out[cur] = "".join(seq)
                cur = line[1:].split()[0]
                seq = []
            else:
                seq.append("".join(ch for ch in line.upper() if ch.isalpha()))
        if cur is not None:
            out[cur] = "".join(seq)
    return out


def uid_col(df: pd.DataFrame) -> str:
    return first_col(df, ["uid", "chain_uid", "protein", "protein_id", "id"], df.columns[0]) or df.columns[0]


def pssm_cols(df: pd.DataFrame) -> List[str]:
    cols = [c for c in AA20 if c in df.columns]
    if len(cols) == 20:
        return cols
    ucol = uid_col(df)
    skip = {str(ucol).lower(), "idx", "pos", "aa", "residue", "res"}
    cols = []
    for c in df.columns:
        if str(c).lower() in skip:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().sum() > 0:
            cols.append(c)
    return cols[:20]


def dssp_schema(df: pd.DataFrame) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    lower = {str(c).lower(): c for c in df.columns}
    uid = lower.get("chain_uid") or lower.get("uid") or lower.get("protein") or lower.get("protein_id") or df.columns[0]
    ss = lower.get("ss") or lower.get("sec") or lower.get("secondary_structure")
    rsa = lower.get("rsa") or lower.get("rasa") or lower.get("rel_asa")
    asa = lower.get("asa") or lower.get("acc") or lower.get("solvent_accessibility")
    return uid, ss, rsa, asa


def rate(x: int, n: int) -> float:
    return float(x) / float(n) if n else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=str(DEFAULT_PREPARED))
    ap.add_argument("--require-coords", action="store_true")
    ap.add_argument("--min-rsa-nonzero-rate", type=float, default=0.95)
    ap.add_argument("--min-pssm-nonzero-rate", type=float, default=0.95)
    ap.add_argument("--write-json", default="")
    args = ap.parse_args()

    prepared = Path(args.prepared)
    fourpack = prepared / "fourpack"
    required = {
        "fasta": fourpack / "tuna.seq.fasta",
        "pssm": fourpack / "tuna.all.pssm.tsv",
        "dssp": fourpack / "tuna.all.dssp.tsv",
        "shapes": fourpack / "tuna.shapes.tsv",
        "labels": fourpack / "tuna.labels.tsv",
    }
    report = {"prepared": str(prepared), "checks": {}, "errors": []}

    for key, path in required.items():
        ok = path.exists() and path.stat().st_size > 0
        report["checks"][f"has_{key}"] = bool(ok)
        if not ok:
            report["errors"].append(f"missing or empty {key}: {path}")
    if report["errors"]:
        print_report(report)
        return 2

    seq = parse_fasta(required["fasta"])
    shapes = read_table(required["shapes"])
    a_col = first_col(shapes, ["A_uid", "protein_A", "uidA", "a", "protA"])
    b_col = first_col(shapes, ["B_uid", "protein_B", "uidB", "b", "protB"])
    pair_col = first_col(shapes, ["pair_id", "id", "pair"], shapes.columns[0])
    if not a_col or not b_col:
        report["errors"].append(f"cannot find A/B uid columns in {required['shapes']}")
        print_report(report)
        return 2
    expected_uids = set(shapes[a_col].astype(str)) | set(shapes[b_col].astype(str))
    report["checks"].update({
        "n_shapes": int(len(shapes)),
        "n_expected_uid": int(len(expected_uids)),
        "n_seq_uid": int(len(seq)),
        "seq_uid_rate": rate(len(expected_uids & set(seq)), len(expected_uids)),
        "pair_col": str(pair_col),
        "A_col": str(a_col),
        "B_col": str(b_col),
    })

    pssm = read_table(required["pssm"])
    p_uid = uid_col(pssm)
    p_cols = pssm_cols(pssm)
    if len(p_cols) != 20:
        report["errors"].append(f"PSSM does not have 20 numeric columns: {required['pssm']}")
    p_uids = set(pssm[p_uid].astype(str))
    p_len_ok = 0
    p_nonzero_ok = 0
    pssm_by_uid = pssm.groupby(p_uid, sort=False)
    for uid in expected_uids:
        if uid not in pssm_by_uid.groups or uid not in seq:
            continue
        sub = pssm_by_uid.get_group(uid)
        vals = sub[p_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        p_len_ok += int(vals.shape[0] == len(seq[uid]))
        p_nonzero_ok += int(float(np.mean(np.abs(vals) > 1e-8)) > 0.01)
    report["checks"].update({
        "n_pssm_uid": int(len(p_uids)),
        "pssm_uid_rate": rate(len(expected_uids & p_uids), len(expected_uids)),
        "pssm_len_match_rate": rate(p_len_ok, len(expected_uids)),
        "pssm_nonzero_uid_rate": rate(p_nonzero_ok, len(expected_uids)),
    })

    dssp = read_table(required["dssp"])
    d_uid, ss_col, rsa_col, asa_col = dssp_schema(dssp)
    if not ss_col:
        report["errors"].append(f"DSSP missing SS column: {required['dssp']}")
    if not rsa_col:
        report["errors"].append(f"DSSP missing RSA column: {required['dssp']}")
    d_uids = set(dssp[d_uid].astype(str))
    d_len_ok = 0
    ss_ok = 0
    rsa_nonzero_ok = 0
    dssp_by_uid = dssp.groupby(d_uid, sort=False)
    for uid in expected_uids:
        if uid not in dssp_by_uid.groups or uid not in seq:
            continue
        sub = dssp_by_uid.get_group(uid)
        d_len_ok += int(len(sub) == len(seq[uid]))
        if ss_col:
            ss = sub[ss_col].astype(str).str.strip().str.upper()
            ss_ok += int(float(ss.isin(SS8).mean()) >= 0.95)
        if rsa_col:
            rsa = pd.to_numeric(sub[rsa_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            rsa_nonzero_ok += int(float(np.mean(np.abs(rsa) > 1e-8)) > 0.01)
    report["checks"].update({
        "n_dssp_uid": int(len(d_uids)),
        "dssp_uid_rate": rate(len(expected_uids & d_uids), len(expected_uids)),
        "dssp_len_match_rate": rate(d_len_ok, len(expected_uids)),
        "dssp_ss_valid_uid_rate": rate(ss_ok, len(expected_uids)),
        "dssp_rsa_nonzero_uid_rate": rate(rsa_nonzero_ok, len(expected_uids)),
        "dssp_has_asa_col": bool(asa_col),
    })

    shape_pairs = set(shapes[pair_col].astype(str)) if pair_col else set()
    labels = read_table(required["labels"])
    l_pair = first_col(labels, ["pair_id", "id", "pair"], labels.columns[0])
    l_label = first_col(labels, ["label", "y_pair", "target", "interaction", "class"])
    label_pairs = set(labels[l_pair].astype(str)) if l_pair else set()
    label_values = pd.to_numeric(labels[l_label], errors="coerce") if l_label else pd.Series(dtype=float)
    report["checks"].update({
        "n_labels": int(len(labels)),
        "label_pair_coverage": rate(len(label_pairs & shape_pairs), len(shape_pairs)),
        "label_extra_pairs": int(len(label_pairs - shape_pairs)),
        "label_binary_rate": float(label_values.isin([0.0, 1.0]).mean()) if len(label_values) else 0.0,
        "label_positive": int((label_values == 1.0).sum()),
        "label_negative": int((label_values == 0.0).sum()),
    })
    contacts_path = fourpack / "tuna.contacts.tsv"
    if contacts_path.exists():
        contacts = read_table(contacts_path)
        c_pair = first_col(contacts, ["pair_id", "id", "pair"], contacts.columns[0])
        contact_pairs = set(contacts[c_pair].astype(str)) if c_pair else set()
        report["checks"].update({
            "n_contacts_optional": int(len(contacts)),
            "contact_shape_coverage_optional": rate(len(contact_pairs & shape_pairs), len(shape_pairs)),
        })

    coords_dir = prepared / "coords"
    coord_files = list(coords_dir.glob("*.npy")) if coords_dir.exists() else []
    coord_uids = {p.stem for p in coord_files}
    report["checks"].update({
        "coords_dir_exists": bool(coords_dir.exists()),
        "n_coord_uid": int(len(coord_uids)),
        "coord_uid_rate": rate(len(expected_uids & coord_uids), len(expected_uids)),
        "coords_required": bool(args.require_coords),
    })
    if args.require_coords and expected_uids - coord_uids:
        report["errors"].append("coords are required but not complete")

    required_rates = {
        "seq_uid_rate": 1.0,
        "pssm_uid_rate": 1.0,
        "pssm_len_match_rate": 1.0,
        "dssp_uid_rate": 1.0,
        "dssp_len_match_rate": 1.0,
        "dssp_ss_valid_uid_rate": 1.0,
        "label_pair_coverage": 1.0,
        "label_binary_rate": 1.0,
    }
    for key, min_value in required_rates.items():
        value = float(report["checks"].get(key, 0.0))
        if value + 1e-12 < min_value:
            report["errors"].append(f"{key}={value:.6f} < {min_value:.6f}")
    if int(report["checks"].get("label_extra_pairs", 0)) != 0:
        report["errors"].append("tuna.labels.tsv contains pair_ids absent from tuna.shapes.tsv")
    if float(report["checks"].get("pssm_nonzero_uid_rate", 0.0)) < args.min_pssm_nonzero_rate:
        report["errors"].append("PSSM has too many near-zero UIDs")
    if float(report["checks"].get("dssp_rsa_nonzero_uid_rate", 0.0)) < args.min_rsa_nonzero_rate:
        report["errors"].append("DSSP RSA is not sufficiently repaired/nonzero")

    if args.write_json:
        out = Path(args.write_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    return 0 if not report["errors"] else 1


def print_report(report: dict) -> None:
    print("[TUnA-model-check] prepared=", report.get("prepared"), sep="")
    for key in sorted(report.get("checks", {})):
        print(f"[TUnA-model-check] {key}={report['checks'][key]}")
    if report.get("errors"):
        print("[TUnA-model-check] status=FAIL")
        for err in report["errors"]:
            print(f"[TUnA-model-check][error] {err}")
    else:
        print("[TUnA-model-check] status=PASS")


if __name__ == "__main__":
    raise SystemExit(main())
