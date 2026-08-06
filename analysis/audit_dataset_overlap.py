# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZJUO]+$", re.I)
UNIPROT_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]|A0A[A-Z0-9]{7})$",
    re.I,
)
PDB_CHAIN_RE = re.compile(r"^([0-9][A-Z0-9]{3})[_:\-]([A-Z0-9])$", re.I)
ID_COLUMNS = {
    "id",
    "uid",
    "accession",
    "uniprot",
    "protein",
    "protein_id",
    "protein_a",
    "protein_b",
    "a_uid",
    "b_uid",
}
SEQUENCE_COLUMNS = {"sequence", "seq", "protein_sequence", "aa_sequence"}
PDB_COLUMNS = {"pdb", "pdb_id", "structure", "structure_id"}
CHAIN_COLUMNS = {"chain", "chain_id", "pdb_chain"}


def clean_token(value) -> str:
    return str(value).strip().strip("\"'").split()[0] if str(value).strip() else ""


def normalize_sequence(value) -> str:
    sequence = re.sub(r"[^A-Za-z]", "", str(value)).upper()
    return sequence if len(sequence) >= 8 and AA_RE.fullmatch(sequence) else ""


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def add_identifier(value, record: Dict[str, Set[str]]) -> None:
    token = clean_token(value)
    if not token:
        return
    upper = token.upper()
    if UNIPROT_RE.fullmatch(upper):
        record["uniprot"].add(upper)
    pdb_match = PDB_CHAIN_RE.fullmatch(upper)
    if pdb_match:
        record["pdb_chain"].add(f"{pdb_match.group(1).upper()}_{pdb_match.group(2).upper()}")
    record["raw_id"].add(token)


def empty_record() -> Dict[str, Set[str]]:
    return {
        "uniprot": set(),
        "pdb_chain": set(),
        "sequence_hash": set(),
        "pair_key": set(),
        "raw_id": set(),
    }


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)


def parse_fasta(path: Path, record: Dict[str, Set[str]]) -> None:
    header = ""
    chunks: List[str] = []

    def flush() -> None:
        if header:
            first = header.split()[0]
            for token in re.split(r"[|,:;]", first):
                add_identifier(token, record)
        sequence = normalize_sequence("".join(chunks))
        if sequence:
            record["sequence_hash"].add(sequence_hash(sequence))

    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                flush()
                header, chunks = line[1:], []
            elif line:
                chunks.append(line)
    flush()


def parse_table(path: Path, record: Dict[str, Set[str]]) -> None:
    separator = "," if path.suffix.lower() == ".csv" else "\t"
    try:
        frame = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    except Exception:
        frame = pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)
    lower = {str(column).strip().lower(): column for column in frame.columns}
    matched = False
    for name, column in lower.items():
        if name in ID_COLUMNS:
            matched = True
            for value in frame[column]:
                add_identifier(value, record)
        if name in SEQUENCE_COLUMNS:
            matched = True
            for value in frame[column]:
                sequence = normalize_sequence(value)
                if sequence:
                    record["sequence_hash"].add(sequence_hash(sequence))
        if name in CHAIN_COLUMNS:
            matched = True
            for value in frame[column]:
                add_identifier(value, record)
    pdb_column = next((lower[name] for name in PDB_COLUMNS if name in lower), None)
    chain_column = next((lower[name] for name in CHAIN_COLUMNS if name in lower), None)
    if pdb_column is not None:
        matched = True
        for index, pdb_value in enumerate(frame[pdb_column]):
            pdb = clean_token(pdb_value).upper()
            if len(pdb) == 4 and pdb[0].isdigit():
                if chain_column is not None:
                    chain = clean_token(frame.iloc[index][chain_column]).upper()
                    if chain:
                        record["pdb_chain"].add(f"{pdb}_{chain}")
                else:
                    record["raw_id"].add(pdb)
    if not matched and len(frame.columns) >= 1:
        for column in frame.columns[: min(3, len(frame.columns))]:
            for value in frame[column]:
                add_identifier(value, record)
        if len(frame.columns) >= 2:
            for value in frame.iloc[:, 1]:
                sequence = normalize_sequence(value)
                if sequence:
                    record["sequence_hash"].add(sequence_hash(sequence))


def parse_text(path: Path, record: Dict[str, Set[str]]) -> None:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline()
    if first.startswith(">"):
        parse_fasta(path, record)
        return
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            fields = re.split(r"[\t,\s]+", text)
            for value in fields[:3]:
                add_identifier(value, record)
            for value in fields[:3]:
                sequence = normalize_sequence(value)
                if sequence:
                    record["sequence_hash"].add(sequence_hash(sequence))


def parse_path(path: Path) -> Dict[str, Set[str]]:
    record = empty_record()
    paths: Iterable[Path]
    if path.is_dir():
        suffixes = {".fa", ".fasta", ".faa", ".tsv", ".csv", ".txt"}
        paths = (item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in suffixes)
    else:
        paths = [path]
    for item in paths:
        suffix = item.suffix.lower()
        if suffix in {".fa", ".fasta", ".faa"}:
            parse_fasta(item, record)
        elif suffix in {".tsv", ".csv"}:
            parse_table(item, record)
        elif suffix == ".txt":
            parse_text(item, record)
    return record


def tuna_split_records(split_manifest: Path, shapes_path: Path, sequence_path: Path | None) -> Dict[str, Dict[str, Set[str]]]:
    with open(split_manifest, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    shapes = pd.read_csv(shapes_path, sep="\t", dtype=str)
    pair_to_proteins = {
        str(row.pair_id): (str(row.A_uid), str(row.B_uid))
        for row in shapes.itertuples(index=False)
    }
    sequence_by_id: Dict[str, str] = {}
    if sequence_path and sequence_path.exists():
        with open(sequence_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) >= 2:
                    sequence = normalize_sequence(fields[1])
                    if sequence:
                        sequence_by_id[fields[0].strip().upper()] = sequence
    records = {}
    for split in ("train", "val", "test"):
        record = empty_record()
        pair_ids = manifest["splits"][split].get("pair_ids", [])
        proteins = set()
        for pair_id in pair_ids:
            if pair_id not in pair_to_proteins:
                continue
            protein_a, protein_b = pair_to_proteins[pair_id]
            proteins.update((protein_a, protein_b))
            record["pair_key"].add("::".join(sorted((protein_a, protein_b))))
        for protein in proteins:
            add_identifier(protein, record)
            sequence = sequence_by_id.get(protein.upper(), "")
            if sequence:
                record["sequence_hash"].add(sequence_hash(sequence))
        records[f"TUnA_{split}"] = record
    return records


def overlap_rows(records: Dict[str, Dict[str, Set[str]]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary, details = [], []
    names = list(records)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            left, right = records[left_name], records[right_name]
            for key in ("uniprot", "pdb_chain", "sequence_hash", "pair_key", "raw_id"):
                common = sorted(left[key] & right[key])
                summary.append(
                    {
                        "dataset_A": left_name,
                        "dataset_B": right_name,
                        "identifier_type": key,
                        "n_A": len(left[key]),
                        "n_B": len(right[key]),
                        "n_overlap": len(common),
                        "fraction_A_overlapped": len(common) / max(1, len(left[key])),
                        "fraction_B_overlapped": len(common) / max(1, len(right[key])),
                    }
                )
                for value in common:
                    details.append(
                        {
                            "dataset_A": left_name,
                            "dataset_B": right_name,
                            "identifier_type": key,
                            "overlap_value": value,
                        }
                    )
    return pd.DataFrame(summary), pd.DataFrame(details)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit exact identifier and exact-sequence overlap between datasets.")
    parser.add_argument("--dataset", action="append", default=[], help="Repeat NAME=PATH for a table, FASTA, TXT, or directory.")
    parser.add_argument("--tuna-split-manifest", default="")
    parser.add_argument("--tuna-shapes", default="")
    parser.add_argument("--tuna-sequences", default="")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    records: Dict[str, Dict[str, Set[str]]] = {}
    if args.tuna_split_manifest and args.tuna_shapes:
        records.update(
            tuna_split_records(
                Path(args.tuna_split_manifest),
                Path(args.tuna_shapes),
                Path(args.tuna_sequences) if args.tuna_sequences else None,
            )
        )
    for specification in args.dataset:
        if "=" not in specification:
            raise ValueError(f"--dataset must be NAME=PATH, got: {specification}")
        name, raw_path = specification.split("=", 1)
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        print(f"[audit] reading {name}={path}", flush=True)
        records[name] = parse_path(path)
    if len(records) < 2:
        raise ValueError("At least two dataset sets are required.")

    out_dir = Path(args.out_dir)
    inventory = pd.DataFrame(
        [
            {
                "dataset": name,
                "n_uniprot": len(record["uniprot"]),
                "n_pdb_chain": len(record["pdb_chain"]),
                "n_exact_sequences": len(record["sequence_hash"]),
                "n_unordered_pairs": len(record["pair_key"]),
                "n_raw_ids_or_pairs": len(record["raw_id"]),
            }
            for name, record in records.items()
        ]
    )
    summary, details = overlap_rows(records)
    write_tsv(inventory, out_dir / "dataset_overlap_inventory.tsv")
    write_tsv(summary, out_dir / "dataset_overlap_summary.tsv")
    write_tsv(
        details if len(details) else pd.DataFrame(columns=["dataset_A", "dataset_B", "identifier_type", "overlap_value"]),
        out_dir / "dataset_overlap_details.tsv",
    )
    with open(out_dir / "dataset_overlap_readme.txt", "w", encoding="utf-8") as handle:
        handle.write(
            "Exact-match overlap audit only.\n"
            "A zero exact-sequence overlap does not establish low sequence identity.\n"
            "For homology leakage, additionally run MMseqs2/CD-HIT clustering and audit cluster overlap.\n"
            "Do not describe missing identifiers as zero overlap; report identifier coverage from inventory.\n"
        )
    print("[inventory]", flush=True)
    print(inventory.to_string(index=False), flush=True)
    print("[nonzero overlaps]", flush=True)
    print(summary.loc[summary["n_overlap"] > 0].to_string(index=False), flush=True)
    print(f"[wrote] {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
