"""Read explicit Bernett partitions and aligned residue features; never split by row."""
import hashlib
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

SIZES = {"Intra1": 163192, "Intra0": 59260, "Intra2": 52048}
WIDTH = {"esm": 1280, "pssm": 20, "dssp": 8}
LIMIT = 512


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def records(path, width):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                row = line.split()
                require(len(row) == width, f"{path}:{i}: expected {width} fields")
                yield row


def partitions(root):
    splits, hashes, ids, prefixes = {}, {}, set(), set()
    for split, n in SIZES.items():
        dic = root / (split + "_dictionary.tsv")
        tab = root / (split + "_interaction.tsv")
        seq = {}
        for uid, s in records(dic, 2):
            require(re.fullmatch("[A-Za-z0-9_-]+", uid) and re.fullmatch("[A-Z]+", s),
                    f"{dic}: invalid sequence record {uid}")
            require(uid not in ids and uid not in seq, f"{split}: duplicate or shared UID {uid}")
            require(s[:LIMIT] not in prefixes, f"{split}: shared input sequence for {uid}")
            seq[uid] = s
        ids.update(seq)
        prefixes.update(s[:LIMIT] for s in seq.values())
        rows = [(a, b, int(y)) for a, b, y in records(tab, 3)]
        require(len(rows) == n and Counter(y for _, _, y in rows) == {0: n//2, 1: n//2},
                f"{split}: invalid pair count, class balance or labels")
        require(len({tuple(sorted((a, b))) for a, b, _ in rows}) == n,
                f"{split}: duplicate unordered pair")
        require({u for a, b, _ in rows for u in (a, b)} == set(seq),
                f"{split}: endpoints do not match dictionary")
        splits[split] = (seq, rows)
        hashes[split] = [digest(dic), digest(tab)]
        print(f"[{split}] {n} pairs, {n//2} positives, {len(seq)} proteins")
    return splits, hashes


def feature_file(root, role, uid):
    paths = [root / sub / role / (uid + ".npy") for sub in ("", "verified", "r1_available")]
    found = [p for p in paths if p.is_file()]
    require(len(found) <= 1, f"{uid}: ambiguous {role} files: {found}")
    return found[0] if found else None


def read_array(path, role, length):
    x = np.load(path, allow_pickle=False)
    require(x.ndim == 2 and x.shape[1] == WIDTH[role] and x.dtype.kind in "buif" and
            len(x) in {length, min(length, LIMIT), min(length, 1022)}, f"Invalid shape or dtype: {path}")
    x = np.ascontiguousarray(x[:LIMIT], dtype=np.float32)
    require(np.isfinite(x).all() and x.any(), f"Nonfinite or empty features: {path}")
    if role == "dssp":
        require(np.isin(x, [0, 1]).all() and (x.sum(1) == 1).all(), f"Invalid SS8: {path}")
    return x


class PairData(Dataset):
    def __init__(self, split, partition, root, esm_only, allow_missing):
        seq, self.rows = partition
        self.split, self.bank = split, {}
        missing, h = set(), hashlib.sha256()
        for uid in sorted(seq):
            length = len(seq[uid])
            x = np.zeros((min(length, LIMIT), 1309), dtype=np.float32)
            for role, offset in (("esm", 0), ("pssm", 1280), ("dssp", 1300)):
                if esm_only and role != "esm":
                    continue
                path = feature_file(root, role, uid)
                if not path and role == "dssp" and allow_missing:
                    missing.add(uid)
                    continue
                require(path, f"{split}: missing {role} for {uid}")
                x[:, offset:offset+WIDTH[role]] = read_array(path, role, length)
            h.update(uid.encode() + b"\0")
            h.update(x)
            self.bank[uid] = torch.from_numpy(x)
        affected = sum(a in missing or b in missing for a, b, _ in self.rows)
        require(len(missing) < len(seq), f"{split}: no DSSP files found")
        self.info = dict(sha256=h.hexdigest(), missing_dssp=sorted(missing), affected_pairs=affected)
        print(f"[{split}] missing DSSP: {len(missing)} proteins, {affected} pairs affected")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a, b, y = self.rows[i]
        return dict(resA=self.bank[a], resB=self.bank[b],
                    maskA=torch.ones(len(self.bank[a]), dtype=torch.bool),
                    maskB=torch.ones(len(self.bank[b]), dtype=torch.bool),
                    y_pair=torch.tensor(y, dtype=torch.float32))
