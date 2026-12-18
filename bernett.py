"""Bernett gold-standard pair evaluation, independent of the legacy fourpack split."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bernett_analysis import curve, repool, support_masks
from bernett_data import PairData, digest, partitions, require
from train_triage import collate_pad, make_scheduler
from triage_losses import compute_pair_loss
from triage_model import TRIAGEConfig, TRIAGEPPIModel

LEVELS = {"full": (1, 2, 3), "l1_l3": (1, 3), "l2_l3": (2, 3), "l1_l2": (1, 2), "l3": (3,)}
FRESH = {"esm_full": (1, 2, 3), "esm_l3": (3,), "no_pretrain": (1, 2, 3), "mlp": ()}
ESM_ONLY = {"mlp", "esm_full", "esm_l3"}
SCHEMA = "bernett-pair-v1"


class PooledMLP(nn.Module):
    """Symmetric ESM-only baseline trained here, not the published ESM2-MLP score."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(nn.LayerNorm(3*1280), nn.Linear(3*1280, 256), nn.GELU(),
                                 nn.Dropout(cfg.dropout), nn.Linear(256, 1))

    def forward(self, resA, resB, maskA, maskB, **rest):
        require(all(x is None for x in rest.values()), "Unexpected context or coordinates")
        def pool(x, mask):
            m = mask.unsqueeze(-1).to(x.dtype)
            return (x[:, :, :1280]*m).sum(1)/m.sum(1).clamp_min(1)
        a, b = pool(resA, maskA), pool(resB, maskB)
        logit = self.net(torch.cat([a+b, (a-b).abs(), a*b], dim=1)).squeeze(-1)
        return dict(p_triage=logit.sigmoid(), logit_triage=logit, fusion_weights={}, active_levels=())


def config(variant, batch_size):
    multi = variant not in ESM_ONLY
    return TRIAGEConfig(d_model=128, d_res_in=1309, topk=16, topm=64, max_pair_len=512,
                        batch_size=batch_size, lr=1e-4, weight_decay=1e-4, patience_pair_fusion=8,
                        use_pair_pssm=multi, use_pair_dssp_ss=multi, use_pair_dssp_rsa=False,
                        use_esm=True, use_coords_geometry=False, use_l1_raw_skip=False,
                        w_reliability=0.,  # No diagnostic-head objective in Bernett fitting.
                        l1_single_chain_mode=False, val_fraction=0., test_fraction=0.)


def build(cfg, variant, state=None, *, resume=False):
    """Load all active tensors strictly. Restrict heads before making the optimizer."""
    if not resume:
        require((variant in LEVELS) == (state is not None), "Wrong initialization for " + variant)
    if variant == "mlp":
        model = PooledMLP(cfg)
    else:
        model = TRIAGEPPIModel(cfg)
        if state is not None:
            # Some engineering exports omit the unused single-chain-only adapters.
            for name in ("l1_geom_embed_A", "l1_geom_adapter_A", "l1_raw_head_A"):
                if not any(k.startswith(name + ".") for k in state):
                    setattr(model, name, None)
        if not resume and variant in LEVELS:
            model.load_state_dict(state, strict=True)
        model.restrict_pair_levels((LEVELS if variant in LEVELS else FRESH)[variant])
        if hasattr(model, "reliability_head"):
            model.reliability_head.requires_grad_(False)
    if resume:
        model.load_state_dict(state, strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite model parameters")
    return model


def loader(ds, batch, seed=None):
    rng = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=seed is not None, generator=rng, collate_fn=collate_pad)


def inputs(batch, device):
    return {k: batch[k].to(device) for k in ("resA", "resB", "maskA", "maskB")}


@torch.inference_mode()
def predict(model, ds, device, *, export=False, gate=None, seed=0, draw="torch"):
    model.eval()
    rng = np.random.RandomState(seed) if draw == "permutation" else torch.Generator().manual_seed(seed)
    results = {}
    for batch in loader(ds, model.cfg.batch_size):
        kwargs = inputs(batch, device)
        if gate:
            kwargs["return_support"] = True
        out = model(**kwargs)
        cols = dict(label=batch["y_pair"], p_triage=out["p_triage"])
        if gate:
            modes = ("fixed", "recompute") if gate == "both" else (gate,)
            if draw == "permutation":
                for mode in modes:
                    restored = repool(model, out, out["topm_valid"], mode)
                    torch.testing.assert_close(restored, out["p_triage"], atol=2e-6, rtol=0)
            for name, keep in support_masks(out, rng).items():
                for mode in modes:
                    key = f"{name}_{mode}" if gate == "both" else name
                    cols[key] = repool(model, out, keep, mode)
        if export:
            for key in ("logit_triage", "logit_res", "logit_interface", "logit_pair_raw", "p_pair_raw"):
                if key in out:
                    cols[key] = out[key]
            # Never interpret a randomly initialized, unsupervised head as a diagnostic.
            if "evidence_reliability" in out and getattr(model, "export_diagnostic", False):
                cols["evidence_reliability"] = out["evidence_reliability"]
            cols.update(out["fusion_weights"])
        for name, tensor in cols.items():
            results.setdefault(name, []).append(tensor.cpu().numpy())
    return {k: np.concatenate(values) for k, values in results.items()}


def save_table(path, rows, sep=","):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), delimiter=sep)
                writer.writeheader()
            writer.writerow(row)


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def export_table(folder, ds, cols, threshold):
    def rows():
        for i, (a, b, y) in enumerate(ds.rows):
            row = {name: values[i].item() for name, values in cols.items()}
            require(row.pop("label") == y, "Prediction order changed")
            yield dict(pair_id=f"{ds.split}_{i+1:06d}", protein_A=a, protein_B=b,
                       label=y, threshold=threshold, prediction=int(row["p_triage"] >= threshold), **row)
    save_table(folder / (ds.split + ".tsv"), rows(), "\t")


def train(args, splits, hashes):
    seed = int(hashlib.sha256(json.dumps(["bernett-r1-group-a", args.seed, args.repeat]).encode()).hexdigest()[:8], 16)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    variant = args.variant
    cfg = config(variant, args.batch_size)
    cfg.epochs_pair_fusion = args.epochs
    state = None
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
        require("model_state_dict" in ckpt and "schema" not in ckpt, "Expected an engineering checkpoint")
        state = ckpt["model_state_dict"]
        cfg.use_l1_multiscale_head = "res_head_A.delta_scale" in state
    model = build(cfg, variant, state).to(args.device)
    data = [PairData(s, splits[s], args.features, variant in ESM_ONLY, args.allow_missing_dssp)
            for s in ("Intra1", "Intra0")]
    meta = dict(schema=SCHEMA, variant=variant, seed=args.seed, repeat=args.repeat, run_seed=seed,
                config=cfg.to_dict(), splits=hashes, features={ds.split: ds.info for ds in data},
                init_sha256=digest(args.init) if args.init else None, allow_missing=args.allow_missing_dssp)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "run.json", meta)
    batches = loader(data[0], cfg.batch_size, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(opt, "pair_fusion", args.epochs, cfg)
    best, best_epoch, history = -math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            out = model(**inputs(batch, args.device))
            loss, _ = compute_pair_loss(out, batch, cfg, epoch)
            require(torch.isfinite(loss), "Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            running += loss.item() * len(batch["y_pair"])
        val = predict(model, data[1], args.device)
        m = curve(val["p_triage"], val["label"], 0.5)
        score = m["AUPRC"] + max(0., m["MCC"])
        history.append(dict(epoch=epoch, train_loss=running / len(data[0]), val_AP=m["AUPRC"],
                            val_MCC_at_05=m["MCC"], score=score, lr=opt.param_groups[0]["lr"]))
        print(history[-1], flush=True)
        if score > best:
            best, best_epoch = score, epoch
            threshold = curve(val["p_triage"], val["label"])["threshold"]
            tmp = args.out / "best.tmp"
            torch.save(dict(**meta, model_state_dict=model.state_dict(), epoch=epoch,
                            threshold=threshold, score=score), tmp)
            tmp.replace(args.out / "best.pt")
        scheduler.step()
        if epoch - best_epoch >= cfg.patience_pair_fusion:
            break
    save_table(args.out / "epochs.csv", history)


def evaluate(args, splits, hashes):
    path = args.checkpoint
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(ckpt.get("schema") == SCHEMA and hashes == ckpt["splits"], "Checkpoint or partition mismatch")
    variant = ckpt["variant"]
    require(args.action == "evaluate" or variant == "full", "km and support require full")
    # Earlier local checkpoints may contain retired training-only switches.
    config_data = dict(ckpt["config"])
    for name in ("loss_mode", "note3_gate_threshold"):
        config_data.pop(name, None)
    cfg = TRIAGEConfig(**config_data)
    require((cfg.topk, cfg.topm) == (16, 64), "Unexpected training budgets")
    model = build(cfg, variant, ckpt["model_state_dict"], resume=True).to(args.device)
    model.export_diagnostic = variant == "full" and bool(ckpt.get("init_sha256"))
    val, test = [PairData(s, splits[s], args.features, variant in ESM_ONLY, ckpt["allow_missing"])
                 for s in ("Intra0", "Intra2")]
    require(val.info == ckpt["features"]["Intra0"], "Validation features changed")
    random_seed = args.random_seed
    if random_seed is None:
        random_seed = (ckpt["run_seed"] ^ 0x3151337) if args.draw == "permutation" else 42
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "evaluation.json",
              dict(checkpoint_sha256=digest(path), action=args.action, variant=variant,
                   epoch=ckpt["epoch"], seed=ckpt["seed"], repeat=ckpt["repeat"], splits=hashes,
                   validation=val.info, test=test.info, gate=args.gate, random_seed=random_seed,
                   draw=args.draw if args.gate else None))
    rows = []
    if args.action == "km":
        for k, m in itertools.product((8, 16, 32), (32, 64, 128)):
            cfg.topk, cfg.topm = k, m
            v = predict(model, val, args.device)
            threshold = curve(v["p_triage"], v["label"])["threshold"]
            t = predict(model, test, args.device)
            rows.append(dict(K=k, M=m, **curve(t["p_triage"], t["label"], threshold)))
    else:
        threshold = ckpt["threshold"]
        if args.action == "evaluate":
            v = predict(model, val, args.device, export=True)
            export_table(args.out, val, v, threshold)
        t = predict(model, test, args.device, export=True, gate=args.gate, seed=random_seed, draw=args.draw)
        export_table(args.out, test, t, threshold)
        for name in t:
            if name == "p_triage" or name.startswith(("delete_", "retain_")):
                rows.append(dict(method=name, **curve(t[name], t["label"], threshold)))
    save_table(args.out / "metrics.csv", rows)
    print(args.out / "metrics.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "train", "evaluate", "km", "support"))
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--variant", choices=list(LEVELS) + list(FRESH), default="full")
    p.add_argument("--device", default="cpu")
    p.add_argument("--init", type=Path, help="Engineering checkpoint for pretrained training")
    p.add_argument("--checkpoint", type=Path, help="best.pt from a completed Bernett training run")
    p.add_argument("--out", type=Path, help="New output directory")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--allow-missing-dssp", action="store_true")
    p.add_argument("--gate", choices=("recompute", "fixed", "both"),
                   help="For support, 'both' uses the same retained pairs under both policies")
    p.add_argument("--draw", choices=("torch", "permutation"), default="torch",
                   help="Use permutation for the paired 13-of-64 support protocol")
    p.add_argument("--random-seed", type=int, help="Override the support sampling seed")
    args = p.parse_args(argv)
    inference = args.action in ("evaluate", "km", "support")
    require(bool(args.checkpoint) == inference, "Use --checkpoint only for evaluate/km/support")
    require(bool(args.init) == (args.action == "train" and args.variant in LEVELS),
            "Only training a pretrained variant requires --init")
    require(bool(args.gate) == (args.action == "support"), "Specify --gate for support only")
    require(args.draw == "torch" or args.action == "support", "Permutation is a support control")
    require(not args.allow_missing_dssp or (not inference and args.variant not in ESM_ONLY),
            "DSSP policy is specified for multimodal check/train and stored in the checkpoint")
    require(min(args.epochs, args.batch_size, args.repeat) > 0, "Invalid training budget")
    if args.action != "check":
        require(args.features and args.out and not args.out.exists(), "Specify --features and a NEW --out")
    splits, hashes = partitions(args.data_root)
    if args.action == "check":
        if args.features:
            for name, part in splits.items():
                PairData(name, part, args.features, args.variant in ESM_ONLY, args.allow_missing_dssp)
        print("[PASS]", "partitions and features" if args.features else "partitions only")
    elif args.action == "train":
        train(args, splits, hashes)
    else:
        evaluate(args, splits, hashes)


if __name__ == "__main__":
    main()
