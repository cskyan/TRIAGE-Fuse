# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuna_diagnostics_utils import read_pred

BRANCH_LOGITS = ["logit_res", "logit_interface", "logit_pair_raw"]
GATE_COLUMNS = ["g_res", "g_interface", "g_pair"]


def sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.maximum(exp_z.sum(axis=-1, keepdims=True), 1e-12)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def auc_roc(score, label) -> float:
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=int)
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=float)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(score, label) -> float:
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=int)
    order = np.argsort(-score, kind="mergesort")
    y = label[order]
    if y.sum() == 0:
        return float("nan")
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    tp = np.cumsum(y)[ends]
    return float((tp / (ends + 1) * np.diff(np.r_[0, tp])).sum() / y.sum())


def threshold_metrics(score, label, threshold: float) -> Dict[str, float]:
    score = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=int)
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    denominator = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {
        "ACC": (tp + tn) / max(1, len(y)),
        "Balanced_ACC": 0.5 * (recall + specificity),
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": 2.0 * precision * recall / max(1e-12, precision + recall),
        "MCC": (tp * tn - fp * fn) / denominator,
        "threshold_used": float(threshold),
        "pred_pos_rate": float(pred.mean()),
    }


def full_metrics(score, label, threshold: float) -> Dict[str, float]:
    score = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=int)
    out = {"AUC": auc_roc(score, y), "AUPRC": auprc(score, y)}
    out.update(threshold_metrics(score, y, threshold))
    out["Brier"] = float(np.mean((score - y) ** 2))
    ece = 0.0
    for index in range(10):
        lo, hi = index / 10.0, (index + 1) / 10.0
        mask = (score >= lo) & (score <= hi if index == 9 else score < hi)
        if mask.any():
            ece += mask.mean() * abs(float(score[mask].mean()) - float(y[mask].mean()))
    out["ECE"] = ece
    return out


def best_threshold(score, label) -> Tuple[float, Dict[str, float]]:
    score = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=int)
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = tp[ends].astype(float)
    fp = fp[ends].astype(float)
    fn = yy.sum() - tp
    tn = (len(yy) - yy.sum()) - fp
    denominator = np.sqrt(np.maximum(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denominator
    threshold = float(s[ends[int(np.argmax(mcc))]])
    metrics = full_metrics(score, y, threshold)
    metrics_05 = full_metrics(score, y, 0.5)
    return (0.5, metrics_05) if metrics_05["MCC"] > metrics["MCC"] else (threshold, metrics)


class Adam:
    def __init__(self, params: Dict[str, np.ndarray], lr: float):
        self.params = params
        self.lr = lr
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.step = 0

    def update(self, grads: Dict[str, np.ndarray]) -> None:
        self.step += 1
        for key, grad in grads.items():
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad * grad
            m_hat = self.m[key] / (1.0 - 0.9**self.step)
            v_hat = self.v[key] / (1.0 - 0.999**self.step)
            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def binary_nll(logit, label) -> float:
    probability = np.clip(sigmoid(logit), 1e-8, 1.0 - 1e-8)
    y = np.asarray(label, dtype=float)
    return float(-np.mean(y * np.log(probability) + (1 - y) * np.log(1 - probability)))


def fit_log_opinion_pool(val: pd.DataFrame, epochs: int = 2500) -> Dict[str, float]:
    x = val[BRANCH_LOGITS].to_numpy(dtype=float)
    y = val["label"].to_numpy(dtype=float)
    params = {"raw_w": np.zeros(3), "bias": np.zeros(1)}
    optimizer = Adam(params, lr=0.02)
    best_loss, best = float("inf"), None
    for _ in range(epochs):
        weights = softmax(params["raw_w"])
        fused = x @ weights + params["bias"][0]
        delta = (sigmoid(fused) - y) / len(y)
        grad_w = x.T @ delta
        grad_raw = weights * (grad_w - np.dot(grad_w, weights))
        optimizer.update({"raw_w": grad_raw, "bias": np.asarray([delta.sum()])})
        loss = binary_nll(fused, y)
        if loss < best_loss:
            best_loss = loss
            best = {key: value.copy() for key, value in params.items()}
    weights = softmax(best["raw_w"])
    score = sigmoid(x @ weights + best["bias"][0])
    threshold, _ = best_threshold(score, y)
    return {
        "w_res": float(weights[0]),
        "w_interface": float(weights[1]),
        "w_pair": float(weights[2]),
        "bias": float(best["bias"][0]),
        "threshold": threshold,
        "val_nll": best_loss,
    }


def apply_log_opinion_pool(df: pd.DataFrame, params: Dict[str, float]):
    x = df[BRANCH_LOGITS].to_numpy(dtype=float)
    weights = np.asarray([params["w_res"], params["w_interface"], params["w_pair"]])
    return sigmoid(x @ weights + params["bias"])


def fit_dynamic_moe(
    val: pd.DataFrame,
    seed: int,
    hidden: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    x = val[BRANCH_LOGITS].to_numpy(dtype=float)
    y = val["label"].to_numpy(dtype=float)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    xs = (x - mean) / std
    params = {
        "W1": rng.normal(0, 0.15, size=(3, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 0.15, size=(hidden, 3)),
        "b2": np.zeros(3),
        "bias": np.zeros(1),
    }
    optimizer = Adam(params, lr=lr)
    best_loss, best = float("inf"), None
    stale, patience = 0, max(80, epochs // 8)
    for _ in range(epochs):
        hidden_value = np.tanh(xs @ params["W1"] + params["b1"])
        gates = softmax(hidden_value @ params["W2"] + params["b2"])
        fused = np.sum(gates * x, axis=1) + params["bias"][0]
        delta = (sigmoid(fused) - y) / len(y)
        grad_gate = delta[:, None] * x
        grad_attention = gates * (grad_gate - np.sum(grad_gate * gates, axis=1, keepdims=True))
        grad_hidden = grad_attention @ params["W2"].T
        grad_pre_hidden = grad_hidden * (1.0 - hidden_value**2)
        grads = {
            "W1": xs.T @ grad_pre_hidden + weight_decay * params["W1"],
            "b1": grad_pre_hidden.sum(axis=0),
            "W2": hidden_value.T @ grad_attention + weight_decay * params["W2"],
            "b2": grad_attention.sum(axis=0),
            "bias": np.asarray([delta.sum()]),
        }
        optimizer.update(grads)
        loss = binary_nll(fused, y)
        if loss < best_loss - 1e-8:
            best_loss = loss
            best = {key: value.copy() for key, value in params.items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return {"seed": seed, "hidden": hidden, "mean": mean, "std": std, "params": best, "val_nll": best_loss}


def apply_dynamic_moe(df: pd.DataFrame, fitted: Dict[str, object]):
    x = df[BRANCH_LOGITS].to_numpy(dtype=float)
    xs = (x - fitted["mean"]) / fitted["std"]
    params = fitted["params"]
    hidden_value = np.tanh(xs @ params["W1"] + params["b1"])
    gates = softmax(hidden_value @ params["W2"] + params["b2"])
    return sigmoid(np.sum(gates * x, axis=1) + params["bias"][0]), gates


def metric_row(strategy: str, score, label, threshold: float, **extra):
    return {"strategy": strategy, **extra, **full_metrics(score, label, threshold)}


def jsonable_fitted(fitted: Dict[str, object]) -> Dict[str, object]:
    return {
        "seed": fitted["seed"],
        "hidden": fitted["hidden"],
        "mean": fitted["mean"].tolist(),
        "std": fitted["std"].tolist(),
        "val_nll": fitted["val_nll"],
        "params": {key: value.tolist() for key, value in fitted["params"].items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fusion controls fitted to validation logits and evaluated on held-out pairs.")
    parser.add_argument("--val-pred", required=True)
    parser.add_argument("--test-pred", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--moe-seeds", type=int, default=10)
    parser.add_argument("--moe-hidden", type=int, default=8)
    parser.add_argument("--moe-epochs", type=int, default=1200)
    parser.add_argument("--moe-lr", type=float, default=0.01)
    parser.add_argument("--moe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val, test = read_pred(args.val_pred, "Intra0"), read_pred(args.test_pred, "Intra2")
    required = set(BRANCH_LOGITS + GATE_COLUMNS + ["p_triage", "label"])
    for name, frame in (("val", val), ("test", test)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise KeyError(f"{name} predictions missing columns: {missing}")
    print(f"[load] val={len(val)} test={len(test)}", flush=True)

    triage_threshold, _ = best_threshold(val["p_triage"], val["label"])
    triage_row = metric_row("triage_gated", test["p_triage"], test["label"], triage_threshold, seed="checkpoint")

    print("[log-opinion] fitting on validation", flush=True)
    log_pool = fit_log_opinion_pool(val)
    test_log_pool = apply_log_opinion_pool(test, log_pool)
    log_pool_row = metric_row(
        "log_opinion_pool", test_log_pool, test["label"], log_pool["threshold"], seed="deterministic"
    )

    print(f"[dynamic-moe] fitting {args.moe_seeds} validation-only runs", flush=True)
    moe_rows, moe_models, moe_scores = [], [], {}
    for offset in range(args.moe_seeds):
        seed = args.seed + offset
        fitted = fit_dynamic_moe(
            val, seed, args.moe_hidden, args.moe_epochs, args.moe_lr, args.moe_weight_decay
        )
        val_score, val_gates = apply_dynamic_moe(val, fitted)
        test_score, test_gates = apply_dynamic_moe(test, fitted)
        threshold, val_metrics = best_threshold(val_score, val["label"])
        row = metric_row(
            "dynamic_logit_moe",
            test_score,
            test["label"],
            threshold,
            seed=seed,
            val_MCC=val_metrics["MCC"],
            mean_g_res=float(test_gates[:, 0].mean()),
            mean_g_interface=float(test_gates[:, 1].mean()),
            mean_g_pair=float(test_gates[:, 2].mean()),
        )
        moe_rows.append(row)
        fitted["threshold"] = threshold
        fitted["mean_val_gates"] = val_gates.mean(axis=0)
        fitted["mean_test_gates"] = test_gates.mean(axis=0)
        moe_models.append(fitted)
        moe_scores[f"dynamic_moe_seed_{seed}"] = test_score
        print(f"[dynamic-moe] seed={seed} AUC={row['AUC']:.4f} AUPRC={row['AUPRC']:.4f} MCC={row['MCC']:.4f}", flush=True)
    moe_frame = pd.DataFrame(moe_rows)

    rng = np.random.default_rng(args.seed)
    logits = test[BRANCH_LOGITS].to_numpy(dtype=float)
    gates = test[GATE_COLUMNS].to_numpy(dtype=float)
    permutation_rows = []
    print(f"[gate-permutation] running n={args.permutations}", flush=True)
    for index in range(args.permutations):
        score = sigmoid(np.sum(gates[rng.permutation(len(test))] * logits, axis=1))
        permutation_rows.append(
            metric_row("gate_permuted_triage", score, test["label"], triage_threshold, permutation=index)
        )
        if index == 0 or (index + 1) % 100 == 0:
            print(f"[gate-permutation] {index + 1}/{args.permutations}", flush=True)
    permutation_frame = pd.DataFrame(permutation_rows)

    metrics = ["AUC", "AUPRC", "Balanced_ACC", "F1", "MCC", "Brier", "ECE"]
    permutation_summary = {
        "strategy": "gate_permuted_triage",
        "n_permutations": args.permutations,
        "fixed_threshold": triage_threshold,
    }
    for metric in metrics:
        values = permutation_frame[metric].to_numpy()
        permutation_summary.update(
            {
                f"{metric}_mean": float(values.mean()),
                f"{metric}_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                f"{metric}_q025": float(np.quantile(values, 0.025)),
                f"{metric}_q975": float(np.quantile(values, 0.975)),
            }
        )
    for metric in ("MCC", "AUC"):
        observed = float(triage_row[metric])
        permutation_summary[f"observed_TRIAGE_{metric}"] = observed
        permutation_summary[f"delta_{metric}_observed_minus_perm_mean"] = (
            observed - permutation_summary[f"{metric}_mean"]
        )
        permutation_summary[f"empirical_p_{metric}_ge_observed"] = (
            1.0 + float((permutation_frame[metric] >= observed).sum())
        ) / (args.permutations + 1.0)

    moe_summary = {"strategy": "dynamic_logit_moe", "seed": f"mean_of_{len(moe_frame)}"}
    permutation_table_row = {"strategy": "gate_permuted_triage", "seed": f"mean_of_{args.permutations}"}
    for metric in metrics:
        moe_summary[metric] = float(moe_frame[metric].mean())
        moe_summary[f"{metric}_sd"] = float(moe_frame[metric].std(ddof=1)) if len(moe_frame) > 1 else 0.0
        permutation_table_row[metric] = permutation_summary[f"{metric}_mean"]
        permutation_table_row[f"{metric}_sd"] = permutation_summary[f"{metric}_sd"]
    summary = pd.DataFrame([triage_row, log_pool_row, moe_summary, permutation_table_row])
    summary["delta_MCC_vs_TRIAGE"] = summary["MCC"] - triage_row["MCC"]
    summary["delta_AUC_vs_TRIAGE"] = summary["AUC"] - triage_row["AUC"]

    predictions = test[["pair_id", "protein_A", "protein_B", "label", "p_triage"]].copy()
    predictions["log_opinion_pool"] = test_log_pool
    for name, score in moe_scores.items():
        predictions[name] = score
    fit_rows = [{"strategy": "log_opinion_pool", **log_pool}]
    for fitted in moe_models:
        fit_rows.append(
            {
                "strategy": "dynamic_logit_moe",
                "seed": fitted["seed"],
                "hidden": fitted["hidden"],
                "val_nll": fitted["val_nll"],
                "threshold": fitted["threshold"],
                "mean_val_g_res": fitted["mean_val_gates"][0],
                "mean_val_g_interface": fitted["mean_val_gates"][1],
                "mean_val_g_pair": fitted["mean_val_gates"][2],
                "mean_test_g_res": fitted["mean_test_gates"][0],
                "mean_test_g_interface": fitted["mean_test_gates"][1],
                "mean_test_g_pair": fitted["mean_test_gates"][2],
            }
        )

    write_tsv(summary, out_dir / "tuna_strong_fusion_summary.tsv")
    write_tsv(moe_frame, out_dir / "tuna_dynamic_moe_seed_metrics.tsv")
    write_tsv(permutation_frame, out_dir / "tuna_gate_permutation_metrics.tsv")
    write_tsv(pd.DataFrame([permutation_summary]), out_dir / "tuna_gate_permutation_summary.tsv")
    write_tsv(predictions, out_dir / "tuna_strong_fusion_predictions.tsv")
    write_tsv(pd.DataFrame(fit_rows), out_dir / "tuna_strong_fusion_fit_params.tsv")
    with open(out_dir / "tuna_dynamic_moe_models.json", "w", encoding="utf-8") as handle:
        json.dump([jsonable_fitted(fitted) for fitted in moe_models], handle, indent=2)

    print("[summary]", flush=True)
    print(summary[["strategy", "AUC", "AUPRC", "MCC", "Brier", "ECE", "delta_MCC_vs_TRIAGE"]].to_string(index=False), flush=True)
    print(f"[wrote] {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
