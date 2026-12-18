"""Small fixtures test execution and invariants, not benchmark performance."""
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import bernett as b
import bernett_data as data
from bernett_analysis import curve, repool, support_masks
from triage_losses import compute_struct_loss, compute_pair_loss
from analysis import analysis_tuna_fusion_baseline as fusion, analysis_tuna_calibration as calibration
from analysis import analysis_tuna_gate_profile as gate, analysis_tuna_risk_coverage as risk
from analysis import analysis_tuna_branch_masking as masking, analysis_tuna_strong_fusion_controls as strong
from tuna_diagnostics_utils import full_metrics, read_pred, saved_cutoff

torch.set_num_threads(1)
base_config = b.config


def tiny(variant="full", batch=2):
    cfg = base_config(variant, batch)
    cfg.d_model, cfg.d_pair, cfg.n_heads = 16, 8, 2
    cfg.n_encoder_layers = cfg.n_cross_layers = 1
    return cfg


def inputs():
    return dict(resA=torch.randn(2, 5, 1309), resB=torch.randn(2, 4, 1309),
                maskA=torch.tensor([[True]*5, [True]*3+[False]*2]),
                maskB=torch.ones(2, 4, dtype=torch.bool))


class ModelTest(unittest.TestCase):
    def test_variants(self):
        state = b.TRIAGEPPIModel(tiny()).state_dict()
        for name, levels in {**b.LEVELS, **b.FRESH}.items():
            with self.subTest(name=name):
                model = b.build(tiny(name), name, state if name in b.LEVELS else None)
                out = model(**inputs())
                loss, terms = b.compute_pair_loss(out, {"y_pair": torch.tensor([0., 1.])}, model.cfg, 1)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual("L_l2_mil_weak" in terms, 2 in levels)
                self.assertEqual("logit_res" in out, 1 in levels)
                self.assertEqual("logit_pair_raw" in out, 3 in levels)
                self.assertEqual(len(out["fusion_weights"]), len(levels))
                b.build(tiny(name), name, model.state_dict(), resume=True)
        del state["projA.0.weight"]
        with self.assertRaises(RuntimeError):
            b.build(tiny(), "full", state)

    def test_coordinates_and_support(self):
        model = b.TRIAGEPPIModel(tiny()).eval()
        batch = inputs()
        xyz = dict(coordsA=torch.randn(2, 5, 3), coordsB=torch.randn(2, 4, 3))
        with torch.no_grad():
            out = model(**batch, **xyz, common_frame=False, return_support=True)
            self.assertTrue(torch.equal(out["S_interface"], model(**batch)["S_interface"]))
            self.assertTrue(torch.equal(model(**batch, **xyz, common_frame=True)["S_interface"],
                                        model(**batch, **xyz)["S_interface"]))
            self.assertEqual(out["topm_valid"].sum(1).tolist(), [20, 12])
            torch.testing.assert_close(out["topm_weights"].sum(1), torch.ones(2))
            masks = support_masks(out, torch.Generator().manual_seed(42))
            for mode in ("fixed", "recompute"):
                torch.testing.assert_close(repool(model, out, out["topm_valid"], mode), out["p_triage"])
                for name, mask in masks.items():
                    counts = [16, 10] if name.startswith("delete") else [4, 2]
                    self.assertEqual(mask.sum(1).tolist(), counts)
                    self.assertTrue(torch.isfinite(repool(model, out, mask, mode)).all())

    def test_paired_draw(self):
        seed = 2954920815 ^ 0x3151337
        valid = torch.ones(3, 64, dtype=torch.bool)
        masks = support_masks({"topm_valid": valid}, np.random.RandomState(seed))
        rng = np.random.RandomState(seed)
        for i in range(len(valid)):
            expected = sorted(rng.permutation(64)[:13])
            self.assertEqual(masks["retain_random"][i].nonzero().flatten().tolist(), expected)
        self.assertTrue(torch.equal(~masks["delete_random"], masks["retain_random"]))
        with self.assertRaisesRegex(ValueError, "64 valid"):
            support_masks({"topm_valid": valid[:, :-1]}, rng)

    def test_cutoff(self):
        v = curve([.2, .2, .9, .9], [0, 0, 1, 1])
        self.assertEqual(v["threshold"], .9)
        self.assertEqual(v["MCC"], 1.)
        self.assertEqual(curve([.6, .8], [0, 1], v["threshold"])["TP"], 0)
        tied = curve([.4, .4], [0, 1])
        self.assertEqual((tied["AUC"], tied["AUPRC"], tied["MCC"]), (.5, .5, 0.))


class CouplingTest(unittest.TestCase):
    def test_structure_projection(self):
        cfg = tiny()
        x = inputs()
        out = b.build(cfg, "no_pretrain").eval()(**x)
        batch = dict(x, y_res_A=torch.zeros(2, 5), y_res_B=torch.zeros(2, 4), y2d=torch.zeros(2, 5, 4))
        scores = out["S_interface"]
        pa, pb = out["p_res_A"], out["p_res_B"]
        qa = scores.sigmoid().masked_fill(~x["maskB"][:, None, :], 0).amax(2)
        qb = scores.sigmoid().masked_fill(~x["maskA"][:, :, None], 0).amax(1)
        expected = ((pa - qa).square().mean() + (pb - qb).square().mean()) / 2
        loss, terms = compute_struct_loss(out, batch, cfg, 1)
        self.assertAlmostEqual(terms["L_l1_l2_consistency"], expected.item(), places=6)
        cfg.w_l1_l2_consistency = 0.
        baseline, _ = compute_struct_loss(out, batch, cfg, 1)
        grads = torch.autograd.grad(loss - baseline, (scores, pa, pb))
        torch.testing.assert_close(grads[0], torch.zeros_like(scores), atol=1e-7, rtol=0)
        self.assertTrue(all(g.abs().sum().item() > 0 for g in grads[1:]))

    def test_pair_terms(self):
        cfg = tiny()
        y = torch.tensor([0., 1.])
        fused = torch.tensor([.2, .8], requires_grad=True)
        selected = torch.zeros(2, 2, requires_grad=True)
        out = dict(logit_triage=torch.zeros(2, requires_grad=True), p_triage=fused,
                   topm_interface_logits=selected, topm_interface_prob=selected.sigmoid(),
                   p_res_A=torch.tensor([[.6, .1, .2], [.9, .9, .9]]),
                   p_res_B=torch.tensor([[.7], [.1]]),
                   fusion_weights=dict(g_res=torch.tensor([.01, .2]), g_interface=torch.tensor([.09, .3]),
                                       g_pair=torch.tensor([.9, .5])))
        total, parts = compute_pair_loss(out, dict(y_pair=y), cfg, 1)
        self.assertAlmostEqual(parts["L_l2_mil_weak"], math.log(2), places=6)
        self.assertAlmostEqual(parts["L_interface_pair_consistency"], .09, places=6)
        self.assertAlmostEqual(parts["L_negative_evidence_suppression"], (.3+.7+.5)/3, places=6)
        entropy = -sum(g*math.log(g) for g in (.01, .09, .9, .2, .3, .5))/2
        reg = (.9-.85)/2 + .1*max(0., .8-entropy) + .5*(.05-.01)/2
        self.assertAlmostEqual(parts["L_gate_regularization"], reg, places=6)
        total.backward()
        self.assertIsNone(fused.grad)
        self.assertGreater(selected.grad.abs().sum().item(), 0.)
        _, positive = compute_pair_loss(out, dict(y_pair=torch.ones_like(y)), cfg, 1)
        self.assertEqual(positive["L_negative_evidence_suppression"], 0.)

class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        for role in data.WIDTH:
            (root / role).mkdir()
        for j, split in enumerate(data.SIZES):
            ids = [f"u{j}{i}" for i in range(3)]
            seq = ["ACDEFGHIK"[j*3+i]*8 for i in range(3)]
            (root / (split + "_dictionary.tsv")).write_text(
                "".join(f"{uid}\t{s}\n" for uid, s in zip(ids, seq)), encoding="utf-8")
            (root / (split + "_interaction.tsv")).write_text(
                f"{ids[0]} {ids[1]} 0\n{ids[2]} {ids[0]} 1\n", encoding="utf-8")
            for i, uid in enumerate(ids):
                for role, width in data.WIDTH.items():
                    np.save(root / role / (uid + ".npy"), np.roll(np.eye(8, width, dtype="f"), i, axis=1))
        sizes = patch.dict(data.SIZES, dict.fromkeys(data.SIZES, 2))
        sizes.start()
        self.addCleanup(sizes.stop)

    def test_duplicate_and_missing(self):
        part, _ = data.partitions(self.root)
        (self.root / "dssp/u00.npy").unlink()
        with self.assertRaises(ValueError):
            data.PairData("Intra1", part["Intra1"], self.root, False, False)
        ds = data.PairData("Intra1", part["Intra1"], self.root, False, True)
        self.assertEqual(ds.info["affected_pairs"], 2)
        (self.root / "Intra1_interaction.tsv").write_text("u00 u01 1\nu01 u00 0\n")
        with self.assertRaisesRegex(ValueError, "duplicate unordered"):
            data.partitions(self.root)

    @patch("bernett.config", tiny)
    def test_training_stages(self):
        cfg = tiny()
        self.assertEqual(cfg.w_reliability, 0.)
        eng = tiny()
        eng.w_reliability = b.TRIAGEConfig().w_reliability
        source = b.TRIAGEPPIModel(eng)
        batch = dict(y_pair=torch.tensor([0., 1.]))
        _, first = compute_pair_loss(source(**inputs()), batch, eng, 1)
        self.assertIn("L_reliability", first)
        full = b.build(cfg, "full", source.state_dict())
        _, second = compute_pair_loss(full(**inputs()), batch, cfg, 1)
        self.assertNotIn("L_reliability", second)
        self.assertTrue(all(not p.requires_grad for p in full.reliability_head.parameters()))
        flags = ["--data-root", str(self.root), "--features", str(self.root)]
        folder = self.root / "fresh"
        b.main(["train", *flags, "--variant", "no_pretrain", "--out", str(folder), "--epochs", "1"])
        self.assertEqual(json.loads((folder / "run.json").read_text())["config"]["w_reliability"], 0.)
        target = self.root / "eval_fresh"
        b.main(["evaluate", *flags, "--checkpoint", str(folder / "best.pt"), "--out", str(target)])
        self.assertNotIn("evidence_reliability", (target / "Intra2.tsv").read_text())

    @patch("bernett.config", tiny)
    def test_end_to_end(self):
        root = self.root
        flags = ["--data-root", str(root), "--features", str(root)]
        init = root / "init.pt"
        torch.save({"model_state_dict": b.TRIAGEPPIModel(tiny()).state_dict()}, init)
        b.main(["train", *flags, "--init", str(init), "--out", str(root / "train"), "--epochs", "1"])
        flags.extend(["--checkpoint", str(root / "train/best.pt")])
        for action, n in (("evaluate", 1), ("km", 9), ("support", 6)):
            extra = ["--gate", "recompute"] if action == "support" else []
            b.main([action, *flags, "--out", str(root / action), *extra])
            with (root / action / "metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), n)
            self.assertTrue(all(r["n"] == "2" for r in rows))
        b.main(["support", *flags, "--gate", "both", "--out", str(root / "both")])
        with (root / "both/metrics.csv").open() as f:
            paired = list(csv.DictReader(f))
        self.assertEqual(len(paired), 11)
        with (root / "both/Intra2.tsv").open() as f, (root / "support/Intra2.tsv").open() as g:
            for pair, single in zip(csv.DictReader(f, delimiter="\t"), csv.DictReader(g, delimiter="\t")):
                for name in single:
                    if name.startswith(("delete_", "retain_")):
                        self.assertEqual(pair[name + "_recompute"], single[name])
                        self.assertTrue(0 <= float(pair[name + "_fixed"]) <= 1)
        b.main(["support", *flags, "--gate", "both", "--draw", "permutation",
                "--out", str(root / "permutation")])
        with (root / "permutation/metrics.csv").open() as f:
            permuted = list(csv.DictReader(f))
        self.assertEqual(len(permuted), 11)
        self.assertEqual([r for r in permuted if "random" not in r["method"]],
                         [r for r in paired if "random" not in r["method"]])
        (root / "Intra2_interaction.tsv").write_text("u20 u21 1\nu22 u20 0\n")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            b.main(["evaluate", *flags, "--out", str(root / "other")])

    def analyze(self, folder, module, *extra):
        dest = self.root / module.__name__
        args = [module.__name__, "--out-dir", str(dest), "--test-pred", str(folder / "Intra2.tsv")]
        if module is not gate:
            args.extend(["--val-pred", str(folder / "Intra0.tsv")])
        with patch.object(sys, "argv", args + list(extra)):
            self.assertEqual(module.main(), 0)
        return dest

    @patch("bernett.config", tiny)
    def test_export_to_diagnostics(self):
        flags = ["--data-root", str(self.root), "--features", str(self.root)]
        train, folder = self.root / "train", self.root / "exports"
        init = self.root / "engineering.pt"
        torch.save({"model_state_dict": b.TRIAGEPPIModel(tiny()).state_dict()}, init)
        b.main(["train", *flags, "--init", str(init), "--out", str(train), "--epochs", "1"])
        b.main(["evaluate", *flags, "--checkpoint", str(train / "best.pt"), "--out", str(folder)])
        expected = pd.read_csv(folder / "metrics.csv").iloc[0]
        path = self.analyze(folder, fusion)
        results = pd.read_csv(path / "tuna_fusion_baseline_summary.tsv", sep="\t").set_index("strategy")
        self.assertEqual(len(results), 6)
        for metric in ("AUC", "AUPRC", "MCC", "F1", "Balanced_ACC"):
            self.assertAlmostEqual(results.at["triage_gated", "test_valbest_" + metric], expected[metric])
        for module in (gate, risk, calibration, masking):
            self.analyze(folder, module)
        self.analyze(folder, strong, "--moe-epochs", "2", "--moe-seeds", "2", "--permutations", "3")
        with self.assertRaisesRegex(ValueError, "Intra0"):
            read_pred(folder / "Intra2.tsv", "Intra0")

    def test_thresholds_and_ties(self):
        # Distinct thresholds and positive rates expose use of the wrong branch or of 0.5.
        for split in ("Intra0", "Intra2"):
            rows = pd.DataFrame(dict(pair_id=[f"{split}_{i}" for i in range(10)],
                                     label=[0, 1] * 5, threshold=0.3, p_triage=[0.2, 0.3] * 5,
                                     p_pair_raw=[0.6, 0.7] * 5 if split == "Intra0" else [0.65] * 10,
                                     g_res=0.25, g_interface=0.25, g_pair=0.5, evidence_reliability=0.2))
            rows.to_csv(self.root / (split + ".tsv"), index=False, sep="\t")
        path = self.analyze(self.root, risk)
        risk_rows = pd.read_csv(path / "tuna_risk_coverage.tsv", sep="\t")
        full = risk_rows[risk_rows.coverage == 1].set_index("method")
        self.assertEqual(len(risk_rows), 30)
        self.assertEqual(full.at["pair_confidence", "threshold"], 0.7)
        self.assertEqual(full.at["pair_confidence", "pred_pos_rate"], 0)
        for key in ("triage_confidence", "evidence_reliability"):
            self.assertEqual(full.at[key, "MCC"], 1)
            self.assertEqual(full.at[key, "pred_pos_rate"], 0.5)
        path = self.analyze(self.root, gate)
        buckets = pd.read_csv(path / "tuna_confidence_reliability_buckets.tsv", sep="\t")
        self.assertEqual(buckets.n.tolist(), [2, 6, 2] * 2)
        self.assertTrue((buckets.threshold == 0.3).all())
        self.assertEqual(full_metrics([0.4, 0.4], [1, 0], 0.3)["AUPRC"], 0.5)
        self.assertEqual(strong.auprc([0.4, 0.4], [1, 0]), 0.5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            saved_cutoff(pd.DataFrame({"threshold": [0.3, 0.4]}))
