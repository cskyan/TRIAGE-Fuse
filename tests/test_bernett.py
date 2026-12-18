"""Small fixtures test execution and invariants, not benchmark performance."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import bernett as b
import bernett_data as data
from bernett_analysis import curve, repool, support_masks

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
