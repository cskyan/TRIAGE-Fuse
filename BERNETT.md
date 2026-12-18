# Fixed-partition pair experiments

This guide describes the commands in this source tree. A run records its own
inputs, initialization and thresholds. A source archive alone does not contain
the training weights, residue features or historical predictions.

## Inputs

Use Python with PyTorch supporting `torch.load(..., weights_only=True)` and the
packages in requirements.txt. Run from the repository root. All paths are local.

| Partition | Pairs | Use |
| --- | ---: | --- |
| Intra1 | 163,192 | Weight updates |
| Intra0 | 59,260 | Checkpoint selection, threshold selection and fitting post hoc controls |
| Intra2 | 52,048 | Final evaluation |

For each partition place two whitespace-delimited files without headers under
`data/bernett/`: e.g. `Intra1_dictionary.tsv` (UID, amino-acid sequence) and
`Intra1_interaction.tsv` (UID A, UID B, binary label). All six files are checked
for class counts, duplicate unordered pairs, endpoint coverage and cross-split
overlap in identifiers and first 512 residues. No contacts file or random
partition is used. Exact equality checks are not a homology filter.

Supply aligned NumPy arrays under `data/bernett_features/`. Use `esm/<UID>.npy`
(ESM-2, 1280 columns), `pssm/<UID>.npy` (20) and `dssp/<UID>.npy` (one-hot SS8).
The loader also looks under `verified/` and `r1_available/` within that root,
rejecting duplicate files. Use the sequence order in the dictionary; alignment
and channel order must be established upstream. Arrays can span the full
sequence or its prefix capped at 512 or 1022. Only the first 512 residues enter
the model. Inputs occupy fixed positions in the 1309-wide tensor. RSA stays
zero. This entry point does not pass coordinates; L2 receives no inter-chain
distance bias. For other callers using separate monomer frames, pass
`common_frame=False` explicitly.

```bash
python bernett.py check --data-root data/bernett
python bernett.py check --data-root data/bernett --features data/bernett_features
```

The first command checks partitions only. The second verifies feature files.
Missing DSSP is an error unless `--allow-missing-dssp` is explicitly passed to
both check and train. This option leaves the SS8 block zero for missing UIDs,
logs affected pairs and preserves all labels. It never replaces a malformed
array, a missing ESM embedding or a required PSSM. Evaluation inherits the
training policy. Each loaded partition is cached in host memory.

## Train and evaluate

```bash
python bernett.py train --data-root data/bernett --features data/bernett_features --variant full --init checkpoints/triage_final.pt --seed 42 --repeat 1 --device cuda --out outputs/full_42_01
python bernett.py evaluate --data-root data/bernett --features data/bernett_features --checkpoint outputs/full_42_01/best.pt --device cuda --out outputs/eval_42_01
```

Use a new output directory each time. Choose a visible GPU externally or use
`--device cpu`. The engineering input is a compatible full model with
`model_state_dict` as saved by train_triage.py. Missing active tensors or
unexpected keys stop loading. Unused single-chain adapters can be absent.

| --variant | Initialization | Inputs and branches |
| --- | --- | --- |
| full | engineering | ESM-2, PSSM, SS8; L1 + L2 + L3 |
| l1_l3, l2_l3, l1_l2 | engineering | Same inputs; only the indicated two branches |
| l3 | engineering | Same inputs; only L3 |
| no_pretrain | fresh | Same inputs; all three branches |
| esm_full, esm_l3 | fresh | ESM-2 only; all three branches or only L3 |
| mlp | fresh | Mean-pooled ESM-2, symmetric pair features and an MLP |

Pass `--init` only for the first three rows. Two-level models restrict the gate
to the retained inputs and outputs; L3 alone bypasses the gate. Removing L1
also removes L1 guidance of L2. An absent branch contributes no loss.
Use the same seed and repeat across variants. Each invocation trains one
replicate. The run seed is derived from the seed and repeat index and recorded
in run.json. Aggregate per-run metrics rather than averaging predictions.

Training uses K=16, M=64, AdamW, learning rate 0.0001, weight decay 0.0001,
batch size 16, up to 30 epochs and patience 8 by default. Rank epochs on
Intra0 by average precision + max(0, MCC at 0.5); keep the earliest tie.
For the chosen epoch, maximize Intra0 MCC over distinct scores in descending
order, then 0.5, keeping the first maximum. Predict positive at or above the
cutoff. AUPRC is average precision. Evaluation uses the saved cutoff without
fitting on Intra2. Check file hashes and missing-feature reports before pooling
runs. The full model exports Intra0.tsv and Intra2.tsv for branch analyses.

### Cross-level supervision

L1 guides the ranking of all valid residue pairs before sparse selection.
The two consistency terms act on different batches. In both, the target is
detached for that loss only. Neither adds a feedback pass at inference.

| Supplementary Note 3 | Training rule |
| --- | --- |
| S27–S28 | Use the fused logit for pair classification. For structural batches, add the masked residue cross-entropy means of the labelled chain sides. Dset enables class weighting. |
| S29–S30 | With a contact map and residue labels, use a maximum over valid partners as the L2 target for L1. Average the mean squared errors of the supervised chains. |
| S31–S33 | For a labelled protein pair with L2 active, supervise the log-mean-exp of the selected scores with the pair label. The divisor is the width of the selected tensor, including masked slots. Match the sigmoid of the pooled score to the detached fused probability by squared error. This is not the L2 branch classifier. |
| S34–S35 | On negatives, average the means of the two complete residue probability tensors and the selected pair probabilities. No L1 Top-K cut is used in this penalty. Missing branches contribute zero. |
| S36 | For pair training, penalize high L3 weights, low batch-mean gate entropy and low L1 weights. For two branches scale the entropy floor by log(2)/log(3) and omit absent terms. A single branch bypasses the gate. Structural training uses separate bounds for L3 and combined L1/L2 weights. |
| S37–S40 | Multi-source training can supervise the diagnostic head on pair batches. Bernett fitting sets its loss weight to zero. The head is outside the fusion rule. |
| S41 | The core terms are activated by batch type. Structural batches can also use contact-map and ranking losses. Bernett pair batches do not use contact labels or the projection loss. |

Only the full model initialized from the engineering checkpoint exports
the diagnostic score for analysis. Use an initialization with a trained
diagnostic head for those analyses. Unlike a parameter update, its output
can change as the shared representation changes. The fixed-partition
workflow trains from an existing initialization; it does not rebuild that
initialization from the six Bernett files.

## Prediction analyses

The commands below use a single full-model evaluation. Use files from the
same run. Files from `support` or an ablated model are not substitutes.

```bash
python analysis/analysis_tuna_fusion_baseline.py --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/fusion_42_01
python analysis/analysis_tuna_calibration.py --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/calibration_42_01
python analysis/analysis_tuna_gate_profile.py --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/gates_42_01
python analysis/analysis_tuna_risk_coverage.py --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/coverage_42_01
python analysis/analysis_tuna_branch_masking.py --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/masking_42_01
python analysis/analysis_tuna_strong_fusion_controls.py --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv --out-dir outputs/controls_42_01
```

The fusion analysis obtains L1 and L2 probabilities by applying sigmoid to
their logits. Static weights and logistic stacking are fitted on Intra0.
The pair-only row reads L3 from the trained full model; it is not the
separately trained `l3` variant. The temperature fit also uses Intra0.

Gate profiles use the saved threshold. Risk-coverage analysis keeps that
threshold for the fused predictions under both confidence and evidence
consistency ranking. For L3 it selects a separate cutoff on Intra0 using
L3 probabilities. Ranking by distance from 0.5 does not set the decision
threshold to 0.5. The cutoffs stay fixed as coverage changes. Ties in
ranking retain file order. Use `--threshold-source 0.5` only for an explicit
fixed-cutoff comparison in the gate or risk-coverage script.

## Inference controls

```bash
python bernett.py km --data-root data/bernett --features data/bernett_features --checkpoint outputs/full_42_01/best.pt --device cuda --out outputs/km
python bernett.py support --data-root data/bernett --features data/bernett_features --checkpoint outputs/full_42_01/best.pt --device cuda --gate both --draw permutation --out outputs/support
```

The K/M grid reuses one full checkpoint. For each combination of K in
{8, 16, 32} and M in {32, 64, 128}, it selects a new Intra0 cutoff and applies
it to Intra2. No weights are updated.

Support controls operate on valid ranked pairs already selected by L2.
Delete the highest, lowest or random fifth, or retain only the highest or a
random fifth (nearest integer, minimum one; at least two valid pairs required).
Random sampling is without replacement within a complex. No replacement pairs
are drawn from outside the support. Reapply softmax to the surviving logits
before pooling; elementwise sigmoid scores are not pooling weights. L1 and L3
stay unchanged. Use `--gate recompute` to update the gate from the new L2
vector or `--gate fixed` to reuse the unperturbed weights. The two settings
answer different questions. Both keep the original decision threshold.
The output records the policy and random seed. Each command uses one random
draw per complex; repeat with separate seeds for additional draws.

With `--gate both`, the program applies both policies to the same five masks
from a single forward pass per batch. For 64 valid pairs, deletion keeps 51
and retention keeps 13. The `Intra2.tsv` file contains the original probability
and ten intervention probabilities, identified by `_fixed` and `_recompute`.
`metrics.csv` reports the baseline once and each of the ten comparisons.
To see these operations without benchmark files, run `python examples/trace_pair.py`.

The paired protocol (`--draw permutation`) requires 64 valid pairs. It takes
the first 13 positions of one NumPy MT19937 permutation per example in input
order. Deletion and retention use the same draw. The default sampling seed is
the checkpoint's `run_seed` XOR `0x3151337`. Use `--random-seed` to override
it. The standalone CPU example uses 42 directly. Omitting `--draw` keeps the
alternative PyTorch sampler (default seed 42) for variable support sizes.
