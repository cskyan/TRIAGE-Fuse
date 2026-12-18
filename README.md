# TRIAGE-Fuse

TRIAGE-Fuse predicts protein-protein interactions (PPIs) from evidence at
three resolutions. For each protein pair, the model reports the residues it
ranks highest, the cross-chain residue pairs it retains, and the contribution
of each branch to the final prediction.

[Quick start](#quick-start) | [Bernett benchmark](#bernett-gold-standard-benchmark) |
[Experiment guide](BERNETT.md) | [Outputs](#outputs) | [Legacy workflows](#legacy-workflows)

## Highlights

| Level | Computation | Readout |
| --- | --- | --- |
| L1: residue | Score residues on each chain and pool the top K per chain. | Residue scores and ranked positions |
| L2: interface | Use residue scores to guide cross-chain scoring and pool the top M residue pairs. | Pair indices, scores and pooling weights |
| L3: protein pair | Summarize both chains and their joint context. | Pair-level logit |
| T-MEB: decision | Compute three weights for this protein pair and combine the branch logits. | Gate weights and fused probability |

The model applies a sigmoid **after** summing the three weighted logits.
The L2 pooling weights select evidence within a branch; the T-MEB weights
combine the branches. A retained residue pair is a model prediction, not a
verified physical contact.

## Quick Start

### Environment setup

Run the commands below from the repository root after cloning. The CPU example
and tests were checked with Python 3.13 and PyTorch 2.6 and 2.14.

```bash
git clone https://github.com/cskyan/TRIAGE-Fuse.git
cd TRIAGE-Fuse
conda create -n triage-fuse python=3.13 -y
conda activate triage-fuse
python -m pip install -r requirements.txt
```

For GPU runs, install a PyTorch build compatible with your CUDA environment
before installing the remaining dependencies. The optional ESM extraction
script requires `fair-esm`; the examples below do not.

### Trace one prediction on CPU

```bash
python examples/trace_pair.py
```

The [example](examples/trace_pair.py) uses generated features for two chains
and an untrained model. It requires no dataset, checkpoint or GPU. It prints
one-based residue positions, a ranked L2 pair, the three branch logits, the
gate weights and the fused probability. The numbers illustrate the computation
and are not benchmark scores.

Read the last six rows as follows:

| Row | Pairs retained | What to check |
| --- | ---: | --- |
| `unchanged` | 64 | Both gate policies recover the original probability. |
| `delete_high`, `delete_low`, `delete_random` | 51 | Remove 13 pairs from the original support. |
| `retain_high`, `retain_random` | 13 | Keep only the indicated 13 pairs. |

Each row uses the same retained pairs for both columns. The fixed gate reuses
the original weights. The recomputed gate uses the updated L2 vector. L1 and
L3 stay unchanged.

### Test the installation

```bash
python -m unittest discover -s tests -v
python train_triage.py --stage debug --synthetic-debug --no-auto-esm --epochs 1 --debug-samples 2 --device cpu --num-workers 0 --out-dir outputs/smoke
```

The tests use small, temporary inputs. The second command runs one training
epoch on generated data, then reloads the checkpoint. It writes
`outputs/smoke/triage_debug.pt` and `outputs/smoke/metrics.csv`.
The test suite also passes both validation and test exports through all six
prediction analyses. These checks test execution, not benchmark performance.

## Bernett Gold-Standard Benchmark

Use [bernett.py](bernett.py) for the fixed-partition protein-pair benchmark.
Bernett is the benchmark; [TUnA](https://github.com/Wang-lab-UCSD/TUnA) is a
prediction method that uses these partitions. The `tuna` names in some
scripts and files are retained for compatibility with older workflows.

| Partition | Protein pairs | Role |
| --- | ---: | --- |
| Intra1 | 163,192 | Train the model. |
| Intra0 | 59,260 | Select the checkpoint and threshold; fit post hoc controls. |
| Intra2 | 52,048 | Evaluate the selected model and controls. |

### Data layout

The repository provides source code and examples. Supply benchmark data,
residue features and trained weights locally. In the layout below, `...`
stands for the parent directory of your checkout. All commands use paths
relative to `TRIAGE-Fuse/`.

```text
.../TRIAGE-Fuse/
  data/bernett/
    Intra1_dictionary.tsv      Intra1_interaction.tsv
    Intra0_dictionary.tsv      Intra0_interaction.tsv
    Intra2_dictionary.tsv      Intra2_interaction.tsv
  data/bernett_features/
    esm/<UID>.npy
    pssm/<UID>.npy
    dssp/<UID>.npy
  checkpoints/triage_final.pt
  resources/esm/              # Optional local ESM weights
  outputs/
```

Each dictionary row contains a protein ID and its sequence. Each interaction
row contains two IDs and a binary label. Use whitespace-separated files
without headers. Each feature array has one row per residue in sequence
order: 1,280 columns for ESM-2, 20 for PSSM and 8 for DSSP secondary structure.
See [input checks](BERNETT.md#inputs) for lengths and missing-feature handling.

### Check, train and evaluate

```bash
python bernett.py check \
  --data-root data/bernett --features data/bernett_features

python bernett.py train \
  --data-root data/bernett --features data/bernett_features \
  --variant full --init checkpoints/triage_final.pt \
  --seed 42 --repeat 1 --device cuda --out outputs/full_42_01

python bernett.py evaluate \
  --data-root data/bernett --features data/bernett_features \
  --checkpoint outputs/full_42_01/best.pt \
  --device cuda --out outputs/eval_42_01
```

`--init` supplies the engineering weights for training. `--checkpoint` loads
the selected Bernett model for evaluation, including its Intra0 threshold.
Use a new output directory for every run. Replace `--device cuda` with
`--device cpu` for CPU execution. One training command runs **one** replicate;
`--repeat` identifies the replicate, not the number of runs.

For a full three-branch run without task pretraining, use
`--variant no_pretrain` and omit `--init`. The [variant table](BERNETT.md#train-and-evaluate)
lists all nine configurations, including two-branch ablations and ESM-only
controls. Compare variants with matching seed and repeat indices.
See [cross-level supervision](BERNETT.md#cross-level-supervision) for the
training objectives and the distinction between pretraining and Bernett fitting.

### Analyze one full-model run

Use the two files written by the same `bernett.py evaluate` command above.
No new split, model fitting on Intra2 or manual column preparation is needed.

```bash
python analysis/analysis_tuna_fusion_baseline.py \
  --val-pred outputs/eval_42_01/Intra0.tsv --test-pred outputs/eval_42_01/Intra2.tsv \
  --out-dir outputs/fusion_42_01
```

Use the `test_valbest_*` columns for validation-selected decisions.
See [prediction analyses](BERNETT.md#prediction-analyses) for the other
commands. To report a ten-run mean, train and evaluate ten times with the same
top-level seed, repeat indices 1 through 10 and separate output directories.
Average each test metric, not the pair probabilities.

### Inference controls

Run both controls on the same trained full model, without updating its weights:

```bash
python bernett.py km \
  --data-root data/bernett --features data/bernett_features \
  --checkpoint outputs/full_42_01/best.pt --device cuda --out outputs/km

python bernett.py support \
  --data-root data/bernett --features data/bernett_features \
  --checkpoint outputs/full_42_01/best.pt --device cuda \
  --gate both --draw permutation --out outputs/support
```

The K/M grid selects a threshold on Intra0 for each of nine settings. The
support experiment instead retains the checkpoint threshold throughout.
It removes or retains pairs within the original L2 support, renormalizes
the remaining scores with softmax and evaluates both gate policies on
identical subsets. See [inference controls](BERNETT.md#inference-controls)
for the sampling rule and the distinction between the two experiments.

## Repository Layout

```text
TRIAGE-Fuse/
  bernett.py
  bernett_analysis.py
  bernett_data.py
  examples/
    trace_pair.py
  BERNETT.md
  tests/
    test_bernett.py
  analysis/
    analysis_tuna_branch_masking.py
    analysis_tuna_calibration.py
    analysis_tuna_fusion_baseline.py
    analysis_tuna_gate_profile.py
    analysis_tuna_risk_coverage.py
    analysis_tuna_strong_fusion_controls.py
    audit_dataset_overlap.py
  configs/
    config.example.json
  data/
    required_data_files.txt
  figures/
    plot_case_study.py
  scripts/
    build_site_fasta.py
    compute_esm.py
  triage_model.py
  triage_losses.py
  triage_config.py
  train_triage.py
  predict.py
  predict_tuna_pair.py
  prepare_tuna_pair.py
  prepare_dest_from_graphrbf_pkl.py
  export_tuna_fusion_analysis.py
  export_tuna_case_study.py
  export_dest_triage_analysis.py
  tuna_diagnostics_utils.py
  validate_tuna_pair_for_model.py
  requirements.txt
  README.md
```

## File Roles

| Path | Role |
| --- | --- |
| [bernett.py](bernett.py) | Fixed-partition training, evaluation and inference controls. |
| [bernett_data.py](bernett_data.py) | Partition checks and loading of aligned per-protein arrays. |
| [bernett_analysis.py](bernett_analysis.py) | Metrics, thresholds, support selection and L2 pooling. |
| [examples/trace_pair.py](examples/trace_pair.py) | CPU example with one pair and both gate policies. |
| [tests/test_bernett.py](tests/test_bernett.py) | Checks for data handling, model variants, thresholds and interventions. |
| `triage_model.py` | Core TRIAGE-Fuse neural architecture and configuration dataclass. |
| `triage_losses.py` | Training losses for residue, interface, pair, gated fusion, and evidence-consistency objectives. |
| `triage_config.py` | Default configuration builders for the supported training stages. |
| `train_triage.py` | Main training entry point. |
| `predict.py` | General prediction and evaluation entry point. |
| `predict_tuna_pair.py` | Legacy pair-level prediction utility. |
| `prepare_tuna_pair.py` | Converts legacy pair resources into the expected fourpack layout. |
| `prepare_dest_from_graphrbf_pkl.py` | Converts Dest-style GraphRBF pickle resources into prepared arrays and split files. |
| `export_tuna_fusion_analysis.py` | Exports validation/test branch predictions and calls analysis utilities. |
| `export_tuna_case_study.py` | Selects case-study samples and exports local evidence tables. |
| `export_dest_triage_analysis.py` | Exports Dest-style residue and gate prediction tables. |
| `tuna_diagnostics_utils.py` | Shared utilities for legacy split handling, metrics, calibration, and table writing. |
| `validate_tuna_pair_for_model.py` | Sanity checker for legacy fourpack inputs. |
| `analysis/` | Standalone metric, calibration, fusion-control, masking, and overlap-audit scripts. |
| `figures/plot_case_study.py` | Python plotting script for the case-study figure. |
| `scripts/` | Feature-preparation helpers, including FASTA building and ESM cache generation. |
| `configs/config.example.json` | Path template for local data, checkpoint, and output locations. |
| `data/required_data_files.txt` | Data and checkpoint file list; real data are not stored in Git. |

## Benchmark Data Sources

The public benchmark datasets used by TRIAGE-Fuse should be obtained from the
original resources listed below. Supply features and checkpoints locally.

| Local folder | Benchmark setting | Data access |
| --- | --- | --- |
| `data/bernett/` | Bernett gold-standard protein pairs (three fixed partitions) | Partition format used by [TUnA](https://github.com/Wang-lab-UCSD/TUnA). |
| `data/Dset_prepared/` or `data/Dest_prepared/` | Dset_186_72_PDB164 residue/interface-side benchmark assembled from Dset_186, Dset_72, and PDBset_164 | DeepPPISP GitHub repository: <https://github.com/CSUBioGroup/DeepPPISP>; CSBIO PPIS benchmark page: <https://csbio.njust.edu.cn/bioinf/PPIS/>. |
| `data/GraphRBF_PP/` | GraphRBF-PP structure-aware residue/interface benchmark setting | GraphRBF GitHub repository: <https://github.com/Wssduer/GraphRBF>. |
| `data/GPSite_PRO/` | GPSite-PRO external protein-binding residue benchmark | GPSite GitHub repository: <https://github.com/biomed-AI/GPSite>; GPSite eLife reviewed preprint: <https://elifesciences.org/reviewed-preprints/93695>. |
| `data/DB5.5/` | DB5.5-derived structural pretraining anchor and overlap-audit reference | Weng Lab protein-protein docking benchmark: <https://zlab.wenglab.org/benchmark/>. |
| `data/bernett_features/esm/` | Bernett ESM-2 embeddings | Supply aligned per-residue arrays; see [BERNETT.md](BERNETT.md). |
| `checkpoints/` | TRIAGE-Fuse model checkpoints | Provide a compatible local engineering checkpoint for pretrained variants. |

After downloading public benchmarks, convert or place the files into the layout
listed in [data/required_data_files.txt](data/required_data_files.txt). The processed fourpack arrays and
checkpoint files are not stored in Git.

## Configuration

The [configuration template](configs/config.example.json) records the expected local paths for data, checkpoints, and outputs. The
current training scripts mainly use command-line arguments and `triage_config.py`;
command-line options should be treated as the source of truth for a run.

## Engineering Training

The staged pipeline runs structural pretraining, pair fusion and joint
fine-tuning. It requires the prepared structure and pair inputs listed in
[data/required_data_files.txt](data/required_data_files.txt).

```bash
python train_triage.py \
  --stage engineering \
  --out-dir outputs/engineering \
  --seed 42
```

The final stage writes `outputs/engineering/triage_final.pt`. To initialize a
compatible full model from that run, pass this path as `--init` in the Bernett
training command.

## Legacy Workflows

### Prediction

The following commands read a **single fourpack**, not the three-partition
Bernett evaluation. Use `python bernett.py evaluate` for that protocol.

General prediction entry point:

```bash
python predict.py \
  --dataset tuna_pair \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --split-mode protein_component \
  --seed 42 \
  --out-tsv outputs/tuna_pair_predictions.tsv
```

Dedicated legacy pair prediction:

```bash
python predict_tuna_pair.py \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --out outputs/tuna_pair_test_predictions.tsv
```

### Fourpack analysis tables

Export validation/test branch-level predictions and downstream analysis tables:

```bash
python export_tuna_fusion_analysis.py \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --pair-fourpack-dir data/pair_data/TUnA_Intra0/fourpack \
  --out-dir outputs/tuna_fusion_analysis \
  --split-mode protein_component \
  --seed 42
```

The exporter writes prediction tables and calls the scripts under `analysis/`
for fusion controls, calibration, gate profiles, and risk-coverage summaries.

Additional standalone analyses:

```bash
python analysis/analysis_tuna_strong_fusion_controls.py \
  --val-pred outputs/tuna_fusion_analysis/tuna_val_fusion_predictions.tsv \
  --test-pred outputs/tuna_fusion_analysis/tuna_test_fusion_predictions.tsv \
  --out-dir outputs/tuna_fusion_analysis/strong_controls

python analysis/analysis_tuna_branch_masking.py \
  --val-pred outputs/tuna_fusion_analysis/tuna_val_fusion_predictions.tsv \
  --test-pred outputs/tuna_fusion_analysis/tuna_test_fusion_predictions.tsv \
  --out-dir outputs/tuna_fusion_analysis/branch_masking
```

### Fourpack case-study figures

Run the fusion export above first. The case-study script reads its test predictions:

```bash
python export_tuna_case_study.py \
  --pred outputs/tuna_fusion_analysis/tuna_test_fusion_predictions.tsv \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --pair-fourpack-dir data/pair_data/TUnA_Intra0/fourpack \
  --out-dir outputs/tuna_case_study
```

Plot the case-study figure:

```bash
python figures/plot_case_study.py \
  --input-dir outputs/tuna_case_study \
  --out-dir outputs/figures/case_study
```

## Outputs

For the Bernett commands above, each directory has a distinct purpose:

| Directory | Files | Contents |
| --- | --- | --- |
| `outputs/full_42_01/` | `run.json`, `epochs.csv`, `best.pt` | Configuration, validation history and selected checkpoint |
| `outputs/eval_42_01/` | `Intra0.tsv`, `Intra2.tsv`, `metrics.csv` | Pair-level predictions, branch logits, gates and test metrics |
| `outputs/km/` | `metrics.csv` | Nine K/M settings with validation-selected thresholds |
| `outputs/support/` | `Intra2.tsv`, `metrics.csv` | One baseline and five interventions under each of two gate policies |

Each evaluation directory also contains `evaluation.json`. In the full-model
TSV files, `p_triage` is the fused probability. The three gate columns
(`g_res`, `g_interface`, `g_pair`) multiply `logit_res`, `logit_interface` and
`logit_pair_raw`, respectively. `prediction` uses the saved decision threshold.

### Legacy outputs

Training outputs are written under the selected `--out-dir`, typically:

```text
outputs/<run_name>/
  *.pt
  metrics.csv
```

Analysis outputs are written under `outputs/tuna_fusion_analysis/`, typically:

```text
tuna_val_fusion_predictions.tsv
tuna_test_fusion_predictions.tsv
tuna_benchmark_metrics.tsv
fusion_baseline/
calibration/
gate_profile/
risk_coverage_optional/
branch_masking/
strong_controls/
```

Case-study outputs are written under `outputs/tuna_case_study/`, typically:

```text
case_selection_report.tsv
tableS_case_summary.tsv
selected_cases.tsv
fig7_l1_hotspot_tracks.tsv
fig7_l2_topm_support.tsv
```

## Reproducibility Notes

- Keep heavy data under `data/`, `checkpoints/`, `outputs/`, or another
  external path excluded from Git.
- Keep ESM weights and cached embeddings outside Git.
- Use fixed split manifests when comparing fusion strategies.
- Fit thresholds, stacking models, and temperature scaling on validation data
  only. Keep test data out of model and threshold selection.
- Treat `configs/config.example.json` as a path template, and record exact
  command-line options for each run.

## Common Commands

```bash
python bernett.py --help
python train_triage.py --help
python predict.py --help
python export_tuna_fusion_analysis.py --help
```

## License

This code is distributed under the [Apache License 2.0](LICENSE).
