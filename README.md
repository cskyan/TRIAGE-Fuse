# TRIAGE-Fuse

TRIAGE-Fuse is a traceable residue-interface-pair fusion framework for protein
interaction prediction. It combines residue-level, interface-level, and
pair-level evidence through an adaptive gated fusion module and exports
decision-route readouts for downstream analysis.

Large datasets, cached embeddings, model checkpoints, and generated outputs are
intentionally kept outside Git.

## Highlights

- Unified TRIAGE model with residue, interface, and pair evidence branches.
- Unified training entry point for staged pretraining, pair-level fine-tuning,
  and fusion training.
- Pair-level TUnA evaluation with fixed split manifests, validation-fitted
  thresholds, calibration tables, gate diagnostics, and branch masking checks.
- Case-study export and plotting utilities for traceable decision routes.
- Dataset preparation utilities for TUnA-style pair data and Dest-style prepared
  residue data.
- Data and checkpoint layout documented in `data/required_data_files.txt`.

## Repository Layout

```text
TRIAGE-Fuse/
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
| `triage_model.py` | Core TRIAGE-Fuse neural architecture and configuration dataclass. |
| `triage_losses.py` | Training losses for residue, interface, pair, gated fusion, and reliability objectives. |
| `triage_config.py` | Default configuration builders for the supported training stages. |
| `train_triage.py` | Main training entry point. |
| `predict.py` | General prediction and evaluation entry point. |
| `predict_tuna_pair.py` | Lightweight TUnA pair-level prediction utility. |
| `prepare_tuna_pair.py` | Converts raw TUnA resources into the expected fourpack layout. |
| `prepare_dest_from_graphrbf_pkl.py` | Converts Dest-style GraphRBF pickle resources into prepared arrays and split files. |
| `export_tuna_fusion_analysis.py` | Exports validation/test branch predictions and calls analysis utilities. |
| `export_tuna_case_study.py` | Selects case-study samples and exports local evidence tables. |
| `export_dest_triage_analysis.py` | Exports Dest-style residue and gate prediction tables. |
| `tuna_diagnostics_utils.py` | Shared utilities for TUnA split handling, metrics, calibration, and table writing. |
| `validate_tuna_pair_for_model.py` | Sanity checker for prepared TUnA inputs. |
| `analysis/` | Standalone metric, calibration, fusion-control, masking, and overlap-audit scripts. |
| `figures/plot_case_study.py` | Python plotting script for the case-study figure. |
| `scripts/` | Feature-preparation helpers, including FASTA building and ESM cache generation. |
| `configs/config.example.json` | Path template for local data, checkpoint, and output locations. |
| `data/required_data_files.txt` | Data and checkpoint file list; real data are not stored in Git. |

## Environment Setup

Python 3.9 or newer is recommended.

Create and activate an environment:

```bash
conda create -n triage-fuse python=3.9 -y
conda activate triage-fuse
```

Install PyTorch according to your local CUDA or CPU environment from the
official PyTorch instructions, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Core packages:

```text
torch
numpy
pandas
scikit-learn
scipy
matplotlib
```

## Data Layout

This repository does not include data, cached embeddings, checkpoints, or
generated outputs. Place downloaded resources outside Git or under ignored local
folders. The expected local file layout is listed in:

```text
data/required_data_files.txt
```

## Benchmark Data Sources

The public benchmark datasets used by TRIAGE-Fuse should be obtained from the
original resources listed below. Processed feature packages, cached embeddings,
fixed split manifests, and model checkpoints are distributed separately from this
source-code repository.

| Local folder | Benchmark setting | Data access |
| --- | --- | --- |
| `data/pair_data/TUnA_Intra0/fourpack/` | TUnA protein-pair-level binary interaction benchmark | TUnA GitHub repository: <https://github.com/Wang-lab-UCSD/TUnA>. |
| `data/Dset_prepared/` or `data/Dest_prepared/` | Dset_186_72_PDB164 residue/interface-side benchmark assembled from Dset_186, Dset_72, and PDBset_164 | DeepPPISP GitHub repository: <https://github.com/CSUBioGroup/DeepPPISP>; CSBIO PPIS benchmark page: <https://csbio.njust.edu.cn/bioinf/PPIS/>. |
| `data/GraphRBF_PP/` | GraphRBF-PP structure-aware residue/interface benchmark setting | GraphRBF GitHub repository: <https://github.com/Wssduer/GraphRBF>. |
| `data/GPSite_PRO/` | GPSite-PRO external protein-binding residue benchmark | GPSite GitHub repository: <https://github.com/biomed-AI/GPSite>; GPSite eLife reviewed preprint: <https://elifesciences.org/reviewed-preprints/93695>. |
| `data/DB5.5/` | DB5.5-derived structural pretraining anchor and overlap-audit reference | Weng Lab protein-protein docking benchmark: <https://zlab.wenglab.org/benchmark/>. |
| `data/esm_embeddings/` | Cached ESM residue embeddings used by local runs | Generated locally with `scripts/compute_esm.py` or distributed as part of the processed data package. |
| `checkpoints/` | TRIAGE-Fuse model checkpoints | Distributed with the processed release package or through the repository release page. |

After downloading public benchmarks, convert or place the files into the layout
listed in `data/required_data_files.txt`. The processed fourpack arrays and
checkpoint files are not stored in Git.

## Configuration

The lightweight path template is:

```text
configs/config.example.json
```

It records the expected local paths for data, checkpoints, and outputs. The
current training scripts mainly use command-line arguments and `triage_config.py`;
command-line options should be treated as the source of truth for a run.

## Smoke Test

This command checks that the Python environment and core model path are usable
without downloading data:

```bash
python train_triage.py --stage debug --synthetic-debug --epochs 1 --samples 4 --debug-samples 2 --out-dir outputs/smoke
```

## Training

TUnA pair-level fine-tuning:

```bash
python train_triage.py \
  --stage tuna_pair_finetune \
  --resume checkpoints/triage_final.pt \
  --out-dir outputs/tuna_training \
  --split-mode protein_component \
  --seed 42
```

Engineering-stage training:

```bash
python train_triage.py \
  --stage engineering \
  --out-dir outputs/engineering \
  --seed 42
```

Useful overrides:

```bash
python train_triage.py --stage tuna_pair_finetune --batch-size 16 --num-workers 8
python train_triage.py --stage tuna_pair_finetune --epochs 30 --patience 8
```

## Prediction

General prediction entry point:

```bash
python predict.py \
  --dataset tuna_pair \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --split-mode protein_component \
  --seed 42 \
  --out-tsv outputs/tuna_pair_predictions.tsv
```

Dedicated TUnA pair prediction:

```bash
python predict_tuna_pair.py \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --out-tsv outputs/tuna_pair_predictions.tsv
```

## Analysis Tables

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

## Case-Study Figures

Export case-study tables:

```bash
python export_tuna_case_study.py \
  --checkpoint checkpoints/triage_tuna_pair_finetuned.pt \
  --pair-fourpack-dir data/pair_data/TUnA_Intra0/fourpack \
  --out-dir outputs/tuna_case_study
```

Plot the case-study figure:

```bash
python figures/plot_case_study.py \
  --case-dir outputs/tuna_case_study \
  --out-dir outputs/figures/case_study
```

## Outputs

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
  only; evaluate test data only once.
- Treat `configs/config.example.json` as a path template, and record exact
  command-line options for each run.

## Common Commands

Check CLI options:

```bash
python train_triage.py --help
python predict.py --help
python export_tuna_fusion_analysis.py --help
```

Run the smoke test:

```bash
python train_triage.py --stage debug --synthetic-debug --epochs 1 --samples 4 --debug-samples 2 --out-dir outputs/smoke
```
