# Data Dictionary (draft, midterm)

Project: Multimodal MRI brain age with a genetic-fuzzy confidence system and an LLM agent
Source data: IXI dataset (https://brain-development.org/ixi-dataset/), CC BY-SA 3.0
Root folder: `brain_age_project/`

## 1. Raw data — `data/raw/`

| File / folder | Content |
|---|---|
| `IXI.xls` | Demographics of 619 subjects (12 columns). Only `IXI_ID`, `SEX_ID (1=m, 2=f)` and `AGE` are used. |
| `IXI-T1.tar`, `IXI-T2.tar`, `IXI-PD.tar` | Original archives (4.5 / 3.6 / 3.8 GB). |
| `IXI-T1/`, `IXI-T2/`, `IXI-PD/` | Extracted NIfTI images: 581 T1, 578 T2, 578 PD. File name pattern `IXI<id>-<site>-<scan>-<modality>.nii.gz`. |

Acquisition: T1 sagittal, 256 × 256 × 150, 0.94 × 0.94 × 1.2 mm; T2 and PD axial, 256 × 256 × 130, 0.94 × 0.94 × 1.25 mm.

## 2. Processed data — `data/processed/`

### `subjects.csv` — one row per included subject (n = 557)

| Column | Type | Unit | Description |
|---|---|---|---|
| `IXI_ID` | int | – | Subject identifier |
| `site` | str | – | Acquisition hospital: `Guys`, `HH` (Hammersmith), `IOP` (Institute of Psychiatry) |
| `path_T1`, `path_T2`, `path_PD` | str | – | Image path relative to the project root |
| `sex` | int | – | 1 = male, 2 = female |
| `age` | float | years | Chronological age at scan |

Inclusion: all three modalities present and a valid age. IDs with conflicting duplicate ages in `IXI.xls` are dropped.

### `slices/IXI<id>.npz` — 27 preprocessed slices per subject

Arrays `T1`, `T2`, `PD`, each `float16`, shape `(9, 224, 224)`, values in [0, 1].
Slice order: `sag-20, sag+0, sag+20, cor-20, cor+0, cor+20, ax-40, ax-60, ax-80`
(sagittal and coronal: mm from the head centre; axial: mm below the top of the head).
Preprocessing: RAS reorientation, 1 mm isotropic resampling (linear), intensity scaling to the 1st–99th foreground percentile, padding to square, resizing to 224 × 224.

### `features_dinov2_base.npz` — Vision Transformer features

| Key | Shape | Description |
|---|---|---|
| `features` | (557, 3, 9, 1536) float16 | Per subject, modality and slice: concat(CLS token, mean of patch tokens) from frozen `facebook/dinov2-base` |
| `IXI_ID` | (557,) | Row order of `features` |
| `modalities` | (3,) | `T1, T2, PD` |
| `slice_names` | (9,) | As above |

## 3. Splits — `data/splits/split_seed42.csv`

| Column | Description |
|---|---|
| `IXI_ID`, `site`, `sex`, `age` | As in `subjects.csv` |
| `split` | `train` (389), `val` (84) or `test` (84) |

Seed 42. First split (70/30) stratified by age quintile × site; second split (15/15) stratified by age quintile.

## 4. Results — `results/tables/`

### `predictions.csv` — one row per subject

| Column | Unit | Description |
|---|---|---|
| `IXI_ID`, `site`, `sex`, `age`, `split` | – | As above |
| `pred_T1`, `pred_T2`, `pred_PD` | years | Bias-corrected brain age per modality (median of 9 slice predictions). Training rows are 5-fold out-of-fold predictions. |
| `unc_T1`, `unc_T2`, `unc_PD` | years | SD of the 9 slice predictions within a modality |
| `brain_age` | years | Mean of the three corrected modality predictions |
| `BAG` | years | `brain_age − age` |
| `intra_uncertainty` | years | Mean of `unc_*` (fuzzy input: within-modality spread) |
| `modality_disagreement` | years | SD of the three modality predictions (fuzzy input) |
| `abs_error` | years | `|BAG|` (target of the confidence evaluation, never a fuzzy input) |
| `ood_score` | – | Mean Mahalanobis distance in a 30-component PCA space fitted on the training set |
| `train_density` | count | Training subjects within ±5 years of `brain_age` (fuzzy input after inversion: data scarcity) |
| `age_extremeness` | years | `|brain_age − mean training age|` |

### `age_prediction_metrics.csv`
MAE (years) and Pearson r per split (`train` = out-of-fold, `val`, `test`) and model (`T1 only`, `T2 only`, `PD only`, `T1+T2+PD`).

### `ga_results.csv`
AURC (years) and gain (%) on train and validation for: scarcity only, hand-designed FIS, GA-A (seeds 1–3), GA-B best-AURC solution.

## 5. Configurations — `experiments/configs/`

| File | Content |
|---|---|
| `feature_extraction.json` | Model name and library versions (transformers 5.24.0, torch 2.14.1), feature definition, input size |
| `bias_correction.json` | Per-modality slope and intercept of the age-bias correction, fitted on training out-of-fold predictions |

## 6. Fuzzy and GA files — `src/fuzzy/`, `src/ga/`

| File | Content |
|---|---|
| `fis_handdesigned.fis` | Hand-designed Mamdani FIS: 3 inputs, 1 output, 10 rules |
| `fis_inputs.mat` | Normalised inputs `X` (557 × 3), `err`, logical `tr`, `va` |
| `fis_ga_best.fis` | GA-optimised FIS (configuration A, best seed) |
| `ga_results.mat` | Best chromosomes, Pareto set and convergence histories |

Fuzzy inputs are scaled to [0, 1] with the 5th–95th percentiles of the training set; higher value = riskier prediction.

## 7. Not yet included (final)

- `data_source.md` (source, licence, ethics statement)
- Agent logs and reports
- External validation data
