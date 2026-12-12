# Brain Age Prediction with Interpretable Fuzzy Confidence and Genetic Optimisation

> **Status:** work in progress (midterm stage, December 2026). The image model, the fuzzy confidence system and the genetic algorithm are implemented; the LLM agent and the final experiments are planned for January 2027.

This repository contains the code for an MSc course project (Advanced Artificial Intelligence, Türk-Alman Üniversitesi). The project predicts brain age from healthy-subject structural MRI (T1, T2 and PD; IXI dataset) and, for each prediction, estimates **how far that prediction can be trusted**.

## Idea

A brain-age model returns a single number, but its error varies from subject to subject. We combine several reliability signals into one interpretable confidence score:

1. **Image model:** frozen DINOv2-base (ViT) features from 2D slices of each modality, followed by per-slice ridge regression probes and median aggregation, with age-bias correction.
2. **Reliability signals:** training-data scarcity at the predicted age, cross-modality disagreement, within-modality slice spread, out-of-distribution distance and age extremeness.
3. **Fuzzy inference system (Mamdani):** turns the signals into a confidence score with human-readable IF–THEN rules.
4. **Genetic algorithm:** tunes the membership functions and rule weights (single-objective GA and multi-objective NSGA-II: risk vs. number of active rules).
5. **LLM agent (planned):** a tool-using (ReAct-style) agent that calls the predictor and the fuzzy system, re-analyses low-confidence cases and writes a report.

Confidence is evaluated with the area under the risk–coverage curve (AURC).

## Preliminary results (midterm)

| Model | Test MAE (years) | Test r |
|---|---|---|
| T1 only | 7.07 | 0.890 |
| T2 only | 6.42 | 0.890 |
| PD only | 7.60 | 0.888 |
| T1 + T2 + PD | **6.20** | **0.908** |

| Confidence method | Validation AURC (years) | Gain over random |
|---|---|---|
| Random ordering | 6.557 | 0 % |
| Data scarcity alone | 5.427 | 31.1 % |
| Hand-designed FIS | 5.265 | 35.5 % |
| GA-tuned FIS (mean of 3 seeds) | ≈ 5.21 | 37.1 % |
| NSGA-II, best AURC | 5.106 | 39.9 % |

Split: 389 / 84 / 84 subjects (train / validation / test, seed 42, stratified by age). All fuzzy and GA fitting uses out-of-fold training predictions only; the test set has not been used for model selection.

## Repository layout

```
├── README.md
├── requirements.txt
├── LICENSE
├── data_dictionary.md        # column dictionary for all tables
├── data_source.md            # data origin, licence, ethics
├── data/
│   ├── raw/                  # IXI archives (not tracked; see data_source.md)
│   ├── processed/            # subjects table, slices and features (large files not tracked)
│   └── splits/               # train/val/test split (fixed seed)
├── src/
│   ├── model/                # preprocessing, DINOv2 features, ridge probes
│   ├── fuzzy/                # Mamdani FIS (MATLAB)
│   ├── ga/                   # GA and NSGA-II optimisation (MATLAB)
│   ├── agent/                # LLM agent (planned)
│   ├── hybrid/               # fuzzy–GA–agent hybrid
│   └── integration/          # end-to-end pipeline
├── experiments/
│   ├── configs/              # JSON configs (feature extraction, bias correction)
│   └── logs/
├── notebooks/                # Colab notebook
├── results/
│   ├── figures/
│   └── tables/               # metrics and per-subject predictions
├── models/weights/
└── run_all.sh
```

## How to reproduce

The current pipeline runs in two environments:

- **Python (Google Colab, T4 GPU):** `notebooks/01_brain_age_pipeline.ipynb`. It covers download, preprocessing, DINOv2 feature extraction, the ridge probes and the reliability signals. Its output is `results/tables/predictions.csv`.
- **MATLAB (MATLAB Online; Fuzzy Logic Toolbox and Global Optimization Toolbox):**
  1. `src/fuzzy/step_m1_handdesigned_fis.m`: hand-designed FIS and its evaluation.
  2. `src/ga/step_m2_genetic_fuzzy.m`: GA (3 seeds) and NSGA-II.

  The MATLAB scripts currently read and write files in the working folder. Copy `results/tables/predictions.csv` and the files in `src/fuzzy/` and `src/ga/` into one folder, then run step M1 and step M2 there. `src/fuzzy/regenerate_figures.m` redraws the four fuzzy/GA figures from the saved results. In the final version the paths will be relative to the repository root.

`run_all.sh` will run the full pipeline with one command in the final version. The Python steps are being moved from the notebook into `src/`.

## Data

**The MRI data are not included in this repository.** Download them from the IXI project:

**https://brain-development.org/ixi-dataset/**

Files used: `IXI.xls` (demographics), `IXI-T1.tar`, `IXI-T2.tar`, `IXI-PD.tar`. Place them in `data/raw/` and run the notebook; it rebuilds all processed data (slices, features) from these files.

Only small derived tables are tracked here: the subject list (`data/processed/subjects.csv`) and the fixed split (`data/splits/split_seed42.csv`). The IXI data are released under CC BY-SA 3.0. See `data_source.md` for details.

## Licence

Code: MIT (see `LICENSE`). Data and derived data: CC BY-SA 3.0, following the IXI licence.

## Author

Berrenur İnandı, MSc Molecular Biotechnology, Türk-Alman Üniversitesi.
