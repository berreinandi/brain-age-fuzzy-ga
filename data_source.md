# Data source

## Dataset

**IXI: Information eXtraction from Images**
- Website: https://brain-development.org/ixi-dataset/
- About 600 MR images of healthy, normal adults, collected at three London hospitals:
  Guy's Hospital (Philips 1.5 T), Hammersmith Hospital (Philips 3 T) and the Institute of Psychiatry (GE 1.5 T).
- Modalities available: T1, T2, PD, MRA, DTI. This project uses **T1, T2 and PD** only.
- Demographics (age, sex, site) come from `IXI.xls`.

## Licence

The IXI data are released under the **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)** licence.
Any data derived from them in this repository (processed tables, splits, features) are shared under the same licence.

## Ethics

The data are de-identified and publicly released by the IXI project for research use. This project did not collect new data
and involved no contact with participants. No additional ethics approval was required for this secondary analysis of public data.

## Download

The archives were downloaded in November 2026 from:

```
http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI.xls
http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar
http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar
http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar
```

The server's TLS certificate could not be verified at the time, so `wget --no-check-certificate` was used.

## Inclusion

- 619 rows in `IXI.xls`; 581 T1, 578 T2 and 578 PD images.
- **557 subjects** were included: those with all three modalities and a recorded age (311 female, 246 male; age 20.0–86.3, mean 48.6 ± 16.5).
- Sites: Guy's 310, Hammersmith 180, IOP 67.

## Preprocessing (summary)

1. Load NIfTI with nibabel, reorient to RAS, resample to 1 mm isotropic.
2. Robust intensity scaling per volume.
3. Extract 9 axial slices per modality around the head centre, pad to square and resize to 224 × 224.
4. Quality check: 0 of 15,039 slices near-empty.

## Splits

`data/splits/split_seed42.csv`: 389 / 84 / 84 subjects (train / validation / test), random seed 42, stratified by age bin.

## Storage

The raw images are **not** stored in this repository. Download them directly from the IXI website:

**https://brain-development.org/ixi-dataset/**

Put `IXI.xls`, `IXI-T1.tar`, `IXI-T2.tar` and `IXI-PD.tar` in `data/raw/`. The notebook extracts the archives and regenerates
`data/processed/` (slices and DINOv2 features) deterministically. Only the small tables `data/processed/subjects.csv` and
`data/splits/split_seed42.csv` are tracked.
