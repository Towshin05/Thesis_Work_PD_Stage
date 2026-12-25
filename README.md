# Leakage-Audited Ordinal Staging of Parkinson's Disease

**Which of clinical, deep 3D MRI and segmentation features actually help?**

## Overview

We stage Parkinson's disease into four **ordered** classes using clinical assessments and 3D brain MRI: healthy control, early, moderate and advanced.

## Main idea

Staging models can look accurate for the wrong reasons. Clinical features may overlap with the rules that define the stages, visits from one person may appear in both training and test data, and a larger fusion model may improve scores without learning anything from the images.

We therefore test what each source of information really contributes, by:

- auditing and removing clinical features that leak the label
- keeping all visits of a participant in the same fold
- comparing real MRI features with row-shuffled ones

## Dataset

Longitudinal data from the [Parkinson's Progression Markers Initiative (PPMI)](https://www.ppmi-info.org).

| Cohort | Visits | Participants |
|---|---|---|
| Clinical | 5,978 | 901 |
| Paired clinical + T1w/T2w MRI | 654 | 262 |

Clinical domains: motor, cognition, sleep and autonomic symptoms, fluid biomarkers, genetics and DaTscan. Some of these are used only to define the stages and are excluded from model inputs.

| Class | NSD-ISS stages |
|---|---|
| Healthy control | Separate cohort, not staged |
| Early | 1A to 2B |
| Moderate | 3 |
| Advanced | 4 to 6 |

## Procedure

```mermaid
flowchart TD
    A[PPMI clinical tables] --> B[Merge by participant and visit] --> C[NSD-ISS staging] --> D[Leakage audit and feature engineering] --> H
    E[Paired T1w and T2w MRI] --> F[Preprocessing] --> G[Frozen 3D encoders and SynthSeg] --> H
    H[Ordinal models and multimodal fusion] --> I[Controls and explainability]
```

### 1. Clinical data

- Merged 15 PPMI tables on participant ID and visit ID
- Staged PD visits using the biological anchors (α-synuclein, dopaminergic deficit) and clinical criteria
- Built composite scores; fitted scaling, imputation and pruning on training folds only

### 2. Leakage audit

- **Core 30:** removes stage-defining variables and trivial healthy-vs-PD separators, keeps motor exam items
- **clean_22:** also removes motor and MoCA domain scores, as a stricter test

### 3. MRI preprocessing

- Skull stripping (HD-BET) and N4 bias field correction
- T1w-T2w alignment check, with rigid registration when needed
- Intensity normalization and resizing to 96×96×96

### 4. Imaging features

- **Deep features:** MedicalNet ResNet-10 and ResNet-50, BrainIAC, BrainSegFounder, all frozen
- **Regional morphometry:** brain volumes from SynthSeg

### 5. Modeling

- Cumulative ordinal prediction with focal loss
- Squeeze-and-excitation clinical encoder
- Gated fusion of clinical and MRI features
- Baselines: LightGBM, logistic regression and late fusion

### 6. Evaluation

- Five-fold cross-validation grouped by participant
- Macro-F1, quadratic weighted kappa, mean absolute error and ordinal binary cross-entropy
- Shuffled-MRI and demographic controls, hyperparameter sweep, bootstrap intervals
- TreeSHAP and permutation importance for explainability

## Tools

Python, PyTorch, MONAI, scikit-learn, LightGBM, SHAP, ANTsPy, HD-BET, SynthSeg

## Data access

This repository contains **no PPMI data**. Researchers can apply for access through the [PPMI data access page](https://www.ppmi-info.org/access-data-specimens/download-data).

## Authors

Towshin Hossain Tushia and Sharmistha Chanda Tistaa<br>
Chittagong University of Engineering and Technology (CUET), Bangladesh

Contact: u2004086@student.cuet.ac.bd

## Acknowledgments

Data were obtained on 2026-06-20 from the PPMI database (https://www.ppmi-info.org/access-data-specimens/download-data), RRID:SCR_006431. PPMI, a public-private partnership, is funded by the Michael J. Fox Foundation for Parkinson's Research and funding partners; see https://www.ppmi-info.org for the current list.
