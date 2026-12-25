# Leakage-Audited Ordinal Staging of Parkinson's Disease (NSD-ISS)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MONAI-ee4c2c.svg)](https://monai.io/)
[![LightGBM](https://img.shields.io/badge/Tabular-LightGBM%20%7C%20SHAP-2e8b57.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Manuscript-Submitted%20(2026)-purple.svg)](#citation)

**Official code repository for:**  
> *Leakage-Audited Ordinal Staging of Parkinson's Disease: Which of Clinical, Deep 3D MRI, and Segmentation Features Actually Help?*  
> **Towshin Hossain Tushi**, Sharmistha Chanda Tista  
> Department of Computer Science and Engineering, Chittagong University of Engineering and Technology (CUET)

<p align="center">
  <img src="assets/fig4_suite_a_pipeline.png" alt="Suite A Multimodal Ordinal Pipeline" width="92%">
  <br>
  <em>Overview of the patient-disjoint five-fold multimodal ordinal staging pipeline (Core 30 / clean_22, 4 frozen 3D MRI encoders, whitened PCA, sigmoid feature gating, and matched negative controls).</em>
</p>

---

## Why This Work Matters (Key Scientific Findings)

Many multimodal Parkinson's disease (PD) studies report near-ceiling accuracy while relying on visit-level splits, binary diagnosis, or stage-defining clinical anchors. This repository implements a **strictly patient-disjoint, leakage-audited ordinal benchmark** on longitudinal PPMI data across four consolidated **NSD-ISS** stages (**HC**, **Early 1A–2B**, **Moderate Stage 3**, **Advanced Stages 4–6**):

1. **Clinical circularity explains high baseline scores:** On the MRI-matched cohort ($N = 654$ visits, $M = 262$ participants), four MDS-UPDRS Part III motor features alone retained **92.7%** of unaudited linear staging Macro-F1 ($0.549$ vs. $0.592$). Removing high-risk motor and MoCA features (`clean_22`) reduced neural clinical Macro-F1 from **$0.622 \to 0.430$** (QWK $0.776 \to 0.501$) while standalone 3D MRI stayed near chance ($0.250$).
2. **Row-shuffled negative controls expose capacity-regularization artifacts:** Randomly permuting 3D MRI embeddings across rows reproduced **59.4%** (`Core 30`) and **62.5%** (`clean_22`) of the raw OBCE gain from four-backbone fusion. Against matched shuffled controls, real frozen 3D MRI embeddings retained small, consistent probabilistic calibration gains (**12/12 hyperparameter sweep wins** on `clean_22`; $\Delta\text{OBCE} = -0.009$ for Swin, $-0.012$ for all 4) without shifting discrete Macro-F1 boundaries.
3. **SynthSeg morphometry is biologically valid yet adds no staging gain:** Standalone SynthSeg volumes predicted chronological age ($R^2 = 0.470$, $\text{MAE} = 5.5\text{ yr}$) and modestly separated PD vs. HC ($\text{AUC} = 0.575$ alone; $0.606$ with age/sex), confirming segmentation integrity—yet added no staging signal over row-shuffled volumes ($\Delta\text{OBCE} = +0.002$).
4. **TreeSHAP requires predictive controls:** Under `Core 30`, clinical predictors dominated Healthy Control separation (**87.56%**, motor-driven) and Advanced PD (**62.62%**), whereas SynthSeg accounted for **53.53%** of Early-PD attribution via many weak, dispersed splits (each $\le 1.66\%$) that did not improve out-of-fold accuracy.

---

## Headline Benchmarks

All evaluations use **5-fold `PATNO`-grouped stratified cross-validation** (`seed=42`) with strictly fold-fitted scaling, k-NN imputation ($k=5$), collinearity pruning ($\vert{}r\vert{} \ge 0.95$), and whitened PCA.

### 1. Full Clinical Cohort & Leakage Ablation
| Cohort / Regime | Active Features | Model | Macro-F1 ↑ | QWK ↑ | MAE ↓ |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Full Clinical (`N=5,978`, `M=901`) | 35 | `ClinicalExcitationOrdinal` | 0.616 | 0.785 | 0.369 |
| MRI-Matched — `Core 30` (Exam-Inclusive) | 30 | Cumulative LightGBM (`Suite B`) | **0.656** | 0.806 | 0.304 |
| MRI-Matched — `Core 30` + SynthSeg | 30 + 37 | Cumulative LightGBM (`Suite B`) | 0.632 | **0.807** | **0.297** |
| MRI-Matched — `Core 30` (Neural) | 30 | `ClinicalExcitationNetwork` (standalone) | 0.637 | 0.803 | — |
| MRI-Matched — `clean_22` (Strict Audit) | 22 | `ClinicalExcitationNetwork` (standalone) | 0.435 | 0.531 | — |
| MRI-Matched — `Clean 14` (Cog. + Biofluids) | 14 | `ClinicalExcitationNetwork` (standalone) | 0.330 | 0.232 | — |

### 2. Suite A Gated Fusion & Shuffled Negative Controls (`N = 654`, `M = 262`, Seeds 0–2)
| Configuration | Core 30 F1 ↑ | Core 30 OBCE ↓ | `clean_22` F1 ↑ | `clean_22` QWK ↑ | `clean_22` OBCE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clinical_only` | $0.622 \pm 0.019$ | $0.344 \pm 0.004$ | $0.430 \pm 0.018$ | $0.501 \pm 0.015$ | $0.500 \pm 0.002$ |
| `MRI_only (all 4)` | $0.258 \pm 0.006$ | $0.603 \pm 0.009$ | $0.250 \pm 0.006$ | $0.081 \pm 0.011$ | $0.600 \pm 0.003$ |
| `clin + swin` (BrainSegFounder) | **$0.634 \pm 0.002$** | $0.335 \pm 0.001$ | **$0.433 \pm 0.014$** | **$0.514 \pm 0.016$** | $0.488 \pm 0.001$ |
| `clin + all 4` (r10, r50, iac, swin) | $0.590 \pm 0.023$ | **$0.312 \pm 0.006$** | $0.405 \pm 0.008$ | $0.480 \pm 0.005$ | **$0.468 \pm 0.005$** |
| `clin + all 4 (row-shuffled control)` | $0.596 \pm 0.005$ | $0.325 \pm 0.002$ | $0.398 \pm 0.007$ | $0.454 \pm 0.021$ | $0.480 \pm 0.003$ |

<p align="center">
  <img src="assets/fig6_treeshap.png" alt="Out-of-fold TreeSHAP stage-wise modality contributions" width="82%">
  <br>
  <em>Stage-wise out-of-fold TreeSHAP log-odds magnitudes across NSD-ISS stages (Core 30 LightGBM surrogate: 30 clinical + 37 SynthSeg features).</em>
</p>

---

## Technical Scope & Engineering Highlights

- **Multimodal 3D Neuroimaging Pipeline:** Automated skull stripping (**HD-BET**), **N4** bias-field correction, **ANTsPy** rigid T2w-to-T1w registration (MI $< 0.25$ nats check), in-brain z-scoring ($[-3, 3]$), and native-space resampling ($96^3$).
- **3D Foundation Model Benchmarking (Frozen Extractors):** Reproducible feature extraction & 68-setting linear-probe screening across **MedicalNet 3D ResNet-10/50**, **BrainIAC (ViT-B/16)**, and **BrainSegFounder (3D SwinUNETR)** plus **SynthSeg** (32 structures $\to$ 37 engineered morphometric descriptors).
- **Ordinal Deep Learning:** Squeeze-and-excitation clinical encoders, feature-wise sigmoid-gated multimodal fusion, cumulative ordinal focal loss ($\gamma = 2.5$), cumulative-minimum monotonic probability correction, and inner-validation coordinate threshold tuning.
- **Statistical Rigor:** Matched row-shuffled negative controls, 12-setting hyperparameter sensitivity sweeps, fold-fitted OLS age/sex residualization, $B = 300$ patient-level bootstrap CIs, and $N = 2,000$ patient-level anatomical permutation tests (Holm, BH, and studentized max-statistic corrections).

